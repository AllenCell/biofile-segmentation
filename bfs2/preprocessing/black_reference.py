"""Black reference subtraction for camera dark frame correction.

This module provides auto-detection and subtraction of camera-specific black
reference images from raw microscopy data. Supports ND2, CZI, and TIF formats
with automatic channel matching via metadata.

Original implementation: black_ref_subtract_zstacks.py
Lines: 1-480

Key features:
- Auto-detect BR files with "_BR" suffix in same directory
- Format-agnostic (ND2/CZI/TIF)
- Read channel metadata for C0/C1/C2 matching
- Always use scene_index=0 for BR files
- Median Z-project BR stacks to 2D before subtraction
- Save median-projected BR images for QC
- ThreadPoolExecutor for parallel processing
- Batch CSV mode support

Example
-------
>>> from bfs2.preprocessing.black_reference import run_black_reference_subtraction
>>>
>>> # Auto-detection mode
>>> run_black_reference_subtraction(
...     in_path="raw/",
...     out_path="BlackRefSubtracted/",
...     br_auto_detect=True,
...     save_br_projections=True
... )
>>>
>>> # Manual mode with per-channel paths
>>> run_black_reference_subtraction(
...     in_path="raw/",
...     out_path="BlackRefSubtracted/",
...     br_auto_detect=False,
...     br_manual_paths={"C0": "path/to/BR_C0.nd2", "C1": "path/to/BR_C1.nd2"}
... )
"""

import contextlib
import csv
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile

from bfs2.io.remote_file_utils import get_file_extension
from bfs2.utils.channel_naming import parse_channel_index
from bfs2.utils.memory import HOST_RAM
from bfs2.utils.path_utils import win_safe_path
from bfs2.utils.tiff_writer import (
    as_zyx_shape,
    first_incomplete_tiff,
    tiff_series_shape,
    verified_existing_output,
)

from ..utils.debug_utils import log_array_operation, log_file_io, log_step

logger = logging.getLogger(__name__)


def _raw_yx_shape(path: str | Path) -> tuple[int, int]:
    """``(Y, X)`` of a raw TIFF, read from the header without decoding pixels.

    Equivalent to ``tifffile.imread(path).shape[-2:]`` (and to ``.shape`` for a
    2D image), but reads only the IFDs. Used once per scene, where decoding a
    full 3D stack to obtain two integers dominates the step.

    Raises:
        ValueError: If the file's series is not at least 2D.
    """
    with tifffile.TiffFile(str(path)) as tf:
        shape = tuple(int(n) for n in tf.series[0].shape)
    if len(shape) < 2:
        raise ValueError(
            f"Raw file {path} has shape {shape}; a 2D image or a (…, Y, X) stack is required "
            f"to size the black-reference crop. Re-export this scene as a 2D/3D TIFF."
        )
    return shape[-2], shape[-1]


def plan_inner_workers(batch_workers: int, cpu_workers: int) -> int:
    """Split ``cpu_workers`` across an outer pool of ``batch_workers`` threads.

    Preprocessing runs an *outer* pool (files/scenes) and an *inner* pool
    (timepoints within a file). To use the machine fully without a thread
    explosion, keep the product ``batch_workers * inner`` close to the user's
    ``cpu_workers`` budget:

    - ``batch_workers == 1`` (sequential per-file, or a single active scene):
      inner = ``cpu_workers`` (the full budget goes to the inner loop).
    - ``batch_workers > 1``: inner = ``cpu_workers // batch_workers``, so the
      total stays ~= ``cpu_workers`` instead of collapsing to 1 (the old guard,
      which starved the inner loop whenever any outer parallelism existed) or
      exploding to ``batch_workers * cpu_workers``.

    Always returns at least 1.
    """
    batch_workers = max(1, int(batch_workers))
    cpu_workers = max(1, int(cpu_workers))
    return max(1, cpu_workers // batch_workers)


# =============================================================================
# MODULE-LEVEL BR IMAGE CACHE
# =============================================================================
# Cache median-projected BR images keyed by file path to avoid reloading
# when processing multiple scenes from the same source file.
# Cache format: {br_file_path: {channel_name: np.ndarray, ...}}
_BR_IMAGE_CACHE: dict[str, dict[str, np.ndarray]] = {}


def get_cached_br_images(br_file_path: str) -> dict[str, np.ndarray] | None:
    """Get cached BR images for a file path if available.

    Parameters
    ----------
    br_file_path : str
        Path to the BR file

    Returns
    -------
    dict[str, np.ndarray] or None
        Cached BR channel map or None if not cached
    """
    return _BR_IMAGE_CACHE.get(br_file_path)


def cache_br_images(br_file_path: str, br_channel_map: dict[str, np.ndarray]) -> None:
    """Cache BR images for a file path.

    Parameters
    ----------
    br_file_path : str
        Path to the BR file
    br_channel_map : dict[str, np.ndarray]
        Mapping of channel names to median-projected BR images
    """
    _BR_IMAGE_CACHE[br_file_path] = br_channel_map.copy()
    logger.info(f"Cached BR images for: {br_file_path}")


def clear_br_cache() -> None:
    """Clear the BR image caches.

    The lock registry is deliberately NOT cleared. Dropping it races the
    ``setdefault`` in ``_br_load_lock``, and worse: a thread already holding the
    lock for a key keeps the old object while the next caller for that key gets
    a brand-new one, so both proceed at once — exactly what the registry exists
    to prevent. The locks are small and keyed by source identity, so keeping
    them costs nothing. The memo clears go under the same guard.
    """
    with _BR_LOCKS_GUARD:
        _BR_IMAGE_CACHE.clear()
        _BR_RAW_CACHE.clear()
    logger.info("Cleared BR image cache")


# The *uncropped* channel map straight from load_br_all_channels, plus a
# per-path lock. _BR_IMAGE_CACHE above holds the per-scene CROPPED map, so it
# cannot serve a different scene's crop; this memo holds the shared source.
#
# Without the lock, a cold cache is a thundering herd: every worker started by
# the parallel-scenes fan-out misses simultaneously and decodes the BR itself.
# Measured on a 25-scene run: 14 full nd2 loads instead of 1, ~2.4 GB each.
# Double-checked under the lock so exactly one worker pays, and the rest reuse.
_BR_RAW_CACHE: dict[str, dict[str, np.ndarray]] = {}
_BR_LOAD_LOCKS: dict[str, threading.Lock] = {}
_BR_LOCKS_GUARD = threading.Lock()


def _br_load_lock(key: str) -> threading.Lock:
    """Return the process-wide lock for one BR key (load, or QC reservation)."""
    with _BR_LOCKS_GUARD:
        return _BR_LOAD_LOCKS.setdefault(key, threading.Lock())


def _br_source_key(br_file) -> str:
    """Identity of a BR source: its path, plus size + mtime when stattable.

    Shared by the in-memory and on-disk caches so both invalidate together. A BR
    re-acquired or re-exported over an existing filename is a different image;
    keying on the path alone serves the previous acquisition's medians. A source
    that cannot be statted (remote URL, transient error) keys on the path, which
    is the long-standing behaviour.
    """
    key = str(br_file)
    try:
        stat = Path(br_file).stat()
    except (OSError, TypeError, ValueError):
        return key
    return f"{key}|{stat.st_size}|{stat.st_mtime_ns}"


def _load_br_all_channels_once(br_file, **kwargs) -> dict[str, np.ndarray]:
    """``load_br_all_channels``, computed once per BR source per process.

    Returns a private copy so callers can crop in place without disturbing the
    shared source.
    """
    key = _br_source_key(br_file)
    cached = _BR_RAW_CACHE.get(key)
    if cached is None:
        with _br_load_lock(key):
            # Re-check: another worker may have loaded it while we waited.
            cached = _BR_RAW_CACHE.get(key)
            if cached is None:
                cached = load_br_all_channels(br_file, **kwargs)
                _BR_RAW_CACHE[key] = cached
    return {name: img.copy() for name, img in cached.items()}


# Track which BR files have had SensorQC outputs saved to avoid duplicates
_BR_QC_SAVED: set[str] = set()


def mark_br_qc_saved(br_file_path: str) -> None:
    """Mark a BR file as having had QC outputs saved."""
    _BR_QC_SAVED.add(br_file_path)


def is_br_qc_saved(br_file_path: str) -> bool:
    """Check if QC outputs have already been saved for this BR file."""
    return br_file_path in _BR_QC_SAVED


def clear_br_qc_tracking() -> None:
    """Clear the BR QC tracking set."""
    _BR_QC_SAVED.clear()


# =============================================================================
# OPTIMIZED COMPRESSION SETTINGS
# =============================================================================
# Default compression: 'zstd' is faster than 'zlib' with similar compression ratio
# Fall back to 'lzw' if zstd codec not available
DEFAULT_COMPRESSION = "zstd"
# Level 1 = fastest with decent compression (~500-800 MB/s write)
# Level 3 = good balance (~200-400 MB/s write)
# Level 0 or None = no compression (~1-2 GB/s write, limited by Python/tifffile overhead)
DEFAULT_COMPRESS_LEVEL = 1  # Changed from 3 to 1 for faster writes


def get_best_compression() -> tuple[str, int | None]:
    """Get the best available compression method.

    Returns (compression_name, compression_level) tuple.
    Prefers zstd > lzw > zlib in order of speed.
    """
    try:
        import imagecodecs

        if hasattr(imagecodecs, "zstd_encode"):
            return ("zstd", 1)  # zstd level 1 is fastest with decent compression
    except ImportError:
        pass

    # LZW is faster than zlib and doesn't require imagecodecs
    return ("lzw", None)


# =============================================================================
# SENSOR DEGRADATION METRICS
# =============================================================================


def extract_microscope_name(filename: str) -> str:
    """Extract microscope name from filename.

    Looks for patterns like 'Nikon1', 'Nikon2', 'ZSD1', 'ZSD2', etc.

    Parameters
    ----------
    filename : str
        Filename or path to extract microscope name from

    Returns
    -------
    str
        Microscope name (e.g., 'Nikon1', 'ZSD2') or 'Unknown' if not found
    """
    # Match Nikon# or ZSD# patterns (case insensitive)
    match = re.search(r"(Nikon\d+|ZSD\d+)", filename, re.IGNORECASE)
    if match:
        return match.group(1)
    return "Unknown"


def extract_acquisition_date(file_path: Path) -> datetime | None:
    """Extract acquisition date from BR file metadata.

    Parameters
    ----------
    file_path : Path
        Path to BR file (ND2, CZI, or TIF)

    Returns
    -------
    datetime or None
        Acquisition date/time if found, None otherwise
    """
    suffix = file_path.suffix.lower()

    try:
        if suffix == ".nd2":
            try:
                from bioio import BioImage

                bio = BioImage(str(file_path))
                # Try to get acquisition date from metadata
                if hasattr(bio, "metadata") and bio.metadata:
                    meta = bio.metadata
                    # ND2 files often have 'date' in metadata
                    if hasattr(meta, "date"):
                        return meta.date
                    if isinstance(meta, dict):
                        for key in ["date", "acquisition_date", "Date", "AcquisitionDate"]:
                            if key in meta:
                                date_val = meta[key]
                                if isinstance(date_val, datetime):
                                    return date_val
                                if isinstance(date_val, str):
                                    # Try parsing common date formats
                                    for fmt in ["%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y/%m/%d %H:%M:%S"]:
                                        try:
                                            return datetime.strptime(date_val, fmt)
                                        except ValueError:
                                            continue
            except Exception as e:
                logger.debug(f"Could not extract date from ND2 via bioio: {e}")

            # Fallback: try nd2reader
            try:
                import nd2reader

                with nd2reader.ND2Reader(str(file_path)) as nd2:
                    if hasattr(nd2, "metadata") and "date" in nd2.metadata:
                        return nd2.metadata["date"]
            except Exception as e:
                logger.debug(f"Could not extract date from ND2 via nd2reader: {e}")

        elif suffix == ".czi":
            try:
                from bioio import BioImage

                bio = BioImage(str(file_path))
                if hasattr(bio, "metadata") and bio.metadata:
                    meta = bio.metadata
                    if isinstance(meta, dict):
                        # CZI files use 'AcquisitionDate' in OME metadata
                        for key in ["AcquisitionDate", "acquisition_date", "date"]:
                            if key in meta:
                                date_val = meta[key]
                                if isinstance(date_val, datetime):
                                    return date_val
            except Exception as e:
                logger.debug(f"Could not extract date from CZI: {e}")

        elif suffix in (".tif", ".tiff"):
            # Try to get date from TIFF metadata
            with tifffile.TiffFile(str(file_path)) as tif:
                if tif.pages:
                    page = tif.pages[0]
                    # Check for DateTime tag (TIFF tag 306)
                    if hasattr(page, "tags") and 306 in page.tags:
                        date_str = page.tags[306].value
                        try:
                            return datetime.strptime(date_str, "%Y:%m:%d %H:%M:%S")
                        except ValueError:
                            pass
                    # Check OME metadata
                    if tif.ome_metadata:
                        # OME-XML may contain acquisition date
                        import xml.etree.ElementTree as ET

                        try:
                            root = ET.fromstring(tif.ome_metadata)
                            for elem in root.iter():
                                if "AcquisitionDate" in elem.tag:
                                    date_str = elem.text
                                    if date_str:
                                        return datetime.fromisoformat(date_str.replace("Z", "+00:00"))
                        except Exception:
                            pass

    except Exception as e:
        logger.warning(f"Could not extract acquisition date from {file_path}: {e}")

    # Fallback: use file modification time
    try:
        mtime = file_path.stat().st_mtime
        return datetime.fromtimestamp(mtime)
    except OSError:
        return None


def calculate_sensor_metrics(br_image: np.ndarray, hot_pixel_threshold: float | None = None) -> dict[str, float]:
    """Calculate sensor degradation metrics from BR median projection.

    Parameters
    ----------
    br_image : np.ndarray
        2D median-projected black reference image
    hot_pixel_threshold : float, optional
        Threshold for hot pixel detection. If None, uses mean + 5*std.

    Returns
    -------
    dict
        Dictionary with sensor metrics:
        - mean: Mean intensity (dark current level)
        - median: Median intensity
        - std: Standard deviation (overall noise)
        - min: Minimum value
        - max: Maximum value
        - p99: 99th percentile (hot pixel severity)
        - p999: 99.9th percentile
        - hot_pixel_count: Number of pixels above threshold
        - hot_pixel_fraction: Fraction of hot pixels
        - row_noise_std: Std of row means (row-wise fixed pattern noise)
        - col_noise_std: Std of column means (column-wise fixed pattern noise)
    """
    # Flatten for scalar statistics
    flat = br_image.ravel().astype(np.float64)

    mean_val = float(np.mean(flat))
    std_val = float(np.std(flat))
    median_val = float(np.median(flat))

    # Hot pixel threshold
    if hot_pixel_threshold is None:
        hot_pixel_threshold = mean_val + 5 * std_val

    hot_pixel_count = int(np.sum(br_image > hot_pixel_threshold))
    total_pixels = br_image.size

    # Row and column noise (fixed pattern noise indicators)
    row_means = np.mean(br_image, axis=1)
    col_means = np.mean(br_image, axis=0)

    return {
        "mean": mean_val,
        "median": median_val,
        "std": std_val,
        "min": float(np.min(flat)),
        "max": float(np.max(flat)),
        "p99": float(np.percentile(flat, 99)),
        "p999": float(np.percentile(flat, 99.9)),
        "hot_pixel_count": hot_pixel_count,
        "hot_pixel_fraction": hot_pixel_count / total_pixels,
        "hot_pixel_threshold": hot_pixel_threshold,
        "row_noise_std": float(np.std(row_means)),
        "col_noise_std": float(np.std(col_means)),
    }


def save_sensor_metrics_csv(
    csv_path: Path,
    microscope_name: str,
    acquisition_date: datetime | None,
    channel: str,
    metrics: dict[str, float],
    br_file_path: str | Path,
    scene: str = "",
    append: bool = True,
) -> None:
    """Save sensor metrics to CSV file.

    Appends to existing CSV or creates new one with headers.

    Parameters
    ----------
    csv_path : Path
        Path to output CSV file
    microscope_name : str
        Microscope identifier (e.g., 'Nikon1', 'ZSD2')
    acquisition_date : datetime or None
        When the BR image was acquired
    channel : str
        Channel identifier (e.g., 'C0', 'C1')
    metrics : dict
        Metrics from calculate_sensor_metrics()
    br_file_path : Path
        Path to the BR file (for reference)
    scene : str
        Scene identifier (e.g., 'S0', 'S1') for multi-scene files
    append : bool
        If True, append to existing file; if False, overwrite
    """
    # Define column order
    columns = [
        "timestamp",
        "microscope",
        "acquisition_date",
        "scene",
        "channel",
        "br_file",
        "mean",
        "median",
        "std",
        "min",
        "max",
        "p99",
        "p999",
        "hot_pixel_count",
        "hot_pixel_fraction",
        "hot_pixel_threshold",
        "row_noise_std",
        "col_noise_std",
    ]

    # Prepare row data
    row = {
        "timestamp": datetime.now().isoformat(),
        "microscope": microscope_name,
        "acquisition_date": acquisition_date.isoformat() if acquisition_date else "",
        "scene": scene,
        "channel": channel,
        "br_file": _br_basename(br_file_path),
        **metrics,
    }

    # Check if file exists and has headers
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0

    mode = "a" if append and file_exists else "w"
    write_header = not file_exists or not append

    with open(csv_path, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# =============================================================================
# COLUMN PROFILE ANALYSIS FOR FPN DETECTION
# =============================================================================


def compute_column_profiles(stack: np.ndarray) -> np.ndarray:
    """Compute column-wise intensity profiles (mean along rows) for each Z-slice.

    This reveals Fixed Pattern Noise (FPN) as consistent column-to-column
    intensity variations that appear across all Z-slices.

    Parameters
    ----------
    stack : np.ndarray
        3D array (Z, Y, X) of image data

    Returns
    -------
    np.ndarray
        2D array (Z, X) of column profiles - mean intensity per column per Z-slice
    """
    # Mean along Y axis (axis=1) to get column profiles
    return np.mean(stack, axis=1).astype(np.float32)


def save_column_profile_tiff(
    profiles: np.ndarray,
    output_path: Path,
    channel: str,
    br_filename: str,
    scene_suffix: str = "",
) -> Path:
    """Save column profiles as a TIFF image.

    Parameters
    ----------
    profiles : np.ndarray
        2D array (Z, X) of column profiles
    output_path : Path
        Directory to save the TIFF
    channel : str
        Channel name for filename
    br_filename : str
        BR filename for prefix
    scene_suffix : str
        Scene suffix for filename (e.g., "_S0", "_S1")

    Returns
    -------
    Path
        Path to saved TIFF file
    """
    tiff_path = output_path / f"{br_filename}_{channel}_column_profiles{scene_suffix}.tif"
    tifffile.imwrite(win_safe_path(tiff_path), profiles.astype(np.float32))
    logger.info(f"Saved column profile TIFF: {tiff_path.name}")
    return tiff_path


def save_column_profile_video(
    profiles: np.ndarray,
    output_path: Path,
    channel: str,
    br_filename: str,
    fps: int = 10,
    scene_suffix: str = "",
) -> Path | None:
    """Save column profiles as an MP4 video with line plots.

    Creates a video showing the column profile (intensity vs column index)
    for each Z-slice, revealing FPN patterns.

    Parameters
    ----------
    profiles : np.ndarray
        2D array (Z, X) of column profiles
    output_path : Path
        Directory to save the video
    channel : str
        Channel name for filename
    br_filename : str
        BR filename for prefix
    fps : int, optional
        Frames per second, by default 10
    scene_suffix : str
        Scene suffix for filename (e.g., "_S0", "_S1")

    Returns
    -------
    Path or None
        Path to saved MP4 file, or None if matplotlib unavailable
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available, skipping column profile video")
        return None

    video_path = output_path / f"{br_filename}_{channel}_column_profiles{scene_suffix}.mp4"
    num_z, num_cols = profiles.shape

    # Calculate global y-axis range for consistent scaling
    y_min = np.min(profiles)
    y_max = np.max(profiles)
    y_margin = (y_max - y_min) * 0.1
    y_min -= y_margin
    y_max += y_margin

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 4), dpi=100)
    x_vals = np.arange(num_cols)

    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    frame_size = (fig.get_figwidth() * fig.dpi, fig.get_figheight() * fig.dpi)
    frame_size = (int(frame_size[0]), int(frame_size[1]))
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, frame_size)

    for z_idx in range(num_z):
        ax.clear()
        ax.plot(x_vals, profiles[z_idx], "b-", linewidth=0.5)
        ax.set_xlim(0, num_cols - 1)
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel("Column Index")
        ax.set_ylabel("Mean Intensity")
        ax.set_title(f"{br_filename} {channel} - Column Profile Z={z_idx + 1}/{num_z}")
        ax.grid(True, alpha=0.3)

        # Render to image (use buffer_rgba() for matplotlib 3.8+ compatibility)
        fig.canvas.draw()
        img_rgba = np.array(fig.canvas.buffer_rgba())  # Shape: (height, width, 4)
        img_rgb = img_rgba[:, :, :3]  # Strip alpha channel
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        writer.write(img_bgr)

    writer.release()
    plt.close(fig)
    logger.info(f"Saved column profile video: {video_path.name}")
    return video_path


def save_br_column_analysis(
    br_file: str | Path,
    br_channel_map: dict[str, np.ndarray],
    output_dir: Path,
    scene_index: int = 0,
    scene_suffix: str = "",
) -> dict[str, dict[str, Path]]:
    """Perform column profile analysis on BR images and save outputs.

    Analyzes each channel's BR median projection for FPN patterns.

    Parameters
    ----------
    br_file : Path
        Path to the original BR file
    br_channel_map : dict[str, np.ndarray]
        Mapping of channel names to median-projected BR images
    output_dir : Path
        Directory to save analysis outputs
    scene_index : int, optional
        Scene index for multi-scene files, by default 0
    scene_suffix : str
        Scene suffix for filenames (e.g., "_S0", "_S1")

    Returns
    -------
    dict[str, dict[str, Path]]
        Mapping of channel -> {tiff: path, video: path}
    """
    from bioio import BioImage

    br_filename = _br_stem(br_file)
    results = {}

    # Load full Z-stack for column profile analysis
    try:
        # A BR file is its own short acquisition and can be an ND2, so it is
        # subject to the same unfinalized-record failure as the raw stacks:
        # bioio routes ND2 through the `nd2` package, which refuses those files.
        nd2_reader = None
        if get_file_extension(str(br_file)) == "nd2":
            from bfs2.io.remote_file_utils import RemoteND2Reader

            nd2_reader = RemoteND2Reader(str(br_file))

        if nd2_reader is not None:
            bio = None
            scene_for_read = scene_index if scene_index < nd2_reader.num_scenes else 0
            meta_channel_names = list(nd2_reader.channels)

            def read_channel_zyx(idx: int) -> np.ndarray:
                return nd2_reader.read_zstack(t=0, c=idx, s=scene_for_read)
        else:
            bio = BioImage(str(br_file))
            bio.set_scene(bio.scenes[scene_index] if scene_index < len(bio.scenes) else bio.scenes[0])

            # Map channel names to their actual metadata index. Enumerating
            # br_channel_map (which can interleave named keys with "C0"/"C1"
            # index-fallback keys) does NOT yield the correct BioImage C index,
            # so resolve each name against the reader's channel_names.
            try:
                meta_channel_names = list(bio.channel_names) if bio.channel_names else []
            except Exception:
                meta_channel_names = []

            def read_channel_zyx(idx: int) -> np.ndarray:
                return bio.get_image_data("ZYX", C=idx, T=0)

        name_to_index = {name: idx for idx, name in enumerate(meta_channel_names)}

        for ch_name in br_channel_map:
            # Skip index-based keys (C0, C1) - only process named channels
            if ch_name.startswith("C") and ch_name[1:].isdigit():
                continue

            ch_idx = name_to_index.get(ch_name)
            if ch_idx is None:
                logger.warning(
                    f"Channel '{ch_name}' not found in BR metadata channels "
                    f"{meta_channel_names}; skipping column analysis for it."
                )
                continue

            try:
                # Read the resolved metadata channel index
                stack = read_channel_zyx(ch_idx)
                profiles = compute_column_profiles(stack)

                ch_results = {}

                # Save TIFF with scene suffix
                tiff_path = save_column_profile_tiff(profiles, output_dir, ch_name, br_filename, scene_suffix)
                if tiff_path:
                    ch_results["tiff"] = tiff_path

                # Save video with scene suffix
                video_path = save_column_profile_video(
                    profiles, output_dir, ch_name, br_filename, scene_suffix=scene_suffix
                )
                if video_path:
                    ch_results["video"] = video_path

                if ch_results:
                    results[ch_name] = ch_results

            except Exception as e:
                logger.warning(f"Failed to analyze column profiles for {ch_name}: {e}")

    except Exception as e:
        logger.warning(f"Failed to load BR file for column analysis: {e}")

    return results


# =============================================================================
# OPTIMIZED SUBTRACTION FUNCTIONS (CV2 SIMD SATURATING OPERATIONS)
# =============================================================================


def subtract_black_reference_inplace(
    raw_stack: np.ndarray, br_image: np.ndarray, out: np.ndarray | None = None
) -> np.ndarray:
    """Subtract 2D BR image from each Z-slice using cv2 saturating subtraction.

    Uses OpenCV's cv2.subtract which is SIMD-optimized (SSE/AVX) and performs
    saturating arithmetic in a single pass - values that would go negative
    are clamped to 0 automatically.

    If the BR image is larger than the raw stack (Y, X), it will be center-cropped
    to match. This handles the case where raw data was cropped but BR was not.

    Parameters
    ----------
    raw_stack : np.ndarray
        3D raw data (Z, Y, X) - typically uint16
    br_image : np.ndarray
        2D black reference (Y, X) - same dtype as raw_stack
    out : np.ndarray, optional
        Output array to write result into (same dtype as input).

    Returns
    -------
    np.ndarray
        3D subtracted data (Z, Y, X) in same dtype as input
    """
    if out is None:
        out = np.empty_like(raw_stack)

    # Validate sizes match (BR images should have been pre-cropped by run_black_reference_subtraction)
    raw_y, raw_x = raw_stack.shape[1], raw_stack.shape[2]
    br_y, br_x = br_image.shape[0], br_image.shape[1]

    if br_y != raw_y or br_x != raw_x:
        raise ValueError(
            f"BR image ({br_y}, {br_x}) does not match raw stack ({raw_y}, {raw_x}). "
            f"BR images should be pre-cropped before calling this function."
        )

    # cv2.subtract is SIMD-optimized and does saturating arithmetic
    # (underflow clamps to 0, overflow clamps to max) in a single pass
    for z in range(raw_stack.shape[0]):
        cv2.subtract(raw_stack[z], br_image, dst=out[z])

    return out


# Z-stacks whose output buffer would exceed this many bytes are subtracted and
# written z-chunk by z-chunk (see ``subtract_black_reference_streaming_write``),
# so a per-worker full (Z, Y, X) output buffer is never allocated alongside the
# input stack. Below the budget the single-shot path is kept (cheaper for the
# small volumes exercised by the unit tests).
_BR_STREAM_WRITE_BYTE_BUDGET = 1 * 1024**3
# Z-chunk used by the streaming subtract+write path.
_BR_STREAM_WRITE_Z_CHUNK = 64


def subtract_black_reference_streaming_write(
    raw_stack: np.ndarray,
    br_image: np.ndarray | int | None,
    out_path: Path | str,
    *,
    bigtiff: bool = True,
    compression: str | None = "zstd",
    compressionargs: dict | None = None,
    metadata: dict | None = None,
    z_chunk: int | None = None,
    photometric: str | None = "minisblack",
) -> None:
    """Subtract a 2D BR image (or a fixed offset) per Z-slice and write each slice straight to disk.

    Mirrors :func:`subtract_black_reference_inplace` (or :func:`subtract_pixel_offset_inplace`
    for an integer ``br_image``; ``None`` copies the planes) voxel-for-voxel -- same
    ``cv2.subtract`` saturating arithmetic, same dtype -- but never materializes a full
    ``(Z, Y, X)`` output buffer. ``raw_stack`` may be read lazily (a TiffZStack or a
    cropped view of one): it is read ``z_chunk`` planes at a time. The written volume reads
    back identical to ``imwrite(subtract_black_reference_inplace(raw_stack, br_image))``.
    """
    raw_y, raw_x = raw_stack.shape[1], raw_stack.shape[2]
    if isinstance(br_image, np.ndarray):
        br_y, br_x = br_image.shape[0], br_image.shape[1]
        if br_y != raw_y or br_x != raw_x:
            raise ValueError(
                f"BR image ({br_y}, {br_x}) does not match raw stack ({raw_y}, {raw_x}). "
                f"BR images should be pre-cropped before calling this function."
            )
        subtrahend: np.ndarray | None = br_image
    elif br_image is None:
        subtrahend = None
    else:
        # The same validation and scalar array as subtract_pixel_offset_inplace.
        if np.issubdtype(raw_stack.dtype, np.integer):
            info = np.iinfo(raw_stack.dtype)
            if not (info.min <= int(br_image) <= info.max):
                raise ValueError(
                    f"offset_value {br_image} is out of range for dtype "
                    f"{raw_stack.dtype} (valid range: {info.min}-{info.max})."
                )
        subtrahend = np.array([br_image], dtype=raw_stack.dtype)

    Z = int(raw_stack.shape[0])
    step = max(1, int(_BR_STREAM_WRITE_Z_CHUNK if z_chunk is None else z_chunk))

    def _subtracted_planes():
        # Yield Z-planes one at a time; tifffile consumes the generator and writes each
        # plane as a page of ONE uniform series (shape/dtype/metadata are supplied to the
        # single ``write`` call below, so no per-write shaped metadata is emitted and
        # ``imread`` returns the full (Z, Y, X) volume). ``cv2.subtract`` is the same
        # saturating arithmetic as ``subtract_black_reference_inplace``.
        for z0 in range(0, Z, step):
            chunk = raw_stack[z0 : z0 + step]
            for plane in chunk:
                yield plane if subtrahend is None else cv2.subtract(plane, subtrahend)

    with tifffile.TiffWriter(win_safe_path(out_path), bigtiff=bigtiff) as tw:
        tw.write(
            _subtracted_planes(),
            shape=(Z, raw_y, raw_x),
            dtype=raw_stack.dtype,
            photometric=photometric,
            compression=compression,
            compressionargs=compressionargs,
            metadata=metadata,
        )


def _streams_raw_stack(stack, cropped) -> bool:
    """Whether :func:`_open_raw_stack` reads ``stack`` lazily: a paged stack whose cropped output is over budget."""
    return bool(stack.paged and stack.shape[0] > 1 and int(cropped.nbytes) > _BR_STREAM_WRITE_BYTE_BUDGET)


def _raw_stack_reservation(path: Path, crop_region: dict[str, int] | None = None) -> int:
    """Host RAM one file holds while it is subtracted (and cropped to ``crop_region``), decided as
    :func:`_open_raw_stack` decides: input + output + encode buffers for a stack read whole, a few
    uncropped plane chunks for one it streams."""
    from bfs2.io.tiff_zstack import TiffZStack

    try:
        with TiffZStack(path) as stack:
            if _streams_raw_stack(stack, _crop_stack_to_region(stack, crop_region)):
                return 2 * _BR_STREAM_WRITE_Z_CHUNK * int(stack.plane_nbytes)
            return 3 * int(stack.nbytes)
    except Exception:
        return 0


def _with_ram_reserved(fn, path: Path, *args, crop_region: dict[str, int] | None = None):
    """Run ``fn(path, *args)`` holding the file's working set in the shared host-RAM budget,
    so the stage's workers never hold more than the budget at once. ``crop_region`` is the crop
    ``fn`` applies; it sizes the reservation and is not passed on."""
    with HOST_RAM.reserve(_raw_stack_reservation(Path(path), crop_region)):
        return fn(path, *args)


def _open_raw_stack(path: Path, crop_region: dict[str, int] | None, crop):
    """A raw stack to subtract from, read lazily when its cropped output would exceed
    ``_BR_STREAM_WRITE_BYTE_BUDGET`` (the streaming writer takes it either way).

    Returns ``(cropped lazy view, lazy stack)`` -- the caller closes the stack -- or
    ``(tifffile.imread(path), None)``, uncropped, exactly as before.
    """
    from bfs2.io.tiff_zstack import TiffZStack

    try:
        lazy = TiffZStack(path)
    except Exception:
        lazy = None
    if lazy is not None:
        cropped = crop(lazy, crop_region) if crop_region is not None else lazy
        if _streams_raw_stack(lazy, cropped):
            return cropped, lazy
        lazy.close()
    return tifffile.imread(str(path)), None


def subtract_pixel_offset_inplace(
    raw_stack: np.ndarray, offset_value: int, out: np.ndarray | None = None
) -> np.ndarray:
    """Subtract fixed pixel offset using cv2 saturating subtraction.

    Uses OpenCV's cv2.subtract which is SIMD-optimized and performs
    saturating arithmetic - values that would go negative are clamped to 0.

    Parameters
    ----------
    raw_stack : np.ndarray
        3D raw data (Z, Y, X) or 4D (T, Z, Y, X) - typically uint16
    offset_value : int
        Constant pixel offset to subtract
    out : np.ndarray, optional
        Output array to write result into (same dtype as input).

    Returns
    -------
    np.ndarray
        Offset-corrected data in same dtype and shape as input
    """
    if out is None:
        out = np.empty_like(raw_stack)

    # Validate the offset fits the stack dtype before casting, so an
    # out-of-range value raises a clear error instead of NumPy's OverflowError.
    if np.issubdtype(raw_stack.dtype, np.integer):
        info = np.iinfo(raw_stack.dtype)
        if not (info.min <= offset_value <= info.max):
            raise ValueError(
                f"offset_value {offset_value} is out of range for dtype "
                f"{raw_stack.dtype} (valid range: {info.min}-{info.max})."
            )

    # Create scalar array for cv2.subtract (must match dtype)
    offset_arr = np.array([offset_value], dtype=raw_stack.dtype)

    # cv2.subtract treats the trailing axis as channels, so it must be called
    # per 2D (Y, X) slice (a single call on a 3D/4D array raises a size
    # mismatch). Iterate over the leading dimensions.
    if raw_stack.ndim == 3:
        for z in range(raw_stack.shape[0]):
            cv2.subtract(raw_stack[z], offset_arr, dst=out[z])
    elif raw_stack.ndim == 4:
        for t in range(raw_stack.shape[0]):
            for z in range(raw_stack.shape[1]):
                cv2.subtract(raw_stack[t, z], offset_arr, dst=out[t, z])
    else:
        # 2D case
        cv2.subtract(raw_stack, offset_arr, dst=out)

    return out


def crop_br_to_region(
    br_image: np.ndarray,
    crop_region: dict[str, int] | None,
) -> np.ndarray:
    """Crop BR image to match a specific sensor region.

    Used when different scenes have different crop regions on the sensor.
    The BR image must be cropped to the same region as the raw data.

    Parameters
    ----------
    br_image : np.ndarray
        Full BR image (Y, X) or already partially cropped
    crop_region : dict or None
        Dict with keys: crop_y_min, crop_y_max, crop_x_min, crop_x_max
        Values are pixel coordinates on the full sensor.
        If None, returns br_image unchanged.

    Returns
    -------
    np.ndarray
        Cropped BR image matching the scene's sensor region
    """
    if crop_region is None:
        return br_image

    y_min = int(crop_region.get("crop_y_min", 0))
    y_max = int(crop_region.get("crop_y_max", br_image.shape[0]))
    x_min = int(crop_region.get("crop_x_min", 0))
    x_max = int(crop_region.get("crop_x_max", br_image.shape[1]))

    # Validate bounds
    y_max = min(y_max, br_image.shape[0])
    x_max = min(x_max, br_image.shape[1])
    y_min = max(0, y_min)
    x_min = max(0, x_min)

    return br_image[y_min:y_max, x_min:x_max]


def center_crop_br(br_image: np.ndarray, target_y: int, target_x: int) -> np.ndarray:
    """Center-crop a full-FOV BR image to ``(target_y, target_x)``. Used when a scene has no explicit
    crop_region (its 3D-bbox crop box was not frozen into the file list): the cached BR is the full
    camera FOV, so match it to the raw's cropped dims by center-cropping. Returns ``br_image``
    unchanged when it already matches; raises when the BR is smaller than the target."""
    br_y, br_x = br_image.shape[0], br_image.shape[1]
    if br_y == target_y and br_x == target_x:
        return br_image
    if br_y < target_y or br_x < target_x:
        raise ValueError(f"BR ({br_y},{br_x}) is smaller than raw crop ({target_y},{target_x}); cannot center-crop.")
    y_off = (br_y - target_y) // 2
    x_off = (br_x - target_x) // 2
    return br_image[y_off : y_off + target_y, x_off : x_off + target_x]


def read_channel_from_metadata(file_path: Path) -> str:
    """Read channel index from file metadata.

    Parameters
    ----------
    file_path : Path
        Path to BR file (ND2/CZI/TIF)

    Returns
    -------
    str
        Channel identifier in "C{i}" format (e.g., "C0", "C1")

    Raises
    ------
    ValueError
        If channel metadata cannot be read or format is unsupported
    """
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()

    # First try to extract channel from filename pattern (most reliable for BR files)
    # BR files are typically named like: sample_C0_BR.nd2, sample_BR_C1.tif, etc.
    # Use a pattern that matches C followed by digits at word boundaries
    ch_idx = parse_channel_index(file_path.name)
    if ch_idx is not None:
        return f"C{ch_idx}"

    # If filename doesn't contain channel info, try to read from metadata
    try:
        if suffix == ".nd2":
            # BR files typically contain a single channel, and the answer here
            # does not depend on the file at all -- this used to open it with
            # BioImage purely to "validate", which failed the whole detection
            # for an ND2 whose experiment record never finalized while changing
            # nothing about the result.
            return "C0"

        elif suffix == ".czi":
            # Use CZIReader (pylibczirw) for CZI files
            try:
                from bfs2.io.czi_reader import CZIReader

                with CZIReader(str(file_path)):  # Validate file can be opened
                    # BR files typically contain a single channel
                    return "C0"
            except ImportError as e:
                raise ValueError("pylibczirw not available for CZI files") from e

        elif suffix in [".tif", ".tiff"]:
            # Use tifffile for TIFF files - validate file can be opened
            with tifffile.TiffFile(str(file_path)):
                # BR files typically contain a single channel
                return "C0"

        else:
            raise ValueError(f"Unsupported file format: {suffix}")

    except Exception as e:
        logger.warning(f"Could not read channel metadata from {file_path}: {e}")
        # Ultimate fallback
        logger.warning(f"Defaulting to C0 for {file_path.name}")
        return "C0"


def find_black_reference_files(input_dir: Path, pattern: str = "*_BR*") -> dict[str, Path]:
    """Auto-detect black reference files matching raw file format.

    Searches for files with "_BR" suffix and reads their metadata to extract
    channel information. Returns a mapping of channel names (C0, C1, etc.)
    to BR file paths.

    Parameters
    ----------
    input_dir : Path
        Directory containing raw files and BR files
    pattern : str, optional
        Glob pattern for BR files, by default "*_BR*"

    Returns
    -------
    Dict[str, Path]
        Mapping of channel names (e.g., "C0") to BR file paths

    Raises
    ------
    FileNotFoundError
        If no BR files are found
    """
    input_dir = Path(input_dir)

    # Search for BR files with supported extensions
    supported_exts = [".nd2", ".czi", ".tif", ".tiff"]
    br_files: list[Path] = []

    for ext in supported_exts:
        br_files.extend(input_dir.glob(f"{pattern}{ext}"))
        br_files.extend(input_dir.glob(f"{pattern}{ext.upper()}"))

    if not br_files:
        raise FileNotFoundError(f"No black reference files found in {input_dir} with pattern '{pattern}'")

    logger.info(f"Found {len(br_files)} BR file(s): {[f.name for f in br_files]}")

    # Read metadata to map channels
    channel_map: dict[str, Path] = {}
    for br_file in br_files:
        try:
            channel = read_channel_from_metadata(br_file)
            if channel in channel_map:
                logger.warning(
                    f"Duplicate BR file for {channel}: {br_file.name} (previous: {channel_map[channel].name})"
                )
            channel_map[channel] = br_file
            logger.info(f"  {br_file.name} -> {channel}")
        except Exception as e:
            logger.error(f"Failed to read metadata from {br_file.name}: {e}")
            continue

    if not channel_map:
        raise ValueError("No valid BR files with readable metadata found")

    return channel_map


# Y-band height for the chunked median projection (P15). Each band holds only
# a ``(Z, _BR_MEDIAN_Y_BAND, X)`` sub-stack instead of the full ``(Z, Y, X)``
# mosaic while producing a result identical to ``np.median(full_stack, axis=0)``
# — the per-pixel median over Z is independent per ``(y, x)``, so banding the
# work along Y changes no output value.
_BR_MEDIAN_Y_BAND = 512


def _zmedian_project_in_bands(read_band, height: int, y_band: int | None = None) -> np.ndarray:
    """Per-pixel median over Z, computed band-by-band along Y.

    ``read_band(y0, y1)`` must return the ``(Z, y1 - y0, X)`` sub-stack for rows
    ``[y0, y1)``. The result equals ``np.median(full_stack, axis=0).astype(dtype)``
    exactly: the median along Z is computed independently per pixel, so splitting
    the work into Y-bands never changes any output value while keeping only one
    band of the stack resident at a time.
    """
    height = int(height)
    step = max(1, int(_BR_MEDIAN_Y_BAND if y_band is None else y_band))
    out: np.ndarray | None = None
    for y0 in range(0, height, step):
        y1 = min(height, y0 + step)
        band = np.asarray(read_band(y0, y1))
        med = np.median(band, axis=0).astype(band.dtype)
        if out is None:
            out = np.empty((height, med.shape[1]), dtype=band.dtype)
        out[y0:y1] = med
        del band, med
    if out is None:
        raise ValueError("_zmedian_project_in_bands: height must be > 0")
    return out


def median_project_stack(file_path: str | Path, scene_index: int = 0) -> np.ndarray:
    """Load file and median-project Z-stack to 2D.

    Always uses scene_index=0 for BR files (single scene acquisitions).
    Handles ND2, CZI, and TIF formats.

    Parameters
    ----------
    file_path : Path
        Path to BR file (ND2/CZI/TIF)
    scene_index : int, optional
        Scene index to load (always 0 for BR files), by default 0

    Returns
    -------
    np.ndarray
        2D median-projected image (Y, X) in original dtype

    Raises
    ------
    ValueError
        If file format is unsupported or file cannot be read
    """
    _is_local = "://" not in str(file_path)
    file_path = Path(file_path)

    if _is_local and not file_path.exists():
        raise FileNotFoundError(
            f"Black reference file not found: {file_path}\n"
            f"Check that the BR path is correct and the file is accessible."
        )

    suffix = file_path.suffix.lower()

    logger.info(f"Median-projecting {file_path.name} (scene={scene_index})")

    try:
        if suffix == ".nd2":
            from bfs2.io.remote_file_utils import RemoteND2Reader

            reader = RemoteND2Reader(str(file_path))
            # read_zstack returns (Z, Y, X) with proper dimension handling
            stack = reader.read_zstack(t=0, c=0, s=scene_index)
            median_img = np.median(stack, axis=0).astype(stack.dtype)
            return median_img

        elif suffix == ".czi":
            # Use CZIReader (pylibczirw) for CZI
            from bfs2.io.czi_reader import CZIReader

            with CZIReader(str(file_path)) as czi:
                height, width = czi.scene_shape(scene_index)

                # Read the Z-stack in Y-bands so the full (Z, Y, X) mosaic is never
                # materialized before ``np.median`` (P15). The banded per-pixel
                # Z-median is identical to projecting the whole stack. If the reader
                # can't do bounding-box region reads, fall back to a single full
                # read so behavior is preserved on older/edge CZIs.
                try:

                    def _read_czi_band(y0: int, y1: int) -> np.ndarray:
                        return czi.read_zstack(t=0, c=0, s=scene_index, crop=(0, czi.num_z, y0, y1, 0, width))

                    return _zmedian_project_in_bands(_read_czi_band, height)
                except MemoryError:
                    # The banded read exists to avoid materializing the whole
                    # (Z, Y, X) stack (P15); falling back to a full read after
                    # an allocation failure would only ask for more memory.
                    raise
                except Exception as band_err:
                    logger.warning(
                        f"Banded CZI median read failed ({band_err}); "
                        f"falling back to full-stack read for {file_path.name}"
                    )
                    stack = czi.read_zstack(t=0, c=0, s=scene_index)  # Read first channel
                    return np.median(stack, axis=0).astype(stack.dtype)

        elif suffix in [".tif", ".tiff"]:
            # Use tifffile for TIFF
            with tifffile.TiffFile(str(file_path)) as tif:
                # Read all pages as Z-stack
                stack = tif.asarray()

                # Handle different shapes
                if stack.ndim == 2:
                    # Already 2D, no projection needed
                    return stack
                elif stack.ndim == 3:
                    # ZYX or TYX, median along first axis
                    median_img = np.median(stack, axis=0).astype(stack.dtype)
                    return median_img
                elif stack.ndim == 4:
                    # TZYX or CZYX, take first and median
                    median_img = np.median(stack[0], axis=0).astype(stack.dtype)
                    return median_img
                else:
                    raise ValueError(f"Unexpected TIFF shape: {stack.shape}")

        else:
            raise ValueError(f"Unsupported file format: {suffix}")

    except Exception as e:
        raise ValueError(f"Failed to median-project {file_path.name}: {e}") from e


def _bool_param(params: dict | None, name: str, default: bool) -> bool:
    """Read a boolean param, coercing the CSV's string values.

    ``params.get(name, False)`` returns the string ``"False"`` for a disabled
    flag, which is truthy -- so these switches could not be turned off.
    """
    from bfs2.config.params_io import get_param

    if not params:
        return default
    return bool(get_param(params, name, default))


def _br_cache_dir(params_dict: dict[str, Any] | None) -> Path | None:
    """Project-level ``cache/`` dir for BR medians, or None when unknown.

    ``load_br_all_channels`` only consults its disk cache when handed a
    directory; the BR-subtraction path never passed one, so the cache was
    written by one code path and read by none.
    """
    root = (params_dict or {}).get("project_root")
    if not root:
        return None
    try:
        return Path(str(root)) / "cache"
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return None


def _br_cache_path(file_path: Path, cache_dir: Path) -> Path:
    """Disk-cache path for one BR file's median map.

    The readable stem is kept for greppability, but a short digest is appended.
    It covers the canonical path AND the source's size + mtime:

    - two different BR files can share a stem (the same ``br_<date>.nd2`` under
      different plate folders, a local copy vs the UNC original), and without
      the path they would silently share one cache entry;
    - a BR re-acquired or re-exported to the SAME path is a different image, and
      a path-only key would serve the previous acquisition's medians forever —
      a silently wrong background subtracted from every file in the run.

    A source whose stat is unreadable (remote URL, transient error) keys on the
    path alone, as before: no staleness signal is available, and refusing to
    cache would be worse than the pre-existing behaviour.
    """
    digest = hashlib.sha1(_br_source_key(file_path).encode("utf-8", "replace")).hexdigest()[:8]
    return cache_dir / f"br_median_{file_path.stem}_{digest}.npz"


def _load_br_from_disk_cache(cache_file: Path) -> dict[str, np.ndarray] | None:
    """Load cached BR median images from an .npz file, or None on miss/error."""
    if not cache_file.exists():
        return None
    try:
        with np.load(cache_file) as data:
            result = {key: data[key] for key in data.files}
        logger.info(f"Loaded BR medians from disk cache: {cache_file.name} ({len(result)} channels)")
        return result
    except Exception as e:
        logger.warning(f"Failed to load BR cache {cache_file}: {e}")
        return None


def _save_br_to_disk_cache(cache_file: Path, br_map: dict[str, np.ndarray]) -> None:
    """Save BR median images to an .npz file, atomically.

    Every row of a batch shares one cache file (keyed on the BR file's stem), so
    once files are processed concurrently there are N writers on one path. A
    plain ``np.savez`` truncates and refills, which leaves a window where a
    reader sees a half-written archive — and, worse, leaves a truncated file on
    disk if the process dies mid-write, poisoning every later run until it is
    overwritten. Writing to a temp file in the same directory and moving it into
    place with :func:`os.replace` makes the swap atomic, so a reader sees either
    the whole old archive or the whole new one.
    """
    tmp_name: str | None = None
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        # np.savez appends .npz unless the target already ends with it, so the
        # temp file carries the suffix explicitly to keep the name predictable.
        tmp_fd, tmp_name = tempfile.mkstemp(
            prefix=f".{cache_file.stem}.", suffix=".npz", dir=win_safe_path(cache_file.parent)
        )
        os.close(tmp_fd)
        np.savez(win_safe_path(tmp_name), **br_map)
        os.replace(win_safe_path(tmp_name), win_safe_path(cache_file))
        tmp_name = None
        logger.info(f"Saved BR medians to disk cache: {cache_file.name} ({len(br_map)} channels)")
    except Exception as e:
        logger.warning(f"Failed to save BR cache {cache_file}: {e}")
    finally:
        if tmp_name:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)


def _br_basename(p: str | Path) -> str:
    """Basename of a local Path or a remote URL (URL-safe; no Path() mangling)."""
    if isinstance(p, Path):
        return p.name
    return str(p).split("?")[0].rstrip("/").rsplit("/", 1)[-1].rsplit("\\", 1)[-1]


def _br_stem(p: str | Path) -> str:
    """Filename stem of a local Path or a remote URL."""
    if isinstance(p, Path):
        return p.stem
    name = _br_basename(p)
    return name[: name.rfind(".")] if "." in name else name


def load_br_all_channels(
    file_path: str | Path,
    scene_index: int = 0,
    cache_dir: Path | None = None,
) -> dict[str, np.ndarray]:
    """Load BR file and median-project channels, returning dict keyed by channel name.

    Extracts channel names from file metadata (e.g., "488", "640") and returns
    a dict mapping each channel name to its median-projected 2D image.

    When ``cache_dir`` is provided, pre-computed median images are saved as
    ``br_median_<stem>.npz`` so that subsequent calls skip the expensive
    full-volume read + median computation.

    Parameters
    ----------
    file_path : Path
        Path to BR file (ND2/CZI/TIF)
    scene_index : int, optional
        Scene index to load (always 0 for BR files), by default 0
    cache_dir : Path or None, optional
        Directory to store/load cached median images. When None, no disk
        caching is performed.

    Returns
    -------
    dict[str, np.ndarray]
        Mapping of channel names to median-projected 2D images (Y, X)
    """
    from bfs2.io.remote_file_utils import is_remote_url

    remote = is_remote_url(file_path)
    if not remote:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(
                f"Black reference file not found: {file_path}\n"
                f"Check that the BR path is correct and the file is accessible."
            )

    # Check disk cache first (local BR only — remote reads stream in place)
    if cache_dir is not None and not remote:
        # Path(): guarded by `not remote` just above, and _br_cache_path
        # needs .stem.
        cache_file = _br_cache_path(Path(file_path), cache_dir)
        cached = _load_br_from_disk_cache(cache_file)
        if cached is not None:
            return cached

    suffix = _br_basename(file_path).rsplit(".", 1)[-1].lower() if "." in _br_basename(file_path) else ""

    logger.info(f"Loading BR file with all channels: {_br_basename(file_path)}")

    if suffix == "nd2":
        from bfs2.io.remote_file_utils import RemoteND2Reader

        reader = RemoteND2Reader(str(file_path))
        n_channels = reader.num_channels
        channel_names = reader.channels if reader.channels else [f"C{i}" for i in range(n_channels)]

        logger.info(
            f"  RemoteND2Reader: {reader.num_timepoints}T x {n_channels}C x "
            f"{reader.num_z}Z x {reader.height}Y x {reader.width}X"
        )
        logger.info(f"  Found {n_channels} channel(s): {channel_names}")

        result = {}
        for c_idx, ch_name in enumerate(channel_names):
            # read_zstack returns (Z, Y, X) — proper dimension handling
            stack = reader.read_zstack(t=0, c=c_idx, s=scene_index)
            median_img = np.median(stack, axis=0).astype(stack.dtype)
            result[ch_name] = median_img
            logger.info(f"    {ch_name}: {median_img.shape} {median_img.dtype}")

    else:
        # For other formats, fallback to single channel
        median_img = median_project_stack(file_path, scene_index)
        result = {"C0": median_img}

    # Save to disk cache for next time (local BR only; cache_file is unset for remote)
    if cache_dir is not None and not remote:
        _save_br_to_disk_cache(cache_file, result)

    return result


def subtract_black_reference(raw_stack: np.ndarray, br_image: np.ndarray) -> np.ndarray:
    """Subtract 2D BR image from each Z-slice of raw stack.

    Performs dtype-safe subtraction with clipping to prevent underflow.

    Parameters
    ----------
    raw_stack : np.ndarray
        3D raw data (Z, Y, X)
    br_image : np.ndarray
        2D black reference (Y, X)

    Returns
    -------
    np.ndarray
        3D subtracted data (Z, Y, X) in same dtype as input
    """
    # Delegate to the cv2 saturating in-place implementation, which produces
    # identical clamped-to-0 results without upcasting the whole stack to
    # float32 (avoids the large transient RAM allocation). br_image is cast to
    # the stack dtype so cv2 saturating subtraction matches the old clip-to-0.
    br_same = br_image.astype(raw_stack.dtype, copy=False)
    out = np.empty_like(raw_stack)
    return subtract_black_reference_inplace(raw_stack, br_same, out=out)


def get_br_for_channel(
    br_channel_map: dict[str, np.ndarray],
    channel_idx: int,
    meta_channels: list[str],
    vol_shape: tuple[int, int],
) -> np.ndarray | None:
    """Match a channel index to its 2D BR image from the name-keyed map, center-cropped to
    ``vol_shape``. Tries the channel NAME (e.g. "488"), then a partial match, then ``C{idx}``,
    then the sole image for a single-channel BR file. Returns ``None`` when nothing matches.

    Shared by the GUI crop preview and the headless batch crop so both subtract the identical
    per-channel dark frame."""
    ch_name = meta_channels[channel_idx] if 0 <= channel_idx < len(meta_channels) else f"C{channel_idx}"
    br_image = br_channel_map.get(ch_name)
    if br_image is None:
        for br_key, br_val in br_channel_map.items():
            if ch_name in br_key or br_key in ch_name:
                br_image = br_val
                break
    if br_image is None:
        idx_key = f"C{channel_idx}"
        if idx_key in br_channel_map:
            br_image = br_channel_map[idx_key]
        elif len(br_channel_map) == 1:
            br_image = next(iter(br_channel_map.values()))
    if br_image is None:
        return None
    vol_y, vol_x = vol_shape
    br_y, br_x = br_image.shape[0], br_image.shape[1]
    if br_y != vol_y or br_x != vol_x:
        # Centre-cropping only makes sense when the BR is at least as large as
        # the volume on BOTH axes. A smaller axis gives a negative offset, and
        # ``br[-450 : -450 + 1400]`` does not raise — Python counts from the end
        # and hands back a silently wrong 450-row array. The caller then failed
        # with "BR images should be pre-cropped", which points at the wrong
        # thing: the BR was not too big, it was too small.
        if br_y < vol_y or br_x < vol_x:
            raise ValueError(
                f"Black reference ({br_y}x{br_x}) is smaller than the volume ({vol_y}x{vol_x}) "
                f"on at least one axis, so it cannot be centre-cropped to match.\n"
                f"This usually means the BR was acquired in a different geometry than the data — "
                f"a raw lattice BR (camera frames, pre-deskew) cannot be applied to deskewed or "
                f"stitched volumes.\n"
                f"Either acquire/process a BR in the same geometry as the input, or disable black-"
                f"reference subtraction for this dataset."
            )
        y_off = (br_y - vol_y) // 2
        x_off = (br_x - vol_x) // 2
        br_image = br_image[y_off : y_off + vol_y, x_off : x_off + vol_x]
    return br_image


def _subtract_br_streamed(
    raw_file: Path,
    raw_stack,
    br_image: np.ndarray,
    output_file: Path,
    bigtiff: bool,
    compression: str | None,
    compress_level: int | None,
    debug_mode: bool,
    t_start: float,
) -> tuple[str, str]:
    """The streaming branch of :func:`process_single_file` for a lazily read (cropped) stack."""
    if compression is None:
        compression, compress_level = get_best_compression()
    if compression in ("zstd", "zlib") and compress_level is not None:
        compressionargs: dict | None = {"level": compress_level}
    else:
        compressionargs = None
    log_step(f"Streaming BR subtract+write (lazy read): {output_file.name}", debug_mode)
    subtract_black_reference_streaming_write(
        raw_stack,
        br_image,
        output_file,
        bigtiff=bigtiff,
        compression=compression if compression != "none" else None,
        compressionargs=compressionargs,
        metadata={"axes": "ZYX"},
    )
    log_step(f"Total processing time: {time.time() - t_start:.2f}s", debug_mode)
    return ("success", f"Processed {raw_file.name}")


def process_single_file(
    raw_file: Path,
    output_dir: Path,
    in_path: Path,
    br_channel_map: dict[str, np.ndarray],
    skip_if_exists: bool = False,
    bigtiff: bool = True,
    compression: str | None = None,
    compress_level: int | None = None,
    debug_mode: bool = False,
    channel_name_map: dict[str, str] | None = None,
    crop_region: dict[str, int] | None = None,
) -> tuple[str, str]:
    """Process a single raw file with BR subtraction.

    Parameters
    ----------
    raw_file : Path
        Path to raw TIFF file
    output_dir : Path
        Output directory for subtracted file
    in_path : Path
        Input directory (for preserving relative paths)
    br_channel_map : Dict[str, np.ndarray]
        Mapping of channel names to median-projected BR images.
        Keys can be either channel indices ("C0", "C1") or actual channel names ("488", "640").
    skip_if_exists : bool, optional
        Skip if output file already exists, by default False
    bigtiff : bool, optional
        Use BigTIFF format, by default True
    compression : str, optional
        Compression method. If None, uses best available (zstd > lzw > zlib).
    compress_level : int, optional
        Compression level. If None, uses optimal default for compression type.
    debug_mode : bool, optional
        Enable verbose debug logging with wall-clock timestamps, by default False
    channel_name_map : dict[str, str], optional
        Mapping from channel indices to names (e.g., {"C0": "488", "C1": "640"}).
        Used when BR images are keyed by actual channel names instead of indices.
    crop_region : dict[str, int], optional
        Scene's crop region on the sensor with keys: crop_y_min, crop_y_max,
        crop_x_min, crop_x_max. When provided, raw data is cropped to the same
        sensor region as the BR image (sensor noise is position-dependent).

    Returns
    -------
    Tuple[str, str]
        (status, message) - status is "success", "skipped", or "failed"
    """
    try:
        log_step(f"Processing BR subtraction: {raw_file.name}", debug_mode)

        # Extract channel index from filename (e.g., _C0_, _C1_)
        ch_from_name = parse_channel_index(raw_file.name)
        if ch_from_name is None:
            return ("failed", f"Cannot extract channel from filename: {raw_file.name}")

        channel_idx = f"C{ch_from_name}"
        log_step(f"Detected channel index: {channel_idx}", debug_mode)

        # Determine the BR lookup key - try channel name first, then index
        br_key = None

        # If we have a channel name map, translate index to name
        if channel_name_map and channel_idx in channel_name_map:
            channel_name = channel_name_map[channel_idx]
            log_step(f"Mapped {channel_idx} -> {channel_name}", debug_mode)

            # Check if BR is keyed by channel name
            if channel_name in br_channel_map:
                br_key = channel_name
                log_step(f"Found BR for channel name: {channel_name}", debug_mode)

        # Fall back to channel index if name lookup didn't work
        if br_key is None and channel_idx in br_channel_map:
            br_key = channel_idx
            log_step(f"Using BR by channel index: {channel_idx}", debug_mode)

        # Check if we found a BR image
        if br_key is None:
            available = list(br_channel_map.keys())
            channel_desc = channel_name_map.get(channel_idx, channel_idx) if channel_name_map else channel_idx
            return ("failed", f"No BR image for {channel_idx} ({channel_desc}). Available: {available}")

        br_image = br_channel_map[br_key]

        # Output path - preserve directory structure relative to in_path
        relative_path = raw_file.relative_to(in_path)
        output_file = output_dir / relative_path

        # Create output subdirectories if needed
        output_file.parent.mkdir(parents=True, exist_ok=True)

        if skip_if_exists and verified_existing_output(output_file, _expected_output_shape(raw_file, crop_region)):
            return ("skipped", f"Output exists: {output_file.name}")

        # Get best compression if not specified
        if compression is None:
            compression, compress_level = get_best_compression()

        t_start = time.time()

        log_step(f"Loading raw TIFF: {raw_file.name}", debug_mode)
        # A stack whose output takes the streaming writer is read lazily, plane chunk by
        # plane chunk, instead of whole; the crop below is then a lazy view.
        raw_stack, lazy = _open_raw_stack(raw_file, crop_region, _crop_stack_to_region)
        if lazy is not None:
            with lazy:
                return _subtract_br_streamed(
                    raw_file,
                    raw_stack,
                    br_image,
                    output_file,
                    bigtiff,
                    compression,
                    compress_level,
                    debug_mode,
                    t_start,
                )
        file_size_mb = raw_file.stat().st_size / (1024**2)
        log_file_io("Read", raw_file, file_size_mb, time.time() - t_start, debug_mode)
        log_array_operation("Loaded raw stack", raw_stack.shape, str(raw_stack.dtype), None, debug_mode)

        # Ensure 3D
        if raw_stack.ndim == 2:
            raw_stack = raw_stack[np.newaxis, :, :]
            log_step(f"Expanded 2D to 3D: {raw_stack.shape}", debug_mode)
        elif raw_stack.ndim != 3:
            return ("failed", f"Unexpected raw stack shape: {raw_stack.shape}")

        # Crop raw data to same sensor region as BR (sensor noise is position-dependent).
        # Skip if raw was already cropped during extraction (e.g., Raw_Crop directory).
        if crop_region is not None:
            expected_y = int(crop_region.get("crop_y_max", raw_stack.shape[1])) - int(crop_region.get("crop_y_min", 0))
            expected_x = int(crop_region.get("crop_x_max", raw_stack.shape[2])) - int(crop_region.get("crop_x_min", 0))
            if raw_stack.shape[1] == expected_y and raw_stack.shape[2] == expected_x:
                log_step(
                    f"Raw data already cropped to ({expected_y},{expected_x}) — skipping crop",
                    debug_mode,
                )
            else:
                y_min = int(crop_region.get("crop_y_min", 0))
                y_max = int(crop_region.get("crop_y_max", raw_stack.shape[1]))
                x_min = int(crop_region.get("crop_x_min", 0))
                x_max = int(crop_region.get("crop_x_max", raw_stack.shape[2]))
                y_max = min(y_max, raw_stack.shape[1])
                x_max = min(x_max, raw_stack.shape[2])
                y_min = max(0, y_min)
                x_min = max(0, x_min)
                original_shape = raw_stack.shape
                raw_stack = raw_stack[:, y_min:y_max, x_min:x_max]
                log_step(
                    f"Cropped raw data from {original_shape} to {raw_stack.shape} using scene crop region",
                    debug_mode,
                )

        # Prepare compression args
        if compression == "zstd" and compress_level is not None:
            compressionargs = {"level": compress_level}
        elif compression == "zlib" and compress_level is not None:
            compressionargs = {"level": compress_level}
        else:
            compressionargs = None
        write_compression = compression if compression != "none" else None

        # Subtract + write. For large stacks, stream z-chunks straight to disk
        # so a full (Z, Y, X) output buffer is never allocated alongside the
        # input stack (peak host RAM ~= input + one chunk instead of 2x stack
        # per worker). The streamed file reads back identical to the single-shot
        # subtract+imwrite path. Small stacks keep the single-shot path.
        t_sub = time.time()
        t_write = time.time()
        log_step(f"Subtracting BR image (shape={br_image.shape})", debug_mode)
        if int(getattr(raw_stack, "nbytes", 0)) > _BR_STREAM_WRITE_BYTE_BUDGET:
            log_step(f"Streaming BR subtract+write: {output_file.name}", debug_mode)
            subtract_black_reference_streaming_write(
                raw_stack,
                br_image,
                output_file,
                bigtiff=bigtiff,
                compression=write_compression,
                compressionargs=compressionargs,
                metadata={"axes": "ZYX"},
            )
            log_array_operation(
                "BR subtraction complete (streamed)",
                raw_stack.shape,
                str(raw_stack.dtype),
                time.time() - t_sub,
                debug_mode,
            )
        else:
            subtracted = subtract_black_reference_inplace(raw_stack, br_image)
            log_array_operation(
                "BR subtraction complete", subtracted.shape, str(subtracted.dtype), time.time() - t_sub, debug_mode
            )
            log_step(f"Writing output TIFF: {output_file.name} (compression={compression})", debug_mode)
            tifffile.imwrite(
                win_safe_path(output_file),
                subtracted,
                bigtiff=bigtiff,
                compression=write_compression,
                compressionargs=compressionargs,
                metadata={"axes": "ZYX"},
            )
        if debug_mode:
            file_size_mb = output_file.stat().st_size / (1024**2)
            log_file_io("Wrote", output_file, file_size_mb, time.time() - t_write, debug_mode)

        total_time = time.time() - t_start
        log_step(f"Total processing time: {total_time:.2f}s", debug_mode)

        return ("success", f"Processed {raw_file.name}")

    except Exception as e:
        return ("failed", f"Error processing {raw_file.name}: {e}")


def run_black_reference_subtraction(
    in_path: str | Path,
    out_path: str | Path,
    br_auto_detect: bool = True,
    br_manual_paths: dict[str, str] | None = None,
    br_pattern: str = "*_BR*",
    glob: str = "**/*.tif*",
    workers: int = 8,
    save_br_projections: bool = False,
    qc_per_position: bool = False,
    skip_if_exists: bool = False,
    bigtiff: bool = True,
    compression: str = "zstd",
    compress_level: int = 3,
    debug_mode: bool = False,
    channel_name_map: dict[str, str] | None = None,
    sensor_qc_dir: str | None = None,
    scene_index: int | None = None,
    crop_region: dict[str, int] | None = None,
    channels_to_correct: set[int] | None = None,
    params_dict: dict[str, Any] | None = None,
) -> str:
    """Run black reference subtraction on raw TIFF files.

    Main processing function with auto-detection or manual BR paths.
    Supports channel name matching (e.g., "488", "640") from BR file metadata.

    Parameters
    ----------
    in_path : str
        Input directory containing raw TIFF files
    out_path : str
        Output directory for subtracted files
    br_auto_detect : bool, optional
        Auto-detect BR files in input directory, by default True
    br_manual_paths : Optional[Dict[str, str]], optional
        Manual BR paths keyed by channel (e.g., {"C0": "path/to/BR.nd2"}), by default None
    br_pattern : str, optional
        Glob pattern for BR file auto-detection, by default "*_BR*"
    glob : str, optional
        Glob pattern for raw TIFF files, by default "*.tif*"
    workers : int, optional
        Number of parallel workers, by default 8. Memory usage ≈ workers × stack_size.
    save_br_projections : bool, optional
        Master switch for the BR QC set -- median projection, column-profile
        TIFF/MP4 and sensor metrics. Default False: QC is diagnostic, so it is
        opt-in rather than a cost every run pays.
    qc_per_position : bool, optional
        QC scope, default False. False emits one set per BR FILE (the whole
        sensor frame). True restores the per-position set (#510): each position
        crops the BR to its own sensor region, so position-dependent
        fixed-pattern noise is only visible per position -- at the cost of a
        full QC set per processed image.
    skip_if_exists : bool, optional
        Skip if output file already exists, by default False
    bigtiff : bool, optional
        Use BigTIFF format, by default True
    compression : str, optional
        Compression method ('zstd', 'lzw', 'zlib', 'none'), by default 'zstd'
    compress_level : int, optional
        Compression level (zstd: 1-22, zlib: 1-9), by default 3
    debug_mode : bool, optional
        Enable verbose debug logging with wall-clock timestamps, by default False
    channel_name_map : dict[str, str], optional
        Mapping from channel indices to names (e.g., {"C0": "488", "C1": "640"}).
        Used to match raw file channels to BR file channels by name.
    sensor_qc_dir : str, optional
        Directory for SensorQC outputs (projections, metrics, column profiles).
        If None, defaults to out_path.parent / "SensorQC".
        Filenames carry a per-position suffix only when ``qc_per_position`` is
        set; otherwise they are named for the BR file alone.
    scene_index : int, optional
        Scene index for per-scene QC outputs (e.g., 0 for S0, 1 for S1).
        If None, extracted from in_path folder name (e.g., "filename_S0" -> 0).
    crop_region : dict[str, int], optional
        Scene's crop region on the sensor with keys: crop_y_min, crop_y_max,
        crop_x_min, crop_x_max. Used to crop the cached full-FOV BR to the same
        region as the raw. If None (no explicit region), the full-FOV BR is
        center-cropped to the raw's cropped XY dims so BR subtraction matches
        the raw. This fallback requires the cached BR to be at least as large as
        the raw crop; a BR SMALLER than the raw still raises (see center_crop_br).
    channels_to_correct : set[int], optional
        Set of channel indices to apply BR correction to (e.g., {0, 1}).
        Channels not in this set are copied through to output unchanged.
        If None, all channels are corrected.
    params_dict : dict[str, Any], optional
        Full processing parameters dict. Used to build channel_name_map from
        per-channel keys (ch0_name, ch1_name, ...) when channel_name_map is None.

    Returns
    -------
    str
        Output directory path

    Raises
    ------
    FileNotFoundError
        If input directory or BR files not found
    ValueError
        If no BR files are available
    """
    in_path = Path(in_path)
    out_path = Path(out_path)

    # EARLY EXIT: Check if ALL output files already exist before expensive BR loading
    # This avoids loading BR files, SensorQC setup, etc. when outputs are already done
    if skip_if_exists:
        raw_files = list(in_path.glob(glob))
        if raw_files:
            outputs = [out_path / raw_file.relative_to(in_path) for raw_file in raw_files]
            all_exist = all(o.exists() for o in outputs) and first_incomplete_tiff(outputs) is None
            if all_exist:
                logger.info(
                    f"[SKIP] All {len(raw_files)} output files already exist - skipping BR subtraction for {in_path.name}"
                )
                return str(out_path)

    out_path.mkdir(parents=True, exist_ok=True)

    # Extract scene_index from folder name if not provided (e.g., "filename_S0" -> 0)
    if scene_index is None:
        scene_match = re.search(r"_S(\d+)$", in_path.name)
        if scene_match:
            scene_index = int(scene_match.group(1))
        else:
            scene_index = 0
    scene_suffix = f"_S{scene_index}"

    # Set up SensorQC directory - shared across all scenes
    if sensor_qc_dir:
        qc_dir = Path(sensor_qc_dir)
    else:
        qc_dir = out_path.parent / "SensorQC"
    qc_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Black reference subtraction: {in_path} -> {out_path}")

    # Step 1: Get BR files.
    # Declared across both arms: auto-detection yields Paths, while the manual
    # arm deliberately keeps remote BR URLs as str (see below), so the auto arm
    # alone would fix the type at dict[str, Path].
    br_file_map: dict[str, str | Path]
    if br_auto_detect:
        logger.info("Auto-detecting BR files...")
        # dict(...) copy, not a direct assignment: dict is invariant in its
        # value type, so dict[str, Path] does not fit dict[str, str | Path].
        br_file_map = dict(find_black_reference_files(in_path, pattern=br_pattern))
    else:
        if not br_manual_paths:
            raise ValueError("Manual mode requires br_manual_paths")
        # Keep remote (http/s3) BR URLs as strings — Path() would collapse
        # ``https://`` to ``https:/`` and break the RemoteND2Reader read.
        from bfs2.io.remote_file_utils import is_remote_url

        br_file_map = {ch: (p if is_remote_url(p) else Path(p)) for ch, p in br_manual_paths.items()}
        logger.info(f"Using manual BR paths: {br_file_map}")

    # Step 2: Load BR files - try multi-channel extraction first, fall back to single-channel
    # BR files may contain multiple channels (e.g., "488", "640") that need to match raw data
    br_channel_map = {}

    # CSV path for sensor metrics - save to SensorQC folder
    metrics_csv_path = qc_dir / "BR_sensor_metrics.csv"

    # Check cache first - avoid reloading BR files when processing multiple scenes from same source
    br_files_list = list(br_file_map.values())
    if len(br_files_list) == 1:
        cache_key = str(br_files_list[0])
        cached = get_cached_br_images(cache_key)
        if cached is not None:
            logger.info(f"Using cached BR images for: {_br_basename(br_files_list[0])}")
            br_channel_map = cached.copy()
            # Skip to Step 3 (finding raw files) - cache was already cropped for previous scene
            # But we still need to validate dimensions match for this scene

    # Load from file if not cached
    if not br_channel_map:
        logger.info("Loading BR files...")

        # Check if we have a single multi-channel BR file
        if len(br_files_list) == 1:
            # Single BR file - try multi-channel extraction
            br_file = br_files_list[0]
            br_filename = _br_stem(br_file)
            logger.info(f"Attempting multi-channel BR extraction from: {_br_basename(br_file)}")
            try:
                # cache_dir turns the one-off BR read from a full nd2 decode
                # (4.9 GB for a 2-channel 305-plane BR) into a ~16 MB npz load.
                # The load is per PROCESS, so this matters more the more workers
                # the parallel-scenes fan-out starts.
                # _load_br_all_channels_once, not load_br_all_channels: with the
                # fan-out running N workers, a cold cache otherwise has every one
                # of them decode the same BR concurrently.
                multi_channel_br = _load_br_all_channels_once(
                    br_file, scene_index=0, cache_dir=_br_cache_dir(params_dict)
                )
                # Check if we got meaningful channel names (not just "C0")
                if len(multi_channel_br) > 1 or (
                    len(multi_channel_br) == 1 and list(multi_channel_br.keys())[0] != "C0"
                ):
                    # Use channel names from BR file metadata
                    # Store original channel keys separately for QC outputs
                    original_channel_keys = list(multi_channel_br.keys())
                    br_channel_map = multi_channel_br.copy()
                    logger.info(f"  Loaded {len(multi_channel_br)} channel(s) from BR file: {original_channel_keys}")

                    # Also add index-based keys (C0, C1, etc.) as fallback for lookup
                    # This ensures lookup works even if channel_name_map is not populated
                    for idx, (ch_name, br_img) in enumerate(multi_channel_br.items()):
                        c_key = f"C{idx}"
                        if c_key not in br_channel_map:
                            br_channel_map[c_key] = br_img
                            logger.info(f"  Added index-based key: {c_key} -> {ch_name}")
                    logger.info(f"  BR channel map keys: {list(br_channel_map.keys())}")
                    # QC outputs are saved AFTER cropping (per-scene)
                else:
                    # Single channel with generic name - use original logic below
                    raise ValueError("Single generic channel, fall back to per-file loading")
            except Exception as e:
                logger.info(f"  Multi-channel extraction failed ({e}), using per-file loading")
                br_channel_map = {}  # Reset and use original logic

        # Fall back to per-file loading if multi-channel didn't work or multiple BR files
        if not br_channel_map:
            for channel, br_file in br_file_map.items():
                median_img = median_project_stack(br_file, scene_index=0)
                # Keep native dtype (typically uint16) - saturating subtraction works directly
                br_channel_map[channel] = median_img
                logger.info(f"  {channel}: {median_img.shape} {median_img.dtype}")
                # QC outputs are saved AFTER cropping (per-scene)

        # Cache the loaded BR images for reuse by subsequent scenes
        if len(br_files_list) == 1:
            cache_key = str(br_files_list[0])
            cache_br_images(cache_key, br_channel_map)

    # Save BR info log
    info_path = out_path / "BR_info.txt"
    with open(info_path, "w") as info_fh:
        info_fh.write("Black Reference Subtraction Info\n")
        info_fh.write("=" * 50 + "\n\n")
        info_fh.write(f"Mode: {'Auto-detect' if br_auto_detect else 'Manual'}\n")
        info_fh.write(f"Input: {in_path}\n")
        info_fh.write(f"Output: {out_path}\n")
        info_fh.write(f"SensorQC: {qc_dir}\n\n")
        info_fh.write("BR Files Used:\n")
        for channel, br_file in br_file_map.items():
            info_fh.write(f"  {channel}: {_br_basename(br_file)}\n")
        info_fh.write("\nChannel Mapping Available:\n")
        # Show all channels in br_channel_map (includes named channels like "488", "640")
        for ch_key in sorted(br_channel_map.keys()):
            is_fallback = ch_key.startswith("C") and ch_key[1:].isdigit()
            ch_type = "(index fallback)" if is_fallback else "(named)"
            info_fh.write(f"  {ch_key} {ch_type}\n")

    logger.info(f"Saved BR info: {info_path.name}")

    # Step 3: Find raw files
    raw_files = sorted(in_path.glob(glob))
    if not raw_files:
        raise FileNotFoundError(f"No raw files found with pattern '{glob}' in {in_path}")

    logger.info(f"Found {len(raw_files)} raw file(s) to process")

    # Filter raw files by channel selection
    if channels_to_correct is not None:
        selected_files = []
        excluded_files = []
        for f in raw_files:
            ch_idx = parse_channel_index(f.name)
            if ch_idx is not None:
                if ch_idx in channels_to_correct:
                    selected_files.append(f)
                else:
                    excluded_files.append(f)
            else:
                selected_files.append(f)

        # Excluded channels are not corrected but must still be passed through to
        # the output (mirror of the offset path), otherwise downstream stages see
        # an output missing those channels entirely.
        copied_excluded = 0
        for f in excluded_files:
            output_file = out_path / f.relative_to(in_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            if skip_if_exists and verified_existing_output(output_file, _expected_output_shape(f, None)):
                continue
            shutil.copy2(f, output_file)
            copied_excluded += 1

        logger.info(
            f"Channel filter: {len(selected_files)} to correct, "
            f"{len(excluded_files)} excluded ({copied_excluded} copied to output)"
        )
        raw_files = selected_files

        if not raw_files:
            logger.info("No files to correct after channel filtering")
            return str(out_path)

    # Step 3.5: Pre-crop BR images to match raw file dimensions (do this ONCE, not per-file)
    # Read the first raw file's Y/X from the TIFF header. Decoding the whole stack
    # (a full 3D volume, once per scene) just to read its last two shape integers
    # is ~90x slower and pointlessly allocates the volume.
    target_y, target_x = _raw_yx_shape(raw_files[0])

    # Pre-crop all BR images to match scene's sensor region
    # When crop_region is provided, both BR and raw data must be cropped to the same
    # sensor region because sensor noise is position-dependent (like a fingerprint).
    for ch_key, br_img in list(br_channel_map.items()):
        br_y, br_x = br_img.shape[0], br_img.shape[1]
        if crop_region is not None:
            # Crop BR using the same XY dims from the file list that were used to
            # crop the raw.  After this the BR and raw must have identical (Y, X).
            br_channel_map[ch_key] = crop_br_to_region(br_img, crop_region)
            cropped = br_channel_map[ch_key]
            cr_y, cr_x = cropped.shape[0], cropped.shape[1]
            if cr_y != target_y or cr_x != target_x:
                # Fail fast before launching parallel workers: a dimension
                # mismatch here means every file would raise in
                # subtract_black_reference_inplace, so surface it once up front.
                raise ValueError(
                    f"BR '{ch_key}' crop mismatch: crop_region={crop_region} "
                    f"produced ({cr_y},{cr_x}) but raw is ({target_y},{target_x}). "
                    f"The file list crop coords may not match what was used to crop the raw."
                )
            logger.info(f"Cropped BR '{ch_key}' from ({br_y},{br_x}) to ({cr_y},{cr_x}) using crop region")
        elif br_y != target_y or br_x != target_x:
            # No explicit crop_region for this scene (e.g. its 3D-bbox crop box was not frozen into
            # the file list). The cached BR is the full camera FOV; center-crop it to the raw's
            # cropped dims so the scene still gets BR subtraction. Restores the pre-54dcb2e7 fallback
            # (regressed to a hard raise, which perpetually failed such scenes — a scene that never
            # completes never gets its crop box frozen). See 5941db0c.
            br_channel_map[ch_key] = center_crop_br(br_img, target_y, target_x)
            logger.info(
                f"Center-cropped BR '{ch_key}' from ({br_y},{br_x}) to ({target_y},{target_x}) "
                f"(no crop_region in file list — full-FOV BR matched to raw crop dims)"
            )

    # Step 3.6: Save per-position QC outputs AFTER cropping.
    # Key/name QC by POSITION, not just scene index. Multiple wells/positions can share a
    # scene index (e.g. every position is "_S0"), which made both the dedup key and the
    # projection filenames collide on the scene suffix — so only the FIRST position's BR
    # projection + sensor metrics were ever saved, even though each position is cropped to
    # its own sensor region (position-dependent FPN). Derive a unique per-position tag from
    # the source folder (well name + scene) so every position writes its own QC.
    # One QC pass per DISTINCT BR file. A multi-BR run (each channel corrected by
    # its own BR file) previously QC'd only br_file_map's first entry, silently
    # dropping every other BR file's projection/metrics/column profile.
    # dict.fromkeys keeps insertion order so the output ordering stays stable.
    br_files_for_qc = list(dict.fromkeys(br_file_map.values()))
    for br_file in br_files_for_qc if save_br_projections else []:
        # Only this BR file's own channels belong in its QC.
        br_file_channels = [ch for ch, f in br_file_map.items() if f == br_file]
        # Per-position QC keying (main #510): unique tag from the source folder so
        # every well/position writes its own BR QC (position-dependent FPN), not just
        # the first. _br_stem keeps the BR filename URL-safe for remote (https/s3) BR.
        br_filename = _br_stem(br_file)
        # BR QC describes the BR FILE, not each image it corrects. Keyed per
        # position it produced a projection TIFF, a column-profile TIFF, an mp4
        # and a metrics row *per processed file, per channel* — hundreds of
        # near-identical artefacts across a plate, differing only by the
        # per-position crop. Default is therefore one QC set per BR file.
        #
        # `qc_per_position` restores the #510 behaviour for the case that
        # motivated it: each position crops the BR to its own sensor region, so
        # position-dependent fixed-pattern noise is only visible per position.
        # Opt-in, because it costs one full QC set per processed image.
        if qc_per_position:
            position_id = re.sub(r"_S\d+$", "", in_path.name)
            qc_tag = f"_{position_id}{scene_suffix}" if position_id else scene_suffix
            scene_qc_key = f"{br_file}{qc_tag}"
        else:
            qc_tag = ""
            scene_qc_key = str(br_file)

        # Reserve the key for the whole check -> write -> mark sequence. Rows run
        # concurrently under the multi-file fan-out, so an unguarded check let two
        # of them both miss and write the same projection/metrics row.
        with _br_load_lock(f"qc:{scene_qc_key}"):
            if is_br_qc_saved(scene_qc_key):
                logger.info(f"QC outputs already saved for {br_filename} {qc_tag}, skipping")
                continue

            from bfs2.io.remote_file_utils import is_remote_url

            microscope_name = extract_microscope_name(str(br_file))
            # extract_acquisition_date reads local file metadata via Path.suffix; skip for
            # remote BR URLs (the projection QC still saves, just without the date).
            acquisition_date = None if is_remote_url(br_file) else extract_acquisition_date(Path(br_file))

            # Determine which channels to save QC for (exclude index fallback keys)
            # Source images for the QC. Per-position QC shows the crop that
            # position actually applied — that is the point of it. BR-file-scoped
            # QC must instead show the whole sensor frame: `br_channel_map` has
            # been cropped to whichever position happened to run first, so using
            # it would label one position's crop as describing the entire BR file.
            qc_source = br_channel_map
            if not qc_per_position:
                uncropped = _BR_RAW_CACHE.get(_br_source_key(br_file))
                if uncropped:
                    qc_source = uncropped
                else:
                    logger.warning(
                        "BR QC for %s falls back to the position-cropped image: the uncropped "
                        "map is not cached (the BR was loaded by another path). The projection "
                        "shows this position's crop, not the full sensor.",
                        _br_basename(br_file),
                    )

            # Restrict to this BR file's channels only when there is more than
            # one BR file to separate. qc_source can be the BR's OWN uncropped
            # map, whose keys come from the BR file's metadata ("488", "640")
            # and need not match br_file_map's keys — so filtering a single-BR
            # run could intersect to nothing and write no QC at all, which is
            # worse than the over-broad selection this filter exists to fix.
            own_channels = list(qc_source)
            if len(br_files_for_qc) > 1:
                scoped = [ch for ch in qc_source if ch in br_file_channels]
                if scoped:
                    own_channels = scoped
                else:
                    logger.warning(
                        "BR QC for %s could not match its channels %s against the QC source "
                        "keys %s; falling back to every channel in the source.",
                        _br_basename(br_file),
                        br_file_channels,
                        list(qc_source),
                    )
            qc_channels = [ch for ch in own_channels if not (ch.startswith("C") and ch[1:].isdigit())]
            # If no named channels, use all of this BR file's channels
            if not qc_channels:
                qc_channels = own_channels

            logger.info(f"Saving per-scene QC outputs for {scene_suffix}: {qc_channels}")

            for ch_name in qc_channels:
                cropped_br = qc_source[ch_name]

                # Save projection with scene suffix
                proj_path = qc_dir / f"{br_filename}_BR_projection_{ch_name}{qc_tag}.tif"
                tifffile.imwrite(win_safe_path(proj_path), cropped_br)
                logger.info(f"  Saved BR projection: {proj_path.name}")

                # Calculate metrics on cropped region
                metrics = calculate_sensor_metrics(cropped_br)
                save_sensor_metrics_csv(
                    csv_path=metrics_csv_path,
                    microscope_name=microscope_name,
                    acquisition_date=acquisition_date,
                    channel=ch_name,
                    metrics=metrics,
                    br_file_path=br_file,
                    scene=qc_tag.lstrip("_"),  # per-position, e.g. "..._E9-124_S0" (was just "S0")
                    append=True,
                )
                logger.info(
                    f"  Sensor metrics for {ch_name} {scene_suffix}: mean={metrics['mean']:.1f}, "
                    f"std={metrics['std']:.1f}, hot_pixels={metrics['hot_pixel_count']}"
                )

            # Column profile analysis with scene suffix
            try:
                col_results = save_br_column_analysis(
                    br_file,
                    qc_source,
                    qc_dir,
                    scene_index=scene_index,
                    scene_suffix=qc_tag,
                )
                if col_results:
                    logger.info(f"  Saved column profile analysis for {len(col_results)} channel(s)")
            except Exception as e:
                logger.warning(f"  Column profile analysis failed: {e}")

            mark_br_qc_saved(scene_qc_key)

    # Step 4: Process files in parallel
    success_count = 0
    failed_count = 0
    skipped_count = 0

    # Build channel_name_map from params_dict if not provided explicitly
    if not channel_name_map and params_dict:
        # Try JSON-encoded channel_name_map first
        cnm_str = params_dict.get("channel_name_map", "")
        if cnm_str:
            try:
                channel_name_map = json.loads(str(cnm_str))
            except (json.JSONDecodeError, TypeError):
                pass
        # Fall back to per-channel keys (ch0_name, ch1_name, ...)
        if not channel_name_map:
            built_map = {}
            for i in range(20):  # Support up to 20 channels
                ch_name = params_dict.get(f"ch{i}_name", "")
                if ch_name:
                    built_map[f"C{i}"] = str(ch_name)
            if built_map:
                channel_name_map = built_map

    if channel_name_map:
        logger.info(f"Channel name map: {channel_name_map}")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _with_ram_reserved,
                process_single_file,
                raw_file,
                out_path,
                in_path,
                br_channel_map,
                skip_if_exists,
                bigtiff,
                compression,
                compress_level,
                debug_mode,
                channel_name_map,
                crop_region,
                crop_region=crop_region,
            ): raw_file
            for raw_file in raw_files
        }

        for future in as_completed(futures):
            raw_file = futures[future]
            try:
                status, message = future.result()
                if status == "success":
                    success_count += 1
                    logger.info(f"[OK] {message}")
                elif status == "skipped":
                    skipped_count += 1
                    logger.info(f"⊘ {message}")
                else:
                    failed_count += 1
                    logger.error(f"✗ {message}")
            except Exception as e:
                failed_count += 1
                logger.error(f"✗ Exception processing {raw_file.name}: {e}")

    # Summary
    logger.info(
        f"Black reference subtraction complete: {success_count} success, {skipped_count} skipped, {failed_count} failed"
    )

    return str(out_path)


# ========== FIXED PIXEL OFFSET SUBTRACTION ==========


def extract_timepoint_base_name(filename: str) -> str:
    """Extract base filename by removing timepoint suffix.

    This is used to group time-series TIFF files into a single output folder.

    Parameters
    ----------
    filename : str
        Filename (with or without extension)

    Returns
    -------
    str
        Base filename without timepoint suffix

    Examples
    --------
    >>> extract_timepoint_base_name("H2B_T00000.tiff")
    'H2B'
    >>> extract_timepoint_base_name("sample_t123.tif")
    'sample'
    >>> extract_timepoint_base_name("data_TP0045.tiff")
    'data'
    >>> extract_timepoint_base_name("nogfp_Time000.tif")
    'nogfp'
    >>> extract_timepoint_base_name("no_timepoint.tiff")
    'no_timepoint'
    """
    stem = Path(filename).stem  # Remove extension
    # Remove timepoint suffix if present
    # Match patterns like: _T00000, _t00123, _TP0000, _Time000, etc.
    base = re.sub(r"_[Tt]([Pp]|ime)?(\d+)$", "", stem)
    return base if base else stem  # Fallback to stem if no match


def subtract_pixel_offset(raw_stack: np.ndarray, offset_value: int) -> np.ndarray:
    """Subtract fixed pixel offset from raw stack.

    Performs dtype-safe subtraction with clipping to prevent underflow.

    Parameters
    ----------
    raw_stack : np.ndarray
        3D raw data (Z, Y, X) or 4D (T, Z, Y, X)
    offset_value : int
        Constant pixel offset to subtract

    Returns
    -------
    np.ndarray
        Offset-corrected data in same dtype and shape as input
    """
    # Delegate to the cv2 saturating in-place implementation, which produces
    # identical clamped-to-0 results without upcasting the whole stack to
    # float32 (avoids the large transient RAM allocation).
    out = np.empty_like(raw_stack)
    return subtract_pixel_offset_inplace(raw_stack, offset_value, out=out)


def resolve_target_slab(
    filename: str, n_scenes: int, n_channels: int, n_timepoints: int, source: str | None = None
) -> tuple[int, int, int]:
    """Resolve the (scene, channel, timepoint) slab a per-slab filename names.

    The extraction stage names outputs ``_S{n}_C{c}_T{t:04d}`` (T is 1-based),
    so a per-(S,C,T) ND2/CZI input must load THAT slab. Without this the offset
    stage silently loaded scene 0 / C0 / T0 for every file, mislabeling the
    output with the wrong index.

    Each index is clamped to the file's actual extent, so a stray or over-range
    index falls back to the first valid slab rather than raising. ``source`` is
    the input path, named in the clamp warnings so a batch run can tell which
    file was clamped -- ``filename`` alone repeats across scene subfolders.
    """
    where = f"{source}: " if source else ""
    scene_match = re.search(r"_S(\d+)_", filename)
    tp_match = re.search(r"_T(\d+)", filename)
    file_scene = int(scene_match.group(1)) if scene_match else None
    file_channel = parse_channel_index(filename)
    file_tp_1based = int(tp_match.group(1)) if tp_match else None

    target_scene = file_scene if file_scene is not None else 0
    target_channel = file_channel if file_channel is not None else 0
    target_tp = (file_tp_1based - 1) if file_tp_1based else 0

    if not (0 <= target_scene < n_scenes):
        if file_scene is not None:
            logger.warning(
                f"{where}filename scene S{file_scene} out of range (file has {n_scenes} scene(s)); using scene 0."
            )
        target_scene = 0
    if not (0 <= target_channel < n_channels):
        if file_channel is not None:
            logger.warning(
                f"{where}filename channel C{file_channel} out of range (file has {n_channels} channel(s)); using C0."
            )
        target_channel = 0
    if not (0 <= target_tp < n_timepoints):
        if file_tp_1based is not None:
            logger.warning(
                f"{where}filename timepoint T{file_tp_1based} out of range (file has {n_timepoints} timepoint(s)); using T0."
            )
        target_tp = 0

    return target_scene, target_channel, target_tp


def process_single_file_offset(
    raw_file: Path,
    output_dir: Path,
    in_path: Path,
    offset_value: int,
    skip_if_exists: bool = False,
    bigtiff: bool = True,
    compression: str | None = None,
    compress_level: int | None = None,
    debug_mode: bool = False,
) -> tuple[str, str]:
    """Process a single raw file with pixel offset subtraction.

    Optimized version with:
    - In-place operations to minimize allocations
    - Faster compression (zstd/lzw instead of zlib)

    Parameters
    ----------
    raw_file : Path
        Path to raw file (TIFF, ND2, CZI)
    output_dir : Path
        Output directory for corrected file
    in_path : Path
        Input directory (for preserving relative paths)
    offset_value : int
        Pixel offset to subtract
    skip_if_exists : bool, optional
        Skip if output file already exists, by default False
    bigtiff : bool, optional
        Use BigTIFF format, by default True
    compression : str, optional
        Compression method. If None, uses best available (zstd > lzw > zlib).
    compress_level : int, optional
        Compression level. If None, uses optimal default for compression type.
    debug_mode : bool, optional
        Enable verbose debug logging with wall-clock timestamps, by default False

    Returns
    -------
    Tuple[str, str]
        (status, message) - status is "success", "skipped", or "failed"
    """
    try:
        log_step(f"Processing offset subtraction ({offset_value}): {raw_file.name}", debug_mode)

        # Get file suffix (needed later for loading)
        suffix = raw_file.suffix.lower()

        # Extract scene index from filename (e.g., filename_S0_C0_T0001.tif -> S0)
        scene_match = re.search(r"_S(\d+)_", raw_file.name)

        if scene_match:
            # File has scene structure - recreate scene subfolder
            scene_idx = int(scene_match.group(1))

            # Extract base stem (everything before _S#_C#_T####)
            # Note: raw_file.stem doesn't include .tif extension, so don't include it in regex
            base_stem = re.sub(r"_S\d+_C\d+_T\d+$", "", raw_file.stem)

            # Check if output_dir already contains the scene suffix (avoid double subfolder)
            expected_scene_suffix = f"_S{scene_idx}"
            if output_dir.name.endswith(expected_scene_suffix):
                # Output dir already has scene suffix (orchestrator already created scene folder)
                # Write directly to output_dir without another scene subfolder
                scene_folder = output_dir
            else:
                # Create scene subfolder (same as raw_extraction.py)
                scene_folder = output_dir / f"{base_stem}_S{scene_idx}"

            scene_folder.mkdir(parents=True, exist_ok=True)
            output_file = scene_folder / raw_file.name

            if debug_mode:
                logger.info("[DEBUG] Scene-based path:")
                logger.info(f"  scene_idx: {scene_idx}")
                logger.info(f"  base_stem: {base_stem}")
                logger.info(f"  output_dir.name: {output_dir.name}")
                logger.info(f"  scene_folder: {scene_folder}")
                logger.info(f"  output_file: {output_file}")
        else:
            if suffix in [".tif", ".tiff"]:
                base_name = extract_timepoint_base_name(raw_file.name)
                scene_folder = output_dir / f"{base_name}_S0"
                scene_folder.mkdir(parents=True, exist_ok=True)
                output_file = scene_folder / raw_file.name

                if debug_mode:
                    logger.info("[DEBUG] TIFF timepoint grouping:")
                    logger.info(f"  raw_file: {raw_file.name}")
                    logger.info(f"  base_name: {base_name}")
                    logger.info(f"  scene_folder: {scene_folder}")
                    logger.info(f"  output_file: {output_file}")
            else:
                relative_path = raw_file.relative_to(in_path)
                if debug_mode:
                    logger.info("[DEBUG] Relative path calculation (ND2/CZI):")
                    logger.info(f"  raw_file: {raw_file}")
                    logger.info(f"  in_path: {in_path}")
                    logger.info(f"  relative_path: {relative_path}")
                    logger.info(f"  output_dir: {output_dir}")
                output_file = output_dir / relative_path.with_suffix(".tif")
                if debug_mode:
                    logger.info(f"  output_file: {output_file}")
                output_file.parent.mkdir(parents=True, exist_ok=True)

        if skip_if_exists and verified_existing_output(output_file, _expected_output_shape(raw_file, None)):
            return ("skipped", f"Output exists: {output_file.name}")

        # Get best compression if not specified
        if compression is None:
            compression, compress_level = get_best_compression()

        t_start = time.time()

        # Load raw stack based on file type (ND2/CZI or TIFF)
        if suffix == ".nd2" or suffix == ".czi":
            if suffix == ".nd2":
                # RemoteND2Reader, never BioImage. bioio routes ND2 through the
                # `nd2` package, which raises NotImplementedError on a file whose
                # experiment record never finalized (every loop typeless,
                # LoopType.Unknown) -- so the offset stage died on files whose
                # pixel data reads back fine, and which every other stage of the
                # pipeline already reads through RemoteND2Reader.
                from bfs2.io.remote_file_utils import RemoteND2Reader

                log_step(f"Loading ND2 file with RemoteND2Reader: {raw_file.name}", debug_mode)
                with RemoteND2Reader(str(raw_file)) as reader:
                    logger.info(
                        f"Loaded .nd2 file: {reader.num_scenes} scene(s), "
                        f"{reader.num_channels} channel(s), {reader.num_timepoints} timepoint(s)"
                    )
                    target_scene, target_channel, target_tp = resolve_target_slab(
                        raw_file.name,
                        reader.num_scenes,
                        reader.num_channels,
                        reader.num_timepoints,
                        source=str(raw_file),
                    )
                    log_step(
                        f"Reading Z-stack (S={target_scene}, C={target_channel}, T={target_tp})",
                        debug_mode,
                    )
                    raw_stack = reader.read_zstack(t=target_tp, c=target_channel, s=target_scene)
                logger.info(f"Loaded ND2 file with RemoteND2Reader: {raw_stack.shape}")
            else:
                try:
                    from bioio import BioImage
                except ImportError:
                    logger.error("bioio required for CZI files")
                    raise ValueError("bioio not available for CZI files") from None

                log_step(f"Loading CZI file with BioImage: {raw_file.name}", debug_mode)
                img = BioImage(str(raw_file))

                shape_info = img.dims
                num_scenes = img.scenes if hasattr(img, "scenes") else ["0"]
                num_channels = shape_info.C if hasattr(shape_info, "C") else 1
                num_timepoints = shape_info.T if hasattr(shape_info, "T") else 1

                logger.info(
                    f"Loaded {suffix} file: {len(num_scenes)} scene(s), {num_channels} channel(s), {num_timepoints} timepoint(s)"
                )

                target_scene, target_channel, target_tp = resolve_target_slab(
                    raw_file.name, len(num_scenes), num_channels, num_timepoints, source=str(raw_file)
                )

                if len(num_scenes) > 1:
                    try:
                        img.set_scene(num_scenes[target_scene])
                    except Exception as scene_exc:
                        logger.warning(f"Failed to set scene index {target_scene}: {scene_exc}; using default scene.")

                log_step(
                    f"Computing dask array to numpy (S={target_scene}, C={target_channel}, T={target_tp})",
                    debug_mode,
                )
                raw_stack = img.get_image_dask_data("ZYX", C=target_channel, T=target_tp).compute()
                logger.info(f"Loaded {suffix} file with bioio: {raw_stack.shape}")

            log_array_operation(
                f"Loaded {suffix.upper()} file",
                raw_stack.shape,
                str(raw_stack.dtype),
                time.time() - t_start,
                debug_mode,
            )
        else:
            log_step(f"Loading TIFF file: {raw_file.name}", debug_mode)
            raw_stack, lazy = _open_raw_stack(raw_file, None, _crop_stack_to_region)
            if lazy is not None:
                if compression == "zstd" and compress_level is not None:
                    lazy_args: dict | None = {"level": compress_level}
                elif compression == "zlib" and compress_level is not None:
                    lazy_args = {"level": compress_level}
                else:
                    lazy_args = None
                with lazy:
                    subtract_black_reference_streaming_write(
                        raw_stack,
                        int(offset_value),
                        output_file,
                        bigtiff=bigtiff,
                        compression=compression if compression != "none" else None,
                        compressionargs=lazy_args,
                        metadata={"axes": "ZYX"},
                        photometric=None,
                    )
                return ("success", f"Processed: {output_file.name}")
            file_size_mb = raw_file.stat().st_size / (1024**2)
            log_file_io("Read", raw_file, file_size_mb, time.time() - t_start, debug_mode)
            log_array_operation("Loaded TIFF", raw_stack.shape, str(raw_stack.dtype), None, debug_mode)

        # Ensure at least 3D
        if raw_stack.ndim == 2:
            raw_stack = raw_stack[np.newaxis, :, :]
            log_step(f"Expanded 2D to 3D: {raw_stack.shape}", debug_mode)
        elif raw_stack.ndim < 2:
            return ("failed", f"Unexpected raw stack shape: {raw_stack.shape}")

        # Subtract pixel offset using optimized in-place function
        t_sub = time.time()
        log_step(f"Subtracting pixel offset: {offset_value}", debug_mode)
        corrected = subtract_pixel_offset_inplace(raw_stack, offset_value)
        log_array_operation(
            "Offset correction complete", corrected.shape, str(corrected.dtype), time.time() - t_sub, debug_mode
        )

        # Save with optimized compression
        t_write = time.time()
        log_step(f"Writing output TIFF: {output_file.name} (compression={compression})", debug_mode)

        # Prepare compression args
        if compression == "zstd" and compress_level is not None:
            compressionargs = {"level": compress_level}
        elif compression == "zlib" and compress_level is not None:
            compressionargs = {"level": compress_level}
        else:
            compressionargs = None

        tifffile.imwrite(
            win_safe_path(output_file),
            corrected,
            bigtiff=bigtiff,
            compression=compression if compression != "none" else None,
            compressionargs=compressionargs,
            metadata={"axes": "ZYX"},
        )
        if debug_mode:
            file_size_mb = output_file.stat().st_size / (1024**2)
            log_file_io("Wrote", output_file, file_size_mb, time.time() - t_write, debug_mode)

        total_time = time.time() - t_start
        log_step(f"Total processing time: {total_time:.2f}s", debug_mode)

        return ("success", f"Processed: {output_file.name}")

    except Exception as e:
        return ("failed", f"Error processing {raw_file.name}: {str(e)}")


def _expected_output_shape(source: Path, crop_region: dict[str, int] | None) -> tuple[int, ...] | None:
    """The stack shape written for a TIFF ``source`` (cropped as :func:`_crop_stack_to_region` crops),
    from its header; None for a non-TIFF source, whose existing output is then checked for integrity only."""
    if Path(source).suffix.lower() not in (".tif", ".tiff"):
        return None
    shape = tiff_series_shape(source)
    if shape is None:
        return None
    shape = as_zyx_shape(shape)
    if len(shape) != 3 or crop_region is None:
        return shape
    probe = np.broadcast_to(np.zeros((), dtype=np.uint8), shape)
    return tuple(int(d) for d in _crop_stack_to_region(probe, crop_region).shape)


def _crop_stack_to_region(stack: Any, crop_region: dict[str, int] | None) -> Any:
    """Crop a ``(Z, Y, X)`` stack -- an array or a lazily read TiffZStack -- to ``crop_region``, or return it unchanged.

    A stack already at the cropped size is passed through, so a re-run over
    previously cropped output does not crop twice. Bounds are clamped to the
    array, matching :func:`run_black_reference_subtraction`.
    """
    if crop_region is None:
        return stack
    y_min = int(crop_region.get("crop_y_min", 0))
    x_min = int(crop_region.get("crop_x_min", 0))
    y_max = int(crop_region.get("crop_y_max", stack.shape[1]))
    x_max = int(crop_region.get("crop_x_max", stack.shape[2]))

    # Compare against the UNCLAMPED extent, before the bounds are pulled inside
    # the array. Clamping first makes an already-cropped stack look like it
    # still needs cropping, and it gets cropped a second time.
    if stack.shape[1] == y_max - y_min and stack.shape[2] == x_max - x_min:
        return stack

    y_min, x_min = max(0, y_min), max(0, x_min)
    y_max, x_max = min(y_max, stack.shape[1]), min(x_max, stack.shape[2])
    if hasattr(stack, "crop_yx"):  # a lazily read stack: crop without decoding it
        return stack.crop_yx(slice(y_min, y_max), slice(x_min, x_max))
    return stack[:, y_min:y_max, x_min:x_max]


def apply_fixed_offset_to_tiffs(
    in_path: str,
    out_path: str,
    offset_value: int,
    skip_if_exists: bool = False,
    channels_to_correct: set[int] | None = None,
    crop_region: dict[str, int] | None = None,
    workers: int = 1,
) -> None:
    """Apply fixed pixel offset subtraction to TIFFs in a directory.

    Reads each TIFF, subtracts offset_value (clipping at 0) using cv2 SIMD,
    and writes the result with ZYX metadata matching raw_extraction.py format.
    Files for non-selected channels are copied unchanged — but they are still
    cropped, so every channel leaves this stage on the same grid.

    Parameters
    ----------
    in_path : str
        Directory containing input TIFF files.
    out_path : str
        Directory to write offset-corrected TIFF files.
    offset_value : int
        Pixel value to subtract from every pixel.
    skip_if_exists : bool
        If True, skip files whose output already exists.
    channels_to_correct : set[int] or None
        Channel indices to apply offset to (e.g. {1} for EGFP only).
        None means apply to all channels.
    crop_region : dict[str, int] or None
    workers : int
        Files processed concurrently. This loop was fully SERIAL, with no worker
        argument at all, so ``cpu_workers`` never reached it and a 200-timepoint
        offset pass ran on one core (observed: 7-15% CPU). Nearly all of the work
        is zstd decode and encode inside tifffile plus a cv2 SIMD subtract, and
        all three release the GIL, so threads scale here.
    crop_region : dict[str, int] or None
        ``crop_y_min``/``crop_y_max``/``crop_x_min``/``crop_x_max`` to crop each
        stack to, or ``None`` to leave the frame alone. The sibling BR-image path
        (:func:`run_black_reference_subtraction`) has always cropped here; this
        one did not, so a folder-of-TIFFs input with cropping enabled produced
        full-frame data in directories named ``*_Crop``. Already-cropped input is
        detected and passed through, so re-running is safe.
    """
    import shutil

    in_dir = Path(in_path)
    out_dir = Path(out_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Log BOTH paths and the caller. A log line naming only the input made a flat
    # write indistinguishable from a nested one, and three separate call sites
    # reach here -- so "it is writing to the parent" could not be traced to the
    # site responsible without this.
    import traceback as _tb

    _caller = "?"
    for _fr in reversed(_tb.extract_stack()[:-1]):
        if _fr.name not in ("apply_fixed_offset_to_tiffs",):
            _caller = f"{Path(_fr.filename).name}:{_fr.lineno} in {_fr.name}"
            break
    logger.info(f"[offset] in={in_dir}  out={out_dir}  (called from {_caller})")

    tiff_files = sorted(in_dir.glob("*.tif"))
    if not tiff_files:
        tiff_files = sorted(in_dir.glob("*.tiff"))
    if not tiff_files:
        logger.warning(f"No TIFF files found in {in_path}")
        return

    logger.info(f"Applying offset {offset_value} to TIFFs in {in_path} (channels={channels_to_correct or 'all'})")

    compression, compress_level = get_best_compression()
    if compression == "zstd" and compress_level is not None:
        compressionargs = {"level": compress_level}
    elif compression == "zlib" and compress_level is not None:
        compressionargs = {"level": compress_level}
    else:
        compressionargs = None

    def _one_file(tiff_file: Path) -> str:
        """Process one TIFF; returns 'corrected', 'copied' or 'skipped'."""
        output_file = out_dir / tiff_file.name
        if skip_if_exists and verified_existing_output(output_file, _expected_output_shape(tiff_file, crop_region)):
            return "skipped"

        # Filter by channel index if specified
        if channels_to_correct is not None:
            ch_idx = parse_channel_index(tiff_file.name)
            if ch_idx is not None and ch_idx not in channels_to_correct:
                if crop_region is None:
                    shutil.copy2(tiff_file, output_file)
                else:
                    # Copying uncropped would leave this channel on a different
                    # grid from the corrected ones.
                    stack, lazy = _open_raw_stack(tiff_file, crop_region, _crop_stack_to_region)
                    if lazy is not None:
                        with lazy:
                            subtract_black_reference_streaming_write(
                                stack,
                                None,
                                output_file,
                                compression=compression if compression != "none" else None,
                                compressionargs=compressionargs,
                                metadata={"axes": "ZYX"},
                                photometric=None,
                            )
                        return "copied"
                    if stack.ndim == 2:
                        stack = stack[np.newaxis, :, :]
                    tifffile.imwrite(
                        win_safe_path(output_file),
                        _crop_stack_to_region(stack, crop_region),
                        bigtiff=True,
                        compression=compression if compression != "none" else None,
                        compressionargs=compressionargs,
                        metadata={"axes": "ZYX"},
                    )
                return "copied"

        # Read full Z-stack, subtract offset, write with ZYX metadata. A stack too large
        # to hold whole is read and written plane chunk by plane chunk (same bytes).
        raw_stack, lazy = _open_raw_stack(tiff_file, crop_region, _crop_stack_to_region)
        if lazy is not None:
            with lazy:
                subtract_black_reference_streaming_write(
                    raw_stack,
                    int(offset_value),
                    output_file,
                    compression=compression if compression != "none" else None,
                    compressionargs=compressionargs,
                    metadata={"axes": "ZYX"},
                    photometric=None,
                )
            return "corrected"
        if raw_stack.ndim == 2:
            raw_stack = raw_stack[np.newaxis, :, :]
        raw_stack = _crop_stack_to_region(raw_stack, crop_region)
        corrected_stack = subtract_pixel_offset_inplace(raw_stack, offset_value)
        tifffile.imwrite(
            win_safe_path(output_file),
            corrected_stack,
            bigtiff=True,
            compression=compression if compression != "none" else None,
            compressionargs=compressionargs,
            metadata={"axes": "ZYX"},
        )
        return "corrected"

    pool = max(1, int(workers))
    if pool == 1:
        outcomes = [_one_file(f) for f in tiff_files]
    else:
        with ThreadPoolExecutor(max_workers=pool) as ex:
            outcomes = list(ex.map(lambda f: _with_ram_reserved(_one_file, f, crop_region=crop_region), tiff_files))
    corrected = outcomes.count("corrected")
    copied = outcomes.count("copied")
    skipped = outcomes.count("skipped")
    logger.info(
        f"Offset subtraction complete: {corrected} corrected, {copied} copied unchanged, "
        f"{skipped} skipped (output exists) ({pool} worker(s))"
    )


def run_pixel_offset_subtraction(
    in_path: str | Path,
    out_path: str | Path,
    offset_value: int = 100,
    glob: str = "**/*.tif*",
    workers: int = 8,
    skip_if_exists: bool = False,
    bigtiff: bool = True,
    compression: str = "zstd",
    compress_level: int = 3,
    debug_mode: bool = False,
) -> str:
    """Run fixed pixel offset subtraction on raw TIFF files.

    Parameters
    ----------
    in_path : str
        Input directory containing raw TIFF files
    out_path : str
        Output directory for corrected files
    offset_value : int, optional
        Pixel offset to subtract, by default 100
    glob : str, optional
        Glob pattern for raw TIFF files, by default "*.tif*"
    workers : int, optional
        Number of parallel workers, by default 8. Memory usage ≈ workers × stack_size.
    skip_if_exists : bool, optional
        Skip if output file already exists, by default False
    bigtiff : bool, optional
        Use BigTIFF format, by default True
    compression : str, optional
        Compression method ('zstd', 'lzw', 'zlib', 'none'), by default 'zstd'
    compress_level : int, optional
        Compression level (zstd: 1-22, zlib: 1-9), by default 3
    debug_mode : bool, optional
        Enable verbose debug logging with wall-clock timestamps, by default False

    Returns
    -------
    str
        Output directory path

    Raises
    ------
    FileNotFoundError
        If input directory or files not found
    """
    in_path = Path(in_path)
    out_path = Path(out_path)

    # EARLY EXIT: Check if ALL output files already exist before any processing
    if skip_if_exists:
        raw_files_check = list(in_path.glob(glob))
        if raw_files_check:
            outputs = [out_path / raw_file.relative_to(in_path).with_suffix(".tif") for raw_file in raw_files_check]
            all_exist = all(o.exists() for o in outputs) and first_incomplete_tiff(outputs) is None
            if all_exist:
                logger.info(
                    f"[SKIP] All {len(raw_files_check)} output files already exist - skipping offset subtraction for {in_path.name}"
                )
                return str(out_path)

    out_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"Fixed pixel offset subtraction: {in_path} -> {out_path}")
    logger.info(f"Offset value: {offset_value}")

    # Save offset info log
    info_path = out_path / "PixelOffset_info.txt"
    with open(info_path, "w") as f:
        f.write("Fixed Pixel Offset Subtraction Info\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Offset Value: {offset_value}\n")
        f.write(f"Input: {in_path}\n")
        f.write(f"Output: {out_path}\n\n")

    logger.info(f"Saved offset info: {info_path.name}")

    # Find raw files
    raw_files = sorted(in_path.glob(glob))
    if not raw_files:
        raise FileNotFoundError(f"No raw files found with pattern '{glob}' in {in_path}")

    logger.info(f"Found {len(raw_files)} raw file(s) to process")

    # Process files in parallel
    success_count = 0
    failed_count = 0
    skipped_count = 0

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _with_ram_reserved,
                process_single_file_offset,
                raw_file,
                out_path,
                in_path,
                offset_value,
                skip_if_exists,
                bigtiff,
                compression,
                compress_level,
                debug_mode,
            ): raw_file
            for raw_file in raw_files
        }

        for future in as_completed(futures):
            raw_file = futures[future]
            try:
                status, message = future.result()
                if status == "success":
                    success_count += 1
                    logger.info(f"[OK] {message}")
                elif status == "skipped":
                    skipped_count += 1
                    logger.info(f"⊘ {message}")
                else:
                    failed_count += 1
                    logger.error(f"✗ {message}")
            except Exception as e:
                failed_count += 1
                logger.error(f"✗ Exception processing {raw_file.name}: {e}")

    # Summary
    logger.info(
        f"Fixed pixel offset subtraction complete: "
        f"{success_count} success, {skipped_count} skipped, {failed_count} failed"
    )

    return str(out_path)


def detect_scene_subfolders(parent_dir: Path, base_name: str) -> list[str]:
    """Detect scene subfolders matching base_name_S* pattern.

    Parameters
    ----------
    parent_dir : Path
        Parent directory to search for scene subfolders
    base_name : str
        Base filename without scene suffix (e.g., "3500006256_19_raw_converted")

    Returns
    -------
    List[str]
        List of subfolder names (e.g., ['filename_S0', 'filename_S1'])
        or empty list if none found.
    """
    pattern = f"{base_name}_S*"
    scene_dirs = sorted([d.name for d in parent_dir.glob(pattern) if d.is_dir()])
    return scene_dirs


def black_ref_batch_from_csv(
    dataset_paths, output_base_dir: Path, params: dict[str, Any], progress_callback=None, output_callback=None
):
    """Batch BR subtraction for multiple datasets from CSV.

    For each source file in the CSV, this function looks for BR files in the
    same directory as the raw file and runs BR subtraction.

    Parameters
    ----------
    dataset_paths : pd.DataFrame
        DataFrame with 'path' and 'valid' columns (from parse_csv_file_paths)
    output_base_dir : Path
        Base output directory (e.g., project/BlackRefSubtracted/)
        Each file creates: output_base_dir/filename/
    params : Dict[str, Any]
        BR subtraction parameters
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
        while "." in filename:
            filename, _ = filename.rsplit(".", 1)
        return re.sub(r'[<>:"/\\|?*]', "_", filename)

    # Initialize batch logger
    logger_obj = BatchProcessingLogger(log_dir=str(output_base_dir.parent / "logs"))

    # Filter to valid and selected paths only
    if "selected" in dataset_paths.columns:
        valid_paths = dataset_paths[(dataset_paths["valid"]) & (dataset_paths["selected"])]
    else:
        # Fallback to old behavior if 'selected' column doesn't exist
        valid_paths = dataset_paths[dataset_paths["valid"]]
    total_files = len(valid_paths)

    if output_callback:
        output_callback(f"[Batch BR] Starting batch black reference subtraction of {total_files} files")

    # Get batch worker count from params (default: 1 for sequential processing)
    # Use same worker count as denoise batch processing
    batch_workers = int(params.get("gpu_workers", 1))

    # Split the cpu_workers budget across the outer pool so total live threads
    # stay ~= cpu_workers: full budget when batch_workers==1, otherwise
    # cpu_workers // batch_workers (never collapsing to a single inner thread).
    inner_workers = plan_inner_workers(batch_workers, int(params.get("cpu_workers", 8)))

    if output_callback:
        output_callback(f"[Batch BR] Using {batch_workers} parallel workers")
        if batch_workers > 1:
            output_callback(f"[Batch BR] Inner workers set to {inner_workers} (cpu_workers / batch_workers)")

    # Helper function to process a single file
    def _process_single_file(idx: int, row) -> tuple[int, str, bool, str, str | None]:
        """
        Process a single file. Returns (idx, filepath, success, message, output_dir).
        """
        filepath = row.path

        # Check for explicit BR path in CSV (br_path column)
        br_path_override = getattr(row, "br_path", None) or ""
        br_path_override = str(br_path_override).strip() if br_path_override else ""

        if progress_callback:
            progress_callback(idx, total_files, filepath)

        if output_callback:
            output_callback(f"\n[{idx}/{total_files}] Processing: {Path(filepath).name}")
            if br_path_override:
                output_callback(f"  Using explicit BR path: {br_path_override}")

        try:
            # Check for required br_path
            if not br_path_override:
                msg = "No br_path specified - skipping (br_path is required for BR subtraction)"
                if output_callback:
                    output_callback(f"  ⚠ {msg}")
                return (idx, filepath, False, msg, None)

            # Parse channel_name_map from JSON if present (for BR channel matching)
            channel_name_map_str = params.get("channel_name_map", "{}")
            try:
                channel_name_map = json.loads(channel_name_map_str) if channel_name_map_str else {}
            except (json.JSONDecodeError, TypeError):
                channel_name_map = {}

            # Generate directory names
            file_dirname = sanitize_dirname(filepath)

            # Input: raw file directory
            raw_dir = Path(filepath).parent

            # Find BR files from explicit br_path
            br_pattern = params.get("blackref_nd2_pattern", "*_BR*")
            br_path_dir = Path(br_path_override)
            if br_path_dir.is_file():
                br_path_dir = br_path_dir.parent
            # discovered, not br_manual_paths: that parameter is dict[str, str],
            # and find_black_reference_files returns Paths.
            discovered = find_black_reference_files(br_path_dir, pattern=br_pattern)
            br_manual_paths = {ch: str(p) for ch, p in discovered.items()}

            if output_callback:
                output_callback(f"  Found {len(br_manual_paths)} BR file(s) in {br_path_dir}")

            # Detect scene subfolders (e.g., filename_S0, filename_S1)
            scene_subfolders = detect_scene_subfolders(raw_dir, file_dirname)

            if scene_subfolders:
                # Process each scene independently
                if output_callback:
                    output_callback(f"  Detected {len(scene_subfolders)} scene subfolder(s): {scene_subfolders}")

                output_dirs = []
                for scene_subfolder in scene_subfolders:
                    scene_input_dir = raw_dir / scene_subfolder
                    scene_output_dir = output_base_dir / scene_subfolder
                    scene_output_dir.mkdir(parents=True, exist_ok=True)

                    if output_callback:
                        output_callback(f"  Processing scene: {scene_subfolder}")
                        output_callback(f"    Input: {scene_input_dir}")
                        output_callback(f"    Output: {scene_output_dir}")

                    # Run BR subtraction for this scene
                    run_black_reference_subtraction(
                        in_path=str(scene_input_dir),
                        out_path=str(scene_output_dir),
                        br_auto_detect=False,
                        br_manual_paths=br_manual_paths,
                        br_pattern=br_pattern,
                        glob=params.get("blackref_glob", "*.tif*"),
                        workers=inner_workers,
                        save_br_projections=_bool_param(params, "blackref_save_projections", False),
                        qc_per_position=_bool_param(params, "blackref_qc_per_position", False),
                        skip_if_exists=_bool_param(params, "blackref_skip_if_exists", False),
                        bigtiff=_bool_param(params, "blackref_bigtiff", True),
                        compression=params.get("blackref_compression", "zlib"),
                        compress_level=int(params.get("blackref_compresslevel", 6)),
                        channel_name_map=channel_name_map,
                    )
                    output_dirs.append(str(scene_output_dir))

                if output_callback:
                    output_callback("  [OK] Success: BR subtraction complete for all scenes")
                return (idx, filepath, True, "success", ", ".join(output_dirs))

            else:
                # No scene subfolders - process directly
                if output_callback:
                    output_callback("  No scene subfolders detected, using direct path")

                # Output: BlackRefSubtracted/filename/
                br_output_dir = output_base_dir / file_dirname
                br_output_dir.mkdir(parents=True, exist_ok=True)

                if output_callback:
                    output_callback(f"  Raw input: {raw_dir}")
                    output_callback(f"  Output: {br_output_dir}")

                # Run BR subtraction (br_manual_paths already computed above)
                run_black_reference_subtraction(
                    in_path=str(raw_dir),
                    out_path=str(br_output_dir),
                    br_auto_detect=False,
                    br_manual_paths=br_manual_paths,
                    br_pattern=br_pattern,
                    glob=params.get("blackref_glob", "*.tif*"),
                    workers=inner_workers,
                    save_br_projections=_bool_param(params, "blackref_save_projections", False),
                    qc_per_position=_bool_param(params, "blackref_qc_per_position", False),
                    skip_if_exists=_bool_param(params, "blackref_skip_if_exists", False),
                    bigtiff=_bool_param(params, "blackref_bigtiff", True),
                    compression=params.get("blackref_compression", "zlib"),
                    compress_level=int(params.get("blackref_compresslevel", 6)),
                    channel_name_map=channel_name_map,
                )

                if output_callback:
                    output_callback("  [OK] Success: BR subtraction complete")
                return (idx, filepath, True, "success", str(br_output_dir))

        except Exception as e:
            if output_callback:
                output_callback(f"  ✗ Error: {e}")
            return (idx, filepath, False, str(e), None)

    # Process files (parallel or sequential based on batch_workers)
    if batch_workers > 1:
        # Parallel processing with ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=batch_workers) as executor:
            # Submit all tasks
            futures = {
                executor.submit(_process_single_file, idx, row): (idx, row)
                for idx, row in enumerate(valid_paths.itertuples(), start=1)
            }

            # Collect results as they complete
            for future in as_completed(futures):
                idx, filepath, success, message, output_dir = future.result()

                if success:
                    logger_obj.add_record(
                        filepath=filepath, status="success", step="black_reference", output_dir=output_dir
                    )
                else:
                    logger_obj.add_record(
                        filepath=filepath, status="failed", step="black_reference", error_message=message
                    )
    else:
        # Sequential processing (original behavior when batch_workers=1)
        for idx, row in enumerate(valid_paths.itertuples(), start=1):
            idx, filepath, success, message, output_dir = _process_single_file(idx, row)

            if success:
                logger_obj.add_record(
                    filepath=filepath, status="success", step="black_reference", output_dir=output_dir
                )
            else:
                logger_obj.add_record(filepath=filepath, status="failed", step="black_reference", error_message=message)

    # Save batch processing log
    logger_obj.save_to_csv()

    if output_callback:
        output_callback(f"\n{logger_obj.get_summary()}")

    return logger_obj
