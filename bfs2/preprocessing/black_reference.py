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

import csv
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile

logger = logging.getLogger(__name__)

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
    """Clear the BR image cache."""
    _BR_IMAGE_CACHE.clear()
    logger.info("Cleared BR image cache")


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


# Import debug utilities
try:
    from ..utils.debug_utils import BatchProgressLogger, PerformanceTimer, log_array_operation, log_file_io, log_step
except ImportError:
    # Fallback if debug_utils not available
    def log_step(msg, debug_mode=True):
        pass

    def log_file_io(*args, **kwargs):
        pass

    def log_array_operation(*args, **kwargs):
        pass

    class PerformanceTimer:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class BatchProgressLogger:
        def __init__(self, *args, **kwargs):
            pass

        def update(self, *args):
            pass

        def finish(self):
            pass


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

# Chunk size for memory-efficient processing (number of Z-slices per chunk)
DEFAULT_CHUNK_SIZE = 32


def get_best_compression() -> tuple[str, int]:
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
    except Exception:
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
    br_file_path: Path,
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
        "br_file": br_file_path.name,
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
    tifffile.imwrite(str(tiff_path), profiles.astype(np.float32))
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
    br_file: Path,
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

    br_filename = br_file.stem
    results = {}

    # Load full Z-stack for column profile analysis
    try:
        bio = BioImage(str(br_file))
        bio.set_scene(bio.scenes[scene_index] if scene_index < len(bio.scenes) else bio.scenes[0])

        for ch_idx, (ch_name, _) in enumerate(br_channel_map.items()):
            # Skip index-based keys (C0, C1) - only process named channels
            if ch_name.startswith("C") and ch_name[1:].isdigit():
                continue

            try:
                # Get channel index from name
                stack = bio.get_image_data("ZYX", C=ch_idx, T=0)
                profiles = compute_column_profiles(stack)

                ch_results = {}

                # Save TIFF with scene suffix
                tiff_path = save_column_profile_tiff(
                    profiles, output_dir, ch_name, br_filename, scene_suffix
                )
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

    # Create scalar array for cv2.subtract (must match dtype)
    offset_arr = np.array([offset_value], dtype=raw_stack.dtype)

    # cv2.subtract handles 2D arrays, so we iterate over leading dimensions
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


# =============================================================================
# CHUNKED PROCESSING FOR MEMORY EFFICIENCY
# =============================================================================


def process_tiff_chunked_br(
    input_path: Path,
    output_path: Path,
    br_image: np.ndarray,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    compression: str | None = None,
    compress_level: int | None = None,
    bigtiff: bool = True,
) -> None:
    """Process TIFF file with BR subtraction using chunked I/O.

    Reads and writes in chunks to minimize peak memory usage.

    Parameters
    ----------
    input_path : Path
        Input TIFF file
    output_path : Path
        Output TIFF file
    br_image : np.ndarray
        2D black reference image (Y, X)
    chunk_size : int
        Number of Z-slices to process at once
    compression : str, optional
        Compression method. If None, uses best available.
    compress_level : int, optional
        Compression level.
    bigtiff : bool
        Use BigTIFF format
    """
    if compression is None:
        compression, compress_level = get_best_compression()

    with tifffile.TiffFile(str(input_path)) as tif:
        # Get shape and dtype from first page
        first_page = tif.pages[0]
        dtype = first_page.dtype
        page_shape = first_page.shape
        num_pages = len(tif.pages)

        # Pre-allocate chunk buffer in native dtype (saturating subtraction stays in uint16)
        chunk_buffer = np.empty((min(chunk_size, num_pages),) + page_shape, dtype=dtype)

        # Prepare compression args
        if compression == "zstd" and compress_level is not None:
            compressionargs = {"level": compress_level}
        elif compression == "zlib" and compress_level is not None:
            compressionargs = {"level": compress_level}
        else:
            compressionargs = None

        # Open output file for writing
        with tifffile.TiffWriter(
            str(output_path),
            bigtiff=bigtiff,
        ) as writer:
            # Process in chunks
            for start_idx in range(0, num_pages, chunk_size):
                end_idx = min(start_idx + chunk_size, num_pages)
                actual_chunk_size = end_idx - start_idx

                # Read chunk of pages
                chunk = np.stack([tif.pages[i].asarray() for i in range(start_idx, end_idx)])

                # Subtract BR in-place
                result = subtract_black_reference_inplace(chunk, br_image, out=chunk_buffer[:actual_chunk_size])

                # Write chunk
                for i in range(actual_chunk_size):
                    writer.write(
                        result[i], compression=compression, compressionargs=compressionargs, metadata={"axes": "YX"}
                    )


def process_tiff_chunked_offset(
    input_path: Path,
    output_path: Path,
    offset_value: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    compression: str | None = None,
    compress_level: int | None = None,
    bigtiff: bool = True,
) -> None:
    """Process TIFF file with pixel offset subtraction using chunked I/O.

    Parameters
    ----------
    input_path : Path
        Input TIFF file
    output_path : Path
        Output TIFF file
    offset_value : int
        Pixel offset to subtract
    chunk_size : int
        Number of Z-slices to process at once
    compression : str, optional
        Compression method. If None, uses best available.
    compress_level : int, optional
        Compression level.
    bigtiff : bool
        Use BigTIFF format
    """
    if compression is None:
        compression, compress_level = get_best_compression()

    with tifffile.TiffFile(str(input_path)) as tif:
        first_page = tif.pages[0]
        dtype = first_page.dtype
        page_shape = first_page.shape
        num_pages = len(tif.pages)

        # Pre-allocate chunk buffer in native dtype (saturating subtraction stays in uint16)
        chunk_buffer = np.empty((min(chunk_size, num_pages),) + page_shape, dtype=dtype)

        if compression == "zstd" and compress_level is not None:
            compressionargs = {"level": compress_level}
        elif compression == "zlib" and compress_level is not None:
            compressionargs = {"level": compress_level}
        else:
            compressionargs = None

        with tifffile.TiffWriter(str(output_path), bigtiff=bigtiff) as writer:
            for start_idx in range(0, num_pages, chunk_size):
                end_idx = min(start_idx + chunk_size, num_pages)
                actual_chunk_size = end_idx - start_idx

                chunk = np.stack([tif.pages[i].asarray() for i in range(start_idx, end_idx)])

                result = subtract_pixel_offset_inplace(chunk, offset_value, out=chunk_buffer[:actual_chunk_size])

                for i in range(actual_chunk_size):
                    writer.write(
                        result[i], compression=compression, compressionargs=compressionargs, metadata={"axes": "YX"}
                    )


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
    match = re.search(r"[_-]C(\d+)", file_path.name)
    if match:
        return f"C{match.group(1)}"

    # If filename doesn't contain channel info, try to read from metadata
    try:
        if suffix == ".nd2":
            # Use bioio for ND2 files
            try:
                from bioio import BioImage

                BioImage(str(file_path))  # Validate file can be opened
                # BR files typically contain a single channel
                # Default to C0 if we can't determine from filename
                return "C0"
            except ImportError:
                logger.warning("bioio not available, falling back to nd2reader")
                try:
                    import nd2reader

                    with nd2reader.ND2Reader(str(file_path)):
                        # BR files typically contain a single channel
                        return "C0"
                except ImportError as e:
                    raise ValueError("Neither bioio nor nd2reader available for ND2 files") from e

        elif suffix == ".czi":
            # Use aicspylibczi for CZI files
            try:
                from aicspylibczi import CziFile

                CziFile(str(file_path))  # Validate file can be opened
                # BR files typically contain a single channel
                return "C0"
            except ImportError as e:
                raise ValueError("aicspylibczi not available for CZI files") from e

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
    br_files = []

    for ext in supported_exts:
        br_files.extend(input_dir.glob(f"{pattern}{ext}"))
        br_files.extend(input_dir.glob(f"{pattern}{ext.upper()}"))

    if not br_files:
        raise FileNotFoundError(f"No black reference files found in {input_dir} with pattern '{pattern}'")

    logger.info(f"Found {len(br_files)} BR file(s): {[f.name for f in br_files]}")

    # Read metadata to map channels
    channel_map = {}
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


def median_project_stack(file_path: Path, scene_index: int = 0) -> np.ndarray:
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
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()

    logger.info(f"Median-projecting {file_path.name} (scene={scene_index})")

    try:
        if suffix == ".nd2":
            # Use bioio for ND2
            try:
                from bioio import BioImage

                img = BioImage(str(file_path))
                # Get data: typically TCZYX or CZYX
                data = img.data

                # Handle different dimension orders
                if img.dims.order == "TCZYX":
                    # Take first timepoint, first channel
                    stack = data[0, 0, :, :, :]  # ZYX
                elif img.dims.order == "CZYX":
                    stack = data[0, :, :, :]  # ZYX
                elif img.dims.order == "ZYX":
                    stack = data  # Already ZYX
                else:
                    # Try to squeeze extra dims
                    stack = np.squeeze(data)
                    if stack.ndim != 3:
                        raise ValueError(f"Unexpected dims: {img.dims.order}")

                # Median project along Z axis
                median_img = np.median(stack, axis=0).astype(stack.dtype)
                return median_img

            except ImportError:
                logger.warning("bioio not available, trying nd2reader")
                import nd2reader

                with nd2reader.ND2Reader(str(file_path)) as nd2:
                    # Read all Z slices
                    frames = [nd2[i] for i in range(len(nd2))]
                    stack = np.stack(frames, axis=0)
                    median_img = np.median(stack, axis=0).astype(stack.dtype)
                    return median_img

        elif suffix == ".czi":
            # Use aicspylibczi for CZI
            from aicspylibczi import CziFile

            czi = CziFile(str(file_path))

            # Get mosaic data for scene 0, all Z slices
            # CZI dims are typically like "BCZYX" (B=scene)
            data = czi.read_mosaic(C=0, S=scene_index)  # Read first channel

            # data shape should be (Z, Y, X) or similar
            if data.ndim == 3:
                stack = data
            elif data.ndim == 4:
                # Squeeze extra dim
                stack = np.squeeze(data)
            else:
                raise ValueError(f"Unexpected CZI data shape: {data.shape}")

            median_img = np.median(stack, axis=0).astype(stack.dtype)
            return median_img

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


def load_br_all_channels(file_path: Path, scene_index: int = 0) -> dict[str, np.ndarray]:
    """Load BR file and median-project all channels, returning dict keyed by channel name.

    Extracts channel names from file metadata (e.g., "488", "640") and returns
    a dict mapping each channel name to its median-projected 2D image.

    Parameters
    ----------
    file_path : Path
        Path to BR file (ND2/CZI/TIF)
    scene_index : int, optional
        Scene index to load (always 0 for BR files), by default 0

    Returns
    -------
    dict[str, np.ndarray]
        Mapping of channel names to median-projected 2D images (Y, X)
    """
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()

    logger.info(f"Loading BR file with all channels: {file_path.name}")

    if suffix == ".nd2":
        try:
            from bioio import BioImage

            img = BioImage(str(file_path))
            data = img.data

            # Get channel names
            channel_names = []
            if hasattr(img, "channel_names") and img.channel_names:
                if isinstance(img.channel_names, dict):
                    channel_names = [img.channel_names[k] for k in sorted(img.channel_names.keys())]
                else:
                    channel_names = list(img.channel_names)

            dims_order = img.dims.order
            logger.info(f"  dims.order: {dims_order}, data.shape: {data.shape}")

            # Find 'C' position in dims order and get channel count
            c_axis = None
            n_channels = 1
            if "C" in dims_order:
                c_axis = dims_order.index("C")
                n_channels = data.shape[c_axis]
            else:
                # If no explicit 'C' dimension, check if channel_names suggests multiple channels
                if len(channel_names) > 1:
                    n_channels = len(channel_names)
                    logger.info(f"  No 'C' in dims but {n_channels} channel names from metadata")

            # Fallback channel names if not available or count mismatch
            if not channel_names or len(channel_names) != n_channels:
                channel_names = [f"C{i}" for i in range(n_channels)]

            logger.info(f"  Found {n_channels} channel(s): {channel_names}")

            # Extract and median-project each channel
            result = {}
            for c_idx, ch_name in enumerate(channel_names):
                # Build slice for this channel
                if c_axis is not None:
                    # Create a tuple of slices to index the channel
                    slices = [slice(None)] * len(data.shape)
                    # If there's a T dimension, take first timepoint
                    if "T" in dims_order:
                        t_axis = dims_order.index("T")
                        slices[t_axis] = 0
                    # Select this channel
                    slices[c_axis] = c_idx
                    stack = data[tuple(slices)]
                else:
                    # No channel dimension - use full data
                    stack = data
                    if "T" in dims_order:
                        # Take first timepoint
                        t_axis = dims_order.index("T")
                        slices = [slice(None)] * len(data.shape)
                        slices[t_axis] = 0
                        stack = data[tuple(slices)]

                # Ensure stack is squeezed for median projection
                stack = np.squeeze(stack)

                # Median project along Z axis (first axis after squeezing)
                if stack.ndim >= 3:
                    median_img = np.median(stack, axis=0).astype(stack.dtype)
                elif stack.ndim == 2:
                    # Already 2D, no projection needed
                    median_img = stack
                else:
                    logger.warning(f"    {ch_name}: unexpected shape {stack.shape}, skipping")
                    continue

                result[ch_name] = median_img
                logger.info(f"    {ch_name}: {median_img.shape} {median_img.dtype}")

            return result

        except ImportError:
            logger.warning("bioio not available for multi-channel BR extraction")
            # Fallback to single channel
            median_img = median_project_stack(file_path, scene_index)
            return {"C0": median_img}
        except Exception as e:
            logger.warning(f"Multi-channel extraction failed: {e}, falling back to single channel")
            median_img = median_project_stack(file_path, scene_index)
            return {"C0": median_img}

    else:
        # For other formats, fallback to single channel
        median_img = median_project_stack(file_path, scene_index)
        return {"C0": median_img}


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
    original_dtype = raw_stack.dtype

    # Convert to float for safe subtraction
    raw_float = raw_stack.astype(np.float32)
    br_float = br_image.astype(np.float32)

    # Subtract BR from each Z slice
    subtracted = raw_float - br_float[np.newaxis, :, :]

    # Clip to valid range for dtype
    subtracted = np.clip(
        subtracted, 0, np.iinfo(original_dtype).max if np.issubdtype(original_dtype, np.integer) else subtracted.max()
    )

    # Convert back to original dtype
    return subtracted.astype(original_dtype)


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
    use_chunked: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    channel_name_map: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Process a single raw file with BR subtraction.

    Optimized version with:
    - Chunked I/O for memory efficiency
    - In-place operations to minimize allocations
    - Faster compression (zstd/lzw instead of zlib)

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
    use_chunked : bool, optional
        Use chunked I/O for memory efficiency, by default True
    chunk_size : int, optional
        Number of Z-slices per chunk, by default DEFAULT_CHUNK_SIZE
    channel_name_map : dict[str, str], optional
        Mapping from channel indices to names (e.g., {"C0": "488", "C1": "640"}).
        Used when BR images are keyed by actual channel names instead of indices.

    Returns
    -------
    Tuple[str, str]
        (status, message) - status is "success", "skipped", or "failed"
    """
    try:
        log_step(f"Processing BR subtraction: {raw_file.name}", debug_mode)

        # Extract channel index from filename (e.g., _C0_, _C1_)
        match = re.search(r"_C(\d+)_", raw_file.name)
        if not match:
            return ("failed", f"Cannot extract channel from filename: {raw_file.name}")

        channel_idx = f"C{match.group(1)}"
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
            # Log available keys for debugging
            available = list(br_channel_map.keys())
            return ("failed", f"No BR image available for {channel_idx}. Available BR channels: {available}")

        br_image = br_channel_map[br_key]

        # Output path - preserve directory structure relative to in_path
        relative_path = raw_file.relative_to(in_path)
        output_file = output_dir / relative_path

        # Create output subdirectories if needed
        output_file.parent.mkdir(parents=True, exist_ok=True)

        if output_file.exists() and skip_if_exists:
            return ("skipped", f"Output exists: {output_file.name}")

        # Get best compression if not specified
        if compression is None:
            compression, compress_level = get_best_compression()

        t_start = time.time()

        # Use chunked processing for TIFF files (memory efficient)
        if use_chunked and raw_file.suffix.lower() in [".tif", ".tiff"]:
            log_step(f"Using chunked BR subtraction (chunk_size={chunk_size})", debug_mode)
            process_tiff_chunked_br(
                raw_file,
                output_file,
                br_image,
                chunk_size=chunk_size,
                compression=compression,
                compress_level=compress_level,
                bigtiff=bigtiff,
            )
        else:
            # Fall back to full-load for non-TIFF or when chunked disabled
            log_step(f"Loading raw TIFF: {raw_file.name}", debug_mode)
            raw_stack = tifffile.imread(str(raw_file))
            file_size_mb = raw_file.stat().st_size / (1024**2)
            log_file_io("Read", raw_file, file_size_mb, time.time() - t_start, debug_mode)
            log_array_operation("Loaded raw stack", raw_stack.shape, str(raw_stack.dtype), None, debug_mode)

            # Ensure 3D
            if raw_stack.ndim == 2:
                raw_stack = raw_stack[np.newaxis, :, :]
                log_step(f"Expanded 2D to 3D: {raw_stack.shape}", debug_mode)
            elif raw_stack.ndim != 3:
                return ("failed", f"Unexpected raw stack shape: {raw_stack.shape}")

            # Subtract BR using optimized in-place function
            t_sub = time.time()
            log_step(f"Subtracting BR image (shape={br_image.shape})", debug_mode)
            subtracted = subtract_black_reference_inplace(raw_stack, br_image)
            log_array_operation(
                "BR subtraction complete", subtracted.shape, str(subtracted.dtype), time.time() - t_sub, debug_mode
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
                str(output_file),
                subtracted,
                bigtiff=bigtiff,
                compression=compression if compression != "none" else None,
                compressionargs=compressionargs,
                metadata={"axes": "ZYX"},
                contiguous=True,  # Write as single block for faster I/O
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
    in_path: str,
    out_path: str,
    br_auto_detect: bool = True,
    br_manual_paths: dict[str, str] | None = None,
    br_pattern: str = "*_BR*",
    glob: str = "**/*.tif*",
    workers: int = 8,
    save_br_projections: bool = True,
    skip_if_exists: bool = False,
    bigtiff: bool = True,
    compression: str = "zstd",
    compress_level: int = 3,
    debug_mode: bool = False,
    use_chunked: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    channel_name_map: dict[str, str] | None = None,
    sensor_qc_dir: str | None = None,
    scene_index: int | None = None,
    crop_region: dict[str, int] | None = None,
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
        Save median-projected BR images for QC, by default True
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
    use_chunked : bool, optional
        Use chunked I/O for memory-constrained systems, by default False.
        When False, loads entire stacks for maximum throughput.
    chunk_size : int, optional
        Z-slices per chunk when use_chunked=True, by default 32
    channel_name_map : dict[str, str], optional
        Mapping from channel indices to names (e.g., {"C0": "488", "C1": "640"}).
        Used to match raw file channels to BR file channels by name.
    sensor_qc_dir : str, optional
        Directory for SensorQC outputs (projections, metrics, column profiles).
        If None, defaults to out_path.parent / "SensorQC".
        QC outputs are saved per-scene with scene suffix.
    scene_index : int, optional
        Scene index for per-scene QC outputs (e.g., 0 for S0, 1 for S1).
        If None, extracted from in_path folder name (e.g., "filename_S0" -> 0).
    crop_region : dict[str, int], optional
        Scene's crop region on the sensor with keys: crop_y_min, crop_y_max,
        crop_x_min, crop_x_max. Used to crop BR image to match scene region.
        If None, falls back to center-crop based on raw file dimensions.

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
            all_exist = True
            for raw_file in raw_files:
                relative_path = raw_file.relative_to(in_path)
                output_file = out_path / relative_path
                if not output_file.exists():
                    all_exist = False
                    break
            if all_exist:
                logger.info(f"[SKIP] All {len(raw_files)} output files already exist - skipping BR subtraction for {in_path.name}")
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

    # Step 1: Get BR files
    if br_auto_detect:
        logger.info("Auto-detecting BR files...")
        br_file_map = find_black_reference_files(in_path, pattern=br_pattern)
    else:
        if not br_manual_paths:
            raise ValueError("Manual mode requires br_manual_paths")
        br_file_map = {ch: Path(p) for ch, p in br_manual_paths.items()}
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
            logger.info(f"Using cached BR images for: {br_files_list[0].name}")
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
            br_filename = br_file.stem
            br_cache_key = str(br_file)
            logger.info(f"Attempting multi-channel BR extraction from: {br_file.name}")
            try:
                multi_channel_br = load_br_all_channels(br_file, scene_index=0)
                # Check if we got meaningful channel names (not just "C0")
                if len(multi_channel_br) > 1 or (len(multi_channel_br) == 1 and list(multi_channel_br.keys())[0] != "C0"):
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
    with open(info_path, "w") as f:
        f.write("Black Reference Subtraction Info\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Mode: {'Auto-detect' if br_auto_detect else 'Manual'}\n")
        f.write(f"Input: {in_path}\n")
        f.write(f"Output: {out_path}\n")
        f.write(f"SensorQC: {qc_dir}\n\n")
        f.write("BR Files Used:\n")
        for channel, br_file in br_file_map.items():
            f.write(f"  {channel}: {br_file.name}\n")
        f.write("\nChannel Mapping Available:\n")
        # Show all channels in br_channel_map (includes named channels like "488", "640")
        for ch_key in sorted(br_channel_map.keys()):
            is_fallback = ch_key.startswith("C") and ch_key[1:].isdigit()
            ch_type = "(index fallback)" if is_fallback else "(named)"
            f.write(f"  {ch_key} {ch_type}\n")

    logger.info(f"Saved BR info: {info_path.name}")

    # Step 3: Find raw files
    raw_files = sorted(in_path.glob(glob))
    if not raw_files:
        raise FileNotFoundError(f"No raw files found with pattern '{glob}' in {in_path}")

    logger.info(f"Found {len(raw_files)} raw file(s) to process")

    # Step 3.5: Pre-crop BR images to match raw file dimensions (do this ONCE, not per-file)
    # Read the first raw file to get target dimensions
    first_raw = tifffile.imread(str(raw_files[0]))
    if first_raw.ndim == 2:
        target_y, target_x = first_raw.shape
    else:
        target_y, target_x = first_raw.shape[-2], first_raw.shape[-1]
    del first_raw  # Free memory

    # Pre-crop all BR images to match target dimensions
    # Use explicit crop_region if provided, else fall back to center-crop
    for ch_key, br_img in list(br_channel_map.items()):
        br_y, br_x = br_img.shape[0], br_img.shape[1]
        if crop_region is not None:
            # Use explicit crop region for this scene
            br_channel_map[ch_key] = crop_br_to_region(br_img, crop_region)
            cropped = br_channel_map[ch_key]
            logger.info(
                f"Cropped BR image '{ch_key}' from ({br_y}, {br_x}) to ({cropped.shape[0]}, {cropped.shape[1]}) "
                f"using scene crop region"
            )
        elif br_y != target_y or br_x != target_x:
            if br_y >= target_y and br_x >= target_x:
                # BR is larger - center crop to match raw dimensions (fallback)
                y_start = (br_y - target_y) // 2
                x_start = (br_x - target_x) // 2
                br_channel_map[ch_key] = br_img[y_start : y_start + target_y, x_start : x_start + target_x]
                logger.info(f"Center-cropped BR image '{ch_key}' from ({br_y}, {br_x}) to ({target_y}, {target_x})")
            else:
                raise ValueError(
                    f"BR image '{ch_key}' ({br_y}, {br_x}) is smaller than raw ({target_y}, {target_x}). "
                    f"Cannot perform subtraction."
                )

    # Step 3.6: Save per-scene QC outputs AFTER cropping
    # Use scene-specific cache key to save once per scene (not once per BR file)
    br_files_for_qc = list(br_file_map.values())
    if br_files_for_qc and save_br_projections:
        br_file = br_files_for_qc[0]
        br_filename = br_file.stem
        scene_qc_key = f"{br_file}{scene_suffix}"

        if not is_br_qc_saved(scene_qc_key):
            microscope_name = extract_microscope_name(str(br_file))
            acquisition_date = extract_acquisition_date(br_file)

            # Determine which channels to save QC for (exclude index fallback keys)
            qc_channels = [
                ch for ch in br_channel_map.keys()
                if not (ch.startswith("C") and ch[1:].isdigit())
            ]
            # If no named channels, use all
            if not qc_channels:
                qc_channels = list(br_channel_map.keys())

            logger.info(f"Saving per-scene QC outputs for {scene_suffix}: {qc_channels}")

            for ch_name in qc_channels:
                cropped_br = br_channel_map[ch_name]

                # Save projection with scene suffix
                proj_path = qc_dir / f"{br_filename}_BR_projection_{ch_name}{scene_suffix}.tif"
                tifffile.imwrite(str(proj_path), cropped_br)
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
                    scene=scene_suffix.lstrip("_"),  # "S0", "S1", etc.
                    append=True,
                )
                logger.info(
                    f"  Sensor metrics for {ch_name} {scene_suffix}: mean={metrics['mean']:.1f}, "
                    f"std={metrics['std']:.1f}, hot_pixels={metrics['hot_pixel_count']}"
                )

            # Column profile analysis with scene suffix
            try:
                col_results = save_br_column_analysis(
                    br_file, br_channel_map, qc_dir,
                    scene_index=scene_index,
                    scene_suffix=scene_suffix,
                )
                if col_results:
                    logger.info(f"  Saved column profile analysis for {len(col_results)} channel(s)")
            except Exception as e:
                logger.warning(f"  Column profile analysis failed: {e}")

            mark_br_qc_saved(scene_qc_key)
        else:
            logger.info(f"QC outputs already saved for {br_filename} {scene_suffix}, skipping")

    # Step 4: Process files in parallel
    success_count = 0
    failed_count = 0
    skipped_count = 0

    # Log channel name map if provided (for debugging)
    if channel_name_map:
        logger.info(f"Channel name map: {channel_name_map}")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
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
                use_chunked,
                chunk_size,
                channel_name_map,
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
    original_dtype = raw_stack.dtype

    # Convert to float for safe subtraction
    raw_float = raw_stack.astype(np.float32)

    # Subtract constant offset
    corrected = raw_float - float(offset_value)

    # Clip to valid range for dtype
    max_value = np.iinfo(original_dtype).max if np.issubdtype(original_dtype, np.integer) else corrected.max()
    corrected = np.clip(corrected, 0, max_value)

    # Convert back to original dtype
    return corrected.astype(original_dtype)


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
    use_chunked: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[str, str]:
    """Process a single raw file with pixel offset subtraction.

    Optimized version with:
    - Chunked I/O for memory efficiency (TIFF files)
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
    use_chunked : bool, optional
        Use chunked I/O for memory efficiency, by default True
    chunk_size : int, optional
        Number of Z-slices per chunk, by default DEFAULT_CHUNK_SIZE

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

        if output_file.exists() and skip_if_exists:
            return ("skipped", f"Output exists: {output_file.name}")

        # Get best compression if not specified
        if compression is None:
            compression, compress_level = get_best_compression()

        t_start = time.time()

        # Use chunked processing for TIFF files (memory efficient, parallel-friendly)
        if use_chunked and suffix in [".tif", ".tiff"]:
            log_step(f"Using chunked offset subtraction (chunk_size={chunk_size})", debug_mode)
            process_tiff_chunked_offset(
                raw_file,
                output_file,
                offset_value,
                chunk_size=chunk_size,
                compression=compression,
                compress_level=compress_level,
                bigtiff=bigtiff,
            )
        else:
            # Load raw stack based on file type (ND2/CZI or non-chunked TIFF)
            if suffix == ".nd2" or suffix == ".czi":
                try:
                    from bioio import BioImage

                    log_step(f"Loading {suffix.upper()} file with BioImage: {raw_file.name}", debug_mode)
                    img = BioImage(str(raw_file))

                    shape_info = img.dims
                    num_scenes = img.scenes if hasattr(img, "scenes") else ["0"]
                    num_channels = shape_info.C if hasattr(shape_info, "C") else 1
                    num_timepoints = shape_info.T if hasattr(shape_info, "T") else 1

                    logger.info(
                        f"Loaded {suffix} file: {len(num_scenes)} scene(s), {num_channels} channel(s), {num_timepoints} timepoint(s)"
                    )

                    if len(num_scenes) > 1:
                        logger.warning(
                            f"Multi-scene file detected ({len(num_scenes)} scenes). Only processing scene 0."
                        )
                    if num_channels > 1:
                        logger.warning(
                            f"Multi-channel file detected ({num_channels} channels). Only processing channel 0."
                        )
                    if num_timepoints > 1:
                        logger.warning(
                            f"Multi-timepoint file detected ({num_timepoints} timepoints). Only processing timepoint 0."
                        )

                    log_step("Computing dask array to numpy (C=0, T=0)", debug_mode)
                    raw_stack = img.get_image_dask_data("ZYX", C=0, T=0).compute()
                    logger.info(f"Loaded {suffix} file with bioio: {raw_stack.shape}")
                    log_array_operation(
                        f"Loaded {suffix.upper()} file",
                        raw_stack.shape,
                        str(raw_stack.dtype),
                        time.time() - t_start,
                        debug_mode,
                    )
                except ImportError:
                    if suffix == ".nd2":
                        logger.warning("bioio not available, falling back to nd2reader")
                        try:
                            from nd2reader import ND2Reader

                            with ND2Reader(str(raw_file)) as nd2:
                                raw_stack = np.array([nd2.get_frame_2D(z=z) for z in range(len(nd2))])
                            logger.info(f"Loaded ND2 file with nd2reader: {raw_stack.shape}")
                        except ImportError as e:
                            raise ValueError("Neither bioio nor nd2reader available for ND2 files") from e
                    else:
                        logger.error("bioio required for CZI files")
                        raise ValueError("bioio not available for CZI files") from None
            else:
                # Non-chunked TIFF loading
                log_step(f"Loading TIFF file: {raw_file.name}", debug_mode)
                raw_stack = tifffile.imread(str(raw_file))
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
                str(output_file),
                corrected,
                bigtiff=bigtiff,
                compression=compression if compression != "none" else None,
                compressionargs=compressionargs,
                metadata={"axes": "ZYX"},
                contiguous=True,  # Write as single block for faster I/O
            )
            if debug_mode:
                file_size_mb = output_file.stat().st_size / (1024**2)
                log_file_io("Wrote", output_file, file_size_mb, time.time() - t_write, debug_mode)

        total_time = time.time() - t_start
        log_step(f"Total processing time: {total_time:.2f}s", debug_mode)

        return ("success", f"Processed: {output_file.name}")

    except Exception as e:
        return ("failed", f"Error processing {raw_file.name}: {str(e)}")


def run_pixel_offset_subtraction(
    in_path: str,
    out_path: str,
    offset_value: int = 100,
    glob: str = "**/*.tif*",
    workers: int = 8,
    skip_if_exists: bool = False,
    bigtiff: bool = True,
    compression: str = "zstd",
    compress_level: int = 3,
    debug_mode: bool = False,
    use_chunked: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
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
    use_chunked : bool, optional
        Use chunked I/O for memory-constrained systems, by default False.
        When False, loads entire stacks for maximum throughput.
    chunk_size : int, optional
        Z-slices per chunk when use_chunked=True, by default 32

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
            all_exist = True
            for raw_file in raw_files_check:
                relative_path = raw_file.relative_to(in_path)
                output_file = out_path / relative_path.with_suffix(".tif")
                if not output_file.exists():
                    all_exist = False
                    break
            if all_exist:
                logger.info(f"[SKIP] All {len(raw_files_check)} output files already exist - skipping offset subtraction for {in_path.name}")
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
                use_chunked,
                chunk_size,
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
    batch_workers = int(params.get("denoise_batch_workers", 1))

    # Prevent nested parallelism: when batch_workers > 1, reduce inner workers to 1
    # to avoid thread explosion (batch_workers * blackref_workers threads)
    inner_workers = 1 if batch_workers > 1 else int(params.get("blackref_workers", 8))

    if output_callback:
        output_callback(f"[Batch BR] Using {batch_workers} parallel workers")
        if batch_workers > 1:
            output_callback(f"[Batch BR] Inner workers reduced to {inner_workers} to prevent thread explosion")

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
            br_manual_paths = find_black_reference_files(br_path_dir, pattern=br_pattern)
            br_manual_paths = {ch: str(p) for ch, p in br_manual_paths.items()}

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
                        save_br_projections=params.get("blackref_save_projections", True),
                        skip_if_exists=params.get("blackref_skip_if_exists", False),
                        bigtiff=params.get("blackref_bigtiff", True),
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
                    save_br_projections=params.get("blackref_save_projections", True),
                    skip_if_exists=params.get("blackref_skip_if_exists", False),
                    bigtiff=params.get("blackref_bigtiff", True),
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
