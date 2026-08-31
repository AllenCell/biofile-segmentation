"""File parsing, loading, and utility functions for tracking.

This module provides functions for:
- Parsing mask filenames to extract position, channel, and timepoint
- Grouping files by position and channel
- Loading mask files with error handling
- Estimating search radius from sample data
- Comprehensive mask population analysis for auto-tuning

Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
Lines: 2252-2360, 2429-2444, 3135-3158
"""

from __future__ import annotations

import logging
import os
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.utils.channel_naming import find_channel_token

logger = logging.getLogger(__name__)

# Try to import tifffile
try:
    import tifffile
except ImportError:
    tifffile = None
    logger.warning("tifffile not available, mask loading will fail")


def parse_filename(filename: str) -> dict[str, Any] | None:
    """Parse filename to extract position, channel, and timepoint information.

    Supports multiple naming conventions:
    1. Full format: {id}_{well}_{pos}_{chan}_T{tp}_cp_masks.tif
    2. Standard format: {name}_T{tp}_cp_masks.tif
    3. Simple format: {name}_t{tp}_cp_masks.tif

    Parameters
    ----------
    filename : str
        Filename to parse (with or without extension).

    Returns
    -------
    dict or None
        Dictionary with keys: 'position', 'channel', 'timepoint', 'full_position'
        Returns None if filename cannot be parsed.

    Examples
    --------
    >>> parse_filename("3500006851_B3_P0_C2_T001_cp_masks.tif")
    {'position': 'P0', 'channel': 'C2', 'timepoint': 1, 'full_position': '3500006851_B3_P0'}

    >>> parse_filename("mydata_T005_cp_masks.tif")
    {'position': 'P0', 'channel': 'C0', 'timepoint': 5, 'full_position': 'mydata'}
    """
    # Remove extension
    basename = Path(filename).stem

    # Remove _cp_masks suffix if present
    if basename.endswith("_cp_masks"):
        basename = basename[:-9]  # Remove '_cp_masks'

    # Pattern 1: Full format with position, channel, and timepoint
    # Example: 3500006851_B3_P0_C2_T001
    pattern1 = r"^(.+)_(P\d+)_(C\d+)_[Tt](\d+)$"
    match = re.match(pattern1, basename)

    if match:
        prefix = match.group(1)  # e.g., "3500006851_B3"
        position = match.group(2)  # e.g., "P0"
        channel = match.group(3)  # e.g., "C2"
        timepoint = int(match.group(4))  # e.g., "001" -> 1

        # Full position identifier includes prefix and position
        full_position = f"{prefix}_{position}"

        return {"position": position, "channel": channel, "timepoint": timepoint, "full_position": full_position}

    # Pattern 2: Try to extract S# (scene), P# (position), C# (channel), and T# (timepoint)
    scene_match = re.search(r"_(S\d+)", basename)
    position_match = re.search(r"_(P\d+)", basename)
    channel_token = find_channel_token(basename)
    timepoint_match = re.search(r"_[Tt](\d+)", basename)

    if timepoint_match:
        timepoint = int(timepoint_match.group(1))
        # Use scene as position identifier if available, else P#
        if scene_match:
            position = scene_match.group(1)  # e.g., "S1"
        elif position_match:
            position = position_match.group(1)  # e.g., "P0"
        else:
            position = "P0"
        channel = f"C{int(channel_token.group(1))}" if channel_token else "C0"

        # Full position: everything before the channel marker (exclude channel from full_position)
        # This prevents double-channel suffixes like _C1_C1
        if channel_token:
            # Slice at the matched token itself. Rebuilding a search string from
            # the parsed int loses zero padding (_C01_ -> "C1"), and the search
            # would then land on the row-C well (_C11_) instead.
            chan_idx = channel_token.start()
            if chan_idx > 0:
                full_position = basename[:chan_idx]
            else:
                # Fallback: everything before timepoint
                tp_idx = basename.find(f"_T{timepoint_match.group(1)}")
                if tp_idx == -1:
                    tp_idx = basename.find(f"_t{timepoint_match.group(1)}")
                full_position = basename[:tp_idx] if tp_idx > 0 else basename
        else:
            # No channel found, use everything before timepoint
            tp_idx = basename.find(f"_T{timepoint_match.group(1)}")
            if tp_idx == -1:
                tp_idx = basename.find(f"_t{timepoint_match.group(1)}")
            full_position = basename[:tp_idx] if tp_idx > 0 else basename

        return {"position": position, "channel": channel, "timepoint": timepoint, "full_position": full_position}

    # Pattern 3: Just extract timepoint if nothing else works
    timepoint_match = re.search(r"(\d{3,})", basename)
    if timepoint_match:
        timepoint = int(timepoint_match.group(1))

        return {
            "position": "P0",
            "channel": "C0",
            "timepoint": timepoint,
            "full_position": basename.split("_")[0] if "_" in basename else basename,
        }

    logger.warning(f"Could not parse filename: {filename}")
    return None


def extract_timepoint_from_filename(filename: str) -> int | None:
    """Extract timepoint number from filename.

    Parameters
    ----------
    filename : str
        Filename to parse.

    Returns
    -------
    int or None
        Timepoint number, or None if not found.

    Examples
    --------
    >>> extract_timepoint_from_filename("data_T001_cp_masks.tif")
    1
    >>> extract_timepoint_from_filename("data_t042_cp_masks.tif")
    42
    """
    # Common patterns: _T001_, _t001_, _time001_, etc.
    patterns = [
        r"_[Tt](\d+)",  # _T001_ or _t001_
        r"_time(\d+)",  # _time001_
        r"_(\d{3,})",  # _001_ (3+ digits)
    ]

    for pattern in patterns:
        match = re.search(pattern, filename)
        if match:
            return int(match.group(1))

    return None


def sort_files_by_timepoint(file_list: list[str]) -> list[str]:
    """Sort files by timepoint number.

    Parameters
    ----------
    file_list : List[str]
        List of file paths to sort.

    Returns
    -------
    List[str]
        Sorted list of file paths by timepoint.
    """

    def get_timepoint_key(filepath):
        filename = os.path.basename(filepath)
        timepoint = extract_timepoint_from_filename(filename)
        return timepoint if timepoint is not None else 0

    return sorted(file_list, key=get_timepoint_key)


def group_files_by_position_and_channel(
    file_list: Sequence[str | Path],
) -> dict[tuple[str, str], list[tuple[str, int]]]:
    """Group files by position and channel.

    Parameters
    ----------
    file_list : List[str]
        List of file paths to group.

    Returns
    -------
    dict
        Dictionary mapping (position, channel) tuples to lists of (file_path, timepoint) tuples.
        Files within each group are sorted by timepoint.

    Examples
    --------
    >>> files = ["data_P0_C1_T001_cp_masks.tif", "data_P0_C1_T002_cp_masks.tif"]
    >>> grouped = group_files_by_position_and_channel(files)
    >>> list(grouped.keys())
    [('data_P0', 'C1')]
    """
    # A bare str is itself a Sequence[str], so it would iterate character by
    # character and silently produce nothing. Reject it where the mistake is
    # visible rather than returning an empty grouping.
    if isinstance(file_list, (str, Path)):
        raise TypeError(
            f"group_files_by_position_and_channel takes a sequence of paths, not a single "
            f"{type(file_list).__name__}. Pass [path] rather than path."
        )

    grouped_files = defaultdict(list)

    for file_path in file_list:
        filename = os.path.basename(file_path)
        parsed = parse_filename(filename)

        if parsed:
            key = (parsed["full_position"], parsed["channel"])
            # str(): the declared return is list[tuple[str, int]], and Path
            # elements are accepted on the way in.
            grouped_files[key].append((str(file_path), parsed["timepoint"]))

    # Sort files within each group by timepoint
    for key in grouped_files:
        grouped_files[key].sort(key=lambda x: x[1])

    return dict(grouped_files)


def load_single_mask(file_path: str, debug_mode: bool = False) -> np.ndarray | None:
    """Load a single mask file with error handling.

    Uses tifffile's memory-mapped reading where possible to reduce I/O overhead.
    Ensures mask is uint16 dtype.

    Parameters
    ----------
    file_path : str
        Path to mask file.
    debug_mode : bool, optional
        Enable verbose logging, by default False.

    Returns
    -------
    np.ndarray or None
        Loaded mask as uint16 array, or None if loading failed.

    Notes
    -----
    Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
    Lines: 2429-2444
    """
    if tifffile is None:
        logger.error("tifffile not available, cannot load masks")
        return None

    try:
        mask = tifffile.imread(file_path, out=None, maxworkers=1)

        # Ensure uint16 dtype
        if mask.dtype != np.uint16:
            if debug_mode:
                logger.warning(f"Converting mask {file_path} from {mask.dtype} to uint16")
            mask = mask.astype(np.uint16, copy=False)

        if debug_mode:
            size_mb = getattr(mask, "nbytes", 0) / 1e6
            logger.info(f"Loaded mask {file_path}: shape={mask.shape}, dtype={mask.dtype}, size={size_mb:.2f}MB")

        return mask

    except Exception as e:
        logger.error(f"ERROR loading {file_path}: {e}")
        return None


def estimate_search_radius(
    mask_files: list[str],
    sample_size: int = 5,
    anisotropy_ratio: float | None = None,
) -> float:
    """Estimate a reasonable search radius based on average nucleus diameter.

    Samples a few mask files and computes average nucleus diameter using
    regionprops bounding box. Search radius is set to 2.5× the average diameter.

    For 3D masks with anisotropic voxels, accounts for Z extent scaled by
    anisotropy ratio to ensure search radius covers 3D movement.

    Parameters
    ----------
    mask_files : List[str]
        List of mask file paths.
    sample_size : int, optional
        Number of files to sample for estimation, by default 5.
    anisotropy_ratio : float, optional
        Z/XY anisotropy ratio (z_spacing / xy_pixel_size). If provided,
        Z extent is scaled to XY-equivalent pixels for proper 3D tracking.
        Typical values: 2-4 for confocal microscopy.

    Returns
    -------
    float
        Estimated search radius in pixels. Returns 20.0 as fallback if estimation fails.

    Notes
    -----
    Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
    Lines: 3135-3158

    Examples
    --------
    >>> mask_files = ["data_T001_cp_masks.tif", "data_T002_cp_masks.tif"]
    >>> radius = estimate_search_radius(mask_files, sample_size=2, anisotropy_ratio=3.0)
    >>> print(f"Estimated radius: {radius:.2f} pixels")
    """
    try:
        from skimage.measure import regionprops
    except ImportError:
        logger.warning("scikit-image not available, using default search radius")
        return 20.0

    if tifffile is None:
        logger.warning("tifffile not available, using default search radius")
        return 20.0

    diameters = []

    # Sample a few files for speed
    sample_files = sorted(mask_files)[:sample_size] if len(mask_files) > sample_size else mask_files

    for file_path in sample_files:
        try:
            mask = tifffile.imread(file_path)
            props = regionprops(mask)

            for p in props:
                # For 3D masks (Z, Y, X), bbox is (min_z, min_y, min_x, max_z, max_y, max_x)
                # For 2D masks (Y, X), bbox is (min_y, min_x, max_y, max_x)
                bbox = p.bbox
                if len(bbox) == 6:
                    # 3D mask: extract extents
                    z_extent = bbox[3] - bbox[0]  # max_z - min_z (in Z slices)
                    y_extent = bbox[4] - bbox[1]  # max_y - min_y (in XY pixels)
                    x_extent = bbox[5] - bbox[2]  # max_x - min_x (in XY pixels)

                    # XY diameter is average of Y and X extents
                    xy_diameter = (y_extent + x_extent) / 2.0

                    # Convert Z extent to XY-equivalent pixels using anisotropy ratio
                    # anisotropy_ratio = z_spacing / xy_spacing
                    # z_physical = z_extent * z_spacing = z_extent * anisotropy_ratio * xy_spacing
                    # z_in_xy_pixels = z_physical / xy_spacing = z_extent * anisotropy_ratio
                    if anisotropy_ratio and anisotropy_ratio > 0:
                        z_diameter_xy_equiv = z_extent * anisotropy_ratio
                    else:
                        # Without anisotropy info, assume isotropic (ratio=1)
                        z_diameter_xy_equiv = z_extent

                    # Use the maximum extent as the effective diameter for search radius
                    # This ensures search radius covers movement in any direction
                    effective_diameter = max(xy_diameter, z_diameter_xy_equiv)
                    diameters.append(effective_diameter)

                elif len(bbox) == 4:
                    # 2D mask
                    y_extent = bbox[2] - bbox[0]  # max_y - min_y
                    x_extent = bbox[3] - bbox[1]  # max_x - min_x
                    xy_diameter = (y_extent + x_extent) / 2.0
                    diameters.append(xy_diameter)
                else:
                    # Fallback to equivalent_diameter
                    diameters.append(p.equivalent_diameter)

        except Exception as e:
            logger.warning(f"Could not process {file_path} for search radius estimation: {e}")
            continue

    if not diameters:
        logger.warning("Could not estimate search radius, using default value")
        return 20.0

    avg_diameter = np.median(diameters)  # Use median to be robust to outliers

    # A good search radius is typically 2-3x the average diameter
    search_radius = avg_diameter * 2.5

    logger.info(
        f"Estimated average nucleus diameter: {avg_diameter:.2f} pixels "
        f"(anisotropy_ratio={anisotropy_ratio}). "
        f"Setting search_radius to {search_radius:.2f} pixels."
    )

    return float(search_radius)


def find_mask_files(
    input_dir: Path,
    pattern: str = "*_cp_masks.tif*",
    recursive: bool = True,
    channel_filter: int | str | None = None,
) -> list[Path]:
    """Find all mask files in input directory matching pattern.

    Parameters
    ----------
    input_dir : Path
        Directory to search for mask files.
    pattern : str, optional
        Glob pattern for mask files, by default "*_cp_masks.tif*".
    recursive : bool, optional
        If True, search recursively into subdirectories (scene folders).
        Default is True to support scene-specific subfolders like *_S0, *_S1.
    channel_filter : int or str, optional
        If provided, only return masks from this channel.
        Can be an integer (e.g., 1 for C1) or string pattern (e.g., "C1", "_C1_").
        This is used to filter nuclei masks from cyto masks when both exist.

    Returns
    -------
    List[Path]
        Sorted list of mask file paths.

    Examples
    --------
    >>> # Find all masks
    >>> mask_files = find_mask_files(Path("segment_output"))
    >>> print(f"Found {len(mask_files)} mask files")

    >>> # Find only nuclei channel masks (channel 1)
    >>> nuclei_masks = find_mask_files(Path("segment_output"), channel_filter=1)
    >>> print(f"Found {len(nuclei_masks)} nuclei mask files")
    """
    input_dir = Path(input_dir)

    if not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        return []

    if not input_dir.is_dir():
        logger.error(f"Input path is not a directory: {input_dir}")
        return []

    # Search for mask files (recursively by default to find files in scene subfolders)
    if recursive:
        mask_files = sorted(input_dir.rglob(pattern))
    else:
        mask_files = sorted(input_dir.glob(pattern))

    # Apply channel filter if specified
    if channel_filter is not None:
        # Build channel pattern to match in filename
        if isinstance(channel_filter, int):
            # Integer channel index - match patterns like _C1_ or _C01_
            channel_patterns = [f"_C{channel_filter}_", f"_C{channel_filter:02d}_"]
        else:
            # String pattern - use as-is or wrap with underscores
            channel_str = str(channel_filter)
            if channel_str.startswith("_") or channel_str.endswith("_"):
                channel_patterns = [channel_str]
            else:
                channel_patterns = [f"_{channel_str}_", channel_str]

        # Filter files that match any of the channel patterns
        filtered_files = []
        for f in mask_files:
            fname = f.name
            if any(cp in fname for cp in channel_patterns):
                filtered_files.append(f)

        logger.info(
            f"Found {len(mask_files)} mask files, filtered to {len(filtered_files)} "
            f"for channel {channel_filter} in {input_dir}"
        )
        mask_files = filtered_files
    else:
        logger.info(f"Found {len(mask_files)} mask files in {input_dir} (recursive={recursive})")

    return mask_files


@dataclass
class MaskStatistics:
    """Comprehensive statistics from mask analysis for auto-tuning.

    Contains measurements from analyzing segmentation masks that can be used
    to automatically estimate tracking parameters.

    Attributes
    ----------
    sample_files : int
        Number of mask files analyzed.
    total_objects : int
        Total number of objects across all analyzed frames.
    objects_per_frame : float
        Average number of objects per frame.
    objects_per_frame_std : float
        Standard deviation of objects per frame.

    # Size statistics (in voxels for volume, pixels for 2D equivalent diameter)
    median_volume : float
        Median object volume in voxels.
    mean_volume : float
        Mean object volume in voxels.
    std_volume : float
        Standard deviation of volume.
    volume_cv : float
        Coefficient of variation of volume (std/mean).
    volume_percentiles : dict[str, float]
        Volume percentiles (5th, 25th, 50th, 75th, 95th).

    # Diameter statistics (XY-equivalent diameter)
    median_diameter : float
        Median equivalent diameter in pixels.
    mean_diameter : float
        Mean equivalent diameter in pixels.
    std_diameter : float
        Standard deviation of diameter.

    # 3D-specific statistics
    median_z_extent : float
        Median Z extent in slices.
    mean_z_extent : float
        Mean Z extent in slices.
    median_xy_extent : float
        Median XY extent in pixels.
    effective_3d_diameter : float
        Effective 3D diameter accounting for anisotropy.

    # Spatial statistics
    median_spacing : float
        Median nearest-neighbor distance between objects.
    mean_spacing : float
        Mean nearest-neighbor distance.
    density_per_volume : float
        Objects per unit volume (approximate).

    # Recommended parameters
    recommended_search_radius : float
        Recommended search radius (2.5 × median_diameter).
    recommended_max_gap_distance : float
        Recommended max gap distance (2 × search_radius).
    estimated_anisotropy_ratio : float | None
        Estimated Z/XY anisotropy ratio from object shapes.

    # Metadata
    is_3d : bool
        Whether masks are 3D (have Z dimension).
    mask_shape : tuple
        Shape of the analyzed masks.
    """

    sample_files: int = 0
    total_objects: int = 0
    objects_per_frame: float = 0.0
    objects_per_frame_std: float = 0.0

    # Size statistics
    median_volume: float = 0.0
    mean_volume: float = 0.0
    std_volume: float = 0.0
    volume_cv: float = 0.0
    volume_percentiles: dict[str, float] = field(default_factory=dict)

    # Diameter statistics
    median_diameter: float = 0.0
    mean_diameter: float = 0.0
    std_diameter: float = 0.0

    # 3D-specific statistics
    median_z_extent: float = 0.0
    mean_z_extent: float = 0.0
    median_xy_extent: float = 0.0
    effective_3d_diameter: float = 0.0

    # Spatial statistics
    median_spacing: float = 0.0
    mean_spacing: float = 0.0
    density_per_volume: float = 0.0

    # Recommended parameters
    recommended_search_radius: float = 20.0
    recommended_max_gap_distance: float = 40.0
    estimated_anisotropy_ratio: float | None = None

    # Metadata
    is_3d: bool = False
    mask_shape: tuple = ()


def analyze_mask_population(
    mask_files: list[str],
    sample_size: int = 10,
    anisotropy_ratio: float | None = None,
) -> MaskStatistics:
    """Analyze mask population to extract comprehensive statistics for auto-tuning.

    Samples mask files and computes detailed statistics about object sizes,
    shapes, and spatial distribution. These statistics can be used to
    automatically estimate optimal tracking parameters.

    Parameters
    ----------
    mask_files : List[str]
        List of mask file paths.
    sample_size : int, optional
        Number of files to sample for analysis, by default 10.
    anisotropy_ratio : float, optional
        Z/XY anisotropy ratio. If provided, used for 3D diameter calculation.
        If None, will be estimated from object shapes.

    Returns
    -------
    MaskStatistics
        Comprehensive statistics about the mask population.

    Examples
    --------
    >>> mask_files = ["data_T001_cp_masks.tif", "data_T002_cp_masks.tif"]
    >>> stats = analyze_mask_population(mask_files, sample_size=5)
    >>> print(f"Median diameter: {stats.median_diameter:.1f} px")
    >>> print(f"Recommended search radius: {stats.recommended_search_radius:.1f} px")
    """
    try:
        from skimage.measure import regionprops
    except ImportError:
        logger.warning("scikit-image not available, returning default statistics")
        return MaskStatistics()

    if tifffile is None:
        logger.warning("tifffile not available, returning default statistics")
        return MaskStatistics()

    if not mask_files:
        logger.warning("No mask files provided")
        return MaskStatistics()

    # Sample files evenly across the dataset
    if len(mask_files) > sample_size:
        indices = np.linspace(0, len(mask_files) - 1, sample_size, dtype=int)
        sample_files = [mask_files[i] for i in indices]
    else:
        sample_files = mask_files

    # Collect statistics
    volumes = []
    xy_diameters = []
    z_extents = []
    xy_extents = []
    centroids = []
    objects_per_frame = []
    mask_shape = None
    is_3d = False

    for file_path in sample_files:
        try:
            mask = tifffile.imread(file_path)
            if mask_shape is None:
                mask_shape = mask.shape
                is_3d = len(mask.shape) == 3

            props = regionprops(mask)
            objects_per_frame.append(len(props))

            for p in props:
                volumes.append(p.area)  # In 3D, area is actually volume
                bbox = p.bbox

                if len(bbox) == 6:
                    # 3D mask: (min_z, min_y, min_x, max_z, max_y, max_x)
                    z_extent = bbox[3] - bbox[0]
                    y_extent = bbox[4] - bbox[1]
                    x_extent = bbox[5] - bbox[2]

                    z_extents.append(z_extent)
                    xy_extent = (y_extent + x_extent) / 2.0
                    xy_extents.append(xy_extent)
                    xy_diameters.append(xy_extent)

                    # Store centroid for spacing calculation
                    centroids.append(p.centroid)

                elif len(bbox) == 4:
                    # 2D mask: (min_y, min_x, max_y, max_x)
                    y_extent = bbox[2] - bbox[0]
                    x_extent = bbox[3] - bbox[1]
                    xy_extent = (y_extent + x_extent) / 2.0
                    xy_extents.append(xy_extent)
                    xy_diameters.append(xy_extent)
                    centroids.append(p.centroid)

        except Exception as e:
            logger.warning(f"Could not process {file_path}: {e}")
            continue

    if not volumes:
        logger.warning("No objects found in sampled masks")
        return MaskStatistics()

    # Convert to numpy arrays
    volumes = np.array(volumes, dtype=float)
    xy_diameters = np.array(xy_diameters, dtype=float)
    objects_per_frame = np.array(objects_per_frame, dtype=float)

    # Calculate volume statistics
    median_volume = float(np.median(volumes))
    mean_volume = float(np.mean(volumes))
    std_volume = float(np.std(volumes))
    volume_cv = std_volume / mean_volume if mean_volume > 0 else 0.0

    volume_percentiles = {
        "5th": float(np.percentile(volumes, 5)),
        "25th": float(np.percentile(volumes, 25)),
        "50th": float(np.percentile(volumes, 50)),
        "75th": float(np.percentile(volumes, 75)),
        "95th": float(np.percentile(volumes, 95)),
    }

    # Calculate diameter statistics
    median_diameter = float(np.median(xy_diameters))
    mean_diameter = float(np.mean(xy_diameters))
    std_diameter = float(np.std(xy_diameters))

    # 3D-specific statistics
    median_z_extent = 0.0
    mean_z_extent = 0.0
    median_xy_extent = float(np.median(xy_extents)) if xy_extents else 0.0
    effective_3d_diameter = median_diameter

    estimated_aniso = anisotropy_ratio

    if z_extents:
        z_extents = np.array(z_extents, dtype=float)
        median_z_extent = float(np.median(z_extents))
        mean_z_extent = float(np.mean(z_extents))

        # Estimate anisotropy if not provided
        # Assume nuclei are roughly spherical, so Z extent should equal XY extent
        # in physical units. anisotropy_ratio = z_physical_per_voxel / xy_physical_per_pixel
        if anisotropy_ratio is None and median_xy_extent > 0 and median_z_extent > 0:
            # If nuclei are spherical, then: z_extent_pixels * z_spacing = xy_extent * xy_spacing
            # So: anisotropy = z_spacing / xy_spacing = xy_extent / z_extent
            estimated_aniso = median_xy_extent / median_z_extent
            estimated_aniso = max(1.0, min(10.0, estimated_aniso))  # Clamp to reasonable range

        # Calculate effective 3D diameter
        if anisotropy_ratio is not None:
            z_diameter_xy_equiv = median_z_extent * anisotropy_ratio
        elif estimated_aniso is not None:
            z_diameter_xy_equiv = median_z_extent * estimated_aniso
        else:
            z_diameter_xy_equiv = median_z_extent

        effective_3d_diameter = max(median_xy_extent, z_diameter_xy_equiv)

    # Calculate spacing statistics (nearest neighbor distances)
    median_spacing = 0.0
    mean_spacing = 0.0

    if len(centroids) >= 2:
        try:
            from scipy.spatial import cKDTree

            centroids_array = np.array(centroids)
            tree = cKDTree(centroids_array)
            # Find nearest neighbor for each point (excluding self)
            distances, _ = tree.query(centroids_array, k=2)
            nn_distances = distances[:, 1]  # Second closest (first is self with distance 0)
            median_spacing = float(np.median(nn_distances))
            mean_spacing = float(np.mean(nn_distances))
        except ImportError:
            pass
        except Exception as e:
            logger.debug(f"Could not calculate spacing: {e}")

    # Calculate density
    density_per_volume = 0.0
    if mask_shape and np.prod(mask_shape) > 0:
        total_volume = np.prod(mask_shape)
        avg_objects = np.mean(objects_per_frame) if len(objects_per_frame) > 0 else 0
        density_per_volume = avg_objects / total_volume * 1e6  # Objects per million voxels

    # Recommended parameters
    # Search radius: 2.5× median diameter for slow-moving cells
    recommended_search_radius = effective_3d_diameter * 2.5

    # Max gap distance: 2× search radius
    recommended_max_gap_distance = recommended_search_radius * 2.0

    return MaskStatistics(
        sample_files=len(sample_files),
        total_objects=len(volumes),
        objects_per_frame=float(np.mean(objects_per_frame)),
        objects_per_frame_std=float(np.std(objects_per_frame)),
        median_volume=median_volume,
        mean_volume=mean_volume,
        std_volume=std_volume,
        volume_cv=volume_cv,
        volume_percentiles=volume_percentiles,
        median_diameter=median_diameter,
        mean_diameter=mean_diameter,
        std_diameter=std_diameter,
        median_z_extent=median_z_extent,
        mean_z_extent=mean_z_extent,
        median_xy_extent=median_xy_extent,
        effective_3d_diameter=effective_3d_diameter,
        median_spacing=median_spacing,
        mean_spacing=mean_spacing,
        density_per_volume=density_per_volume,
        recommended_search_radius=recommended_search_radius,
        recommended_max_gap_distance=recommended_max_gap_distance,
        estimated_anisotropy_ratio=estimated_aniso,
        is_3d=is_3d,
        mask_shape=mask_shape or (),
    )
