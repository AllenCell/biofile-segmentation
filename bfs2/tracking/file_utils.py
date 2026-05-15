"""File parsing, loading, and utility functions for tracking.

This module provides functions for:
- Parsing mask filenames to extract position, channel, and timepoint
- Grouping files by position and channel
- Loading mask files with error handling
- Estimating search radius from sample data

Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
Lines: 2252-2360, 2429-2444, 3135-3158
"""

import logging
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Try to import tifffile
try:
    import tifffile
except ImportError:
    tifffile = None
    logger.warning("tifffile not available, mask loading will fail")


def parse_filename(filename: str) -> Optional[dict[str, any]]:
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
    if basename.endswith('_cp_masks'):
        basename = basename[:-9]  # Remove '_cp_masks'

    # Pattern 1: Full format with position, channel, and timepoint
    # Example: 3500006851_B3_P0_C2_T001
    pattern1 = r'^(.+)_(P\d+)_(C\d+)_[Tt](\d+)$'
    match = re.match(pattern1, basename)

    if match:
        prefix = match.group(1)      # e.g., "3500006851_B3"
        position = match.group(2)    # e.g., "P0"
        channel = match.group(3)     # e.g., "C2"
        timepoint = int(match.group(4))  # e.g., "001" -> 1

        # Full position identifier includes prefix and position
        full_position = f"{prefix}_{position}"

        return {
            'position': position,
            'channel': channel,
            'timepoint': timepoint,
            'full_position': full_position
        }

    # Pattern 2: Try to extract P#, C#, and T# in any order
    position_match = re.search(r'_(P\d+)', basename)
    channel_match = re.search(r'_(C\d+)', basename)
    timepoint_match = re.search(r'_[Tt](\d+)', basename)

    if timepoint_match:
        timepoint = int(timepoint_match.group(1))
        position = position_match.group(1) if position_match else "P0"
        channel = channel_match.group(1) if channel_match else "C0"

        # Full position: everything before the timepoint marker
        tp_idx = basename.find(f"_T{timepoint_match.group(1)}")
        if tp_idx == -1:
            tp_idx = basename.find(f"_t{timepoint_match.group(1)}")

        if tp_idx > 0:
            full_position = basename[:tp_idx]
        else:
            full_position = basename

        return {
            'position': position,
            'channel': channel,
            'timepoint': timepoint,
            'full_position': full_position
        }

    # Pattern 3: Just extract timepoint if nothing else works
    timepoint_match = re.search(r'(\d{3,})', basename)
    if timepoint_match:
        timepoint = int(timepoint_match.group(1))

        return {
            'position': 'P0',
            'channel': 'C0',
            'timepoint': timepoint,
            'full_position': basename.split('_')[0] if '_' in basename else basename
        }

    logger.warning(f"Could not parse filename: {filename}")
    return None


def extract_timepoint_from_filename(filename: str) -> Optional[int]:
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
        r'_[Tt](\d+)',      # _T001_ or _t001_
        r'_time(\d+)',      # _time001_
        r'_(\d{3,})',       # _001_ (3+ digits)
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


def group_files_by_position_and_channel(file_list: list[str]) -> dict[tuple[str, str], list[tuple[str, int]]]:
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
    grouped_files = defaultdict(list)

    for file_path in file_list:
        filename = os.path.basename(file_path)
        parsed = parse_filename(filename)

        if parsed:
            key = (parsed['full_position'], parsed['channel'])
            grouped_files[key].append((file_path, parsed['timepoint']))

    # Sort files within each group by timepoint
    for key in grouped_files:
        grouped_files[key].sort(key=lambda x: x[1])

    return dict(grouped_files)


def load_single_mask(file_path: str, debug_mode: bool = False) -> Optional[np.ndarray]:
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
            size_mb = getattr(mask, 'nbytes', 0) / 1e6
            logger.info(f"Loaded mask {file_path}: shape={mask.shape}, dtype={mask.dtype}, size={size_mb:.2f}MB")

        return mask

    except Exception as e:
        logger.error(f"ERROR loading {file_path}: {e}")
        return None


def estimate_search_radius(mask_files: list[str], sample_size: int = 5) -> float:
    """Estimate a reasonable search radius based on average nucleus diameter.

    Samples a few mask files and computes average nucleus diameter using
    regionprops. Search radius is set to 2.5× the average diameter.

    Parameters
    ----------
    mask_files : List[str]
        List of mask file paths.
    sample_size : int, optional
        Number of files to sample for estimation, by default 5.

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
    >>> radius = estimate_search_radius(mask_files, sample_size=2)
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
                diameters.append(p.equivalent_diameter)

        except Exception as e:
            logger.warning(f"Could not process {file_path} for search radius estimation: {e}")
            continue

    if not diameters:
        logger.warning("Could not estimate search radius, using default value")
        return 20.0

    avg_diameter = np.mean(diameters)

    # A good search radius is typically 2-3x the average diameter
    search_radius = avg_diameter * 2.5

    logger.info(f"Estimated average nucleus diameter: {avg_diameter:.2f} pixels. "
                f"Setting search_radius to {search_radius:.2f} pixels.")

    return float(search_radius)


def find_mask_files(input_dir: Path, pattern: str = "*_cp_masks.tif*") -> list[Path]:
    """Find all mask files in input directory matching pattern.

    Parameters
    ----------
    input_dir : Path
        Directory to search for mask files.
    pattern : str, optional
        Glob pattern for mask files, by default "*_cp_masks.tif*".

    Returns
    -------
    List[Path]
        Sorted list of mask file paths.

    Examples
    --------
    >>> mask_files = find_mask_files(Path("segment_output"))
    >>> print(f"Found {len(mask_files)} mask files")
    """
    input_dir = Path(input_dir)

    if not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        return []

    if not input_dir.is_dir():
        logger.error(f"Input path is not a directory: {input_dir}")
        return []

    # Search for mask files
    mask_files = sorted(input_dir.glob(pattern))

    logger.info(f"Found {len(mask_files)} mask files in {input_dir}")

    return mask_files

