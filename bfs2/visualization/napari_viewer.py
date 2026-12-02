"""
Napari viewer initialization and layer management for tracked nuclei visualization.

Provides functions for creating Napari layers with optimal settings for 4D
microscopy data, including lazy-loaded images, tracked labels, and track lines.

Original source: view_tracked_nuclei_magicgui_fast_nojson_ViewSingleTrack_SetBlending_additive2.py
Lines: 226-450, 883-1111, 1185-1433
"""

import functools
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from bfs2.utils.channel_naming import parse_channel_index
from bfs2.utils.folder_naming import scenes_in_filenames

# Import cross-platform path utilities
from bfs2.utils.path_utils import (
    safe_glob,
)

from .dask_loaders import create_lazy_stack, extract_timepoint, validate_file_alignment

#: One channel's loaded layers: ``(image, labels, tracks, is_tracked)``.
#:
#: The image and label slots are ``Any`` rather than ``object`` because they are
#: deliberately backend-polymorphic: a numpy array, a lazy Dask array, or a LIST
#: of either for a multiscale pyramid. ``object`` understated that and forced
#: every consumer to re-narrow before reading ``.shape`` / ``.ndim``.
ChannelLayers = tuple[Any, Any, "np.ndarray | None", bool]
#: ``{channel_index: ChannelLayers}`` -- what the position loaders return.
ChannelData = dict[int, ChannelLayers]


def load_tracks_from_json(json_path: str) -> np.ndarray | None:
    """
    Load tracks from tracking_data.json and format for Napari Tracks layer.

    Parameters
    ----------
    json_path : str
        Path to tracking_data.json file

    Returns
    -------
    tracks : np.ndarray or None
        Array with shape (N, 5) and columns: [track_id, time, z, y, x]
        Returns None if file not found or parsing fails

    Notes
    -----
    Original function: tracks_from_json() at line 226

    Time values are converted from 1-based (file naming) to 0-based (Napari).
    Includes diagnostic logging for coverage gaps.

    Examples
    --------
    >>> tracks = load_tracks_from_json("data/pos1/tracking_data.json")
    >>> print(tracks.shape)
    (45890, 5)
    >>> print(tracks[0])  # First point: [track_id, t, z, y, x]
    [1.0, 0.0, 50.5, 700.2, 820.1]
    """
    if not os.path.exists(json_path):
        print(f"[DIAG] tracking JSON not found: {json_path}")
        return None

    print(f"[DIAG] Loading tracking JSON: {json_path} ({os.path.getsize(json_path)} bytes)")

    with open(json_path) as fh:
        data = json.load(fh)

    n_tracks = len(data.get("tracks", {}))
    print(f"[DIAG] JSON contains {n_tracks} tracks")
    if n_tracks == 0:
        print("[WARN] JSON has 'tracks' key but it is empty")
        return None

    rows = []
    timepoints_seen = set()
    skipped_bad_centroid = 0
    skipped_exception = 0

    # Parse all track points (line 238)
    for tid, nuclei in data.get("tracks", {}).items():
        for n in nuclei:
            try:
                track_id = int(tid)
                t = int(n.get("timepoint", 0)) - 1  # Napari is 0-based
                centroid = n.get("centroid", [0, 0, 0])
                if len(centroid) != 3:
                    skipped_bad_centroid += 1
                    continue
                z, y, x = centroid
                rows.append([track_id, t, z, y, x])
                timepoints_seen.add(t)
            except Exception as exc:
                skipped_exception += 1
                if skipped_exception <= 3:
                    print(f"[DIAG] Parse error for track {tid}: {exc} | nucleus={n}")
                continue

    if skipped_bad_centroid > 0:
        print(f"[DIAG] Skipped {skipped_bad_centroid} nuclei with bad centroid (len != 3)")
    if skipped_exception > 0:
        print(f"[DIAG] Skipped {skipped_exception} nuclei due to parse errors")

    if not rows:
        print("[WARN] No track rows parsed from JSON")
        return None

    # Coverage diagnostics (line 257)
    if timepoints_seen:
        tmin, tmax = min(timepoints_seen), max(timepoints_seen)
        print(f"[INFO] JSON time coverage (napari 0-based): t={tmin}..{tmax}")
        for tt in range(tmin, tmax + 1):
            if tt not in timepoints_seen:
                print(f"[WARN] JSON time coverage gap at napari t={tt} (1-based={tt + 1})")
                break
    else:
        print("[WARN] No timepoints found in JSON")

    return np.asarray(rows, float)


def load_lineage_graph_from_json(json_path: str) -> dict[int, list[int]]:
    """
    Build lineage graph (child -> [parent_ids]) from tracking_data.json.

    Parameters
    ----------
    json_path : str
        Path to tracking_data.json file

    Returns
    -------
    graph : Dict[int, List[int]]
        Dictionary mapping child_track_id -> list of parent_track_ids

    Notes
    -----
    Original function: lineage_graph_from_json() at line 342

    Used by Napari Tracks layer to visualize cell division relationships.
    Compatible with napari-arboretum plugin for interactive lineage browsing.

    Examples
    --------
    >>> graph = load_lineage_graph_from_json("tracking_data.json")
    >>> print(graph[150])  # Parents of track 150
    [75]
    """
    # Return a FRESH dict of fresh lists each call so callers (e.g.
    # add_tracks_layer, which filters/reassigns the graph in place) can't
    # corrupt the cached parse. Mirrors bfs2.analytics.lineage.load_lineage.
    try:
        st = os.stat(json_path)
        stamp: tuple[int, int] | None = (st.st_mtime_ns, st.st_size)
    except OSError:
        stamp = None
    return {k: list(v) for k, v in _load_lineage_graph_cached(json_path, stamp).items()}


@functools.lru_cache(maxsize=16)
def _load_lineage_graph_cached(json_path: str, stamp: tuple[int, int] | None = None) -> dict[int, tuple[int, ...]]:
    """Parse + cache the lineage graph for ``json_path`` (immutable tuple values).

    Backs :func:`load_lineage_graph_from_json`. Splitting the parse out lets
    repeat ``add_tracks_layer`` calls (scene switches, re-loads) reuse a single
    full parse of ``tracking_data.json`` instead of re-reading + double-iterating
    the file every time. Values are tuples so the cached entry stays immutable;
    the public wrapper rebuilds fresh lists per call. ``stamp`` (the file's mtime
    and size) is part of the key, so a re-run that rewrites the file in place is
    parsed again rather than served the old graph.
    """
    if not os.path.exists(json_path):
        return {}

    try:
        with open(json_path) as fh:
            data = json.load(fh)
    except Exception as e:
        print(f"[WARN] Could not read JSON for graph: {e}")
        return {}

    graph: dict[int, list[int]] = {}

    # Method 1: child -> parent using child.parent_id (line 354)
    for tid_str, nuclei in data.get("tracks", {}).items():
        child_tid = int(tid_str)
        parents = set()
        for n in nuclei:
            p = n.get("parent_id", None)
            if p is not None:
                try:
                    parents.add(int(p))
                except Exception:
                    pass
        if parents:
            graph[child_tid] = sorted(parents)

    # Method 2: derive from parent.children_ids for robustness (line 369)
    for tid_str, nuclei in data.get("tracks", {}).items():
        parent_tid = int(tid_str)
        for n in nuclei:
            child_list = n.get("children_ids", []) or []
            for c in child_list:
                try:
                    c_id = int(c)
                except Exception:
                    continue
                graph.setdefault(c_id, [])
                if parent_tid not in graph[c_id]:
                    graph[c_id].append(parent_tid)

    print(f"[INFO] Built lineage graph with {len(graph)} child nodes")
    # Sort + freeze to immutable tuples for the cache.
    return {k: tuple(sorted(int(v) for v in graph[k])) for k in graph}


def extract_tracks_from_masks_fast(mask_files: list[str], max_timepoints: int = 3) -> np.ndarray | None:
    """
    Extract track data directly from mask files (fast, limited timepoints).

    Parameters
    ----------
    mask_files : List[str]
        List of mask file paths (sorted by timepoint)
    max_timepoints : int, default=3
        Maximum number of timepoints to process for speed

    Returns
    -------
    tracks : np.ndarray or None
        Array with shape (N, 5) and columns: [track_id, time, z, y, x]
        Returns None if extraction fails

    Notes
    -----
    Original function: tracks_from_masks_files_fast() at line 451

    This is a fast fallback when JSON tracking data is unavailable.
    Only processes first few timepoints for instant startup.
    Uses scipy.ndimage.center_of_mass for efficient centroid calculation.

    For complete tracking visualization, use JSON file instead.

    Examples
    --------
    >>> mask_files = sorted(glob.glob("masks/*_tracked.tif"))
    >>> tracks = extract_tracks_from_masks_fast(mask_files, max_timepoints=5)
    >>> print(f"Extracted {len(tracks)} track points from 5 timepoints")
    """
    print(
        f"[INFO] Fast track extraction from mask files (processing {max_timepoints} timepoints for instant startup)..."
    )

    # Limit processing for speed (line 463)
    n_timepoints = min(len(mask_files), max_timepoints)
    files_to_process = mask_files[:n_timepoints]

    if len(mask_files) > max_timepoints:
        print(f"[INFO] Processing only first {max_timepoints} timepoints for instant startup")
        print("[INFO] This is enough to visualize tracks. Use JSON file for complete tracking data.")

    tracks = []

    print(f"[INFO] Extracting centroids from {n_timepoints} mask files...")

    # Process each timepoint (line 474)
    for t_idx, mask_file in enumerate(files_to_process):
        try:
            print(f"[DEBUG] Processing T{t_idx + 1:03d}...", end="", flush=True)

            # Load mask file directly
            import tifffile

            mask_3d = tifffile.imread(mask_file)

            # Get unique labels (excluding background 0)
            labels = np.unique(mask_3d)
            labels = labels[labels > 0]

            # Calculate all centroids at once (much faster than individual calculations)
            if len(labels) > 0:
                centroids = ndimage.center_of_mass(mask_3d > 0, mask_3d, labels)

                # Convert to track format (line 492)
                for label_id, centroid in zip(labels, centroids, strict=False):
                    if len(centroid) == 3:  # (z, y, x)
                        z_center, y_center, x_center = centroid
                        # Add to tracks: [track_id, time, z, y, x]
                        tracks.append([int(label_id), t_idx, z_center, y_center, x_center])

            print(f" {len(labels)} nuclei")

        except Exception as e:
            print(f"[ERROR] Failed to process {mask_file}: {e}")
            continue

    if tracks:
        track_array = np.array(tracks, dtype=float)
        print(f"[INFO] Extracted {len(track_array)} track points from {n_timepoints} timepoints")
        print(f"[INFO] Track ID range: {track_array[:, 0].min():.0f} to {track_array[:, 0].max():.0f}")
        print(f"[INFO] Time range: {track_array[:, 1].min():.0f} to {track_array[:, 1].max():.0f}")
        print("[INFO] For complete tracking visualization, use the JSON tracking file")
        return track_array
    else:
        print("[WARN] No tracks extracted from mask files")
        return None


def discover_channels(raw_dir: str, mask_dir: str, position: str | None = None) -> tuple[list[int], list[int]]:
    """
    Discover available image and mask channels by scanning directories.

    Parameters
    ----------
    raw_dir : str
        Directory containing raw TIFF files
    mask_dir : str
        Root directory containing position subdirectories with tracked masks
    position : str, optional
        Specific position to scan. If None, scans all positions.

    Returns
    -------
    image_channels : List[int]
        List of available image channel numbers (e.g., [0, 1, 2])
    mask_channels : List[int]
        List of available mask channel numbers (e.g., [0, 1])

    Notes
    -----
    Auto-detects folder structure (flat vs subfolder) for raw files.
    Scans for patterns like:
    - Raw: *_C{N}_T*.tif (flat) or <pos>/<pos>_C{N}_T*.tif (subfolder)
    - Mask: <pos>/*_C{N}_tracked.tif or <pos>/*_C{N}_cyto.tif

    Examples
    --------
    >>> img_ch, mask_ch = discover_channels("/data/raw", "/data/masks")
    >>> print(f"Found image channels: {img_ch}, mask channels: {mask_ch}")
    Found image channels: [0, 1, 2], mask channels: [0, 1]
    """
    import re

    image_channels = set()
    mask_channels = set()

    # Discover mask channels from mask_dir
    if os.path.exists(mask_dir):
        if position:
            # Scan specific position
            pos_dirs = [resolve_position_mask_dir(mask_dir, position)]
        else:
            # Scan all position subdirectories
            pos_dirs = [
                os.path.join(mask_dir, d) for d in os.listdir(mask_dir) if os.path.isdir(os.path.join(mask_dir, d))
            ]

        for pos_dir in pos_dirs:
            if os.path.exists(pos_dir):
                # Track if this position has channel-specific masks
                pos_has_channel_masks = False

                # Look for mask files with channel patterns
                mask_files = safe_glob(os.path.join(pos_dir, "*_C*_*.tif"))
                for f in mask_files:
                    basename = os.path.basename(f)
                    # Match patterns like: pos_C0_T001_tracked.tif or pos_C1_cyto.tif
                    ch = parse_channel_index(basename)
                    if ch is not None:
                        mask_channels.add(ch)
                        pos_has_channel_masks = True

                # Also check for masks without channel patterns (treat as channel 0)
                # These are files like: pos_T001_tracked.tif, pos_T001_masks.tif
                # Check per-position: if this position has no channel-specific masks,
                # look for generic masks
                if not pos_has_channel_masks:
                    generic_patterns = [
                        "*_tracked.tif",
                        "*_cp_masks.tif",
                        "*_masks.tif",
                    ]
                    for pattern in generic_patterns:
                        generic_files = safe_glob(os.path.join(pos_dir, pattern))
                        # Filter out files that have channel patterns (e.g., _C0_ in name)
                        generic_files = [f for f in generic_files if not re.search(r"_C\d+_", os.path.basename(f))]
                        if generic_files:
                            # Found masks without channel - treat as channel 0
                            mask_channels.add(0)
                            print("[DEBUG] Found masks without channel suffix, treating as channel 0")
                            break

    # Discover image channels from raw_dir
    if os.path.exists(raw_dir):
        # Try to detect folder structure
        raw_files = []
        print(f"[DEBUG] Scanning raw_dir for image files: {raw_dir}")

        # Try multiple patterns to handle different naming conventions
        raw_patterns = [
            "*_C*_T*.tif",  # Standard: pos_C0_T001.tif
            "*C*T*.tif",  # Compact: posC0T001.tif
            "*_C*.tif",  # No time: pos_C0.tif
            "*.tif",  # Any tif (fallback)
        ]

        if position:
            # Check if position has subfolder
            pos_subdir = resolve_position_raw_dir(
                raw_dir, position, allow_sole_scene=resolve_position_mask_dir(mask_dir, position) == mask_dir
            )
            if pos_subdir:
                # Subfolder structure
                print(f"[DEBUG] Checking position subfolder: {pos_subdir}")
                for pattern in raw_patterns:
                    raw_files = safe_glob(os.path.join(pos_subdir, pattern))
                    if raw_files:
                        print(f"[DEBUG] Found {len(raw_files)} files with pattern: {pattern}")
                        break
            else:
                # Flat structure
                print(f"[DEBUG] Checking flat structure with position prefix: {position}")
                for pattern in raw_patterns:
                    raw_files = safe_glob(os.path.join(raw_dir, f"{position}{pattern[1:]}"))
                    if raw_files:
                        print(f"[DEBUG] Found {len(raw_files)} files with pattern: {pattern}")
                        break
        else:
            # Scan all files (try both structures)
            # First try subfolders
            subdirs = [d for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, d))]
            if subdirs:
                print(f"[DEBUG] Found {len(subdirs)} subdirectories in raw_dir")
                for subdir in subdirs:
                    for pattern in raw_patterns[:-1]:  # Skip fallback pattern for subdir scan
                        found = safe_glob(os.path.join(raw_dir, subdir, pattern))
                        raw_files.extend(found)
                        if found:
                            break
                if raw_files:
                    print(f"[DEBUG] Detected subfolder structure, found {len(raw_files)} raw files")

            # If no files found in subfolders, try flat
            if not raw_files:
                for pattern in raw_patterns:
                    raw_files = safe_glob(os.path.join(raw_dir, pattern))
                    if raw_files:
                        print(f"[DEBUG] Found {len(raw_files)} files with flat pattern: {pattern}")
                        break

        # Show sample of found files
        if raw_files:
            print(f"[DEBUG] Sample raw files: {[os.path.basename(f) for f in raw_files[:3]]}")

        # Extract channel numbers using multiple regex patterns
        for f in raw_files:
            basename = os.path.basename(f)
            # Pattern 1 (canonical): last _C<idx> token, skipping the plate well.
            ch_from_name = parse_channel_index(basename)
            if ch_from_name is not None:
                image_channels.add(ch_from_name)
                continue
            # Pattern 2: C0T or C0. (compact)
            match = re.search(r"C(\d+)[T.]", basename)
            if not match:
                # Pattern 3: _C0. (no time)
                match = re.search(r"_C(\d+)\.", basename)
            if match:
                image_channels.add(int(match.group(1)))

    image_channels_list = sorted(image_channels)
    mask_channels_list = sorted(mask_channels)

    print(f"[INFO] Discovered image channels: {image_channels_list}")
    print(f"[INFO] Discovered mask channels: {mask_channels_list}")

    return image_channels_list, mask_channels_list


def load_position_data(
    position: str,
    raw_dir: str,
    mask_dir: str,
    voxel_size: tuple[float, float, float] = (0.50, 0.16, 0.16),
    image_channels: list[int] | None = None,
    mask_channels: list[int] | None = None,
) -> ChannelData:
    """
    Load all data for a specific position using Dask for lazy loading.

    Parameters
    ----------
    position : str
        Position identifier (e.g., "3500006851_B3_P0")
    raw_dir : str
        Directory containing raw TIFF files
    mask_dir : str
        Root directory containing position subdirectories with tracked masks
    voxel_size : Tuple[float, float, float], default=(0.50, 0.16, 0.16)
        Voxel dimensions in microns (Z, Y, X)
    image_channels : List[int], optional
        List of image channel numbers to load. If None, discovers and loads all available.
    mask_channels : List[int], optional
        List of mask channel numbers to load. If None, discovers and loads all available.

    Returns
    -------
    channel_data : Dict[int, Tuple[Optional[object], Optional[object], Optional[np.ndarray], bool]]
        Dictionary mapping channel number to (img_dask, lbl_dask, tracks, is_tracked).
        img_dask: Lazy 4D raw intensity array (T, Z, Y, X)
        lbl_dask: Lazy 4D labels array (T, Z, Y, X)
        tracks: Track data array (N, 5): [track_id, time, z, y, x], or None for segmentation masks
        is_tracked: True if masks are tracked (consistent IDs across time), False for segmentation

    Notes
    -----
    Original function: load_position_data() at line 883

    This function handles:
    - File discovery and pattern matching
    - Timepoint alignment between raw and mask files
    - Track loading (JSON preferred, mask extraction fallback for tracked masks only)
    - Dask array creation for memory efficiency
    - Multi-channel loading with auto-detection of folder structure

    Examples
    --------
    >>> data = load_position_data(
    ...     "plate123_B4_P1", "/data/raw", "/data/masks",
    ...     image_channels=[0, 1], mask_channels=[0]
    ... )
    >>> for ch, (img, lbl, tracks, is_tracked) in data.items():
    ...     print(f"Channel {ch}: {img.shape}, {lbl.shape}, tracked={is_tracked}")
    """

    # Auto-detect channels if not specified
    if image_channels is None or mask_channels is None:
        print("[INFO] Auto-detecting channels...")
        detected_img_ch, detected_mask_ch = discover_channels(raw_dir, mask_dir, position)
        if image_channels is None:
            image_channels = detected_img_ch if detected_img_ch else [0]
        if mask_channels is None:
            mask_channels = detected_mask_ch if detected_mask_ch else [0]

    print(f"[INFO] Loading channels - Image: {image_channels}, Mask: {mask_channels}")

    # Detect folder structure for raw files
    pos_mask_dir = resolve_position_mask_dir(mask_dir, position)
    pos_subdir = resolve_position_raw_dir(raw_dir, position, allow_sole_scene=pos_mask_dir == mask_dir)
    use_raw_subfolders = pos_subdir is not None

    if use_raw_subfolders:
        print(f"[INFO] Using subfolder structure for raw files: {pos_subdir}")
    else:
        print(f"[INFO] Using flat structure for raw files in: {raw_dir}")
        # Debug: show sample of files in raw_dir to help diagnose naming issues
        try:
            sample_files = [f for f in os.listdir(raw_dir) if f.endswith(".tif")][:5]
            if sample_files:
                print(f"[DEBUG] Sample files in raw_dir: {sample_files}")
        except Exception:
            pass

    if not os.path.exists(pos_mask_dir):
        print(f"[ERROR] Mask directory not found: {pos_mask_dir}")
        return {}

    print(f"[DEBUG] Looking for masks in: {pos_mask_dir}")

    # Load tracks once (shared across all channels)
    tr_data = None
    tr_source = "none"

    # Search for tracking_data.json in multiple locations
    # 1. Directly in position folder
    # 2. In subdirectories (e.g., *_C1_C1/)
    tr_json_candidates = [
        os.path.join(pos_mask_dir, "tracking_data.json"),
    ]
    # Also search in subdirectories
    for subdir in os.listdir(pos_mask_dir):
        subdir_path = os.path.join(pos_mask_dir, subdir)
        if os.path.isdir(subdir_path):
            tr_json_candidates.append(os.path.join(subdir_path, "tracking_data.json"))

    for tr_json in tr_json_candidates:
        print(f"[DEBUG] Looking for JSON tracking data at: {tr_json}")
        if os.path.exists(tr_json):
            tr_data = load_tracks_from_json(tr_json)
            if tr_data is not None:
                print(f"[INFO] Loaded {len(tr_data)} track points from JSON: {tr_json}")
                tr_source = "JSON"
                break
            else:
                print("[WARN] JSON file exists but could not load tracks")

    if tr_source == "none":
        print("[INFO] No JSON tracks available in position folder or subdirectories")

    # Dictionary to store results for each channel
    # Annotated to the declared return type: dict is INVARIANT in its value type, so
    # the narrower type inferred from the assignment below (dask Array rather than
    # object) is not assignable to the signature even though tuples are covariant.
    channel_data: ChannelData = {}

    # Process each channel combination
    # We'll iterate over the union of image and mask channels
    all_channels = sorted(set(image_channels) | set(mask_channels))

    for channel in all_channels:
        print(f"\n[INFO] ========== Processing Channel {channel} ==========")

        img_dask = None
        lbl_dask = None
        is_tracked_masks = False  # Default to False, will be set True if tracked masks found

        try:
            # Load image channel if requested
            if channel in image_channels:
                # Try multiple patterns to find raw files
                raw_patterns = []
                if use_raw_subfolders:
                    raw_patterns = [
                        os.path.join(pos_subdir, f"*_C{channel}_T*.tif"),
                        os.path.join(pos_subdir, f"*_C{channel}T*.tif"),
                        os.path.join(pos_subdir, f"*C{channel}_T*.tif"),
                        os.path.join(pos_subdir, f"*C{channel}T*.tif"),
                        os.path.join(pos_subdir, f"*_C{channel}_*.tif"),
                        os.path.join(pos_subdir, f"*_C{channel}.tif"),
                        os.path.join(pos_subdir, f"C{channel}_T*.tif"),  # No position prefix
                        os.path.join(pos_subdir, f"C{channel}*.tif"),  # Minimal pattern
                    ]
                else:
                    raw_patterns = [
                        # With full position prefix
                        os.path.join(raw_dir, f"{position}_C{channel}_T*.tif"),
                        os.path.join(raw_dir, f"{position}_C{channel}T*.tif"),
                        # With partial position prefix
                        os.path.join(raw_dir, f"{position}*_C{channel}_T*.tif"),
                        os.path.join(raw_dir, f"*{position}*_C{channel}_T*.tif"),
                        # Check position subfolders that might exist
                        os.path.join(raw_dir, position, f"*_C{channel}_T*.tif"),
                        os.path.join(raw_dir, position, f"*_C{channel}*.tif"),
                        # Generic patterns (any file with channel marker)
                        os.path.join(raw_dir, f"*_C{channel}_T*.tif"),
                        os.path.join(raw_dir, f"*_C{channel}_*.tif"),
                        os.path.join(raw_dir, f"*C{channel}T*.tif"),
                        os.path.join(raw_dir, f"*C{channel}_*.tif"),
                    ]

                raw_files = []
                for raw_pattern in raw_patterns:
                    print(f"[DEBUG] Trying raw pattern: {raw_pattern}")
                    raw_files = sorted(safe_glob(raw_pattern), key=extract_timepoint)
                    if raw_files:
                        print(f"[DEBUG] Found {len(raw_files)} files with pattern")
                        break

                if raw_files:
                    print(f"[INFO] Found {len(raw_files)} raw files for channel {channel}")
                    print(f"[DEBUG] First: {os.path.basename(raw_files[0])}")
                    print(f"[DEBUG] Last: {os.path.basename(raw_files[-1])}")

                    # Create Dask array for raw
                    img_dask = create_lazy_stack(raw_files)
                    if img_dask is not None:
                        print(f"[INFO] Created raw Dask array: {img_dask.shape}")
                else:
                    print(f"[WARN] No raw files found for channel {channel}")
                    # Show what files are actually in the directory to help debug
                    try:
                        all_tifs = safe_glob(os.path.join(raw_dir, "*.tif"))
                        if all_tifs:
                            print(
                                f"[DEBUG] Files in raw_dir ({len(all_tifs)} total): {[os.path.basename(f) for f in all_tifs[:5]]}"
                            )
                        else:
                            # Check subdirectories
                            for subdir in os.listdir(raw_dir)[:3]:
                                subdir_path = os.path.join(raw_dir, subdir)
                                if os.path.isdir(subdir_path):
                                    sub_tifs = safe_glob(os.path.join(subdir_path, "*.tif"))
                                    if sub_tifs:
                                        print(
                                            f"[DEBUG] Files in {subdir}/: {[os.path.basename(f) for f in sub_tifs[:3]]}"
                                        )
                    except Exception:
                        pass

            # Load mask channel if requested
            if channel in mask_channels:
                # Look for mask files with channel pattern first, then fall back to generic patterns
                # Support tracked masks, segmentation masks (cp_masks), and cyto masks
                # Track which patterns are for tracked masks (where label IDs are consistent across time)
                tracked_mask_patterns = [
                    # Channel-specific patterns - tracked masks
                    os.path.join(pos_mask_dir, f"*_C{channel}_*_tracked.tif"),
                    os.path.join(pos_mask_dir, f"*_C{channel}_tracked.tif"),
                ]
                segmentation_mask_patterns = [
                    # Channel-specific patterns - segmentation masks (from Cellpose)
                    os.path.join(pos_mask_dir, f"*_C{channel}_*_cp_masks.tif"),
                    os.path.join(pos_mask_dir, f"*_C{channel}_cp_masks.tif"),
                    # Channel-specific patterns - cyto masks
                    os.path.join(pos_mask_dir, f"*_C{channel}_cyto.tif"),
                    # Channel-specific patterns - generic masks
                    os.path.join(pos_mask_dir, f"*_C{channel}_*_masks.tif"),
                    os.path.join(pos_mask_dir, f"*_C{channel}_masks.tif"),
                ]

                # If this is channel 0, also try generic patterns (no channel in filename)
                # This handles cases where masks don't have channel suffix
                if channel == 0:
                    tracked_mask_patterns.extend(
                        [
                            os.path.join(pos_mask_dir, "*_tracked.tif"),
                        ]
                    )
                    segmentation_mask_patterns.extend(
                        [
                            os.path.join(pos_mask_dir, "*_cp_masks.tif"),
                            os.path.join(pos_mask_dir, "*_masks.tif"),
                        ]
                    )

                # Try tracked mask patterns first, then segmentation patterns
                mask_files = []
                is_tracked_masks = False
                for mask_pattern in tracked_mask_patterns:
                    found = safe_glob(mask_pattern)
                    if found:
                        mask_files = sorted(found, key=extract_timepoint)
                        is_tracked_masks = True
                        print(f"[DEBUG] Tracked mask pattern matched: {mask_pattern}")
                        break

                # If no tracked masks found, try segmentation patterns
                if not mask_files:
                    for mask_pattern in segmentation_mask_patterns:
                        found = safe_glob(mask_pattern)
                        if found:
                            mask_files = sorted(found, key=extract_timepoint)
                            is_tracked_masks = False
                            print(f"[DEBUG] Segmentation mask pattern matched: {mask_pattern}")
                            break

                if mask_files:
                    print(f"[INFO] Found {len(mask_files)} mask files for channel {channel}")
                    print(f"[DEBUG] First: {os.path.basename(mask_files[0])}")
                    print(f"[DEBUG] Last: {os.path.basename(mask_files[-1])}")

                    # If we have both raw and mask, align timepoints
                    if img_dask is not None and raw_files:
                        try:
                            raw_files_aligned, mask_files = validate_file_alignment(raw_files, mask_files)
                            # Recreate raw stack with aligned files
                            img_dask = create_lazy_stack(raw_files_aligned)
                            print(f"[INFO] Aligned to {len(raw_files_aligned)} common timepoints")
                        except ValueError as e:
                            print(f"[WARN] Could not align files: {e}")

                    # Create Dask array for masks
                    lbl_dask = create_lazy_stack(mask_files)
                    if lbl_dask is not None:
                        print(f"[INFO] Created mask Dask array: {lbl_dask.shape}")

                    # Extract tracks from masks ONLY if these are tracked masks
                    # For segmentation masks (cp_masks, etc.), label IDs are not consistent
                    # across timepoints, so track extraction would be meaningless
                    if tr_data is None and tr_source == "none" and is_tracked_masks:
                        print("[INFO] Extracting tracks from tracked mask files...")
                        tr_data = extract_tracks_from_masks_fast(mask_files, max_timepoints=3)
                        if tr_data is not None:
                            print(f"[INFO] Extracted {len(tr_data)} track points")
                            tr_source = "masks"
                    elif not is_tracked_masks:
                        print("[INFO] Skipping track extraction for segmentation masks (not tracked)")
                else:
                    print(f"[WARN] No mask files found for channel {channel}")

            # Store data for this channel
            # Include is_tracked_masks flag so callers can set correct layer names
            if img_dask is not None or lbl_dask is not None:
                channel_data[channel] = (img_dask, lbl_dask, tr_data, is_tracked_masks)
                mask_type = "tracked" if is_tracked_masks else "segmentation"
                print(f"[INFO] Channel {channel} loaded successfully ({mask_type} masks)")
            else:
                print(f"[WARN] No data loaded for channel {channel}")

        except Exception as e:
            print(f"[ERROR] Failed to load channel {channel}: {e}")
            import traceback

            traceback.print_exc()
            continue

    if not channel_data:
        print("[ERROR] No data loaded for any channel")
        return {}

    # Final summary
    print("\n[INFO] ========== LOAD SUMMARY ==========")
    print(f"[INFO] Loaded {len(channel_data)} channel(s): {sorted(channel_data.keys())}")
    print(f"[INFO] Track data: {'None' if tr_data is None else f'{len(tr_data)} points from {tr_source}'}")

    for ch, (img, lbl, _, is_tracked) in channel_data.items():
        if img is not None:
            print(f"[INFO] Channel {ch} image: {img.shape}")
        if lbl is not None:
            mask_type = "tracked" if is_tracked else "segmentation"
            print(f"[INFO] Channel {ch} labels: {lbl.shape} ({mask_type})")

    print("[INFO] Data will load on-demand as you navigate timepoints")
    print("[INFO] Ready for visualization!")

    return channel_data


def _disable_layer_thumbnail(layer) -> None:
    """Stop a layer from recomputing its thumbnail.

    napari recomputes the thumbnail whenever contrast limits change during
    slicing (``IntensityVisualizationMixin.contrast_limits`` ->
    ``_update_thumbnail``). For a 4D Dask array viewed in 3D the thumbnail
    slice can come back with the wrong rank, so ``scipy.ndimage.zoom`` raises
    ``RuntimeError: sequence argument must have length equal to input rank``
    (napari issue #7407). Setting ``layer.thumbnail = None`` does not prevent
    the recompute, so replace ``_update_thumbnail`` with a no-op.
    """
    layer._update_thumbnail = lambda *args, **kwargs: None


def _unwrap_single_level(data):
    """Return the sole array of a one-element pyramid list, else *data* unchanged.

    ``load_position_data_zarr`` always returns ``list[da.Array]``, but the
    postprocessing default is ``pyramid_levels=0`` — one level. Passing that
    one-element list as ``multiscale=True`` declares a pyramid that does not
    exist and pulls the layer into ResolutionScaleWidget's management for a
    resolution it cannot actually switch.
    """
    if isinstance(data, list) and len(data) == 1:
        return data[0]
    return data


def add_image_layer(
    viewer,
    img_dask,
    position: str,
    scale: tuple[float, float, float],
    blending: str = "additive",
    channel: int | None = None,
    layer_suffix: str = "raw",
):
    """
    Add raw image layer to Napari viewer with optimized 3D settings.

    Parameters
    ----------
    viewer : napari.Viewer
        Napari viewer instance
    img_dask : da.Array or list[da.Array]
        Lazy 4D raw intensity array (T, Z, Y, X), or a list of arrays
        for multiscale pyramid support.
    position : str
        Position name for layer identification
    scale : Tuple[float, float, float]
        Voxel dimensions (Z, Y, X) in microns
    blending : str, default='additive'
        Blending mode ('additive', 'translucent', 'opaque')
    channel : int, optional
        Channel number for colormap selection (GFP channels get green)
    layer_suffix : str, default='raw'
        Suffix for layer name (e.g., folder name like 'FixedOffsetCorrected_Denoised_Crop')

    Returns
    -------
    img_layer : napari.layers.Image
        Created image layer

    Notes
    -----
    Original implementation at lines 1196-1203

    Uses continuous auto-contrast and MIP rendering for 3D compatibility.
    Disables thumbnail generation to prevent scipy dimension errors.
    """
    # Determine colormap based on channel
    # GFP is typically channel 1 (0-indexed) - use green colormap
    if channel is not None and channel == 1:
        colormap = "green"
        print(f"[INFO] Channel {channel} detected as GFP, using green colormap")
    else:
        colormap = "gray"
        print(f"[INFO] Using gray colormap for channel {channel}")

    # Detect multiscale (list of arrays = pyramid levels). The zarr loaders
    # always return a list, and pyramid_levels=0 is the postprocessing default,
    # so unwrap a single-level list rather than declaring a one-level pyramid.
    img_dask = _unwrap_single_level(img_dask)
    is_multiscale = isinstance(img_dask, list)
    ref_arr = img_dask[0] if is_multiscale else img_dask

    # For 4D data (T, Z, Y, X), scale needs to include time dimension
    # Time scale is 1 (no scaling), spatial scale is (Z, Y, X)
    if ref_arr.ndim == 4 and len(scale) == 3:
        full_scale = (1,) + tuple(scale)  # (1, Z, Y, X)
        print(f"[DEBUG] Expanded scale from {scale} to {full_scale} for 4D data")
    else:
        full_scale = scale

    # Add Image layer with auto-contrast (no fixed contrast_limits)
    # cache=True is required for proper 3D mode support with Dask arrays
    if is_multiscale:
        print(f"[INFO] Adding multiscale image with {len(img_dask)} pyramid levels")
    img_layer = viewer.add_image(
        img_dask,
        name=f"{position} {layer_suffix}",
        scale=full_scale,
        cache=True,
        colormap=colormap,
        multiscale=is_multiscale,
    )

    # Set auto-contrast to continuous mode
    try:
        img_layer._contrast_limits_range = (0, 65535)  # Allow full 16-bit range
        # Reset contrast limits to trigger auto-contrast on first slice
        img_layer.reset_contrast_limits()
        print("[INFO] Set auto-contrast (continuous mode)")
    except Exception as e:
        print(f"[DEBUG] Could not set auto-contrast: {e}")

    # Patch get_value to handle IndexError in 3D mode with Dask arrays
    # This works around napari issue #7407 where 4D Dask arrays can return
    # 2D slices instead of 3D during ray-casting
    _original_get_value = img_layer.get_value

    def _safe_get_value(*args, **kwargs):
        try:
            return _original_get_value(*args, **kwargs)
        except IndexError:
            # Return None when slicing fails in 3D mode
            return None

    img_layer.get_value = _safe_get_value
    print("[DEBUG] Patched get_value to handle 3D mode IndexError")

    # Set 3D-friendly properties post-creation (line 1215)
    try:
        img_layer.rendering = "mip"  # Maximum Intensity Projection
        img_layer.blending = blending
        print(f"[DEBUG] Applied 3D rendering settings and {blending} blending")
    except Exception as e:
        print(f"[DEBUG] Could not apply 3D settings: {e}")

    # Disable thumbnail generation (napari issue #7407 crashes in
    # _update_thumbnail for 4D Dask arrays viewed in 3D).
    try:
        _disable_layer_thumbnail(img_layer)
        print("[DEBUG] Disabled thumbnail generation")
    except Exception as e:
        print(f"[DEBUG] Could not disable thumbnails: {e}")

    print("[INFO] Successfully added image layer")
    return img_layer


def add_labels_layer(
    viewer,
    lbl_dask,
    position: str,
    scale: tuple[float, float, float],
    blending: str = "additive",
    is_tracked: bool = True,
    layer_folder: str = "",
):
    """
    Add labels layer to Napari viewer with optimized 3D settings.

    Parameters
    ----------
    viewer : napari.Viewer
        Napari viewer instance
    lbl_dask : da.Array or list[da.Array]
        Lazy 4D labels array (T, Z, Y, X), or a list of arrays
        for multiscale pyramid support.
    position : str
        Position name for layer identification
    scale : Tuple[float, float, float]
        Voxel dimensions (Z, Y, X) in microns
    blending : str, default='additive'
        Blending mode ('additive', 'translucent', 'opaque')
    is_tracked : bool, default=True
        Whether these are tracked masks (consistent label IDs across time).
        If True, layer name uses "tracked" suffix.
        If False, layer name uses "masks" suffix.
    layer_folder : str, default=''
        Source folder name placed before the suffix (e.g.
        'FixedOffsetCorrected_Denoised_Crop'), so two mask layers from
        different processing chains can be told apart, as image layers can.

    Returns
    -------
    lbl_layer : napari.layers.Labels
        Created labels layer

    Notes
    -----
    Original implementation at lines 1206-1227

    No contrast limits applied to preserve original segmentation values.
    Uses translucent rendering for better 3D viewing.
    """
    # Detect multiscale (list of arrays = pyramid levels); see add_image_layer
    lbl_dask = _unwrap_single_level(lbl_dask)
    is_multiscale = isinstance(lbl_dask, list)
    ref_arr = lbl_dask[0] if is_multiscale else lbl_dask

    # For 4D data (T, Z, Y, X), scale needs to include time dimension
    # Time scale is 1 (no scaling), spatial scale is (Z, Y, X)
    if ref_arr.ndim == 4 and len(scale) == 3:
        full_scale = (1,) + tuple(scale)  # (1, Z, Y, X)
        print(f"[DEBUG] Expanded scale from {scale} to {full_scale} for 4D labels")
    else:
        full_scale = scale

    # Determine layer name suffix based on mask type
    layer_suffix = "tracked" if is_tracked else "masks"
    # Several consumers find the tracked layer by `"tracked" in layer.name`, so a
    # segmentation folder such as "untracked" must not put that word in a masks
    # layer's name.
    if layer_folder and layer_folder.lower() != layer_suffix and (is_tracked or "tracked" not in layer_folder.lower()):
        layer_suffix = f"{layer_folder} {layer_suffix}"

    # Add Labels layer (line 1206)
    # cache=True is required for proper 3D mode support with Dask arrays
    if is_multiscale:
        print(f"[INFO] Adding multiscale labels with {len(lbl_dask)} pyramid levels")
    lbl_layer = viewer.add_labels(
        lbl_dask,
        name=f"{position} {layer_suffix}",
        scale=full_scale,
        cache=True,
        multiscale=is_multiscale,
    )

    # Patch get_value to handle IndexError in 3D mode with Dask arrays
    # This works around napari issue #7407 where 4D Dask arrays can return
    # 2D slices instead of 3D during ray-casting
    _original_get_value = lbl_layer.get_value

    def _safe_get_value(*args, **kwargs):
        try:
            return _original_get_value(*args, **kwargs)
        except IndexError:
            # Return None when slicing fails in 3D mode
            return None

    lbl_layer.get_value = _safe_get_value
    print("[DEBUG] Patched get_value to handle 3D mode IndexError")

    # Set 3D-friendly properties (line 1217)
    try:
        lbl_layer.rendering = "translucent"
        lbl_layer.blending = blending
        print(f"[DEBUG] Applied 3D rendering settings and {blending} blending")
    except Exception as e:
        print(f"[DEBUG] Could not apply 3D settings: {e}")

    # Disable thumbnail generation (napari issue #7407 crashes in
    # _update_thumbnail for 4D Dask arrays viewed in 3D).
    try:
        _disable_layer_thumbnail(lbl_layer)
        print("[DEBUG] Disabled thumbnail generation")
    except Exception as e:
        print(f"[DEBUG] Could not disable thumbnails: {e}")

    print("[INFO] Successfully added labels layer (preserving original label values)")
    return lbl_layer


def add_tracks_layer(
    viewer,
    track_data: np.ndarray,
    position: str,
    scale: tuple[float, float, float],
    mask_dir: str,
    blending: str = "additive",
    tracking_json_path: str | None = None,
):
    """
    Add tracks layer to Napari viewer with lineage graph.

    Parameters
    ----------
    viewer : napari.Viewer
        Napari viewer instance
    track_data : np.ndarray
        Track data array (N, 5): [track_id, time, z, y, x]
    position : str
        Position name for layer identification
    scale : Tuple[float, float, float]
        Voxel dimensions (Z, Y, X) in microns
    mask_dir : str
        Root mask directory for finding tracking_data.json (fallback when
        ``tracking_json_path`` is not provided)
    blending : str, default='additive'
        Blending mode
    tracking_json_path : str, optional
        Explicit path to tracking_data.json. When provided, overrides the
        default ``{mask_dir}/{position}/tracking_data.json`` lookup. Required
        for Zarr datasets where the tracking JSON lives alongside the .zarr
        directory rather than inside a position subfolder.

    Returns
    -------
    tracks_layer : napari.layers.Tracks
        Created tracks layer

    Notes
    -----
    Original implementation at lines 1287-1389

    Creates track properties for filtering and adds lineage graph for
    compatibility with napari-arboretum plugin.
    """
    print(f"[INFO] Adding tracks layer with {len(track_data)} track points...")
    print(f"[DIAG] Track data shape: {track_data.shape}, dtype: {track_data.dtype}")
    unique_ids = np.unique(track_data[:, 0])
    unique_times = np.unique(track_data[:, 1])
    print(
        f"[DIAG] Track IDs: {len(unique_ids)} unique (range {unique_ids.min():.0f}-{unique_ids.max():.0f}), "
        f"timepoints: {len(unique_times)} (range {unique_times.min():.0f}-{unique_times.max():.0f})"
    )
    print(
        f"[DIAG] Coordinate ranges: "
        f"z=[{track_data[:, 2].min():.1f}, {track_data[:, 2].max():.1f}], "
        f"y=[{track_data[:, 3].min():.1f}, {track_data[:, 3].max():.1f}], "
        f"x=[{track_data[:, 4].min():.1f}, {track_data[:, 4].max():.1f}]"
    )

    # Check for NaN/Inf values
    if np.any(np.isnan(track_data)) or np.any(np.isinf(track_data)):
        nan_count = np.sum(np.isnan(track_data))
        inf_count = np.sum(np.isinf(track_data))
        print(f"[WARN] Track data contains {nan_count} NaN and {inf_count} Inf values!")

    # Add track properties (line 1294)
    track_properties = {
        "z_position": track_data[:, 2].copy(),
        "track_id": track_data[:, 0].astype(int),
        "time": track_data[:, 1].copy(),
    }

    # Ensure integer track IDs (line 1302)
    tr_data_int = track_data.copy()
    tr_data_int[:, 0] = track_data[:, 0].astype(int)

    # Build lineage graph (line 1308)
    # Prefer the explicit tracking_json_path when provided (required for
    # Zarr datasets). Fall back to the legacy mask_dir/position/... layout.
    resolved_tracking_json = tracking_json_path or os.path.join(
        resolve_position_mask_dir(mask_dir, position), "tracking_data.json"
    )
    try:
        graph = load_lineage_graph_from_json(resolved_tracking_json)
        print(f"[DIAG] Lineage graph: {len(graph)} entries (before filtering) from {resolved_tracking_json}")
    except Exception as e:
        graph = {}
        print(f"[DIAG] No lineage graph loaded: {e}")

    # Filter graph to only include track IDs present in the track data.
    # napari validates that every node (child + parent) exists in the data
    # and raises ValueError if any are missing.
    if graph:
        valid_ids = set(tr_data_int[:, 0].astype(int))
        filtered_graph = {}
        dropped = 0
        for child_id, parent_ids in graph.items():
            if child_id not in valid_ids:
                dropped += 1
                continue
            valid_parents = [p for p in parent_ids if p in valid_ids]
            if valid_parents:
                filtered_graph[child_id] = valid_parents
            else:
                dropped += 1
        if dropped:
            print(
                f"[DIAG] Filtered lineage graph: kept {len(filtered_graph)}, dropped {dropped} entries with missing track IDs"
            )
        graph = filtered_graph

    # For tracks data [track_id, t, z, y, x], scale needs to be (t, z, y, x)
    # Time scale is 1 (no scaling), spatial scale is (Z, Y, X)
    if len(scale) == 3:
        full_scale = (1,) + tuple(scale)  # (1, Z, Y, X) for (t, z, y, x)
        print(f"[DIAG] Expanded scale from {scale} to {full_scale} for tracks")
    else:
        full_scale = scale

    # Add tracks layer (line 1313)
    print(f"[DIAG] Calling viewer.add_tracks() with {tr_data_int.shape[0]} points...")
    tracks_layer = viewer.add_tracks(
        tr_data_int,
        name=f"{position} tracks",
        scale=full_scale,
        properties=track_properties,
        tail_length=10,
        tail_width=2,
        head_length=0,
        color_by="track_id",
        graph=graph if graph else None,
        blending=blending,
    )

    print(f"[DIAG] tracks_layer created: {tracks_layer}, visible={tracks_layer.visible}")
    print(f"[DIAG] Layer in viewer: {tracks_layer.name in [layer.name for layer in viewer.layers]}")
    print(f"[DIAG] Total viewer layers: {[layer.name for layer in viewer.layers]}")

    # Make selection predictable (line 1329)
    try:
        viewer.layers.selection.active = tracks_layer
        tracks_layer.mode = "select"
        tracks_layer.pickable = True
    except Exception:
        pass

    # Create pandas-backed features for features table widget (line 1338)
    try:
        import pandas as pd

        feats_df = pd.DataFrame(
            {
                "track_id": tr_data_int[:, 0].astype(int),
                "time": tr_data_int[:, 1].astype(int),
                "z_position": tr_data_int[:, 2],
            }
        )
        tracks_layer.features = feats_df
        print(f"[DEBUG] Set Tracks.features DataFrame with {len(feats_df)} rows")
    except Exception as e:
        print(f"[DEBUG] Could not set pandas-backed features: {e}")

    # Lineage diagnostics (line 1351)
    num_nodes = len(graph) if graph else 0
    num_branch = sum(1 for v in (graph or {}).values() if len(v) > 1)
    print(f"[INFO] Tracks points={tr_data_int.shape[0]}, graph nodes={num_nodes}, branching nodes={num_branch}")

    return tracks_layer


MASK_FILE_PATTERNS = ["*_tracked.tif", "*_cp_masks.tif", "*_masks.tif", "*.tif"]


def dir_holds_masks(directory: str) -> bool:
    """True when ``directory`` itself holds mask TIFFs (a flat stage folder).

    Only mask-specific suffixes count: the catch-all ``*.tif`` in
    MASK_FILE_PATTERNS would call any folder with a stray TIFF (a QC export next
    to the per-scene subfolders) a flat mask folder.
    """
    if not os.path.isdir(directory):
        return False
    return any(safe_glob(os.path.join(directory, pattern)) for pattern in MASK_FILE_PATTERNS if pattern != "*.tif")


def source_folder_label(source_dir: str | Path, position: str) -> str:
    """Folder name to show in a layer name for ``source_dir``.

    Usually the folder's own name, which carries the processing chain
    (``FixedOffsetCorrected_..._Denoised_Crop``). A flat single-scene run is
    written to a folder named after the scene itself
    (``segmented/stitched_with_metadata_S0``), which would only repeat the
    position, so the parent (``segmented``) names it instead.
    """
    path = Path(source_dir)
    return path.parent.name if path.name == position else path.name


def resolve_position_mask_dir(mask_dir: str, position: str) -> str:
    """Directory holding ``position``'s masks.

    Masks normally live in ``mask_dir/<position>/``, but a segment or track run
    over a single externally stitched scene writes them flat into ``mask_dir``
    itself. Resolving that here -- rather than assuming the subdirectory, as
    every call site used to -- is what lets the viewer open a flat run; the raw
    side has always auto-detected flat vs subfolder.
    """
    pos_dir = os.path.join(mask_dir, position)
    if os.path.isdir(pos_dir):
        return pos_dir
    return mask_dir if dir_holds_masks(mask_dir) else pos_dir


def resolve_position_raw_dir(raw_dir: str, position: str, allow_sole_scene: bool = False) -> str | None:
    """Directory holding ``position``'s raw images, or None when flat.

    ``raw_dir/<position>`` when that exists, else -- only with
    ``allow_sole_scene``, i.e. when the position's masks resolved to a flat
    mask directory -- the **sole** scene subdirectory holding TIFFs. Any other
    position must match its own folder, so a mistyped or unrelated position
    never silently loads the one scene that happens to be there. The
    sole-subdirectory rule matters because a
    flat mask folder takes its position name from its own filenames, which a
    stage rename can leave different from the raw scene folder
    (``AttenuationCorrected_Crop`` vs ``stitched_with_metadata_S0``) -- without
    it the masks load and the image silently does not. Two or more scene
    subdirectories stay ambiguous and return None (flat lookup), never a guess.
    """
    pos_dir = os.path.join(raw_dir, position)
    if os.path.isdir(pos_dir):
        return pos_dir
    if not os.path.isdir(raw_dir):
        return None
    if not allow_sole_scene or safe_glob(os.path.join(raw_dir, "*.tif")):
        return None  # genuinely flat, or not a flat-mask position
    scene_dirs = [
        os.path.join(raw_dir, d)
        for d in sorted(os.listdir(raw_dir))
        if os.path.isdir(os.path.join(raw_dir, d)) and safe_glob(os.path.join(raw_dir, d, "*.tif"))
    ]
    return scene_dirs[0] if len(scene_dirs) == 1 else None


def discover_positions(mask_dir: str) -> list[str]:
    """
    Discover all available positions that have mask data.

    Parameters
    ----------
    mask_dir : str
        Root directory containing position subdirectories

    Returns
    -------
    positions : List[str]
        Sorted list of valid position identifiers

    Notes
    -----
    Original function: discover_positions() at line 869

    Searches for positions with any of these mask file patterns:
    - *_tracked.tif (tracking output)
    - *_cp_masks.tif (segmentation output)
    - *_masks.tif (generic masks)

    Examples
    --------
    >>> positions = discover_positions("/data/tracked_masks")
    >>> print(positions)
    ['plate1_A1_P0', 'plate1_A1_P1', 'plate1_B2_P0']
    """
    if not os.path.isdir(mask_dir):
        # A missing mask dir used to raise FileNotFoundError out of the launcher
        # script, so the napari window died on a traceback instead of the
        # caller's actionable "no valid positions in <dir>" message.
        print(f"[ERROR] Mask directory does not exist: {mask_dir}")
        return []

    pos_folders = [d for d in os.listdir(mask_dir) if os.path.isdir(os.path.join(mask_dir, d))]

    valid_positions = []

    for pos in sorted(pos_folders):
        pos_mask_dir = os.path.join(mask_dir, pos)
        # Check each pattern until we find mask files
        for pattern in MASK_FILE_PATTERNS:
            mask_files = safe_glob(os.path.join(pos_mask_dir, pattern))
            if mask_files:
                valid_positions.append(pos)
                break  # Found masks, no need to check other patterns

    if dir_holds_masks(mask_dir):
        # Flat stage folder: the masks sit directly in ``mask_dir`` with the scene
        # in the filename, which is what a segment/track run over an externally
        # stitched series writes. Name the single position after that scene so the
        # raw-side subfolder lookup and the dashboard's normalized scene token
        # ("S0") both still resolve; fall back to the folder's own name.
        #
        # It goes FIRST, and is added even when a subdirectory also matched: a
        # flat folder's siblings are by-products (``roi_viz/`` overlays), not
        # scenes, and any one of them holding a stray .tif would otherwise be
        # selected as the position while the real masks went unlisted.
        #
        # A flat folder holding SEVERAL scenes is refused: the loader globs it by
        # channel, not by scene, so one position would stack both scenes' timepoints.
        scenes = scenes_in_filenames(Path(mask_dir))
        if len(scenes) > 1:
            print(
                f"[ERROR] {mask_dir} holds masks from {len(scenes)} scenes side by side "
                f"({', '.join(sorted(scenes))}). Move each scene's masks into its own "
                "subfolder to view them."
            )
        else:
            scene = next(iter(scenes), None) or os.path.basename(os.path.normpath(mask_dir))
            if scene not in valid_positions:
                valid_positions.insert(0, scene)

    return valid_positions


def discover_positions_auto(source_dir: str, source_type: str = "auto") -> list[str]:
    """
    Discover available positions from either a TIF or Zarr source directory.

    Parameters
    ----------
    source_dir : str
        Path to the source directory. For TIF: a directory containing
        position subfolders. For Zarr: a directory containing ``.zarr`` folders.
    source_type : str
        ``"tif"``, ``"zarr"``, or ``"auto"`` (auto-detect from contents).

    Returns
    -------
    list[str]
        Sorted list of position names.
    """
    from .zarr_loaders import detect_source_type, discover_positions_zarr

    if source_type == "auto":
        source_type = detect_source_type(source_dir)
        print(f"[INFO] Auto-detected source type: {source_type}")

    if source_type == "zarr":
        return discover_positions_zarr(source_dir)
    return discover_positions(source_dir)


def load_position_data_auto(
    position: str,
    raw_source: str,
    mask_source: str,
    source_type: str = "auto",
    voxel_size: tuple[float, float, float] = (0.50, 0.16, 0.16),
    image_channels: list[int] | None = None,
    mask_channels: list[int] | None = None,
) -> tuple[
    ChannelData,
    tuple[float, float, float],
]:
    """
    Load all data for a position from either TIF or Zarr sources.

    Dispatches to ``load_position_data()`` (TIF) or ``load_position_data_zarr()``
    based on ``source_type``. Returns the same channel-keyed structure either way.

    Parameters
    ----------
    position : str
        Position identifier
    raw_source : str
        Raw image directory (TIF folder or zarr container directory)
    mask_source : str
        Mask directory (TIF folder or zarr container directory)
    source_type : str
        ``"tif"``, ``"zarr"``, or ``"auto"`` (auto-detect)
    voxel_size : tuple
        Default voxel size used for TIF and as fallback for Zarr
    image_channels, mask_channels : list[int], optional
        Channel filters

    Returns
    -------
    channel_data : dict[int, tuple]
        Maps channel index to ``(img_dask, lbl_dask, tracks, is_tracked)``
    resolved_voxel_size : tuple[float, float, float]
        Voxel size used (from zarr metadata if applicable, else input)
    """
    from .zarr_loaders import detect_source_type, load_position_data_zarr

    if source_type == "auto":
        # Detect from mask source (more reliable than raw)
        source_type = detect_source_type(mask_source) if mask_source else detect_source_type(raw_source)
        print(f"[INFO] Auto-detected source type: {source_type}")

    if source_type == "zarr":
        return load_position_data_zarr(
            position=position,
            raw_zarr_dir=raw_source,
            mask_zarr_dir=mask_source,
            voxel_size=None,  # Read from metadata
            image_channels=image_channels,
            mask_channels=mask_channels,
        )

    # TIF path
    channel_data = load_position_data(
        position=position,
        raw_dir=raw_source,
        mask_dir=mask_source,
        voxel_size=voxel_size,
        image_channels=image_channels,
        mask_channels=mask_channels,
    )
    return channel_data, voxel_size


def patch_napari_3d_value_error(viewer=None):
    """Monkey-patch napari for OME-Zarr compatibility.

    Applies three fixes:

    1. **IndexError in volumetric mode** — napari's ``_get_value_ray``
       crashes when the async slicer holds a stale 2D slice while the
       ray-caster expects 3D.  Wraps the method to return ``None``.

    2. **napari-ome-zarr .pop() mutation** — ``transform_scale`` mutates
       the cached ``coordinateTransformations`` via ``.pop()``.  Wraps
       the function to deep-copy metadata first.

    3. **Additive blending for OME-Zarr layers** — napari-ome-zarr does
       not read the ``blending`` key from OMERO metadata.  napari defaults
       the first channel to ``translucent_no_depth`` and the rest to
       ``additive``.  This patch sets all Image layers loaded from
       OME-Zarr to additive blending.

    Call once after creating the napari ``Viewer``::

        import napari
        viewer = napari.Viewer()

        from bfs2.visualization.napari_viewer import patch_napari_3d_value_error
        patch_napari_3d_value_error(viewer)

    Parameters
    ----------
    viewer : napari.Viewer, optional
        If provided, hooks into layer insertion events to set additive
        blending on all new Image layers.  Without a viewer, only the
        class-level patches (1 & 2) are applied.
    """
    try:
        from napari.layers._scalar_field.scalar_field import ScalarFieldBase
    except ImportError:
        return  # napari not installed

    original = ScalarFieldBase._get_value_ray

    def _safe_get_value_ray(self, start_point, end_point, dims_displayed):
        try:
            return original(self, start_point, end_point, dims_displayed)
        except (IndexError, ValueError):
            # Transient: async slicer hasn't loaded the 3D volume yet
            return None

    ScalarFieldBase._get_value_ray = _safe_get_value_ray

    # Also patch napari-ome-zarr's transform_scale to avoid mutating
    # the cached coordinateTransformations via .pop().  The original
    # code does ``scale.pop(channel_axis)`` which corrupts the shared
    # metadata dict for any subsequent reads.
    try:
        import napari_ome_zarr._reader as _noz_reader

        _orig_transform_scale = _noz_reader.transform_scale

        def _safe_transform_scale(node_metadata, metadata, channel_axis):
            import copy

            safe_meta = copy.deepcopy(node_metadata)
            return _orig_transform_scale(safe_meta, metadata, channel_axis)

        _noz_reader.transform_scale = _safe_transform_scale
    except (ImportError, AttributeError):
        pass  # napari-ome-zarr not installed or API changed

    # Hook into viewer layer events to force additive blending on all
    # Image layers.  napari-ome-zarr does NOT read the "blending" key
    # from OMERO metadata, so we must set it after layers are created.
    if viewer is not None:
        try:
            from napari.layers import Image as NapariImage

            def _on_layer_inserted(event):
                layer = event.value
                if isinstance(layer, NapariImage):
                    layer.blending = "additive"

            viewer.layers.events.inserted.connect(_on_layer_inserted)

            # Also fix any layers already loaded
            for layer in viewer.layers:
                if isinstance(layer, NapariImage):
                    layer.blending = "additive"
        except (ImportError, AttributeError):
            pass
