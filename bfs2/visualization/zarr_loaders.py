"""
Lazy OME-Zarr loading with Dask for memory-efficient visualization.

Implements on-demand loading of OME-Zarr (NGFF 0.4/0.5) datasets using Dask arrays,
producing per-channel 4D (T, Z, Y, X) arrays that match the TIF loading interface
in dask_loaders.py. This allows all downstream Napari layer code, widgets, and
annotation tools to work identically with both TIF and Zarr sources.

Typical OME-Zarr structure (from BFS2 postprocessing):

    ZarrOut/
        Raw/Position_S0.zarr/        # 5D image data (T, C, Z, Y, X)
            .zattrs                   # multiscales + omero metadata
            0/                        # level 0 (full resolution)
            1/                        # level 1 (2x downsampled)
        tracked/Position_S0.zarr/    # 5D mask data (T, C, Z, Y, X)
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
import zarr

logger = logging.getLogger(__name__)


def discover_positions_zarr(zarr_dir: str) -> list[str]:
    """
    Discover available positions by scanning for .zarr folders.

    Parameters
    ----------
    zarr_dir : str
        Directory containing position .zarr folders
        (e.g., ``project/ZarrOut/tracked/``)

    Returns
    -------
    list[str]
        Sorted list of position names (without .zarr suffix)
    """
    zarr_dir_path = Path(zarr_dir)
    if not zarr_dir_path.exists():
        print(f"[WARN] Zarr directory does not exist: {zarr_dir}")
        return []

    positions = []
    for entry in zarr_dir_path.iterdir():
        if entry.is_dir() and entry.suffix == ".zarr":
            positions.append(entry.stem)

    positions.sort()
    print(f"[INFO] Discovered {len(positions)} zarr positions in {zarr_dir}")
    return positions


def read_zarr_metadata(zarr_path: str) -> dict[str, Any]:
    """
    Read OME-NGFF metadata from a zarr group.

    Extracts voxel size, channel labels, array shape, and pyramid level
    count from the zarr's ``multiscales`` and ``omero`` attributes.

    Parameters
    ----------
    zarr_path : str
        Path to a ``.zarr`` directory

    Returns
    -------
    dict
        Keys:

        - ``voxel_size`` : tuple[float, float, float] — (Z, Y, X) in microns
        - ``channels`` : list[str] — channel label strings
        - ``shape`` : tuple[int, ...] — full array shape at level 0 (T, C, Z, Y, X)
        - ``n_levels`` : int — number of pyramid levels
        - ``axes`` : list[str] — axis names (e.g., ["t", "c", "z", "y", "x"])
    """
    root = _open_zarr_readonly(zarr_path)
    attrs: dict[str, Any] = dict(root.attrs)

    # NGFF 0.5 wraps under "ome" key; 0.4 uses top-level attrs
    ome: dict[str, Any] = attrs.get("ome") or {}
    multiscales: list[dict[str, Any]] = ome.get("multiscales") or attrs.get("multiscales") or []

    if not multiscales:
        raise ValueError(f"No multiscales metadata found in {zarr_path}")

    ms: dict[str, Any] = multiscales[0]

    # Extract axes
    axes: list[str] = [ax["name"] for ax in ms.get("axes", [])]

    # Extract voxel size from level-0 coordinateTransformations
    voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0)  # default (Z, Y, X)
    datasets: list[dict[str, Any]] = ms.get("datasets") or []
    if datasets:
        transforms: list[dict[str, Any]] = datasets[0].get("coordinateTransformations") or []
        for t in transforms:
            if t.get("type") == "scale":
                scale = t.get("scale") or []
                # Scale is ordered by axes: typically [T, C, Z, Y, X]
                # Extract Z, Y, X (last 3 spatial dims)
                if len(scale) >= 3:
                    voxel_size = (
                        float(scale[-3]),
                        float(scale[-2]),
                        float(scale[-1]),
                    )
                break

    # Extract channel labels from omero metadata
    omero: dict[str, Any] = ome.get("omero") or attrs.get("omero") or {}
    channels: list[str] = []
    for ch in omero.get("channels") or []:
        channels.append(str(ch.get("label", f"C{len(channels)}")))

    # Get array shape from level 0
    shape: tuple[int, ...] = ()
    if "0" in root:
        level0 = root["0"]
        level0_shape = getattr(level0, "shape", None)
        if level0_shape is not None:
            shape = tuple(int(d) for d in level0_shape)

    # If no channel labels from omero, infer from shape
    if not channels and len(shape) >= 5:
        n_channels = shape[1]  # (T, C, Z, Y, X)
        channels = [f"C{i}" for i in range(n_channels)]

    n_levels = len(datasets) if datasets else 1

    metadata = {
        "voxel_size": voxel_size,
        "channels": channels,
        "shape": shape,
        "n_levels": n_levels,
        "axes": axes,
    }
    print(f"[INFO] Zarr metadata: shape={shape}, voxel={voxel_size}, channels={channels}, levels={n_levels}")
    return metadata


def load_zarr_channel(
    zarr_path: str,
    channel: int,
    level: int = 0,
) -> da.Array:
    """
    Load a single channel from an OME-Zarr as a 4D Dask array.

    Indexes the channel dimension out of the 5D zarr array to produce
    a 4D ``(T, Z, Y, X)`` array matching the TIF loading interface.

    Parameters
    ----------
    zarr_path : str
        Path to ``.zarr`` directory
    channel : int
        Channel index to extract (0-based)
    level : int
        Pyramid level (0 = full resolution)

    Returns
    -------
    da.Array
        Lazy 4D array with shape ``(T, Z, Y, X)``
    """
    root = _open_zarr_readonly(zarr_path)
    level_key = str(level)

    if level_key not in root:
        raise KeyError(f"Pyramid level '{level_key}' not found in {zarr_path}")

    arr = da.from_zarr(root[level_key])

    # Expected shape: (T, C, Z, Y, X)
    if arr.ndim == 5:
        # Index out the channel dimension
        channel_arr = arr[:, channel, :, :, :]
        print(f"[INFO] Loaded zarr channel {channel} from level {level}: shape {channel_arr.shape}")
        return channel_arr
    elif arr.ndim == 4:
        # Already (T, Z, Y, X) — single channel zarr
        print(f"[INFO] Loaded zarr (4D, single channel) from level {level}: shape {arr.shape}")
        return arr
    elif arr.ndim == 3:
        # (Z, Y, X) — single timepoint, single channel
        # Add time dimension
        expanded = arr[np.newaxis, ...]  # (1, Z, Y, X)
        print(f"[INFO] Loaded zarr (3D) from level {level}: shape {expanded.shape}")
        return expanded
    else:
        raise ValueError(
            f"Unexpected zarr array dimensionality: {arr.ndim}D (shape={arr.shape}). Expected 3D, 4D, or 5D."
        )


def load_zarr_channel_multiscale(
    zarr_path: str,
    channel: int,
) -> list[da.Array]:
    """
    Load all pyramid levels of a single channel from an OME-Zarr.

    Returns a list of 4D ``(T, Z, Y, X)`` dask arrays, one per pyramid
    level (index 0 = full resolution, higher = downsampled).

    Parameters
    ----------
    zarr_path : str
        Path to ``.zarr`` directory
    channel : int
        Channel index to extract (0-based)

    Returns
    -------
    list[da.Array]
        One lazy 4D array per pyramid level
    """
    root = _open_zarr_readonly(zarr_path)

    # Discover pyramid levels from OME-NGFF multiscales metadata.
    # The spec defines each resolution via datasets[].path which can be
    # any relative string (not necessarily numeric), so we prefer the metadata
    # over filtering root.keys() for digit-only names.
    multiscales_meta = root.attrs.get("multiscales", None)
    if multiscales_meta and isinstance(multiscales_meta, list) and multiscales_meta:
        datasets = multiscales_meta[0].get("datasets", [])
        level_keys = [str(ds["path"]) for ds in datasets if "path" in ds]
    else:
        # Fallback for stores without multiscales metadata: sort numeric root keys
        level_keys = sorted(
            (k for k in root.keys() if k.isdigit()),
            key=int,
        )

    if not level_keys:
        raise KeyError(f"No pyramid levels found in {zarr_path}")

    levels: list[da.Array] = []
    for lk in level_keys:
        arr = da.from_zarr(root[lk])
        if arr.ndim == 5:
            levels.append(arr[:, channel, :, :, :])
        elif arr.ndim == 4:
            levels.append(arr)
        elif arr.ndim == 3:
            levels.append(arr[np.newaxis, ...])
        else:
            raise ValueError(
                f"Unexpected zarr array dimensionality at level {lk}: "
                f"{arr.ndim}D (shape={arr.shape}). Expected 3D, 4D, or 5D."
            )

    print(
        f"[INFO] Loaded multiscale zarr channel {channel}: "
        f"{len(levels)} levels, shapes={[level.shape for level in levels]}"
    )
    return levels


def find_tracking_json_for_zarr(
    zarr_dir: str,
    position: str,
) -> str | None:
    """
    Search for tracking_data.json associated with a zarr position.

    Checks multiple locations where tracking data may be stored alongside
    or near the zarr files.

    Parameters
    ----------
    zarr_dir : str
        Directory containing zarr files (e.g., ``ZarrOut/tracked/``)
    position : str
        Position name (without .zarr suffix)

    Returns
    -------
    str or None
        Path to tracking_data.json, or None if not found
    """
    zarr_dir_path = Path(zarr_dir)

    # Search locations in priority order
    candidates = [
        # 1. Inside the zarr directory itself (custom attribute)
        zarr_dir_path / f"{position}.zarr" / "tracking_data.json",
        # 2. Sibling to the zarr file
        zarr_dir_path / position / "tracking_data.json",
        zarr_dir_path / "tracking_data.json",
        # 3. In a parallel tracked/ directory (BFS2 project layout)
        zarr_dir_path.parent / "tracked" / position / "tracking_data.json",
        # 4. Original TIF mask directory structure (pre-postprocessing)
        zarr_dir_path.parent.parent / "tracked" / position / "tracking_data.json",
        # 5. Artifacts directory at project root
        zarr_dir_path.parent.parent / "FEATURES" / position / "tracking_data.json",
    ]

    for candidate in candidates:
        if candidate.exists():
            print(f"[INFO] Found tracking JSON: {candidate}")
            return str(candidate)

    print(f"[WARN] No tracking_data.json found for position '{position}' near {zarr_dir}")
    return None


def load_position_data_zarr(
    position: str,
    raw_zarr_dir: str,
    mask_zarr_dir: str,
    voxel_size: tuple[float, float, float] | None = None,
    image_channels: list[int] | None = None,
    mask_channels: list[int] | None = None,
    level: int = 0,
) -> tuple[dict[int, tuple[Any, Any, np.ndarray | None, bool]], tuple[float, float, float]]:
    """
    Load all data for a position from OME-Zarr sources.

    Produces per-channel multiscale pyramid data (list of 4D arrays, one
    per resolution level) so that napari can render them as multiscale
    layers and the ResolutionScaleWidget can manage level switching.

    Parameters
    ----------
    position : str
        Position name (e.g., "Position_S0")
    raw_zarr_dir : str
        Directory containing raw image zarrs
    mask_zarr_dir : str
        Directory containing mask zarrs (tracked or segmented)
    voxel_size : tuple, optional
        Override voxel size (Z, Y, X) in microns. If None, reads from
        zarr metadata.
    image_channels : list[int], optional
        Channels to load from raw. None = all.
    mask_channels : list[int], optional
        Channels to load from masks. None = all (typically channel 0).
    level : int
        Ignored (kept for API compatibility). All pyramid levels are
        loaded for multiscale support.

    Returns
    -------
    channel_data : dict[int, tuple]
        Maps channel index to ``(img_data, lbl_data, tracks, is_tracked)``.
        img_data/lbl_data are ``list[da.Array]`` (multiscale pyramid) or None.
    resolved_voxel_size : tuple[float, float, float]
        Voxel size used (from metadata or override)
    """
    raw_zarr_path = os.path.join(raw_zarr_dir, f"{position}.zarr")
    mask_zarr_path = os.path.join(mask_zarr_dir, f"{position}.zarr")

    channel_data: dict[int, tuple[Any, Any, np.ndarray | None, bool]] = {}
    resolved_voxel_size = voxel_size or (0.50, 0.16, 0.16)

    # --- Load raw image data ---
    raw_metadata = None
    raw_channels_available: list[int] = []
    if os.path.isdir(raw_zarr_path):
        try:
            raw_metadata = read_zarr_metadata(raw_zarr_path)
            resolved_voxel_size = raw_metadata["voxel_size"]
            n_raw_channels = len(raw_metadata["channels"])
            raw_channels_available = list(range(n_raw_channels))
        except Exception as e:
            print(f"[WARN] Could not read raw zarr metadata: {e}")
    else:
        print(f"[INFO] No raw zarr found at {raw_zarr_path}")

    # --- Load mask data ---
    mask_metadata = None
    mask_channels_available: list[int] = []
    is_tracked = False
    if os.path.isdir(mask_zarr_path):
        try:
            mask_metadata = read_zarr_metadata(mask_zarr_path)
            n_mask_channels = len(mask_metadata["channels"])
            mask_channels_available = list(range(n_mask_channels))
            # If no raw metadata, get voxel size from masks
            if raw_metadata is None:
                resolved_voxel_size = mask_metadata["voxel_size"]
            # Detect if tracked by checking parent dir name
            parent_name = Path(mask_zarr_dir).name.lower()
            is_tracked = "track" in parent_name
        except Exception as e:
            print(f"[WARN] Could not read mask zarr metadata: {e}")
    else:
        print(f"[INFO] No mask zarr found at {mask_zarr_path}")

    if voxel_size is not None:
        resolved_voxel_size = voxel_size
        print(f"[INFO] Using override voxel size: {resolved_voxel_size}")
    else:
        print(f"[INFO] Using zarr metadata voxel size: {resolved_voxel_size}")

    # --- Load tracking data ---
    from .napari_viewer import load_tracks_from_json

    tracking_json = find_tracking_json_for_zarr(mask_zarr_dir, position)
    tracks = None
    if tracking_json:
        tracks = load_tracks_from_json(tracking_json)

    # --- Determine which channels to load ---
    channels_to_load_raw = image_channels or raw_channels_available
    channels_to_load_mask = mask_channels or mask_channels_available

    # Build the unified channel set (using raw channels as primary)
    all_channels = sorted(set(channels_to_load_raw) | set(channels_to_load_mask))
    if not all_channels:
        # If nothing found, try channel 0 as fallback
        all_channels = [0]

    for ch in all_channels:
        img_data = None
        lbl_data = None

        # Load raw channel — all pyramid levels
        if ch in channels_to_load_raw and os.path.isdir(raw_zarr_path):
            try:
                img_data = load_zarr_channel_multiscale(raw_zarr_path, ch)
            except Exception as e:
                print(f"[WARN] Could not load raw channel {ch}: {e}")

        # Load mask channel only when the requested channel actually exists
        # in the mask zarr. Previously we fell back to channel 0 which caused
        # the same label volume to be duplicated across every raw channel for
        # multi-channel datasets with a single-channel mask, producing
        # duplicate labels layers and breaking annotation/filtering behavior.
        if ch in channels_to_load_mask and os.path.isdir(mask_zarr_path):
            try:
                lbl_data = load_zarr_channel_multiscale(mask_zarr_path, ch)
            except Exception as e:
                print(f"[WARN] Could not load mask channel {ch}: {e}")

        # Only include channels that have at least some data
        if img_data is not None or lbl_data is not None:
            # Tracks are shared across channels
            channel_data[ch] = (img_data, lbl_data, tracks, is_tracked)

    print(f"[INFO] Loaded zarr position '{position}': {len(channel_data)} channel(s)")
    return channel_data, resolved_voxel_size


def detect_source_type(directory: str) -> str:
    """
    Auto-detect whether a directory contains TIF or Zarr data.

    Parameters
    ----------
    directory : str
        Path to check

    Returns
    -------
    str
        ``"zarr"`` if .zarr directories found, ``"tif"`` otherwise
    """
    dir_path = Path(directory)
    if not dir_path.exists():
        return "tif"

    for entry in dir_path.iterdir():
        if entry.is_dir() and entry.suffix == ".zarr":
            return "zarr"

    return "tif"


def discover_zarr_subdirs(zarr_out_root: str) -> dict[str, str]:
    """
    Auto-discover image and mask subdirectories within a ZarrOut root.

    Scans a ``ZarrOut/`` directory for standard BFS2 subdirectories
    containing .zarr files.

    Parameters
    ----------
    zarr_out_root : str
        Path to ZarrOut directory

    Returns
    -------
    dict
        Keys: ``"raw_dir"``, ``"mask_dir"`` (may be empty strings if
        not found). Also includes ``"image_dirs"`` and ``"mask_dirs"``
        lists for all discovered directories.
    """
    root = Path(zarr_out_root)
    result: dict[str, Any] = {
        "raw_dir": "",
        "mask_dir": "",
        "image_dirs": [],
        "mask_dirs": [],
    }

    if not root.exists():
        return result

    # Standard BFS2 image subdirectory names
    image_names = ["Raw", "Raw_Denoised", "FixedOffsetCorrected", "BROffsetCorrected", "Denoised"]
    # Standard BFS2 mask subdirectory names
    mask_names = ["tracked", "segment", "masks", "segmented"]

    mask_keywords = {"mask", "track", "segment", "tracked", "segmented"}

    def _has_zarr_children(path: Path) -> bool:
        try:
            return any(p.suffix == ".zarr" for p in path.iterdir() if p.is_dir())
        except OSError:
            return False

    def _is_mask_name(name: str) -> bool:
        name_lower = name.lower()
        return (
            any(name_lower == m.lower() for m in mask_names)
            or "track" in name_lower
            or any(kw in name_lower for kw in mask_keywords)
        )

    def _is_image_name(name: str) -> bool:
        name_lower = name.lower()
        return any(name_lower == i.lower() for i in image_names) or name_lower == "raw"

    def _add_mask(dir_path: Path) -> None:
        result["mask_dirs"].append(str(dir_path))
        if not result["mask_dir"]:
            result["mask_dir"] = str(dir_path)

    def _add_image(dir_path: Path) -> None:
        result["image_dirs"].append(str(dir_path))
        if not result["raw_dir"]:
            result["raw_dir"] = str(dir_path)

    for subdir in root.iterdir():
        if not subdir.is_dir():
            continue
        if _has_zarr_children(subdir):
            # Flat layout: ZarrOut/Raw/Position_S0.zarr
            if _is_mask_name(subdir.name):
                _add_mask(subdir)
            elif _is_image_name(subdir.name):
                _add_image(subdir)
            else:
                _add_image(subdir)
        else:
            # Container layout: ZarrOut/preprocessed/<child>/Position_S0.zarr
            # Use parent name to determine classification when child name
            # doesn't match any known category.
            parent_is_mask = _is_mask_name(subdir.name)
            parent_is_image = _is_image_name(subdir.name)
            try:
                children = sorted(subdir.iterdir())
            except OSError:
                continue
            for child in children:
                if not child.is_dir() or not _has_zarr_children(child):
                    continue
                if _is_mask_name(child.name):
                    _add_mask(child)
                elif _is_image_name(child.name):
                    _add_image(child)
                elif parent_is_mask:
                    _add_mask(child)
                elif parent_is_image:
                    _add_image(child)
                else:
                    _add_image(child)

    print(
        f"[INFO] Discovered zarr subdirs in {zarr_out_root}: "
        f"image={[Path(d).name for d in result['image_dirs']]}, "
        f"mask={[Path(d).name for d in result['mask_dirs']]}"
    )
    return result


def load_via_napari_ome_zarr(zarr_path: str) -> list[tuple] | None:
    """
    Load an OME-Zarr using the napari-ome-zarr plugin reader.

    This provides multiscale pyramid support natively but gives less
    control over layer naming and channel handling than direct loading.

    Parameters
    ----------
    zarr_path : str
        Path to a ``.zarr`` directory

    Returns
    -------
    list[tuple] or None
        List of ``(data, kwargs, layer_type)`` tuples for napari,
        or None if the plugin is not available.
    """
    try:
        from napari_ome_zarr._reader import napari_get_reader  # type: ignore[import-not-found]
    except ImportError:
        print("[WARN] napari-ome-zarr not installed. Install with: pip install napari-ome-zarr")
        return None

    reader = napari_get_reader(zarr_path)
    if reader is None:
        print(f"[WARN] napari-ome-zarr could not read: {zarr_path}")
        return None

    layers = reader(zarr_path)
    print(f"[INFO] napari-ome-zarr loaded {len(layers)} layer(s) from {zarr_path}")
    return layers


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


@lru_cache(maxsize=32)
def _open_zarr_readonly(zarr_path: str) -> zarr.Group:
    """Open a zarr group in read-only mode with caching."""
    # Try consolidated metadata first (faster for network drives)
    try:
        return zarr.open_consolidated(zarr_path, mode="r")
    except Exception:
        pass
    return zarr.open_group(zarr_path, mode="r")
