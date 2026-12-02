"""
Automatic metadata extraction from microscopy files.
Extracts voxel sizes, dimensions, channel names, etc.
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

# Import cross-platform path utilities
from bfs2.io.formats import detect_file_type, is_directory_format, missing_plugin_hint
from bfs2.io.remote_file_utils import czi_url_needs_bioio_plugin, get_bioimage_kwargs, get_file_extension
from bfs2.utils.path_utils import (
    get_path_name,
    get_path_parent,
    is_url_path,
    join_paths,
    safe_glob,
    safe_is_dir,
    safe_path_exists,
)

if TYPE_CHECKING:
    from bioio import BioImage

logger = logging.getLogger(__name__)


def _get_bioimage_class() -> tuple[type | None, Exception | None]:
    """Lazily import BioImage, returning (class, None) or (None, error).

    Uses except Exception to catch cupy AttributeError that propagates
    through bioio -> dask -> cupy on systems with CUDA version mismatches.
    """
    try:
        from bioio import BioImage

        return BioImage, None
    except Exception as exc:
        return None, exc


# Per-path result cache for is_zarr_directory — the check used to walk the
# ENTIRE directory tree on every call (code-review finding I19).
_zarr_dir_cache: dict[str, bool] = {}
_zarr_dir_cache_lock = threading.Lock()

# Zarr store markers that live at the store root. Zarr v2: .zgroup/.zattrs for
# groups (e.g. OME-Zarr multiscale roots), .zarray when the path is itself an
# array. Zarr v3 (OME-Zarr 0.5+): a single consolidated zarr.json for both
# groups and arrays. Without the v3 marker, v3 stores are misrouted as TIFF
# folders by extract_metadata's directory fast-path.
_ZARR_ROOT_MARKERS = (".zgroup", ".zattrs", ".zarray", "zarr.json")


def clear_zarr_directory_cache() -> None:
    """Clear the per-path is_zarr_directory cache (e.g. after creating stores)."""
    with _zarr_dir_cache_lock:
        _zarr_dir_cache.clear()


def is_zarr_directory(path: str) -> bool:
    """
    Check if a directory is a zarr dataset by looking for zarr metadata files.

    Valid zarr stores carry their metadata at the root: ``.zgroup`` /
    ``.zattrs`` for v2 groups (OME-Zarr multiscale roots), ``.zarray`` when the
    path is itself a v2 array, or ``zarr.json`` for v3 (OME-Zarr 0.5+) groups
    and arrays alike. Only those immediate root markers are checked —
    the previous implementation recursively walked the entire tree on every
    call, which is O(files) per check on large stores (code-review finding
    I19). Positive results are cached per path; negative results are NOT
    cached so a store created after a failed check is still detected (e.g.
    raw_extraction validating a freshly written canonical zarr).

    Args:
        path: Path to check (local or UNC)

    Returns:
        True if the directory is a zarr dataset, False otherwise
    """
    if not safe_path_exists(path) or not safe_is_dir(path):
        return False

    with _zarr_dir_cache_lock:
        if _zarr_dir_cache.get(path):
            return True

    result = False
    try:
        for marker in _ZARR_ROOT_MARKERS:
            if safe_path_exists(join_paths(path, marker)):
                result = True
                break
    except Exception:
        # If we can't read the directory, it's not a valid zarr
        result = False

    if result:
        with _zarr_dir_cache_lock:
            _zarr_dir_cache[path] = True
    return result


def get_zarr_parent_if_resolution_level(path: str) -> str:
    """
    Check if path is an OME-Zarr resolution level (e.g., '0/', '1/') and return parent if so.

    OME-Zarr multiscale pyramids have resolution levels as subdirectories:
    data.zarr/          <- Parent OME-Zarr (has .zattrs with multiscales metadata)
        0/              <- Resolution level (has .zarray)
        1/              <- Resolution level

    BioImage needs the parent directory, not the resolution level.

    Args:
        path: Path to check

    Returns:
        Parent directory if path is a resolution level, otherwise original path
    """
    if not safe_path_exists(path) or not safe_is_dir(path):
        return path

    try:
        # Check if this directory is a numeric resolution level (0, 1, 2, etc.)
        dir_name = get_path_name(path)

        # OME-Zarr resolution levels are typically named '0', '1', '2', etc.
        if dir_name.isdigit():
            parent_path = get_path_parent(path)

            # Check if parent has .zattrs or .zgroup (OME-Zarr indicators)
            # and if current dir has .zarray (resolution level indicator)
            parent_has_zattrs = safe_path_exists(join_paths(parent_path, ".zattrs"))
            parent_has_zgroup = safe_path_exists(join_paths(parent_path, ".zgroup"))
            current_has_zarray = safe_path_exists(join_paths(path, ".zarray"))

            # If parent has OME-Zarr metadata and current has .zarray, this is a resolution level
            if (parent_has_zattrs or parent_has_zgroup) and current_has_zarray:
                print(f"Detected OME-Zarr resolution level '{dir_name}'. Using parent: {parent_path}")
                return parent_path
    except Exception as e:
        print(f"Warning: Could not check for OME-Zarr parent: {e}")

    return path


# Prefix of multiscales[].metadata.method in every store bfs2.postprocessing.omezarr_converter writes
_BFS_OMEZARR_WRITER = "bfs2.postprocessing.omezarr_converter"


def ngff_time_interval_ms(attrs: Any, scene_index: int = 0) -> float | None:
    """Frame interval in ms from an OME-Zarr group's NGFF attributes, or ``None``.

    Reads the level-0 scale of the axis whose ``type`` is ``"time"`` (NGFF fixes
    neither its position nor its name), times the multiscale-level scale NGFF
    applies after it, and converts the axis ``unit`` to milliseconds. NGFF 0.5
    nests ``multiscales`` under ``"ome"``, 0.4 keeps it at the top level;
    ``scene_index`` picks the entry, as bioio-ome-zarr does for scenes.

    ``None`` when there is no time axis, its unit is missing or unrecognised
    (NGFF has no default unit, so assuming seconds would fabricate a cadence),
    or the store is one of BFS's own and its scale is the identity 1.0: BFS's
    converter writes exactly that, unit "second", whatever the real interval
    was. Another writer's 1.0 with a unit is taken as declared (1 min/frame is
    a real cadence).
    """
    from bfs2.io.tiff_folder import _TIME_UNIT_TO_MS

    if not isinstance(attrs, Mapping):
        return None
    ome = attrs.get("ome")
    multiscales = (ome.get("multiscales") if isinstance(ome, Mapping) else None) or attrs.get("multiscales")
    try:
        multiscale = multiscales[scene_index]
        axes = list(multiscale["axes"])
        t_axis = next(i for i, ax in enumerate(axes) if isinstance(ax, Mapping) and ax.get("type") == "time")
        ms_per_unit = _TIME_UNIT_TO_MS.get(str(axes[t_axis].get("unit") or "").strip().lower())
        interval = 1.0
        # NGFF requires a scale on every dataset; only the multiscale-level one is optional
        for transforms, default in (
            (multiscale["datasets"][0].get("coordinateTransformations"), None),
            (multiscale.get("coordinateTransformations"), [1.0] * len(axes)),
        ):
            scale = next((t["scale"] for t in transforms or () if t.get("type") == "scale"), default)
            if scale is None or len(scale) != len(axes):
                return None
            interval *= float(scale[t_axis])
        writer = str((multiscale.get("metadata") or {}).get("method", ""))
    except (AttributeError, IndexError, KeyError, StopIteration, TypeError, ValueError):
        return None
    if interval == 1.0 and writer.startswith(_BFS_OMEZARR_WRITER):
        logger.debug("OME-Zarr time scale 1.0 is BFS's converter placeholder, not a measured interval")
        return None
    if ms_per_unit is None or not math.isfinite(interval) or interval <= 0:
        return None
    return interval * ms_per_unit


@dataclass
class ImageMetadata:
    """
    Extracted metadata from microscopy file.

    Attributes
    ----------
    voxel_size_x_um : float
        X pixel size in micrometers
    voxel_size_y_um : float
        Y pixel size in micrometers
    voxel_size_z_um : float or None
        Z step size in micrometers. ``None`` for a single-plane file that
        records no Z spacing: one plane has no step, and inventing one would be
        indistinguishable from a measurement.
    shape : Tuple[int, ...]
        Full image shape (order depends on file type)
    dims : str
        Dimension order (e.g., 'TCZYX')
    n_timepoints : int
        Number of timepoints
    n_channels : int
        Number of channels
    n_scenes : int
        Number of scenes/positions
    channel_names : List[str]
        Channel names if available
    scene_names : List[str]
        Scene/position names if available (with XY positions for ND2)
    scene_positions : List[Tuple[float, float]]
        XY stage positions in µm for each scene
    time_interval_ms : Optional[float]
        Time interval between timepoints in milliseconds
    objective_na : Optional[float]
        Objective numerical aperture
    objective_mag : Optional[float]
        Objective magnification
    file_type : str
        Detected file type
    """

    # Physical dimensions
    voxel_size_x_um: float
    voxel_size_y_um: float
    voxel_size_z_um: float | None

    # Image dimensions
    shape: tuple[int, ...]
    dims: str
    n_timepoints: int
    n_channels: int
    n_scenes: int

    # Names
    channel_names: list[str]
    scene_names: list[str]

    # Scene positions (XY stage coordinates in µm)
    scene_positions: list[tuple[float, float]] | None = None

    # Estimated well IDs (e.g., ["D9", "E10"]) from XY positions
    estimated_well_ids: list[str] | None = None

    # Time info
    time_interval_ms: float | None = None

    #: The timepoint numbers the filenames actually encode, when they encode any
    #: (``[100, 101, ... 299]`` for a ``stitched_TP100..TP299`` series). Timepoint
    #: *selections* — ``tp_range``, the filelist's tp_start/tp_end — count 1..N
    #: positionally, so without this the two numbering schemes are invisible to
    #: the user: "1-200" is correct for that folder and looks wrong next to the
    #: filenames. ``None`` when the filenames carry no timepoint token.
    timepoint_labels: list[int] | None = None

    # Microscope info
    objective_na: float | None = None
    objective_mag: float | None = None

    # File info
    file_type: str = "unknown"

    def __str__(self) -> str:
        """Human-readable summary."""
        lines = [
            "Image Metadata:",
            f"  File type: {self.file_type}",
            f"  Dimensions: {self.dims} = {self.shape}",
            f"  Voxel size: {self.voxel_size_x_um:.3f} x {self.voxel_size_y_um:.3f} x "
            + (f"{self.voxel_size_z_um:.3f}" if self.voxel_size_z_um is not None else "unknown")
            + " um (XxYxZ)",
            f"  Timepoints: {self.n_timepoints}",
            f"  Channels: {self.n_channels}",
            f"  Scenes: {self.n_scenes}",
        ]

        if self.time_interval_ms is not None:
            # Convert to appropriate unit for display
            if self.time_interval_ms >= 60000:
                lines.append(f"  Time interval: {self.time_interval_ms / 60000:.1f} min")
            elif self.time_interval_ms >= 1000:
                lines.append(f"  Time interval: {self.time_interval_ms / 1000:.1f} s")
            else:
                lines.append(f"  Time interval: {self.time_interval_ms:.1f} ms")

        if self.channel_names and any(self.channel_names):
            lines.append(f"  Channel names: {', '.join(self.channel_names)}")

        if self.scene_names and any(self.scene_names):
            lines.append(
                f"  Scene names: {', '.join(self.scene_names[:3])}{'...' if len(self.scene_names) > 3 else ''}"
            )

        if self.objective_mag:
            lines.append(f"  Objective: {self.objective_mag}x")

        return "\n".join(lines)


def extract_metadata(
    path: str,
    scene: int | None = None,
    *,
    tiff_layout: Any = None,
) -> ImageMetadata:
    """
    Extract metadata from microscopy file.

    Parameters
    ----------
    path : str
        Path to ND2, CZI, OME-TIFF, or TIFF file/directory
    scene : int, optional
        Scene index to query (for multi-scene files)
    tiff_layout : TiffFolderLayout, optional
        Override for folder-of-TIFs inputs (see ``bfs2.io.tiff_folder``).
        When ``None`` and the input is a TIFF folder, the default
        ``TiffFolderLayout(kind="auto")`` is used.

    Returns
    -------
    ImageMetadata
        Extracted metadata

    Examples
    --------
    >>> meta = extract_metadata("data.nd2")
    >>> print(meta)
    Image Metadata:
      File type: nd2
      Dimensions: TCZYX = (100, 2, 50, 1024, 1024)
      Voxel size: 0.160 × 0.160 × 0.500 µm (X×Y×Z)
      Timepoints: 100
      Channels: 2
      Scenes: 4
      Channel names: EGFP, mCherry

    >>> # Use extracted metadata
    >>> from bfs2.config import InputParameters
    >>> params = InputParameters()
    >>> params.voxel_size_xy_um = meta.voxel_size_x_um
    >>> params.voxel_size_z_um = meta.voxel_size_z_um
    """
    # Check if path is a URL (HTTP/HTTPS/S3)
    is_url = is_url_path(path)

    # Use RemoteND2Reader for ALL ND2 files (local and remote) - much faster than BioImage
    if get_file_extension(path) == "nd2":
        return _extract_metadata_remote_nd2(path, scene=scene)

    # TIFF-folder fast path — no bioio required. Check before requiring bioio
    # so TIFF-only deployments work without installing the bioio stack.
    # Directory-shaped registry formats (.sldy bundles, zarr stores) are
    # excluded: they are directories containing no ND2/CZI, so they would
    # otherwise be read as folder-of-TIFFs and fail with an unrelated
    # voxel-sampling error instead of reaching the missing-plugin hint below.
    if not is_url and safe_is_dir(path) and not is_zarr_directory(path) and not is_directory_format(path):
        nd2_files = safe_glob("*.nd2", path)
        czi_files = safe_glob("*.czi", path)
        if not nd2_files and not czi_files:
            return _metadata_from_tiff_folder(path, tiff_layout)
        if czi_files and not nd2_files:
            # Resolve to the first CZI here so the pylibczirw fast path below
            # picks it up instead of the generic BioImage route.
            print(f"Directory contains CZI files. Using first file for metadata: {os.path.basename(czi_files[0])}")
            path = czi_files[0]

    # CZI fast path — pylibczirw (LGPL) rather than the generic BioImage plugin
    # route, which needs the opt-in GPL-3.0 [czi] extra. Same motivation as the
    # ND2 path above: no BioImage open, and no bioio install required.
    # libCZI streams local paths and http(s) URLs, and CZIReader presigns s3://
    # to https for it; other remote schemes (gs://) still fall through to
    # BioImage + bioio-czi.
    if get_file_extension(path) == "czi" and not czi_url_needs_bioio_plugin(path):
        return _extract_metadata_czi(path, scene=scene)

    # For all other files, BioImage is required
    BioImage, bioio_error = _get_bioimage_class()
    if BioImage is None:
        raise ImportError(
            "bioio is unavailable for metadata extraction. "
            "Install/repair with: pip install bioio bioio-nd2 bioio-ome-tiff "
            "(local and http(s) CZI go through pylibczirw and need no bioio plugin). "
            f"Import failure: {bioio_error}"
        ) from bioio_error

    # Formats that need a reader plugin the user has not installed fail here
    # with a bioio "no reader found" that names no remedy. Say which package to
    # install instead. The hint never echoes `path` (presigned URLs carry
    # credentials in their query string).
    plugin_hint = missing_plugin_hint(path)
    if plugin_hint:
        raise ImportError(plugin_hint)

    # Only use Path operations for local files
    if not is_url:
        Path(path)

        # Handle directory - check for zarr first, then ND2/CZI, then fall back to TIFF folder
        if safe_is_dir(path):
            # First check if this is a zarr directory
            if is_zarr_directory(path):
                # Check if this is an OME-Zarr resolution level (e.g., '0/') - if so, use parent
                path = get_zarr_parent_if_resolution_level(path)
                print(f"Zarr directory detected: {os.path.basename(path)}")
                # Path will be passed to BioImage (either original or parent)
            else:
                # Not zarr, scan directory for other supported file types.
                # safe_glob signature is safe_glob(pattern, root_dir): pattern first.
                nd2_files = safe_glob("*.nd2", path)
                czi_files = safe_glob("*.czi", path)

                # If ND2 or CZI files found, extract metadata from first file
                if nd2_files:
                    print(
                        f"Directory contains ND2 files. Using first file for metadata: {os.path.basename(nd2_files[0])}"
                    )
                    path = nd2_files[0]  # Use first ND2 file
                elif czi_files:
                    print(
                        f"Directory contains CZI files. Using first file for metadata: {os.path.basename(czi_files[0])}"
                    )
                    path = czi_files[0]  # Use first CZI file
                # TIFF-folder branch handled above before bioio check.

    # Detect file type
    file_type = detect_file_type(path)

    # Load with BioImage - use appropriate kwargs for remote files (CZI, etc.)
    # Note: Remote ND2 is handled at the top of this function via RemoteND2Reader
    try:
        remote_kwargs = get_bioimage_kwargs(path)
        bio = BioImage(path, **remote_kwargs)
    except Exception as e:
        raise ValueError(f"Could not open file {path}: {e}") from e

    # Select the requested scene BEFORE reading dims/channels. Without this,
    # BioImage always reports scene 0, so multi-scene files (e.g. CZI mosaics)
    # silently returned scene-0 dimensions regardless of the scene= argument
    # (code-review finding I15).
    if scene is not None:
        _apply_scene(bio, scene)

    # Extract physical pixel sizes
    voxel_sizes = _extract_voxel_sizes(bio, file_type, require_z=_z_size(bio) != 1)

    # Extract dimension info
    dims_info = _extract_dimensions(bio, scene)

    # Extract channel names
    local_tiff = Path(path) if not is_url and file_type in ("tiff", "ome_tiff") else None
    channel_names = bioimage_channel_names(bio, dims_info["n_channels"], local_tiff)

    # Extract scene names
    scene_names = _extract_scene_names(bio, dims_info["n_scenes"])

    # Extract microscope info
    microscope_info = _extract_microscope_info(bio, file_type)

    # Time interval — bioio does not surface it for TIFFs, so read the tags
    # directly (OME-XML TimeIncrement / ImageJ finterval). For OME-Zarr,
    # bioio's time_interval is the raw scale with its unit dropped, so read the
    # time axis from the NGFF attributes. Tracking converts this to
    # minutes-per-frame; without it every frame is assumed 1 min apart.
    time_interval_ms: float | None = None
    if local_tiff is not None:
        from bfs2.io.tiff_folder import read_tiff_time_interval_ms

        time_interval_ms = read_tiff_time_interval_ms(local_tiff)
    elif file_type in ("ome_zarr", "zarr"):
        time_interval_ms = ngff_time_interval_ms(getattr(bio.metadata, "attributes", None), bio.current_scene_index)

    return ImageMetadata(
        voxel_size_x_um=voxel_sizes["x"],
        voxel_size_y_um=voxel_sizes["y"],
        voxel_size_z_um=voxel_sizes["z"],
        shape=dims_info["shape"],
        dims=dims_info["dims"],
        n_timepoints=dims_info["n_timepoints"],
        n_channels=dims_info["n_channels"],
        n_scenes=dims_info["n_scenes"],
        channel_names=channel_names,
        scene_names=scene_names,
        time_interval_ms=time_interval_ms,
        objective_na=microscope_info.get("na"),
        objective_mag=microscope_info.get("mag"),
        file_type=file_type,
    )


def _apply_scene(bio: BioImage, scene: int) -> None:
    """Select ``scene`` on a BioImage so later reads reflect it.

    BioImage exposes the active scene via ``set_scene``; without calling it the
    reader stays on scene 0 and every dimension/channel query returns scene-0
    values regardless of the requested scene (code-review finding I15).

    The index is validated against ``bio.scenes`` when that list is available so
    an out-of-range request fails loudly instead of silently reading scene 0.
    """
    if not hasattr(bio, "set_scene"):
        raise ValueError(
            f"Requested scene {scene}, but this BioImage reader does not support "
            "scene selection (no set_scene); reading it would silently return scene 0."
        )

    try:
        n_scenes = len(bio.scenes) if getattr(bio, "scenes", None) else None
    except (TypeError, ValueError, StopIteration):
        n_scenes = None

    if n_scenes is not None and not (0 <= scene < n_scenes):
        raise ValueError(
            f"Requested scene {scene} is out of range for this file "
            f"(found {n_scenes} scene(s): valid indices 0-{n_scenes - 1})."
        )

    try:
        bio.set_scene(scene)
    except Exception as exc:
        raise ValueError(f"Could not select scene {scene}: {exc}") from exc


def _extract_metadata_remote_nd2(url: str, scene: int | None = None) -> ImageMetadata:
    """
    Extract metadata from a remote ND2 file using RemoteND2Reader.

    This bypasses BioImage/bioio-nd2 which requires mmap (local file only).
    Uses HTTP byte-range requests to read only metadata chunks.

    The RemoteND2Reader parses multiple metadata sources to accurately
    determine T, Z, and scene counts:
    - JobrunFrameLoopInfoZJSON for timepoints
    - CustomData|X/Y/Z! position arrays for Z-slices and scenes
    - ImageMetadataLV! as fallback

    Parameters
    ----------
    url : str
        HTTP/HTTPS/S3 URL to the ND2 file

    Returns
    -------
    ImageMetadata
        Extracted metadata from the remote ND2 file
    """
    from bfs2.io.remote_file_utils import RemoteND2Reader

    try:
        # Use RemoteND2Reader for accurate dimension parsing
        # It analyzes position arrays and loop info for T/Z/scene counts
        with RemoteND2Reader(url) as reader:
            # Ensure all dimension values are native Python ints (not np.int64)
            width = int(reader.width)
            height = int(reader.height)
            num_z = int(reader.num_z)
            num_channels = int(reader.num_channels)
            num_timepoints = int(reader.num_timepoints)
            num_scenes = int(reader.num_scenes)
            channel_names = reader.channels if reader.channels else [f"Channel_{i}" for i in range(num_channels)]

            # Validate the requested scene up front so scene= is no longer
            # silently ignored for ND2 (code-review finding I15). ND2 frame
            # dimensions are scene-invariant, but the scene's name/position must
            # reflect the selection rather than always reporting scene 0.
            if scene is not None and not (0 <= scene < num_scenes):
                raise ValueError(
                    f"Requested scene {scene} is out of range for this ND2 file "
                    f"(found {num_scenes} scene(s): valid indices 0-{num_scenes - 1})."
                )

            # Get scene names and positions (with XY coordinates)
            # These come from _parse_position_arrays() which uses actual frame data
            scene_names = reader.scene_names if reader.scene_names else [f"Scene_{i}" for i in range(num_scenes)]
            scene_positions = reader.scene_positions if reader.scene_positions else None

            # Get estimated well IDs from XY positions
            estimated_well_ids = reader.estimated_well_ids if reader.estimated_well_ids else None

            # When a specific scene is requested, surface that scene's
            # name/position/well first so downstream consumers reflect the
            # selection instead of defaulting to scene 0 (I15).
            if scene is not None:
                if scene_names and scene < len(scene_names):
                    scene_names = [scene_names[scene]]
                if scene_positions and scene < len(scene_positions):
                    scene_positions = [scene_positions[scene]]
                if estimated_well_ids and scene < len(estimated_well_ids):
                    estimated_well_ids = [estimated_well_ids[scene]]

            # Get time interval between timepoints
            time_interval_ms = reader.time_interval_ms

            # Voxel sizes are parsed by RemoteND2Reader itself (no second file open).
            voxel_x = reader.voxel_size_x_um
            voxel_y = reader.voxel_size_y_um
            voxel_z = reader.voxel_size_z_um

        # Fail loudly when voxel sizes are absent rather than silently defaulting
        # to 1.0 µm, which corrupts Cellpose anisotropy and tracking z_scale while
        # making the pipeline appear to succeed. Callers must supply explicit
        # voxel_xy_um / voxel_z_um overrides in that case.
        # A single plane has no Z spacing to measure, so only a z-stack must carry
        # one (the CZI path follows the same rule). Z is then reported as unknown,
        # never defaulted: a stored 1.0 would reach later 3-D files in the project.
        required = (("X", voxel_x), ("Y", voxel_y), ("Z", voxel_z)) if num_z > 1 else (("X", voxel_x), ("Y", voxel_y))
        missing = [axis for axis, val in required if not val]
        if missing:
            raise ValueError(
                f"The remote ND2 file is missing physical voxel size for axes: {', '.join(missing)}. "
                "Set voxel_xy_um and voxel_z_um in processing_parameters.csv "
                "(or on the GUI Load Data page) to provide them explicitly."
            )

        # Build shape tuple (TCZYX order) - use native Python ints
        shape = (num_timepoints, num_channels, num_z, height, width)

        return ImageMetadata(
            voxel_size_x_um=voxel_x,
            voxel_size_y_um=voxel_y,
            voxel_size_z_um=voxel_z or None,
            shape=shape,
            dims="TCZYX",
            n_timepoints=num_timepoints,
            n_channels=num_channels,
            n_scenes=num_scenes,
            channel_names=channel_names,
            scene_names=scene_names,
            scene_positions=scene_positions,
            estimated_well_ids=estimated_well_ids,
            time_interval_ms=time_interval_ms,
            objective_na=None,
            objective_mag=None,
            file_type="nd2",
        )

    except Exception as e:
        raise ValueError(f"Could not read remote ND2 metadata from {url}: {e}") from e


def _extract_metadata_czi(path: str, scene: int | None = None) -> ImageMetadata:
    """
    Extract metadata from a CZI file using CZIReader (pylibczirw).

    This bypasses BioImage/bioio-czi, which is GPL-3.0 and therefore lives
    behind the opt-in ``[czi]`` extra. Everything ``ImageMetadata`` needs is
    already available from the pylibczirw reader plus the CZI XML block:
    dimensions and voxel sizes from :class:`~bfs2.io.czi_reader.CZIReader`,
    channel names from
    :func:`~bfs2.io.czi_channel_metadata.parse_czi_xml_metadata`, and scene
    names from :func:`~bfs2.io.czi_channel_metadata.parse_czi_scene_names`.

    ``objective_na`` / ``objective_mag`` are ``None``, matching every other
    format: :func:`_extract_microscope_info` is a stub that has never populated
    them. The CZI XML does carry an objective, but only as a formatted string
    (``"Plan-Apo 40x/1.3 Oil"``), so surfacing the numbers would mean a new
    parser for a field nothing reads today.

    Parameters
    ----------
    path : str
        Local path, http(s) URL or ``s3://`` URL to the CZI file.
    scene : int, optional
        Scene to report. Frame dimensions come from this scene's bounding box,
        and only its name is returned.

    Returns
    -------
    ImageMetadata
        Extracted metadata from the CZI file.
    """
    from bfs2.io.czi_channel_metadata import parse_czi_scene_names, parse_czi_xml_metadata
    from bfs2.io.czi_reader import CZIReader

    try:
        with CZIReader(path) as reader:
            num_channels = int(reader.num_channels)
            num_timepoints = int(reader.num_timepoints)
            num_z = int(reader.num_z)
            num_scenes = int(reader.num_scenes)
            scene_indices = list(reader.scene_indices)

            # Validate up front so scene= is not silently ignored (I15).
            if scene is not None and not (0 <= scene < num_scenes):
                raise ValueError(
                    f"Requested scene {scene} is out of range for this CZI file "
                    f"(found {num_scenes} scene(s): valid indices 0-{num_scenes - 1})."
                )

            height, width = reader.scene_shape(scene or 0)
            voxel_x = reader.pixel_size_xy
            voxel_y = reader.pixel_size_y
            voxel_z = reader.pixel_size_z
            xml_str = reader.get_xml_metadata()
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Could not read CZI metadata from {path}: {e}") from e

    # Fail loudly when voxel sizes are absent rather than silently defaulting to
    # 1.0 µm, which corrupts Cellpose anisotropy and tracking z_scale while
    # making the pipeline appear to succeed. Matches the ND2 and BioImage paths.
    # A single-plane file (a 2-D overview has no Z dimension at all) has no Z
    # step to record, so its Z spacing is reported as unknown (None) rather than
    # refused or invented; any stage that needs it still fails loudly through
    # resolve_voxel_sampling unless voxel_z_um is set explicitly.
    required = (("X", voxel_x), ("Y", voxel_y), ("Z", voxel_z)) if num_z > 1 else (("X", voxel_x), ("Y", voxel_y))
    missing = [axis for axis, val in required if not val]
    if missing:
        raise ValueError(
            f"The CZI file is missing physical voxel size for axes: {', '.join(missing)}. "
            "Set voxel_xy_um and voxel_z_um in processing_parameters.csv "
            "(or on the GUI Load Data page) to provide them explicitly."
        )

    acq = parse_czi_xml_metadata(xml_str)
    channel_names = [ch.label for ch in acq.channels][:num_channels]
    if len(channel_names) < num_channels:
        channel_names = [f"Channel_{i}" for i in range(num_channels)]

    scene_names = parse_czi_scene_names(xml_str, scene_indices)
    if scene is not None:
        scene_names = [scene_names[scene]]

    return ImageMetadata(
        voxel_size_x_um=voxel_x,
        voxel_size_y_um=voxel_y,
        voxel_size_z_um=voxel_z or None,
        shape=(num_timepoints, num_channels, num_z, height, width),
        dims="TCZYX",
        n_timepoints=num_timepoints,
        n_channels=num_channels,
        n_scenes=num_scenes,
        channel_names=channel_names,
        scene_names=scene_names,
        objective_na=None,
        objective_mag=None,
        file_type="czi",
    )


def _z_size(bio: BioImage) -> int | None:
    """Z planes in the selected scene, or None when that cannot be read.

    None keeps the Z-spacing requirement: an unreadable dimension must not be
    the thing that relaxes a sampling check.
    """
    try:
        return int(bio.dims.Z)
    except Exception:  # noqa: BLE001 - any reader failure means "unknown", handled strictly
        return None


def _extract_voxel_sizes(bio: BioImage, file_type: str, *, require_z: bool = True) -> dict[str, float | None]:
    """
    Extract physical pixel sizes in micrometers.

    Returns
    -------
    dict
        {'x': float, 'y': float, 'z': float} in micrometers.

    Raises
    ------
    ValueError
        When the file does not embed physical pixel sizes, or when any axis
        reports an out-of-range value. Silent defaults were removed
        deliberately: incorrect sampling corrupts Cellpose anisotropy and
        tracking z_scale while making the pipeline appear to succeed.
    """
    try:
        # BioImage provides physical_pixel_sizes (NamedTuple with X, Y, Z) in micrometers
        pps = bio.physical_pixel_sizes
    except Exception as exc:
        raise ValueError(
            f"Could not read physical pixel sizes from the {file_type} file: {exc}\n"
            "Pixel size is required for downstream segmentation and tracking. "
            "Set voxel_xy_um and voxel_z_um in processing_parameters.csv (or on "
            "the GUI Load Data page) to proceed."
        ) from exc

    if pps is None:
        raise ValueError(
            f"The {file_type} file does not embed physical pixel sizes. "
            "Set voxel_xy_um and voxel_z_um in processing_parameters.csv "
            "(or on the GUI Load Data page) to proceed."
        )

    # A single plane has no Z spacing to measure (require_z=False): Z is then
    # optional and reported as unknown rather than defaulted, as for CZI and ND2.
    required = (("X", pps.X), ("Y", pps.Y), ("Z", pps.Z)) if require_z else (("X", pps.X), ("Y", pps.Y))
    missing = [axis for axis, val in required if val is None]
    if missing:
        raise ValueError(
            f"The {file_type} file is missing physical pixel size for axes: {', '.join(missing)}. "
            "Provide voxel_xy_um and voxel_z_um in processing_parameters.csv "
            "to override the missing values."
        )

    x = float(pps.X)
    y = float(pps.Y)
    z = float(pps.Z) if pps.Z is not None else None
    if not require_z and z is not None and not (0.01 < z < 100):
        z = None  # a single plane's Z value measures nothing; do not refuse the file over it

    # Sanity check (0.01 to 100 µm is reasonable for microscopy)
    for axis, value in (("X", x), ("Y", y)) + ((("Z", z),) if z is not None else ()):
        if not (0.01 < value < 100):
            raise ValueError(
                f"The {file_type} file reports an out-of-range {axis} pixel size: "
                f"{value} µm. Expected 0.01 < value < 100. Override with explicit "
                f"voxel_xy_um / voxel_z_um in processing_parameters.csv if this is "
                "a calibration error in the source file."
            )

    return {"x": x, "y": y, "z": z}


def _extract_dimensions(bio: BioImage, scene: int | None) -> dict[str, Any]:
    """
    Extract dimension information.

    Returns
    -------
    dict
        Shape, dims, n_timepoints, n_channels, n_scenes
    """
    try:
        # Use dask_data for lazy loading - avoids loading entire ND2 into memory
        data = bio.dask_data

        # Get dimension info
        if hasattr(data, "dims"):
            dims = str(data.dims)
            shape = tuple(int(data.sizes[d]) for d in data.dims)

            n_timepoints = int(data.sizes.get("T", 1))
            n_channels = int(data.sizes.get("C", 1))

            # Scene handling
            if "S" in data.dims:
                n_scenes = int(data.sizes["S"])
            else:
                # Check OME metadata for scenes
                try:
                    if hasattr(bio, "scenes") and bio.scenes:
                        # Force evaluation with explicit iteration for UNC path compatibility (Python 3.13)
                        # bio.scenes can be a lazy/proxy object on UNC paths
                        scenes_list = [str(s) for s in bio.scenes]
                        n_scenes = len(scenes_list)
                    else:
                        n_scenes = 1
                except (TypeError, ValueError, StopIteration) as e:
                    print(f"Warning: Could not iterate bio.scenes (UNC path issue?): {e}")
                    n_scenes = 1

        else:
            # NumPy array - assume standard order
            shape = data.shape
            dims = "TCZYX"  # Assume standard order

            # Try to infer
            if len(shape) == 5:
                n_timepoints = shape[0]
                n_channels = shape[1]
            elif len(shape) == 4:
                n_timepoints = shape[0]
                n_channels = 1
            elif len(shape) == 3:
                n_timepoints = 1
                n_channels = 1
            else:
                n_timepoints = 1
                n_channels = 1

            n_scenes = 1

        return {
            "shape": shape,
            "dims": dims,
            "n_timepoints": n_timepoints,
            "n_channels": n_channels,
            "n_scenes": n_scenes,
        }

    except Exception as e:
        # Returning a dummy (1,1,1,512,512) shape silently corrupts every
        # downstream stage (channel/scene counts, crop bounds, memory budgets)
        # while making extraction appear to succeed. Fail loudly instead.
        raise ValueError(
            f"Could not extract image dimensions: {e}. The file dimensions are required for downstream processing."
        ) from e


def _is_placeholder_channel_name(name: object) -> bool:
    """True for the generic names readers emit when a file names no channels.

    Requires the literal "Channel" token — a bare number is NOT a placeholder,
    because wavelength names like "488"/"640" are real and drive black-reference
    channel matching. Covers bioio's generated OME identifiers, which are
    "Channel:<image_index>:<channel_index>" (e.g. "Channel:0:0"), as well as the
    plain "Channel_0" / "Channel 0" forms.
    """
    text = str(name).strip()
    return not text or bool(re.fullmatch(r"Channel[_ :]?\d*(?::\d+)*", text, re.IGNORECASE))


def bioimage_channel_names(bio: BioImage, n_channels: int, local_tiff: Path | None = None) -> list[str]:
    """A file's channel names as every BFS2 metadata path reports them.

    bioio's generated identifiers ("Channel:0:0") become ``Channel_N``, and for a local TIFF
    (``local_tiff``) the real names that OME-XML or an ImageJ Info block may carry replace the
    placeholders: bioio's TIFF readers only surface placeholders. The Load Data page read
    ``bio.channel_names`` raw while the assistant read this, so the saved name flipped between
    ``Channel:0:0`` and ``Channel_0`` with every change of input.
    """
    names = _extract_channel_names(bio, n_channels)
    if local_tiff is not None and all(_is_placeholder_channel_name(name) for name in names):
        from bfs2.io.tiff_folder import read_tiff_channel_names

        embedded = read_tiff_channel_names(local_tiff, n_channels)
        if embedded:
            names = embedded
    return names


def _extract_channel_names(bio: BioImage, n_channels: int) -> list[str]:
    """Extract channel names if available.

    Diagnostic output goes through ``logger.debug`` rather than ``print`` so
    every metadata extraction doesn't spam stdout (code-review finding I31).
    """
    try:
        logger.debug("_extract_channel_names: Extracting channel names for %d channels", n_channels)
        logger.debug(
            "_extract_channel_names: bio.channel_names = %s",
            bio.channel_names if hasattr(bio, "channel_names") else "ATTRIBUTE MISSING",
        )

        logger.debug("_extract_channel_names: About to check OME metadata...")
        # Try to get from OME metadata
        # Wrap in try-except because some readers raise NotImplementedError for ome_metadata
        try:
            if hasattr(bio, "ome_metadata") and bio.ome_metadata:
                # OME-XML parsing intentionally skipped; rely on the BioImage attrs below.
                logger.debug("_extract_channel_names: OME metadata exists but not parsing it")
        except (NotImplementedError, AttributeError) as e:
            logger.debug("_extract_channel_names: OME metadata not available (%s), skipping", type(e).__name__)
        logger.debug("_extract_channel_names: Passed OME metadata check")

        # Try BioImage channel_names attribute
        logger.debug(
            "_extract_channel_names: Checking if hasattr(bio, 'channel_names'): %s", hasattr(bio, "channel_names")
        )
        if hasattr(bio, "channel_names"):
            logger.debug("_extract_channel_names: bio.channel_names is truthy: %s", bool(bio.channel_names))
            if bio.channel_names:
                logger.debug("_extract_channel_names: Type of bio.channel_names: %s", type(bio.channel_names))

                # Handle dict-like structures (with numeric keys mapping to channel names)
                if isinstance(bio.channel_names, dict):
                    # Sort by numeric keys and extract values
                    logger.debug("_extract_channel_names: bio.channel_names is a dict")
                    result = [bio.channel_names[k] for k in sorted(bio.channel_names.keys())]
                    logger.debug("_extract_channel_names: SUCCESS - Extracted from dict: %s", result)
                    return result

                # Try treating as dict-like even if not strictly a dict
                try:
                    # Check if it has keys() method (dict-like)
                    if hasattr(bio.channel_names, "keys"):
                        keys = list(bio.channel_names.keys())
                        logger.debug("_extract_channel_names: Has keys() method, keys: %s", keys)
                        # If keys are numeric, sort and extract values
                        if keys and all(
                            isinstance(k, (int, float)) or (isinstance(k, str) and k.isdigit()) for k in keys
                        ):
                            sorted_keys = sorted(keys, key=lambda x: int(x) if isinstance(x, str) else x)
                            result = [bio.channel_names[k] for k in sorted_keys]
                            logger.debug("_extract_channel_names: SUCCESS - Extracted using keys: %s", result)
                            return result
                        # If keys are already channel names, return them
                        elif keys and isinstance(keys[0], str) and not keys[0].isdigit():
                            result = list(keys)
                            logger.debug("_extract_channel_names: SUCCESS - Using keys as names: %s", result)
                            return result
                except (AttributeError, TypeError, KeyError) as e:
                    logger.debug("_extract_channel_names: Dict-like access failed: %s", e)

                # Try standard list conversion
                logger.debug("_extract_channel_names: Converting bio.channel_names to list...")
                result = list(bio.channel_names)
                logger.debug("_extract_channel_names: Result after list(): %s", result)

                # Check if result contains actual names or generic placeholders
                if result and not all("Channel:" in str(ch) for ch in result):
                    logger.debug("_extract_channel_names: SUCCESS - Using bio.channel_names: %s", result)
                    return result
                else:
                    logger.debug("_extract_channel_names: Result contains generic names, trying other methods...")
            else:
                logger.debug("_extract_channel_names: bio.channel_names exists but is falsy (empty or None)")

        # Try from xarray data (use dask_data for lazy loading)
        logger.debug("_extract_channel_names: bio.channel_names not available, trying xarray coords...")
        data = bio.dask_data
        if hasattr(data, "coords") and "C" in data.coords:
            coords = data.coords["C"]
            if hasattr(coords, "values"):
                names = [str(v) for v in coords.values]
                if names and names[0] != "0":  # Not just indices
                    logger.debug("_extract_channel_names: SUCCESS - Using xarray coords: %s", names)
                    return names
                else:
                    logger.debug("_extract_channel_names: xarray coords are just indices, skipping")
        else:
            logger.debug("_extract_channel_names: No xarray coords available")

        # Fallback: generate generic placeholder names (will be filtered by downstream code)
        fallback = [f"Channel_{i}" for i in range(n_channels)]
        logger.debug("_extract_channel_names: Generating generic placeholder names: %s", fallback)
        return fallback

    except Exception as e:
        fallback = [f"Channel_{i}" for i in range(n_channels)]
        logger.warning(
            "_extract_channel_names: %s occurred: %s — falling back to generic placeholder names %s",
            type(e).__name__,
            e,
            fallback,
            exc_info=True,
        )
        return fallback


def _extract_scene_names(bio: BioImage, n_scenes: int) -> list[str]:
    """Extract scene/position names if available."""
    try:
        # Try BioImage scenes attribute
        if hasattr(bio, "scenes") and bio.scenes:
            # Force evaluation with explicit iteration for UNC path compatibility (Python 3.13)
            # bio.scenes can be a lazy/proxy object on UNC paths that doesn't support list()
            try:
                return [str(s) for s in bio.scenes]
            except (TypeError, ValueError, StopIteration) as e:
                print(f"Warning: Could not iterate bio.scenes (UNC path issue?): {e}")
                # Fallback to generic names
                if n_scenes > 1:
                    return [f"Scene_{i}" for i in range(n_scenes)]
                else:
                    return ["Scene_0"]

        # Fallback: generate generic names
        if n_scenes > 1:
            return [f"Scene_{i}" for i in range(n_scenes)]
        else:
            return ["Scene_0"]

    except Exception as e:
        print(f"Warning: Could not extract scene names: {e}")
        return [f"Scene_{i}" for i in range(n_scenes)]


def _extract_microscope_info(bio: BioImage, file_type: str) -> dict[str, float | None]:
    """
    Extract microscope metadata (objective, NA, etc.).

    Returns
    -------
    dict
        {'na': Optional[float], 'mag': Optional[float]}
    """
    info: dict[str, float | None] = {"na": None, "mag": None}

    # NA/magnification extraction per format is not implemented; callers
    # currently only need this stub so the metadata struct stays populated.
    try:
        if file_type == "nd2":
            if hasattr(bio, "metadata") and bio.metadata:
                pass
        elif file_type == "czi":
            pass
        elif file_type in ["ome_tiff", "tiff"]:
            if hasattr(bio, "ome_metadata") and bio.ome_metadata:
                pass
    except Exception as e:
        print(f"Debug: Could not extract microscope info: {e}")

    return info


def _metadata_from_tiff_folder(path: str, tiff_layout: Any = None) -> ImageMetadata:
    """Extract metadata for a folder of TIFFs.

    Delegates to :func:`bfs2.io.tiff_folder.tiff_folder_to_image_metadata`,
    which parses filenames into S/T/C/Z indices, reads OME-XML / ImageJ /
    baseline TIFF resolution tags for voxel sizes, and handles both
    ``subdir_per_scene`` and ``flat_multi_scene`` acquisition layouts.

    Raises a :class:`ValueError` when voxel sampling cannot be determined.
    Silent default voxel sizes were removed deliberately: they corrupted
    Cellpose anisotropy and tracking z_scale while making the pipeline
    appear to succeed.
    """
    from bfs2.io.tiff_folder import TiffFolderLayout, tiff_folder_to_image_metadata

    if tiff_layout is None:
        tiff_layout = TiffFolderLayout()  # kind="auto", default regex, no voxel overrides

    try:
        return tiff_folder_to_image_metadata(Path(path), tiff_layout)
    except Exception as exc:
        raise ValueError(
            f"Could not determine voxel sampling for TIFF folder {path}: {exc}\n"
            "Pixel size is required for downstream segmentation and tracking. Provide one of:\n"
            "  - Embed PhysicalSizeX/Y/Z in OME-XML in the source TIFFs\n"
            "  - Set voxel_xy_um and voxel_z_um in processing_parameters.csv\n"
            "  - Use the GUI Load Data page to enter values explicitly\n"
            "  - Pass --voxel-xy-um and --voxel-z-um on the CLI"
        ) from exc


def auto_populate_config_from_file(config, file_path: str, scene: int | None = None):
    """
    Automatically populate configuration from file metadata.

    Parameters
    ----------
    config : BFS2Configuration or InputParameters
        Configuration object to populate
    file_path : str
        Path to microscopy file
    scene : int, optional
        Scene index for multi-scene files

    Examples
    --------
    >>> from bfs2.config import BFS2Configuration
    >>> config = BFS2Configuration()
    >>> auto_populate_config_from_file(config, "data.nd2", scene=0)
    >>> print(f"Voxel sizes: {config.input.voxel_size_xy_um} × {config.input.voxel_size_z_um} µm")
    """
    # Extract metadata
    meta = extract_metadata(file_path, scene)

    # Print summary
    print("\n" + "=" * 60)
    print("AUTO-DETECTED METADATA")
    print("=" * 60)
    print(meta)
    print("=" * 60 + "\n")

    # Populate config
    # Handle both BFS2Configuration and InputParameters
    if hasattr(config, "input"):
        # Full BFS2Configuration
        params = config.input
    else:
        # InputParameters directly
        params = config

    # Set voxel sizes
    params.voxel_size_xy_um = meta.voxel_size_x_um
    params.voxel_size_z_um = meta.voxel_size_z_um

    # Set input info
    params.input_path = file_path
    params.input_type = meta.file_type

    # Set scene if specified
    if scene is not None:
        params.scene = scene

    # Set available channels
    if meta.n_channels > 1:
        params.channels = list(range(meta.n_channels))

    # Set channel names if available
    if meta.channel_names and any(name != f"Channel_{i}" for i, name in enumerate(meta.channel_names)):
        params.channel_names = meta.channel_names

    print("Configuration auto-populated with detected metadata")
    print(f"  Voxel XY: {params.voxel_size_xy_um} µm")
    print(f"  Voxel Z:  {params.voxel_size_z_um} µm")
    print(f"  Channels: {params.channels}")
    if params.channel_names:
        print(f"  Channel names: {params.channel_names}")
