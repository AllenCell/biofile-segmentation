"""
Load Data Page for BFS2 Streamlit UI.

Handles file/directory selection, CSV batch processing, metadata display,
image preview with preloading, and crop settings.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from bfs2.io.metadata_extractor import get_zarr_parent_if_resolution_level, is_zarr_directory
from bfs2.utils.path_utils import is_url_path, safe_is_dir, safe_path_exists

from ..params import (
    get_cached_params_csv_path,
    get_param,
    get_params,
    set_param,
    update_params_in_csv,
)
from ..state import add_completed_stage, get_state, init_widget_state_from_params, set_state


def _on_input_mode_change():
    """Callback when input_mode radio changes - persists to params CSV."""
    input_mode = st.session_state.get("input_mode", "Single Path")
    set_param("input_mode", input_mode)


# Check for optional imports
try:
    from bioio import BioImage

    BIOIO_AVAILABLE = True
except ImportError:
    BIOIO_AVAILABLE = False

try:
    from PIL import Image

    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

# Check for CuPy availability for GPU max projection
try:
    import cupy as cp

    HAS_CUPY = True
except ImportError:
    cp = None
    HAS_CUPY = False


def sync_metadata_to_params() -> None:
    """Re-sync channel metadata from bio_metadata to params.

    This ensures channel names and voxel sizes from the current file's
    metadata are saved to processing_parameters.csv, overwriting any
    stale values from previously loaded files.
    """
    meta = get_state("bio_metadata")
    if not meta:
        return

    channels = meta.get("channels", [])
    num_channels = meta.get("num_channels", len(channels))

    if num_channels > 0:
        set_param("channel_count", str(num_channels))
        # Build channel name map for BR matching (C0 -> "488", C1 -> "640", etc.)
        channel_name_map = {}
        for i, ch_name in enumerate(channels):
            set_param(f"ch{i}_name", ch_name)
            channel_name_map[f"C{i}"] = ch_name
        # Store channel name map as JSON for BR batch processing
        set_param("channel_name_map", json.dumps(channel_name_map))
        # Clear extra channel names beyond current file's count
        for i in range(num_channels, 4):
            set_param(f"ch{i}_name", "")

    # Sync num_timepoints so features page has current value
    if "num_timepoints" in meta:
        set_param("num_timepoints", str(meta["num_timepoints"]))

    # Also sync voxel sizes
    if "voxel_size_x_um" in meta:
        set_param("voxel_xy_um", str(meta["voxel_size_x_um"]))
    if "voxel_size_z_um" in meta:
        set_param("voxel_z_um", str(meta["voxel_size_z_um"]))
    if "anisotropy_ratio" in meta:
        set_param("anisotropy_ratio", str(meta["anisotropy_ratio"]))


def gpu_max_projection(volume: np.ndarray) -> np.ndarray:
    """
    Compute max projection along Z axis using GPU if available.

    Parameters
    ----------
    volume : np.ndarray
        3D array (Z, Y, X)

    Returns
    -------
    np.ndarray
        2D max projection (Y, X)
    """
    if HAS_CUPY and cp is not None:
        t_start = time.perf_counter()
        vol_gpu = cp.asarray(volume)
        max_proj_gpu = vol_gpu.max(axis=0)
        result = cp.asnumpy(max_proj_gpu)
        # Free GPU memory
        del vol_gpu, max_proj_gpu
        cp.get_default_memory_pool().free_all_blocks()
        t_elapsed = (time.perf_counter() - t_start) * 1000
        print(f"[GPU] Max projection computed in {t_elapsed:.1f}ms")
        return result
    else:
        print("[GPU] CuPy not available, falling back to CPU")
        return volume.max(axis=0)


@st.cache_resource(ttl=600, show_spinner=False)
def get_cached_bioimage(file_path: str, scene: int = 0):
    """Get cached BioImage reader."""
    if not BIOIO_AVAILABLE:
        return None
    try:
        reader = BioImage(file_path)
        if scene > 0:
            reader.set_scene(scene)
        return reader
    except Exception as e:
        print(f"Failed to load BioImage: {e}")
        return None


@st.cache_data(ttl=600, show_spinner=False)
def get_cached_metadata(
    file_path: str,
    nd2_reader_mode: str = "nd2_direct",  # Cache key includes reader mode for proper invalidation
) -> dict | None:
    """Get cached metadata from a bioimage file.

    For ND2 files with nd2_direct mode, uses RemoteND2Reader via extract_metadata()
    for accurate timepoint/scene parsing. For other cases, uses BioImage.

    Args:
        file_path: Path to the file
        nd2_reader_mode: ND2 reader mode ("nd2_direct" or "bioio") for cache key

    Note: Cache is cleared via clear_file_caches() when switching files.
    """
    from bfs2.io.remote_file_utils import get_file_extension

    # Use ND2Reader for ALL ND2 files (much faster than BioImage)
    if get_file_extension(file_path) == "nd2":
        try:
            from bfs2.io.metadata_extractor import extract_metadata
            from bfs2.io.remote_file_utils import RemoteND2Reader

            img_meta = extract_metadata(file_path)
            # Convert ImageMetadata to dict format expected by UI
            # scene_names is needed by render_crop_settings for scene selector
            # scene_names comes from _parse_position_arrays() which uses actual frame data
            scene_names_list = (
                img_meta.scene_names if img_meta.scene_names else [f"Scene {i}" for i in range(img_meta.n_scenes)]
            )
            num_scenes_actual = len(scene_names_list)
            meta = {
                "dims": img_meta.dims,
                "shape": list(img_meta.shape),
                "num_scenes": num_scenes_actual,
                "scenes": scene_names_list,
                "scene_names": scene_names_list,  # Also store as scene_names for crop settings
                "scene_positions": img_meta.scene_positions,  # XY positions in um
                "estimated_well_ids": img_meta.estimated_well_ids,  # Estimated well IDs
                "num_timepoints": img_meta.n_timepoints,
                "num_channels": img_meta.n_channels,
                "num_z": img_meta.shape[2] if len(img_meta.shape) > 2 else 1,  # Z from shape
                "channels": img_meta.channel_names,
                "voxel_size_x_um": img_meta.voxel_size_x_um,
                "voxel_size_y_um": img_meta.voxel_size_y_um,
                "voxel_size_z_um": img_meta.voxel_size_z_um,
                "time_interval_ms": img_meta.time_interval_ms,  # Time interval between TPs
            }
            if img_meta.voxel_size_x_um and img_meta.voxel_size_z_um:
                meta["anisotropy_ratio"] = img_meta.voxel_size_z_um / img_meta.voxel_size_x_um

            # Get channel_stats from RemoteND2Reader (includes mode, P99, P99.9)
            try:
                with RemoteND2Reader(file_path) as reader:
                    if hasattr(reader, "channel_stats") and reader.channel_stats:
                        meta["channel_stats"] = reader.channel_stats
            except Exception as e:
                print(f"Could not get channel_stats: {e}")

            return meta
        except Exception as e:
            print(f"Could not read metadata: {e}")
            return None

    # For local files and non-ND2 remote files, use BioImage
    if not BIOIO_AVAILABLE:
        return None
    try:
        from bfs2.io.remote_file_utils import get_bioimage_kwargs

        remote_kwargs = get_bioimage_kwargs(file_path)
        reader = BioImage(file_path, **remote_kwargs)
        num_scenes = len(reader.scenes) if hasattr(reader, "scenes") else 1
        scene_list = list(reader.scenes) if hasattr(reader, "scenes") else []
        meta = {
            "dims": str(reader.dims),
            "shape": list(reader.shape),
            "num_scenes": num_scenes,
            "scenes": scene_list,
            "scene_names": scene_list if scene_list else [f"Scene {i}" for i in range(num_scenes)],
            "num_timepoints": reader.dims.T if hasattr(reader.dims, "T") else 1,
            "num_channels": reader.dims.C if hasattr(reader.dims, "C") else 1,
            "num_z": reader.dims.Z if hasattr(reader.dims, "Z") else 1,
            "channels": list(reader.channel_names) if hasattr(reader, "channel_names") else [],
        }
        if hasattr(reader, "physical_pixel_sizes"):
            pps = reader.physical_pixel_sizes
            if pps.X:
                meta["voxel_size_x_um"] = pps.X
            if pps.Y:
                meta["voxel_size_y_um"] = pps.Y
            if pps.Z:
                meta["voxel_size_z_um"] = pps.Z
            if pps.X and pps.Z:
                meta["anisotropy_ratio"] = pps.Z / pps.X
        return meta
    except Exception as e:
        print(f"Could not read metadata: {e}")
        return None


@st.cache_data(ttl=600, show_spinner=False)
def get_cached_zstack_for_crop(file_path: str, timepoint: int, channel: int, scene: int = 0) -> np.ndarray | None:
    """Get cached Z-stack for crop calculation.

    Handles both local files (via BioImage) and remote ND2 files (via RemoteND2Reader).

    Args:
        file_path: Path to the file (local or URL)
        timepoint: Timepoint index
        channel: Channel index
        scene: Scene index

    Returns:
        3D numpy array (Z, Y, X) or None on error

    Note: Cache is cleared via clear_file_caches() when switching files.
    """
    from bfs2.io.remote_file_utils import get_file_extension

    print(f"[CROP] Requesting Z-stack: T={timepoint}, C={channel}, S={scene}")

    # Use ND2Reader for all ND2 files (much faster than BioImage)
    if get_file_extension(file_path) == "nd2":
        try:
            from bfs2.io.remote_file_utils import RemoteND2Reader

            reader_type = "remote" if is_url_path(file_path) else "local"
            print(f"[CROP] Using ND2Reader ({reader_type}) for: {file_path[:80]}...")
            with RemoteND2Reader(file_path) as reader:
                print(f"[CROP] File has {reader.num_timepoints}T x {reader.num_channels}C x {reader.num_z}Z")
                vol = reader.read_zstack(t=timepoint, c=channel, s=scene)
                print(f"[CROP] Received volume shape: {vol.shape}, dtype: {vol.dtype}")
                return vol
        except Exception as e:
            print(f"Failed to get Z-stack for crop (ND2Reader): {e}")
            import traceback

            traceback.print_exc()
            return None

    # For non-ND2 files or when bioio mode is selected, use BioImage
    try:
        bio = get_cached_bioimage(file_path, scene)
        if bio is None:
            return None
        lazy_vol = bio.get_image_dask_data("ZYX", T=timepoint, C=channel)
        return lazy_vol.compute()
    except Exception as e:
        print(f"Failed to get Z-stack for crop: {e}")
        return None


@st.cache_data(ttl=600, show_spinner=False)
def _get_cached_br_channel_map(br_path: str) -> dict[str, np.ndarray]:
    """Load BR file and return per-channel median projections, cached by path.

    Always loads all channels — BR files only have 2-3 channels so filtering
    provides negligible benefit while causing cache key mismatches.
    Returns dict keyed by channel name (e.g. {"488": array, "640": array}).
    """
    from bfs2.preprocessing.black_reference import load_br_all_channels

    print(f"[BR CACHE] Loading BR channels from: {Path(br_path).name}")
    return load_br_all_channels(Path(br_path))


def _get_br_for_channel(
    br_channel_map: dict[str, np.ndarray],
    channel_idx: int,
    meta_channels: list[str],
    vol_shape: tuple[int, int],
) -> np.ndarray | None:
    """Match a channel index to its BR image from the channel map.

    Tries exact channel name match first (e.g. "488"), then falls back to
    index-based matching ("C0"), then first available BR image.

    Parameters
    ----------
    br_channel_map : dict
        Channel name -> 2D BR image from load_br_all_channels()
    channel_idx : int
        Channel index in the raw data
    meta_channels : list
        Channel names from file metadata (e.g. ["488", "640"])
    vol_shape : tuple
        (Y, X) shape of the volume slices for center-cropping BR

    Returns
    -------
    np.ndarray or None
        2D BR image matched and cropped to vol_shape, or None if no match
    """
    # Try to find matching BR by channel name
    br_image = None
    ch_name = meta_channels[channel_idx] if channel_idx < len(meta_channels) else f"C{channel_idx}"

    # Exact match by channel name (e.g. "488" -> "488")
    if ch_name in br_channel_map:
        br_image = br_channel_map[ch_name]
    else:
        # Try partial match (e.g. channel name contains "488")
        for br_key, br_val in br_channel_map.items():
            if ch_name in br_key or br_key in ch_name:
                br_image = br_val
                break

    # Fallback: index-based (C0 -> first, C1 -> second)
    if br_image is None:
        idx_key = f"C{channel_idx}"
        if idx_key in br_channel_map:
            br_image = br_channel_map[idx_key]
        elif len(br_channel_map) == 1:
            # Single-channel BR file — use the only one available
            br_image = next(iter(br_channel_map.values()))

    if br_image is None:
        return None

    # Center-crop BR if sizes differ
    vol_y, vol_x = vol_shape
    br_y, br_x = br_image.shape[0], br_image.shape[1]
    if br_y != vol_y or br_x != vol_x:
        y_off = (br_y - vol_y) // 2
        x_off = (br_x - vol_x) // 2
        br_image = br_image[y_off : y_off + vol_y, x_off : x_off + vol_x]

    return br_image


@st.cache_data(ttl=600, show_spinner=False)
def get_cached_preview_slice(
    file_path: str,
    timepoint: int,
    channel: int,
    z_slice: int,
    scene: int = 0,
    nd2_reader_mode: str = "nd2_direct",  # Pass mode as param - threads can't access session state
) -> np.ndarray | None:
    """Get cached preview slice for instant repeated viewing.

    For remote ND2 files, uses RemoteND2Reader to stream frames via HTTP byte-range.
    For max projection (z_slice=-1), tries to reuse cached Z-stack from crop calculation.
    For GPU max projection (z_slice=-2), uses CuPy for GPU-accelerated computation.

    Args:
        nd2_reader_mode: ND2 reader mode ("nd2_direct" or "bioio"). Must be passed as param
                        since this function may be called from threads without Streamlit context.
    """
    from bfs2.io.remote_file_utils import get_file_extension

    # Determine if GPU max projection is requested
    use_gpu_max = z_slice == -2
    is_max_proj = z_slice == -1 or z_slice == -2

    # For max projection, try to reuse cached Z-stack from crop calculation
    # This leverages Streamlit's cache - if already cached, returns instantly
    if is_max_proj:
        try:
            # This will use cache if available, or download and cache if not
            cached_zstack = get_cached_zstack_for_crop(file_path, timepoint, channel, scene)
            if cached_zstack is not None:
                if use_gpu_max:
                    print(f"[PREVIEW] Using Z-stack cache for GPU max projection C={channel}")
                    return gpu_max_projection(cached_zstack)
                else:
                    print(f"[PREVIEW] Using Z-stack cache for max projection C={channel}")
                    return cached_zstack.max(axis=0)
        except Exception as e:
            print(f"[PREVIEW] Z-stack cache miss or error for C={channel}: {e}")

    # Use ND2Reader for all ND2 files (much faster than BioImage)
    if get_file_extension(file_path) == "nd2":
        try:
            from bfs2.io.remote_file_utils import RemoteND2Reader

            with RemoteND2Reader(file_path) as reader:
                frame_idx = reader._get_frame_index(t=timepoint, c=channel, z=z_slice if z_slice >= 0 else 0, s=scene)
                print(f"[DEBUG] Preview: t={timepoint}, c={channel}, z={z_slice}, s={scene} -> frame_idx={frame_idx}")
                if is_max_proj:  # Max projection - read full Z-stack
                    z_stack = reader.read_zstack(t=timepoint, c=channel, s=scene)
                    if use_gpu_max:
                        return gpu_max_projection(z_stack)
                    else:
                        return z_stack.max(axis=0)
                else:
                    return reader.read_frame(t=timepoint, c=channel, z=z_slice, s=scene)
        except Exception as e:
            print(f"Failed to get preview slice (ND2Reader): {e}")
            return None

    # For non-ND2 files or when bioio mode is selected, use BioImage
    try:
        bio = get_cached_bioimage(file_path, scene)
        if bio is None:
            return None

        if is_max_proj:  # Max projection
            lazy_vol = bio.get_image_dask_data("ZYX", T=timepoint, C=channel)
            vol = lazy_vol.compute()
            if use_gpu_max:
                return gpu_max_projection(vol)
            else:
                return vol.max(axis=0)
        else:
            lazy_slice = bio.get_image_dask_data("YX", T=timepoint, C=channel, Z=z_slice)
            return lazy_slice.compute()
    except Exception as e:
        print(f"Failed to get preview slice: {e}")
        return None


def get_preview_slices_parallel(
    file_path: str,
    timepoint: int,
    channels: list[int],
    z_slice: int,
    scene: int = 0,
    max_workers: int = 4,
    nd2_reader_mode: str = "nd2_direct",
) -> dict[int, np.ndarray | None]:
    """Load multiple channel preview slices.

    Loads channels sequentially to avoid thread-safety issues with
    @st.cache_data. With caching, subsequent loads are instant anyway.

    Args:
        file_path: Path to the file
        timepoint: Timepoint index
        channels: List of channel indices to load
        z_slice: Z-slice index (-1 for max projection)
        scene: Scene index
        max_workers: Unused, kept for API compatibility
        nd2_reader_mode: ND2 reader mode ("nd2_direct" or "bioio")

    Returns:
        Dict mapping channel index to image array (or None if failed)
    """
    results = {}
    for ch in channels:
        img = get_cached_preview_slice(file_path, timepoint, ch, z_slice, scene, nd2_reader_mode)
        results[ch] = img
    return results


def clear_file_caches():
    """Clear all file-related Streamlit caches and session state.

    Call this when switching to a different file to ensure fresh metadata
    and image data is loaded. This is the proper way to invalidate caches
    instead of using cache version numbers.
    """
    # Clear Streamlit cached functions
    get_cached_metadata.clear()
    get_cached_zstack_for_crop.clear()
    get_cached_preview_slice.clear()
    get_cached_bioimage.clear()

    # Clear the module-level ND2 metadata cache
    try:
        from bfs2.io.remote_file_utils import _nd2_metadata_cache

        _nd2_metadata_cache.clear()
    except (ImportError, AttributeError):
        pass

    # Clear session state variables related to per-file metadata/preview
    # NOTE: Do NOT clear dataset_paths here - that's the loaded file list for CSV mode
    # and should persist when switching between files within the list
    state_keys_to_clear = [
        "bio_metadata",
        "preview_image",
        "preview_info",
        # Clear per-file processing param widgets so they pick up new CSV row values
        "tp_range_input",
        "channels_to_process_input",
        # Note: csv_selected_path is intentionally NOT cleared - it tracks which file is selected
        # Clearing it would cause the selectbox to reset and trigger another clear_file_caches call
    ]
    for key in state_keys_to_clear:
        if key in st.session_state:
            del st.session_state[key]

    print("[CACHE] Cleared per-file caches (preserving dataset_paths)")


def normalize_to_8bit(img: np.ndarray, modal_stretch: bool = False) -> np.ndarray:
    """Normalize image to 8-bit with contrast enhancement.

    Args:
        img: Input image array
        modal_stretch: If True, subtract the mode (camera offset) before normalizing.
                      This improves contrast for low-signal fluorescence images.

    Returns:
        8-bit normalized image
    """
    img_float = img.astype(np.float32)

    # Apply modal stretch: subtract camera offset (mode) for better contrast
    if modal_stretch:
        # Compute mode using histogram (most common intensity = camera offset)
        sample = img_float.ravel()[:: max(1, len(img_float.ravel()) // 100000)]
        hist, bin_edges = np.histogram(sample, bins=256)
        mode_idx = np.argmax(hist)
        mode_value = (bin_edges[mode_idx] + bin_edges[mode_idx + 1]) / 2
        # Subtract mode and clip to 0
        img_float = np.clip(img_float - mode_value, 0, None)

    p2, p98 = np.percentile(img_float, (2, 98))
    img_clipped = np.clip(img_float, p2, p98)
    img_norm = (img_clipped - img_clipped.min()) / (img_clipped.max() - img_clipped.min() + 1e-8) * 255
    return img_norm.astype(np.uint8)


def scan_directory_for_files(directory: str) -> pd.DataFrame:
    """Scan directory for supported microscopy files."""
    supported_extensions = {".nd2", ".czi", ".tif", ".tiff", ".ome.tif", ".ome.tiff"}
    files = []
    dir_path = Path(directory)
    for ext in supported_extensions:
        files.extend(dir_path.glob(f"*{ext}"))
        files.extend(dir_path.glob(f"**/*{ext}"))
    data = []
    for f in sorted(set(files)):
        data.append(
            {
                "path": str(f),
                "valid": True,
                "selected": True,
                "scenes": "all",
                "tp_start": "",
                "tp_end": "",
                "channels": "",
                "br_path": "",
            }
        )
    return pd.DataFrame(data)


def render_load_data_page():
    """Render the Load Data page."""
    st.subheader("Load Data")
    params = get_params()

    # Initialize widget state from params if not already set
    # This ensures saved preferences are restored on app restart
    init_widget_state_from_params("input_mode", params, "Single Path", ["Single Path", "CSV File of Paths"])

    # Top controls
    top_col1, top_col2 = st.columns([3, 1])
    with top_col1:
        input_mode = st.radio(
            "Input Mode",
            options=["Single Path", "CSV File of Paths"],
            key="input_mode",
            horizontal=True,
            on_change=_on_input_mode_change,  # Callback handles persistence
        )

    with top_col2:
        current_debug = get_param(params, "debug_mode", False)
        debug_mode = st.checkbox("Debug Mode", value=current_debug, key="debug_mode")
        if debug_mode != current_debug:
            set_param("debug_mode", str(debug_mode).lower())

    # ND2 Reader selector (in sidebar for less clutter)
    with st.sidebar:
        with st.expander("ND2 Reader Settings", expanded=False):
            current_reader = get_state("nd2_reader_mode") or "nd2_direct"
            reader_mode = st.radio(
                "ND2 Reader",
                options=["nd2_direct", "bioio"],
                index=0 if current_reader == "nd2_direct" else 1,
                key="nd2_reader_select",
                help="nd2_direct: Faster, uses nd2 library directly. bioio: Uses bioio-nd2 plugin (slower but more compatible).",
            )
            if reader_mode != current_reader:
                set_state("nd2_reader_mode", reader_mode)
                st.rerun()

    # Main content
    if input_mode == "Single Path":
        render_single_path_mode(params)
    else:
        render_csv_mode(params)


def render_single_path_mode(params: dict):
    """Render UI for single path input mode."""
    current_raw = get_param(params, "raw", "")
    raw_path = st.text_input("Input Path (ND2/CZI/OME-TIFF file or directory)", value=current_raw, key="raw_path_input")
    if raw_path != current_raw:
        set_param("raw", raw_path)
        # Clear all caches and state when switching files - ensures fresh metadata/preview
        clear_file_caches()

    # Black Reference Path input (required for BR correction)
    current_br = get_state("br_path_input", "")
    br_path = st.text_input(
        "Black Reference Path",
        value=current_br,
        key="br_path_text_input",
        help="Path to black reference file or directory. Required when BR correction is enabled. "
        "Can point to the same directory as input data if BR files are located there.",
    )
    if br_path != current_br:
        set_state("br_path_input", br_path)
        # Update br_path in dataset_paths if it exists
        dataset_df = get_state("dataset_paths")
        if dataset_df is not None and len(dataset_df) > 0:
            if "br_path" not in dataset_df.columns:
                dataset_df["br_path"] = ""
            dataset_df["br_path"] = br_path
            set_state("dataset_paths", dataset_df)
            # Save to CSV
            csv_path = get_state("csv_filepath")
            if csv_path:
                dataset_df.to_csv(csv_path, index=False)

    if not raw_path:
        st.info("Enter a path to a microscopy file or directory above")
        return

    # Check if the path is a CSV file (likely a file paths list, not an image)
    if raw_path.lower().endswith(".csv"):
        st.warning(
            f"The path '{Path(raw_path).name}' is a CSV file. Switch to 'CSV File of Paths' mode to process file lists."
        )
        return

    # Check for zarr directory first - treat as single dataset, not a directory to scan
    if safe_path_exists(raw_path) and safe_is_dir(raw_path) and is_zarr_directory(raw_path):
        zarr_path = get_zarr_parent_if_resolution_level(raw_path)
        render_single_file_mode(zarr_path, params)
    elif safe_path_exists(raw_path) and safe_is_dir(raw_path):
        render_directory_scan_mode(raw_path, params)
    elif safe_path_exists(raw_path) or is_url_path(raw_path):
        render_single_file_mode(raw_path, params)
    else:
        st.error(f"Path not found: {raw_path}")


def render_single_file_mode(file_path: str, params: dict):
    """Render UI for a single file with split layout."""
    st.success(f"File: {Path(file_path).name}")

    nd2_mode = get_state("nd2_reader_mode") or "nd2_direct"
    meta = get_cached_metadata(file_path, nd2_mode)
    if not meta:
        st.warning("Could not load metadata")
        return

    set_state("bio_metadata", meta)

    # Ensure dataset_paths exists for single file mode (needed for crop coordinates)
    # Create one row per scene since each scene has different crop coordinates
    num_scenes = meta.get("num_scenes", 1)
    scene_names = meta.get("scene_names", [f"Scene {i}" for i in range(num_scenes)])
    dataset_df = get_state("dataset_paths")

    # Get current processing params for defaults
    current_tp_range = get_param(params, "tp_range", "")
    current_channels = get_param(params, "channels_to_process", "all")

    # Check if we need to create/update the dataframe
    needs_update = False
    if dataset_df is None or len(dataset_df) == 0:
        needs_update = True
    elif "scene" not in dataset_df.columns or "scenes" not in dataset_df.columns:
        # Old format without scene column - need to recreate with per-scene rows
        needs_update = True
    else:
        # Check if all scenes are represented for this file with correct names
        file_rows = dataset_df[dataset_df["path"] == file_path]
        if len(file_rows) == 0:
            needs_update = True
        else:
            existing_scenes = file_rows["scene"].dropna().unique()
            if len(existing_scenes) != num_scenes:
                needs_update = True
            else:
                # Also check if scene names match (not just count)
                existing_names = file_rows.sort_values("scene")["scenes"].tolist()
                if existing_names != scene_names[: len(existing_names)]:
                    needs_update = True

    if needs_update:
        # Create one row per scene for proper crop coordinate storage
        # Parse timepoint range for tp_start/tp_end (use int for proper DataFrame dtype)
        tp_start_val, tp_end_val = pd.NA, pd.NA
        if current_tp_range:
            if "-" in current_tp_range:
                parts = current_tp_range.split("-")
                try:
                    tp_start_val = int(parts[0].strip())
                    tp_end_val = int(parts[1].strip()) if len(parts) > 1 else tp_start_val
                except ValueError:
                    pass
            else:
                try:
                    tp_start_val = int(current_tp_range.strip())
                    tp_end_val = tp_start_val
                except ValueError:
                    pass

        # Get BR path from state (set by BR path widget in render_single_path_mode)
        br_path_value = get_state("br_path_input", "")

        rows = []
        for scene_idx in range(num_scenes):
            # Get scene name, use index if name not available
            scene_name = scene_names[scene_idx] if scene_idx < len(scene_names) else f"Scene {scene_idx}"
            rows.append(
                {
                    "path": file_path,
                    "br_path": br_path_value,  # Black reference path (same for all scenes)
                    "scene": scene_idx,
                    "valid": True,
                    "selected": True,
                    "scenes": scene_name,  # Scene name (original column)
                    "tp_start": tp_start_val,
                    "tp_end": tp_end_val,
                    "channels": current_channels,
                    # Initialize crop columns (filled in by Calculate Crop)
                    "crop_z_min": None,
                    "crop_z_max": None,
                    "crop_y_min": None,
                    "crop_y_max": None,
                    "crop_x_min": None,
                    "crop_x_max": None,
                }
            )
        dataset_df = pd.DataFrame(rows)
        set_state("dataset_paths", dataset_df)

        # Auto-save to paths_csv folder
        csv_path = get_state("csv_filepath")
        if not csv_path:
            project_root = Path(get_state("project_root", "project"))
            paths_csv_dir = project_root / "paths_csv"
            paths_csv_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            csv_path = str(paths_csv_dir / f"file_list_{timestamp}.csv")
            set_state("csv_filepath", csv_path)
        dataset_df.to_csv(csv_path, index=False)

    # Pre-warm BioImage cache (skip for ND2 files which use RemoteND2Reader)
    from bfs2.io.remote_file_utils import get_file_extension

    if not is_url_path(file_path) and get_file_extension(file_path) != "nd2":
        get_cached_bioimage(file_path, 0)

    # ==================== CROP DIMENSIONS TABLE ====================
    # Display crop dimensions for each scene (if calculated)
    render_crop_dimensions_table(file_path, meta)

    # ==================== SPLIT LAYOUT ====================
    # Left: Controls, Right: Preview
    left_col, right_col = st.columns([1, 1])

    with left_col:
        render_metadata_section(meta, params, file_path)
        render_processing_params(meta, params, file_path)
        render_crop_settings(file_path, params, meta)

    with right_col:
        render_image_preview(file_path, params, meta)

    # Save and complete button at bottom
    st.markdown("---")
    if st.button("Save & Mark Complete", key="mark_load_complete", type="primary"):
        from ..params import save_params_csv_simple

        # Re-sync channel metadata before saving
        sync_metadata_to_params()

        # Sync project_root from session state to params
        project_root = get_state("project_root", "project")
        set_param("project_root", str(project_root))

        # Ensure input_mode is saved
        set_param("input_mode", "Single Path")

        # Save dataset_paths (with crop coords) to CSV
        dataset_df = get_state("dataset_paths")
        csv_path = get_state("csv_filepath")
        if dataset_df is not None and csv_path:
            dataset_df.to_csv(csv_path, index=False)
            # Also save path to params for pipeline to use
            set_param("file_list_csv", csv_path)

        save_params_csv_simple()
        add_completed_stage("load_data")
        st.success("Parameters saved and Load Data stage marked complete")


def render_metadata_section(meta: dict, params: dict, file_path: str = ""):
    """Render metadata display."""
    st.markdown("#### Metadata")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Dimensions", meta.get("dims", "N/A"))
        st.metric("Timepoints", meta.get("num_timepoints", 1))
        st.metric("Scenes", meta.get("num_scenes", 1))
    with col2:
        st.metric("Channels", meta.get("num_channels", 0))
        st.metric("Z Slices", meta.get("num_z", 1))
        if "anisotropy_ratio" in meta:
            st.metric("Anisotropy", f"{meta['anisotropy_ratio']:.2f}")
        # Time interval display (if available from ND2 metadata) - show in minutes
        time_interval_ms = meta.get("time_interval_ms")
        if time_interval_ms is not None and time_interval_ms > 0:
            interval_min = time_interval_ms / 60000
            st.metric("Time Interval", f"{interval_min:.1f} min")

    # Auto-save anisotropy to params if not already set
    if "anisotropy_ratio" in meta:
        current_aniso = get_param(params, "anisotropy_ratio", "")
        if current_aniso == "" or current_aniso is None:
            set_param("anisotropy_ratio", str(meta["anisotropy_ratio"]))
        # Also auto-save voxel sizes
        if "voxel_size_x_um" in meta and get_param(params, "voxel_xy_um", "") == "":
            set_param("voxel_xy_um", str(meta["voxel_size_x_um"]))
        if "voxel_size_z_um" in meta and get_param(params, "voxel_z_um", "") == "":
            set_param("voxel_z_um", str(meta["voxel_size_z_um"]))

    # Always update channel count and names from current file's metadata
    channels = meta.get("channels", [])
    num_channels = meta.get("num_channels", len(channels))
    if num_channels > 0:
        set_param("channel_count", str(num_channels))
        # Build channel name map for BR matching (C0 -> "488", C1 -> "640", etc.)
        channel_name_map = {}
        # Always overwrite channel names from metadata
        for i, ch_name in enumerate(channels):
            set_param(f"ch{i}_name", ch_name)
            channel_name_map[f"C{i}"] = ch_name
        # Store channel name map as JSON for BR batch processing
        set_param("channel_name_map", json.dumps(channel_name_map))
        # Clear extra channel names beyond current file's count
        for i in range(num_channels, 4):
            set_param(f"ch{i}_name", "")

    # Pixel sizes
    voxel_x = meta.get("voxel_size_x_um")
    voxel_z = meta.get("voxel_size_z_um")
    if voxel_x is not None or voxel_z is not None:
        xy_str = f"{voxel_x:.3f}" if voxel_x is not None else "N/A"
        z_str = f"{voxel_z:.3f}" if voxel_z is not None else "N/A"
        st.caption(f"Pixel: XY={xy_str}µm, Z={z_str}µm")

    # Scene selector (if multiple scenes)
    n_scenes = meta.get("num_scenes", 1)
    if n_scenes > 1:
        render_scene_selector(meta, params, file_path)

    # Metadata buttons
    render_metadata_buttons(meta, params)


def render_scene_selector(meta: dict, params: dict, file_path: str, key_prefix: str = ""):
    """Render scene selection UI with checkboxes.

    Synchronizes with dataset_df 'selected' column so table and checkboxes match.
    """
    n_scenes = meta.get("num_scenes", 1)
    if n_scenes <= 1:
        return

    # Get dataset_df for synchronization
    dataset_df = get_state("dataset_paths")

    with st.expander(f"Scene Selection ({n_scenes} scenes available)", expanded=True):
        st.caption("Select which scenes to process")

        # Get scene names and estimated well IDs from metadata
        # Use scene_names key (normalized), fall back to scenes for backwards compat
        scene_names = meta.get("scene_names") or meta.get("scenes") or [f"Scene_{i}" for i in range(n_scenes)]
        if len(scene_names) < n_scenes:
            scene_names.extend([f"Scene_{i}" for i in range(len(scene_names), n_scenes)])

        estimated_well_ids = meta.get("estimated_well_ids", [])

        # Get current scene selection from dataset_df 'selected' column (primary source)
        selected_scenes = []
        if dataset_df is not None and "selected" in dataset_df.columns and "scene" in dataset_df.columns:
            file_rows = dataset_df[dataset_df["path"] == file_path]
            for idx in range(n_scenes):
                scene_row = file_rows[file_rows["scene"] == idx]
                if len(scene_row) > 0 and scene_row.iloc[0].get("selected", True):
                    selected_scenes.append(idx)
            if not selected_scenes and len(file_rows) > 0:
                # Fallback: if no scenes selected, select all
                selected_scenes = list(range(n_scenes))
        else:
            # Fallback to params if dataset_df not available
            current_scenes_str = get_param(params, "scene", "all")
            if current_scenes_str == "all" or current_scenes_str == "":
                selected_scenes = list(range(n_scenes))
            else:
                try:
                    selected_scenes = [int(x.strip()) for x in str(current_scenes_str).split(",") if x.strip()]
                except ValueError:
                    selected_scenes = list(range(n_scenes))

        # Create checkboxes for each scene (use scene names with estimated well IDs if available)
        scene_selections = []
        cols = st.columns(min(4, n_scenes))
        for idx in range(n_scenes):
            with cols[idx % len(cols)]:
                # Build scene label with estimated well ID if available
                scene_name = scene_names[idx] if idx < len(scene_names) else f"Scene_{idx}"
                if estimated_well_ids and idx < len(estimated_well_ids):
                    scene_label = f"{scene_name} [{estimated_well_ids[idx]}]"
                else:
                    scene_label = scene_name
                is_selected = st.checkbox(scene_label, value=idx in selected_scenes, key=f"{key_prefix}scene_sel_{idx}")
                if is_selected:
                    scene_selections.append(idx)

        # Quick actions
        bcol1, bcol2, bcol3 = st.columns(3)
        with bcol1:
            if st.button("Select All", key=f"{key_prefix}scene_sel_all"):
                for idx in range(n_scenes):
                    st.session_state[f"{key_prefix}scene_sel_{idx}"] = True
                st.rerun()
        with bcol2:
            if st.button("Deselect All", key=f"{key_prefix}scene_desel_all"):
                for idx in range(n_scenes):
                    st.session_state[f"{key_prefix}scene_sel_{idx}"] = False
                st.rerun()
        with bcol3:
            if st.button("Apply Selection", key=f"{key_prefix}apply_scene_sel"):
                if not scene_selections:
                    st.error("At least one scene must be selected")
                else:
                    # Update dataset_df 'selected' column for each scene row
                    if dataset_df is not None and "selected" in dataset_df.columns and "scene" in dataset_df.columns:
                        for idx in range(n_scenes):
                            mask = (dataset_df["path"] == file_path) & (dataset_df["scene"] == idx)
                            dataset_df.loc[mask, "selected"] = idx in scene_selections
                        set_state("dataset_paths", dataset_df)

                        # Also save to CSV
                        csv_path = get_state("csv_filepath")
                        if csv_path:
                            dataset_df.to_csv(csv_path, index=False)

                    # Update params for backwards compatibility
                    if len(scene_selections) == n_scenes:
                        set_param("scene", "all")
                        st.success("All scenes selected")
                    else:
                        new_scene_str = ",".join(map(str, scene_selections))
                        set_param("scene", new_scene_str)
                        st.success(f"Selected scenes: {new_scene_str}")

                    st.rerun()

        # Show current selection
        if scene_selections:
            if len(scene_selections) == n_scenes:
                st.info(f"Processing: All {n_scenes} scenes")
            else:
                st.info(
                    f"Processing: {len(scene_selections)}/{n_scenes} scenes ({','.join(map(str, scene_selections))})"
                )


def render_scene_selector_csv(df: pd.DataFrame, file_path: str, meta: dict, params: dict):
    """Render per-file scene selection for CSV mode.

    Synchronizes with dataset_df 'selected' column so table and checkboxes match.
    Each scene has its own row in df with 'scene' (index) and 'selected' (boolean) columns.
    """
    n_scenes = meta.get("num_scenes", 1)
    if n_scenes <= 1:
        return

    with st.expander(f"Scene Selection ({n_scenes} scenes available)", expanded=True):
        st.caption("Configure which scenes to process for this file")

        # Get scene names and estimated well IDs from metadata
        # Use scene_names key (normalized), fall back to scenes for backwards compat
        scene_names = meta.get("scene_names") or meta.get("scenes") or [f"Scene_{i}" for i in range(n_scenes)]
        if len(scene_names) < n_scenes:
            scene_names.extend([f"Scene_{i}" for i in range(len(scene_names), n_scenes)])

        estimated_well_ids = meta.get("estimated_well_ids", [])

        # Get current scene selection from 'selected' column (per-scene rows)
        selected_scenes = []
        file_rows = df[df["path"] == file_path]
        if "selected" in df.columns and "scene" in df.columns:
            for idx in range(n_scenes):
                scene_row = file_rows[file_rows["scene"] == idx]
                if len(scene_row) > 0 and scene_row.iloc[0].get("selected", True):
                    selected_scenes.append(idx)
            if not selected_scenes and len(file_rows) > 0:
                # Fallback: if no scenes selected, select all
                selected_scenes = list(range(n_scenes))
        else:
            selected_scenes = list(range(n_scenes))

        # Create checkboxes for each scene (use scene names with estimated well IDs if available)
        # Use hash of file_path for keys to avoid special characters (URLs, colons, slashes)
        path_hash = hash(file_path) % 10000000
        scene_selections = []
        cols = st.columns(min(4, n_scenes))
        for idx in range(n_scenes):
            with cols[idx % len(cols)]:
                # Build scene label with estimated well ID if available
                scene_name = scene_names[idx] if idx < len(scene_names) else f"Scene_{idx}"
                if estimated_well_ids and idx < len(estimated_well_ids):
                    scene_label = f"{scene_name} [{estimated_well_ids[idx]}]"
                else:
                    scene_label = scene_name
                is_selected = st.checkbox(
                    scene_label, value=idx in selected_scenes, key=f"csv_file_scene_{path_hash}_{idx}"
                )
                if is_selected:
                    scene_selections.append(idx)

        # Apply button
        bcol1, bcol2 = st.columns(2)
        with bcol1:
            if st.button("Apply to This File", key=f"csv_apply_scene_{path_hash}"):
                if not scene_selections:
                    st.error("At least one scene must be selected")
                else:
                    # Update 'selected' column for each scene row
                    if "selected" in df.columns and "scene" in df.columns:
                        for idx in range(n_scenes):
                            mask = (df["path"] == file_path) & (df["scene"] == idx)
                            df.loc[mask, "selected"] = idx in scene_selections
                        set_state("dataset_paths", df)

                        # Save to CSV
                        csv_path = get_state("csv_filepath")
                        if csv_path:
                            df.to_csv(csv_path, index=False)

                        st.success(f"Updated: {len(scene_selections)}/{n_scenes} scenes selected")
                        st.rerun()

        with bcol2:
            if st.button("Apply to All Files", key=f"csv_apply_scene_all_{path_hash}"):
                if not scene_selections:
                    st.error("At least one scene must be selected")
                else:
                    # Update 'selected' column for all files' scene rows
                    if "selected" in df.columns and "scene" in df.columns:
                        for idx in range(n_scenes):
                            mask = df["scene"] == idx
                            df.loc[mask, "selected"] = idx in scene_selections
                        set_state("dataset_paths", df)

                        # Save to CSV
                        csv_path = get_state("csv_filepath")
                        if csv_path:
                            df.to_csv(csv_path, index=False)

                        st.success(f"Applied to all files: {len(scene_selections)}/{n_scenes} scenes")
                        st.rerun()

        # Show current selection
        if scene_selections:
            if len(scene_selections) == n_scenes:
                st.info(f"This file: All {n_scenes} scenes")
            else:
                st.info(f"This file: {len(scene_selections)}/{n_scenes} scenes")


def render_metadata_buttons(meta: dict, params: dict):
    """Render full metadata expander.

    Note: Voxel sizes are auto-saved when metadata is first loaded in render_metadata_section(),
    so no manual save button is needed.
    """
    with st.expander("Full Metadata"):
        # Create display version of metadata with formatted values and proper ordering
        display_meta = {}
        # Basic info first
        for key in ["dims", "shape", "num_timepoints", "num_channels", "num_z", "num_scenes"]:
            if key in meta:
                display_meta[key] = meta[key]
        # Voxel sizes
        for key in ["voxel_size_x_um", "voxel_size_y_um", "voxel_size_z_um", "anisotropy_ratio"]:
            if key in meta:
                display_meta[key] = meta[key]
        # Time interval - convert to minutes for display
        if "time_interval_ms" in meta and meta["time_interval_ms"] is not None:
            display_meta["time_interval_min"] = round(meta["time_interval_ms"] / 60000, 2)
        # Channel and scene info
        for key in ["channels", "scenes", "scene_positions", "estimated_well_ids"]:
            if key in meta and meta[key]:
                display_meta[key] = meta[key]
        # Any remaining keys
        for key, value in meta.items():
            if key not in display_meta and key != "time_interval_ms":
                display_meta[key] = value
        st.json(display_meta)


def render_processing_params(meta: dict, params: dict, file_path: str = ""):
    """Render processing parameters section."""
    st.markdown("---")
    st.markdown("#### Processing Parameters")

    # Use file-specific widget keys to avoid Streamlit session state collisions
    # when switching between files in CSV mode
    file_key = hashlib.md5(file_path.encode()).hexdigest()[:8] if file_path else "default"

    # Look up per-file values from CSV row when in CSV mode
    csv_tp_range = ""
    csv_channels = ""
    dataset_df = get_state("dataset_paths")
    if dataset_df is not None and file_path:
        row_mask = dataset_df["path"] == file_path
        if row_mask.any():
            row = dataset_df.loc[row_mask].iloc[0]
            tp_start = str(row.get("tp_start", "")).strip() if pd.notna(row.get("tp_start", "")) else ""
            tp_end = str(row.get("tp_end", "")).strip() if pd.notna(row.get("tp_end", "")) else ""
            if tp_start and tp_end and tp_start != tp_end:
                csv_tp_range = f"{tp_start}-{tp_end}"
            elif tp_start:
                csv_tp_range = tp_start
            if "channels" in dataset_df.columns:
                ch_val = row.get("channels", "")
                csv_channels = str(ch_val).strip() if pd.notna(ch_val) else ""

    # Timepoint range: prefer CSV row value, fall back to global params
    current_tp = csv_tp_range if csv_tp_range else get_param(params, "tp_range", "")
    num_tp = meta.get("num_timepoints", 0)
    tp_help = (
        f"1-based inclusive. This file has {num_tp} timepoints (1-{num_tp}). Leave empty for all."
        if num_tp > 0
        else "Leave empty for all timepoints"
    )
    tp_range = st.text_input(
        "Timepoint Range (e.g., '1-100' or '5')",
        value=current_tp,
        key=f"tp_range_input_{file_key}",
        help=tp_help,
    )
    if tp_range != current_tp:
        set_param("tp_range", tp_range)
        # Also update dataset_df tp_start/tp_end columns
        dataset_df = get_state("dataset_paths")
        if dataset_df is not None and file_path:
            tp_start_val, tp_end_val = pd.NA, pd.NA
            if tp_range:
                if "-" in tp_range:
                    parts = tp_range.split("-")
                    try:
                        tp_start_val = int(parts[0].strip())
                        tp_end_val = int(parts[1].strip()) if len(parts) > 1 else tp_start_val
                    except ValueError:
                        pass
                else:
                    try:
                        tp_start_val = int(tp_range.strip())
                        tp_end_val = tp_start_val
                    except ValueError:
                        pass
            # Ensure columns are nullable int to avoid dtype warnings
            if "tp_start" in dataset_df.columns:
                dataset_df["tp_start"] = dataset_df["tp_start"].astype("Int64")
            if "tp_end" in dataset_df.columns:
                dataset_df["tp_end"] = dataset_df["tp_end"].astype("Int64")
            dataset_df.loc[dataset_df["path"] == file_path, "tp_start"] = tp_start_val
            dataset_df.loc[dataset_df["path"] == file_path, "tp_end"] = tp_end_val
            set_state("dataset_paths", dataset_df)
            # Also save to CSV
            csv_path = get_state("csv_filepath")
            if csv_path:
                dataset_df.to_csv(csv_path, index=False)

    # Channels to process: multiselect with channel names (like ROI Detection Channel)
    num_channels = meta.get("num_channels", 1)
    meta_channels = meta.get("channels", [])
    proc_channel_names = []
    for i in range(num_channels):
        if i < len(meta_channels) and meta_channels[i]:
            proc_channel_names.append(f"{i}: {meta_channels[i]}")
        else:
            ch_name = get_param(params, f"ch{i}_name", f"Channel {i}")
            proc_channel_names.append(f"{i}: {ch_name}")

    # Parse current selection from CSV or params
    current_ch_str = csv_channels if csv_channels else get_param(params, "channels_to_process", "all")
    if str(current_ch_str).strip().lower() == "all" or not str(current_ch_str).strip():
        current_ch_indices = list(range(num_channels))
    else:
        try:
            current_ch_indices = [int(c.strip()) for c in str(current_ch_str).split(",") if c.strip()]
            current_ch_indices = [c for c in current_ch_indices if 0 <= c < num_channels]
        except ValueError:
            current_ch_indices = list(range(num_channels))

    channels_to_process_sel = st.multiselect(
        "Channels to Process",
        options=list(range(num_channels)),
        default=current_ch_indices,
        format_func=lambda x: proc_channel_names[x] if x < len(proc_channel_names) else f"Channel {x}",
        key=f"channels_to_process_input_{file_key}",
        help="Select which channels to include in preprocessing. Deselect channels you don't need to save time.",
    )
    # Convert selection to string for storage
    if not channels_to_process_sel or len(channels_to_process_sel) == num_channels:
        channels_to_process = "all"
    else:
        channels_to_process = ",".join(str(c) for c in sorted(channels_to_process_sel))
    if channels_to_process != current_ch_str:
        set_param("channels_to_process", channels_to_process)
        # Also set in session_state so widget_collectors can find it
        st.session_state["channels_to_process"] = channels_to_process
        # Also update dataset_df 'channels' column for this file
        dataset_df = get_state("dataset_paths")
        if dataset_df is not None and file_path and "channels" in dataset_df.columns:
            dataset_df.loc[dataset_df["path"] == file_path, "channels"] = channels_to_process
            set_state("dataset_paths", dataset_df)
            # Also save to CSV
            csv_path = get_state("csv_filepath")
            if csv_path:
                dataset_df.to_csv(csv_path, index=False)
    # Always sync session_state for widget collector (even if value didn't change this render)
    st.session_state["channels_to_process"] = channels_to_process

    st.markdown("**Channel Specification**")
    col1, col2 = st.columns(2)

    with col1:
        current_nuc = int(get_param(params, "nuclei_channel_index", 0))
        nuc_default = min(current_nuc, num_channels - 1)
        # Pre-seed session state from CSV to ensure restore on fresh sessions
        if "nuclei_channel_index_sel" not in st.session_state:
            st.session_state["nuclei_channel_index_sel"] = [nuc_default]
        nuclei_ch_sel = st.multiselect(
            "Nuclei Channel",
            options=list(range(num_channels)),
            max_selections=1,
            format_func=lambda x: proc_channel_names[x] if x < len(proc_channel_names) else f"Channel {x}",
            key="nuclei_channel_index_sel",
            help="Channel containing nuclei signal (e.g., H2B, DAPI)",
        )
        nuclei_ch = nuclei_ch_sel[0] if nuclei_ch_sel else current_nuc
        if nuclei_ch != current_nuc:
            set_param("nuclei_channel_index", nuclei_ch)
        # Keep session_state key for widget collector
        st.session_state["nuclei_channel_index"] = nuclei_ch
        set_state("nuclei_ch_idx", nuclei_ch)

    with col2:
        current_cyto = int(get_param(params, "cyto_channel_index", -1))
        # Build options with -1 for "none"
        cyto_options = [-1] + list(range(num_channels))
        cyto_names = ["None"] + proc_channel_names
        cyto_default = [current_cyto] if current_cyto in cyto_options else [-1]
        # Pre-seed session state from CSV to ensure restore on fresh sessions
        if "cyto_channel_index_sel" not in st.session_state:
            st.session_state["cyto_channel_index_sel"] = cyto_default
        cyto_ch_sel = st.multiselect(
            "Cytoplasm Channel",
            options=cyto_options,
            max_selections=1,
            format_func=lambda x: cyto_names[x + 1] if -1 <= x < num_channels else f"Channel {x}",
            key="cyto_channel_index_sel",
            help="Channel containing cytoplasm signal (-1 = none)",
        )
        cyto_ch = cyto_ch_sel[0] if cyto_ch_sel else current_cyto
        if cyto_ch != current_cyto:
            set_param("cyto_channel_index", cyto_ch)


def render_crop_dimensions_table(file_path: str, meta: dict):
    """Render a table showing crop dimensions for each scene.

    This provides a quick overview of calculated ROI crop coordinates
    at the top of the page before the split layout. Uses the same format
    as the CSV file table (render_file_table) for consistency.

    Shows table immediately when file is loaded, with empty crop values
    that fill in as Calculate Crop is run for each scene.
    """
    dataset_df = get_state("dataset_paths")
    if dataset_df is None:
        return

    # Check if crop columns exist - if not, add them
    crop_cols = ["crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]
    if not all(col in dataset_df.columns for col in crop_cols):
        for col in crop_cols:
            if col not in dataset_df.columns:
                dataset_df[col] = None
        set_state("dataset_paths", dataset_df)

    # Get rows for this file
    file_rows = dataset_df[dataset_df["path"] == file_path].copy()
    if len(file_rows) == 0:
        return

    # Get original dimensions for header
    orig_z = meta.get("num_z", 0)
    orig_y = meta.get("height", 0)
    orig_x = meta.get("width", 0)

    # Display columns in exact CSV order:
    # path, br_path, scene, valid, selected, scenes, tp_start, tp_end, channels, crop_*
    csv_column_order = [
        "path",
        "br_path",
        "scene",
        "valid",
        "selected",
        "scenes",
        "tp_start",
        "tp_end",
        "channels",
        "crop_z_min",
        "crop_z_max",
        "crop_y_min",
        "crop_y_max",
        "crop_x_min",
        "crop_x_max",
    ]
    display_cols = [c for c in csv_column_order if c in file_rows.columns]
    display_df = file_rows[display_cols].copy()

    # Show status: how many scenes have crop coords calculated
    num_calculated = display_df["crop_z_min"].notna().sum()
    total_scenes = len(display_df)
    status = f" ({num_calculated}/{total_scenes} calculated)" if total_scenes > 1 else ""

    st.markdown(f"#### ROI Crop Dimensions{status} (Original: {orig_z}x{orig_y}x{orig_x})")
    st.dataframe(
        display_df,
        hide_index=True,
        width="stretch",
        height=min(180, 35 + 35 * len(display_df)),
    )

    # Save CSV button
    if st.button("Save CSV", key="single_path_save_csv_btn"):
        project_root = Path(get_state("project_root", "project"))
        paths_csv_dir = project_root / "paths_csv"
        paths_csv_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = paths_csv_dir / f"file_list_{timestamp}.csv"
        dataset_df.to_csv(csv_path, index=False)
        set_state("csv_filepath", str(csv_path))
        st.success(f"Saved to {csv_path.name}")


def _generate_crop_histogram_data(
    file_path: str,
    crop_tp: int,
    crop_ch: int,
    scene_idx: int,
    channel_names: list[str],
    apply_br: bool,
    meta_channels: list[str],
    state_key: str = "crop_histogram_data",
    log_prefix: str = "HISTOGRAM",
) -> None:
    """Generate histogram data for crop visualization. Stores result in session state.

    Loads the Z-stack volume, optionally applies BR subtraction, computes histogram,
    percentiles, auto threshold, and binary mask. Results stored in session state
    under the given key for display by _display_crop_histogram().
    """
    print(
        f"[{log_prefix}] Requesting C={crop_ch} ({channel_names[crop_ch] if crop_ch < len(channel_names) else crop_ch})"
    )

    with st.spinner("Loading channel data for histogram..."):
        try:
            vol = get_cached_zstack_for_crop(file_path, crop_tp, crop_ch, scene_idx)
            mode_str = f"{np.median(vol):.1f}" if vol is not None else "N/A"
            print(
                f"[{log_prefix}] Got volume for C={crop_ch}: shape={vol.shape if vol is not None else None}, "
                f"mode~{mode_str}"
            )
            if vol is None:
                st.error("Could not load volume for histogram")
                return

            # Apply BR subtraction if enabled
            is_br_subtracted = False
            if apply_br:
                br_path_val = get_state("br_path_input", "")
                if br_path_val:
                    try:
                        from bfs2.preprocessing.black_reference import subtract_black_reference_inplace

                        br_map = _get_cached_br_channel_map(br_path_val)
                        vol_shape = (vol.shape[1], vol.shape[2])
                        br_img = _get_br_for_channel(br_map, crop_ch, meta_channels, vol_shape)
                        if br_img is not None:
                            vol = subtract_black_reference_inplace(vol, br_img)
                            is_br_subtracted = True
                            print(f"[{log_prefix}] BR subtracted for C={crop_ch}")
                    except Exception as e:
                        print(f"[{log_prefix}] BR subtraction failed: {e}")

            # Sample data for histogram (use ~1% of pixels for speed)
            sample_step = max(1, int(np.cbrt(vol.size / 100000)))
            sample = vol[::sample_step, ::sample_step, ::sample_step].ravel()

            # Compute histogram
            hist_min = float(np.percentile(sample, 1))
            hist_max = float(np.percentile(sample, 99.9))
            hist, bin_edges = np.histogram(sample, bins=100, range=(hist_min, hist_max))

            # Compute percentiles
            percentiles = {
                "p50": float(np.percentile(sample, 50)),
                "p90": float(np.percentile(sample, 90)),
                "p95": float(np.percentile(sample, 95)),
                "p99": float(np.percentile(sample, 99)),
                "p99.9": float(np.percentile(sample, 99.9)),
            }

            # Compute auto threshold using robust algorithm
            auto_threshold = None
            auto_method = None
            binary_mask_slice = None
            raw_intensity_slice = None
            try:
                from bfs2.segmentation.roi_detection import calculate_robust_threshold

                auto_thr, method_used, debug_info = calculate_robust_threshold(
                    vol, verbose=True, br_subtracted=is_br_subtracted
                )
                auto_threshold = float(auto_thr)
                auto_method = method_used

                # Generate binary mask center slice for debugging
                mode_value = debug_info.get("modal_stretch_mode")
                stretch_threshold = debug_info.get("threshold_before_mode_add")

                # Use mid-Z from crop region if available (shows in-focus plane)
                center_z = vol.shape[0] // 2

                # Check dataframe for scene-specific crop coords
                hist_dataset_df = get_state("dataset_paths")
                if hist_dataset_df is not None and "crop_z_min" in hist_dataset_df.columns:
                    hist_scene_row = hist_dataset_df[
                        (hist_dataset_df["path"] == file_path) & (hist_dataset_df["scene"] == scene_idx)
                    ]
                    if len(hist_scene_row) > 0 and pd.notna(hist_scene_row.iloc[0].get("crop_z_min")):
                        z_min = int(hist_scene_row.iloc[0]["crop_z_min"])
                        z_max = int(hist_scene_row.iloc[0]["crop_z_max"])
                        center_z = (z_min + z_max) // 2
                        print(f"[{log_prefix}] Using crop region mid-Z: {center_z} (from Z[{z_min}:{z_max}])")

                # Fallback to session state if scene matches
                if center_z == vol.shape[0] // 2 and get_state("crop_coords_calculated"):
                    if get_state("crop_coords_scene", -1) == scene_idx:
                        crop_coords_hist = get_state("crop_coords")
                        if crop_coords_hist:
                            center_z = (crop_coords_hist[0] + crop_coords_hist[1]) // 2
                            print(f"[{log_prefix}] Using session state mid-Z: {center_z}")

                center_slice = vol[center_z].astype(np.float32)
                raw_intensity_slice = center_slice  # Keep for visualization
                print(f"[{log_prefix}] Binary mask using Z={center_z}")

                if mode_value is not None and stretch_threshold is not None:
                    # Apply modal stretch like ROI detection does
                    stretched = np.clip(center_slice - mode_value, 0, None)
                    binary_mask_slice = (stretched > stretch_threshold).astype(np.uint8)
                    print(
                        f"[{log_prefix}] Binary mask: stretch_thr={stretch_threshold:.1f}, mode={mode_value:.1f}, "
                        f"fg_pct={100 * binary_mask_slice.mean():.2f}%"
                    )
                else:
                    # Fallback: use absolute threshold on raw data
                    binary_mask_slice = (center_slice > auto_thr).astype(np.uint8)
                    print(
                        f"[{log_prefix}] Binary mask (no stretch): threshold={auto_thr:.1f}, "
                        f"fg_pct={100 * binary_mask_slice.mean():.2f}%"
                    )
            except Exception as e:
                print(f"Could not compute auto threshold: {e}")
                import traceback

                traceback.print_exc()

            vol_median = float(np.median(vol))
            ch_name = channel_names[crop_ch] if crop_ch < len(channel_names) else f"Ch{crop_ch}"
            print(f"[{log_prefix}] Storing histogram for {ch_name}: median={vol_median:.1f}")

            set_state(
                state_key,
                {
                    "hist": hist,
                    "bin_edges": bin_edges,
                    "percentiles": percentiles,
                    "channel": crop_ch,
                    "channel_name": ch_name,
                    "vol_median": vol_median,
                    "auto_threshold": auto_threshold,
                    "auto_method": auto_method,
                    "binary_mask_slice": binary_mask_slice,
                    "raw_intensity_slice": raw_intensity_slice,
                    "binary_mask_z": center_z,
                    "vol_z_size": vol.shape[0],
                    "br_subtracted": is_br_subtracted,
                    "scene_idx": scene_idx,
                },
            )
        except Exception as e:
            st.error(f"Failed to generate histogram: {e}")


def _display_crop_histogram(
    state_key: str,
    channel_names: list[str],
    plotly_key: str = "crop_histogram_plotly",
) -> None:
    """Display histogram chart, threshold table, and binary mask from session state."""
    hist_data = get_state(state_key)
    if hist_data is None:
        return

    try:
        import plotly.graph_objects as go

        hist = hist_data["hist"]
        bin_edges = hist_data["bin_edges"]
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        percentiles = hist_data["percentiles"]

        fig = go.Figure()
        fig.add_trace(go.Bar(x=bin_centers, y=hist, name="Intensity Distribution", marker_color="steelblue"))

        # Add percentile lines (dashed)
        colors = {"p50": "gray", "p90": "orange", "p95": "red", "p99": "darkred", "p99.9": "purple"}
        for pname, pval in percentiles.items():
            fig.add_vline(
                x=pval,
                line_dash="dash",
                line_color=colors.get(pname, "black"),
                annotation_text=f"{pname}: {pval:.0f}",
                annotation_position="top",
            )

        # Add auto threshold line (solid, green, prominent)
        auto_threshold = hist_data.get("auto_threshold")
        auto_method = hist_data.get("auto_method", "auto")
        if auto_threshold is not None:
            fig.add_vline(
                x=auto_threshold,
                line_dash="solid",
                line_color="green",
                line_width=3,
                annotation_text=f"AUTO ({auto_method}): {auto_threshold:.0f}",
                annotation_position="bottom",
                annotation_font_color="green",
                annotation_font_size=12,
            )

        ch_name = hist_data.get("channel_name", channel_names[hist_data["channel"]])
        vol_median = hist_data.get("vol_median", 0)
        br_label = " (BR-subtracted)" if hist_data.get("br_subtracted") else ""
        fig.update_layout(
            title=f"Intensity Histogram - {ch_name}{br_label} (median={vol_median:.0f})",
            xaxis_title="Intensity",
            yaxis_title="Count",
            yaxis_type="log",
            height=350,
            margin={"l": 50, "r": 20, "t": 40, "b": 60},
        )

        st.plotly_chart(fig, use_container_width=True, key=plotly_key)

        # Show threshold summary table
        table_data = [{"Threshold": k, "Intensity": f"{v:.1f}"} for k, v in percentiles.items()]
        if auto_threshold is not None:
            table_data.insert(0, {"Threshold": f"AUTO ({auto_method})", "Intensity": f"{auto_threshold:.1f}"})
        pct_df = pd.DataFrame(table_data)
        st.dataframe(pct_df, hide_index=True, width="stretch")

    except ImportError:
        # Fallback to matplotlib if plotly not available
        try:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(10, 4))

            hist = hist_data["hist"]
            bin_edges = hist_data["bin_edges"]
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            percentiles = hist_data["percentiles"]

            ax.bar(bin_centers, hist, width=(bin_edges[1] - bin_edges[0]) * 0.9, color="steelblue", alpha=0.7)
            ax.set_yscale("log")
            ax.set_xlabel("Intensity")
            ax.set_ylabel("Count")
            ch_name = hist_data.get("channel_name", channel_names[hist_data["channel"]])
            vol_median = hist_data.get("vol_median", 0)
            br_label = " (BR-subtracted)" if hist_data.get("br_subtracted") else ""
            ax.set_title(f"Intensity Histogram - {ch_name}{br_label} (median={vol_median:.0f})")

            colors = {"p50": "gray", "p90": "orange", "p95": "red", "p99": "darkred", "p99.9": "purple"}
            for pname, pval in percentiles.items():
                ax.axvline(x=pval, linestyle="--", color=colors.get(pname, "black"), alpha=0.7)
                ax.text(
                    pval,
                    ax.get_ylim()[1] * 0.5,
                    f"{pname}: {pval:.0f}",
                    rotation=90,
                    va="center",
                    ha="right",
                    fontsize=8,
                    color=colors.get(pname, "black"),
                )

            auto_threshold = hist_data.get("auto_threshold")
            auto_method = hist_data.get("auto_method", "auto")
            if auto_threshold is not None:
                ax.axvline(x=auto_threshold, linestyle="-", color="green", linewidth=2)
                ax.text(
                    auto_threshold,
                    ax.get_ylim()[1] * 0.1,
                    f"AUTO: {auto_threshold:.0f}",
                    rotation=90,
                    va="center",
                    ha="left",
                    fontsize=9,
                    color="green",
                    fontweight="bold",
                )

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            table_data = [{"Threshold": k, "Intensity": f"{v:.1f}"} for k, v in percentiles.items()]
            if auto_threshold is not None:
                table_data.insert(0, {"Threshold": f"AUTO ({auto_method})", "Intensity": f"{auto_threshold:.1f}"})
            pct_df = pd.DataFrame(table_data)
            st.dataframe(pct_df, hide_index=True, width="stretch")

        except ImportError:
            st.warning("Neither Plotly nor Matplotlib available for histogram visualization")
            if hist_data:
                auto_threshold = hist_data.get("auto_threshold")
                auto_method = hist_data.get("auto_method", "auto")
                if auto_threshold is not None:
                    st.write(f"**AUTO ({auto_method}):** {auto_threshold:.1f}")
                st.write("**Percentiles:**", hist_data.get("percentiles", {}))

    # Display intensity and binary mask center slice for debugging ROI detection
    binary_mask_slice = hist_data.get("binary_mask_slice")
    raw_intensity_slice = hist_data.get("raw_intensity_slice")
    if binary_mask_slice is not None:
        mask_z = hist_data.get("binary_mask_z", "?")
        vol_z_size = hist_data.get("vol_z_size", "?")
        st.markdown(f"**ROI Visualization (Z={mask_z}/{vol_z_size}):**")
        fg_pct = 100.0 * binary_mask_slice.mean()
        st.caption(f"Foreground: {fg_pct:.2f}% of pixels | Using mid-Z from crop region if available")

        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))

            # Panel 1: Raw intensity with contrast stretch (or binary mask fallback)
            if raw_intensity_slice is not None:
                vmin = float(np.percentile(raw_intensity_slice, 1))
                vmax = float(np.percentile(raw_intensity_slice, 99.5))
                axes[0].imshow(raw_intensity_slice, cmap="gray", vmin=vmin, vmax=vmax)
                axes[0].set_title(f"Intensity (contrast-stretched, fg={fg_pct:.2f}%)")
            else:
                axes[0].imshow(binary_mask_slice, cmap="gray", vmin=0, vmax=1)
                axes[0].set_title(f"Binary Mask (fg={fg_pct:.2f}%)")
            axes[0].set_xlabel("X")
            axes[0].set_ylabel("Y")
            axes[0].axis("on")

            # Panel 2: Raw intensity with binary mask overlay + crop bounds
            if raw_intensity_slice is not None:
                axes[1].imshow(raw_intensity_slice, cmap="gray", vmin=vmin, vmax=vmax)
                # Overlay binary mask as semi-transparent red
                mask_overlay = np.zeros((*binary_mask_slice.shape, 4))
                mask_overlay[binary_mask_slice > 0] = [1, 0, 0, 0.3]
                axes[1].imshow(mask_overlay)
            else:
                axes[1].imshow(binary_mask_slice, cmap="gray", vmin=0, vmax=1)

            # Try to use actual crop coordinates if available (more accurate than 2D scatter)
            actual_crop = None
            crop_coords_state = get_state("crop_coords")
            if crop_coords_state is not None and len(crop_coords_state) == 6:
                _, _, y0, y1, x0, x1 = crop_coords_state
                actual_crop = (int(y0), int(y1), int(x0), int(x1))

            if actual_crop:
                y0, y1, x0, x1 = actual_crop
                rect = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="lime", linewidth=2)
                axes[1].add_patch(rect)
                axes[1].set_title(f"Crop Bounds: Y[{y0}:{y1}], X[{x0}:{x1}]")
            else:
                # Fallback: use morphological cleanup to remove scatter before computing 2D bounds
                from scipy.ndimage import binary_opening

                cleaned = binary_opening(binary_mask_slice, iterations=3)
                ys, xs = np.where(cleaned > 0)
                if len(ys) > 0:
                    y0, y1 = ys.min(), ys.max()
                    x0, x1 = xs.min(), xs.max()
                    rect = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="red", linewidth=2)
                    axes[1].add_patch(rect)
                    axes[1].set_title(f"2D ROI Bounds: X[{x0}:{x1}], Y[{y0}:{y1}]")
                else:
                    axes[1].set_title("No foreground detected!")

            axes[1].set_xlabel("X")
            axes[1].set_ylabel("Y")
            axes[1].axis("on")

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        except ImportError:
            st.write(f"Binary mask shape: {binary_mask_slice.shape}")
            st.write(f"Foreground pixels: {binary_mask_slice.sum()}")


def render_crop_settings(file_path: str, params: dict, meta: dict):
    """Render crop settings UI."""
    st.markdown("---")
    st.markdown("#### Test Cropping")

    current_crop = get_param(params, "crop_enabled", False)
    crop_enabled = st.checkbox("Enable Test Cropping", value=current_crop, key="crop_enabled")
    if crop_enabled != current_crop:
        set_param("crop_enabled", str(crop_enabled).lower())

    if not crop_enabled:
        return

    col1, col2 = st.columns(2)
    with col1:
        current_pct = int(get_param(params, "crop_percentage", 20))
        crop_percentage = st.slider(
            "Crop %",
            5,
            200,
            current_pct,
            1,
            key="crop_percentage",
            help="<100% = shrink ROI, 100% = exact ROI, >100% = pad ROI (XY only)",
        )
        if crop_percentage != current_pct:
            set_param("crop_percentage", str(crop_percentage))

        current_xy = get_param(params, "crop_xy_only", True)
        crop_xy_only = st.checkbox(
            "XY-only (keep full Z)",
            value=current_xy,
            key="crop_xy_only",
            help="Crop XY to percentage, keep all Z planes within ROI",
        )
        if crop_xy_only != current_xy:
            set_param("crop_xy_only", str(crop_xy_only).lower())

        # Use GPU for ROI detection
        current_use_gpu = get_param(params, "crop_use_gpu", True)
        crop_use_gpu = st.checkbox(
            "Use GPU for ROI",
            value=current_use_gpu,
            key="crop_use_gpu",
            help="Use GPU-accelerated ROI detection (faster, requires CuPy)",
        )
        if crop_use_gpu != current_use_gpu:
            set_param("crop_use_gpu", str(crop_use_gpu).lower())

        # Min component size filter (filters out small debris)
        # Uses RELATIVE threshold: % of largest component size
        current_min_comp = float(get_param(params, "crop_min_component_pct", 5.0))
        min_component_pct = st.slider(
            "Min Component Size (% of largest)",
            min_value=0.1,
            max_value=50.0,
            value=current_min_comp,
            step=0.5,
            key="crop_min_component_pct",
            help="Keep components larger than this % of the largest component. "
            "E.g., 10% keeps components ≥10% the size of the largest. "
            "Lower values keep more small pieces, higher values keep only the main colony.",
        )
        if min_component_pct != current_min_comp:
            set_param("crop_min_component_pct", str(min_component_pct))

    with col2:
        # Remove zero-padded borders option
        current_remove_padding = get_param(params, "crop_remove_zero_padding", False)
        remove_zero_padding = st.checkbox(
            "Remove Zero-Padded Borders",
            value=current_remove_padding,
            key="crop_remove_zero_padding",
            help="Remove zero-padded voxels before calculating crop region. Improves ROI detection.",
        )
        if remove_zero_padding != current_remove_padding:
            set_param("crop_remove_zero_padding", str(remove_zero_padding).lower())

        # Apply BR subtraction before ROI detection
        current_apply_br = get_param(params, "crop_apply_br", False)
        apply_br = st.checkbox(
            "Apply BR Subtraction",
            value=current_apply_br,
            key="crop_apply_br",
            help="Subtract black reference image before ROI detection. Removes camera offset and fixed pattern noise for more accurate Z boundaries.",
        )
        if apply_br != current_apply_br:
            set_param("crop_apply_br", str(apply_br).lower())

        # Use specific timepoint option
        current_use_specific = get_param(params, "crop_use_specific_timepoint", False)
        use_specific_tp = st.checkbox(
            "Use Specific Timepoint",
            value=current_use_specific,
            key="crop_use_specific_timepoint",
            help="Use a specific timepoint (e.g., end of timelapse when colony is largest)",
        )
        if use_specific_tp != current_use_specific:
            set_param("crop_use_specific_timepoint", str(use_specific_tp).lower())

    # Timepoint selector (shown when specific timepoint enabled)
    if use_specific_tp:
        crop_tp_max = max(1, meta.get("num_timepoints", 1))
        crop_tp_val = min(int(get_param(params, "crop_timepoint", 0)) + 1, crop_tp_max)
        # Clear stale session state that exceeds new max
        if "crop_timepoint" in st.session_state and st.session_state["crop_timepoint"] > crop_tp_max:
            st.session_state["crop_timepoint"] = crop_tp_val
        crop_tp_display = st.number_input("Crop Timepoint", 1, crop_tp_max, crop_tp_val, key="crop_timepoint")
        crop_tp = crop_tp_display - 1  # 0-based for internal use
        if crop_tp != get_param(params, "crop_timepoint", 0):
            set_param("crop_timepoint", crop_tp)
    else:
        crop_tp = 0

    # Channel selector for ROI detection
    num_channels = meta.get("num_channels", 1)
    meta_channels = meta.get("channels", [])
    channel_names = []
    for i in range(num_channels):
        # Get channel name from metadata first, then params, then default
        if i < len(meta_channels) and meta_channels[i]:
            ch_name = meta_channels[i]
        else:
            ch_name = get_param(params, f"ch{i}_name", f"Channel {i}")
        channel_names.append(f"{i}: {ch_name}")

    current_roi_ch = int(get_param(params, "crop_roi_channel", get_state("nuclei_ch_idx", 0)))
    roi_channel_sel = st.multiselect(
        "ROI Detection Channel",
        options=list(range(num_channels)),
        default=[min(current_roi_ch, num_channels - 1)],
        max_selections=1,
        format_func=lambda x: channel_names[x] if x < len(channel_names) else f"Channel {x}",
        key="crop_roi_channel",
        help="Channel to use for XY bounding box detection (fluorescent channels work better than brightfield)",
    )
    roi_channel = roi_channel_sel[0] if roi_channel_sel else current_roi_ch
    if roi_channel != current_roi_ch:
        set_param("crop_roi_channel", str(roi_channel))
        # Clear histogram cache when channel changes
        set_state("crop_histogram_data", None)

    # Z Detection Channels — combine multiple channels for Z-extent detection
    # Load saved selection from CSV
    saved_z_chs_str = get_param(params, "crop_z_detect_channels", "")
    if saved_z_chs_str:
        try:
            saved_z_chs = [int(c.strip()) for c in str(saved_z_chs_str).split(",") if c.strip()]
            saved_z_chs = [c for c in saved_z_chs if 0 <= c < num_channels]
        except (ValueError, TypeError):
            saved_z_chs = [roi_channel]
    else:
        saved_z_chs = [roi_channel]

    z_detect_channels = st.multiselect(
        "Z Detection Channels",
        options=list(range(num_channels)),
        default=saved_z_chs if saved_z_chs else [roi_channel],
        format_func=lambda x: channel_names[x] if x < len(channel_names) else f"Channel {x}",
        key="crop_z_channels",
        help="Channels to combine for Z-extent detection. Use multiple channels if signal decays differently across Z (e.g., 488 + 640/H2B).",
    )
    if not z_detect_channels:
        z_detect_channels = [roi_channel]
    # Save to CSV when changed
    new_z_str = ",".join(str(c) for c in sorted(z_detect_channels))
    if new_z_str != str(saved_z_chs_str):
        set_param("crop_z_detect_channels", new_z_str)

    # =========================================================================
    # Threshold Settings Section
    # =========================================================================
    st.markdown("---")
    st.markdown("**Threshold Settings**")

    # Threshold mode: auto, percentile, or manual
    threshold_modes = ["Auto (robust)", "Percentile", "Manual Intensity"]
    current_mode = get_param(params, "crop_threshold_mode", "Auto (robust)")
    if current_mode not in threshold_modes:
        current_mode = "Auto (robust)"

    threshold_mode = st.radio(
        "Threshold Mode",
        options=threshold_modes,
        index=threshold_modes.index(current_mode),
        horizontal=True,
        key="crop_threshold_mode_radio",
        help="Auto: robust algorithm. Percentile: use Nth percentile. Manual: fixed intensity value.",
    )
    if threshold_mode != current_mode:
        set_param("crop_threshold_mode", threshold_mode)

    # Show channel statistics from metadata if available
    channel_stats = meta.get("channel_stats", [])
    if channel_stats and roi_channel < len(channel_stats):
        stats = channel_stats[roi_channel]
        mode_val = stats.get("mode", 0)
        p99 = stats.get("p99", 0)
        p999 = stats.get("p99.9", 0)
        st.info(f"**{channel_names[roi_channel]}** - Mode (offset): {mode_val:.0f}, P99: {p99:.0f}, P99.9: {p999:.0f}")

    # Percentile input
    if threshold_mode == "Percentile":
        col_pct1, col_pct2 = st.columns([2, 1])
        with col_pct1:
            current_pct_val = float(get_param(params, "crop_threshold_percentile", 97.0))
            threshold_percentile = st.slider(
                "Percentile",
                min_value=50.0,
                max_value=99.9,
                value=current_pct_val,
                step=0.5,
                key="crop_threshold_percentile_slider",
                help="Pixels above this percentile are considered foreground",
            )
            if threshold_percentile != current_pct_val:
                set_param("crop_threshold_percentile", str(threshold_percentile))
        with col_pct2:
            # Show estimated threshold from histogram data if available, else from metadata
            hist_data = get_state("crop_histogram_data")
            if hist_data and "percentiles" in hist_data:
                # Use actual histogram percentiles for accurate estimate
                pcts = hist_data["percentiles"]
                if threshold_percentile >= 99.0:
                    p99 = pcts.get("p99", 0)
                    p999 = pcts.get("p99.9", 0)
                    est_thr = p99 + (p999 - p99) * (threshold_percentile - 99.0) / 0.9
                elif threshold_percentile >= 95.0:
                    p95 = pcts.get("p95", 0)
                    p99 = pcts.get("p99", 0)
                    est_thr = p95 + (p99 - p95) * (threshold_percentile - 95.0) / 4.0
                elif threshold_percentile >= 90.0:
                    p90 = pcts.get("p90", 0)
                    p95 = pcts.get("p95", 0)
                    est_thr = p90 + (p95 - p90) * (threshold_percentile - 90.0) / 5.0
                else:
                    p50 = pcts.get("p50", 0)
                    p90 = pcts.get("p90", 0)
                    est_thr = p50 + (p90 - p50) * (threshold_percentile - 50.0) / 40.0
                st.metric("Est. Threshold", f"{est_thr:.0f}")
            elif channel_stats and roi_channel < len(channel_stats):
                # Fallback to metadata stats
                stats = channel_stats[roi_channel]
                p99 = stats.get("p99", 0)
                p999 = stats.get("p99.9", 0)
                if threshold_percentile >= 99.0:
                    est_thr = p99 + (p999 - p99) * (threshold_percentile - 99.0) / 0.9
                else:
                    est_thr = stats.get("mode", 0) + (p99 - stats.get("mode", 0)) * (threshold_percentile - 50) / 49
                st.metric(
                    "Est. Threshold", f"{est_thr:.0f}", help="From metadata (generate histogram for accurate value)"
                )

    # Manual intensity input
    elif threshold_mode == "Manual Intensity":
        col_man1, col_man2 = st.columns([2, 1])
        with col_man1:
            current_manual = float(get_param(params, "crop_threshold_manual", 150.0))
            manual_threshold = st.number_input(
                "Threshold Intensity",
                min_value=0.0,
                max_value=65535.0,
                value=current_manual,
                step=10.0,
                key="crop_threshold_manual_input",
                help="Pixels above this intensity are considered foreground",
            )
            if manual_threshold != current_manual:
                set_param("crop_threshold_manual", str(manual_threshold))
        with col_man2:
            # Suggest values based on channel stats
            if channel_stats and roi_channel < len(channel_stats):
                stats = channel_stats[roi_channel]
                mode_val = stats.get("mode", 100)
                st.caption(f"Suggested: {mode_val + 30:.0f} to {mode_val + 100:.0f}")

    # Scene selector for multi-scene files (moved before histogram so crop_scene is available)
    num_scenes = meta.get("num_scenes", 1)
    if num_scenes > 1:
        scene_names = meta.get("scene_names", [f"Scene {i}" for i in range(num_scenes)])
        crop_scene = st.selectbox(
            "Scene to Crop",
            options=list(range(num_scenes)),
            format_func=lambda x: scene_names[x] if x < len(scene_names) else f"Scene {x}",
            index=0,
            key="crop_scene_select",
            help="Select which scene to calculate crop for and generate histogram",
        )
    else:
        crop_scene = 0

    # Histogram button and display
    st.markdown("---")
    hist_col1, hist_col2 = st.columns([1, 3])
    with hist_col1:
        show_histogram = st.button(
            "Show Histogram", key="show_crop_histogram", help="Generate intensity histogram for the selected channel"
        )

    # Auto-regenerate when scene changes so ROI image stays in sync
    hist_data = get_state("crop_histogram_data")
    scene_changed = hist_data is not None and hist_data.get("scene_idx") != crop_scene

    if show_histogram or scene_changed or hist_data is not None:
        if show_histogram or scene_changed:
            _generate_crop_histogram_data(
                file_path=file_path,
                crop_tp=crop_tp,
                crop_ch=roi_channel,
                scene_idx=crop_scene,
                channel_names=channel_names,
                apply_br=apply_br,
                meta_channels=meta_channels,
                state_key="crop_histogram_data",
                log_prefix="HISTOGRAM",
            )
        _display_crop_histogram(
            state_key="crop_histogram_data",
            channel_names=channel_names,
            plotly_key="crop_histogram_plotly",
        )

    st.markdown("---")

    # Buttons for single scene and all scenes
    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        calc_single = st.button("Calculate Crop (This Scene)", key="calc_crop_btn")
    with btn_col2:
        calc_all = (
            st.button("Calculate All Scenes", key="calc_crop_all_btn", type="primary") if num_scenes > 1 else False
        )

    if calc_single or calc_all:
        scenes_to_process = list(range(num_scenes)) if calc_all else [crop_scene]
        # Get scene names list for display and CSV
        scene_names_list = meta.get("scene_names", [f"Scene {i}" for i in range(num_scenes)])

        # Get current processing params for new rows
        current_tp_range = get_param(params, "tp_range", "")
        current_channels = get_param(params, "channels_to_process", "all")
        tp_start_val, tp_end_val = "", ""
        if current_tp_range:
            if "-" in current_tp_range:
                parts = current_tp_range.split("-")
                tp_start_val = parts[0].strip()
                tp_end_val = parts[1].strip() if len(parts) > 1 else ""
            else:
                tp_start_val = current_tp_range.strip()
                tp_end_val = current_tp_range.strip()

        with st.spinner(f"Calculating crop for {len(scenes_to_process)} scene(s)..."):
            try:
                from bfs2.preprocessing.crop import calculate_test_crop_coords, remove_zero_padded_borders

                crop_ch = roi_channel

                dataset_df = get_state("dataset_paths")
                if dataset_df is None:
                    # Create rows for each scene with scene names
                    rows = []
                    for s in range(num_scenes):
                        scene_name = scene_names_list[s] if s < len(scene_names_list) else f"Scene {s}"
                        rows.append(
                            {
                                "path": file_path,
                                "scene": s,
                                "valid": True,
                                "selected": True,
                                "scenes": scene_name,  # Scene name (original column)
                                "tp_start": tp_start_val,
                                "tp_end": tp_end_val,
                                "channels": current_channels,
                            }
                        )
                    dataset_df = pd.DataFrame(rows)

                # Ensure crop columns exist
                for col in ["crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]:
                    if col not in dataset_df.columns:
                        dataset_df[col] = None

                # Ensure scene column exists
                if "scene" not in dataset_df.columns:
                    dataset_df["scene"] = 0
                # Ensure scenes column has scene names (not just index)
                if "scenes" not in dataset_df.columns or dataset_df["scenes"].isna().all():
                    dataset_df["scenes"] = dataset_df["scene"].apply(
                        lambda x: scene_names_list[int(x)] if int(x) < len(scene_names_list) else f"Scene {int(x)}"
                    )

                progress_bar = st.progress(0)
                results_msgs = []
                crop_coords = None  # Initialize before loop

                for i, scene_idx in enumerate(scenes_to_process):
                    scene_name = (
                        scene_names_list[scene_idx] if scene_idx < len(scene_names_list) else f"Scene {scene_idx}"
                    )

                    # Check if this scene already has valid crop dimensions (skip if calc_all)
                    if calc_all:
                        mask = (dataset_df["path"] == file_path) & (dataset_df["scene"].astype(int) == int(scene_idx))
                        if mask.any():
                            row = dataset_df.loc[mask].iloc[0]
                            # Check if all crop coordinates are already set (not None/NaN)
                            has_crop = all(
                                pd.notna(row.get(col))
                                for col in [
                                    "crop_z_min",
                                    "crop_z_max",
                                    "crop_y_min",
                                    "crop_y_max",
                                    "crop_x_min",
                                    "crop_x_max",
                                ]
                            )
                            if has_crop:
                                results_msgs.append(f"{scene_name}: Already calculated (skipped)")
                                progress_bar.progress((i + 1) / len(scenes_to_process))
                                continue

                    vol = get_cached_zstack_for_crop(file_path, crop_tp, crop_ch, scene_idx)
                    if vol is None:
                        results_msgs.append(f"{scene_name}: Failed to load")
                        continue

                    # Read additional channels for Z-extent detection
                    z_extra_vols = []
                    for z_ch in z_detect_channels:
                        if z_ch != crop_ch:
                            z_vol = get_cached_zstack_for_crop(file_path, crop_tp, z_ch, scene_idx)
                            if z_vol is not None:
                                z_extra_vols.append(z_vol)

                    # Remove zero-padded borders if enabled
                    zero_padding_offset = (0, 0, 0)
                    if remove_zero_padding:
                        vol, zero_padding_offset, _ = remove_zero_padded_borders(vol)
                        # Apply same border removal to extra Z volumes
                        trimmed = []
                        for zv in z_extra_vols:
                            zv_trimmed, _, _ = remove_zero_padded_borders(zv)
                            trimmed.append(zv_trimmed)
                        z_extra_vols = trimmed

                    # Apply per-channel BR subtraction if enabled
                    if apply_br:
                        br_path_val = get_state("br_path_input", "")
                        if br_path_val:
                            try:
                                from bfs2.preprocessing.black_reference import (
                                    subtract_black_reference_inplace,
                                )

                                br_map = _get_cached_br_channel_map(br_path_val)
                                vol_shape = (vol.shape[1], vol.shape[2])

                                # Primary channel — matched by channel name
                                br_img = _get_br_for_channel(br_map, crop_ch, meta_channels, vol_shape)
                                if br_img is not None:
                                    vol = subtract_black_reference_inplace(vol, br_img)
                                    print(f"[CROP] BR subtracted for primary ch {crop_ch}")

                                # Extra Z-detection channels — each gets its own matched BR
                                extra_ch_indices = [zc for zc in z_detect_channels if zc != crop_ch]
                                for idx, zv in enumerate(z_extra_vols):
                                    z_ch_idx = extra_ch_indices[idx] if idx < len(extra_ch_indices) else crop_ch
                                    br_z = _get_br_for_channel(br_map, z_ch_idx, meta_channels, vol_shape)
                                    if br_z is not None:
                                        z_extra_vols[idx] = subtract_black_reference_inplace(zv, br_z)
                                        print(f"[CROP] BR subtracted for extra Z ch {z_ch_idx}")

                                print(
                                    f"[CROP] Per-channel BR from {Path(br_path_val).name} "
                                    f"(channels: {list(br_map.keys())})"
                                )
                            except Exception as e:
                                st.warning(f"BR subtraction failed: {e}")
                        else:
                            st.warning("BR subtraction enabled but no BR path set.")

                    crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
                        vol,
                        crop_percentage=crop_percentage,
                        crop_xy_only=crop_xy_only,
                        params=params,
                        z_extra_volumes=z_extra_vols or None,
                    )

                    # Adjust coords if zero-padding was removed
                    if remove_zero_padding:
                        crop_coords = (
                            crop_coords[0] + zero_padding_offset[0],
                            crop_coords[1] + zero_padding_offset[0],
                            crop_coords[2] + zero_padding_offset[1],
                            crop_coords[3] + zero_padding_offset[1],
                            crop_coords[4] + zero_padding_offset[2],
                            crop_coords[5] + zero_padding_offset[2],
                        )

                    z_min, z_max, y_min, y_max, x_min, x_max = crop_coords
                    z_dim, y_dim, x_dim = z_max - z_min, y_max - y_min, x_max - x_min
                    results_msgs.append(f"{scene_name}: Z[{z_min}:{z_max}] Y[{y_min}:{y_max}] X[{x_min}:{x_max}]")
                    # Print to console for logging
                    print(
                        f"[CROP] {scene_name}: ROI Z[{z_min}:{z_max}] Y[{y_min}:{y_max}] X[{x_min}:{x_max}] -> Size: {z_dim}x{y_dim}x{x_dim}"
                    )

                    # Update the row for this specific scene
                    mask = (dataset_df["path"] == file_path) & (dataset_df["scene"].astype(int) == int(scene_idx))
                    if not mask.any():
                        # Add new row for this scene
                        new_row = {
                            "path": file_path,
                            "scene": scene_idx,
                            "valid": True,
                            "selected": True,
                            "scenes": scene_name,  # Scene name (original column)
                            "tp_start": tp_start_val,
                            "tp_end": tp_end_val,
                            "channels": current_channels,
                            "crop_z_min": z_min,
                            "crop_z_max": z_max,
                            "crop_y_min": y_min,
                            "crop_y_max": y_max,
                            "crop_x_min": x_min,
                            "crop_x_max": x_max,
                        }
                        dataset_df = pd.concat([dataset_df, pd.DataFrame([new_row])], ignore_index=True)
                    else:
                        dataset_df.loc[mask, "crop_z_min"] = z_min
                        dataset_df.loc[mask, "crop_z_max"] = z_max
                        dataset_df.loc[mask, "crop_y_min"] = y_min
                        dataset_df.loc[mask, "crop_y_max"] = y_max
                        dataset_df.loc[mask, "crop_x_min"] = x_min
                        dataset_df.loc[mask, "crop_x_max"] = x_max

                    progress_bar.progress((i + 1) / len(scenes_to_process))

                set_state("dataset_paths", dataset_df)
                if crop_coords is not None:
                    # Store last calculated crop coords and which scene it's for
                    last_scene = scenes_to_process[-1] if scenes_to_process else crop_scene
                    set_state("crop_coords", crop_coords)
                    set_state("crop_coords_scene", last_scene)
                    set_state("crop_coords_calculated", True)

                # Update processing_parameters.csv with settings only
                update_params_in_csv(
                    get_cached_params_csv_path(),
                    {
                        "crop_remove_zero_padding": str(remove_zero_padding).lower(),
                        "crop_roi_channel": str(roi_channel),
                        "crop_use_gpu": str(crop_use_gpu).lower(),
                    },
                )

                # Auto-save to CSV in paths_csv folder
                csv_path = get_state("csv_filepath")
                if not csv_path:
                    project_root = Path(get_state("project_root", "project"))
                    paths_csv_dir = project_root / "paths_csv"
                    paths_csv_dir.mkdir(parents=True, exist_ok=True)
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    csv_path = str(paths_csv_dir / f"file_list_{timestamp}.csv")
                    set_state("csv_filepath", csv_path)
                dataset_df.to_csv(csv_path, index=False)

                for msg in results_msgs:
                    st.success(msg)
                st.info(f"Saved crop coords to {Path(csv_path).name}")

                # Free Z-stack cache to reduce memory (crop no longer needs them)
                get_cached_zstack_for_crop.clear()
            except Exception as e:
                st.error(f"Failed: {e}")

    # Display stored crop coordinates (from session or from CSV) per scene
    dataset_df = get_state("dataset_paths")
    if dataset_df is not None and "crop_z_min" in dataset_df.columns:
        file_rows = dataset_df[dataset_df["path"] == file_path]
        has_scene_col = "scene" in dataset_df.columns
        has_scenes_col = "scenes" in dataset_df.columns
        coords_msgs = []
        for _, row in file_rows.iterrows():
            if pd.notna(row.get("crop_z_min")):
                # Use scenes column if available, otherwise fall back to scene index
                if has_scenes_col and pd.notna(row.get("scenes")):
                    scene_label = str(row["scenes"])
                elif has_scene_col:
                    scene_label = f"Scene {int(row.get('scene', 0))}"
                else:
                    scene_label = "Scene 0"
                z_min, z_max = int(row["crop_z_min"]), int(row["crop_z_max"])
                y_min, y_max = int(row["crop_y_min"]), int(row["crop_y_max"])
                x_min, x_max = int(row["crop_x_min"]), int(row["crop_x_max"])
                coords_msgs.append(f"{scene_label}: Z[{z_min}:{z_max}] Y[{y_min}:{y_max}] X[{x_min}:{x_max}]")
        if coords_msgs:
            st.info("Stored crop coordinates:\n" + "\n".join(coords_msgs))


def render_crop_settings_csv(file_path: str, params: dict, meta: dict, selected_scene: int = 0):
    """Render crop settings UI for CSV mode (with unique keys)."""
    st.markdown("---")
    st.markdown("#### Test Cropping")

    current_crop = get_param(params, "crop_enabled", False)
    crop_enabled = st.checkbox("Enable Test Cropping", value=current_crop, key="csv_crop_enabled_cb")
    if crop_enabled != current_crop:
        set_param("crop_enabled", str(crop_enabled).lower())

    if not crop_enabled:
        return

    col1, col2 = st.columns(2)
    with col1:
        current_pct = int(get_param(params, "crop_percentage", 20))
        crop_percentage = st.slider(
            "Crop %",
            5,
            200,
            current_pct,
            1,
            key="csv_crop_pct",
            help="<100% = shrink ROI, 100% = exact ROI, >100% = pad ROI (XY only)",
        )
        if crop_percentage != current_pct:
            set_param("crop_percentage", str(crop_percentage))

        current_xy = get_param(params, "crop_xy_only", True)
        crop_xy_only = st.checkbox(
            "XY-only (keep full Z)",
            value=current_xy,
            key="csv_crop_xy_only_cb",
            help="Crop XY to percentage, keep all Z planes within ROI",
        )
        if crop_xy_only != current_xy:
            set_param("crop_xy_only", str(crop_xy_only).lower())

        # Use GPU for ROI detection
        current_use_gpu = get_param(params, "crop_use_gpu", True)
        crop_use_gpu = st.checkbox(
            "Use GPU for ROI",
            value=current_use_gpu,
            key="csv_crop_use_gpu_cb",
            help="Use GPU-accelerated ROI detection (faster, requires CuPy)",
        )
        if crop_use_gpu != current_use_gpu:
            set_param("crop_use_gpu", str(crop_use_gpu).lower())

        # Min component size filter (filters out small debris)
        # Uses RELATIVE threshold: % of largest component size
        current_min_comp = float(get_param(params, "crop_min_component_pct", 5.0))
        min_component_pct = st.slider(
            "Min Component Size (% of largest)",
            min_value=0.1,
            max_value=50.0,
            value=current_min_comp,
            step=0.5,
            key="csv_crop_min_component_pct",
            help="Keep components larger than this % of the largest component. "
            "E.g., 10% keeps components ≥10% the size of the largest. "
            "Lower values keep more small pieces, higher values keep only the main colony.",
        )
        if min_component_pct != current_min_comp:
            set_param("crop_min_component_pct", str(min_component_pct))

    with col2:
        # Remove zero-padded borders option
        current_remove_padding = get_param(params, "crop_remove_zero_padding", False)
        remove_zero_padding = st.checkbox(
            "Remove Zero-Padded Borders",
            value=current_remove_padding,
            key="csv_crop_remove_zero_padding_cb",
            help="Remove zero-padded voxels before calculating crop region. Improves ROI detection.",
        )
        if remove_zero_padding != current_remove_padding:
            set_param("crop_remove_zero_padding", str(remove_zero_padding).lower())

        # Apply BR subtraction before ROI detection
        current_apply_br = get_param(params, "crop_apply_br", False)
        apply_br = st.checkbox(
            "Apply BR Subtraction",
            value=current_apply_br,
            key="csv_crop_apply_br_cb",
            help="Subtract black reference image before ROI detection. Removes camera offset and fixed pattern noise for more accurate Z boundaries.",
        )
        if apply_br != current_apply_br:
            set_param("crop_apply_br", str(apply_br).lower())

        # Use specific timepoint option
        current_use_specific = get_param(params, "crop_use_specific_timepoint", False)
        use_specific_tp = st.checkbox(
            "Use Specific Timepoint",
            value=current_use_specific,
            key="csv_crop_use_specific_tp_cb",
            help="Use a specific timepoint (e.g., end of timelapse when colony is largest)",
        )
        if use_specific_tp != current_use_specific:
            set_param("crop_use_specific_timepoint", str(use_specific_tp).lower())

    # Timepoint selector (shown when specific timepoint enabled)
    if use_specific_tp:
        crop_tp_max = max(1, meta.get("num_timepoints", 1))
        crop_tp_val = min(int(get_param(params, "crop_timepoint", 0)) + 1, crop_tp_max)
        # Clear stale session state that exceeds new max
        if "csv_crop_tp" in st.session_state and st.session_state["csv_crop_tp"] > crop_tp_max:
            st.session_state["csv_crop_tp"] = crop_tp_val
        crop_tp_display = st.number_input(
            "Crop Timepoint",
            1,
            crop_tp_max,
            crop_tp_val,
            key="csv_crop_tp",
        )
        crop_tp = crop_tp_display - 1  # 0-based for internal use
        if crop_tp != get_param(params, "crop_timepoint", 0):
            set_param("crop_timepoint", crop_tp)
    else:
        crop_tp = 0

    # Channel selector for ROI detection
    num_channels = meta.get("num_channels", 1)
    meta_channels = meta.get("channels", [])
    channel_names = []
    for i in range(num_channels):
        # Get channel name from metadata first, then params, then default
        if i < len(meta_channels) and meta_channels[i]:
            ch_name = meta_channels[i]
        else:
            ch_name = get_param(params, f"ch{i}_name", f"Channel {i}")
        channel_names.append(f"{i}: {ch_name}")

    current_roi_ch = int(get_param(params, "crop_roi_channel", get_state("nuclei_ch_idx", 0)))
    roi_channel_sel = st.multiselect(
        "ROI Detection Channel",
        options=list(range(num_channels)),
        default=[min(current_roi_ch, num_channels - 1)],
        max_selections=1,
        format_func=lambda x: channel_names[x] if x < len(channel_names) else f"Channel {x}",
        key="csv_crop_roi_channel_sel",
        help="Channel to use for XY bounding box detection (fluorescent channels work better than brightfield)",
    )
    roi_channel = roi_channel_sel[0] if roi_channel_sel else current_roi_ch
    if roi_channel != current_roi_ch:
        set_param("crop_roi_channel", str(roi_channel))
        # Clear histogram cache when channel changes
        set_state("csv_crop_histogram_data", None)

    # Z Detection Channels — combine multiple channels for Z-extent detection
    # Load saved selection from CSV
    csv_saved_z_chs_str = get_param(params, "crop_z_detect_channels", "")
    if csv_saved_z_chs_str:
        try:
            csv_saved_z_chs = [int(c.strip()) for c in str(csv_saved_z_chs_str).split(",") if c.strip()]
            csv_saved_z_chs = [c for c in csv_saved_z_chs if 0 <= c < num_channels]
        except (ValueError, TypeError):
            csv_saved_z_chs = [roi_channel]
    else:
        csv_saved_z_chs = [roi_channel]

    z_detect_channels = st.multiselect(
        "Z Detection Channels",
        options=list(range(num_channels)),
        default=csv_saved_z_chs if csv_saved_z_chs else [roi_channel],
        format_func=lambda x: channel_names[x] if x < len(channel_names) else f"Channel {x}",
        key="csv_crop_z_channels",
        help="Channels to combine for Z-extent detection. Use multiple channels if signal decays differently across Z (e.g., 488 + 640/H2B).",
    )
    if not z_detect_channels:
        z_detect_channels = [roi_channel]
    # Save to CSV when changed
    csv_new_z_str = ",".join(str(c) for c in sorted(z_detect_channels))
    if csv_new_z_str != str(csv_saved_z_chs_str):
        set_param("crop_z_detect_channels", csv_new_z_str)

    # =========================================================================
    # Threshold Settings Section
    # =========================================================================
    st.markdown("---")
    st.markdown("**Threshold Settings**")

    # Threshold mode: auto, percentile, or manual
    threshold_modes = ["Auto (robust)", "Percentile", "Manual Intensity"]
    current_mode = get_param(params, "crop_threshold_mode", "Auto (robust)")
    if current_mode not in threshold_modes:
        current_mode = "Auto (robust)"

    threshold_mode = st.radio(
        "Threshold Mode",
        options=threshold_modes,
        index=threshold_modes.index(current_mode),
        horizontal=True,
        key="csv_crop_threshold_mode_radio",
        help="Auto: robust algorithm. Percentile: use Nth percentile. Manual: fixed intensity value.",
    )
    if threshold_mode != current_mode:
        set_param("crop_threshold_mode", threshold_mode)

    # Show channel statistics from metadata if available
    channel_stats = meta.get("channel_stats", [])
    if channel_stats and roi_channel < len(channel_stats):
        stats = channel_stats[roi_channel]
        mode_val = stats.get("mode", 0)
        p99 = stats.get("p99", 0)
        p999 = stats.get("p99.9", 0)
        st.info(f"**{channel_names[roi_channel]}** - Mode (offset): {mode_val:.0f}, P99: {p99:.0f}, P99.9: {p999:.0f}")

    # Percentile input
    if threshold_mode == "Percentile":
        col_pct1, col_pct2 = st.columns([2, 1])
        with col_pct1:
            current_pct_val = float(get_param(params, "crop_threshold_percentile", 97.0))
            threshold_percentile = st.slider(
                "Percentile",
                min_value=50.0,
                max_value=99.9,
                value=current_pct_val,
                step=0.5,
                key="csv_crop_threshold_percentile_slider",
                help="Pixels above this percentile are considered foreground",
            )
            if threshold_percentile != current_pct_val:
                set_param("crop_threshold_percentile", str(threshold_percentile))
        with col_pct2:
            # Show estimated threshold from histogram data if available, else from metadata
            hist_data = get_state("csv_crop_histogram_data")
            if hist_data and "percentiles" in hist_data:
                pcts = hist_data["percentiles"]
                if threshold_percentile >= 99.0:
                    p99 = pcts.get("p99", 0)
                    p999 = pcts.get("p99.9", 0)
                    est_thr = p99 + (p999 - p99) * (threshold_percentile - 99.0) / 0.9
                elif threshold_percentile >= 95.0:
                    p95 = pcts.get("p95", 0)
                    p99 = pcts.get("p99", 0)
                    est_thr = p95 + (p99 - p95) * (threshold_percentile - 95.0) / 4.0
                elif threshold_percentile >= 90.0:
                    p90 = pcts.get("p90", 0)
                    p95 = pcts.get("p95", 0)
                    est_thr = p90 + (p95 - p90) * (threshold_percentile - 90.0) / 5.0
                else:
                    p50 = pcts.get("p50", 0)
                    p90 = pcts.get("p90", 0)
                    est_thr = p50 + (p90 - p50) * (threshold_percentile - 50.0) / 40.0
                st.metric("Est. Threshold", f"{est_thr:.0f}")
            elif channel_stats and roi_channel < len(channel_stats):
                stats = channel_stats[roi_channel]
                p99 = stats.get("p99", 0)
                p999 = stats.get("p99.9", 0)
                if threshold_percentile >= 99.0:
                    est_thr = p99 + (p999 - p99) * (threshold_percentile - 99.0) / 0.9
                else:
                    est_thr = stats.get("mode", 0) + (p99 - stats.get("mode", 0)) * (threshold_percentile - 50) / 49
                st.metric(
                    "Est. Threshold", f"{est_thr:.0f}", help="From metadata (generate histogram for accurate value)"
                )

    # Manual intensity input
    elif threshold_mode == "Manual Intensity":
        col_man1, col_man2 = st.columns([2, 1])
        with col_man1:
            current_manual = float(get_param(params, "crop_threshold_manual", 150.0))
            manual_threshold = st.number_input(
                "Threshold Intensity",
                min_value=0.0,
                max_value=65535.0,
                value=current_manual,
                step=10.0,
                key="csv_crop_threshold_manual_input",
                help="Pixels above this intensity are considered foreground",
            )
            if manual_threshold != current_manual:
                set_param("crop_threshold_manual", str(manual_threshold))
        with col_man2:
            if channel_stats and roi_channel < len(channel_stats):
                stats = channel_stats[roi_channel]
                mode_val = stats.get("mode", 100)
                st.caption(f"Suggested: {mode_val + 30:.0f} to {mode_val + 100:.0f}")

    # Scene selector for multi-scene files (CSV mode)
    num_scenes = meta.get("num_scenes", 1)
    if num_scenes > 1:
        scene_names_list = meta.get("scene_names", [f"Scene {i}" for i in range(num_scenes)])
        csv_crop_scene = st.selectbox(
            "Scene to Crop",
            options=list(range(num_scenes)),
            format_func=lambda x: scene_names_list[x] if x < len(scene_names_list) else f"Scene {x}",
            index=min(selected_scene, num_scenes - 1),
            key="csv_crop_scene_select",
            help="Select which scene to calculate crop for and generate histogram",
        )
    else:
        csv_crop_scene = selected_scene

    # Histogram button and display
    st.markdown("---")
    hist_col1, hist_col2 = st.columns([1, 3])
    with hist_col1:
        show_histogram = st.button(
            "Show Histogram",
            key="csv_show_crop_histogram",
            help="Generate intensity histogram for the selected channel",
        )

    # Auto-regenerate when scene changes so ROI image stays in sync
    csv_hist_data = get_state("csv_crop_histogram_data")
    csv_scene_changed = csv_hist_data is not None and csv_hist_data.get("scene_idx") != csv_crop_scene

    if show_histogram or csv_scene_changed or csv_hist_data is not None:
        if show_histogram or csv_scene_changed:
            _generate_crop_histogram_data(
                file_path=file_path,
                crop_tp=crop_tp,
                crop_ch=roi_channel,
                scene_idx=csv_crop_scene,
                channel_names=channel_names,
                apply_br=apply_br,
                meta_channels=meta_channels,
                state_key="csv_crop_histogram_data",
                log_prefix="HISTOGRAM-CSV",
            )
        _display_crop_histogram(
            state_key="csv_crop_histogram_data",
            channel_names=channel_names,
            plotly_key="csv_crop_histogram_plotly",
        )

    st.markdown("---")

    # Buttons row: Test on this file, Apply to all files
    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        test_crop_clicked = st.button("Test Crop (This File)", key="csv_calc_crop_btn")
    with btn_col2:
        apply_all_clicked = st.button("Apply to All Files", key="csv_crop_all_btn", type="primary")

    if apply_all_clicked:
        calculate_crop_for_all_files(params)
        st.rerun()

    if test_crop_clicked:
        with st.spinner("Calculating..."):
            try:
                from bfs2.preprocessing.crop import calculate_test_crop_coords, remove_zero_padded_borders

                crop_ch = roi_channel  # Use selected channel

                # Use the unified function that handles both local and remote ND2 files
                vol = get_cached_zstack_for_crop(file_path, crop_tp, crop_ch, csv_crop_scene)
                if vol is not None:
                    # Read additional channels for Z-extent detection
                    z_extra_vols = []
                    for z_ch in z_detect_channels:
                        if z_ch != crop_ch:
                            z_vol = get_cached_zstack_for_crop(file_path, crop_tp, z_ch, csv_crop_scene)
                            if z_vol is not None:
                                z_extra_vols.append(z_vol)

                    # Remove zero-padded borders if enabled
                    zero_padding_offset = (0, 0, 0)
                    if remove_zero_padding:
                        vol, zero_padding_offset, _ = remove_zero_padded_borders(vol)
                        st.info(f"Removed zero-padding with offset: {zero_padding_offset}")
                        # Apply same border removal to extra Z volumes
                        trimmed = []
                        for zv in z_extra_vols:
                            zv_trimmed, _, _ = remove_zero_padded_borders(zv)
                            trimmed.append(zv_trimmed)
                        z_extra_vols = trimmed

                    # Apply per-channel BR subtraction if enabled
                    if apply_br:
                        br_path_val = get_state("br_path_input", "")
                        if br_path_val:
                            try:
                                from bfs2.preprocessing.black_reference import (
                                    subtract_black_reference_inplace,
                                )

                                br_map = _get_cached_br_channel_map(br_path_val)
                                vol_shape = (vol.shape[1], vol.shape[2])

                                # Primary channel — matched by channel name
                                br_img = _get_br_for_channel(br_map, crop_ch, meta_channels, vol_shape)
                                if br_img is not None:
                                    vol = subtract_black_reference_inplace(vol, br_img)
                                    print(f"[CROP] BR subtracted for primary ch {crop_ch}")

                                # Extra Z-detection channels — each gets its own matched BR
                                extra_ch_indices = [zc for zc in z_detect_channels if zc != crop_ch]
                                for idx, zv in enumerate(z_extra_vols):
                                    z_ch_idx = extra_ch_indices[idx] if idx < len(extra_ch_indices) else crop_ch
                                    br_z = _get_br_for_channel(br_map, z_ch_idx, meta_channels, vol_shape)
                                    if br_z is not None:
                                        z_extra_vols[idx] = subtract_black_reference_inplace(zv, br_z)
                                        print(f"[CROP] BR subtracted for extra Z ch {z_ch_idx}")

                                print(
                                    f"[CROP] Per-channel BR from {Path(br_path_val).name} "
                                    f"(channels: {list(br_map.keys())})"
                                )
                            except Exception as e:
                                st.warning(f"BR subtraction failed: {e}")
                        else:
                            st.warning("BR subtraction enabled but no BR path set.")

                    crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
                        vol,
                        crop_percentage=crop_percentage,
                        crop_xy_only=crop_xy_only,
                        params=params,
                        z_extra_volumes=z_extra_vols or None,
                    )

                    # Adjust coords if zero-padding was removed
                    if remove_zero_padding:
                        crop_coords = (
                            crop_coords[0] + zero_padding_offset[0],
                            crop_coords[1] + zero_padding_offset[0],
                            crop_coords[2] + zero_padding_offset[1],
                            crop_coords[3] + zero_padding_offset[1],
                            crop_coords[4] + zero_padding_offset[2],
                            crop_coords[5] + zero_padding_offset[2],
                        )

                    set_state("crop_coords", crop_coords)
                    set_state("crop_coords_scene", csv_crop_scene)
                    set_state("crop_coords_calculated", True)
                    z_min, z_max, y_min, y_max, x_min, x_max = crop_coords
                    st.success(f"Z[{z_min}:{z_max}] Y[{y_min}:{y_max}] X[{x_min}:{x_max}]")

                    # Update processing_parameters.csv with settings only (not per-file coords)
                    update_params_in_csv(
                        get_cached_params_csv_path(),
                        {
                            "crop_remove_zero_padding": str(remove_zero_padding).lower(),
                            "crop_roi_channel": str(roi_channel),
                            "crop_use_gpu": str(crop_use_gpu).lower(),
                        },
                    )

                    # Update dataset_paths dataframe with crop dimensions (per-file, CSV mode)
                    dataset_df = get_state("dataset_paths")
                    if dataset_df is not None:
                        for col in ["crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]:
                            if col not in dataset_df.columns:
                                dataset_df[col] = None
                        scene_mask = (dataset_df["path"] == file_path) & (
                            dataset_df["scene"].astype(int) == csv_crop_scene
                        )
                        if not scene_mask.any():
                            # Fallback: match by path only if scene column missing or no match
                            scene_mask = dataset_df["path"] == file_path
                        dataset_df.loc[scene_mask, "crop_z_min"] = z_min
                        dataset_df.loc[scene_mask, "crop_z_max"] = z_max
                        dataset_df.loc[scene_mask, "crop_y_min"] = y_min
                        dataset_df.loc[scene_mask, "crop_y_max"] = y_max
                        dataset_df.loc[scene_mask, "crop_x_min"] = x_min
                        dataset_df.loc[scene_mask, "crop_x_max"] = x_max
                        set_state("dataset_paths", dataset_df)

                        # Auto-save to CSV in paths_csv folder
                        csv_path = get_state("csv_filepath")
                        if csv_path:
                            dataset_df.to_csv(csv_path, index=False)
                            st.info(f"Saved crop coords to {Path(csv_path).name}")
                        st.rerun()
                else:
                    st.error("Could not load volume for crop calculation")
            except Exception as e:
                st.error(f"Failed: {e}")

    # Display stored crop coordinates (from session or from CSV) per scene
    dataset_df = get_state("dataset_paths")
    if dataset_df is not None and "crop_z_min" in dataset_df.columns:
        file_rows = dataset_df[dataset_df["path"] == file_path]
        has_scene_col = "scene" in dataset_df.columns
        has_scenes_col = "scenes" in dataset_df.columns
        coords_msgs = []
        for _, row in file_rows.iterrows():
            if pd.notna(row.get("crop_z_min")):
                # Use scenes column if available, otherwise fall back to scene index
                if has_scenes_col and pd.notna(row.get("scenes")):
                    scene_label = str(row["scenes"])
                elif has_scene_col:
                    scene_label = f"Scene {int(row.get('scene', 0))}"
                else:
                    scene_label = "Scene 0"
                z_min, z_max = int(row["crop_z_min"]), int(row["crop_z_max"])
                y_min, y_max = int(row["crop_y_min"]), int(row["crop_y_max"])
                x_min, x_max = int(row["crop_x_min"]), int(row["crop_x_max"])
                coords_msgs.append(f"{scene_label}: Z[{z_min}:{z_max}] Y[{y_min}:{y_max}] X[{x_min}:{x_max}]")
        if coords_msgs:
            st.info("Stored crop coordinates:\n" + "\n".join(coords_msgs))


def _calculate_crop_for_file(
    file_path: str,
    crop_tp: int,
    roi_channel: int,
    crop_percentage: int,
    crop_xy_only: bool,
    remove_zero_padding: bool,
    params: dict,
    scene_idx: int = 0,
    br_channel_map: dict | None = None,
    meta_channels: list[str] | None = None,
    z_detect_channels: list[int] | None = None,
) -> tuple[str, int, tuple | None, str | None]:
    """Calculate crop for a single file/scene. Returns (file_path, row_idx, crop_coords, error).

    Handles both local files (via BioImage) and remote ND2 files (via RemoteND2Reader).

    Parameters
    ----------
    scene_idx : int
        Scene index to read from the file (default 0).
    br_channel_map : dict or None
        Pre-loaded BR channel map {name: 2D array} for BR subtraction.
    meta_channels : list or None
        Channel names from metadata for BR matching (e.g. ["488", "640"]).
    z_detect_channels : list or None
        Channel indices for Z-extent detection. Extra channels beyond roi_channel
        will be read and passed to the crop function.
    """
    from bfs2.io.remote_file_utils import get_file_extension
    from bfs2.preprocessing.crop import calculate_test_crop_coords, remove_zero_padded_borders

    try:
        z_extra_vols = []

        # Use RemoteND2Reader for all ND2 files (local and remote) - much faster than BioImage
        if get_file_extension(file_path) == "nd2":
            from bfs2.io.remote_file_utils import RemoteND2Reader

            with RemoteND2Reader(file_path) as reader:
                vol = reader.read_zstack(t=crop_tp, c=roi_channel, s=scene_idx)

                # Read extra Z detection channels
                if z_detect_channels:
                    for z_ch in z_detect_channels:
                        if z_ch != roi_channel:
                            z_vol = reader.read_zstack(t=crop_tp, c=z_ch, s=scene_idx)
                            z_extra_vols.append(z_vol)
        else:
            # Non-ND2 files use BioImage
            bio = get_cached_bioimage(file_path, scene_idx)
            if bio is None:
                return (file_path, None, None, "Could not load file")

            lazy_vol = bio.get_image_dask_data("ZYX", T=crop_tp, C=roi_channel)
            vol = lazy_vol.compute()

            # Read extra Z detection channels
            if z_detect_channels:
                for z_ch in z_detect_channels:
                    if z_ch != roi_channel:
                        z_lazy = bio.get_image_dask_data("ZYX", T=crop_tp, C=z_ch)
                        z_extra_vols.append(z_lazy.compute())

        # Remove zero-padded borders if enabled
        zero_padding_offset = (0, 0, 0)
        if remove_zero_padding:
            vol, zero_padding_offset, _ = remove_zero_padded_borders(vol)
            trimmed = []
            for zv in z_extra_vols:
                zv_trimmed, _, _ = remove_zero_padded_borders(zv)
                trimmed.append(zv_trimmed)
            z_extra_vols = trimmed

        # Apply BR subtraction if BR map provided
        if br_channel_map and meta_channels is not None:
            from bfs2.preprocessing.black_reference import subtract_black_reference_inplace

            vol_shape = (vol.shape[1], vol.shape[2])

            # Primary channel
            br_img = _get_br_for_channel(br_channel_map, roi_channel, meta_channels, vol_shape)
            if br_img is not None:
                vol = subtract_black_reference_inplace(vol, br_img)

            # Extra Z-detection channels
            extra_ch_indices = [zc for zc in (z_detect_channels or []) if zc != roi_channel]
            for idx, zv in enumerate(z_extra_vols):
                z_ch_idx = extra_ch_indices[idx] if idx < len(extra_ch_indices) else roi_channel
                br_z = _get_br_for_channel(br_channel_map, z_ch_idx, meta_channels, vol_shape)
                if br_z is not None:
                    z_extra_vols[idx] = subtract_black_reference_inplace(zv, br_z)

        crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
            vol,
            crop_percentage=crop_percentage,
            crop_xy_only=crop_xy_only,
            params=params,
            z_extra_volumes=z_extra_vols or None,
        )

        # Adjust coords if zero-padding was removed
        if remove_zero_padding:
            crop_coords = (
                crop_coords[0] + zero_padding_offset[0],
                crop_coords[1] + zero_padding_offset[0],
                crop_coords[2] + zero_padding_offset[1],
                crop_coords[3] + zero_padding_offset[1],
                crop_coords[4] + zero_padding_offset[2],
                crop_coords[5] + zero_padding_offset[2],
            )

        return (file_path, None, crop_coords, None)

    except Exception as e:
        return (file_path, None, None, str(e))


def calculate_crop_for_all_files(params: dict, max_workers: int = 4) -> bool:
    """Calculate crop coordinates for all selected files in dataset_paths.

    Uses ThreadPoolExecutor for parallel processing.
    Returns True if all files were processed successfully.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    dataset_df = get_state("dataset_paths")
    if dataset_df is None or len(dataset_df) == 0:
        st.warning("No files loaded")
        return False

    # Get crop settings from params
    crop_enabled = str(get_param(params, "crop_enabled", "false")).lower() == "true"
    if not crop_enabled:
        st.info("Crop is not enabled")
        return False

    crop_percentage = int(get_param(params, "crop_percentage", 20))
    crop_xy_only = str(get_param(params, "crop_xy_only", "true")).lower() == "true"
    remove_zero_padding = str(get_param(params, "crop_remove_zero_padding", "false")).lower() == "true"
    roi_channel = int(get_param(params, "crop_roi_channel", get_state("nuclei_ch_idx", 0)))
    use_specific_tp = str(get_param(params, "crop_use_specific_timepoint", "false")).lower() == "true"
    crop_tp = int(get_param(params, "crop_timepoint", 0)) if use_specific_tp else 0

    # Pre-load BR channel map if BR subtraction is enabled
    apply_br = str(get_param(params, "crop_apply_br", "false")).lower() in ("true", "1", "yes")
    br_channel_map = None
    if apply_br:
        br_path = get_state("br_path_input", "") or get_param(params, "br_path", "")
        if br_path:
            try:
                br_channel_map = _get_cached_br_channel_map(br_path)
            except Exception as e:
                st.warning(f"Failed to load BR file for batch crop: {e}")

    # Get channel names from params for BR matching
    num_channels = int(get_param(params, "channel_count", 1))
    meta_channels = []
    for i in range(num_channels):
        ch_name = get_param(params, f"ch{i}_name", f"C{i}")
        meta_channels.append(ch_name if ch_name else f"C{i}")

    # Get Z detection channels from params
    z_chs_str = get_param(params, "crop_z_detect_channels", "")
    z_detect_channels = None
    if z_chs_str:
        try:
            z_detect_channels = [int(c.strip()) for c in str(z_chs_str).split(",") if c.strip()]
        except (ValueError, TypeError):
            z_detect_channels = None

    # Ensure crop columns exist
    for col in ["crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]:
        if col not in dataset_df.columns:
            dataset_df[col] = None

    # Get selected files
    selected_df = dataset_df[dataset_df["selected"]]
    if len(selected_df) == 0:
        st.warning("No files selected")
        return False

    total = len(selected_df)
    progress_bar = st.progress(0, text=f"Calculating crop coordinates (0/{total})...")

    # Build list of (row_idx, file_path, scene_idx) for processing
    # Each row in dataset_df represents a unique file+scene combination
    files_to_process = []
    for row_idx, row in selected_df.iterrows():
        file_path = row["path"]
        # Get scene index from row (default to 0 if not present)
        scene_idx = int(row.get("scene", 0)) if "scene" in row else 0
        files_to_process.append((row_idx, file_path, scene_idx))

    success_count = 0
    completed = 0
    errors = []

    # Process files in parallel using ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_row = {
            executor.submit(
                _calculate_crop_for_file,
                file_path,
                crop_tp,
                roi_channel,
                crop_percentage,
                crop_xy_only,
                remove_zero_padding,
                params,
                scene_idx,
                br_channel_map,
                meta_channels,
                z_detect_channels,
            ): row_idx
            for row_idx, file_path, scene_idx in files_to_process
        }

        # Collect results as they complete
        for future in as_completed(future_to_row):
            row_idx = future_to_row[future]
            completed += 1
            progress_bar.progress(completed / total, text=f"Calculating crop coordinates ({completed}/{total})...")

            try:
                file_path, _, crop_coords, error = future.result()

                if error:
                    errors.append(f"{Path(file_path).name}: {error}")
                elif crop_coords:
                    z_min, z_max, y_min, y_max, x_min, x_max = crop_coords
                    dataset_df.loc[row_idx, "crop_z_min"] = z_min
                    dataset_df.loc[row_idx, "crop_z_max"] = z_max
                    dataset_df.loc[row_idx, "crop_y_min"] = y_min
                    dataset_df.loc[row_idx, "crop_y_max"] = y_max
                    dataset_df.loc[row_idx, "crop_x_min"] = x_min
                    dataset_df.loc[row_idx, "crop_x_max"] = x_max
                    success_count += 1

            except Exception as e:
                errors.append(f"Row {row_idx}: {e}")

    progress_bar.empty()
    set_state("dataset_paths", dataset_df)

    # Show any errors
    if errors:
        with st.expander(f"{len(errors)} files had errors", expanded=False):
            for err in errors:
                st.warning(err)

    # Auto-save to CSV - create new file if none exists
    csv_path = get_state("csv_filepath")
    if not csv_path:
        # Create new CSV path with timestamp (use cached project root for consistency)
        project_root = Path(get_state("project_root", "project"))
        paths_csv_dir = project_root / "paths_csv"
        paths_csv_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = str(paths_csv_dir / f"file_paths_{timestamp}.csv")
        set_state("csv_filepath", csv_path)

    dataset_df.to_csv(csv_path, index=False)
    st.success(f"Calculated crop for {success_count}/{total} files. Saved to {Path(csv_path).name}")

    return success_count == total


def render_image_preview(file_path: str, params: dict, meta: dict):
    """Render image preview with preloading for instant display."""
    if not BIOIO_AVAILABLE or not PIL_AVAILABLE:
        st.info("Preview requires bioio and Pillow")
        return

    st.markdown("#### Image Preview")

    # Preview controls
    col1, col2 = st.columns(2)

    with col1:
        # Scene selector
        scenes = meta.get("scenes", [])
        if len(scenes) > 1:
            scene_opts = [f"{i}: {name}" for i, name in enumerate(scenes)]
            scene_sel = st.selectbox("Scene", scene_opts, 0, key="preview_scene")
            preview_scene = int(scene_sel.split(":")[0])
        else:
            preview_scene = 0

        # Timepoint
        num_tp = meta.get("num_timepoints", 1)
        # Pre-set default only on first render to prevent button-click resets
        if "preview_tp" not in st.session_state:
            st.session_state["preview_tp"] = 1
        preview_tp_display = int(st.number_input("Timepoint", 1, max(1, num_tp), key="preview_tp"))
        preview_tp = preview_tp_display - 1  # 0-based for file reading

    with col2:
        # Z mode - includes GPU option for testing performance
        gpu_status = " (GPU available)" if HAS_CUPY else " (GPU unavailable)"
        z_mode = st.selectbox(
            "Z Display",
            ["Single Slice", "Max Projection", f"Max Projection (GPU){gpu_status}"],
            0,
            key="preview_z_mode",
            help="GPU option uses CuPy for GPU-accelerated max projection",
        )

        # Z slice - use mid-Z from crop region if available
        if z_mode == "Single Slice":
            num_z = meta.get("num_z", 1)

            # Calculate default Z: use crop region center if available
            default_z = num_z // 2
            crop_coords_for_z = None

            # First check dataset dataframe for scene-specific crop coords (most reliable)
            dataset_df = get_state("dataset_paths")
            if dataset_df is not None and "crop_z_min" in dataset_df.columns:
                scene_row = dataset_df[(dataset_df["path"] == file_path) & (dataset_df["scene"] == preview_scene)]
                if len(scene_row) > 0 and pd.notna(scene_row.iloc[0].get("crop_z_min")):
                    row = scene_row.iloc[0]
                    crop_coords_for_z = (
                        int(row["crop_z_min"]),
                        int(row["crop_z_max"]),
                        int(row["crop_y_min"]),
                        int(row["crop_y_max"]),
                        int(row["crop_x_min"]),
                        int(row["crop_x_max"]),
                    )

            # Fallback to session state only if it matches current scene
            if crop_coords_for_z is None and get_state("crop_coords_calculated"):
                if get_state("crop_coords_scene", -1) == preview_scene:
                    crop_coords_for_z = get_state("crop_coords")

            # Use crop region center Z if available
            if crop_coords_for_z:
                z_min, z_max = crop_coords_for_z[0], crop_coords_for_z[1]
                default_z = (z_min + z_max) // 2
                # Update session state to reflect crop-based Z
                if "preview_z" not in st.session_state or st.session_state.get("preview_z_auto_updated") != (
                    z_min,
                    z_max,
                ):
                    st.session_state["preview_z"] = default_z
                    st.session_state["preview_z_auto_updated"] = (z_min, z_max)

            preview_z = int(
                st.number_input(
                    "Z Slice",
                    0,
                    max(0, num_z - 1),
                    default_z,
                    key="preview_z",
                    help=f"Mid-Z from crop: {default_z}" if crop_coords_for_z else None,
                )
            )
        else:
            # Max projection modes: -1 for CPU, -2 for GPU
            preview_z = -2 if "GPU" in z_mode else -1

    # Channel checkboxes — use session state to persist across st.rerun()
    # Default: check fluorescence channels (skip Dummy/TL/BF)
    st.markdown("**Channels:**")
    channels = meta.get("channels", [])
    num_ch = meta.get("num_channels", 1)
    skip_names = {"dummy", "tl", "bf", "brightfield", "dic"}
    ch_cols = st.columns(min(num_ch, 3))
    selected_channels = []
    for ch_idx in range(num_ch):
        cb_key = f"prev_ch_{ch_idx}"
        # Only set default if key doesn't exist yet (first render)
        if cb_key not in st.session_state:
            ch_name_lower = channels[ch_idx].lower() if ch_idx < len(channels) else ""
            st.session_state[cb_key] = ch_name_lower not in skip_names
        with ch_cols[ch_idx % 3]:
            ch_name = channels[ch_idx] if ch_idx < len(channels) else f"Ch{ch_idx}"
            if st.checkbox(ch_name, key=cb_key):
                selected_channels.append(ch_idx)

    if not selected_channels:
        st.warning("Select at least one channel")
        return

    # z_param: -1 for CPU max proj, -2 for GPU max proj, >= 0 for single slice
    z_param = preview_z  # preview_z is already set to -1 or -2 for max proj modes
    nd2_mode = get_state("nd2_reader_mode") or "nd2_direct"  # Get mode here - threads can't access session state

    # Button row
    btn_col1, btn_col2 = st.columns(2)

    with btn_col1:
        load_clicked = st.button("Load Preview", key="load_preview_btn", type="primary")

    # Auto-update preview when parameters change (e.g., timepoint slider)
    # Check if stored preview_info matches current parameters
    preview_info = st.session_state.get("preview_info", {})
    auto_update = "preview_image" in st.session_state and (
        preview_info.get("path") != file_path
        or preview_info.get("tp") != preview_tp
        or preview_info.get("channels") != selected_channels
        or preview_info.get("z") != preview_z
        or preview_info.get("scene", 0) != preview_scene
    )
    if auto_update:
        print(
            f"[PREVIEW] Auto-updating: T={preview_tp}, channels={selected_channels}, z={z_param}, scene={preview_scene}"
        )

    if load_clicked or auto_update:
        t_start = time.perf_counter()
        channel_images = []
        crop_enabled = str(get_param(params, "crop_enabled", "false")).lower() == "true"

        # Get crop coords for the CURRENT scene from dataframe first, then session state
        crop_coords = None

        # First check dataframe for scene-specific crop coords (most reliable)
        dataset_df = get_state("dataset_paths")
        if dataset_df is not None and "crop_z_min" in dataset_df.columns:
            # Filter by BOTH path AND scene
            scene_row = dataset_df[(dataset_df["path"] == file_path) & (dataset_df["scene"] == preview_scene)]
            if len(scene_row) > 0 and pd.notna(scene_row.iloc[0].get("crop_z_min")):
                row = scene_row.iloc[0]
                crop_coords = (
                    int(row["crop_z_min"]),
                    int(row["crop_z_max"]),
                    int(row["crop_y_min"]),
                    int(row["crop_y_max"]),
                    int(row["crop_x_min"]),
                    int(row["crop_x_max"]),
                )
                print(f"[PREVIEW] Using crop coords for scene {preview_scene}: Z[{crop_coords[0]}:{crop_coords[1]}]")

        # Fallback to session state only if it matches current scene
        if crop_coords is None and get_state("crop_coords_calculated"):
            # Check if session state crop is for current scene
            last_crop_scene = get_state("crop_coords_scene", -1)
            if last_crop_scene == preview_scene:
                crop_coords = get_state("crop_coords")
                print(f"[PREVIEW] Using session state crop coords for scene {preview_scene}")

        # Load all channels in parallel for better performance
        channel_data = get_preview_slices_parallel(
            file_path, preview_tp, selected_channels, z_param, preview_scene, nd2_reader_mode=nd2_mode
        )

        # Apply per-channel BR subtraction to preview if enabled
        preview_apply_br = str(get_param(params, "crop_apply_br", "false")).lower() == "true"
        if preview_apply_br:
            br_path_val = get_state("br_path_input", "")
            if br_path_val:
                try:
                    import cv2

                    # Load all BR channels (no filter) — user may switch preview
                    # channels freely and BR file only has 2-3 channels anyway
                    br_map = _get_cached_br_channel_map(br_path_val)
                    for ch_idx in list(channel_data.keys()):
                        if channel_data[ch_idx] is not None:
                            slice_data = channel_data[ch_idx]
                            br_img = _get_br_for_channel(
                                br_map, ch_idx, channels, (slice_data.shape[0], slice_data.shape[1])
                            )
                            if br_img is not None:
                                channel_data[ch_idx] = cv2.subtract(slice_data, br_img)
                except Exception as e:
                    print(f"[PREVIEW] BR subtraction failed: {e}")

        for ch in selected_channels:
            img_2d = channel_data.get(ch)
            if img_2d is None:
                st.error(f"Failed to load channel {ch}")
                continue
            if crop_enabled and crop_coords:
                z_min, z_max, y_min, y_max, x_min, x_max = crop_coords
                img_2d = img_2d[y_min:y_max, x_min:x_max]
            channel_images.append(img_2d)

        if not channel_images:
            st.error("No images loaded")
            return

        # Create display image with modal stretch for better contrast
        # Modal stretch subtracts camera offset (mode) to enhance low-signal fluorescence
        if len(channel_images) == 1:
            pil_img = Image.fromarray(normalize_to_8bit(channel_images[0], modal_stretch=True), mode="L")
        else:
            h, w = channel_images[0].shape
            rgb_img = np.zeros((h, w, 3), dtype=np.uint8)
            for i, ch_img in enumerate(channel_images[:3]):
                rgb_img[:, :, i] = normalize_to_8bit(ch_img, modal_stretch=True)
            pil_img = Image.fromarray(rgb_img, mode="RGB")

        st.session_state["preview_image"] = pil_img
        st.session_state["preview_info"] = {
            "path": file_path,
            "tp": preview_tp,
            "channels": selected_channels,
            "z_mode": z_mode,
            "z": preview_z,
            "scene": preview_scene,
            "cropped": crop_enabled and crop_coords,
        }

        elapsed = (time.perf_counter() - t_start) * 1000
        crop_str = " (Cropped)" if crop_enabled and crop_coords else ""
        z_str = "MaxGPU" if "GPU" in z_mode else ("Max" if "Max" in z_mode else f"Z={preview_z}")
        st.image(
            pil_img, caption=f"T={preview_tp_display}, {len(selected_channels)}ch, {z_str}{crop_str}", width="stretch"
        )
        st.caption(f"Loaded in {elapsed:.0f}ms")

    elif "preview_image" in st.session_state:
        info = st.session_state.get("preview_info", {})
        crop_str = " (Cropped)" if info.get("cropped") else ""
        z_mode_info = info.get("z_mode", "")
        z_str = "MaxGPU" if "GPU" in z_mode_info else ("Max" if "Max" in z_mode_info else f"Z={info.get('z', 0)}")
        st.image(
            st.session_state["preview_image"],
            caption=f"T={info.get('tp', 0)}, {len(info.get('channels', []))}ch, {z_str}{crop_str}",
            width="stretch",
        )

    # Save preview and open in viewer
    if "preview_image" in st.session_state:
        with btn_col2:
            if st.button("Open in Viewer", key="open_preview_btn"):
                import os
                import platform
                import subprocess

                info = st.session_state.get("preview_info", {})
                # Get source filename
                source_path = info.get("path", "")
                source_name = Path(source_path).stem if source_path else "preview"
                # Build descriptive filename
                crop_str = "_cropped" if info.get("cropped") else ""
                z_mode_info = info.get("z_mode", "")
                z_str = (
                    "MaxProjGPU"
                    if "GPU" in z_mode_info
                    else ("MaxProj" if "Max" in z_mode_info else f"Z{info.get('z', 0)}")
                )
                filename = f"{source_name}_T{info.get('tp', 0)}_{z_str}{crop_str}.png"

                # Save to project previews folder
                project_root = Path(get_state("project_root", "project"))
                previews_dir = project_root / "previews"
                previews_dir.mkdir(parents=True, exist_ok=True)
                save_path = previews_dir / filename

                st.session_state["preview_image"].save(str(save_path), format="PNG")
                st.session_state["last_saved_preview"] = str(save_path)

                # Open with system default viewer
                try:
                    if platform.system() == "Windows":
                        os.startfile(str(save_path))
                    elif platform.system() == "Darwin":  # macOS
                        subprocess.run(["open", str(save_path)], check=True)
                    else:  # Linux
                        subprocess.run(["xdg-open", str(save_path)], check=True)
                    st.success(f"Opened: {filename}")
                except Exception as e:
                    st.warning(f"Saved to: {save_path}")
                    st.caption(f"Could not auto-open: {e}")


def render_directory_scan_mode(directory: str, params: dict):
    """Render UI when a directory is selected."""
    cached_dir = get_state("scanned_directory")
    dataset_paths = get_state("dataset_paths")

    if cached_dir != directory or dataset_paths is None:
        if st.button("Scan Directory", key="scan_dir_btn", type="primary"):
            with st.spinner("Scanning..."):
                dataset_df = scan_directory_for_files(directory)
                set_state("dataset_paths", dataset_df)
                set_state("scanned_directory", directory)
                # Save to {project_root}/paths_csv/ with timestamp (use cached project root)
                project_root = Path(get_state("project_root", "project"))
                paths_csv_dir = project_root / "paths_csv"
                paths_csv_dir.mkdir(parents=True, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                csv_path = paths_csv_dir / f"file_paths_{timestamp}.csv"
                dataset_df.to_csv(csv_path, index=False)
                set_state("csv_filepath", str(csv_path))
                st.success(f"Found {len(dataset_df)} files. Saved to {csv_path.name}")
                st.rerun()
        return

    st.success(f"Scanned: {len(dataset_paths)} files")
    if st.button("Rescan", key="rescan_btn"):
        set_state("scanned_directory", None)
        set_state("dataset_paths", None)
        st.rerun()

    render_file_table(dataset_paths, params)


def render_csv_mode(params: dict):
    """Render UI for CSV batch processing mode."""
    # Get paths_csv directory from project root
    project_root = Path(get_state("project_root", "project"))
    paths_csv_dir = project_root / "paths_csv"

    # Option 1: Browse existing CSV files in paths_csv folder
    st.markdown("**Load from paths_csv folder:**")
    existing_csvs = []
    if paths_csv_dir.exists():
        existing_csvs = sorted(paths_csv_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)

    if existing_csvs:
        csv_options = ["(Select a file)"] + [f.name for f in existing_csvs]
        selected_csv = st.selectbox(
            "Select existing file paths CSV",
            options=csv_options,
            key="browse_paths_csv",
            help=f"CSV files from {paths_csv_dir}",
        )
        if selected_csv != "(Select a file)":
            selected_path = paths_csv_dir / selected_csv
            if st.button("Load Selected CSV", key="load_selected_csv_btn"):
                try:
                    df = pd.read_csv(selected_path)
                    # Validate it's a file paths CSV
                    if "File Path" in df.columns:
                        df = df.rename(columns={"File Path": "path"})
                    if "path" not in df.columns:
                        st.error(
                            f"Invalid file paths CSV. Must have 'path' or 'File Path' column. Found: {list(df.columns)[:5]}..."
                        )
                    else:
                        for col, default in [
                            ("selected", True),
                            ("scenes", "all"),
                            ("tp_start", ""),
                            ("tp_end", ""),
                            ("channels", ""),
                        ]:
                            if col not in df.columns:
                                df[col] = default
                        if "valid" not in df.columns:
                            df["valid"] = df["path"].apply(lambda p: is_url_path(str(p)) or safe_path_exists(str(p)))
                        set_state("dataset_paths", df)
                        set_state("csv_filepath", str(selected_path))
                        set_param("raw", str(selected_path))
                        set_param("file_list_csv", str(selected_path))
                        # Clear stale metadata caches from previous batch
                        clear_file_caches()
                        # Restore br_path from CSV if present
                        if "br_path" in df.columns and len(df) > 0:
                            br_path_val = df["br_path"].iloc[0]
                            if pd.notna(br_path_val) and str(br_path_val).strip():
                                set_state("br_path_input", str(br_path_val))
                        st.success(f"Loaded {len(df)} paths from {selected_csv}")
                        st.rerun()
                except Exception as e:
                    st.error(f"Failed to load: {e}")
    else:
        st.caption(f"No CSV files found in {paths_csv_dir}")

    st.markdown("---")
    st.markdown("**Or upload a new file paths CSV:**")

    # Option 2: Upload new CSV
    csv_file = st.file_uploader(
        "Upload CSV with file paths",
        type=["csv"],
        key="csv_uploader",
        help="CSV must have 'path' or 'File Path' column containing file paths to process",
    )

    if csv_file:
        upload_key = f"csv_{csv_file.name}_{csv_file.size}"
        if not get_state(upload_key):
            try:
                df = pd.read_csv(csv_file)

                # Validate this is a file paths CSV (must have path or File Path column)
                if "File Path" in df.columns:
                    df = df.rename(columns={"File Path": "path"})
                if "path" not in df.columns:
                    st.error(
                        f"Invalid file paths CSV. Must have 'path' or 'File Path' column. "
                        f"Found columns: {list(df.columns)[:5]}..."
                    )
                    return

                for col, default in [
                    ("selected", True),
                    ("scenes", "all"),
                    ("tp_start", ""),
                    ("tp_end", ""),
                    ("channels", ""),
                ]:
                    if col not in df.columns:
                        df[col] = default
                if "valid" not in df.columns:
                    df["valid"] = df["path"].apply(lambda p: is_url_path(str(p)) or safe_path_exists(str(p)))
                set_state("dataset_paths", df)
                set_state(upload_key, True)

                # Clear stale metadata caches from previous batch
                clear_file_caches()

                # Save the uploaded CSV to project directory and store path
                paths_csv_dir.mkdir(parents=True, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                saved_csv_path = paths_csv_dir / f"file_list_{timestamp}.csv"
                df.to_csv(saved_csv_path, index=False)
                set_state("csv_filepath", str(saved_csv_path))

                # Restore br_path from CSV if present
                if "br_path" in df.columns and len(df) > 0:
                    br_path_val = df["br_path"].iloc[0]
                    if pd.notna(br_path_val) and str(br_path_val).strip():
                        set_state("br_path_input", str(br_path_val))

                # Set raw param to the saved CSV path for pipeline reference
                set_param("raw", str(saved_csv_path))
                set_param("file_list_csv", str(saved_csv_path))

                st.success(f"Loaded {len(df)} paths. Saved to {saved_csv_path.name}")
            except Exception as e:
                st.error(f"Failed: {e}")
                return

    dataset_df = get_state("dataset_paths")
    if dataset_df is not None and len(dataset_df) > 0:
        render_file_table(dataset_df, params)


def render_file_table(df: pd.DataFrame, params: dict):
    """Render editable file table."""
    st.markdown("**Files:**")

    btn_cols = st.columns([1, 1, 1, 1, 1, 1])
    with btn_cols[0]:
        if st.button("Select All", key="sel_all"):
            df["selected"] = True
            set_state("dataset_paths", df)
            st.rerun()
    with btn_cols[1]:
        if st.button("Deselect All", key="desel_all"):
            df["selected"] = False
            set_state("dataset_paths", df)
            st.rerun()
    with btn_cols[2]:
        if st.button("Validate", key="validate"):
            df["valid"] = df["path"].apply(lambda p: is_url_path(str(p)) or safe_path_exists(str(p)))
            set_state("dataset_paths", df)
            st.rerun()
    with btn_cols[3]:
        crop_enabled = str(get_param(params, "crop_enabled", "false")).lower() == "true"
        if st.button(
            "Crop All",
            key="crop_all_btn",
            disabled=not crop_enabled,
            help="Calculate crop coordinates for all selected files (enable crop first)",
        ):
            calculate_crop_for_all_files(params)
            st.rerun()
    with btn_cols[4]:
        if st.button("Save CSV", key="file_table_save_csv_btn"):
            # Save to {project_root}/paths_csv/ with datetime stamp (use cached project root)
            project_root = Path(get_state("project_root", "project"))
            paths_csv_dir = project_root / "paths_csv"
            paths_csv_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            csv_path = paths_csv_dir / f"file_paths_{timestamp}.csv"
            df.to_csv(csv_path, index=False)
            set_state("csv_filepath", str(csv_path))
            st.success(f"Saved to {csv_path.name}")

    # Display columns - include scene, br_path, and crop dimensions if present
    display_cols = ["selected", "path"]
    # Add scene column if present (for per-scene rows)
    if "scene" in df.columns:
        display_cols.append("scene")
    display_cols.extend(["scenes", "tp_start", "tp_end", "channels"])
    # Add br_path if present (for black reference path per file)
    if "br_path" in df.columns:
        display_cols.append("br_path")
    crop_cols = ["crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]
    for crop_col in crop_cols:
        if crop_col in df.columns:
            display_cols.append(crop_col)
    if "valid" in df.columns:
        display_cols.append("valid")
    display_df = df[[c for c in display_cols if c in df.columns]].copy()

    edited_df = st.data_editor(
        display_df,
        width="stretch",
        height=min(250, 50 + 35 * len(display_df)),
        disabled=["path", "valid", "scene"] + [c for c in crop_cols if c in df.columns],
        hide_index=True,
    )

    # Update if changed
    for col in edited_df.columns:
        if col in df.columns and not df[col].equals(edited_df[col]):
            df[col] = edited_df[col]
            set_state("dataset_paths", df)

    total, selected = len(df), df["selected"].sum()
    valid = df["valid"].sum() if "valid" in df.columns else total
    st.caption(f"{total} files | {selected} selected | {valid} valid")

    # File inspector with preview
    if selected > 0:
        st.markdown("---")
        valid_df = df[df["valid"]] if "valid" in df.columns else df
        if len(valid_df) > 0:
            # Build unique labels including scene for multi-scene files
            inspect_options = list(valid_df.index)
            inspect_labels = {}
            for idx, row in valid_df.iterrows():
                label = Path(row["path"]).name
                if "scene" in valid_df.columns and pd.notna(row.get("scene")):
                    label = f"{label} (S{int(row['scene'])})"
                inspect_labels[idx] = label

            # Split layout for file inspection
            left, right = st.columns([1, 1])

            with left:
                previous_selected_idx = get_state("csv_selected_idx")
                selected_idx = st.selectbox(
                    "Inspect",
                    inspect_options,
                    format_func=lambda i: inspect_labels.get(i, str(i)),
                    key="inspect_sel",
                )
                selected_path = valid_df.loc[selected_idx, "path"]
                selected_scene = (
                    int(valid_df.loc[selected_idx, "scene"])
                    if "scene" in valid_df.columns and pd.notna(valid_df.loc[selected_idx].get("scene"))
                    else 0
                )
                if selected_idx != previous_selected_idx:
                    set_state("csv_selected_idx", selected_idx)
                    set_state("csv_selected_path", selected_path)
                    set_state("csv_selected_scene", selected_scene)
                    # Clear caches when switching files/scenes in CSV mode
                    clear_file_caches()

                nd2_mode = get_state("nd2_reader_mode") or "nd2_direct"
                meta = get_cached_metadata(selected_path, nd2_mode)
                if meta:
                    set_state("bio_metadata", meta)

                    # Always update channel count and names from current file's metadata
                    channels = meta.get("channels", [])
                    num_channels = meta.get("num_channels", len(channels))
                    if num_channels > 0:
                        set_param("channel_count", str(num_channels))
                        # Build channel name map for BR matching
                        channel_name_map = {}
                        # Always overwrite channel names from metadata
                        for i, ch_name in enumerate(channels):
                            set_param(f"ch{i}_name", ch_name)
                            channel_name_map[f"C{i}"] = ch_name
                        # Store channel name map as JSON for BR batch processing
                        set_param("channel_name_map", json.dumps(channel_name_map))
                        # Clear extra channel names beyond current file's count
                        for i in range(num_channels, 4):
                            set_param(f"ch{i}_name", "")

                    # Auto-save voxel sizes and anisotropy
                    if "voxel_size_x_um" in meta and get_param(params, "voxel_xy_um", "") == "":
                        set_param("voxel_xy_um", str(meta["voxel_size_x_um"]))
                    if "voxel_size_z_um" in meta and get_param(params, "voxel_z_um", "") == "":
                        set_param("voxel_z_um", str(meta["voxel_size_z_um"]))
                    if "anisotropy_ratio" in meta:
                        current_aniso = get_param(params, "anisotropy_ratio", "")
                        if current_aniso == "" or current_aniso is None:
                            set_param("anisotropy_ratio", str(meta["anisotropy_ratio"]))

                    # Scene selector for this file (per-file scene selection)
                    n_scenes = meta.get("num_scenes", 1)
                    if n_scenes > 1:
                        render_scene_selector_csv(df, selected_path, meta, params)

                    with st.expander("Metadata"):
                        st.json(meta)
                    render_processing_params(meta, params, selected_path)
                    render_crop_settings_csv(selected_path, params, meta, selected_scene)

            with right:
                if meta:
                    render_image_preview(selected_path, params, meta)

    st.markdown("---")
    if st.button("Save & Mark Complete", key="mark_complete", type="primary"):
        from ..params import save_params_csv_simple

        # Re-sync channel metadata before saving
        sync_metadata_to_params()

        # Sync project_root from session state to params
        project_root = get_state("project_root", "project")
        set_param("project_root", str(project_root))

        # Ensure input_mode is saved
        input_mode = get_state("input_mode", "CSV File of Paths")
        set_param("input_mode", input_mode)

        # Always update raw and file_list_csv to current CSV path
        csv_filepath = get_state("csv_filepath", "")
        if csv_filepath:
            set_param("raw", csv_filepath)
            set_param("file_list_csv", csv_filepath)

        # Auto-calculate crop for all files if crop is enabled
        crop_enabled = str(get_param(params, "crop_enabled", "false")).lower() == "true"
        if crop_enabled:
            dataset_df = get_state("dataset_paths")
            if dataset_df is not None and len(dataset_df) > 0:
                # Check if any selected files are missing crop coordinates
                selected_df = dataset_df[dataset_df["selected"]]
                needs_crop = False
                if "crop_z_min" not in dataset_df.columns:
                    needs_crop = True
                elif selected_df["crop_z_min"].isna().any():
                    needs_crop = True

                if needs_crop:
                    with st.spinner("Calculating crop for all files..."):
                        calculate_crop_for_all_files(params)

        save_params_csv_simple()
        add_completed_stage("load_data")
        st.success("Parameters saved and Load Data stage complete")
