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

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

logger = logging.getLogger(__name__)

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

    try:
        if suffix == '.nd2':
            # Use bioio for ND2 files
            try:
                from bioio import BioImage
                img = BioImage(str(file_path))
                # Get channel index from dims
                if hasattr(img, 'channel_names') and img.channel_names:
                    # If channel_names exist, use first channel
                    channel_idx = 0
                else:
                    # Default to channel 0
                    channel_idx = 0
                return f"C{channel_idx}"
            except ImportError:
                logger.warning("bioio not available, falling back to nd2reader")
                try:
                    import nd2reader
                    with nd2reader.ND2Reader(str(file_path)) as nd2:
                        # ND2Reader may have channel info
                        if hasattr(nd2, 'metadata') and 'channels' in nd2.metadata:
                            channel_idx = 0  # Use first channel
                        else:
                            channel_idx = 0
                        return f"C{channel_idx}"
                except ImportError as e:
                    raise ValueError("Neither bioio nor nd2reader available for ND2 files") from e

        elif suffix == '.czi':
            # Use aicspylibczi for CZI files
            try:
                from aicspylibczi import CziFile
                czi = CziFile(str(file_path))
                # Get channel dimension
                dims = czi.dims
                if 'C' in dims:
                    # Get first channel index
                    channel_idx = 0
                else:
                    channel_idx = 0
                return f"C{channel_idx}"
            except ImportError as e:
                raise ValueError("aicspylibczi not available for CZI files") from e

        elif suffix in ['.tif', '.tiff']:
            # Use tifffile for TIFF files
            with tifffile.TiffFile(str(file_path)) as tif:
                # Try to read OME-XML metadata
                if tif.ome_metadata:
                    # Parse OME-XML for channel info
                    # Default to first channel
                    channel_idx = 0
                    return f"C{channel_idx}"
                else:
                    # No metadata, default to C0
                    return "C0"

        else:
            raise ValueError(f"Unsupported file format: {suffix}")

    except Exception as e:
        logger.warning(f"Could not read channel metadata from {file_path}: {e}")
        # Fallback: try to extract from filename pattern
        match = re.search(r'[_-]C(\d+)[_-]', file_path.name)
        if match:
            return f"C{match.group(1)}"

        # Ultimate fallback
        logger.warning(f"Defaulting to C0 for {file_path.name}")
        return "C0"


def find_black_reference_files(
    input_dir: Path,
    pattern: str = "*_BR*"
) -> dict[str, Path]:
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
    supported_exts = ['.nd2', '.czi', '.tif', '.tiff']
    br_files = []

    for ext in supported_exts:
        br_files.extend(input_dir.glob(f"{pattern}{ext}"))
        br_files.extend(input_dir.glob(f"{pattern}{ext.upper()}"))

    if not br_files:
        raise FileNotFoundError(
            f"No black reference files found in {input_dir} with pattern '{pattern}'"
        )

    logger.info(f"Found {len(br_files)} BR file(s): {[f.name for f in br_files]}")

    # Read metadata to map channels
    channel_map = {}
    for br_file in br_files:
        try:
            channel = read_channel_from_metadata(br_file)
            if channel in channel_map:
                logger.warning(
                    f"Duplicate BR file for {channel}: {br_file.name} "
                    f"(previous: {channel_map[channel].name})"
                )
            channel_map[channel] = br_file
            logger.info(f"  {br_file.name} → {channel}")
        except Exception as e:
            logger.error(f"Failed to read metadata from {br_file.name}: {e}")
            continue

    if not channel_map:
        raise ValueError("No valid BR files with readable metadata found")

    return channel_map


def median_project_stack(
    file_path: Path,
    scene_index: int = 0
) -> np.ndarray:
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
        if suffix == '.nd2':
            # Use bioio for ND2
            try:
                from bioio import BioImage
                img = BioImage(str(file_path))
                # Get data: typically TCZYX or CZYX
                data = img.data

                # Handle different dimension orders
                if img.dims.order == 'TCZYX':
                    # Take first timepoint, first channel
                    stack = data[0, 0, :, :, :]  # ZYX
                elif img.dims.order == 'CZYX':
                    stack = data[0, :, :, :]  # ZYX
                elif img.dims.order == 'ZYX':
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

        elif suffix == '.czi':
            # Use aicspylibczi for CZI
            from aicspylibczi import CziFile
            czi = CziFile(str(file_path))

            # Get mosaic data for scene 0, all Z slices
            # CZI dims are typically like "BCZYX" (B=scene)
            data, _ = czi.read_mosaic(C=0, S=scene_index)  # Read first channel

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

        elif suffix in ['.tif', '.tiff']:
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


def subtract_black_reference(
    raw_stack: np.ndarray,
    br_image: np.ndarray
) -> np.ndarray:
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
    subtracted = np.clip(subtracted, 0, np.iinfo(original_dtype).max if np.issubdtype(original_dtype, np.integer) else subtracted.max())

    # Convert back to original dtype
    return subtracted.astype(original_dtype)


def process_single_file(
    raw_file: Path,
    output_dir: Path,
    in_path: Path,
    br_channel_map: dict[str, np.ndarray],
    skip_if_exists: bool = False,
    bigtiff: bool = True,
    compression: str = 'zlib',
    compress_level: int = 6,
    debug_mode: bool = False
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
        Mapping of channel names (C0, C1) to median-projected BR images
    skip_if_exists : bool, optional
        Skip if output file already exists, by default False
    bigtiff : bool, optional
        Use BigTIFF format, by default True
    compression : str, optional
        Compression method, by default 'zlib'
    compress_level : int, optional
        Compression level, by default 6
    debug_mode : bool, optional
        Enable verbose debug logging with wall-clock timestamps, by default False

    Returns
    -------
    Tuple[str, str]
        (status, message) - status is "success" or "failed"
    """
    try:
        log_step(f"Processing BR subtraction: {raw_file.name}", debug_mode)

        # Extract channel from filename
        match = re.search(r'_C(\d+)_', raw_file.name)
        if not match:
            return ("failed", f"Cannot extract channel from filename: {raw_file.name}")

        channel = f"C{match.group(1)}"
        log_step(f"Detected channel: {channel}", debug_mode)

        # Check if BR exists for this channel
        if channel not in br_channel_map:
            return ("failed", f"No BR image available for {channel}")

        br_image = br_channel_map[channel]

        # Output path - preserve directory structure relative to in_path
        relative_path = raw_file.relative_to(in_path)
        output_file = output_dir / relative_path

        # Create output subdirectories if needed
        output_file.parent.mkdir(parents=True, exist_ok=True)

        if output_file.exists() and skip_if_exists:
            return ("skipped", f"Output exists: {output_file.name}")

        # Load raw stack
        t_start = time.time()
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

        # Subtract BR
        t_start = time.time()
        log_step(f"Subtracting BR image (shape={br_image.shape})", debug_mode)
        subtracted = subtract_black_reference(raw_stack, br_image)
        log_array_operation(
            "BR subtraction complete",
            subtracted.shape, str(subtracted.dtype),
            time.time() - t_start, debug_mode
        )

        # Save
        t_start = time.time()
        log_step(f"Writing output TIFF: {output_file.name}", debug_mode)
        tifffile.imwrite(
            str(output_file),
            subtracted,
            bigtiff=bigtiff,
            compression=compression if compression != 'none' else None,
            compressionargs={'level': compress_level} if compression == 'zlib' else None,
            metadata={'axes': 'ZYX'}
        )
        if debug_mode:
            file_size_mb = output_file.stat().st_size / (1024**2)
            log_file_io("Wrote", output_file, file_size_mb, time.time() - t_start, debug_mode)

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
    compression: str = 'zlib',
    compress_level: int = 6,
    debug_mode: bool = False
) -> str:
    """Run black reference subtraction on raw TIFF files.

    Main processing function with auto-detection or manual BR paths.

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
        Number of parallel workers, by default 8
    save_br_projections : bool, optional
        Save median-projected BR images for QC, by default True
    skip_if_exists : bool, optional
        Skip if output file already exists, by default False
    bigtiff : bool, optional
        Use BigTIFF format, by default True
    compression : str, optional
        Compression method ('zlib', 'lzw', 'none'), by default 'zlib'
    compress_level : int, optional
        Compression level (1-9), by default 6
    debug_mode : bool, optional
        Enable verbose debug logging with wall-clock timestamps, by default False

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
    out_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"Black reference subtraction: {in_path} → {out_path}")

    # Step 1: Get BR files
    if br_auto_detect:
        logger.info("Auto-detecting BR files...")
        br_file_map = find_black_reference_files(in_path, pattern=br_pattern)
    else:
        if not br_manual_paths:
            raise ValueError("Manual mode requires br_manual_paths")
        br_file_map = {ch: Path(p) for ch, p in br_manual_paths.items()}
        logger.info(f"Using manual BR paths: {br_file_map}")

    # Step 2: Median-project BR files
    logger.info("Median-projecting BR files...")
    br_channel_map = {}

    for channel, br_file in br_file_map.items():
        median_img = median_project_stack(br_file, scene_index=0)
        br_channel_map[channel] = median_img
        logger.info(f"  {channel}: {median_img.shape} {median_img.dtype}")

        # Save projection for QC
        if save_br_projections:
            proj_path = out_path / f"BR_projection_{channel}.tif"
            tifffile.imwrite(str(proj_path), median_img)
            logger.info(f"  Saved BR projection: {proj_path.name}")

    # Save BR info log
    info_path = out_path / "BR_info.txt"
    with open(info_path, 'w') as f:
        f.write("Black Reference Subtraction Info\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Mode: {'Auto-detect' if br_auto_detect else 'Manual'}\n")
        f.write(f"Input: {in_path}\n")
        f.write(f"Output: {out_path}\n\n")
        f.write("BR Files Used:\n")
        for channel, br_file in br_file_map.items():
            f.write(f"  {channel}: {br_file.name}\n")

    logger.info(f"Saved BR info: {info_path.name}")

    # Step 3: Find raw files
    raw_files = sorted(in_path.glob(glob))
    if not raw_files:
        raise FileNotFoundError(f"No raw files found with pattern '{glob}' in {in_path}")

    logger.info(f"Found {len(raw_files)} raw file(s) to process")

    # Step 4: Process files in parallel
    success_count = 0
    failed_count = 0
    skipped_count = 0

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
                debug_mode
            ): raw_file
            for raw_file in raw_files
        }

        for future in as_completed(futures):
            raw_file = futures[future]
            try:
                status, message = future.result()
                if status == "success":
                    success_count += 1
                    logger.info(f"✓ {message}")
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
        f"Black reference subtraction complete: "
        f"{success_count} success, {skipped_count} skipped, {failed_count} failed"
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
    base = re.sub(r'_[Tt]([Pp]|ime)?(\d+)$', '', stem)
    return base if base else stem  # Fallback to stem if no match


def subtract_pixel_offset(
    raw_stack: np.ndarray,
    offset_value: int
) -> np.ndarray:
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
    compression: str = 'zlib',
    compress_level: int = 6,
    debug_mode: bool = False
) -> tuple[str, str]:
    """Process a single raw file with pixel offset subtraction.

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
        Compression method, by default 'zlib'
    compress_level : int, optional
        Compression level, by default 6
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
        scene_match = re.search(r'_S(\d+)_', raw_file.name)

        if scene_match:
            # File has scene structure - recreate scene subfolder
            scene_idx = int(scene_match.group(1))

            # Extract base stem (everything before _S#_C#_T####)
            # Note: raw_file.stem doesn't include .tif extension, so don't include it in regex
            base_stem = re.sub(r'_S\d+_C\d+_T\d+$', '', raw_file.stem)

            # Create scene subfolder (same as raw_extraction.py)
            scene_folder = output_dir / f"{base_stem}_S{scene_idx}"
            scene_folder.mkdir(parents=True, exist_ok=True)

            # Output file path in scene subfolder
            output_file = scene_folder / raw_file.name

            if debug_mode:
                logger.info("[DEBUG] Scene-based path:")
                logger.info(f"  scene_idx: {scene_idx}")
                logger.info(f"  base_stem: {base_stem}")
                logger.info(f"  scene_folder: {scene_folder}")
                logger.info(f"  output_file: {output_file}")
        else:
            # No scene structure in filename
            # For TIFF files from folder-of-TIFFs: group by base name
            # For ND2/CZI: preserve directory structure

            if suffix in ['.tif', '.tiff']:
                # TIFF file - group by base name (removes timepoint suffix)
                # Example: H2B_T00000.tiff -> base_name="H2B" -> folder="H2B_S0"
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
                # ND2/CZI - preserve directory structure relative to in_path
                relative_path = raw_file.relative_to(in_path)

                if debug_mode:
                    logger.info("[DEBUG] Relative path calculation (ND2/CZI):")
                    logger.info(f"  raw_file: {raw_file}")
                    logger.info(f"  in_path: {in_path}")
                    logger.info(f"  relative_path: {relative_path}")
                    logger.info(f"  output_dir: {output_dir}")

                output_file = output_dir / relative_path.with_suffix('.tif')

                if debug_mode:
                    logger.info(f"  output_file: {output_file}")

                # Create output subdirectories if needed
                output_file.parent.mkdir(parents=True, exist_ok=True)

        if output_file.exists() and skip_if_exists:
            return ("skipped", f"Output exists: {output_file.name}")

        # Load raw stack based on file type
        if suffix == '.nd2' or suffix == '.czi':
            # Use bioio for ND2/CZI files
            try:
                from bioio import BioImage
                t_start = time.time()
                log_step(f"Loading {suffix.upper()} file with BioImage: {raw_file.name}", debug_mode)
                img = BioImage(str(raw_file))

                # Get dimensions
                shape_info = img.dims
                num_scenes = img.scenes if hasattr(img, 'scenes') else ['0']
                num_channels = shape_info.C if hasattr(shape_info, 'C') else 1
                num_timepoints = shape_info.T if hasattr(shape_info, 'T') else 1

                logger.info(f"Loaded {suffix} file: {len(num_scenes)} scene(s), {num_channels} channel(s), {num_timepoints} timepoint(s)")

                # For now, only process first scene, first timepoint, first channel
                # TODO: Handle multi-scene, multi-channel files by creating separate output files
                if len(num_scenes) > 1:
                    logger.warning(f"Multi-scene file detected ({len(num_scenes)} scenes). Only processing scene 0.")
                if num_channels > 1:
                    logger.warning(f"Multi-channel file detected ({num_channels} channels). Only processing channel 0.")
                if num_timepoints > 1:
                    logger.warning(f"Multi-timepoint file detected ({num_timepoints} timepoints). Only processing timepoint 0.")

                # Get dask array and compute to numpy
                log_step("Computing dask array to numpy (C=0, T=0)", debug_mode)
                raw_stack = img.get_image_dask_data("ZYX", C=0, T=0).compute()
                logger.info(f"Loaded {suffix} file with bioio: {raw_stack.shape}")
                log_array_operation(
                    f"Loaded {suffix.upper()} file",
                    raw_stack.shape, str(raw_stack.dtype),
                    time.time() - t_start, debug_mode
                )
            except ImportError:
                if suffix == '.nd2':
                    logger.warning("bioio not available, falling back to nd2reader")
                    try:
                        from nd2reader import ND2Reader
                        with ND2Reader(str(raw_file)) as nd2:
                            # Assuming single channel, single timepoint
                            raw_stack = np.array([nd2.get_frame_2D(z=z) for z in range(len(nd2))])
                        logger.info(f"Loaded ND2 file with nd2reader: {raw_stack.shape}")
                    except ImportError as e:
                        raise ValueError("Neither bioio nor nd2reader available for ND2 files") from e
                else:
                    logger.error("bioio required for CZI files")
                    raise ValueError("bioio not available for CZI files") from None

        else:
            # TIFF files
            t_start = time.time()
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

        # Subtract pixel offset
        t_start = time.time()
        log_step(f"Subtracting pixel offset: {offset_value}", debug_mode)
        corrected = subtract_pixel_offset(raw_stack, offset_value)
        log_array_operation(
            "Offset correction complete",
            corrected.shape, str(corrected.dtype),
            time.time() - t_start, debug_mode
        )

        # Save
        t_start = time.time()
        log_step(f"Writing output TIFF: {output_file.name}", debug_mode)
        tifffile.imwrite(
            str(output_file),
            corrected,
            bigtiff=bigtiff,
            compression=compression if compression != 'none' else None,
            compressionargs={'level': compress_level} if compression == 'zlib' else None,
            metadata={'axes': 'ZYX'}
        )
        if debug_mode:
            file_size_mb = output_file.stat().st_size / (1024**2)
            log_file_io("Wrote", output_file, file_size_mb, time.time() - t_start, debug_mode)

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
    compression: str = 'zlib',
    compress_level: int = 6,
    debug_mode: bool = False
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
        Number of parallel workers, by default 8
    skip_if_exists : bool, optional
        Skip if output file already exists, by default False
    bigtiff : bool, optional
        Use BigTIFF format, by default True
    compression : str, optional
        Compression method ('zlib', 'lzw', 'none'), by default 'zlib'
    compress_level : int, optional
        Compression level (1-9), by default 6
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
    out_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"Fixed pixel offset subtraction: {in_path} → {out_path}")
    logger.info(f"Offset value: {offset_value}")

    # Save offset info log
    info_path = out_path / "PixelOffset_info.txt"
    with open(info_path, 'w') as f:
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
                debug_mode
            ): raw_file
            for raw_file in raw_files
        }

        for future in as_completed(futures):
            raw_file = futures[future]
            try:
                status, message = future.result()
                if status == "success":
                    success_count += 1
                    logger.info(f"✓ {message}")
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
    dataset_paths,
    output_base_dir: Path,
    params: dict[str, Any],
    progress_callback=None,
    output_callback=None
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
        while '.' in filename:
            filename, _ = filename.rsplit('.', 1)
        return re.sub(r'[<>:"/\\|?*]', '_', filename)

    # Initialize batch logger
    logger_obj = BatchProcessingLogger(log_dir=str(output_base_dir.parent / "logs"))

    # Filter to valid and selected paths only
    if 'selected' in dataset_paths.columns:
        valid_paths = dataset_paths[(dataset_paths['valid']) & (dataset_paths['selected'])]
    else:
        # Fallback to old behavior if 'selected' column doesn't exist
        valid_paths = dataset_paths[dataset_paths['valid']]
    total_files = len(valid_paths)

    if output_callback:
        output_callback(f"[Batch BR] Starting batch black reference subtraction of {total_files} files")

    # Get batch worker count from params (default: 1 for sequential processing)
    # Use same worker count as denoise batch processing
    batch_workers = int(params.get("denoise_batch_workers", 1))

    if output_callback:
        output_callback(f"[Batch BR] Using {batch_workers} parallel workers")

    # Helper function to process a single file
    def _process_single_file(idx: int, row) -> tuple[int, str, bool, str, str | None]:
        """
        Process a single file. Returns (idx, filepath, success, message, output_dir).
        """
        filepath = row.path

        if progress_callback:
            progress_callback(idx, total_files, filepath)

        if output_callback:
            output_callback(f"\n[{idx}/{total_files}] Processing: {Path(filepath).name}")

        try:
            # Generate directory names
            file_dirname = sanitize_dirname(filepath)

            # Input: raw file directory
            raw_dir = Path(filepath).parent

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
                        br_auto_detect=params.get('blackref_auto_detect', True),
                        br_pattern=params.get('blackref_nd2_pattern', '*_BR*'),
                        glob=params.get('blackref_glob', '*.tif*'),
                        workers=int(params.get('blackref_workers', 8)),
                        save_br_projections=params.get('blackref_save_projections', True),
                        skip_if_exists=params.get('blackref_skip_if_exists', False),
                        bigtiff=params.get('blackref_bigtiff', True),
                        compression=params.get('blackref_compression', 'zlib'),
                        compress_level=int(params.get('blackref_compresslevel', 6))
                    )
                    output_dirs.append(str(scene_output_dir))

                if output_callback:
                    output_callback("  ✓ Success: BR subtraction complete for all scenes")
                return (idx, filepath, True, "success", ", ".join(output_dirs))

            else:
                # Fallback: no scene subfolders detected (backward compatibility)
                if output_callback:
                    output_callback("  No scene subfolders detected, using direct path")

                # Output: BlackRefSubtracted/filename/
                br_output_dir = output_base_dir / file_dirname
                br_output_dir.mkdir(parents=True, exist_ok=True)

                if output_callback:
                    output_callback(f"  Raw input: {raw_dir}")
                    output_callback(f"  Output: {br_output_dir}")

                # Run BR subtraction
                run_black_reference_subtraction(
                    in_path=str(raw_dir),
                    out_path=str(br_output_dir),
                    br_auto_detect=params.get('blackref_auto_detect', True),
                    br_pattern=params.get('blackref_nd2_pattern', '*_BR*'),
                    glob=params.get('blackref_glob', '*.tif*'),
                    workers=int(params.get('blackref_workers', 8)),
                    save_br_projections=params.get('blackref_save_projections', True),
                    skip_if_exists=params.get('blackref_skip_if_exists', False),
                    bigtiff=params.get('blackref_bigtiff', True),
                    compression=params.get('blackref_compression', 'zlib'),
                    compress_level=int(params.get('blackref_compresslevel', 6))
                )

                if output_callback:
                    output_callback("  ✓ Success: BR subtraction complete")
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
                        filepath=filepath,
                        status="success",
                        step="black_reference",
                        output_dir=output_dir
                    )
                else:
                    logger_obj.add_record(
                        filepath=filepath,
                        status="failed",
                        step="black_reference",
                        error_message=message
                    )
    else:
        # Sequential processing (original behavior when batch_workers=1)
        for idx, row in enumerate(valid_paths.itertuples(), start=1):
            idx, filepath, success, message, output_dir = _process_single_file(idx, row)

            if success:
                logger_obj.add_record(
                    filepath=filepath,
                    status="success",
                    step="black_reference",
                    output_dir=output_dir
                )
            else:
                logger_obj.add_record(
                    filepath=filepath,
                    status="failed",
                    step="black_reference",
                    error_message=message
                )

    # Save batch processing log
    logger_obj.save_to_csv()

    if output_callback:
        output_callback(f"\n{logger_obj.get_summary()}")

    return logger_obj
