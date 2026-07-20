"""
Lazy TIFF loading with Dask for memory-efficient visualization.

Implements on-demand loading of large 4D microscopy datasets using Dask arrays,
optimized for Napari viewer integration and single-timepoint access patterns.

Original source: view_tracked_nuclei_magicgui_fast_nojson_ViewSingleTrack_SetBlending_additive2.py
Lines: 151-224
"""

import os
import re

import dask.array as da
import numpy as np
import tifffile
from dask import delayed

# Timepoint extraction pattern (original line 144)
tp_re = re.compile(r"_T(\d+)", re.IGNORECASE)

# Shapes already flagged as "unusual" — warn once per distinct shape so the
# diagnostic is still visible but does not spam the console on every volume
# read (e.g. per MP4 frame / per timepoint navigation). See F78.
_warned_unusual_shapes: set[tuple[int, ...]] = set()


def _warn_unusual_shape_once(shape: tuple[int, ...]) -> bool:
    """Print the "unusual shape" warning at most once per distinct shape.

    Parameters
    ----------
    shape : tuple[int, ...]
        The array shape that looks like it may need dimension reordering.

    Returns
    -------
    bool
        ``True`` if the warning was emitted on this call, ``False`` if this
        shape had already been warned about and was therefore suppressed.
    """
    if shape in _warned_unusual_shapes:
        return False
    _warned_unusual_shapes.add(shape)
    print(f"[WARN] Detected unusual shape {shape}, may need dimension reordering")
    return True


def extract_timepoint(path: str) -> int:
    """
    Extract integer time-index from filename with _T### pattern.

    Parameters
    ----------
    path : str
        File path or name containing timepoint pattern (e.g., "foo_T001.tif")

    Returns
    -------
    int
        Timepoint index from filename, or 0 if pattern not found

    Notes
    -----
    Original function: timepoint() at line 146

    Examples
    --------
    >>> extract_timepoint("data_T042.tif")
    42
    >>> extract_timepoint("no_timepoint.tif")
    0
    """
    m = tp_re.search(os.path.basename(path))
    return int(m.group(1)) if m else 0


def get_tiff_metadata(filepath: str) -> tuple[tuple, np.dtype]:
    """
    Get TIFF file metadata without loading pixel data.

    Parameters
    ----------
    filepath : str
        Path to TIFF file

    Returns
    -------
    shape : tuple
        Array shape (Z, Y, X) for 3D or (Y, X) for 2D
    dtype : np.dtype
        Data type of pixel values

    Notes
    -----
    Original function: get_tiff_info() at line 151
    Uses fallback dimensions (101, 1400, 1640) for 16-bit data if file unreadable

    Examples
    --------
    >>> shape, dtype = get_tiff_metadata("stack.tif")
    >>> print(f"Stack: {shape}, {dtype}")
    Stack: (101, 1400, 1640), uint16
    """
    try:
        with tifffile.TiffFile(filepath) as tif:
            page = tif.pages[0]
            if len(tif.pages) > 1:
                # Multi-page TIFF (Z-stack)
                shape = (len(tif.pages), page.shape[0], page.shape[1])
            else:
                # Single page
                shape = page.shape
            dtype = page.dtype
        return shape, dtype
    except Exception as e:
        print(f"[WARN] Could not read metadata from {filepath}: {e}")
        # Fallback: assume common microscopy dimensions
        return (101, 1400, 1640), np.uint16


def create_lazy_stack(files: list[str]) -> da.Array | None:
    """
    Create Dask array from TIFF file list using lazy loading.

    Parameters
    ----------
    files : List[str]
        Sorted list of TIFF file paths (one per timepoint)

    Returns
    -------
    dask_array : da.Array or None
        Lazy 4D array with shape (T, Z, Y, X), or None if files empty
        Optimized with (1, Z, Y, X) chunks for single-timepoint access

    Notes
    -----
    Original functions: stack_dask_efficient() and stack_dask_manual() at lines 164-224

    This implementation uses Dask delayed loading to ensure no data is loaded
    until explicitly accessed. Each timepoint is stored in a single chunk for
    optimal read performance when navigating timepoints in Napari.

    Memory efficiency: Only loads data when viewer displays specific timepoints

    Examples
    --------
    >>> files = sorted(glob.glob("data/pos1/*_T*.tif"))
    >>> dask_stack = create_lazy_stack(files)
    >>> print(dask_stack.shape)  # No data loaded yet
    (150, 101, 1400, 1640)
    >>> first_frame = dask_stack[0].compute()  # Loads only T=0
    """
    if not files:
        return None

    print(f"[INFO] Creating lazy Dask array for {len(files)} files (truly lazy)")

    # Get metadata from first file without loading it (line 182)
    shape, dtype = get_tiff_metadata(files[0])
    print(f"[INFO] Detected file structure: {shape}, dtype: {dtype}")

    @delayed
    def load_single_tiff(filepath: str) -> np.ndarray:
        """
        Delayed TIFF loader - executes only when data is needed.

        Original implementation at line 186
        """
        data = tifffile.imread(filepath)
        # Ensure 3D output (Z, Y, X) for consistent stacking
        if data.ndim == 2:  # (Y, X) - add Z dimension
            data = data[None, ...]  # (1, Y, X)
        elif data.ndim == 3:  # Already (Z, Y, X)
            # Validate dimension order
            if data.shape[0] > 200:  # If first dim is very large, likely wrong order
                _warn_unusual_shape_once(tuple(data.shape))
        return data

    # Ensure shape is 3D for consistent processing (line 199)
    if len(shape) == 2:  # (Y, X)
        shape = (1, shape[0], shape[1])  # (Z, Y, X)

    print(f"[INFO] Creating {len(files)} delayed file readers (no data loaded yet)...")

    # Create delayed arrays (line 205)
    delayed_arrays = [load_single_tiff(f) for f in files]
    arrays = [da.from_delayed(delayed_arr, shape=shape, dtype=dtype) for delayed_arr in delayed_arrays]

    print("[INFO] Stacking arrays lazily...")
    # Stack along time axis to create (T, Z, Y, X) - still lazy (line 210)
    stacked = da.stack(arrays, axis=0)

    # Use optimal chunking for Napari timepoint navigation (line 215)
    # Each chunk = one complete timepoint for single-read access
    optimal_chunks = (1,) + shape  # (1 timepoint, all Z, all Y, all X)
    stacked_rechunked = stacked.rechunk(optimal_chunks)

    print("[INFO] Optimized for single-read-per-timepoint access")
    print(f"[INFO] Chunk size: {stacked_rechunked.chunksize}")
    print("[INFO] This ensures accessing timepoint T[i] requires only 1 file read")
    print(f"[INFO] Lazy array created: shape={stacked_rechunked.shape}, chunks={stacked_rechunked.chunksize}")
    print("[INFO] No actual data loaded - files will be read on-demand")

    return stacked_rechunked


def create_lazy_array(filepath: str) -> "da.Array | None":
    """Lazily load a *single* TIFF as a Dask array (no eager pixel read).

    Unlike :func:`create_lazy_stack` (which stacks many timepoint files along a
    new T axis), this returns one lazy array for one file — used for flat plugin
    mask layouts where each TIFF is a distinct derived mask, not a timepoint
    series, so stacking would collide on a phantom T axis.

    Returns the lazy array, or ``None`` when ``filepath`` is falsy.
    """
    if not filepath:
        return None

    shape, dtype = get_tiff_metadata(filepath)
    if len(shape) == 2:  # (Y, X) -> (Z, Y, X) for a consistent 3D result
        shape = (1, shape[0], shape[1])

    @delayed
    def _load() -> np.ndarray:
        data = tifffile.imread(filepath)
        if data.ndim == 2:
            data = data[None, ...]
        return data

    return da.from_delayed(_load(), shape=shape, dtype=dtype)


def validate_file_alignment(raw_files: list[str], mask_files: list[str]) -> tuple[list[str], list[str]]:
    """
    Align raw and mask files to common timepoints.

    Parameters
    ----------
    raw_files : List[str]
        List of raw TIFF file paths
    mask_files : List[str]
        List of mask TIFF file paths

    Returns
    -------
    aligned_raw : List[str]
        Filtered raw files with only common timepoints
    aligned_masks : List[str]
        Filtered mask files with only common timepoints

    Raises
    ------
    ValueError
        If no common timepoints found between raw and mask files

    Notes
    -----
    Original implementation at lines 954-996
    Critical for incomplete datasets where raw and tracked mask timepoints may differ

    Examples
    --------
    >>> raw = ["pos1_T001.tif", "pos1_T002.tif", "pos1_T003.tif"]
    >>> masks = ["pos1_T001_tracked.tif", "pos1_T003_tracked.tif"]
    >>> aligned_raw, aligned_masks = validate_file_alignment(raw, masks)
    >>> print(len(aligned_raw), len(aligned_masks))
    2 2
    """
    # Get timepoints for each dataset (line 955)
    raw_timepoints = [extract_timepoint(f) for f in raw_files]
    mask_timepoints = [extract_timepoint(f) for f in mask_files]

    print(f"[DEBUG] Raw timepoints range: T{min(raw_timepoints):03d} to T{max(raw_timepoints):03d}")
    print(f"[DEBUG] Mask timepoints range: T{min(mask_timepoints):03d} to T{max(mask_timepoints):03d}")

    # Find common timepoints (line 962)
    common_timepoints = sorted(set(raw_timepoints) & set(mask_timepoints))
    print(f"[INFO] Found {len(common_timepoints)} common timepoints")

    if len(common_timepoints) == 0:
        raise ValueError("No common timepoints found between raw and mask files")

    print(f"[INFO] FILTERING: {len(raw_files)} raw, {len(mask_files)} masks -> {len(common_timepoints)} common")

    # Filter files to only include common timepoints (line 973)
    raw_files_filtered = []
    mask_files_filtered = []

    for tp in common_timepoints:
        # Find raw file for this timepoint
        raw_matches = [f for f in raw_files if extract_timepoint(f) == tp]
        if raw_matches:
            raw_files_filtered.append(raw_matches[0])

        # Find mask file for this timepoint
        mask_matches = [f for f in mask_files if extract_timepoint(f) == tp]
        if mask_matches:
            mask_files_filtered.append(mask_matches[0])

    # Verify perfect alignment (line 988)
    if len(raw_files_filtered) != len(mask_files_filtered):
        raise ValueError(f"Alignment failed: {len(raw_files_filtered)} raw vs {len(mask_files_filtered)} masks")

    print(
        f"[INFO] AFTER FILTERING: {len(raw_files_filtered)} raw files, "
        f"{len(mask_files_filtered)} mask files (PERFECTLY ALIGNED)"
    )
    print(f"[INFO] Timepoint range: T{common_timepoints[0]:03d} to T{common_timepoints[-1]:03d}")

    return raw_files_filtered, mask_files_filtered
