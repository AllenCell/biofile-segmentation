"""
Lazy TIFF loading with Dask for memory-efficient visualization.

Implements on-demand loading of large 4D microscopy datasets using Dask arrays,
optimized for Napari viewer integration and single-timepoint access patterns.

Original source: view_tracked_nuclei_magicgui_fast_nojson_ViewSingleTrack_SetBlending_additive2.py
Lines: 151-224
"""

import logging
import os
import re

import dask.array as da
import numpy as np
import tifffile
from dask import delayed

logger = logging.getLogger(__name__)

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

    Raises
    ------
    OSError
        If the header cannot be read (missing file, not a TIFF, truncated).

    Notes
    -----
    Original function: get_tiff_info() at line 151

    This used to swallow every read error and return a hardcoded
    ``(101, 1400, 1640)/uint16`` "common microscopy dimensions" fallback. That
    invented a shape for a file nobody could read, and callers
    (:func:`create_lazy_stack`, :func:`create_lazy_array`) declared it to Dask
    as fact -- so an unreadable file produced a lazy array whose declared shape
    was pure fiction. Never invent dimensions: fail here and let the caller
    decide (N26).

    Examples
    --------
    >>> shape, dtype = get_tiff_metadata("stack.tif")
    >>> print(f"Stack: {shape}, {dtype}")
    Stack: (60, 2048, 2048), uint16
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
        # warning, not error: the caller decides whether an unreadable header is
        # fatal (a stack) or merely means "no layer" (a single preview file).
        logger.warning(f"Could not read TIFF metadata from {filepath}: {e}")
        raise OSError(
            f"Could not read TIFF header from {filepath}: {e}. "
            f"Check the file exists, is a readable TIFF, and is not truncated "
            f"(a run that was interrupted mid-write leaves partial .tif files); "
            f"remove or re-generate it, then reload."
        ) from e


def _stack_metadata(files: list[str]) -> tuple[tuple[int, int, int], np.dtype] | None:
    """Validate that every file in a timepoint series declares the same 3D shape.

    Reads only the headers (no pixel data). ``create_lazy_stack`` used to read
    ``files[0]`` alone and declare that shape for *every* chunk; Dask does not
    validate ``from_delayed(shape=...)`` against the value the delayed function
    actually returns, so a ragged series produced a stack that returned wrong
    data per-timepoint, gave plausible-looking aggregate statistics, and only
    raised ``could not broadcast input array`` on a full ``compute()`` (N25).

    Returns ``(shape_zyx, dtype)``, or ``None`` when a header is unreadable or
    the series is ragged (both are logged with the offending file).
    """
    shapes: dict[tuple[int, int, int], str] = {}
    dtypes: list[np.dtype] = []
    for path in files:
        try:
            shape, dtype = get_tiff_metadata(path)
        except OSError as e:
            logger.error(f"Cannot build lazy stack: {e}")
            return None
        shape3d = (1, shape[0], shape[1]) if len(shape) == 2 else tuple(int(s) for s in shape)
        if len(shape3d) != 3:
            logger.error(
                f"Cannot build lazy stack: {path} has shape {shape}, expected 2D (Y, X) or 3D (Z, Y, X). "
                f"Exclude this file from the timepoint series."
            )
            return None
        shapes.setdefault(shape3d, path)
        dtypes.append(dtype)

    if len(shapes) > 1:
        detail = "; ".join(f"{shape} e.g. {os.path.basename(p)}" for shape, p in sorted(shapes.items()))
        logger.error(
            f"Cannot build lazy stack from {len(files)} files: timepoints have different shapes ({detail}). "
            f"Every timepoint in one stack must have the same (Z, Y, X) shape -- re-run the stage that wrote "
            f"the odd-sized timepoints, or load the mismatched files as a separate layer."
        )
        return None

    shape3d = next(iter(shapes))
    return shape3d, np.result_type(*dtypes)


def _timepoint_slots(files: list[str], origin_timepoint: int | None = None) -> tuple[int, list[str | None]] | None:
    """Place ``files`` on a contiguous timepoint axis, ``None`` for gaps.

    Returns ``(lo, slots)`` where ``slots[i]`` holds the file for timepoint
    ``lo + i``, or ``None`` when no file was written for that timepoint. ``lo``
    is ``origin_timepoint`` when given (the first timepoint of the *primary*
    series this layer must register against, so a derived series that is
    missing its own leading timepoints gets leading blanks instead of sliding
    to index 0), otherwise the lowest timepoint present in ``files``. It is
    returned rather than recomputed by the caller so the two cannot drift and
    mislabel the missing timepoints.

    Returns ``None`` (meaning "cannot align, use positional order") when any
    filename carries no ``_T<n>`` token, when two files claim the same
    timepoint, or when the implied timepoint span is absurdly larger than the
    file count -- a date-stamped name such as ``exp_T20260804_S0.tif`` parses as
    timepoint 20260804, and expanding to that many slots would hang the stack.

    A *single* untokenized file is rejected rather than treated as timepoint 0:
    :func:`extract_timepoint` returns 0 both for a real ``_T000`` and for "no
    token at all", so a stray ``projection.tif`` alongside ``_T001..`` files
    would claim slot 0 and push every real timepoint one index later -- the
    exact mis-registration this function exists to prevent.
    """
    matches = [tp_re.search(os.path.basename(f)) for f in files]
    if not all(matches):
        return None
    tps = [int(m.group(1)) for m in matches if m is not None]
    if len(set(tps)) != len(tps):
        return None
    lo, hi = min(tps), max(tps)
    if origin_timepoint is not None:
        if origin_timepoint <= lo:
            lo = origin_timepoint
        else:
            logger.warning(
                f"This series starts at T{lo}, before the primary series origin T{origin_timepoint}; "
                f"anchoring on T{lo} instead. The layer will be shifted {origin_timepoint - lo} timepoint(s) "
                f"relative to the image stack -- check that both series were written for the same timepoints."
            )
    span = hi - lo + 1
    if span > 10 * len(files) + 100:
        logger.warning(
            f"Timepoint tokens in this series span T{lo}..T{hi} ({span} slots) for only {len(files)} files; "
            f"that is not a sparse time series but a filename whose _T<n> token is not a timepoint "
            f"(e.g. a date stamp). Stacking positionally instead."
        )
        return None
    slots: list[str | None] = [None] * span
    # strict=True, deliberately: `tps` has exactly one entry per file (the
    # `all(matches)` guard above rejects any file without a _T<n> token), so a
    # length mismatch is an invariant violation, not an expected case. Truncating
    # would silently drop files from the slot map and mis-register the stack --
    # the precise failure this function exists to prevent.
    for path, tp in zip(files, tps, strict=True):
        slots[tp - lo] = path
    return lo, slots


def create_lazy_stack(
    files: list[str], align_timepoints: bool = False, origin_timepoint: int | None = None
) -> da.Array | None:
    """
    Create Dask array from TIFF file list using lazy loading.

    Parameters
    ----------
    files : List[str]
        Sorted list of TIFF file paths (one per timepoint)
    align_timepoints : bool, default False
        When True, place each file at the index its ``_T<n>`` filename token
        implies (relative to the lowest timepoint present) and insert a
        zero-filled volume for any timepoint with no file, instead of packing
        the files positionally. Use this for *derived* series (plugin overlays,
        additional mask/image dirs) whose writer skips failed timepoints, so
        the layer stays registered against the primary image stack (N27).
    origin_timepoint : int or None, default None
        First timepoint of the *primary* series this layer is displayed
        against, used only when ``align_timepoints`` is True. Without it a
        derived series whose leading timepoints failed is anchored on its own
        first surviving file, so a series starting at T002 puts T002 at index 0
        while the primary stack shows T001 there -- every timepoint off by one.
        Pass the primary origin and the missing leading timepoints become
        zero-filled volumes instead.

    Returns
    -------
    dask_array : da.Array or None
        Lazy 4D array with shape (T, Z, Y, X), or None if ``files`` is empty,
        a file header cannot be read, or the timepoints have different shapes.
        Optimized with (1, Z, Y, X) chunks for single-timepoint access

    Notes
    -----
    Original functions: stack_dask_efficient() and stack_dask_manual() at lines 164-224

    This implementation uses Dask delayed loading to ensure no data is loaded
    until explicitly accessed. Each timepoint is stored in a single chunk for
    optimal read performance when navigating timepoints in Napari.

    Memory efficiency: Only loads data when viewer displays specific timepoints.
    Every file's *header* is read up front (no pixel data) so a ragged series is
    rejected instead of being declared uniform to Dask -- see :func:`_stack_metadata`.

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

    # Read every header (not just files[0]) so a ragged series is rejected here
    # rather than silently mis-declared to Dask (N25/N26).
    meta = _stack_metadata(files)
    if meta is None:
        return None
    shape, dtype = meta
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
        # Make the dtype declared to Dask true. Dask materialises a stack with
        # the *first* chunk's real dtype and ignores the declaration, so a
        # series whose first timepoint is narrower (uint16 masks written before
        # the label count exceeded 2**16, then uint32) silently wrapped the
        # wider timepoints' values. ``dtype`` is the promotion of every file's
        # dtype, so this cast never loses information.
        return data if data.dtype == dtype else data.astype(dtype)

    slots: list[str | None] = list(files)
    if align_timepoints:
        aligned = _timepoint_slots(files, origin_timepoint)
        if aligned is None:
            logger.warning(
                f"Cannot align {len(files)} files by timepoint (a file has no _T<n> token, two files claim the "
                f"same timepoint, or the tokens span far more timepoints than there are files); stacking "
                f"positionally. If this layer is a per-timepoint series, rename its files so each carries a "
                f"unique _T<n> token that is a timepoint index, not a date stamp."
            )
        else:
            lo, aligned_slots = aligned
            missing = [lo + i for i, p in enumerate(aligned_slots) if p is None]
            if missing:
                logger.warning(
                    f"{len(missing)} of {len(aligned_slots)} timepoints (T{missing}) have no file in this series; "
                    f"inserting zero-filled volumes so the remaining timepoints keep their true index and the "
                    f"layer stays registered with the image stack. Re-run the stage that skipped them to see "
                    f"real data at those timepoints."
                )
            slots = aligned_slots

    print(f"[INFO] Creating {len(slots)} delayed file readers (no data loaded yet)...")

    # Create delayed arrays (line 205). A ``None`` slot is a timepoint the
    # writer skipped: emit a lazy zero volume so every later timepoint keeps
    # its true index instead of sliding one place earlier.
    arrays = [
        da.zeros(shape, dtype=dtype, chunks=shape)
        if path is None
        else da.from_delayed(load_single_tiff(path), shape=shape, dtype=dtype)
        for path in slots
    ]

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

    Returns the lazy array, or ``None`` when ``filepath`` is falsy or its
    header cannot be read (callers already treat ``None`` as "skip this layer";
    a fabricated shape would be worse than a missing layer -- N26).
    """
    if not filepath:
        return None

    try:
        shape, dtype = get_tiff_metadata(filepath)
    except OSError as e:
        logger.error(f"Cannot create lazy array: {e}")
        return None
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
