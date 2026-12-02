"""
Image preprocessing and format conversion utilities for feature extraction.

This module provides helper functions for:
- Normalization (none, minmax, percentile modes)
- Array format conversion (standardization to ZYX)
- BioImage loading from various formats
- File type detection (OME-TIFF vs plain TIFF)
- Pattern-based file path construction

Functions are optimized for microscopy data and preserve data types
appropriately to prevent precision loss.

Dependencies
------------
numpy : Array operations
scikit-image : Intensity rescaling for percentile normalization
bioio : Multi-format microscopy file reading

Notes
-----
Extracted from original cp_measure_extract_async_memaware_gpu_only_v2.py
lines 124-237. All algorithms preserved exactly.
"""

from __future__ import annotations

import glob
import os
from typing import Any

import numpy as np
from bioio import BioImage
from skimage.exposure import rescale_intensity


def cp_safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """
    Perform elementwise safe division for CuPy arrays.

    Returns zeros where denominator is zero. Casts denominator to float32
    for stable division. Uses cp.where without the where= kwarg for
    compatibility.

    Parameters
    ----------
    numerator : cupy.ndarray
        Numerator array (any dtype)
    denominator : cupy.ndarray
        Denominator array (any dtype)

    Returns
    -------
    cupy.ndarray
        Result of safe division (float32), zeros where denominator == 0

    Raises
    ------
    RuntimeError
        If CuPy is not available

    Notes
    -----
    Original: lines 124-131
    CRITICAL: Must be used with CuPy arrays, not NumPy.
    """
    try:
        import cupy as cp
    except ImportError as e:
        raise RuntimeError("cp_safe_divide requires CuPy to be installed") from e

    den_f = denominator.astype(cp.float32, copy=False)
    return cp.where(den_f != 0, numerator / den_f, cp.zeros_like(numerator))


def normalize(arr: np.ndarray, mode: str, p_low: float, p_high: float) -> np.ndarray:
    """
    Normalize image array according to requested mode.

    Parameters
    ----------
    arr : np.ndarray
        Input image array (any dimensionality)
    mode : str
        Normalization mode: 'none', 'minmax', or 'percentile'
    p_low : float
        Low percentile for 'percentile' mode (e.g., 1.0)
    p_high : float
        High percentile for 'percentile' mode (e.g., 99.0)

    Returns
    -------
    np.ndarray
        Normalized array as float32

    Notes
    -----
    Original: lines 133-146

    - 'none': Preserves raw scale (just converts to float32)
    - 'minmax': Scales [min, max] → [0, 1]
    - 'percentile': Scales [p_low, p_high] percentiles → [0, 1]

    If min==max (or p_low==p_high), returns zeros to avoid division by zero.
    """
    if mode == "none":
        return arr.astype(np.float32, copy=False)

    if mode == "minmax":
        a0, a1 = float(arr.min()), float(arr.max())
        if a1 <= a0:
            return np.zeros_like(arr, dtype=np.float32)
        return ((arr - a0) / (a1 - a0)).astype(np.float32)

    # percentile mode
    p0, p1 = np.percentile(arr, [p_low, p_high])
    if p1 <= p0:
        return np.zeros_like(arr, dtype=np.float32)
    return rescale_intensity(arr, in_range=(p0, p1), out_range=(0.0, 1.0)).astype(np.float32)


# `Any`, not `object`: the payload is an xarray.DataArray OR an ndarray, as
# the docstring says, and `object` understated that -- every `.dims` /
# `.expand_dims` / `.transpose` on the xarray branch read as missing.
def as_zyx_from_any(fr: Any, path: str) -> np.ndarray:
    """
    Convert BioImage .data payload to ZYX numpy array.

    Robust for mask folders where BioImage may return ndarray with shape
    (1, 1, Z, Y, X) (i.e., singleton T and C dims). Squeezes leading
    singleton dimensions safely.

    Parameters
    ----------
    fr : xarray.DataArray or np.ndarray
        BioImage .data payload
    path : str
        File path (for error messages)

    Returns
    -------
    np.ndarray
        Array with shape (Z, Y, X)

    Raises
    ------
    ValueError
        If array shape is incompatible or dimensions are missing

    Notes
    -----
    Original: lines 149-192

    Rules:
    - If xarray: ensure Z present (add Z=1 if missing), transpose to Z,Y,X
    - If ndarray:
        * 2D → add singleton Z dimension
        * 3D → assume Z,Y,X
        * >=4D → allowed iff all leading dims before last 3 are 1,
                 squeeze them and keep trailing (Z,Y,X)
    """
    # xarray DataArray case
    if hasattr(fr, "dims"):
        da = fr
        if "Z" not in da.dims:
            da = da.expand_dims({"Z": 1})
        if "Y" not in da.dims or "X" not in da.dims:
            raise ValueError(f"Missing Y/X dims in {path}")
        da = da.transpose("Z", "Y", "X")
        return np.asarray(da)

    # numpy array case
    arr = np.asarray(fr)
    if arr.ndim == 2:
        return arr[np.newaxis, ...]  # (Y, X) → (1, Y, X)

    if arr.ndim == 3:
        return arr  # (Z, Y, X)

    if arr.ndim >= 4:
        leading = arr.shape[:-3]
        if any(d != 1 for d in leading):
            raise ValueError(f"Unsupported array shape {arr.shape} from {path} (leading dims before Z,Y,X must be 1).")
        z, y, x = arr.shape[-3:]
        return arr.reshape(z, y, x)

    raise ValueError(f"Unsupported array shape {arr.shape} from {path}")


def bio_load_zyx_from_single_file(path: str, t: int | None, channel: int | None) -> np.ndarray:
    """
    Load ZYX array from single file, selecting T and C via BioImage when present.

    Parameters
    ----------
    path : str
        Path to image file (ND2, CZI, OME-TIFF, or plain TIFF)
    t : int or None
        Timepoint index to select (if file has T dimension)
    channel : int or None
        Channel index to select (if file has C dimension)

    Returns
    -------
    np.ndarray
        Image array with shape (Z, Y, X)

    Raises
    ------
    IndexError
        If t or channel index is out of range

    Notes
    -----
    Original: lines 195-213

    BioImage automatically handles:
    - ND2 (Nikon)
    - CZI (Zeiss)
    - OME-TIFF
    - Plain TIFF stacks

    Scene dimension (S) is auto-selected to 0 if present.

    ND2 is read by RemoteND2Reader rather than BioImage: bioio routes ND2
    through the ``nd2`` package, which raises NotImplementedError on a file
    whose experiment record never finalized (every loop typeless,
    ``LoopType.Unknown``) even though its pixel data reads back fine.
    """
    from bfs2.io.remote_file_utils import get_file_extension

    if get_file_extension(path) == "nd2":
        from bfs2.io.remote_file_utils import RemoteND2Reader

        with RemoteND2Reader(path) as reader:
            if t is not None and (t < 0 or t >= reader.num_timepoints):
                raise IndexError(f"T {t} out of range (T={reader.num_timepoints}) for {path}")
            if channel is not None and (channel < 0 or channel >= reader.num_channels):
                raise IndexError(f"C {channel} out of range (C={reader.num_channels}) for {path}")
            return as_zyx_from_any(reader.read_zstack(t=t or 0, c=channel or 0, s=0), path)

    bio = BioImage(path)
    da = bio.data

    if hasattr(da, "dims"):
        sel = {}
        if "S" in da.dims:
            sel["S"] = 0
        if t is not None and "T" in da.dims:
            if t < 0 or t >= int(da.sizes["T"]):
                raise IndexError(f"T {t} out of range (T={int(da.sizes['T'])}) for {path}")
            sel["T"] = t
        if channel is not None and "C" in da.dims:
            if channel < 0 or channel >= int(da.sizes["C"]):
                raise IndexError(f"C {channel} out of range (C={int(da.sizes['C'])}) for {path}")
            sel["C"] = channel
        fr = da.isel(**sel) if sel else da
        return as_zyx_from_any(fr, path)

    return as_zyx_from_any(da, path)


def is_ome_tiff(path: str) -> bool:
    """
    Check if file is OME-TIFF format based on extension.

    Parameters
    ----------
    path : str
        File path

    Returns
    -------
    bool
        True if .ome.tif or .ome.tiff extension

    Notes
    -----
    Original: lines 216-218
    Case-insensitive check.
    """
    p = path.lower()
    return p.endswith(".ome.tif") or p.endswith(".ome.tiff")


def is_plain_tiff(path: str) -> bool:
    """
    Check if file is plain TIFF (not OME-TIFF) based on extension.

    Parameters
    ----------
    path : str
        File path

    Returns
    -------
    bool
        True if .tif or .tiff but NOT .ome.tif or .ome.tiff

    Notes
    -----
    Original: lines 221-223
    Case-insensitive check.
    """
    p = path.lower()
    return (p.endswith(".tif") or p.endswith(".tiff")) and not is_ome_tiff(p)


def _extract_timepoint_from_filename(filename: str) -> int | None:
    """
    Extract timepoint number from a filename.

    Looks for common patterns like T0, T00, T000, t0, t00, etc.

    Parameters
    ----------
    filename : str
        Filename (not full path)

    Returns
    -------
    int or None
        Extracted timepoint number, or None if not found
    """
    import re

    # Match patterns like T0, T00, T000, t0, t00 (case insensitive)
    # The pattern should match T followed by digits, not preceded by another letter
    match = re.search(r"(?<![A-Za-z])T(\d+)", filename, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def _extract_channel_from_filename(filename: str) -> int | None:
    """Extract channel index from a filename.

    Looks for patterns like C0, C00, C1, etc. (case insensitive), skipping the
    plate well name (see :mod:`bfs2.utils.channel_naming`).

    Parameters
    ----------
    filename : str
        Filename (not full path)

    Returns
    -------
    int or None
        Extracted channel index, or None if not found
    """
    from bfs2.utils.channel_naming import parse_channel_index

    return parse_channel_index(filename)


def detect_per_channel_files(
    raw_dir: str,
    pattern: str,
    t_probe: int,
) -> bool:
    """Detect if glob-matched files contain per-channel filenames.

    Globs all files, finds those matching the probe timepoint, and
    checks whether they have distinct channel indicators (e.g., C0, C1).

    Parameters
    ----------
    raw_dir : str
        Directory containing files
    pattern : str
        Glob pattern (e.g., ``"*.tif"``)
    t_probe : int
        Timepoint to probe

    Returns
    -------
    bool
        True if multiple channel files found for the same timepoint
    """
    matches = sorted(glob.glob(os.path.join(raw_dir, pattern), recursive=True))
    channels_seen: set[int] = set()
    for filepath in matches:
        filename = os.path.basename(filepath)
        ft = _extract_timepoint_from_filename(filename)
        fc = _extract_channel_from_filename(filename)
        if ft == t_probe and fc is not None:
            channels_seen.add(fc)
    return len(channels_seen) > 1


def find_channel_file_in_glob(
    raw_dir: str,
    pattern: str,
    t: int,
    channel: int,
) -> str | None:
    """Find a specific channel file from a glob pattern in a directory.

    When the pattern is a simple glob (no ``{t}`` or ``{c}`` placeholders),
    glob all matching files, then filter to those matching both the
    requested timepoint AND channel index.

    Parameters
    ----------
    raw_dir : str
        Directory containing files
    pattern : str
        Glob pattern (e.g., ``"*.tif"``)
    t : int
        Timepoint value to match
    channel : int
        Channel index to match

    Returns
    -------
    str or None
        Path to the matching file, or None if not found
    """
    matches = sorted(glob.glob(os.path.join(raw_dir, pattern), recursive=True))
    for filepath in matches:
        filename = os.path.basename(filepath)
        ft = _extract_timepoint_from_filename(filename)
        fc = _extract_channel_from_filename(filename)
        if ft == t and fc == channel:
            return filepath
    return None


def load_plain_tiff_zyx(path: str) -> np.ndarray:
    """Load a plain TIFF file directly via tifffile, returning a (Z, Y, X) array.

    This avoids ``BioImage``/bioio which attempts OME-TIFF XML parsing first,
    causing noisy warnings for non-OME TIFFs.

    Parameters
    ----------
    path : str
        Path to a plain TIFF file

    Returns
    -------
    np.ndarray
        Array with shape (Z, Y, X)
    """
    import tifffile

    data = tifffile.imread(path)

    if isinstance(data, (list, tuple)):
        if len(data) == 1:
            data = data[0]
        else:
            data = np.stack(data, axis=0)

    if hasattr(data, "dtype") and data.dtype == object:
        if len(data) > 0 and hasattr(data.flat[0], "dtype"):
            data = np.asarray(data, dtype=data.flat[0].dtype)
        else:
            data = np.asarray(data)

    while data.ndim > 3 and data.shape[0] == 1:
        data = data[0]
    if data.ndim == 2:
        data = data[np.newaxis, :, :]

    return data


def format_dir_path(raw_dir: str, pattern: str, t: int, c: int | None) -> str:
    """
    Build file path from directory and pattern with {t} and {c} placeholders.

    Parameters
    ----------
    raw_dir : str
        Directory containing files
    pattern : str
        Filename pattern with {t} and optionally {c} placeholders
        Example: "volume_T{t:03d}_C{c}.tif"
    t : int
        Timepoint value (the actual timepoint number to look for)
    c : int or None
        Channel index (can be None if pattern has no {c})

    Returns
    -------
    str
        Full file path

    Raises
    ------
    FileNotFoundError
        If no files match glob pattern or requested timepoint not found

    Notes
    -----
    Original: lines 226-237

    If pattern contains {t}, uses str.format() with t and optionally c.
    If pattern has no {t}, treats pattern as glob and:
      1. First tries to find a file with matching timepoint number in filename
      2. Falls back to using t as index if no timepoint patterns found in filenames
    """
    if "{t" in pattern:
        kwargs = {"t": t}
        if "{c" in pattern and c is not None:
            kwargs["c"] = c
        return os.path.join(raw_dir, pattern.format(**kwargs))
    else:
        # Glob fallback (pattern has no {t})
        # Use recursive=True to handle ** patterns for files in subdirectories
        matches = sorted(glob.glob(os.path.join(raw_dir, pattern), recursive=True))
        if not matches:
            raise FileNotFoundError(f"No file for t={t} using glob {pattern} (no files matched)")

        # Try to extract timepoint from filenames and build a mapping
        timepoint_to_file: dict[int, str] = {}
        for filepath in matches:
            filename = os.path.basename(filepath)
            extracted_t = _extract_timepoint_from_filename(filename)
            if extracted_t is not None:
                timepoint_to_file[extracted_t] = filepath

        # If we found timepoint patterns in filenames, use the mapping
        if timepoint_to_file:
            if t in timepoint_to_file:
                return timepoint_to_file[t]
            else:
                available = sorted(timepoint_to_file.keys())
                raise FileNotFoundError(f"No file for t={t} using glob {pattern}. Available timepoints: {available}")

        # Fallback: no timepoint patterns found, use index-based access
        if t < 0 or t >= len(matches):
            raise FileNotFoundError(
                f"No file for t={t} using glob {pattern} "
                f"(only {len(matches)} files found, indices 0-{len(matches) - 1})"
            )
        return matches[t]


def locate_mask_file(masks_dir: str, pattern: str, t: int) -> str:
    """Return the mask file for timepoint ``t``: the one file every feature path measures.

    The GPU reader (``MaskReader``) and the CellProfiler and embedding phases
    (``batch_processor._find_mask_for_timepoint``) all resolve through here. They used to
    resolve separately, and a glob matching two files at one timepoint went to the LAST
    one on the GPU side (``format_dir_path`` builds a dict) and the FIRST one on the
    CellProfiler side. A segmentation folder holds one ``<scene>_C<n>_T<t>_cp_masks.tif``
    per segmented compartment, so ``*_cp_masks*.tif`` put nuclei measurements and cell
    measurements under the same compartment's columns. Such a glob is refused.

    Raises
    ------
    FileNotFoundError
        If no mask holds timepoint ``t``.
    ValueError
        If the glob matches more than one file at timepoint ``t``.
    """
    if "{t" not in pattern:
        matches = sorted(glob.glob(os.path.join(masks_dir, pattern), recursive=True))
        at_t = [m for m in matches if _extract_timepoint_from_filename(os.path.basename(m)) == t]
        if len(at_t) > 1:
            raise ValueError(
                f"Mask pattern {pattern!r} matches {len(at_t)} files for t={t} in {masks_dir}: "
                f"{[os.path.basename(m) for m in at_t]}. A compartment must name exactly one mask "
                f"per timepoint. A segmentation folder holds one mask per segmented channel, so put "
                f"that channel in the pattern (for example '*_C1_*_cp_masks*.tif' for the masks "
                f"segmented on C1) in feat_mask_sets, or select the mask sets on the Features page."
            )
        if at_t:
            return at_t[0]
    path = format_dir_path(masks_dir, pattern, t, None)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Mask not found for t={t}: {path}")
    return path
