"""
Reader classes for raw images and mask files.

This module provides dataclasses for loading raw intensity images and
segmentation masks from various file formats and directory structures.

Classes
-------
RawReader : Reads raw intensity images with normalization
MaskReader : Reads segmentation masks

Both readers support:
- Single file inputs (ND2, CZI, OME-TIFF)
- Directory of TIFFs with pattern-based selection
- Multi-channel handling
- Automatic format detection

Dependencies
------------
numpy : Array operations
bioio : Multi-format microscopy file reading
image_utils : Normalization and format conversion helpers

Notes
-----
Extracted from original cp_measure_extract_async_memaware_gpu_only_v2.py
lines 242-306. All functionality preserved.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import numpy as np
from bioio import BioImage

from .image_utils import (
    as_zyx_from_any,
    bio_load_zyx_from_single_file,
    detect_per_channel_files,
    find_channel_file_in_glob,
    format_dir_path,
    is_ome_tiff,
    is_plain_tiff,
    load_plain_tiff_zyx,
    normalize,
)


@dataclass
class RawReader:
    """
    Reader for raw intensity images with normalization support.

    Handles both single-file inputs (ND2/CZI/OME-TIFF) and directories
    of TIFF stacks. Automatically detects single-channel TIFF sets and
    applies appropriate channel handling.

    Parameters
    ----------
    raw : str
        Path to single file or directory containing raw images
    raw_pattern : str or None
        Filename pattern for directory mode (e.g., "T{t:03d}_C{c}.tif")
        Required if raw is a directory
    norm : str
        Normalization mode: 'none', 'minmax', or 'percentile'
    p_low : float
        Low percentile for 'percentile' normalization (default: 1.0)
    p_high : float
        High percentile for 'percentile' normalization (default: 99.0)

    Attributes
    ----------
    _single_channel_dir : bool or None
        Cached detection result for single-channel TIFF directories

    Methods
    -------
    get_channel(t, channel)
        Load and normalize a specific channel at timepoint t

    Notes
    -----
    Original: lines 242-291

    Single-channel detection logic:
    - If directory contains plain TIFFs (not OME-TIFF)
    - And pattern has no {c} placeholder
    - Then all requested channels read from same file (channel param ignored)

    Examples
    --------
    Single file (ND2):
    >>> reader = RawReader("/data/exp.nd2", None, "percentile", 1.0, 99.0)
    >>> img = reader.get_channel(t=5, channel=0)

    Directory of TIFFs:
    >>> reader = RawReader(
    ...     "/data/raw",
    ...     "volume_T{t:03d}.tif",
    ...     "none", 1.0, 99.0
    ... )
    >>> img = reader.get_channel(t=10, channel=0)
    """

    raw: str
    raw_pattern: str | None
    norm: str
    p_low: float
    p_high: float
    # Optional map of channel_index -> directory for synthetic channels that
    # live OUTSIDE ``raw`` (e.g. the MegaSeg structure mask, saved in the
    # segmentation mask folder). These are loaded as-is, WITHOUT intensity
    # normalization, since they are integer label / binary masks.
    # NOTE: this is the 6th positional field so that a 6-tuple ``raw_args``
    # ``(raw, pattern, norm, p_low, p_high, extra_channel_dirs)`` binds here.
    extra_channel_dirs: dict[int, str] | None = None
    _single_channel_dir: bool | None = None

    def _detect_single_channel_dir(self, t_probe: int) -> bool:
        """
        Detect if directory contains single-channel plain TIFF stacks.

        Parameters
        ----------
        t_probe : int
            Timepoint to probe for detection

        Returns
        -------
        bool
            True if single-channel plain TIFF directory

        Notes
        -----
        Original: lines 251-259

        Returns True only if:
        1. raw is a directory
        2. raw_pattern is provided
        3. Pattern resolves to a plain TIFF (not OME-TIFF)
        4. Pattern has no {c} placeholder
        """
        if not (os.path.isdir(self.raw) and self.raw_pattern):
            return False

        # Pattern with {c} placeholder means multi-channel, not single-channel dir
        if "{c" in self.raw_pattern:
            return False

        path = format_dir_path(self.raw, self.raw_pattern, t_probe, None)

        if is_ome_tiff(path):
            return False

        if is_plain_tiff(path):
            # Check if directory has per-channel files for this timepoint.
            # If so, this is NOT a single-channel directory.
            if detect_per_channel_files(self.raw, self.raw_pattern, t_probe):
                return False
            return True

        return False

    def get_channel(self, t: int, channel: int) -> np.ndarray:
        """
        Load and normalize a specific channel at timepoint t.

        Parameters
        ----------
        t : int
            Timepoint index
        channel : int
            Channel index to load

        Returns
        -------
        np.ndarray
            Normalized image array with shape (Z, Y, X) as float32

        Raises
        ------
        ValueError
            If raw_pattern not provided for directory input
        FileNotFoundError
            If required file not found

        Notes
        -----
        Original: lines 261-291

        Loading behavior:
        - Single file: Uses BioImage to select T and C axes
        - Directory + OME-TIFF: Selects C from within file
        - Directory + plain TIFF with {c}: Loads separate file per channel
        - Directory + plain TIFF without {c}: Single-channel mode (ignores channel param)
        """
        # Synthetic mask channel (e.g. MegaSeg structure mask) resolved from an
        # external directory. Loaded WITHOUT normalization (integer/binary mask),
        # so that within-compartment reductions yield structure voxel counts and
        # fractions directly.
        if self.extra_channel_dirs and channel in self.extra_channel_dirs:
            extra_dir = self.extra_channel_dirs[channel]
            ch_path = find_channel_file_in_glob(extra_dir, "*.tif", t, channel) or find_channel_file_in_glob(
                extra_dir, "*.tiff", t, channel
            )
            if ch_path is None:
                raise FileNotFoundError(
                    f"Synthetic channel C{channel} (e.g. MegaSeg mask) not found for t={t} in {extra_dir}"
                )
            if is_plain_tiff(ch_path):
                arr = load_plain_tiff_zyx(ch_path)
            else:
                arr = bio_load_zyx_from_single_file(ch_path, None, None)
            return arr.astype(np.float32, copy=False)

        # Single file case
        if os.path.isfile(self.raw):
            arr = bio_load_zyx_from_single_file(self.raw, t, channel)
            return normalize(arr, self.norm, self.p_low, self.p_high)

        # Directory case
        if not self.raw_pattern:
            raise ValueError("--raw-pattern required when --raw is a directory.")

        # Detect single-channel directory on first call
        if self._single_channel_dir is None:
            self._single_channel_dir = self._detect_single_channel_dir(t)

        # Single-channel plain TIFF directory
        if self._single_channel_dir:
            path = format_dir_path(self.raw, self.raw_pattern, t, None)
            if not os.path.exists(path):
                raise FileNotFoundError(f"Raw not found for t={t}: {path}")
            if channel != 0:
                sys.stderr.write(f"[info] single-channel TIFF set detected; ignoring requested C={channel} at t={t}\n")
            arr = load_plain_tiff_zyx(path) if is_plain_tiff(path) else bio_load_zyx_from_single_file(path, None, None)
            return normalize(arr, self.norm, self.p_low, self.p_high)

        # Per-channel plain TIFF directory (glob pattern, no {c} placeholder
        # but files have channel indicators like _C0_, _C1_)
        if self.raw_pattern and "{c" not in self.raw_pattern:
            ch_path = find_channel_file_in_glob(self.raw, self.raw_pattern, t, channel)
            if ch_path is not None and is_plain_tiff(ch_path):
                arr = load_plain_tiff_zyx(ch_path)
                return normalize(arr, self.norm, self.p_low, self.p_high)
            # Fall through to existing logic if no channel-specific file found

        # Multi-channel handling
        path = format_dir_path(
            self.raw,
            self.raw_pattern,
            t,
            channel if "{c" in self.raw_pattern else None,
        )

        # OME-TIFF in directory (select C from within file)
        if is_ome_tiff(path) and "{c" not in self.raw_pattern:
            arr = bio_load_zyx_from_single_file(path, None, channel)
            return normalize(arr, self.norm, self.p_low, self.p_high)

        # Plain TIFF or pattern-based channel selection
        if not os.path.exists(path):
            raise FileNotFoundError(f"Raw not found for t={t}, c={channel}: {path}")

        if is_plain_tiff(path):
            arr = load_plain_tiff_zyx(path)
        else:
            arr = bio_load_zyx_from_single_file(path, None, None)
        return normalize(arr, self.norm, self.p_low, self.p_high)


@dataclass
class MaskReader:
    """
    Reader for segmentation mask files.

    Loads integer-labeled segmentation masks from directory of TIFFs.
    Masks are expected to have integer labels where 0 = background
    and positive integers = object IDs.

    Parameters
    ----------
    masks : str
        Directory containing mask files
    mask_pattern : str
        Filename pattern with {t} placeholder (e.g., "mask_T{t:03d}.tif")
        Can also be a glob pattern

    Methods
    -------
    get(t)
        Load mask at timepoint t

    Notes
    -----
    Original: lines 294-306

    Automatically converts to int32 if loaded as float.
    Handles singleton dimensions from BioImage loading.

    Examples
    --------
    >>> reader = MaskReader("/data/masks", "mask_T{t:03d}.tif")
    >>> mask = reader.get(t=10)
    >>> print(mask.shape)  # (Z, Y, X)
    >>> print(mask.dtype)  # int32
    """

    masks: str
    mask_pattern: str

    def get(self, t: int) -> np.ndarray:
        """
        Load segmentation mask at timepoint t.

        Parameters
        ----------
        t : int
            Timepoint index

        Returns
        -------
        np.ndarray
            Mask array with shape (Z, Y, X) and integer dtype (int32)

        Raises
        ------
        FileNotFoundError
            If mask file not found

        Notes
        -----
        Original: lines 298-306

        Converts to int32 if needed to ensure integer labels.
        Uses as_zyx_from_any() to handle various array shapes.
        """
        path = format_dir_path(self.masks, self.mask_pattern, t, None)

        if not os.path.exists(path):
            raise FileNotFoundError(f"Mask not found for t={t}: {path}")

        if is_plain_tiff(path):
            arr = load_plain_tiff_zyx(path)
        else:
            bio = BioImage(path)
            arr = as_zyx_from_any(bio.data, path)

        # Ensure integer dtype
        if not np.issubdtype(arr.dtype, np.integer):
            arr = arr.astype(np.int32, copy=False)

        return arr
