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
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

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


class _ChannelLocation(NamedTuple):
    """Where one channel at one timepoint lives, and how it is loaded."""

    path: str
    loader: str  # "plain" (tifffile) or "bio" (BioImage / RemoteND2Reader)
    bio_t: int | None
    bio_channel: int | None
    normalized: bool  # False for synthetic mask channels: float32, no normalisation


def _as_float32(arr: np.ndarray) -> np.ndarray:
    """``normalize(arr, 'none', ...)``: element-wise, so slab-by-slab is identical."""
    return arr.astype(np.float32, copy=False)


def _as_integer_labels(arr: np.ndarray) -> np.ndarray:
    """Masks keep their integer dtype; anything else becomes int32 (element-wise)."""
    if not np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.int32, copy=False)
    return arr


class ZSlabSource:
    """A ``(Z, Y, X)`` volume read in z-slabs: ``read(z0, z1)`` is ``volume[z0:z1]``."""

    shape: tuple[int, int, int]

    def read(self, z0: int, z1: int) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        """Release the file handle (no-op for in-memory volumes)."""

    def __enter__(self) -> ZSlabSource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class ArrayZSlabSource(ZSlabSource):
    """Slices of a volume already in memory (formats that cannot be read by page)."""

    def __init__(self, volume: np.ndarray):
        if volume.ndim != 3:
            raise ValueError(f"expected a (Z, Y, X) volume, got shape {volume.shape}")
        self._volume = volume
        self.shape = (int(volume.shape[0]), int(volume.shape[1]), int(volume.shape[2]))
        self.dtype = volume.dtype

    def read(self, z0: int, z1: int) -> np.ndarray:
        return self._volume[z0:z1]


class TiffZSlabSource(ZSlabSource):
    """Page ranges of a plain TIFF stored one page per z-plane.

    ``read(z0, z1)`` decodes only pages ``z0..z1-1`` and returns exactly
    ``convert(load_plain_tiff_zyx(path))[z0:z1]``: the pages are the planes of
    series 0, which is what ``tifffile.imread`` returns for such a file.
    """

    def __init__(self, tif, shape: tuple[int, int, int], convert: Callable[[np.ndarray], np.ndarray]):
        self._tif = tif
        self._convert = convert
        self.shape = shape
        self.dtype = convert(np.zeros(0, dtype=tif.series[0].dtype)).dtype

    @classmethod
    def open(cls, path: str, convert: Callable[[np.ndarray], np.ndarray]) -> TiffZSlabSource | None:
        """Open ``path`` for page reads, or return None when it is not one page per plane."""
        import tifffile

        tif = tifffile.TiffFile(path)
        try:
            if len(tif.series) == 0:
                raise ValueError("no series")
            series = tif.series[0]
            shape = tuple(int(n) for n in series.shape)
            while len(shape) > 3 and shape[0] == 1:  # load_plain_tiff_zyx's squeeze
                shape = shape[1:]
            keyframe = series.keyframe
            if (
                len(shape) != 3
                or len(series.pages) != shape[0]
                or tuple(int(n) for n in keyframe.shape) != shape[1:]
                or series.dtype != keyframe.dtype
                or series.dtype == object
            ):
                raise ValueError("not one page per z-plane")
        except Exception:  # noqa: BLE001 - any layout we cannot page through is read whole instead
            tif.close()
            return None
        return cls(tif, (shape[0], shape[1], shape[2]), convert)

    def read(self, z0: int, z1: int) -> np.ndarray:
        if not 0 <= z0 < z1 <= self.shape[0]:
            raise IndexError(f"slab [{z0}, {z1}) outside 0..{self.shape[0]}")
        arr = self._tif.asarray(key=slice(z0, z1), series=0)
        return self._convert(np.asarray(arr).reshape((z1 - z0,) + self.shape[1:]))

    def close(self) -> None:
        self._tif.close()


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
        location = self._locate(t, channel)
        if location.loader == "plain":
            arr = load_plain_tiff_zyx(location.path)
        else:
            arr = bio_load_zyx_from_single_file(location.path, location.bio_t, location.bio_channel)
        if not location.normalized:
            return arr.astype(np.float32, copy=False)
        return normalize(arr, self.norm, self.p_low, self.p_high)

    def slab_source(self, t: int, channel: int) -> ZSlabSource:
        """The channel at ``t`` as z-slabs, identical to slicing :meth:`get_channel`.

        Streams page ranges when the channel resolves to a one-page-per-plane plain
        TIFF and the conversion is element-wise (``norm='none'``, or a synthetic mask
        channel). Every other case -- min/max or percentile normalisation (global
        statistics), BioImage formats, irregular TIFF layouts -- loads the whole volume
        once through :meth:`get_channel` and serves slices of it.
        """
        source = self._page_source(t, channel)
        return source if source is not None else ArrayZSlabSource(self.get_channel(t, channel))

    def streams_channel(self, t: int, channel: int) -> bool:
        """Whether :meth:`slab_source` streams the channel at ``t`` (reads headers only, no pixels)."""
        source = self._page_source(t, channel)
        if source is None:
            return False
        source.close()
        return True

    def _page_source(self, t: int, channel: int) -> TiffZSlabSource | None:
        location = self._locate(t, channel)
        if location.loader == "plain" and (not location.normalized or self.norm == "none"):
            return TiffZSlabSource.open(location.path, _as_float32)
        return None

    def _locate(self, t: int, channel: int) -> _ChannelLocation:
        """Resolve which file (and loader) holds ``channel`` at ``t``.

        Shared by :meth:`get_channel` and :meth:`slab_source` so the two can never
        disagree about the file. Raises ``FileNotFoundError`` like the loaders do.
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
            return _ChannelLocation(ch_path, "plain" if is_plain_tiff(ch_path) else "bio", None, None, False)

        # Single file case
        if os.path.isfile(self.raw):
            return _ChannelLocation(self.raw, "bio", t, channel, True)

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
            return _ChannelLocation(path, "plain" if is_plain_tiff(path) else "bio", None, None, True)

        # Per-channel plain TIFF directory (glob pattern, no {c} placeholder
        # but files have channel indicators like _C0_, _C1_)
        if self.raw_pattern and "{c" not in self.raw_pattern:
            ch_path = find_channel_file_in_glob(self.raw, self.raw_pattern, t, channel)
            if ch_path is not None and is_plain_tiff(ch_path):
                return _ChannelLocation(ch_path, "plain", None, None, True)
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
            return _ChannelLocation(path, "bio", None, channel, True)

        # Plain TIFF or pattern-based channel selection
        if not os.path.exists(path):
            raise FileNotFoundError(f"Raw not found for t={t}, c={channel}: {path}")

        return _ChannelLocation(path, "plain" if is_plain_tiff(path) else "bio", None, None, True)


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
        path = self._locate(t)
        if is_plain_tiff(path):
            arr = load_plain_tiff_zyx(path)
        else:
            bio = BioImage(path)
            arr = as_zyx_from_any(bio.data, path)
        return _as_integer_labels(arr)

    def slab_source(self, t: int) -> ZSlabSource:
        """The mask at ``t`` as z-slabs, identical to slicing :meth:`get`.

        Streams page ranges of a one-page-per-plane plain TIFF; anything else is
        loaded whole through :meth:`get`.
        """
        source = self._page_source(t)
        return source if source is not None else ArrayZSlabSource(self.get(t))

    def streams(self, t: int) -> bool:
        """Whether :meth:`slab_source` streams the mask at ``t`` (reads headers only, no pixels)."""
        source = self._page_source(t)
        if source is None:
            return False
        source.close()
        return True

    def _page_source(self, t: int) -> TiffZSlabSource | None:
        path = self._locate(t)
        return TiffZSlabSource.open(path, _as_integer_labels) if is_plain_tiff(path) else None

    def _locate(self, t: int) -> str:
        path = format_dir_path(self.masks, self.mask_pattern, t, None)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Mask not found for t={t}: {path}")
        return path
