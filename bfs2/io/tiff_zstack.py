"""Lazy z-slab access to a (Z, Y, X) TIFF stack, decoding only the planes asked for.

BFS2's preprocessing intermediates are zstd-compressed (Big)TIFFs with one page
per z-plane, so ``tifffile.memmap`` never applies to them and ``imread`` decodes
the whole volume. :class:`TiffZStack` behaves like a read-only NumPy array of the
volume -- ``shape``, ``dtype``, ``ndim``, ``nbytes``, ``len`` and indexing -- but
``stack[z0:z1]``, ``stack[[3, 9, 17]]`` or ``stack[z0:z1, ::2, ::2]`` decode only
those pages. Values are exactly what ``imread`` returns for the same voxels.

- An uncompressed contiguous stack is memory-mapped, as ``tifffile.memmap`` would.
- Any other layout (one page holding several planes, an RGB-style page of a stack
  with <= 4 planes written without ``photometric="minisblack"``) is read whole on
  first access, which is what every reader did before.
- ``np.asarray(stack)`` materializes the whole volume: correct, but only for code
  that really needs every voxel at once.

The API mirrors ``_TiffPlaneReader`` in the OME-Zarr converter (``read(z0, z1)``,
``read_rows``, ``paged``, ``close``) so the two can share one reader.

Only NumPy, tifffile and the standard library are imported: the Cellpose 3
denoise runner, which runs in its own environment and must not import ``bfs2``,
loads this file by path.
"""

from __future__ import annotations

import os
import threading
from typing import Any

import numpy as np
import tifffile

__all__ = ["TiffZStack", "TiffZStackView", "open_tiff_zstack"]


def _whole_volume_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    """The (Z, Y, X) a whole-series read is viewed as: a 2-D image is one plane, unit axes of a higher-D one dropped."""
    shape = tuple(int(d) for d in shape)
    if len(shape) == 2:
        return (1, *shape)
    if len(shape) > 3:
        return tuple(d for d in shape if d != 1)
    return shape


class TiffZStack:
    """Read-only, lazily decoded (Z, Y, X) view of a TIFF stack."""

    def __init__(self, path: str | os.PathLike[str], *, maxworkers: int | None = None) -> None:
        self.path = str(path)
        self.maxworkers = maxworkers
        self._lock = threading.Lock()
        self._whole: np.ndarray | None = None
        self._memmap: np.ndarray | None = None
        self._rows_store: Any = None
        self._rows: Any = None
        self._tf: Any = tifffile.TiffFile(self.path)
        try:
            series = self._tf.series[0]
            shape = tuple(int(d) for d in series.shape)
            self.dtype = np.dtype(series.dtype)
            page0 = series.pages[0]
            n_pages = len(series.pages)
            plane = tuple(int(d) for d in page0.shape)
            # One grayscale (Y, X) page per plane, and nothing else in the series: at most
            # one leading axis longer than 1 (an ImageJ/OME T or C axis makes it a hyperstack).
            leading = shape[:-2]
            if (
                len(plane) == 2
                and tuple(shape[-2:]) == plane
                and int(np.prod(leading, dtype=np.int64)) == n_pages
                and sum(1 for d in leading if d != 1) <= 1
            ):
                self.shape = (n_pages, plane[0], plane[1])
                self.paged = True
            else:
                # Read whole, but only on first access: the shape follows from the series.
                whole = _whole_volume_shape(shape)
                if len(whole) != 3:
                    raise ValueError(f"{self.path} holds a {shape} array, not a (Z, Y, X) stack")
                self.shape = (whole[0], whole[1], whole[2])
                self.paged = False
            # Row ranges decode only the strips a band touches (tifffile's zarr view
            # chunks a series by strip or tile).
            self.row_ranges = self.paged and tuple(shape) == self.shape
            if self.paged and getattr(series, "dataoffset", None) is not None and page0.is_memmappable:
                self._memmap = tifffile.memmap(self.path, mode="r")
                self._memmap = self._memmap.reshape(self.shape)
        except Exception:
            self._tf.close()
            raise

    # ----------------------------------------------------------------- array protocol
    @property
    def ndim(self) -> int:
        return 3

    @property
    def size(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64))

    @property
    def nbytes(self) -> int:
        return self.size * self.dtype.itemsize

    @property
    def plane_nbytes(self) -> int:
        return int(self.shape[1]) * int(self.shape[2]) * self.dtype.itemsize

    def __len__(self) -> int:
        return int(self.shape[0])

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        vol = self.read(0, self.shape[0])
        return vol if dtype is None else vol.astype(dtype, copy=False)

    def __getitem__(self, key) -> np.ndarray:
        if not isinstance(key, tuple):
            key = (key,)
        if any(k is Ellipsis for k in key):
            raise IndexError("TiffZStack does not support Ellipsis indexing")
        z_key, rest = key[0], key[1:]
        if len(rest) > 2:
            raise IndexError(f"too many indices for a 3-D stack: {key!r}")
        if isinstance(z_key, (int, np.integer)):
            z = int(z_key)
            if z < 0:
                z += self.shape[0]
            if not 0 <= z < self.shape[0]:
                raise IndexError(f"plane {z_key} is out of range for {self.shape[0]} planes")
            return self.read(z, z + 1)[0][rest] if rest else self.read(z, z + 1)[0]
        if isinstance(z_key, slice):
            start, stop, step = z_key.indices(self.shape[0])
            data = self.read(start, stop) if step == 1 else self.read_planes(range(start, stop, step))
        else:
            planes = np.asarray(z_key)
            if planes.dtype == bool:
                planes = np.flatnonzero(planes)
            planes = np.where(planes < 0, planes + self.shape[0], planes).astype(np.int64)
            data = self.read_planes(planes.tolist())
        return data[(slice(None), *rest)] if rest else data

    # ----------------------------------------------------------------------- reading
    def _read_whole(self) -> np.ndarray:
        if self._whole is None:
            vol = np.asarray(self._tf.asarray(maxworkers=self.maxworkers))
            vol = vol.reshape(_whole_volume_shape(vol.shape))
            if vol.shape != self.shape:
                raise ValueError(f"{self.path} decoded as {vol.shape}, expected a {self.shape} stack")
            self._whole = vol
        return self._whole

    def read(self, z0: int, z1: int) -> np.ndarray:
        """Planes ``z0:z1`` as a new (or, when memory-mapped, read-only view) array."""
        z0, z1 = max(0, int(z0)), min(self.shape[0], int(z1))
        if z1 <= z0:
            return np.empty((0, self.shape[1], self.shape[2]), dtype=self.dtype)
        if self._memmap is not None:
            return self._memmap[z0:z1]
        if not self.paged:
            return self._read_whole()[z0:z1]
        return self.read_planes(range(z0, z1))

    def read_planes(self, planes) -> np.ndarray:
        """The given plane indices (any order, repeats allowed) stacked as (n, Y, X)."""
        planes = [int(p) for p in planes]
        for p in planes:
            if not 0 <= p < self.shape[0]:
                raise IndexError(f"plane {p} is out of range for {self.shape[0]} planes")
        if not planes:
            return np.empty((0, self.shape[1], self.shape[2]), dtype=self.dtype)
        if self._memmap is not None:
            return self._memmap[planes]
        if not self.paged:
            return self._read_whole()[planes]
        unique = sorted(set(planes))
        with self._lock:
            data = self._tf.asarray(key=unique, series=0, maxworkers=self.maxworkers)
        data = np.asarray(data).reshape(len(unique), self.shape[1], self.shape[2])
        if unique == planes:
            return data
        where = {p: i for i, p in enumerate(unique)}
        return data[[where[p] for p in planes]]

    def read_rows(self, z0: int, z1: int, y0: int, y1: int) -> np.ndarray:
        """Rows ``y0:y1`` of planes ``z0:z1``, decoding only the strips they touch (needs ``row_ranges``)."""
        if not self.row_ranges:
            return self.read(z0, z1)[:, y0:y1]
        with self._lock:
            if self._rows is None:
                import zarr

                self._rows_store = self._tf.series[0].aszarr()
                self._rows = zarr.open_array(self._rows_store, mode="r")
            return np.asarray(self._rows[z0:z1, y0:y1])

    def crop_yx(self, y: slice, x: slice) -> TiffZStackView:
        """A lazily read (Z, y, x) crop of this stack (planes decode only when indexed)."""
        return TiffZStackView(self, y, x)

    def iter_slabs(self, planes_per_slab: int):
        """Yield ``(z0, z1, planes)`` covering the stack in order."""
        step = max(1, int(planes_per_slab))
        for z0 in range(0, self.shape[0], step):
            z1 = min(self.shape[0], z0 + step)
            yield z0, z1, self.read(z0, z1)

    def close(self) -> None:
        self._whole = None
        self._memmap = None
        self._rows = None
        if self._rows_store is not None:
            self._rows_store.close()
            self._rows_store = None
        self._tf.close()

    def __enter__(self) -> TiffZStack:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        kind = "memmap" if self._memmap is not None else ("paged" if self.paged else "whole")
        return f"TiffZStack({self.path!r}, shape={self.shape}, dtype={self.dtype}, {kind})"


class TiffZStackView:
    """A (Z, y, x) crop of a :class:`TiffZStack`, read lazily like the stack itself."""

    def __init__(self, parent: TiffZStack, y: slice, x: slice) -> None:
        self.parent = parent
        self._y, self._x = y, x
        self.dtype = parent.dtype
        self.paged = parent.paged
        ny = len(range(parent.shape[1])[y])
        nx = len(range(parent.shape[2])[x])
        self.shape = (int(parent.shape[0]), ny, nx)

    ndim = TiffZStack.ndim
    size = TiffZStack.size
    nbytes = TiffZStack.nbytes
    plane_nbytes = TiffZStack.plane_nbytes
    __len__ = TiffZStack.__len__

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        vol = self.read(0, self.shape[0])
        return vol if dtype is None else vol.astype(dtype, copy=False)

    def __getitem__(self, key) -> np.ndarray:
        if not isinstance(key, tuple):
            key = (key,)
        z_key, rest = key[0], key[1:]
        if len(rest) > 2:
            raise IndexError(f"too many indices for a 3-D stack: {key!r}")
        planes = self.parent[z_key]
        data = planes[self._y, self._x] if planes.ndim == 2 else planes[:, self._y, self._x]
        if not rest:
            return data
        return data[rest] if planes.ndim == 2 else data[(slice(None), *rest)]

    def read(self, z0: int, z1: int) -> np.ndarray:
        return self.parent.read(z0, z1)[:, self._y, self._x]

    def read_planes(self, planes) -> np.ndarray:
        return self.parent.read_planes(planes)[:, self._y, self._x]

    def close(self) -> None:
        self.parent.close()


def open_tiff_zstack(path: str | os.PathLike[str], *, maxworkers: int | None = None) -> TiffZStack:
    """Open ``path`` as a lazily decoded (Z, Y, X) stack."""
    return TiffZStack(path, maxworkers=maxworkers)
