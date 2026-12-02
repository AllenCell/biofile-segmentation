"""A (Z, Y, X) volume read a z-range at a time, from any reader.

Code that has to run on a volume too large for host RAM (crop detection on a
100+ Gvox reference stack) takes a :class:`ZSlabSource` instead of an array. The
source wraps whatever can read planes ``z0:z1`` -- a :class:`~bfs2.io.tiff_zstack.TiffZStack`,
an ND2/CZI reader's ``read_zstack(crop=...)``, a dask array -- and reads nothing
until asked. Indexing reads only the planes the key names, so helpers written for
an in-RAM stack (``vol[z]``, ``vol[a:b:s, y0:y1:8, x0:x1:8]``) run on a source
unchanged. ``np.asarray(source)`` raises instead of reading the whole volume:
reaching it means some code still needs every voxel at once, which is exactly the
bug a source exists to surface.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

__all__ = ["ZSlabSource", "as_zslab_source", "dask_zslab_source", "reader_zslab_source"]


class ZSlabSource:
    """A read-only (Z, Y, X) volume whose planes are read on demand.

    ``read(z0, z1)`` must return planes ``z0:z1`` as a ``(z1 - z0, Y, X)`` array of
    ``dtype``; the source checks both, so a reader that silently returns the wrong
    region fails at the read instead of skewing a statistic.
    """

    ndim = 3

    def __init__(
        self,
        read: Callable[[int, int], Any],
        shape: tuple[int, int, int],
        dtype: Any,
        *,
        close: Callable[[], None] | None = None,
    ) -> None:
        if len(shape) != 3:
            raise ValueError(f"a ZSlabSource is (Z, Y, X); got shape {shape}")
        self.shape: tuple[int, int, int] = (int(shape[0]), int(shape[1]), int(shape[2]))
        self.dtype = np.dtype(dtype)
        self._read = read
        self._close = close

    @property
    def size(self) -> int:
        return self.shape[0] * self.shape[1] * self.shape[2]

    @property
    def nbytes(self) -> int:
        return self.size * self.dtype.itemsize

    @property
    def plane_nbytes(self) -> int:
        return self.shape[1] * self.shape[2] * self.dtype.itemsize

    def __len__(self) -> int:
        return self.shape[0]

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        raise TypeError(
            f"refusing to read a whole {self.shape} ZSlabSource into memory; read it with "
            f"read(z0, z1) or iter_slabs() (this volume is a source because it may not fit)"
        )

    def read(self, z0: int, z1: int) -> np.ndarray:
        """Planes ``z0:z1`` (clamped to the volume) as an array."""
        z0, z1 = max(0, int(z0)), min(self.shape[0], int(z1))
        if z1 <= z0:
            return np.empty((0, self.shape[1], self.shape[2]), dtype=self.dtype)
        data = np.asarray(self._read(z0, z1))
        want = (z1 - z0, self.shape[1], self.shape[2])
        if data.shape != want or data.dtype != self.dtype:
            raise ValueError(
                f"reader returned {data.shape} {data.dtype} for planes {z0}:{z1}; expected {want} {self.dtype}"
            )
        return data

    def read_planes(self, planes) -> np.ndarray:
        """The given plane indices (any order) stacked as (n, Y, X), reading each contiguous run once."""
        planes = [int(p) for p in planes]
        for p in planes:
            if not 0 <= p < self.shape[0]:
                raise IndexError(f"plane {p} is out of range for {self.shape[0]} planes")
        out = np.empty((len(planes), self.shape[1], self.shape[2]), dtype=self.dtype)
        i = 0
        while i < len(planes):
            j = i + 1
            while j < len(planes) and planes[j] == planes[j - 1] + 1:
                j += 1
            out[i:j] = self.read(planes[i], planes[j - 1] + 1)
            i = j
        return out

    def __getitem__(self, key) -> np.ndarray:
        if not isinstance(key, tuple):
            key = (key,)
        if any(k is Ellipsis for k in key) or len(key) > 3:
            raise IndexError(f"unsupported index for a 3-D source: {key!r}")
        z_key, rest = key[0], key[1:]
        if isinstance(z_key, (int, np.integer)):
            z = range(self.shape[0])[int(z_key)]
            plane = self.read(z, z + 1)[0]
            return plane[rest] if rest else plane
        if not isinstance(z_key, slice):
            raise TypeError(f"a ZSlabSource is indexed along Z by an int or a slice, not {type(z_key).__name__}")
        planes = range(self.shape[0])[z_key]
        if not rest:
            return self.read(planes.start, planes.stop) if planes.step == 1 else self.read_planes(planes)
        if not planes:
            return self.read(0, 0)[(slice(None), *rest)]
        # Index plane by plane, so a subsampled key never holds its full planes at once.
        return np.stack([self.read(z, z + 1)[0][rest] for z in planes])

    def iter_slabs(self, planes_per_slab: int) -> Iterator[tuple[int, int, np.ndarray]]:
        """Yield ``(z0, z1, planes)`` covering the volume in order."""
        step = max(1, int(planes_per_slab))
        for z0 in range(0, self.shape[0], step):
            z1 = min(self.shape[0], z0 + step)
            yield z0, z1, self.read(z0, z1)

    def crop(self, z: slice = slice(None), y: slice = slice(None), x: slice = slice(None)) -> ZSlabSource:
        """A source over ``volume[z, y, x]`` (unit steps), read lazily like this one."""
        zr, yr, xr = (range(n)[s] for n, s in zip(self.shape, (z, y, x), strict=True))
        if zr.step != 1 or yr.step != 1 or xr.step != 1:
            raise ValueError("ZSlabSource.crop takes unit-step slices")
        ys, xs = slice(yr.start, yr.stop), slice(xr.start, xr.stop)

        def read(z0: int, z1: int) -> np.ndarray:
            return self.read(zr.start + z0, zr.start + z1)[:, ys, xs]

        return ZSlabSource(read, (len(zr), len(yr), len(xr)), self.dtype)

    def crop_yx(self, y: slice, x: slice) -> ZSlabSource:
        """A source over ``volume[:, y, x]``."""
        return self.crop(slice(None), y, x)

    def map(self, fn: Callable[[np.ndarray], np.ndarray], dtype: Any = None) -> ZSlabSource:
        """A source whose planes are ``fn(planes)`` -- for a per-voxel (or per-plane) transform only."""
        return ZSlabSource(lambda z0, z1: fn(self.read(z0, z1)), self.shape, dtype or self.dtype)

    def close(self) -> None:
        if self._close is not None:
            self._close()

    def __repr__(self) -> str:
        return f"ZSlabSource(shape={self.shape}, dtype={self.dtype})"


def reader_zslab_source(reader: Any, *, t: int, c: int, s: int = 0, **read_kwargs: Any) -> ZSlabSource:
    """A source over one (t, c, s) z-stack of an ND2/CZI reader, read through ``read_zstack(crop=...)``.

    ``reader`` needs ``num_z``, ``dtype``, the plane size (``scene_shape(s)``, as a
    CZI reader's scenes differ in size, else ``height``/``width``) and a
    ``read_zstack(t, c, s, crop=(z0, z1, y0, y1, x0, x1), ...)`` whose Y/X crop is
    relative to the scene; it must stay open while the source is read.
    """
    plane = reader.scene_shape(s) if hasattr(reader, "scene_shape") else (reader.height, reader.width)
    shape = (int(reader.num_z), int(plane[0]), int(plane[1]))

    def read(z0: int, z1: int) -> np.ndarray:
        return reader.read_zstack(t=t, c=c, s=s, crop=(z0, z1, 0, shape[1], 0, shape[2]), **read_kwargs)

    return ZSlabSource(read, shape, reader.dtype)


def dask_zslab_source(array: Any) -> ZSlabSource:
    """A source over a lazy (Z, Y, X) dask array (``BioImage.get_image_dask_data("ZYX", ...)``)."""
    if array.ndim != 3:
        raise ValueError(f"expected a (Z, Y, X) array, got shape {array.shape}")
    return ZSlabSource(lambda z0, z1: np.asarray(array[z0:z1].compute()), tuple(array.shape), array.dtype)


def as_zslab_source(volume: Any) -> ZSlabSource:
    """``volume`` as a source: a source unchanged, anything with ``read``/``shape``/``dtype`` wrapped, an array viewed."""
    if isinstance(volume, ZSlabSource):
        return volume
    if hasattr(volume, "read") and hasattr(volume, "shape") and hasattr(volume, "dtype"):
        return ZSlabSource(volume.read, tuple(volume.shape), volume.dtype, close=getattr(volume, "close", None))
    array = np.asarray(volume)
    if array.ndim != 3:
        raise ValueError(f"expected a (Z, Y, X) volume, got shape {array.shape}")
    return ZSlabSource(lambda z0, z1: array[z0:z1], array.shape, array.dtype)
