"""A tiled scratch array read and written with explicit file I/O (no memory map), for the out-of-core ``yf``.

Windows keeps the pages of a memory-mapped scratch in the process's working set, and a scratch larger than RAM is then
read by page faults, a cluster at a time; writing the pages back after every pass rewrites them as often as the
passes dirty them (PLAN §16.12: at 44 Gvox, 6.1x yf written, +36 % against WSL). :class:`TiledScratch` stores a
(Lz, Ly, Lx, C) array as tiles of (tz, ty, tx, C) in file order (tz, ty, tx), each padded to a whole number of 4 KiB
sectors, and moves whole tiles between the file and RAM with positional reads and writes -- unbuffered on Windows
(``FILE_FLAG_NO_BUFFERING``: no page cache, no working set). The passes then read a band of it into RAM, work on the
band and write it back once. It stores values, never computes them: what is read is exactly what was written.
"""

from __future__ import annotations

import logging
import os
import tempfile
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

SECTOR = 4096
DEFAULT_TILE = (2, 32, 64)  # 64 KiB float32 x4 tiles: sector-aligned; a 32-row band of planes


def _aligned(nbytes: int) -> np.ndarray:
    """A uint8 buffer of ``nbytes`` whose address is sector-aligned (unbuffered I/O needs it)."""
    raw = np.empty(nbytes + SECTOR, np.uint8)
    start = (-raw.ctypes.data) % SECTOR
    return raw[start : start + nbytes]


class _PosixFile:
    """Positional reads and writes on an anonymous temporary file."""

    def __init__(self, directory: Path, nbytes: int):
        self._f = tempfile.TemporaryFile(dir=directory, prefix="bfs_ooc_tiles_")
        self.fd = self._f.fileno()
        os.ftruncate(self.fd, nbytes)

    def read(self, buf: np.ndarray, offset: int) -> None:
        view, done = memoryview(buf).cast("B"), 0
        while done < view.nbytes:
            n = os.preadv(self.fd, [view[done:]], offset + done)
            if n <= 0:  # past the end of a sparse file: zeros
                view[done:] = b"\0" * (view.nbytes - done)
                return
            done += n

    def write(self, buf: np.ndarray, offset: int) -> None:
        view, done = memoryview(buf).cast("B"), 0
        while done < view.nbytes:
            done += os.pwritev(self.fd, [view[done:]], offset + done)

    def close(self) -> None:
        self._f.close()


class _WindowsFile:  # pragma: no cover - Windows only
    """Unbuffered, delete-on-close positional I/O (CreateFileW / ReadFile / WriteFile with an OVERLAPPED offset)."""

    def __init__(self, directory: Path, nbytes: int):
        import ctypes
        from ctypes import wintypes

        k = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        k.CreateFileW.restype = wintypes.HANDLE
        k.CreateFileW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
            wintypes.HANDLE,
        ]  # fmt: skip

        class Overlapped(ctypes.Structure):
            _fields_ = [
                ("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p), ("Offset", wintypes.DWORD),
                ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE),
            ]  # fmt: skip

        self._k, self._ctypes, self._ov = k, ctypes, Overlapped
        generic_rw, create_new = 0xC0000000, 1
        flags = 0x20000000 | 0x04000000 | 0x00000100  # NO_BUFFERING | DELETE_ON_CLOSE | ATTRIBUTE_TEMPORARY
        path = str(directory / f"bfs_ooc_tiles_{uuid.uuid4().hex}.tmp")
        self.handle = k.CreateFileW(path, generic_rw, 0, None, create_new, flags, None)
        if self.handle in (None, wintypes.HANDLE(-1).value):
            raise OSError(ctypes.get_last_error(), f"CreateFileW({path}) failed")  # type: ignore[attr-defined]
        size = ctypes.c_longlong(nbytes)
        k.SetFilePointerEx(self.handle, size, None, 0)
        if not k.SetEndOfFile(self.handle):
            raise OSError(ctypes.get_last_error(), f"cannot size {path} to {nbytes} bytes")  # type: ignore[attr-defined]

    def _io(self, fn: Any, buf: np.ndarray, offset: int) -> None:
        c = self._ctypes
        done = c.c_ulong(0)
        ov = self._ov()
        ov.Offset, ov.OffsetHigh = offset & 0xFFFFFFFF, offset >> 32
        if not fn(self.handle, c.c_void_p(buf.ctypes.data), c.c_ulong(buf.nbytes), c.byref(done), c.byref(ov)):
            raise OSError(c.get_last_error(), f"{fn.__name__} of {buf.nbytes} bytes at {offset} failed")
        if done.value != buf.nbytes:
            raise OSError(f"{fn.__name__}: {done.value} of {buf.nbytes} bytes at {offset}")

    def read(self, buf: np.ndarray, offset: int) -> None:
        self._io(self._k.ReadFile, buf, offset)

    def write(self, buf: np.ndarray, offset: int) -> None:
        self._io(self._k.WriteFile, buf, offset)

    def close(self) -> None:
        # Idempotent: TiledScratch closes from close() and again from __del__, and a handle value closed twice
        # may by then belong to another file.
        handle, self.handle = self.handle, None
        if handle is not None:
            self._k.CloseHandle(handle)


class TiledScratch:
    """A (Lz, Ly, Lx, C) array on scratch in tiles of (tz, ty, tx, C), read and written a box at a time."""

    def __init__(
        self,
        shape: tuple[int, int, int, int],
        dtype: Any,
        directory: str | os.PathLike[str],
        tile: tuple[int, int, int] = DEFAULT_TILE,
    ):
        self.shape = tuple(int(n) for n in shape)
        self.dtype = np.dtype(dtype)
        self.tile = tuple(int(t) for t in tile)
        self.ntiles = tuple(-(-n // t) for n, t in zip(self.shape[:3], self.tile, strict=True))
        self.tile_bytes = int(np.prod(self.tile)) * self.shape[3] * self.dtype.itemsize
        self.stride = -(-self.tile_bytes // SECTOR) * SECTOR  # each tile starts on a sector
        self.nbytes = int(np.prod(self.ntiles)) * self.stride
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self._file = _WindowsFile(directory, self.nbytes) if os.name == "nt" else _PosixFile(directory, self.nbytes)
        self.read_bytes = self.written_bytes = 0

    def close(self) -> None:
        self._file.close()

    def __del__(self) -> None:  # the file goes with the store
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass

    def _offset(self, iz: int, iy: int, ix: int) -> int:
        return ((iz * self.ntiles[1] + iy) * self.ntiles[2] + ix) * self.stride

    def _runs(self, box: tuple[slice, slice, slice]) -> Iterator[tuple[int, int, int, int]]:
        """(iz, iy, ix0, ix1): the tiles under ``box``, as runs of consecutive tiles along x (one I/O each)."""
        lo = [s.start for s in box]
        hi = [s.stop for s in box]
        t = self.tile
        for iz in range(lo[0] // t[0], -(-hi[0] // t[0])):
            for iy in range(lo[1] // t[1], -(-hi[1] // t[1])):
                yield iz, iy, lo[2] // t[2], -(-hi[2] // t[2])

    def _box(self, index: tuple[Any, ...]) -> tuple[slice, slice, slice]:
        out = []
        for k in range(3):
            s = index[k] if k < len(index) else slice(None)
            a, b, step = (s if isinstance(s, slice) else slice(int(s), int(s) + 1)).indices(self.shape[k])
            if step != 1:
                raise ValueError("TiledScratch takes unit-step slices")
            out.append(slice(a, max(a, b)))
        return out[0], out[1], out[2]

    def _tiles(self, buf: np.ndarray, n: int) -> np.ndarray:
        """``buf`` (n tiles, sector-strided) as an (n, tz, ty, tx, C) array of the tiles' values."""
        return buf.reshape(n, self.stride)[:, : self.tile_bytes].view(self.dtype).reshape(n, *self.tile, self.shape[3])

    def _parts(
        self, box: tuple[slice, slice, slice], iz: int, iy: int, ix0: int, ix1: int
    ) -> Iterator[tuple[int, tuple[slice, slice, slice], tuple[slice, slice, slice]]]:
        """(j, the box's part in tile ix0 + j (tile coordinates), the same part in box coordinates)."""
        t = self.tile
        z0, y0 = iz * t[0], iy * t[1]
        zs = slice(max(box[0].start, z0), min(box[0].stop, z0 + t[0]))
        ys = slice(max(box[1].start, y0), min(box[1].stop, y0 + t[1]))
        for j in range(ix1 - ix0):
            x0 = (ix0 + j) * t[2]
            xs = slice(max(box[2].start, x0), min(box[2].stop, x0 + t[2]))
            yield (
                j,
                (
                    slice(zs.start - z0, zs.stop - z0),
                    slice(ys.start - y0, ys.stop - y0),
                    slice(xs.start - x0, xs.stop - x0),
                ),
                tuple(slice(s.start - b.start, s.stop - b.start) for s, b in zip((zs, ys, xs), box, strict=True)),  # type: ignore[misc]
            )

    def read(self, *index: Any) -> np.ndarray:
        """A copy of ``self[z0:z1, y0:y1, x0:x1]`` (all channels)."""
        box = self._box(index)
        out = np.empty((*(s.stop - s.start for s in box), self.shape[3]), self.dtype)
        if out.size == 0:
            return out
        for iz, iy, ix0, ix1 in self._runs(box):
            buf = _aligned((ix1 - ix0) * self.stride)
            self._file.read(buf, self._offset(iz, iy, ix0))
            self.read_bytes += buf.nbytes
            tiles = self._tiles(buf, ix1 - ix0)
            for j, in_tile, in_box in self._parts(box, iz, iy, ix0, ix1):
                out[in_box] = tiles[j][in_tile]
        return out

    def write(self, index: tuple[Any, ...], values: np.ndarray, channels: slice = slice(None)) -> None:
        """``self[z0:z1, y0:y1, x0:x1, channels] = values``; a run of tiles the box covers only in part is read first."""
        box = self._box(index)
        if any(s.stop == s.start for s in box):
            return
        t = self.tile
        for iz, iy, ix0, ix1 in self._runs(box):
            covers = (
                channels == slice(None)
                and box[0].start <= iz * t[0] and min(self.shape[0], (iz + 1) * t[0]) <= box[0].stop
                and box[1].start <= iy * t[1] and min(self.shape[1], (iy + 1) * t[1]) <= box[1].stop
                and box[2].start <= ix0 * t[2] and min(self.shape[2], ix1 * t[2]) <= box[2].stop
            )  # fmt: skip
            buf = _aligned((ix1 - ix0) * self.stride)
            if covers:
                buf[:] = 0  # the padding past the array's edge is never read back, but stays defined
            else:
                self._file.read(buf, self._offset(iz, iy, ix0))
                self.read_bytes += buf.nbytes
            tiles = self._tiles(buf, ix1 - ix0)
            for j, in_tile, in_box in self._parts(box, iz, iy, ix0, ix1):
                tiles[j][(*in_tile, channels)] = values[in_box]
            self._file.write(buf, self._offset(iz, iy, ix0))
            self.written_bytes += buf.nbytes


class TiledFlowSource:
    """``blockwise_dynamics.FlowSource`` over a tiled ``yf``: ``read`` returns (dP (3, z, y, x), cellprob (z, y, x))."""

    def __init__(self, yf: TiledScratch):
        self.yf = yf
        self.shape = (yf.shape[0], yf.shape[1], yf.shape[2])

    def read(self, zs: slice, ys: slice, xs: slice) -> tuple[np.ndarray, np.ndarray]:
        block = self.yf.read(zs, ys, xs)
        return block[..., :3].transpose(3, 0, 1, 2), block[..., 3]


class PlaneBands:
    """Planes of a tiled ``yf`` along ``axis`` (0: z, 1: y), held in RAM a band of ``rows`` planes at a time.

    :meth:`plane` gives a writable view of plane ``i`` (its band read from the store on first use, or zeros when
    ``fresh``); :meth:`done` counts it, and a band whose planes are all done is written back once and dropped.
    Planes finish out of order by at most a batch, so only the bands the batcher spans are ever held.
    """

    def __init__(self, yf: TiledScratch, axis: int, rows: int, fresh: bool = False):
        self.yf, self.axis, self.rows, self.fresh = yf, axis, max(1, int(rows)), fresh
        self.n = yf.shape[axis]
        self._bands: dict[int, np.ndarray] = {}
        self._left: dict[int, int] = {}
        self.peak_bands = 0

    def _index(self, b: int) -> tuple[slice, ...]:
        sl = slice(b * self.rows, min(self.n, (b + 1) * self.rows))
        return (sl,) if self.axis == 0 else (slice(None), sl)

    def plane(self, i: int) -> np.ndarray:
        b = i // self.rows
        if b not in self._bands:
            if self.fresh:
                shape = list(self.yf.shape)
                shape[self.axis] = min(self.n, (b + 1) * self.rows) - b * self.rows
                self._bands[b] = np.zeros(shape, self.yf.dtype)
            else:
                self._bands[b] = self.yf.read(*self._index(b))
            self._left[b] = self._bands[b].shape[self.axis]
            self.peak_bands = max(self.peak_bands, len(self._bands))
        k = i - b * self.rows
        return self._bands[b][k] if self.axis == 0 else self._bands[b][:, k]

    def done(self, i: int) -> None:
        b = i // self.rows
        self._left[b] -= 1
        if self._left[b] == 0:
            self.yf.write(self._index(b), self._bands.pop(b))
            del self._left[b]

    def finish(self) -> None:
        if self._bands:
            raise AssertionError(f"planes of bands {sorted(self._bands)} were never finished")
