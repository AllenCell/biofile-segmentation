"""Out-of-core network stage: the stretched, normalised input computed on the fly, Cellpose's ``run_3D`` pass by
pass over whole planes with ``yf`` on scratch, and the flow smoothing as a sweep over y-slabs.

**Input.** On the in-RAM path the network sees, per channel, ``normalize99(stretch(v))`` of the cropped
downsampled volume: BFS's percentile stretch ``clip((float32(v) - lo) / (hi - lo + 1e-10), 0, 1)``
(``percentile_stretch.normalize_then_filter`` with precomputed values), then Cellpose's ``normalize_img``
(``norm3D``): per channel, if ``np.ptp > 0``, ``x -= x01; x /= (x99 - x01)`` with x01 / x99 the 1st / 99th
percentiles of normalize99's strided subsample (``downsample=True``), zeros when ``x99 - x01 <= 1e-3`` or the
channel is flat. Every step is elementwise with scalar constants, so :class:`ChannelMap` applies them to any
block of the raw input and :func:`fit_normalize99` finds the constants from a streaming min/max and the same
subsample: the input is never held as a float32 volume (anisotropy 1). A composite channel can chain two
normalisations (the cell eval's nuclei channel is the nuclei input after the nuclei eval normalised it in
place, which is what the in-RAM path's sequential order feeds it).

**Network.** :func:`run_3d` is ``cellpose.core.run_3D``: the YX, ZY and ZX passes in that order, every
plane whole, in Cellpose's plane order, tiled with Cellpose's grid and batched by band_run3d's ``_Batcher``
with the ``same_slot`` policy. With whole planes in order every Cellpose batch is formed as Cellpose forms it
-- the same tiles in the same slots at the same batch size -- and nothing is padded or re-run, so each tile's
output is the one Cellpose gets, for any network. Each plane is averaged by Cellpose's ``average_tiles`` and
added into ``yf`` (on scratch) as run_3D adds it: ``yf = ((0 + YX) + ZY) + ZX`` per voxel. The ZX pass runs
in chunks of whole Cellpose plane groups so a chunk boundary never splits a batch. An anisotropic input is
resized along z one whole y-plane at a time (as ``resize_image_3d`` does) into scratch first, and ``yf``
resampled back the same way (``CellposeModel._run_net``).

**Smoothing.** :func:`smooth_flows` is ``gaussian_filter(dP, [0, *sigma])`` written back into ``yf``'s flow
channels: a sweep over y-slabs doing the z, y and x passes with the same ``gaussian_filter1d`` calls. Each
output element of a pass is computed from the same window of the same float32 line values (``correlate1d``
works per line, in doubles, rounding to float32 between passes as ``gaussian_filter`` does); the y-pass sees
an ``int(4 sigma + 0.5)``-row halo of z-filtered rows (kept from the previous slab, never recomputed) and the
volume's own 'reflect' ends only at the volume's ends.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from bfs2.segmentation import band_run3d, ooc_store, ooc_tiled

logger = logging.getLogger(__name__)

Box = tuple[int, int, int, int, int, int]  # z0, z1, y0, y1, x0, x1


# --------------------------------------------------------------------------------------------------
# The network input as an elementwise map of the raw (downsampled) input
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Stretch:
    """``normalize_then_filter``'s stretch with precomputed values: ``clip((f32(v) - lo) / (hi - lo + 1e-10), 0, 1)``."""

    lo: float
    hi: float

    def __call__(self, v: np.ndarray) -> np.ndarray:
        x = v.astype(np.float32)
        x = (x - self.lo) / (self.hi - self.lo + 1e-10)
        return np.clip(x, 0.0, 1.0)


@dataclass(frozen=True)
class Normalize99:
    """One channel of Cellpose's ``normalize_img`` (norm3D): ``(x - x01) / (x99 - x01)``, or zeros."""

    zero: bool
    x01: Any = None
    scale: Any = None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.zero:
            return np.zeros_like(x)
        x = x - self.x01
        x /= self.scale
        return x


@dataclass(frozen=True)
class ChannelMap:
    """raw value -> network input of one channel: an optional stretch, then 0-2 normalisations."""

    stretch: Stretch | None
    norms: tuple[Normalize99, ...] = field(default=())

    def __call__(self, v: np.ndarray) -> np.ndarray:
        x = self.stretch(v) if self.stretch is not None else v.astype(np.float32)
        for norm in self.norms:
            x = norm(x)
        return x

    def then(self, norm: Normalize99) -> ChannelMap:
        return ChannelMap(self.stretch, (*self.norms, norm))


def _box_slices(box: Box) -> tuple[slice, slice, slice]:
    return slice(box[0], box[1]), slice(box[2], box[3]), slice(box[4], box[5])


def _slab_rows(n_rows: int, row_bytes: int, budget: int) -> int:
    return int(max(1, min(n_rows, budget // max(1, row_bytes))))


def fit_normalize99(
    raw: Any, box: Box, pre: ChannelMap, budget: int, *, lower: float = 1.0, upper: float = 99.0
) -> Normalize99:
    """The constants ``normalize_img`` (norm3D, ``downsample=True``) finds for the channel ``pre(raw[box])``.

    ``np.ptp(x) > 0`` from a streaming min / max; x01 / x99 = ``np.percentile`` of normalize99's strided
    subsample (the whole channel when it has at most 224**3 voxels), computed on that subsample only.
    """
    zs, ys, xs = _box_slices(box)
    shape = (box[1] - box[0], box[3] - box[2], box[5] - box[4])
    rows = _slab_rows(shape[0], shape[1] * shape[2] * 12, budget)
    lo = hi = None
    for z in range(box[0], box[1], rows):
        x = pre(np.asarray(raw[z : min(box[1], z + rows), ys, xs]))
        lo = x.min() if lo is None else min(lo, x.min())
        hi = x.max() if hi is None else max(hi, x.max())
    if not np.float32(hi) - np.float32(lo) > 0.0:  # np.ptp(img_norm[..., c]) > 0.
        return Normalize99(zero=True)
    size = shape[0] * shape[1] * shape[2]
    if size > 224**3:
        nskip = [max(1, shape[i] // 224) for i in range(3)]
        nskip[0] = max(1, shape[0] // 50)
        sub = pre(
            np.asarray(
                raw[slice(box[0], box[1], nskip[0]), slice(box[2], box[3], nskip[1]), slice(box[4], box[5], nskip[2])]
            )
        )
    else:
        sub = pre(np.asarray(raw[zs, ys, xs]))
    x01 = np.percentile(sub, lower)
    x99 = np.percentile(sub, upper)
    if x99 - x01 > 1e-3:
        return Normalize99(zero=False, x01=x01, scale=x99 - x01)
    return Normalize99(zero=True)


class NetInput:
    """The network input ``(Lz, Ly, Lx, nchan)`` float32 over ``box``, computed per block from the raw channels."""

    def __init__(self, raws: Sequence[Any], maps: Sequence[ChannelMap], box: Box):
        if len(raws) != len(maps):
            raise ValueError("one ChannelMap per raw channel")
        self.raws, self.maps, self.box = list(raws), list(maps), box
        self.shape = (box[1] - box[0], box[3] - box[2], box[5] - box[4], len(raws))

    def block(self, zs: slice, ys: slice, xs: slice) -> np.ndarray:
        z0, _, y0, _, x0, _ = self.box
        src = (
            slice(z0 + (zs.start or 0), z0 + (self.shape[0] if zs.stop is None else zs.stop), zs.step),
            slice(y0 + (ys.start or 0), y0 + (self.shape[1] if ys.stop is None else ys.stop), ys.step),
            slice(x0 + (xs.start or 0), x0 + (self.shape[2] if xs.stop is None else xs.stop), xs.step),
        )
        chans = [m(np.asarray(r[src])) for r, m in zip(self.raws, self.maps, strict=True)]
        return np.stack(chans, axis=-1) if len(chans) > 1 else chans[0][..., None]

    def prefetch(self, zs: slice, ys: slice, xs: slice) -> None:
        """Ask for the raw regions a later ``block(zs, ys, xs)`` reads (unit-step, in-range slices)."""
        z0, _, y0, _, x0, _ = self.box
        src = tuple(
            slice(o + (s.start or 0), o + (n if s.stop is None else min(n, s.stop)))
            for o, s, n in ((z0, zs, self.shape[0]), (y0, ys, self.shape[1]), (x0, xs, self.shape[2]))
        )
        for r in self.raws:
            ooc_store.prefetch(r, *src)

    def release(self, zs: slice, ys: slice, xs: slice) -> None:
        """The raw regions a ``block(zs, ys, xs)`` read are done with (see :func:`ooc_store.release`)."""
        z0, _, y0, _, x0, _ = self.box
        src = tuple(
            slice(o + (s.start or 0), o + (n if s.stop is None else min(n, s.stop)))
            for o, s, n in ((z0, zs, self.shape[0]), (y0, ys, self.shape[1]), (x0, xs, self.shape[2]))
        )
        for r in self.raws:
            ooc_store.release(r, *src)


class ArrayInput:
    """A materialised network input (the z-resized scratch copy)."""

    def __init__(self, x: Any):
        self.x = x
        self.shape = tuple(int(n) for n in x.shape)

    def block(self, zs: slice, ys: slice, xs: slice) -> np.ndarray:
        return np.asarray(self.x[zs, ys, xs])

    def prefetch(self, zs: slice, ys: slice, xs: slice) -> None:
        ooc_store.prefetch(self.x, zs, ys, xs)

    def release(self, zs: slice, ys: slice, xs: slice) -> None:
        ooc_store.release(self.x, zs, ys, xs)


def resize_input_z(source: NetInput | ArrayInput, Lz_new: int, out: Any, budget: int) -> None:
    """``transforms.resize_image_3d(x, (Lz_new, Ly, Lx))`` into ``out``: a band of whole y-planes at a time."""
    from cellpose import transforms

    Lz, Ly, Lx, nchan = source.shape
    rows = _slab_rows(Ly, (Lz + 2 * Lz_new) * Lx * nchan * 4 * 2, budget)
    for y0 in range(0, Ly, rows):
        ooc_store.throttle()
        y1 = min(Ly, y0 + rows)
        source.prefetch(slice(None), slice(y1, y1 + rows), slice(None))
        block = source.block(slice(None), slice(y0, y1), slice(None))
        out[:, y0:y1] = transforms.resize_image_3d(block, (Lz_new, y1 - y0, Lx), no_channels=False)
        source.release(slice(None), slice(y0, y1), slice(None))
        ooc_store.release(out, slice(None), slice(y0, y1))


def resample_yf_z(yf_net: Any, Lz: int, out: Any, budget: int) -> None:
    """``_run_net``'s ``resize_image_3d(yf, shape[:-1], no_channels=False)``, a band of whole y-planes at a time."""
    from cellpose import transforms

    Lzn, Ly, Lx, _ = yf_net.shape
    rows = _slab_rows(Ly, (Lzn + 2 * Lz) * Lx * 16 * 2, budget)
    for y0 in range(0, Ly, rows):
        ooc_store.throttle()
        y1 = min(Ly, y0 + rows)
        ooc_store.prefetch(yf_net, slice(None), slice(y1, y1 + rows))
        part = (
            yf_net.read(slice(None), slice(y0, y1))
            if isinstance(yf_net, ooc_tiled.TiledScratch)
            else np.asarray(yf_net[:, y0:y1])
        )
        resized = transforms.resize_image_3d(part, (Lz, y1 - y0, Lx), no_channels=False)
        if isinstance(out, ooc_tiled.TiledScratch):
            out.write((slice(None), slice(y0, y1)), resized)
        else:
            out[:, y0:y1] = resized
        ooc_store.release(yf_net, slice(None), slice(y0, y1))
        ooc_store.release(out, slice(None), slice(y0, y1))


# --------------------------------------------------------------------------------------------------
# run_3D, pass by pass over whole planes
# --------------------------------------------------------------------------------------------------


_AHEAD = 8  # ZY planes asked for at a time, one batch ahead


def _new_stats() -> dict[str, Any]:
    return {"forwards": 0, "slotted_forwards": 0, "tiles": 0, "padding_tiles": 0, "pass_seconds": {}, "pass_detail": {}}


class _Clock:
    """Seconds spent building the network input and moving yf to / from scratch, per run_3D pass (the rest of a
    pass is the forwards and the tile stitching): ``with clock("input"): ...``."""

    def __init__(self) -> None:
        self.seconds = {"input": 0.0, "yf_io": 0.0}

    @contextlib.contextmanager
    def __call__(self, kind: str) -> Iterator[None]:
        t = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[kind] += time.perf_counter() - t

    def record(self, stats: dict[str, Any], name: str) -> None:
        stats.setdefault("pass_detail", {})[name] = {f"{k}_s": round(v, 3) for k, v in self.seconds.items()}
        self.seconds = dict.fromkeys(self.seconds, 0.0)


def run_3d(
    net: Any,
    source: NetInput | ArrayInput,
    yf: Any,
    *,
    batch_size: int,
    bsize: int,
    tile_overlap: float = 0.1,
    budget: int,
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """``yf[...] = cellpose.core.run_3D(net, x, batch_size, False, tile_overlap, bsize)[0]`` with ``x`` read
    plane by plane from ``source`` and ``yf`` (zeroed, ``(Lz, Ly, Lx, 4)`` float32) a scratch array."""
    from bfs2.segmentation.band_run3d import _FLOW_DEST, _adder, _Batcher, _Grids, _run_plane, cellpose_batch_of

    problems = band_run3d._unreproduced(False, tile_overlap, "same_slot")
    if problems:
        from bfs2.segmentation.blockwise_dynamics import CellposeInternalsChanged

        raise CellposeInternalsChanged("out-of-core run_3D: " + "; ".join(problems))
    Lz, Ly, Lx, nchan = source.shape
    if tuple(yf.shape) != (Lz, Ly, Lx, 4):
        raise ValueError(f"yf must be {(Lz, Ly, Lx, 4)}, got {tuple(yf.shape)}")
    stats = _new_stats() if stats is None else stats
    g = _Grids.of(Lz, Ly, Lx, bsize, tile_overlap)
    n_planes = (Lz, Ly, Lx)
    ntiles = [len(a.starts) * len(b.starts) for a, b in (g.yx, g.zy, g.zx)]
    batcher = _Batcher(net, batch_size, "same_slot", nchan, bsize, stats)
    stats["cellpose_tiles"] = sum(n * t for n, t in zip(n_planes, ntiles, strict=True))

    def info(p: int, plane: int) -> Callable[[int], tuple[int, int, tuple[int, int]]]:
        return lambda t: cellpose_batch_of(plane, t, n_planes[p], ntiles[p], batch_size)

    clock = _Clock()
    tiled = isinstance(yf, ooc_tiled.TiledScratch)  # explicit band I/O: planes held in RAM a band at a time
    zbands = ooc_tiled.PlaneBands(yf, 0, yf.tile[0], fresh=True) if tiled else None
    t0 = time.perf_counter()
    for z in range(Lz):  # YX planes: rows y, columns x; yf is zero, so yf[z] = 0 + the plane's output
        ooc_store.throttle()  # Windows: wait while the scratch writer is behind
        source.prefetch(slice(z + 1, z + 2), slice(None), slice(None))
        dest = zbands.plane(z) if zbands is not None else np.zeros((Ly, Lx, 4), np.float32)

        def add_yx(o: np.ndarray, z: int = z, dest: np.ndarray = dest) -> None:
            _adder(dest, _FLOW_DEST[0])(o)
            with clock("yf_io"):
                if zbands is not None:
                    zbands.done(z)
                else:
                    yf[z] = dest
            ooc_store.release(yf, z)

        with clock("input"):
            plane = source.block(slice(z, z + 1), slice(None), slice(None))[0]
        _run_plane(batcher, plane, 0, 0, *g.yx, g.yx[0].all, g.yx[1].all, (0, Ly), (0, Lx), add_yx, info(0, z))
        source.release(slice(z, z + 1), slice(None), slice(None))  # its tiles are in the batch buffer now
    batcher.flush()
    if zbands is not None:
        zbands.finish()
    stats["pass_seconds"]["YX"] = round(time.perf_counter() - t0, 3)
    clock.record(stats, "YX")

    ybands = None
    if tiled:  # bands of whole tile rows, as many as a quarter of the budget holds
        rows = max(1, budget // 4 // (Lz * Lx * 16))
        ybands = ooc_tiled.PlaneBands(yf, 1, rows // yf.tile[1] * yf.tile[1] if rows >= yf.tile[1] else rows)
    t0 = time.perf_counter()
    for y in range(Ly):  # ZY planes: rows z, columns x; read-modify-write of yf[:, y]
        ooc_store.throttle()
        if y % _AHEAD == 0:  # the planes after the next _AHEAD ones (the first _AHEAD at y = 0 too)
            for a, b in ([(0, _AHEAD)] if y == 0 else []) + [(y + _AHEAD, y + 2 * _AHEAD)]:
                source.prefetch(slice(None), slice(a, min(Ly, b)), slice(None))
                ooc_store.prefetch(yf, slice(None), slice(a, min(Ly, b)))

        def add_zy(o: np.ndarray, y: int = y) -> None:
            with clock("yf_io"):
                buf = ybands.plane(y) if ybands is not None else np.array(yf[:, y])
            _adder(buf, _FLOW_DEST[1])(o)
            with clock("yf_io"):
                if ybands is not None:
                    ybands.done(y)
                else:
                    yf[:, y] = buf
            ooc_store.release(yf, slice(None), y)

        with clock("input"):
            plane = source.block(slice(None), slice(y, y + 1), slice(None))[:, 0]
        _run_plane(batcher, plane, 0, 0, *g.zy, g.zy[0].all, g.zy[1].all, (0, Lz), (0, Lx), add_zy, info(1, y))
        source.release(slice(None), slice(y, y + 1), slice(None))
    batcher.flush()
    if ybands is not None:
        ybands.finish()
    stats["pass_seconds"]["ZY"] = round(time.perf_counter() - t0, 3)
    clock.record(stats, "ZY")

    t0 = time.perf_counter()
    group = max(1, batch_size // ntiles[2])  # Cellpose's planes per batch group: never split by a chunk boundary
    per_x = Lz * Ly * (16 + 12 * nchan) + 1
    k = max(group, (budget // 2 // per_x) // group * group)
    for x0 in range(0, Lx, k):  # ZX planes: rows z, columns y, in chunks of whole plane groups
        ooc_store.throttle()
        x1 = min(Lx, x0 + k)
        for a, b in ([(x0, x1)] if x0 == 0 else []) + [(x1, min(Lx, x1 + k))]:  # this chunk (first) and the next
            source.prefetch(slice(None), slice(None), slice(a, b))
            ooc_store.prefetch(yf, slice(None), slice(None), slice(a, b))
        with clock("input"):
            chunk = source.block(slice(None), slice(None), slice(x0, x1))
        with clock("yf_io"):
            acc = yf.read(slice(None), slice(None), slice(x0, x1)) if tiled else np.array(yf[:, :, x0:x1])
        for x in range(x0, x1):
            plane = chunk[:, :, x - x0]
            dest = acc[:, :, x - x0]
            _run_plane(
                batcher, plane, 0, 0, *g.zx, g.zx[0].all, g.zx[1].all, (0, Lz), (0, Ly),
                _adder(dest, _FLOW_DEST[2]), info(2, x),
            )  # fmt: skip
        batcher.flush()
        with clock("yf_io"):
            if tiled:
                yf.write((slice(None), slice(None), slice(x0, x1)), acc)
            else:
                yf[:, :, x0:x1] = acc
        ooc_store.release(yf, slice(None), slice(None), slice(x0, x1))
        source.release(slice(None), slice(None), slice(x0, x1))
        del chunk, acc
    stats["pass_seconds"]["ZX"] = round(time.perf_counter() - t0, 3)
    clock.record(stats, "ZX")
    stats["zx_chunk_planes"] = int(k)
    if stats["padding_tiles"]:  # pragma: no cover - whole planes in order fill every batch
        raise AssertionError(f"out-of-core run_3D padded {stats['padding_tiles']} tiles: a batch was split")
    return stats


# --------------------------------------------------------------------------------------------------
# Flow smoothing: gaussian_filter(dP, [0, *sigma]) as a y-slab sweep, in place in yf
# --------------------------------------------------------------------------------------------------

_TRUNCATE = 4.0


class ForegroundCores:
    """Which cores of a block grid hold foreground (``cellprob > threshold``), counted from rows of ``yf``."""

    def __init__(self, shape: Sequence[int], threshold: float, block: Sequence[int]):
        self.threshold = threshold
        self.block = tuple(int(b) for b in block)
        self.counts = np.zeros(tuple(-(-int(n) // b) for n, b in zip(shape, self.block, strict=True)), np.int64)

    def add_rows(self, cellprob_rows: np.ndarray, y0: int) -> None:
        """Count the foreground of rows ``y0 ..`` (``cellprob_rows``: (Lz, n, Lx)) into their cores."""
        bz, by, bx = self.block
        fg = cellprob_rows > self.threshold
        Lz, n, Lx = fg.shape
        per = np.add.reduceat(
            np.add.reduceat(fg, np.arange(0, Lz, bz), axis=0, dtype=np.int64), np.arange(0, Lx, bx), axis=2
        )
        cuts = sorted({0, *[r - y0 for r in range(-(-y0 // by) * by, y0 + n, by) if 0 < r - y0 < n]})
        rows = np.add.reduceat(per, cuts, axis=1)
        for k, c in enumerate(cuts):
            self.counts[:, (y0 + c) // by, :] += rows[:, k, :]

    def mask(self) -> np.ndarray:
        """``mask[iz, iy, ix]``: core (iz, iy, ix) holds foreground."""
        return self.counts > 0


def foreground_cores(yf: Any, threshold: float, block: Sequence[int], budget: int) -> ForegroundCores:
    """:class:`ForegroundCores` of ``yf[..., 3]``, reading ``yf`` a slab of rows at a time."""
    Lz, Ly, Lx = (int(n) for n in yf.shape[:3])
    fc = ForegroundCores((Lz, Ly, Lx), threshold, block)
    rows = _slab_rows(Ly, Lz * Lx * 24, budget)
    for y0 in range(0, Ly, rows):
        ooc_store.prefetch(yf, slice(None), slice(y0 + rows, y0 + 2 * rows))
        if isinstance(yf, ooc_tiled.TiledScratch):
            fc.add_rows(yf.read(slice(None), slice(y0, min(Ly, y0 + rows)))[..., 3], y0)
        else:
            fc.add_rows(np.asarray(yf[:, y0 : min(Ly, y0 + rows), :, 3]), y0)
        ooc_store.release(yf, slice(None), slice(y0, y0 + rows))
    return fc


def smooth_flows(
    yf: Any, sigma: Sequence[float], budget: int, foreground: ForegroundCores | None = None
) -> dict[str, Any]:
    """``yf[..., :3] = gaussian_filter(yf[..., :3].transpose(3, 0, 1, 2), [0, *sigma]).transpose(1, 2, 3, 0)``.

    ``foreground`` (optional) counts each core's foreground from the cellprob rows the sweep reads anyway.
    """
    from scipy.ndimage import gaussian_filter1d

    Lz, Ly, Lx = (int(n) for n in yf.shape[:3])
    passes = [(axis, float(s)) for axis, s in zip((1, 2, 3), sigma, strict=True) if float(s) > 1e-15]
    if not passes:
        if foreground is not None:
            foreground.counts += foreground_cores(yf, foreground.threshold, foreground.block, budget).counts
        return {"passes": 0}
    sz = next((s for a, s in passes if a == 1), 0.0)
    sy = next((s for a, s in passes if a == 2), 0.0)
    sx = next((s for a, s in passes if a == 3), 0.0)
    ry = int(_TRUNCATE * sy + 0.5) if sy else 0

    def pass1d(a: np.ndarray, s: float, axis: int) -> np.ndarray:
        return gaussian_filter1d(a, s, axis, 0, np.zeros_like(a), "reflect", 0.0, _TRUNCATE)

    row_bytes = Lz * Lx * 16 * 4  # rows read, z-filtered cache, y output, x output
    rows = _slab_rows(Ly, row_bytes, budget)
    t0 = time.perf_counter()
    cache = np.zeros((3, Lz, 0, Lx), np.float32)  # z-filtered rows [c0, c1)
    c0 = c1 = 0
    for r0 in range(0, Ly, rows):
        ooc_store.throttle()
        r1 = min(Ly, r0 + rows)
        e0, e1 = max(0, r0 - ry), min(Ly, r1 + ry)
        ooc_store.prefetch(yf, slice(None), slice(max(c1, e1), min(Ly, e1 + rows)))  # the next slab's new rows
        if e1 > c1:  # rows not yet z-filtered are still the network's values in yf
            if isinstance(yf, ooc_tiled.TiledScratch):
                read = yf.read(slice(None), slice(c1, e1))
            else:
                read = np.array(yf[:, c1:e1])  # one pass over the scratch; the channel reads below stay in RAM
            if foreground is not None:
                foreground.add_rows(read[..., 3], c1)
            fresh = np.ascontiguousarray(read[..., :3].transpose(3, 0, 1, 2))
            del read
            if sz:
                fresh = pass1d(fresh, sz, 1)
            cache = np.concatenate([cache[:, :, max(0, e0 - c0) :], fresh], axis=2)
            c0, c1 = max(c0, e0), e1
        else:
            cache = cache[:, :, e0 - c0 :]
            c0 = e0
        block = cache[:, :, e0 - c0 : e1 - c0]
        if sy:
            block = pass1d(np.ascontiguousarray(block), sy, 2)
        core = block[:, :, r0 - e0 : r1 - e0]
        if sx:
            core = pass1d(np.ascontiguousarray(core), sx, 3)
        if isinstance(yf, ooc_tiled.TiledScratch):
            yf.write((slice(None), slice(r0, r1)), core.transpose(1, 2, 3, 0), channels=slice(0, 3))
        else:
            yf[:, r0:r1, :, :3] = core.transpose(1, 2, 3, 0)
        ooc_store.release(yf, slice(None), slice(r0, r1))
        del block, core
    return {"passes": len(passes), "slab_rows": rows, "halo_rows": ry, "seconds": round(time.perf_counter() - t0, 3)}
