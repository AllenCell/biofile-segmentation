"""Out-of-core mask stage: block-wise dynamics with spilled destinations, and Cellpose's mask tail on a memory map.

:func:`compute_masks` gives the masks of ``blockwise_dynamics.compute_masks_blockwise`` (== Cellpose's
``resize_and_compute_masks(dP, cellprob, do_3D=True)``) with nothing volume-sized in RAM:

* flows and cellprob are read through a flow source (views of the scratch ``yf``);
* each core's destinations are written to a scratch file instead of a list held to the end, and the
  occupied-bin histogram ``(u, counts)`` is merged from per-core partial histograms (RAM: occupied bins);
* seeds, Cellpose's seed ranking and the bin labels are blockwise_dynamics' own functions;
* ``M0`` is a scratch memory map written core by core from the spilled destinations.

The tail (``get_masks_torch``'s big-mask removal and ``fastremap.renumber``, then
``utils.fill_holes_and_remove_small_masks``) runs on the memory map with streaming equivalents of the
whole-array calls: label counts by slab, ``fastremap.mask`` + ``fastremap.renumber`` as one label map
(renumber gives labels in order of first appearance in C order), ``find_objects`` merged from slabs, and
Cellpose's own per-object loop (``fill_voids.fill`` on each object's box, same writes), its ``uniq[1:]``
indexing included.
"""

from __future__ import annotations

import logging
import tempfile
import time
from collections.abc import Iterator
from typing import Any

import numpy as np

from bfs2.segmentation import blockwise_dynamics as bd
from bfs2.segmentation import ooc_store

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------------------
# Label-volume primitives over slabs
# --------------------------------------------------------------------------------------------------


def _slab_planes(arr: Any, budget: int, bytes_per_voxel: int = 16) -> int:
    plane = int(np.prod(arr.shape[1:]))
    return max(1, int(budget // max(1, plane * bytes_per_voxel)))


def _slabs(arr: Any, planes: int) -> Iterator[tuple[int, np.ndarray]]:
    for z in range(0, arr.shape[0], planes):
        ooc_store.throttle()  # Windows: wait while the scratch writer is behind
        ooc_store.prefetch(arr, slice(z + planes, z + 2 * planes))
        yield z, np.asarray(arr[z : z + planes])
        ooc_store.release(arr, slice(z, z + planes))  # the caller is done with it (read, maybe written)


def label_counts(arr: Any, budget: int) -> np.ndarray:
    """Voxel count of every label value ``0..max`` (int64), one slab at a time."""
    counts = np.zeros(1, np.int64)
    for _z, slab in _slabs(arr, _slab_planes(arr, budget, 12)):
        c = np.bincount(slab.reshape(-1).astype(np.int64, copy=False))
        if c.size > counts.size:
            c[: counts.size] += counts
            counts = c
        else:
            counts[: c.size] += c
    return counts


def first_appearance_order(arr: Any, budget: int, keep: np.ndarray | None = None) -> np.ndarray:
    """Nonzero label values in order of first appearance in C order (those with ``keep[label]`` if given)."""
    import fastremap

    seen: set[int] = set()
    order: list[int] = []
    for _z, slab in _slabs(arr, _slab_planes(arr, budget, 24)):
        _, remap = fastremap.renumber(slab, preserve_zero=True, in_place=False)
        for old_label, _new in sorted(remap.items(), key=lambda kv: kv[1]):
            label = int(old_label)
            if label and label not in seen and (keep is None or keep[label]):
                seen.add(label)
                order.append(label)
    return np.asarray(order, np.int64)


def apply_lut(arr: Any, lut: np.ndarray, budget: int, out: Any | None = None) -> Any:
    """``out[...] = lut[arr]`` slab by slab (in place when ``out`` is None; the values must fit ``arr``'s dtype)."""
    out = arr if out is None else out
    for z, slab in _slabs(arr, _slab_planes(arr, budget, 24)):
        out[z : z + slab.shape[0]] = lut[slab]
    return out


def mask_and_renumber(arr: Any, remove: np.ndarray, budget: int) -> int:
    """``arr = fastremap.mask(arr, remove); fastremap.renumber(arr, in_place=True)``; returns the label count."""
    counts = label_counts(arr, budget)
    keep = counts > 0
    keep[0] = False
    remove = np.asarray(remove, np.int64)
    keep[remove[(remove >= 0) & (remove < keep.size)]] = False
    order = first_appearance_order(arr, budget, keep)
    lut = np.zeros(counts.size, arr.dtype)
    lut[order] = np.arange(1, order.size + 1)
    apply_lut(arr, lut, budget)
    return int(order.size)


def find_objects(arr: Any, n_labels: int, budget: int) -> list[tuple[slice, slice, slice] | None]:
    """``scipy.ndimage.find_objects(arr)`` for labels ``1..n_labels``, merged from slabs."""
    from scipy import ndimage as ndi

    lo = np.full((n_labels, 3), np.iinfo(np.int64).max, np.int64)
    hi = np.full((n_labels, 3), -1, np.int64)
    for z, slab in _slabs(arr, _slab_planes(arr, budget, 4)):
        for i, sl in enumerate(ndi.find_objects(slab, max_label=n_labels)):
            if sl is None:
                continue
            lo[i] = np.minimum(lo[i], (sl[0].start + z, sl[1].start, sl[2].start))
            hi[i] = np.maximum(hi[i], (sl[0].stop + z, sl[1].stop, sl[2].stop))
    return [
        None
        if hi[i, 0] < 0
        else (
            slice(int(lo[i, 0]), int(hi[i, 0])),
            slice(int(lo[i, 1]), int(hi[i, 1])),
            slice(int(lo[i, 2]), int(hi[i, 2])),
        )
        for i in range(n_labels)
    ]


def _cellpose_uniq(arr: Any, budget: int) -> tuple[np.ndarray, np.ndarray]:
    """``fastremap.unique(arr, return_counts=True)``."""
    counts = label_counts(arr, budget)
    uniq = np.flatnonzero(counts)
    return uniq.astype(arr.dtype), counts[uniq]


def remove_small(arr: Any, min_size: int, budget: int) -> None:
    """fill_holes_and_remove_small_masks' ``uniq[1:]`` small-mask removal + renumber, in place."""
    uniq, counts = _cellpose_uniq(arr, budget)
    small = np.nonzero(counts[1:] < min_size)[0]
    mask_and_renumber(arr, uniq[1:][small], budget)


def fill_holes_and_remove_small_masks(
    masks: Any, min_size: int, budget: int, stats: dict[str, Any] | None = None
) -> Any:
    """``cellpose.utils.fill_holes_and_remove_small_masks(masks, min_size)`` on a memory map (in place).

    Like Cellpose it fills each object inside its bounding box, so the largest object's box (up to 3 B per
    voxel with fill_voids' work) is the one RAM term here that the budget does not bound; ``stats`` records it.
    """
    import fill_voids

    if masks.ndim > 3 or masks.ndim < 2:
        raise ValueError(f"masks_to_outlines takes 2D or 3D array, not {masks.ndim}D array")
    if min_size > 0:
        remove_small(masks, min_size, budget)
    n_labels = len(label_counts(masks, budget)) - 1
    slices = find_objects(masks, n_labels, budget)
    if stats is not None:
        stats["largest_object_box_voxels"] = max(
            (int(np.prod([s.stop - s.start for s in slc])) for slc in slices if slc is not None), default=0
        )
    j = 0
    for i, slc in enumerate(slices):
        ooc_store.throttle()
        if slc is not None:
            msk = np.asarray(masks[slc]) == (i + 1)
            msk = fill_voids.fill(msk)
            masks[slc][msk] = j + 1
            j += 1
    if min_size > 0:
        remove_small(masks, min_size, budget)
    return masks


# --------------------------------------------------------------------------------------------------
# Destinations on disk, histogram in RAM
# --------------------------------------------------------------------------------------------------


class _Spill:
    """Per-core destination arrays appended to an anonymous scratch file."""

    def __init__(self, directory: Any):
        self.f = tempfile.TemporaryFile(dir=directory, prefix="bfs_ooc_dests_")
        self.index: dict[int, tuple[int, int]] = {}
        self.pos = 0

    def put(self, core: int, d: np.ndarray) -> None:
        data = np.ascontiguousarray(d, np.int64)
        self.f.seek(self.pos)
        self.f.write(data.tobytes())
        self.index[core] = (self.pos, data.size)
        self.pos += data.nbytes

    def get(self, core: int) -> np.ndarray:
        pos, n = self.index[core]
        self.f.seek(pos)
        return np.frombuffer(self.f.read(n * 8), np.int64)

    def close(self) -> None:
        self.f.close()


class _Histogram:
    """Sorted occupied bins and their counts, merged from per-core partial histograms."""

    def __init__(self, merge_entries: int):
        self.u = np.empty(0, np.int64)
        self.c = np.empty(0, np.int64)
        self.pending: list[tuple[np.ndarray, np.ndarray]] = []
        self.pending_n = 0
        self.merge_entries = max(1 << 16, merge_entries)

    def add(self, d: np.ndarray) -> None:
        u, c = np.unique(d, return_counts=True)
        self.pending.append((u, c.astype(np.int64)))
        self.pending_n += u.size
        if self.pending_n >= self.merge_entries:
            self._merge()

    def _merge(self) -> None:
        if not self.pending:
            return
        u = np.concatenate([self.u, *(p[0] for p in self.pending)])
        c = np.concatenate([self.c, *(p[1] for p in self.pending)])
        self.pending, self.pending_n = [], 0
        order = np.argsort(u, kind="stable")
        u, c = u[order], c[order]
        starts = np.flatnonzero(np.r_[True, u[1:] != u[:-1]])
        self.u, self.c = u[starts], np.add.reduceat(c, starts)

    def result(self) -> tuple[np.ndarray, np.ndarray]:
        self._merge()
        return self.u, self.c.astype(np.int32)


# --------------------------------------------------------------------------------------------------
# The mask stage
# --------------------------------------------------------------------------------------------------


def _row_bands(boxes: list[tuple[tuple[int, int, int], tuple[int, int, int]]]) -> tuple[dict, list]:
    """Each box's row of boxes (same z and y extent) and the rows' (z0, z1, y0, y1) bands, in order of first use."""
    row_of: dict = {}
    bands: list = []
    index: dict = {}
    for lo, hi in boxes:
        key = (lo[0], hi[0], lo[1], hi[1])
        if key not in index:
            index[key] = len(bands)
            bands.append(key)
        row_of[(lo, hi)] = index[key]
    return row_of, bands


def _prefetch_band(yf: Any, band: tuple[int, int, int, int]) -> None:
    """A row of boxes reads whole (z, y) rows of yf between them: ask for the band, every x, in one go."""
    ooc_store.prefetch(yf, slice(band[0], band[1]), slice(band[2], band[3]))


def _release_band(arr: Any, band: tuple[int, int, int, int]) -> None:
    ooc_store.release(arr, slice(band[0], band[1]), slice(band[2], band[3]))


class _Ahead:
    """The flow source of the follow loop, asking for the next row of staged boxes (``yf``) as each row starts.

    A box is a few KB per (z, y) row of yf, one row stride apart; read box by box, every page fault brings in far
    more than the box uses. A row of boxes spans whole rows, so its band is read sequentially, once, ahead.
    """

    def __init__(self, source: Any, yf: Any, boxes: list[tuple[tuple[int, int, int], tuple[int, int, int]]]):
        self.source, self.yf, self.shape = source, yf, source.shape
        self._row_of, self._bands = _row_bands(boxes)
        self._started: set[int] = set()

    def read(self, zs: slice, ys: slice, xs: slice) -> Any:
        r = self._row_of.get(((zs.start, ys.start, xs.start), (zs.stop, ys.stop, xs.stop)))
        if r is not None and r not in self._started:
            self._started.add(r)
            for b in ([r] if r == 0 else []) + [r + 1]:
                if b < len(self._bands):
                    _prefetch_band(self.yf, self._bands[b])
            if r > 0:  # the row before is done (its escapes re-read what they need)
                _release_band(self.yf, self._bands[r - 1])
        return self.source.read(zs, ys, xs)


def _engine_for(device: Any) -> str:
    """block_cuda on a CUDA device (Cellpose's CUDA arithmetic, one staged box on the GPU), block on the CPU."""
    return "block_cuda" if device.type == "cuda" else "block"


def compute_masks(
    source: Any,
    scratch: Any,
    *,
    niter: int,
    cellprob_threshold: float,
    min_size: int,
    max_size_fraction: float = 0.4,
    device: Any = None,
    budget: int,
    block: int = bd.DEFAULT_BLOCK[0],
    halo: int = bd.DEFAULT_HALO,
    max_halo_doublings: int = 1,
    foreground: np.ndarray | None = None,
    stats: dict[str, Any] | None = None,
    yf: Any = None,
    dynamics: str = "cellpose",
    big_mask_voxels: float | None = None,
) -> Any:
    """Masks identical to ``blockwise_dynamics.compute_masks_blockwise(source, ...)``, as a scratch memory map.

    ``foreground`` (optional, from :class:`ooc_net.ForegroundCores` on the same ``block`` grid) skips the cores
    without foreground before their flows are read: they yield no point either way. ``dynamics="pixel"``
    (``seg_tile_grid=anchored``): the pixel-unit following of compute_masks_blockwise(dynamics="pixel");
    ``big_mask_voxels``: its big-mask cut in voxels.
    """
    import torch

    problems = bd.cellpose_internals_changed()
    if problems:
        raise bd.CellposeInternalsChanged("; ".join(problems))
    device = torch.device("cpu") if device is None else torch.device(device)
    if device.type == "mps":
        device = torch.device("cpu")
    pixel = dynamics == "pixel"
    engine = "pixel" if pixel else bd._select_engine(_engine_for(device), device)
    st: dict[str, Any] = {} if stats is None else stats
    vshape = (int(source.shape[0]), int(source.shape[1]), int(source.shape[2]))
    if min(vshape) < 2:
        raise ValueError(f"Block-wise dynamics need every axis >= 2 voxels, got {vshape}")
    st.update(engine=engine, shape=vshape, points=0)
    blk = bd._triple(block)
    cores = bd._grid(vshape, blk)
    ext = bd._axis_extents(vshape)
    follow_idx = list(range(len(cores)))
    if foreground is not None:
        follow_idx = [
            i for i, c in enumerate(cores) if foreground[c[0][0] // blk[0], c[0][1] // blk[1], c[0][2] // blk[2]]
        ]
    st["cores"], st["foreground_cores"] = len(cores), len(follow_idx)
    cuda = engine == "block_cuda"
    t0 = time.perf_counter()
    spill = _Spill(scratch.directory)
    hist = _Histogram(merge_entries=budget // 64)
    try:
        follow_cores = [cores[i] for i in follow_idx]
        reads = (
            source if yf is None else _Ahead(source, yf, [bd._grow(c, bd._triple(halo), vshape) for c in follow_cores])
        )
        follow: bd.FollowFn | None = None
        if pixel:
            follow = bd.pixel_follow_for(device)
        elif cuda:
            follow = bd._cuda_follow(device.index or 0)
        for k, P in bd._follow_blocks(
            reads,
            follow_cores,
            niter,
            cellprob_threshold,
            bd._triple(halo),
            max_halo_doublings,
            st,
            follow=follow,
            cuda_arith=cuda,
            pixel=pixel,
        ):
            d = bd._pixel_destinations(P, vshape) if pixel else bd._destinations(P, ext, vshape)
            spill.put(follow_idx[k], d)
            hist.add(d)
            del P, d
        t1 = time.perf_counter()
        u, counts = hist.result()
        del hist
        st["occupied_bins"] = int(u.size)
        if st["points"] == 0:
            logger.info("No cell pixels found.")
            masks = scratch.array(vshape, np.uint16)
            return fill_holes_and_remove_small_masks(masks, min_size, budget, st)
        mask_cores = bd._grid(vshape, blk)
        seed_flat, npts = bd._find_seeds(u, counts, mask_cores, vshape)
        n_seeds = int(seed_flat.size)
        st["seeds"] = n_seeds
        if n_seeds == 0:
            logger.warning("no seeds found in get_masks_torch - no masks found.")
            masks = scratch.array(vshape, np.uint16)
            return fill_holes_and_remove_small_masks(masks, min_size, budget, st)
        seed_label = np.empty(n_seeds, np.int64)
        rank = bd.rank_seeds_stable(npts) if pixel else bd.rank_seeds_like_cellpose(npts, device)
        seed_label[rank] = np.arange(1, n_seeds + 1)
        lab_u = bd._label_bins(u, counts, seed_flat, seed_label, mask_cores, vshape)
        del counts, seed_flat, npts, seed_label
        M0 = scratch.array(vshape, "uint16" if n_seeds < 2**16 else "uint32")
        order = sorted(spill.index)
        row_of, bands = _row_bands([cores[ci] for ci in order])
        started: set[int] = set()
        for ci in order:
            ooc_store.throttle()
            core = cores[ci]
            r = row_of[core]
            if yf is not None and r not in started:  # the next row of cores' cellprob, as this row starts
                started.add(r)
                for b in ([r] if r == 0 else []) + [r + 1]:
                    if b < len(bands):
                        _prefetch_band(yf, bands[b])
                if r > 0:
                    _release_band(yf, bands[r - 1])
                    _release_band(M0, bands[r - 1])
            d = spill.get(ci)
            _, cp_box = source.read(*bd._slices(*core))
            view = M0[bd._slices(*core)]
            view[np.asarray(cp_box) > cellprob_threshold] = lab_u[np.searchsorted(u, d)]
        del lab_u, u
    finally:
        spill.close()
    t2 = time.perf_counter()
    masks = _masks_tail(M0, vshape, max_size_fraction, scratch, budget, big_mask_voxels)
    masks = fill_holes_and_remove_small_masks(masks, min_size, budget, st)
    st.update(dynamics_s=round(t1 - t0, 3), assemble_s=round(t2 - t1, 3), tail_s=round(time.perf_counter() - t2, 3))
    logger.info(
        "Out-of-core dynamics (%s): %d points, escapes per halo level %s, seeds %d, occupied bins %d, "
        "%.1fs follow + %.1fs assemble + %.1fs tail",
        engine,
        st["points"],
        st.get("escaped_per_level", []),
        st.get("seeds", 0),
        st.get("occupied_bins", 0),
        st["dynamics_s"],
        st["assemble_s"],
        st["tail_s"],
    )
    return masks


def _masks_tail(
    M0: Any,
    vshape: tuple[int, ...],
    max_size_fraction: float,
    scratch: Any,
    budget: int,
    big_mask_voxels: float | None = None,
) -> Any:
    """blockwise_dynamics._get_masks_tail (get_masks_torch after ``M0[inds] = M1``) on a memory map."""
    uniq, counts = _cellpose_uniq(M0, budget)
    big = np.prod(vshape) * max_size_fraction if big_mask_voxels is None else big_mask_voxels
    bigc = uniq[counts > big]
    remove = bigc if len(bigc) > 0 and (len(bigc) > 1 or bigc[0] != 0) else np.empty(0, np.int64)
    n = mask_and_renumber(M0, remove, budget)
    mask = M0
    if n < 2**16 and mask.dtype != np.uint16:
        mask = scratch.array(vshape, np.uint16)
        for z, slab in _slabs(M0, _slab_planes(M0, budget, 8)):
            mask[z : z + slab.shape[0]] = slab.astype("uint16")
        del M0
    if mask.dtype == np.uint32:
        logger.warning("more than 65535 masks in image, masks returned as np.uint32")
    return mask
