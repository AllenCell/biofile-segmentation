"""Slab passes behind ROI/crop detection on a volume too large to hold in RAM.

:mod:`bfs2.segmentation.roi_detection` and :mod:`bfs2.preprocessing.crop` accept a
:class:`~bfs2.io.zslab_source.ZSlabSource` wherever they accept an in-RAM volume.
Every whole-volume operation they perform is one of a few kinds, and each is
rebuilt here from z-slab passes so that the answer is the in-RAM answer bit for
bit, not approximately:

- counts of ``volume > thr`` -- in total, per slice, per slice inside a box, per
  (y, x) column: integer sums, so the order they are added in cannot matter;
- percentiles and medians of the volume, or of the fixed ``volume[::3, ::4, ::4]``
  threshold sample: exact order statistics from value counts
  (:mod:`bfs2.utils.exact_quantiles`) run through NumPy's own interpolation, or
  through CuPy's percentile kernel itself where the in-RAM detector calls
  ``cupy.percentile`` (:func:`cupy_percentile_of_order_statistics`);
- histograms, Otsu thresholds and ``(sample > t).mean()``: NumPy bins every value
  on its own, so a histogram of the distinct values weighted by their counts is
  the histogram of the sample;
- a max projection: the max of slab maxima;
- 3-D connected components: each slab is labelled with the in-RAM structuring
  element, pieces touching across a slab boundary are joined, and components are
  numbered by their first voxel in raster order -- ``ndi.label``'s numbering -- so
  sizes, bounding boxes and every size-ordered tie-break come out the same.

The per-slab ``> thr`` comparisons run on the backend the in-RAM detector uses
(CuPy on its GPU path), so a threshold is compared in the same promoted type.
"""

from __future__ import annotations

import logging
import threading
import weakref
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from bfs2.io.zslab_source import ZSlabSource
from bfs2.utils.exact_quantiles import CountSelect, WeightedValues
from bfs2.utils.memory import host_ram_budget_bytes, planes_per_slab

logger = logging.getLogger(__name__)

#: Peak bytes per voxel while a pass holds a slab: the planes, a bool mask, int32
#: labels and their bincount/find_objects temporaries (the component pass).
ROI_SLAB_BYTES_PER_VOXEL = 12
#: Share of the host-RAM budget one slab may take.
_ROI_SLAB_SHARE = 8
#: Fixed slab depth (tests); ``None`` sizes slabs from the host-RAM budget.
_ROI_SLAB_PLANES: int | None = None


def roi_slab_planes(source: ZSlabSource) -> int:
    """Planes per slab for the passes over ``source``."""
    if _ROI_SLAB_PLANES is not None:
        return max(1, int(_ROI_SLAB_PLANES))
    return planes_per_slab(
        source.shape[1] * source.shape[2],
        host_ram_budget_bytes() // _ROI_SLAB_SHARE,
        bytes_per_plane_byte=ROI_SLAB_BYTES_PER_VOXEL,
        max_planes=source.shape[0],
    )


def _slabs(source: ZSlabSource) -> Iterator[tuple[int, int, np.ndarray]]:
    return source.iter_slabs(roi_slab_planes(source))


_COUNTS: weakref.WeakKeyDictionary[ZSlabSource, CountSelect] = weakref.WeakKeyDictionary()
_COUNTS_LOCK = threading.Lock()


def volume_counts(source: ZSlabSource) -> CountSelect:
    """Value counts of every voxel of an 8/16-bit unsigned ``source`` (one pass, cached per source)."""
    with _COUNTS_LOCK:
        counts = _COUNTS.get(source)
    if counts is None:
        counts = CountSelect(source.dtype)
        for _, _, slab in _slabs(source):
            counts.add(slab)
        with _COUNTS_LOCK:
            _COUNTS[source] = counts
    return counts


def volume_percentile(source: ZSlabSource, q) -> Any:
    """``np.percentile(volume, q)`` of the whole volume."""
    return volume_counts(source).percentile(q)


def counted_values(counts: np.ndarray, dtype) -> WeightedValues:
    """The values a ``bincount`` over ``dtype`` data counted, as a multiset."""
    present = np.flatnonzero(counts)
    return WeightedValues(present.astype(dtype), counts[present])


def otsu_of_counts(values: WeightedValues) -> Any:
    """``skimage.filters.threshold_otsu`` of the expanded multiset, from the histogram skimage would build."""
    from skimage.filters import threshold_otsu

    if values.values.size == 1:
        return values.values[0]  # threshold_otsu returns the single value of a constant image
    if values.dtype.kind in "iu":
        # skimage histograms an integer image one bin per integer between its min and max.
        lo, hi = int(values.values[0]), int(values.values[-1])
        hist = np.zeros(hi - lo + 1, dtype=np.int64)
        hist[values.values.astype(np.int64) - lo] = values.counts
        centers = np.arange(lo, hi + 1)
    else:
        hist, edges = values.histogram(256)
        centers = (edges[:-1] + edges[1:]) / 2.0
    return threshold_otsu(hist=(hist, centers))


def _countable(dtype: np.dtype) -> bool:
    return dtype.kind == "u" and dtype.itemsize <= 2


def strided_sample(source: ZSlabSource) -> WeightedValues | np.ndarray:
    """``volume[::3, ::4, ::4].ravel()``, the sample every robust threshold is computed from.

    Counted for 8/16-bit unsigned data (a few hundred KB however large the
    volume); gathered in C order for any other dtype.
    """
    counted = _countable(source.dtype)
    counts = np.zeros(1 << (8 * source.dtype.itemsize), np.int64) if counted else None
    parts: list[np.ndarray] = []
    planes = list(range(0, source.shape[0], 3))
    step = roi_slab_planes(source)
    for i in range(0, len(planes), step):
        # Only every third plane is sampled, so only those are read.
        part = source.read_planes(planes[i : i + step])[:, ::4, ::4]
        if counts is not None:
            counts += np.bincount(part.ravel(), minlength=counts.size)
        else:
            parts.append(part.ravel())
    if counts is not None:
        return counted_values(counts, source.dtype)
    return np.concatenate(parts) if parts else np.empty(0, source.dtype)


def flat_stride_counts(source: ZSlabSource, step: int) -> WeightedValues:
    """``volume.ravel()[::step]`` of an 8/16-bit unsigned ``source``, counted."""
    counts = np.zeros(1 << (8 * source.dtype.itemsize), np.int64)
    plane = source.shape[1] * source.shape[2]
    for z0, _, slab in _slabs(source):
        flat = slab.reshape(-1)
        counts += np.bincount(flat[(-z0 * plane) % step :: step], minlength=counts.size)
    return counted_values(counts, source.dtype)


def slab_max(source: ZSlabSource) -> np.ndarray:
    """``volume.max(axis=0)``."""
    mip: np.ndarray | None = None
    for _, _, slab in _slabs(source):
        part = slab.max(axis=0)
        mip = part if mip is None else np.maximum(mip, part)
    if mip is None:
        raise ValueError("max projection of a volume with no planes")
    return mip


def fg_projection(source: ZSlabSource, thr: float, xp: Any) -> tuple[int, Any]:
    """``(sum(vol > thr), (vol > thr).sum(axis=0))`` of the volume cast to uint16, as ``detect_roi_gpu`` forms them."""
    total = 0
    z_count = None
    for _, _, slab in _slabs(source):
        fg = xp.asarray(slab, dtype=xp.uint16) > thr
        total += int(xp.sum(fg))
        part = fg.sum(axis=0)
        z_count = part if z_count is None else z_count + part
    return total, z_count


def box_slice_counts(source: ZSlabSource, thr: float, box: tuple[int, int, int, int], xp: Any, *, uint16: bool) -> Any:
    """Per-slice count of ``vol[:, y0:y1, x0:x1] > thr`` (on ``xp``; the volume cast to uint16 first if ``uint16``)."""
    y0, y1, x0, x1 = box
    parts = []
    for _, _, slab in _slabs(source.crop_yx(slice(y0, y1), slice(x0, x1))):
        planes = xp.asarray(slab, dtype=xp.uint16) if uint16 else slab
        parts.append(xp.sum(planes > thr, axis=(1, 2)))
    return xp.concatenate(parts)


def foreground_count(source: ZSlabSource, thr: float) -> int:
    """``np.sum(volume > thr)``."""
    return sum(int(np.count_nonzero(slab > thr)) for _, _, slab in _slabs(source))


class Components:
    """Connected components of ``volume > thr`` in ``ndi.label``'s numbering: sizes and bounding boxes."""

    def __init__(self, sizes: np.ndarray, boxes: np.ndarray) -> None:
        self.sizes = sizes
        self.boxes = boxes

    @property
    def n(self) -> int:
        return int(self.sizes.size)

    def slices(self) -> list[tuple[slice, slice, slice]]:
        """``ndi.find_objects`` of the labelled volume."""
        return [
            (slice(int(b[0]), int(b[1])), slice(int(b[2]), int(b[3])), slice(int(b[4]), int(b[5]))) for b in self.boxes
        ]


def _boundary_pairs(prev: np.ndarray, first: np.ndarray, offsets) -> np.ndarray:
    """Distinct (prev label, first label) pairs of foreground voxels adjacent across a slab boundary."""
    height, width = prev.shape
    pairs = []
    for dy, dx in offsets:
        ya = slice(max(0, -dy), height - max(0, dy))
        yb = slice(max(0, dy), height - max(0, -dy))
        xa = slice(max(0, -dx), width - max(0, dx))
        xb = slice(max(0, dx), width - max(0, -dx))
        a, b = prev[ya, xa], first[yb, xb]
        both = (a > 0) & (b > 0)
        if both.any():
            pairs.append(np.stack([a[both], b[both]], axis=1))
    if not pairs:
        return np.empty((0, 2), np.int64)
    return np.unique(np.concatenate(pairs), axis=0)


def components(source: ZSlabSource, thr: float, *, full_connectivity: bool, stats: bool) -> Components:
    """Components of ``volume > thr``; ``full_connectivity`` is 26-connectivity, else ``ndi.label``'s default 6.

    Without ``stats`` only the count is meaningful (``sizes``/``boxes`` are empty
    placeholders sized to it), which is all ``skimage.measure.label(...).max()``
    is used for.
    """
    from scipy import ndimage as ndi
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    structure = np.ones((3, 3, 3), dtype=bool) if full_connectivity else None
    offsets = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)] if full_connectivity else [(0, 0)]
    n_pieces = 0
    piece_sizes: list[np.ndarray] = []
    piece_boxes: list[np.ndarray] = []
    edges: list[np.ndarray] = []
    prev_last: np.ndarray | None = None
    for z0, _, slab in _slabs(source):
        labels, n = ndi.label(slab > thr, structure=structure)
        if n == 0:
            prev_last = None
            continue
        if stats:
            piece_sizes.append(np.bincount(labels.ravel(), minlength=n + 1)[1:].astype(np.int64))
            piece_boxes.append(
                np.array(
                    [
                        (s[0].start + z0, s[0].stop + z0, s[1].start, s[1].stop, s[2].start, s[2].stop)
                        for s in ndi.find_objects(labels)
                    ],
                    dtype=np.int64,
                )
            )
        first = np.where(labels[0] > 0, labels[0].astype(np.int64) + n_pieces, 0)
        if prev_last is not None:
            edges.append(_boundary_pairs(prev_last, first, offsets))
        prev_last = np.where(labels[-1] > 0, labels[-1].astype(np.int64) + n_pieces, 0)
        n_pieces += n
    if n_pieces == 0:
        return Components(np.empty(0, np.int64), np.empty((0, 6), np.int64))

    pairs = np.concatenate(edges) if edges else np.empty((0, 2), np.int64)
    graph = coo_matrix(
        (np.ones(len(pairs), dtype=np.int8), (pairs[:, 0] - 1, pairs[:, 1] - 1)), shape=(n_pieces, n_pieces)
    )
    n_comp, comp = connected_components(graph, directed=False)
    if not stats:
        return Components(np.zeros(n_comp, np.int64), np.zeros((n_comp, 6), np.int64))

    # Pieces are numbered in raster order of their first voxel (ndi.label within a
    # slab, slabs in z order), so a component's first voxel is its lowest piece and
    # ndi.label's numbering is the order of lowest pieces. csgraph happens to number
    # components that way too, but does not promise it; sort explicitly.
    first_piece = np.full(n_comp, n_pieces, dtype=np.int64)
    np.minimum.at(first_piece, comp, np.arange(n_pieces, dtype=np.int64))
    rank = np.empty(n_comp, dtype=np.int64)
    rank[np.argsort(first_piece, kind="stable")] = np.arange(n_comp)
    comp = rank[comp]

    sizes = np.zeros(n_comp, dtype=np.int64)
    np.add.at(sizes, comp, np.concatenate(piece_sizes))
    boxes_in = np.concatenate(piece_boxes)
    boxes = np.empty((n_comp, 6), dtype=np.int64)
    for col, (fill, op) in enumerate([(np.iinfo(np.int64).max, np.minimum), (-1, np.maximum)] * 3):
        boxes[:, col] = fill
        op.at(boxes[:, col], comp, boxes_in[:, col])
    return Components(sizes, boxes)


class DeviceView:
    """``source[key]`` on ``xp`` as uint16: what indexing the in-RAM detector's device copy returns."""

    def __init__(self, source: ZSlabSource, xp: Any) -> None:
        self.source = source
        self.xp = xp
        self.shape = source.shape

    def __getitem__(self, key) -> Any:
        return self.xp.asarray(self.source[key], dtype=self.xp.uint16)


def cupy_percentile_of_order_statistics(n: int, q: Any, kth: Callable[[int], Any], dtype, cp: Any) -> Any:
    """``cupy.percentile(a, q)`` of a 1-D ``a`` of ``n`` values of ``dtype``, from its order statistics.

    CuPy interpolates in its own elementwise kernel (which the compiler may
    contract to an FMA), so NumPy's interpolation is not guaranteed to match it.
    This forms ``q / 100`` and the virtual index exactly as ``cupy.percentile``
    does, then runs ``cupy.quantile`` -- the same kernel, element types and
    operand order -- on the two order statistics each quantile interpolates
    between, laid out as one row of two per quantile.
    """
    scalar = not isinstance(q, cp.ndarray) and np.ndim(q) == 0
    frac = q / 100
    index = frac * (n - 1.0)
    index_h = np.atleast_1d(cp.asnumpy(index) if isinstance(index, cp.ndarray) else np.asarray(index, np.float64))
    below = np.floor(index_h).astype(np.int64)
    weight = index_h - below
    pairs = np.array([[kth(int(b)), kth(min(int(b) + 1, n - 1))] for b in below], dtype=dtype)
    if scalar:
        # A Python-float q keeps CuPy's scalar type promotion (result_type(a, q)).
        out = cp.quantile(cp.asarray(pairs), float(weight[0]), axis=1)
        return out[0]
    out = cp.quantile(cp.asarray(pairs), cp.asarray(weight), axis=1)
    return out[cp.arange(len(below)), cp.arange(len(below))]


def target_threshold_streamed(
    source: ZSlabSource, cp: Any, target_mask_frac: tuple[float, float] = (0.01, 0.08)
) -> tuple[float, float]:
    """``_compute_target_threshold_cp`` on a source: the same candidate, from the counted threshold sample."""
    sample = strided_sample(source)
    if not isinstance(sample, WeightedValues):
        raise TypeError(f"the GPU coverage threshold needs uint16 data, got {source.dtype}")
    cand = cp.asnumpy(
        cupy_percentile_of_order_statistics(sample.n, cp.linspace(50, 99, 50), sample.kth, sample.dtype, cp)
    )
    fracs = np.array([sample.count_above(c) / sample.n for c in cand])
    low, high = target_mask_frac
    good = np.where((fracs >= low) & (fracs <= high))[0]
    k = int(good[0]) if good.size else int(np.argmin(np.abs(fracs - (low + high) / 2)))
    return float(cand[k]), float(fracs[k])
