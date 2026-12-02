"""Out-of-core tracking frames: a frame read as object tables, a slab of planes at a time.

The in-RAM tracker keeps each frame of its window as its foreground voxels (``SparseLabels``:
6-12 bytes a foreground voxel), so its host memory grows with the voxels it tracks: a 1 Tvoxel
in-toto frame at ~30% foreground is ~300 G foreground voxels, terabytes a frame. Yet everything
the linker reads off a frame is a per-object quantity or a per-object-pair one:

- per object: voxel count, coordinate sums (centroid), first and last z, first voxel (the tie
  order), whether it touches a face of the volume or its x/y border, intensity sum and sum of
  squares (appearance), the image histogram on and off the foreground (background level);
- per pair of consecutive frames: the voxels each (previous label, current label) pair shares,
  and, over each previous object's footprint, the five sums of the Pearson correlation between
  the two frames' images (the division image evidence).

All of them are sums, minima or maxima over voxels, so one pass over the two frames' files in
matching z-slabs gives them all (``scan_frame``), with memory bounded by a slab plus tables the
size of the object count. The tracker then links, divides and builds lineages on the tables
alone (``FrameTables`` in place of ``SparseLabels``), and the tracked mask is written by reading
the frame's file again a slab at a time and relabelling it (``StreamedPlanes``).

Exactness: every integer quantity is exact. The sums the in-RAM tracker takes in float64 are of
integers, so they are exact (and so equal to these, whatever the order of addition) while every
partial sum stays below 2**53; for an image that is not integer-valued, or a label whose sums
reach that bound, the float64 sums are taken voxel by voxel in the in-RAM tracker's order
(C order of the frame), which gives the same floats.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from bfs2.tracking import file_utils
from bfs2.tracking.sparse_labels import MAX_LABEL_ID, label_dtype_for

logger = logging.getLogger(__name__)

#: float64 holds every integer below this exactly (see mitosis_detection._EXACT_FLOAT64_INT).
EXACT_FLOAT64_INT = 2**53
#: Image dtypes whose background level comes off a histogram (frame_stream.HISTOGRAM_DTYPES).
HISTOGRAM_DTYPES = (np.dtype(np.uint8), np.dtype(np.uint16))
#: Default host-memory budget of an out-of-core frame pass (``track_ooc_ram_gb``).
DEFAULT_RAM_GB = 8.0
#: Slabs decoded and scanned at once; each holds two frames' masks and images.
DEFAULT_WORKERS = 4
#: Decoded strips a frame's box reads keep (``file_utils.StripCache``), per file.
STRIP_CACHE_BYTES = 128 << 20


def _view3(shape: tuple[int, ...]) -> tuple[int, int, int]:
    """The (Z, Y, X) a mask of ``shape`` is scanned as: a 2-D mask is one plane."""
    if len(shape) == 3:
        return (int(shape[0]), int(shape[1]), int(shape[2]))
    if len(shape) == 2:
        return (1, int(shape[0]), int(shape[1]))
    raise ValueError(f"out-of-core tracking reads 2-D or 3-D masks; this one has shape {shape}")


class VolumeSource:
    """A (Z, Y, X) TIFF volume read a slab of planes (or a box) at a time, with the values ``read_tiff_volume`` gives.

    A plain strip-stored stack is decoded plane range by plane range (``file_utils.decode_planes``,
    the reader the in-RAM tracker streams frames with), and a box decodes only the strips holding
    its rows; any other file is read whole on each pass, which is what the in-RAM tracker does with
    it too (a single plane, a tiled or RGB-style layout). The in-memory corrections of a frame are
    laid over what is decoded: ``lut`` relabels it (``lut[volume]``), then each of ``patches``
    (``((z0, z1, y0, y1, x0, x1), block)``, in order) replaces a box.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self.stack = file_utils.strip_stack(self.path)
        if self.stack is not None:
            self.shape: tuple[int, ...] = tuple(self.stack.shape)
            self.file_dtype = np.dtype(self.stack.dtype)
        else:
            import tifffile

            with tifffile.TiffFile(self.path) as tf:
                series = tf.series[0]
                self.shape = tuple(int(d) for d in series.shape)
                self.file_dtype = np.dtype(series.dtype)
        self.dtype = self.file_dtype
        self.view3 = _view3(self.shape)
        self.lut: np.ndarray | None = None
        self.patches: tuple[tuple[tuple[int, ...], np.ndarray], ...] = ()
        #: Decoded strips of box reads, shared by every corrected view of this file (``corrected``).
        self.strip_cache = file_utils.StripCache(STRIP_CACHE_BYTES) if self.stack is not None else None

    @property
    def plane_bytes(self) -> int:
        return self.view3[1] * self.view3[2] * max(self.dtype.itemsize, self.file_dtype.itemsize)

    @property
    def size(self) -> int:
        return int(np.prod(self.view3, dtype=np.int64))

    def corrected(self, lut: np.ndarray | None, patches, dtype) -> VolumeSource:
        """This file with ``lut`` and ``patches`` laid over it, in ``dtype`` (the arrays are not copied)."""
        out = VolumeSource.__new__(VolumeSource)
        out.__dict__.update(self.__dict__)
        out.lut, out.patches, out.dtype = lut, tuple(patches), np.dtype(dtype)
        return out

    def _decoded_box(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int, cache: bool = True) -> np.ndarray:
        _, rows, cols = self.view3
        if self.stack is None:
            whole = np.asarray(file_utils.read_tiff_volume(self.path)).reshape(self.view3)
            return whole[z0:z1, y0:y1, x0:x1]
        if (y0, y1) == (0, rows):
            block = np.zeros((z1 - z0, rows, cols), dtype=self.stack.dtype)
            file_utils.decode_planes(self.stack, z0, z1, block)
            return block if (x0, x1) == (0, cols) else block[:, :, x0:x1]
        return file_utils.decode_rows(self.stack, z0, z1, y0, y1, self.strip_cache if cache else None)[:, :, x0:x1]

    def read_box(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int, cache: bool = True) -> np.ndarray:
        """The box ``[z0:z1, y0:y1, x0:x1]`` of the (Z, Y, X) view, in ``dtype``, a new array.

        ``cache``: keep the decoded strips for the next box (``strip_cache``); a scan, which reads each
        strip once, does not.
        """
        block = self._decoded_box(z0, z1, y0, y1, x0, x1, cache)
        if self.lut is not None:
            block = self.lut[block]
        block = block.astype(self.dtype, copy=False)  # every path above gives a new array
        for (a, b, c, d, e, f), patch in self.patches:
            lo, hi = max(a, z0), min(b, z1)
            ry0, ry1, rx0, rx1 = max(c, y0), min(d, y1), max(e, x0), min(f, x1)
            if lo < hi and ry0 < ry1 and rx0 < rx1:
                block[lo - z0 : hi - z0, ry0 - y0 : ry1 - y0, rx0 - x0 : rx1 - x0] = patch[
                    lo - a : hi - a, ry0 - c : ry1 - c, rx0 - e : rx1 - e
                ]
        return block

    def read(self, z0: int, z1: int) -> np.ndarray:
        """Planes ``z0:z1`` of the (Z, Y, X) view, in ``dtype``."""
        _, rows, cols = self.view3
        if self.lut is None and not self.patches:
            return self._decoded_box(z0, z1, 0, rows, 0, cols)
        return self.read_box(z0, z1, 0, rows, 0, cols)

    def slabs(self, planes: int) -> list[tuple[int, int]]:
        depth = self.view3[0]
        planes = max(1, int(planes))
        return [(z, min(z + planes, depth)) for z in range(0, depth, planes)]


def slab_planes(sources: list[VolumeSource | None], ram_bytes: float, workers: int) -> int:
    """Planes per slab so that ``workers`` slabs of every source, and their scratch, fit ``ram_bytes``.

    A slab of a plane costs the decoded planes of each source plus ~40 bytes a voxel of scratch
    (run boundaries, flat indices, gathered values). At least one plane: a plane is the unit a
    strip-stored stack is decoded in.
    """
    present = [s for s in sources if s is not None]
    if not present:
        return 1
    plane_voxels = present[0].view3[1] * present[0].view3[2]
    per_plane = sum(s.plane_bytes for s in present) + 40 * plane_voxels
    return max(1, int(ram_bytes // max(1, per_plane * max(1, int(workers)))))


def scan_chunks(sources: list[VolumeSource | None], ram_bytes: float, workers: int) -> list[tuple[int, int, int, int]]:
    """``(z0, z1, y0, y1)`` chunks of a scan, in C order, that fit ``workers`` at a time in ``ram_bytes``.

    Whole planes while one fits (``slab_planes``); otherwise each plane is cut into bands of rows, a whole
    number of the mask's strips where it can be, so that memory does not grow with the plane's area either.
    """
    present = [s for s in sources if s is not None]
    depth, rows, cols = present[0].view3
    per_row = sum(s.view3[2] * max(s.dtype.itemsize, s.file_dtype.itemsize) for s in present) + 40 * cols
    planes = slab_planes(sources, ram_bytes, workers)
    if planes > 1 or per_row * rows * max(1, int(workers)) <= ram_bytes:
        return [(z0, z1, 0, rows) for z0, z1 in present[0].slabs(planes)]
    band = max(1, int(ram_bytes // (per_row * max(1, int(workers)))))
    rps = present[0].stack.rows_per_strip if present[0].stack is not None else 1
    if band >= rps:
        band -= band % rps
    return [(z, z + 1, y, min(y + band, rows)) for z in range(depth) for y in range(0, rows, band)]


def _validated_labels(block: np.ndarray, source: str) -> np.ndarray:
    """``block`` as int64 labels, raising as ``sparse_labels.as_mask_labels`` does for a value no label dtype holds."""
    if block.dtype.kind in "ub" or block.dtype == np.uint16:
        return block
    if block.dtype.kind not in "iu":
        if block.dtype.kind != "f" or not np.all(np.isfinite(block)) or np.any(block != np.floor(block)):
            raise ValueError(f"{source} holds labels of dtype {block.dtype} that are not whole numbers")
    if block.size and block.min() < 0:
        raise ValueError(
            f"{source} holds a negative label ({block.min()}); label ids must be 0 (background) or positive"
        )
    return block


def _row_runs(flat: np.ndarray, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """``(starts, lengths)`` of the runs of equal values of a C-order block of rows of ``cols``, split at row ends."""
    n = flat.size
    change = np.empty(n, dtype=bool)
    if n:
        change[0] = True
        np.not_equal(flat[1:], flat[:-1], out=change[1:])
        change[::cols] = True
    starts = np.flatnonzero(change)
    lengths = np.diff(np.append(starts, n))
    return starts, lengths


def _group_reduce(keys: np.ndarray, *columns: tuple[np.ndarray, str]):
    """``(unique keys, per-key reduction of each column)``; a column is ``(values, "sum" | "min" | "max")``."""
    if not keys.size:
        return keys[:0], [values[:0] for values, _ in columns]
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    firsts = np.flatnonzero(np.concatenate(([True], sk[1:] != sk[:-1])))
    out = []
    for values, how in columns:
        v = values[order]
        ufunc = {"sum": np.add, "min": np.minimum, "max": np.maximum}[how]
        out.append(ufunc.reduceat(v, firsts))
    return sk[firsts], out


@dataclass
class _Growable:
    """Per-label arrays that grow to the largest label seen."""

    fill: dict[str, tuple[np.dtype, int | float]]
    arrays: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, (dtype, value) in self.fill.items():
            self.arrays[name] = np.full(1, value, dtype=dtype)

    def ensure(self, top: int) -> None:
        size = self.arrays[next(iter(self.arrays))].size
        if top < size:
            return
        new = max(top + 1, size * 2)
        for name, (dtype, value) in self.fill.items():
            grown = np.full(new, value, dtype=dtype)
            grown[:size] = self.arrays[name]
            self.arrays[name] = grown

    def trimmed(self, n: int) -> dict[str, np.ndarray]:
        self.ensure(n - 1)
        return {name: a[:n].copy() for name, a in self.arrays.items()}


@dataclass(eq=False)
class FrameTables:
    """What the tracker reads off a frame's mask, without its voxels: the stand-in for ``SparseLabels``.

    ``areas_`` is ``SparseLabels.areas()`` (voxel count per label, the background's at index 0),
    ``lateral`` the labels with a voxel on the x/y border (ascending), ``first_voxel`` each label's
    smallest flat index (-1 for an absent label), and ``source`` the file (and the in-memory
    corrections) the frame's labels are read back from, a slab at a time.
    """

    shape: tuple[int, ...]
    label_dtype: np.dtype
    areas_: np.ndarray
    lateral: np.ndarray
    first_voxel: np.ndarray
    source: VolumeSource
    n_foreground: int
    #: Per label (first y, last y, first x, last x), -1/int32 max for an absent label (z: ``FrameScan.sums``).
    bbox_yx: np.ndarray | None = None
    #: The image the frame was scanned with, when it had one (the next frame's footprint pass reads it again).
    image_path: str | None = None

    @property
    def size(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64))

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def dtype(self) -> np.dtype:
        return self.label_dtype

    @property
    def nbytes(self) -> int:
        return int(self.areas_.nbytes + self.lateral.nbytes + self.first_voxel.nbytes)

    def max(self) -> int:
        """The largest label, 0 for an empty volume."""
        return int(self.areas_.size - 1)

    def areas(self) -> np.ndarray:
        return self.areas_.copy()

    def present(self) -> np.ndarray:
        """The labels the frame holds, ascending, in its label dtype."""
        present = np.flatnonzero(self.areas_)
        return present[present != 0].astype(self.label_dtype)

    def has_lateral(self, label: int) -> bool:
        k = int(np.searchsorted(self.lateral, label))
        return k < self.lateral.size and int(self.lateral[k]) == int(label)


@dataclass(eq=False)
class FrameScan:
    """One frame's ``FrameTables``, the sums its nuclei are built from, and its pair tables with the frame before.

    ``sums``: per label (index = label) ``areas`` (int64), ``sum_z``/``sum_y``/``sum_x`` (float64),
    ``zmin``/``zmax`` (int32), and with an image ``isum``/``isumsq`` (float64). ``overlaps``:
    ``(prev label, curr label, shared voxels)`` sorted by the pair (None without a previous
    frame). ``footprint``: the five float64 sums and voxel count per previous label of the
    correlation of the two images over the previous frame's foreground (None unless both frames
    have an image). ``percentile_hist``: ``(label, value, count)`` of the foreground values,
    when asked for.
    """

    tables: FrameTables
    border: set[int]
    sums: dict[str, np.ndarray]
    has_image: bool = False
    image_hist: np.ndarray | None = None
    values_hist: np.ndarray | None = None
    image_size: int = 0
    image_dtype: np.dtype | None = None
    overlaps: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    footprint: dict[str, np.ndarray] | None = None
    percentile_hist: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


def _image_source(path, view3: tuple[int, int, int], mask_path) -> VolumeSource | None:
    """The image of a frame, streamed with its mask; None (with a warning) when it cannot be."""
    try:
        source = VolumeSource(path)
    except (OSError, ValueError) as exc:
        logger.warning(f"Cannot read intensity image {path} ({exc}); no appearance term for this frame")
        return None
    if source.view3 != view3:
        if tuple(d for d in source.shape if d != 1) == tuple(d for d in view3 if d != 1):
            source.view3 = view3
        else:
            logger.warning(
                f"Intensity image {path} has shape {source.shape} but mask {mask_path} has {view3}; "
                f"no appearance term for this frame"
            )
            return None
    return source


@dataclass
class _Slab:
    """What one slab contributes; every array is compact (labels present in the slab)."""

    z0: int
    max_label: int
    labels: np.ndarray
    area: np.ndarray
    sz: np.ndarray
    sy: np.ndarray
    sx: np.ndarray
    zmin: np.ndarray
    zmax: np.ndarray
    first: np.ndarray
    ymin: np.ndarray
    ymax: np.ndarray
    xmin: np.ndarray
    xmax: np.ndarray
    border: np.ndarray
    lateral: np.ndarray
    pairs: tuple[np.ndarray, np.ndarray] | None = None
    isum: np.ndarray | None = None
    isumsq: np.ndarray | None = None
    ibound: np.ndarray | None = None
    image_hist: np.ndarray | None = None
    values_hist: np.ndarray | None = None
    fp_labels: np.ndarray | None = None
    fp: list[np.ndarray] | None = None
    fp_bound: np.ndarray | None = None
    ordered: tuple[np.ndarray, ...] | None = None
    ordered_fp: tuple[np.ndarray, ...] | None = None
    phist: tuple[np.ndarray, np.ndarray] | None = None


def _scan_slab(
    z0: int,
    curr: np.ndarray,
    prev: np.ndarray | None,
    cimg: np.ndarray | None,
    pimg: np.ndarray | None,
    view3: tuple[int, int, int],
    sequential: bool,
    bins: int,
    want_percentiles: bool,
    source: str,
    y0: int = 0,
) -> _Slab:
    """One chunk's contribution: planes ``z0:`` of ``curr`` (and the others), rows ``y0:`` of each, every column."""
    depth, rows, cols = view3
    band = curr.shape[1] * cols  # voxels of one plane of the chunk
    curr = _validated_labels(curr, source)
    flat = curr.reshape(-1)
    starts, lengths = _row_runs(flat, cols)
    run_labels = flat[starts].astype(np.int64)
    keep = run_labels != 0
    starts, lengths, run_labels = starts[keep], lengths[keep].astype(np.int64), run_labels[keep]
    z = z0 + starts // band
    y = y0 + (starts % band) // cols
    x0 = starts % cols
    gstart = (z * rows + y) * cols + x0
    on_face = np.zeros(starts.size, dtype=bool)
    if cols > 1:
        on_face |= (x0 == 0) | (x0 + lengths == cols)
    if rows > 1:
        on_face |= (y == 0) | (y == rows - 1)
    lateral = (x0 == 0) | (x0 + lengths == cols) | (y == 0) | (y == rows - 1)
    if depth > 1:
        on_face |= (z == 0) | (z == depth - 1)
    labels, (area, sz, sy, sx, zmin, zmax, first, ymin, ymax, xmin, xmax) = _group_reduce(
        run_labels,
        (lengths, "sum"),
        (lengths * z, "sum"),
        (lengths * y, "sum"),
        (lengths * x0 + lengths * (lengths - 1) // 2, "sum"),
        (z, "min"),
        (z, "max"),
        (gstart, "min"),
        (y, "min"),
        (y, "max"),
        (x0, "min"),
        (x0 + lengths - 1, "max"),
    )
    max_label = int(labels[-1]) if labels.size else 0
    if max_label > MAX_LABEL_ID:
        label_dtype_for(max_label)  # raises with the message the in-RAM read gives
    part = _Slab(
        z0,
        max_label,
        labels,
        area,
        sz,
        sy,
        sx,
        zmin,
        zmax,
        first,
        ymin,
        ymax,
        xmin,
        xmax,
        np.unique(run_labels[on_face]),
        np.unique(run_labels[lateral]),
    )
    if prev is not None:
        pflat = _validated_labels(prev, source).reshape(-1)
        change = np.empty(flat.size, dtype=bool)
        if flat.size:
            change[0] = True
            np.not_equal(flat[1:], flat[:-1], out=change[1:])
            change[1:] |= pflat[1:] != pflat[:-1]
        pstarts = np.flatnonzero(change)
        plen = np.diff(np.append(pstarts, flat.size)).astype(np.int64)
        pc, pp = flat[pstarts].astype(np.int64), pflat[pstarts].astype(np.int64)
        both = (pc != 0) & (pp != 0)
        keys, (counts,) = _group_reduce((pp[both] << 32) | pc[both], (plen[both], "sum"))
        part.pairs = (keys, counts)
    if cimg is not None:
        pixels = cimg.reshape(-1)
        fg = flat != 0
        lab = flat[fg].astype(np.int64)
        values = pixels[fg]
        if bins:
            part.image_hist = np.bincount(pixels, minlength=bins).astype(np.int64)
            part.values_hist = np.bincount(values, minlength=bins).astype(np.int64)
        if sequential:
            part.ordered = (lab, values)
        else:
            v = values.astype(np.float64)
            n = max_label + 1
            part.isum = np.bincount(lab, v, n)[labels]
            part.isumsq = np.bincount(lab, v * v, n)[labels]
            part.ibound = np.bincount(lab, np.abs(v), n)[labels]
        if want_percentiles:
            keys, (counts,) = _group_reduce((lab << 32) | values.astype(np.int64), (np.ones(lab.size, np.int64), "sum"))
            part.phist = (keys, counts)
    if prev is not None and cimg is not None and pimg is not None:
        pfg = pflat != 0
        plab = pflat[pfg].astype(np.int64)
        a = pimg.reshape(-1)[pfg]
        b = cimg.reshape(-1)[pfg]
        if sequential:
            part.ordered_fp = (plab, a, b)
        else:
            present = np.unique(plab)
            n = int(present[-1]) + 1 if present.size else 1
            a64, b64 = a.astype(np.float64), b.astype(np.float64)
            part.fp_labels = present
            part.fp = [
                np.bincount(plab, minlength=n)[present].astype(np.int64),
                np.bincount(plab, a64, n)[present],
                np.bincount(plab, b64, n)[present],
                np.bincount(plab, a64 * a64, n)[present],
                np.bincount(plab, b64 * b64, n)[present],
                np.bincount(plab, a64 * b64, n)[present],
            ]
            part.fp_bound = np.bincount(plab, np.maximum(np.abs(a64), np.abs(b64)) ** 2, n)[present]
    return part


def scan_frame(
    mask_path: str | Path | VolumeSource,
    image_path: str | Path | None = None,
    prev: FrameTables | None = None,
    prev_image_path: str | Path | None = None,
    *,
    ram_bytes: float = DEFAULT_RAM_GB * 2**30,
    workers: int = DEFAULT_WORKERS,
    keep_dtype: bool = False,
    want_percentiles: bool = False,
    _sequential: bool | None = None,
) -> FrameScan:
    """``mask_path``'s ``FrameScan``: its tables and nuclei sums, and its pair tables with ``prev``.

    ``prev`` (the previous frame's ``FrameTables``, whose ``source`` is read again here in the same
    slabs) gives the overlap table; with both images also the footprint sums. Memory: ``workers``
    slabs of the two masks and two images, sized to ``ram_bytes``, plus tables of the objects.
    """
    curr_src = mask_path if isinstance(mask_path, VolumeSource) else VolumeSource(mask_path)
    view3 = curr_src.view3
    if prev is not None and prev.source.view3 != view3:
        logger.warning(
            f"{curr_src.path} has shape {curr_src.shape} but the frame before it {prev.source.shape}; "
            f"no voxel overlap between them"
        )
        prev, mismatched = None, True
    else:
        mismatched = False
    cimg = None if image_path is None else _image_source(image_path, view3, curr_src.path)
    pimg = None
    prev_image_path = prev_image_path if prev_image_path is not None or prev is None else prev.image_path
    if prev is not None and cimg is not None and prev_image_path is not None:
        pimg = _image_source(prev_image_path, view3, prev.source.path)
    image_dtype = None if cimg is None else cimg.dtype
    bins = 1 << (8 * image_dtype.itemsize) if image_dtype in HISTOGRAM_DTYPES else 0
    if cimg is not None and not bins:
        raise NotImplementedError(
            f"out-of-core tracking reads the background level of 8- and 16-bit images only; {image_path} is "
            f"{image_dtype} (turn track_ooc off, or convert the images)"
        )
    integer_images = all(s is None or s.dtype.kind in "ui" for s in (cimg, pimg))
    sequential = (not integer_images) if _sequential is None else _sequential
    prev_src = None if prev is None else prev.source
    if max(view3) >= 2**24:
        # The in-RAM tracker sums coordinates cast to float32, exact below 2**24 only.
        raise NotImplementedError(f"{curr_src.path}: an axis of {max(view3)} voxels is beyond out-of-core tracking")
    sources = [curr_src, prev_src, cimg, pimg]
    if any(s is not None and s.stack is None for s in sources):
        chunks = [(0, view3[0], 0, view3[1])]  # a file read whole is read once, as one chunk
    else:
        chunks = scan_chunks(sources, ram_bytes, workers)

    def scan(r: tuple[int, int, int, int]) -> _Slab:
        z0, z1, y0, y1 = r

        def read(src):
            if src is None:
                return None
            if (y0, y1) == (0, view3[1]):
                return src.read(z0, z1)
            return src.read_box(z0, z1, y0, y1, 0, view3[2], cache=False)

        return _scan_slab(
            z0,
            read(curr_src),
            read(prev_src),
            read(cimg),
            read(pimg),
            view3,
            sequential,
            bins,
            want_percentiles,
            curr_src.path,
            y0,
        )

    per_label = _Growable(
        {
            "areas": (np.dtype(np.int64), 0),
            "sum_z": (np.dtype(np.int64), 0),
            "sum_y": (np.dtype(np.int64), 0),
            "sum_x": (np.dtype(np.int64), 0),
            "zmin": (np.dtype(np.int32), np.iinfo(np.int32).max),
            "zmax": (np.dtype(np.int32), -1),
            "first": (np.dtype(np.int64), -1),
            "ymin": (np.dtype(np.int32), np.iinfo(np.int32).max),
            "ymax": (np.dtype(np.int32), -1),
            "xmin": (np.dtype(np.int32), np.iinfo(np.int32).max),
            "xmax": (np.dtype(np.int32), -1),
        }
    )
    if cimg is not None:
        per_label.fill.update({k: (np.dtype(np.float64), 0.0) for k in ("isum", "isumsq", "ibound")})
        per_label.__post_init__()
    fp_acc = _Growable({k: (np.dtype(np.float64), 0.0) for k in ("n", "sa", "sb", "saa", "sbb", "sab", "bound")})
    border: set[int] = set()
    lateral_parts: list[np.ndarray] = []
    pair_keys: list[np.ndarray] = []
    pair_counts: list[np.ndarray] = []
    phist_keys: list[np.ndarray] = []
    phist_counts: list[np.ndarray] = []
    image_hist = np.zeros(bins, dtype=np.int64) if bins else None
    values_hist = np.zeros(bins, dtype=np.int64) if bins else None
    max_label = 0
    for part in _ordered(scan, chunks, workers):
        max_label = max(max_label, part.max_label)
        per_label.ensure(max_label)
        a = per_label.arrays
        if part.labels.size:
            lab = part.labels
            a["areas"][lab] += part.area
            a["sum_z"][lab] += part.sz
            a["sum_y"][lab] += part.sy
            a["sum_x"][lab] += part.sx
            np.minimum.at(a["zmin"], lab, part.zmin.astype(np.int32))
            np.maximum.at(a["zmax"], lab, part.zmax.astype(np.int32))
            for name in ("ymin", "xmin"):
                np.minimum.at(a[name], lab, getattr(part, name).astype(np.int32))
            for name in ("ymax", "xmax"):
                np.maximum.at(a[name], lab, getattr(part, name).astype(np.int32))
            unseen = a["first"][lab] < 0
            a["first"][lab[unseen]] = part.first[unseen]
        border.update(int(v) for v in part.border)
        lateral_parts.append(part.lateral)
        if part.pairs is not None:
            pair_keys.append(part.pairs[0])
            pair_counts.append(part.pairs[1])
            if len(pair_keys) >= 64:
                k, (c,) = _group_reduce(np.concatenate(pair_keys), (np.concatenate(pair_counts), "sum"))
                pair_keys, pair_counts = [k], [c]
        if part.image_hist is not None:
            image_hist += part.image_hist
            values_hist += part.values_hist
        if part.ordered is not None:
            lab, values = part.ordered
            v = values.astype(np.float64)
            np.add.at(a["isum"], lab, v)
            np.add.at(a["isumsq"], lab, v * v)
        elif part.isum is not None and part.labels.size:
            a["isum"][part.labels] += part.isum
            a["isumsq"][part.labels] += part.isumsq
            a["ibound"][part.labels] += part.ibound
        if part.ordered_fp is not None:
            plab, pa, pb = part.ordered_fp
            if plab.size:
                fp_acc.ensure(int(plab.max()))
                f = fp_acc.arrays
                a64, b64 = pa.astype(np.float64), pb.astype(np.float64)
                np.add.at(f["n"], plab, 1.0)
                np.add.at(f["sa"], plab, a64)
                np.add.at(f["sb"], plab, b64)
                np.add.at(f["saa"], plab, a64 * a64)
                np.add.at(f["sbb"], plab, b64 * b64)
                np.add.at(f["sab"], plab, a64 * b64)
        elif part.fp is not None and part.fp_labels.size:
            fp_acc.ensure(int(part.fp_labels[-1]))
            f = fp_acc.arrays
            for name, values in zip(("n", "sa", "sb", "saa", "sbb", "sab"), part.fp, strict=True):
                f[name][part.fp_labels] += values
            f["bound"][part.fp_labels] += part.fp_bound
        if part.phist is not None:
            phist_keys.append(part.phist[0])
            phist_counts.append(part.phist[1])
            if len(phist_keys) >= 64:
                k, (c,) = _group_reduce(np.concatenate(phist_keys), (np.concatenate(phist_counts), "sum"))
                phist_keys, phist_counts = [k], [c]

    n = max_label + 1
    sums = per_label.trimmed(n)
    if not sequential and (
        max(float(sums["sum_z"].max()), float(sums["sum_y"].max()), float(sums["sum_x"].max())) >= EXACT_FLOAT64_INT
        or (cimg is not None and float(sums["isumsq"].max(initial=0.0)) >= EXACT_FLOAT64_INT / 2)
        or (cimg is not None and float(sums["ibound"].max(initial=0.0)) >= EXACT_FLOAT64_INT / 2)
        or float(fp_acc.arrays["bound"].max(initial=0.0)) >= EXACT_FLOAT64_INT / 2
    ):
        # A sum past float64's exact integers depends on the order it was added in: take it the
        # in-RAM tracker's way, voxel by voxel in C order.
        logger.info(f"{curr_src.path}: per-label sums reach 2**53; scanning again voxel by voxel")
        return scan_frame(
            curr_src,
            image_path,
            prev,
            prev_image_path,
            ram_bytes=ram_bytes,
            workers=workers,
            keep_dtype=keep_dtype,
            want_percentiles=want_percentiles,
            _sequential=True,
        )
    areas = sums.pop("areas")
    first = sums.pop("first")
    bbox = np.stack([sums.pop(k) for k in ("ymin", "ymax", "xmin", "xmax")], axis=1)
    sums.pop("ibound", None)
    n_fg = int(areas.sum())
    areas[0] = curr_src.size - n_fg
    for axis in ("sum_z", "sum_y", "sum_x"):
        sums[axis] = sums[axis].astype(np.float64)
    sums["areas"] = areas.copy()
    sums["areas"][0] = 0
    lateral = np.unique(np.concatenate(lateral_parts)) if lateral_parts else np.zeros(0, np.int64)
    if keep_dtype:
        label_dtype = np.dtype(curr_src.dtype)
    elif curr_src.dtype == np.uint16:
        label_dtype = np.dtype(np.uint16)
    elif n_fg == 0 or curr_src.dtype.kind == "b" or curr_src.dtype == np.uint8:
        label_dtype = np.dtype(np.uint16)
    else:
        label_dtype = label_dtype_for(max_label)
    tables = FrameTables(tuple(curr_src.shape), label_dtype, areas, lateral, first, curr_src, n_fg)
    tables.bbox_yx = bbox
    scan_out = FrameScan(tables, {v for v in border if v}, sums)
    if cimg is not None:
        tables.image_path = cimg.path
        scan_out.has_image = True
        scan_out.image_hist = image_hist
        scan_out.values_hist = values_hist
        scan_out.image_size = curr_src.size
        scan_out.image_dtype = image_dtype
    if mismatched:  # linked on distance alone, like any pair that shares no voxel
        empty = np.zeros(0, dtype=np.int64)
        scan_out.overlaps = (empty, empty.copy(), empty.copy())
    if prev is not None:
        if pair_keys:
            k, (c,) = _group_reduce(np.concatenate(pair_keys), (np.concatenate(pair_counts), "sum"))
        else:
            k = c = np.zeros(0, dtype=np.int64)
        scan_out.overlaps = (k >> 32, k & 0xFFFFFFFF, c)
    if pimg is not None:
        m = int(prev.max()) + 1
        fp_acc.ensure(m - 1)
        scan_out.footprint = {k: v[:m].copy() for k, v in fp_acc.arrays.items() if k != "bound"}
    if want_percentiles:
        if phist_keys:
            k, (c,) = _group_reduce(np.concatenate(phist_keys), (np.concatenate(phist_counts), "sum"))
        else:
            k = c = np.zeros(0, dtype=np.int64)
        scan_out.percentile_hist = (k >> 32, k & 0xFFFFFFFF, c)
    return scan_out


def _ordered(fn, items, workers: int) -> Iterator:
    """``fn(item)`` over ``items`` on the stream pool, ``workers`` at a time, in order."""
    yield from file_utils.ordered_map(fn, items, workers)


def footprint_correlations(scan: FrameScan) -> dict[int, float] | None:
    """``mitosis_detection.footprint_correlations_from_values`` of the pair, from the scan's footprint sums."""
    if scan.footprint is None:
        return None
    from bfs2.tracking.mitosis_detection import _correlations_from_sums

    f = scan.footprint
    if not np.any(f["n"]):
        return {}
    top = int(np.flatnonzero(f["n"])[-1]) + 1
    return _correlations_from_sums(*(f[k][:top] for k in ("n", "sa", "sb", "saa", "sbb", "sab")))


def background_level(scan: FrameScan) -> float | None:
    """``nucleus_tracker.sparse_background`` of the frame's image, from the scan's histograms."""
    from bfs2.tracking.nucleus_tracker import _histogram_median

    if not scan.has_image:
        return None
    n = int(scan.image_size - scan.tables.n_foreground)
    if n <= 0:
        return None
    return _histogram_median(scan.image_hist - scan.values_hist, n)


def label_percentiles_from_hist(scan: FrameScan, percentile: float = 99.0) -> dict[int, float]:
    """``bead_filter.foreground_percentiles`` of the frame: each label's values rebuilt from its histogram.

    An order statistic does not depend on the order the values come in, so ``np.percentile`` of a
    label's values in ascending order is the one of the same values in voxel order.
    """
    if scan.percentile_hist is None:
        return {}
    labels, values, counts = scan.percentile_hist
    if not labels.size:
        return {}
    dtype = scan.image_dtype
    out: dict[int, float] = {}
    firsts = np.flatnonzero(np.concatenate(([True], labels[1:] != labels[:-1])))
    ends = np.append(firsts[1:], labels.size)
    for a, b in zip(firsts.tolist(), ends.tolist(), strict=True):
        lab = int(labels[a])
        if lab:
            out[lab] = float(np.percentile(np.repeat(values[a:b].astype(dtype), counts[a:b]), percentile))
    return out


class StreamedPlanes:
    """``lut[frame]`` for a frame held as ``FrameTables``, read from its source a slab at a time for ``write_tiff``.

    The same planes ``frame_stream.SparsePlanes`` gives for the frame's ``SparseLabels``.
    """

    #: ``tiff_writer`` writes it straight to its file: a frame's compressed file can exceed the memory budget.
    stream_to_file = True

    def __init__(self, tables: FrameTables, lut: np.ndarray | None = None, dtype=None) -> None:
        self.tables = tables
        self.lut = lut
        self.dtype = np.dtype(dtype if dtype is not None else (tables.dtype if lut is None else lut.dtype))
        self.shape = tuple(tables.shape)
        self._whole: np.ndarray | None = None  # a source that is read whole is read once

    def _read(self, first: int, last: int) -> np.ndarray:
        source = self.tables.source
        if source.stack is not None:
            return source.read(first, last)
        if self._whole is None:
            self._whole = source.read(0, source.view3[0])
        return self._whole[first:last]

    def max(self) -> int:
        present = self.tables.present()
        if not present.size:
            return 0
        values = present if self.lut is None else self.lut[present]
        return int(values.max())

    def labels(self) -> np.ndarray:
        from bfs2.tracking.frame_stream import present_labels

        present = self.tables.present()
        values = present if self.lut is None else present_labels(self.lut[present])
        return values.astype(self.dtype, copy=False)

    def _relabel(self, block: np.ndarray) -> np.ndarray:
        if self.lut is None:
            return block.astype(self.dtype, copy=False)
        return self.lut[block].astype(self.dtype, copy=False)

    def dense(self) -> np.ndarray:
        return self._relabel(self._read(0, self.tables.source.view3[0])).reshape(self.shape)

    def block(self, first: int, last: int) -> np.ndarray:
        return self._relabel(self._read(first, last))

    def rows(self, z: int, y0: int, y1: int) -> np.ndarray:
        """Rows ``y0:y1`` of plane ``z`` (``write_tiff`` encodes a plane larger than its block this way)."""
        source = self.tables.source
        if source.stack is None:
            return self._relabel(self._read(z, z + 1)[0, y0:y1])
        return self._relabel(source.read_box(z, z + 1, y0, y1, 0, source.view3[2], cache=False)[0])


def nuclei_from_scan(
    scan: FrameScan,
    timepoint: int,
    voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    min_volume_um3: float = 0.0,
    background: float | None = None,
) -> list:
    """``nucleus_tracker.extract_nuclei_from_sparse`` of the frame, from its scan: the same nuclei."""
    from bfs2.tracking.nucleus_tracker import _label_intensity_stats, _nuclei_from_label_stats

    s = scan.sums
    max_label = scan.tables.max()
    if not scan.tables.n_foreground:
        return []
    intensity_stats = None
    if scan.has_image:
        intensity_stats = _label_intensity_stats(s["isum"], s["isumsq"], s["areas"])
    voxel_vol = voxel_size[0] * voxel_size[1] * voxel_size[2]
    nuclei, skipped = _nuclei_from_label_stats(
        s["areas"],
        s["sum_z"],
        s["sum_y"],
        s["sum_x"],
        max_label,
        timepoint,
        voxel_vol,
        min_volume_um3,
        border_labels=scan.border,
        intensity_stats=intensity_stats,
        planar=scan.tables.source.view3[0] == 1,
        intensity_background=background,
        z_ranges=(s["zmin"], s["zmax"]),
    )
    if skipped:
        logger.debug(f"Timepoint {timepoint}: skipped {skipped} nuclei below {min_volume_um3:.0f} µm³")
    return nuclei


def label_props_from_scan(scan: FrameScan) -> list:
    """``frame_stream.label_props`` of the frame (area, centroid, bbox per label, ascending), from its scan.

    The coordinate sums are exact integers, so each centroid is the one ``label_props`` divides out.
    """
    from bfs2.tracking.frame_stream import LabelProps

    t, s = scan.tables, scan.sums
    planar = len(t.shape) == 2
    out = []
    for lab in np.flatnonzero(s["areas"]).tolist():
        n = int(s["areas"][lab])
        y0, y1, x0, x1 = (int(v) for v in t.bbox_yx[lab])
        z0, z1 = int(s["zmin"][lab]), int(s["zmax"][lab])
        centroid = (float(s["sum_y"][lab] / n), float(s["sum_x"][lab] / n))
        if planar:
            out.append(LabelProps(lab, n, centroid, (y0, x0, y1 + 1, x1 + 1)))
        else:
            out.append(
                LabelProps(lab, n, (float(s["sum_z"][lab] / n), *centroid), (z0, y0, x0, z1 + 1, y1 + 1, x1 + 1))
            )
    return out


def _box3(key, shape: tuple[int, ...], view3: tuple[int, int, int]) -> tuple[int, int, int, int, int, int]:
    """``(z0, z1, y0, y1, x0, x1)`` in the (Z, Y, X) view of a key of plain slices into a volume of ``shape``."""
    if not isinstance(key, tuple):
        key = (key,)
    if len(key) != len(shape) or not all(isinstance(k, slice) and k.step in (None, 1) for k in key):
        raise TypeError(f"LazyLabels takes one plain slice per axis, not {key!r}")
    bounds = [k.indices(n)[:2] for k, n in zip(key, shape, strict=True)]
    if len(shape) == 2:
        bounds = [(0, 1), *bounds]
    (z0, z1), (y0, y1), (x0, x1) = ((a, max(a, b)) for a, b in bounds)
    return z0, z1, y0, y1, x0, x1


class LazyLabels:
    """A frame's label volume as its file plus the corrections made to it, read a box at a time.

    The corrective passes (bead filter, fragment correction, rejoin, merge split) read a frame
    through the bounding boxes of the objects they inspect, and change it by merging labels,
    erasing them or re-cutting one object inside its own box. This gives them that, and only that:
    ``frame[box]`` decodes the box from the file, ``find_objects()`` and ``area(label)`` come from
    tables kept current through every change, and the changes are a label LUT plus box patches.
    Nothing ever holds the whole frame; ``np.asarray(frame)`` raises.
    """

    def __init__(self, scan: FrameScan) -> None:
        t, s = scan.tables, scan.sums
        self.source = t.source
        self.shape = tuple(t.shape)
        self.view3 = t.source.view3
        self.dtype = np.dtype(t.dtype)
        n = t.max() + 1
        self.lut: np.ndarray | None = None
        self.patches: list[tuple[tuple[int, ...], np.ndarray]] = []
        self.areas = s["areas"][:n].astype(np.int64)
        self.areas[0] = 0
        present = self.areas > 0
        bb = np.full((n, 6), -1, dtype=np.int64)
        bb[present] = np.stack(
            [
                s["zmin"][:n][present],
                s["zmax"][:n][present] + 1,
                t.bbox_yx[:n, 0][present],
                t.bbox_yx[:n, 1][present] + 1,
                t.bbox_yx[:n, 2][present],
                t.bbox_yx[:n, 3][present] + 1,
            ],
            axis=1,
        )
        self.bbox = bb
        self.first = t.first_voxel[:n].astype(np.int64)
        #: The largest label in the file itself, which ``lut`` is indexed by.
        self.raw_top = n - 1
        self._boxes: list | None = None

    # --- what numpy code reads off a mask -------------------------------------------------------
    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64))

    def __array__(self, dtype=None, copy=None):
        raise TypeError("a LazyLabels frame is read a box at a time; it is never made dense")

    def max(self) -> int:
        present = np.flatnonzero(self.areas)
        return int(present[-1]) if present.size else 0

    def area(self, label: int) -> int:
        return int(self.areas[label]) if 0 <= label < self.areas.size else 0

    def __getitem__(self, key) -> np.ndarray:
        z0, z1, y0, y1, x0, x1 = _box3(key, self.shape, self.view3)
        block = self.view().read_box(z0, z1, y0, y1, x0, x1)
        return block[0] if len(self.shape) == 2 else block

    def find_objects(self) -> list:
        """``ndi.find_objects(frame)``: each label's bounding box as slices, None for an absent label."""
        if self._boxes is None:
            self._boxes = self._find_objects()
        return list(self._boxes)

    def _find_objects(self) -> list:
        out: list = []
        for label in range(1, self.max() + 1):
            z0, z1, y0, y1, x0, x1 = (int(v) for v in self.bbox[label])
            if z0 < 0:
                out.append(None)
            elif len(self.shape) == 2:
                out.append((slice(y0, y1), slice(x0, x1)))
            else:
                out.append((slice(z0, z1), slice(y0, y1), slice(x0, x1)))
        return out

    def first_voxels(self, labels) -> dict[int, int]:
        """Each present label's first voxel (flat C-order index), as ``label_order.first_voxel`` finds it."""
        return {int(lab): int(self.first[lab]) for lab in labels if 0 < int(lab) < self.areas.size and self.areas[lab]}

    def view(self) -> VolumeSource:
        """The corrected frame as a source to scan and write (a snapshot: later changes do not reach it)."""
        return self.source.corrected(self.lut, list(self.patches), self.dtype)

    # --- changes ----------------------------------------------------------------------------------
    def copy(self) -> LazyLabels:
        out = LazyLabels.__new__(LazyLabels)
        out.__dict__.update(self.__dict__)
        out.patches = list(self.patches)
        out.areas, out.bbox, out.first = self.areas.copy(), self.bbox.copy(), self.first.copy()
        return out

    def _grow(self, top: int) -> None:
        n = self.areas.size
        if top < n:
            return
        self.areas = np.concatenate([self.areas, np.zeros(top + 1 - n, np.int64)])
        self.bbox = np.concatenate([self.bbox, np.full((top + 1 - n, 6), -1, np.int64)])
        self.first = np.concatenate([self.first, np.full(top + 1 - n, -1, np.int64)])

    def widen(self, max_id: int) -> None:
        """``sparse_labels.widened_for``: hold label ``max_id`` without wrapping it."""
        if max_id > np.iinfo(self.dtype).max:
            self.dtype = np.dtype(np.promote_types(self.dtype, label_dtype_for(max_id)))

    def relabel(self, mapping: dict[int, int]) -> None:
        """Every voxel of label ``old`` becomes ``new`` (0 erases it), for each ``old: new`` of ``mapping`` at once."""
        mapping = {int(a): int(b) for a, b in mapping.items() if int(a) != int(b) and 0 < int(a) < self.areas.size}
        if not mapping:
            return
        self._boxes = None
        top = max(self.areas.size - 1, *mapping.values())
        self._grow(top)
        m = np.arange(top + 1, dtype=np.int64)
        for old, new in mapping.items():
            m[old] = new
        lut = np.arange(self.raw_top + 1, dtype=np.int64) if self.lut is None else self.lut
        self.lut = m[lut].astype(self.dtype)
        self.patches = [(box, m[patch].astype(self.dtype)) for box, patch in self.patches]
        areas, bbox, first = self.areas.copy(), self.bbox.copy(), self.first.copy()
        for old in mapping:
            self.areas[old], self.bbox[old], self.first[old] = 0, -1, -1
        for old, new in mapping.items():
            if not new or not areas[old]:
                continue
            self.areas[new] += areas[old]
            if self.bbox[new, 0] < 0:
                self.bbox[new], self.first[new] = bbox[old], first[old]
            else:
                lo = np.minimum(self.bbox[new, 0::2], bbox[old, 0::2])
                hi = np.maximum(self.bbox[new, 1::2], bbox[old, 1::2])
                self.bbox[new, 0::2], self.bbox[new, 1::2] = lo, hi
                self.first[new] = min(self.first[new], first[old])

    def write_box(self, key, block: np.ndarray) -> None:
        """Replace the box ``key`` with ``block`` (final labels). Every label it changes must lie inside the box."""
        z0, z1, y0, y1, x0, x1 = _box3(key, self.shape, self.view3)
        before = self[key].reshape(z1 - z0, y1 - y0, x1 - x0)
        after = np.asarray(block).reshape(before.shape)
        self.widen(int(after.max()) if after.size else 0)
        self._grow(int(after.max()) if after.size else 0)
        b_labels, b_counts = np.unique(before, return_counts=True)
        a_labels, a_counts = np.unique(after, return_counts=True)
        changed = set(b_labels.tolist()) ^ set(a_labels.tolist())
        changed |= {
            int(lab)
            for lab in set(b_labels.tolist()) & set(a_labels.tolist())
            if np.any((before == lab) != (after == lab))
        }
        changed.discard(0)
        b_count = dict(zip(b_labels.tolist(), b_counts.tolist(), strict=True))
        for lab in changed:
            if lab < self.areas.size and self.areas[lab] and b_count.get(lab, 0) != self.areas[lab]:
                raise ValueError(f"label {lab} reaches outside the box being rewritten")
        self.patches.append(((z0, z1, y0, y1, x0, x1), after.astype(self.dtype)))
        self._boxes = None
        _, rows, cols = self.view3
        for lab in changed:
            where = np.nonzero(after == lab)
            if not where[0].size:
                self.areas[lab], self.bbox[lab], self.first[lab] = 0, -1, -1
                continue
            self.areas[lab] = where[0].size
            z, y, x = where[0] + z0, where[1] + y0, where[2] + x0
            self.bbox[lab] = (z.min(), z.max() + 1, y.min(), y.max() + 1, x.min(), x.max() + 1)
            self.first[lab] = int((np.int64(z[0]) * rows + y[0]) * cols + x[0])

    def adjacency(self, wanted: set[int], ram_bytes: float = DEFAULT_RAM_GB * 2**30, workers: int = DEFAULT_WORKERS):
        """``{(a, b): voxel faces}`` (a < b) of every pair of different labels in face contact, one of them in ``wanted``.

        What ``merge_fragment_labels`` counts along every axis of the mask, a slab at a time; a slab
        carries the plane before it, for the contacts across their boundary.
        """
        source = self.view()
        depth, rows, cols = self.view3
        planes = slab_planes([source], ram_bytes, workers)
        want = np.zeros(max(self.areas.size, max(wanted, default=0) + 1), dtype=bool)
        want[[w for w in wanted if w > 0]] = True

        def pairs(lo: np.ndarray, hi: np.ndarray):
            both = (lo != hi) & (lo != 0) & (hi != 0)
            a, b = lo[both].astype(np.int64), hi[both].astype(np.int64)
            keep = want[np.minimum(a, want.size - 1)] & (a < want.size) | want[np.minimum(b, want.size - 1)] & (
                b < want.size
            )
            a, b = a[keep], b[keep]
            return np.minimum(a, b) << 32 | np.maximum(a, b)

        def scan(r: tuple[int, int]):
            z0, z1 = r
            start = max(0, z0 - 1)
            block = source.read(start, z1)
            keys = []
            if depth > 1 and block.shape[0] > 1:
                keys.append(pairs(block[:-1], block[1:]))
            own = block[z0 - start :]
            if rows > 1:
                keys.append(pairs(own[:, :-1], own[:, 1:]))
            if cols > 1:
                keys.append(pairs(own[:, :, :-1], own[:, :, 1:]))
            k = np.concatenate(keys) if keys else np.zeros(0, np.int64)
            return _group_reduce(k, (np.ones(k.size, np.int64), "sum"))

        all_keys, all_counts = [], []
        for k, (c,) in _ordered(scan, source.slabs(planes), workers):
            all_keys.append(k)
            all_counts.append(c)
        if not all_keys:
            return {}
        k, (c,) = _group_reduce(np.concatenate(all_keys), (np.concatenate(all_counts), "sum"))
        return {(int(a >> 32), int(a & 0xFFFFFFFF)): int(n) for a, n in zip(k.tolist(), c.tolist(), strict=True)}


def find_objects_of(mask) -> list:
    """``ndi.find_objects(mask)``, for a dense mask or a ``LazyLabels`` frame."""
    if isinstance(mask, LazyLabels):
        return mask.find_objects()
    from scipy import ndimage as ndi

    return ndi.find_objects(mask)


def first_voxel_of(mask, box, label: int) -> int:
    """``label_order.first_voxel(mask, box, label)``; a ``LazyLabels`` frame keeps it in its tables."""
    if isinstance(mask, LazyLabels):
        return int(mask.first[label])
    from bfs2.tracking.label_order import first_voxel

    return first_voxel(mask, box, label)


def copy_of(mask):
    """``sparse_labels.copy_labels(mask)``, for a dense mask or a ``LazyLabels`` frame."""
    if isinstance(mask, LazyLabels):
        return mask.copy()
    from bfs2.tracking.sparse_labels import copy_labels

    return copy_labels(mask)


def merge_label_in_box(out, box, old: int, new: int) -> None:
    """``out[box][out[box] == old] = new``: label ``old`` (which lies inside its own ``box``) becomes ``new``."""
    if isinstance(out, LazyLabels):
        out.relabel({int(old): int(new)})
        return
    region = out[box]
    region[region == old] = new
