"""A tracking frame read, relabelled and written a block of planes at a time.

A frame of a large recording is read for its foreground: where the mask labels voxels, the
image there, and the image's histogram (the background level is its median). None of that
needs the whole frame in memory at once, and holding it -- a mask, an image, the next frame's
pair being prefetched, a tracked mask being written, several masks being relabelled -- is
what made the tracker's peak grow with the frame. Here a stack is decoded ``STREAM_GROUP_BYTES``
of planes at a time and each block is dropped once its foreground has been taken, so what a
frame holds is its foreground plus a few blocks, whatever the frame's size.

The results are exactly what the dense reads gave: the same foreground (C order), the same
labels (held as ``load_single_mask`` holds them: uint16 while every id fits, else uint32), the
same image values and the same histogram; a stack this module cannot read a block at a time is
read whole, as before.
"""

from __future__ import annotations

import functools
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bfs2.tracking import file_utils
from bfs2.tracking.sparse_labels import SparseLabels, as_mask_labels, index_dtype
from bfs2.utils.tiff_writer import needs_bigtiff

logger = logging.getLogger(__name__)

try:
    import tifffile
except ImportError:  # pragma: no cover - tifffile is a core dependency
    tifffile = None

#: Images whose whole-frame histogram is counted as the frame streams by; the background level
#: of any other image needs every background value, so such an image is read whole.
HISTOGRAM_DTYPES = (np.dtype(np.uint8), np.dtype(np.uint16))
#: Voxels an image histogram counts at a time: bincount widens its input to 8 bytes a voxel.
HIST_CHUNK_VOXELS = 1 << 20


@dataclass(eq=False)
class FrameRead:
    """One frame's mask foreground and the image on it.

    ``sparse``: the mask's foreground, its labels uint16 or, once an id exceeds 65,535, uint32
    (``sparse_labels.as_mask_labels``). ``border``: the labels on a face of
    the volume, on every axis longer than one plane. With an image (``has_image``): ``values`` is
    the image at ``sparse.idx``, ``at_prev`` the image at the ``prev_idx`` asked for,
    ``image_hist`` the whole image's histogram for an 8- or 16-bit image and ``values_hist`` that
    of ``values``; ``image`` holds the dense image only when it could not be streamed, and
    ``image_size``/``image_dtype`` describe it.
    """

    sparse: SparseLabels
    border: set[int]
    has_image: bool = False
    values: np.ndarray | None = None
    at_prev: np.ndarray | None = None
    image_hist: np.ndarray | None = None
    values_hist: np.ndarray | None = None
    image: np.ndarray | None = None
    image_size: int = 0
    image_dtype: np.dtype | None = None


def border_labels(sparse: SparseLabels) -> set[int]:
    """``_border_labels`` of the dense volume, from its foreground: labels on a face of an axis longer than one."""
    if not sparse.idx.size:
        return set()
    shape = sparse.shape
    idx = sparse.idx.astype(np.int64)
    on_face = np.zeros(idx.size, dtype=bool)
    stride = 1
    for size in reversed(shape):
        if size > 1:
            coord = (idx // stride) % size
            on_face |= (coord == 0) | (coord == size - 1)
        stride *= size
    return {int(v) for v in np.unique(sparse.labels[on_face]) if v}


def _block_border(block: np.ndarray, first: int, depth: int) -> set[int]:
    """Labels of ``block`` (planes ``first:``) on a face of the ``depth``-plane stack it belongs to."""
    rows, cols = block.shape[1:]
    faces = []
    if rows > 1:
        faces.append(block[:, [0, rows - 1], :].ravel())
    if cols > 1:
        faces.append(block[:, :, [0, cols - 1]].ravel())
    if depth > 1 and first == 0:
        faces.append(block[0].ravel())
    if depth > 1 and first + block.shape[0] == depth:
        faces.append(block[-1].ravel())
    if not faces:
        return set()
    return {int(v) for v in np.unique(np.concatenate(faces)) if v}


def _fit_image(image: np.ndarray | None, shape: tuple[int, ...], mask_path, image_path) -> np.ndarray | None:
    """``image`` in the mask's shape, reshaped across singleton axes only; None (with a warning) otherwise."""
    if image is not None and tuple(image.shape) != tuple(shape):
        # Singleton axes only, e.g. (1, Y, X) vs (Y, X): a same-size transposed or re-chunked
        # image would reshape without complaint and give every nucleus scrambled statistics.
        if tuple(d for d in image.shape if d != 1) == tuple(d for d in shape if d != 1):
            image = image.reshape(shape)
        else:
            logger.warning(
                f"Intensity image {image_path} has shape {image.shape} but mask {mask_path} has {tuple(shape)}; "
                f"no appearance term for this frame"
            )
            image = None
    return image


def read_frame(
    mask_path: str | Path,
    image_path: str | Path | None = None,
    prev_idx: np.ndarray | None = None,
    *,
    group_bytes: int | None = None,
    workers: int | None = None,
    keep_dtype: bool = False,
    debug_mode: bool = False,
    device: int | None = None,
) -> FrameRead:
    """``mask_path``'s foreground and, when ``image_path`` is given, the image on it.

    ``prev_idx`` (ascending flat indices, e.g. the previous frame's foreground) also gathers the
    image there, into ``at_prev``. A plain strip-stored mask is read a block of planes at a
    time, and an 8- or 16-bit strip-stored image of the same shape in lock step with it; any
    other mask or image is read whole, exactly as ``load_single_mask`` and ``read_tiff_volume``
    read it. An unreadable image costs the frame its image, with a warning, as it did; an
    unreadable mask raises. The labels are held as ``load_single_mask`` holds them -- uint16
    while every id fits, else uint32, never a wrapped id -- or, with ``keep_dtype``, in the
    file's dtype (a tracked mask's track ids). ``debug_mode`` logs what was read. ``device``: a GPU to find the foreground and count the histogram on.
    """
    group_bytes = file_utils.STREAM_GROUP_BYTES if group_bytes is None else group_bytes
    workers = file_utils.STREAM_WORKERS if workers is None else workers
    # The two layouts are parsed side by side: walking a lattice stack's 702 IFDs over the WSL
    # mount takes ~0.25 s a file, and one after the other it was a quarter of a frame's read.
    image_layout = None if image_path is None else file_utils.stream_pool().submit(file_utils.strip_stack, image_path)
    mstack = file_utils.strip_stack(mask_path)
    istack = None
    if image_layout is not None:
        try:
            istack = image_layout.result()
        except (OSError, ValueError) as exc:
            logger.warning(f"Cannot read intensity image {image_path} ({exc}); no appearance term for this frame")
            image_path = None
        if mstack is None or (
            istack is not None and (istack.shape != mstack.shape or istack.dtype not in HISTOGRAM_DTYPES)
        ):
            istack = None
    if mstack is None:
        mask = file_utils.read_tiff_volume(mask_path)
        if not keep_dtype:
            mask = as_mask_labels(mask, mask_path)
        sparse = SparseLabels.from_dense(mask)
        del mask
        frame = FrameRead(sparse, border_labels(sparse))
    elif istack is None:
        frame = _read_frame_streamed(mstack, None, prev_idx, group_bytes, workers, keep_dtype, device)
    else:
        try:
            frame = _read_frame_streamed(mstack, istack, prev_idx, group_bytes, workers, keep_dtype, device)
        except (OSError, ValueError) as exc:  # the image's fault costs the frame its image; the mask's raises below
            logger.warning(f"Cannot read intensity image {image_path} ({exc}); no appearance term for this frame")
            return _read_frame_streamed(mstack, None, prev_idx, group_bytes, workers, keep_dtype, device)
    if image_path is not None and istack is None:
        _add_whole_image(frame, mask_path, image_path, prev_idx)
    if debug_mode:
        logger.info(
            f"Loaded mask {mask_path}: shape={frame.sparse.shape}, {frame.sparse.idx.size} foreground voxels, "
            f"{frame.sparse.nbytes / 1e6:.2f}MB held" + (f"; image {image_path} on it" if frame.has_image else "")
        )
    return frame


def _gpu(device):
    """CuPy, when ``device`` names a GPU to process blocks on; None otherwise."""
    if device is None:
        return None
    try:
        import cupy as cp
    except ImportError:
        return None
    return cp


def _block_parts(masks, image, z0: int, depth: int, bins: int, prev, device):
    """One block's foreground (flat indices from the block's start), labels, border labels, and the image
    on it: its histogram, its values at the foreground and at ``prev`` (absolute indices) -- on ``device``
    when given (``to_device_pinned`` uploads; the counts and indices are integers, so the GPU and the CPU
    give the same arrays), else on the CPU."""
    plane = masks.shape[1] * masks.shape[2]
    lo, hi = z0 * plane, (z0 + masks.shape[0]) * plane
    cp = _gpu(device)
    if cp is not None:
        try:
            return _block_parts_gpu(cp, device, masks, image, z0, depth, bins, prev, lo, hi)
        except Exception as exc:  # noqa: BLE001 - a GPU that cannot take the block costs speed, not the frame
            _warn_gpu(exc)
    flat = masks.reshape(-1)
    local = np.flatnonzero(flat)
    labels = flat[local]
    border = _block_border(masks, z0, depth)
    hist = values = at_prev = None
    if image is not None:
        pixels = image.reshape(-1)
        hist = _histogram(pixels, bins)
        values = pixels[local]
        if prev is not None:
            a, b = np.searchsorted(prev, [lo, hi])
            at_prev = pixels[prev[a:b] - lo]
        hist = (hist, _histogram(values, bins))
    return local, labels, border, hist, values, at_prev


def _histogram(pixels: np.ndarray, bins: int) -> np.ndarray:
    """``np.bincount(pixels, minlength=bins)``, counted ``HIST_CHUNK_VOXELS`` at a time (bincount widens to intp)."""
    hist = np.zeros(bins, dtype=np.int64)
    for start in range(0, pixels.size, HIST_CHUNK_VOXELS):
        hist += np.bincount(pixels[start : start + HIST_CHUNK_VOXELS], minlength=bins)
    return hist


def _reader_stream(cp, device: int):  # pragma: no cover - GPU only
    """This thread's non-blocking CUDA stream on ``device``.

    On the legacy default stream every copy and kernel the reader issued queued in front of the
    tracker's own GPU work on the main thread: a lattice frame's 2.8 GB of uploads made each
    frame's assignment wait behind the next frame's read.
    """
    streams = getattr(_READER_STREAMS, "by_device", None)
    if streams is None:
        streams = _READER_STREAMS.by_device = {}
    if device not in streams:
        with cp.cuda.Device(device):
            streams[device] = cp.cuda.Stream(non_blocking=True)
    return streams[device]


_READER_STREAMS = threading.local()


def _block_parts_gpu(cp, device, masks, image, z0, depth, bins, prev, lo, hi):  # pragma: no cover - GPU only
    from bfs2.utils.xp import to_device_pinned

    with cp.cuda.Device(int(device)), _reader_stream(cp, int(device)):
        block = to_device_pinned(masks)
        flat = block.reshape(-1)
        local = cp.flatnonzero(flat)
        labels = flat[local]
        rows, cols = masks.shape[1:]
        faces = []
        if rows > 1:
            faces.append(block[:, [0, rows - 1], :].ravel())
        if cols > 1:
            faces.append(block[:, :, [0, cols - 1]].ravel())
        if depth > 1 and z0 == 0:
            faces.append(block[0].ravel())
        if depth > 1 and z0 + masks.shape[0] == depth:
            faces.append(block[-1].ravel())
        border = {int(v) for v in cp.unique(cp.concatenate(faces)).get() if v} if faces else set()
        del block, flat
        hist = values = at_prev = None
        if image is not None:
            pixels = to_device_pinned(image).reshape(-1)
            gathered = pixels[local]
            hist = (
                cp.asnumpy(cp.bincount(pixels, minlength=bins)).astype(np.int64, copy=False),
                cp.asnumpy(cp.bincount(gathered, minlength=bins)).astype(np.int64, copy=False),
            )
            values = cp.asnumpy(gathered)
            del gathered
            if prev is not None:
                a, b = np.searchsorted(prev, [lo, hi])
                at_prev = cp.asnumpy(pixels[cp.asarray(prev[a:b] - lo)])
            del pixels
        return cp.asnumpy(local.astype(cp.int32)), cp.asnumpy(labels), border, hist, values, at_prev


_GPU_WARNED = False


def _warn_gpu(exc) -> None:
    global _GPU_WARNED
    if not _GPU_WARNED:
        _GPU_WARNED = True
        logger.warning(f"Reading frames on the CPU: the GPU could not take a block ({exc})")


def _collect(parts_iter, shape, idx_dtype, label_dtype, bins: int, with_image: bool):
    """A frame from its blocks' parts, in order."""
    plane = shape[1] * shape[2]
    idx_parts, label_parts, value_parts, prev_parts = [], [], [], []
    border: set[int] = set()
    hist_total = np.zeros(bins, dtype=np.int64) if with_image else None
    values_total = np.zeros(bins, dtype=np.int64) if with_image else None
    for z0, (local, labels, part_border, hist, values, at_prev) in parts_iter:
        idx_parts.append(local.astype(idx_dtype) + z0 * plane)
        label_parts.append(labels)
        border |= part_border
        if hist_total is not None:
            hist_total += hist[0]
            values_total += hist[1]
            value_parts.append(values)
            if at_prev is not None:
                prev_parts.append(at_prev)
    idx = np.concatenate(idx_parts) if idx_parts else np.zeros(0, dtype=idx_dtype)
    labels = np.concatenate(label_parts) if label_parts else np.zeros(0, dtype=label_dtype)
    return SparseLabels(tuple(shape), idx, labels), border, (hist_total, values_total), value_parts, prev_parts


def _read_frame_streamed(
    mstack, istack, prev_idx, group_bytes: int, workers: int, keep_dtype: bool = False, device=None
) -> FrameRead:
    depth, rows, cols = mstack.shape
    plane = rows * cols
    per = max(1, int(group_bytes) // max(mstack.plane_bytes, istack.plane_bytes if istack is not None else 0))
    ranges = [(z, min(z + per, depth)) for z in range(0, depth, per)]
    bins = 1 << (8 * istack.dtype.itemsize) if istack is not None else 0
    prev = None if prev_idx is None or istack is None else np.asarray(prev_idx).astype(np.int64, copy=False)
    idx_dtype = index_dtype(depth * plane, np.zeros(0, dtype=np.int64)).dtype
    on_gpu = _gpu(device) is not None

    def decode(r: tuple[int, int]):
        z0, z1 = r
        masks = np.zeros((z1 - z0, rows, cols), dtype=mstack.dtype)
        # The block keeps the file's dtype: a narrower cast here would wrap ids before the foreground is found.
        file_utils.decode_planes(mstack, z0, z1, masks)
        image = None
        if istack is not None:
            image = np.zeros((z1 - z0, rows, cols), dtype=istack.dtype)
            file_utils.decode_planes(istack, z0, z1, image)
        if on_gpu:  # the GPU work happens in the reading thread, one block at a time
            return z0, (masks, image)
        return z0, _block_parts(masks, image, z0, depth, bins, prev, None)

    def parts():
        for z0, item in file_utils.ordered_map(decode, ranges, workers):
            yield z0, (_block_parts(*item, z0, depth, bins, prev, device) if on_gpu else item)

    sparse, border, hist, value_parts, prev_parts = _collect(
        parts(), mstack.shape, idx_dtype, mstack.dtype, bins, istack is not None
    )
    if not keep_dtype:
        sparse = SparseLabels(sparse.shape, sparse.idx, as_mask_labels(sparse.labels, mstack.path))
    if istack is None:
        return FrameRead(sparse, border)
    return FrameRead(
        sparse,
        border,
        has_image=True,
        values=np.concatenate(value_parts),
        at_prev=None if prev is None else np.concatenate(prev_parts) if prev_parts else np.zeros(0, istack.dtype),
        image_hist=hist[0],
        values_hist=hist[1],
        image_size=depth * plane,
        image_dtype=istack.dtype,
    )


def _add_whole_image(frame: FrameRead, mask_path, image_path, prev_idx) -> None:
    """Read ``image_path`` whole into ``frame``: an image that cannot be streamed (layout, shape or dtype)."""
    try:
        image = file_utils.read_tiff_volume(image_path)
    except (OSError, ValueError) as exc:  # an unreadable image costs this frame the term, not the frame
        logger.warning(f"Cannot read intensity image {image_path} ({exc}); no appearance term for this frame")
        return
    image = _fit_image(image, frame.sparse.shape, mask_path, image_path)
    if image is None:
        return
    flat = image.reshape(-1)
    frame.has_image = True
    frame.values = flat[frame.sparse.idx]
    frame.at_prev = None if prev_idx is None else flat[np.asarray(prev_idx)]
    frame.image = image
    frame.image_size = int(image.size)
    frame.image_dtype = image.dtype


def gather_image(image_path, idx: np.ndarray, shape: tuple[int, ...]) -> np.ndarray | None:
    """The image at the ascending flat indices ``idx`` of a volume of ``shape``; None (with a warning) if unreadable."""
    idx = np.asarray(idx).astype(np.int64, copy=False)
    try:
        stack = file_utils.strip_stack(image_path)
        if stack is not None and stack.shape == tuple(shape):
            plane = stack.shape[1] * stack.shape[2]

            def block(r: tuple[int, int]) -> np.ndarray:
                image = np.zeros((r[1] - r[0], *stack.shape[1:]), dtype=stack.dtype)
                file_utils.decode_planes(stack, r[0], r[1], image)
                a, b = np.searchsorted(idx, [r[0] * plane, r[1] * plane])
                return image.reshape(-1)[idx[a:b] - r[0] * plane]

            ranges = file_utils.plane_ranges(stack, file_utils.STREAM_GROUP_BYTES)
            parts = list(file_utils.ordered_map(block, ranges, file_utils.STREAM_WORKERS))
            return np.concatenate(parts) if parts else np.zeros(0, dtype=stack.dtype)
        image = file_utils.read_tiff_volume(image_path)
    except (OSError, ValueError) as exc:
        logger.warning(f"Cannot read intensity image {image_path} ({exc}); no appearance term for this frame")
        return None
    image = _fit_image(image, shape, image_path, image_path)
    return None if image is None else image.reshape(-1)[idx]


def corrected_foreground(frame: FrameRead, mask: np.ndarray):
    """The foreground of ``mask``, ``frame``'s mask after the corrective passes changed it.

    Those passes relabel, split and erase; they never label a voxel the frame was read as
    background. So the corrected labels are read at the frame's own foreground -- a gather over
    the foreground, not a scan of the volume -- and one count of the volume's non-zero voxels
    proves nothing was added. Returns ``(sparse, border, positions, values)``: ``positions`` are
    the kept voxels' places in ``frame.sparse`` (None when every voxel is kept) and ``values``
    the image there.
    """
    from bfs2.tracking.nucleus_tracker import _border_labels

    mask = np.asarray(mask)
    at = mask.reshape(-1)[frame.sparse.idx]
    keep = at != 0
    positions = None if keep.all() else np.flatnonzero(keep)
    idx = frame.sparse.idx if positions is None else frame.sparse.idx[positions]
    labels = at if positions is None else at[positions]
    if int(np.count_nonzero(mask)) != idx.size:
        raise ValueError("the corrected frame labels voxels the frame read as background")
    values = frame.values if frame.values is None or positions is None else frame.values[positions]
    border = _border_labels(mask if mask.ndim == 3 else mask[np.newaxis], np)
    return SparseLabels(tuple(mask.shape), idx, labels), border, positions, values


@dataclass(frozen=True)
class LabelProps:
    """What ``skimage.measure.regionprops`` gives a label that the radius estimates read."""

    label: int
    area: int
    centroid: tuple[float, ...]
    bbox: tuple[int, ...]


def label_props(sparse: SparseLabels) -> list[LabelProps]:
    """``regionprops(dense)``'s area, centroid and bbox per label, ascending, from the foreground alone.

    Coordinates are integers, so each centroid's sum is exact in float64 and the centroid is the
    one ``regionprops`` computes (``coords.mean(axis=0)``), bit for bit.
    """
    if not sparse.labels.size:
        return []
    order = np.argsort(sparse.labels, kind="stable")
    labels = sparse.labels[order]
    starts = np.concatenate(([0], np.flatnonzero(np.diff(labels)) + 1))
    counts = np.diff(np.concatenate((starts, [labels.size])))
    coords = np.unravel_index(sparse.idx.astype(np.int64)[order], sparse.shape)
    mins = [np.minimum.reduceat(c, starts) for c in coords]
    maxs = [np.maximum.reduceat(c, starts) + 1 for c in coords]
    means = [np.add.reduceat(c.astype(np.float64), starts) / counts for c in coords]
    return [
        LabelProps(
            int(labels[s]),
            int(counts[k]),
            tuple(float(m[k]) for m in means),
            tuple(int(m[k]) for m in mins) + tuple(int(m[k]) for m in maxs),
        )
        for k, s in enumerate(starts)
        if labels[s] != 0
    ]


def present_labels(labels: np.ndarray) -> np.ndarray:
    """The distinct non-zero values of ``labels``, ascending (a count per value for 8/16-bit labels, no sort)."""
    labels = np.asarray(labels)
    if labels.dtype.kind == "u" and labels.dtype.itemsize <= 2:
        return np.flatnonzero(np.bincount(labels, minlength=1)[1:]).astype(labels.dtype) + 1
    values = np.unique(labels)
    return values[values != 0]


class SparsePlanes:
    """``lut[mask]`` for a ``SparseLabels`` mask, produced a block of planes at a time for a TIFF writer.

    ``write_tiff`` writes it, a block at a time; a writer that retries with another codec
    simply writes it again.
    """

    def __init__(self, sparse: SparseLabels, lut: np.ndarray | None = None, dtype=None) -> None:
        self.sparse = sparse
        self.lut = lut
        self.dtype = np.dtype(dtype if dtype is not None else (sparse.dtype if lut is None else lut.dtype))
        self.shape = tuple(sparse.shape)
        depth, plane = (self.shape[0], self.shape[1] * self.shape[2]) if len(self.shape) == 3 else (1, 0)
        # The plane starts in idx's own dtype (idx is int32 only when every voxel index, and so every
        # start, fits): int64 starts made searchsorted copy the whole foreground index to int64.
        starts = (np.arange(depth + 1, dtype=np.int64) * plane).astype(sparse.idx.dtype)
        self._bounds = np.searchsorted(sparse.idx, starts) if plane else None

    def max(self) -> int:
        if not self.sparse.labels.size:
            return 0
        values = self.sparse.labels if self.lut is None else self.lut[self.sparse.labels]
        return int(values.max())

    def labels(self) -> np.ndarray:
        """The non-zero values the volume holds, ascending."""
        present = present_labels(self.sparse.labels)
        values = present if self.lut is None else present_labels(self.lut[present])
        return values.astype(self.dtype, copy=False)

    def dense(self) -> np.ndarray:
        """The whole volume (for a writer that cannot take planes, e.g. a single-plane mask)."""
        out = self.sparse.dense(self.lut)
        return out.astype(self.dtype, copy=False)

    def block(self, first: int, last: int) -> np.ndarray:
        """Planes ``first:last`` of the (3-D) volume."""
        rows, cols = self.shape[1:]
        out = np.zeros((last - first) * rows * cols, dtype=self.dtype)
        a, b = int(self._bounds[first]), int(self._bounds[last])
        if a < b:
            labels = self.sparse.labels[a:b]
            out[self.sparse.idx[a:b].astype(np.int64) - first * rows * cols] = (
                labels if self.lut is None else self.lut[labels]
            )
        return out.reshape(last - first, rows, cols)


class RelabelledStack:
    """``lut_fn(stack)`` cast to ``dtype``, decoded a block of planes at a time, for ``write_tiff``."""

    def __init__(self, stack, lut_fn, dtype) -> None:
        self.stack, self.lut_fn = stack, lut_fn
        self.shape, self.dtype = tuple(stack.shape), np.dtype(dtype)

    def block(self, first: int, last: int) -> np.ndarray:
        block = np.zeros((last - first, *self.shape[1:]), dtype=self.stack.dtype)
        file_utils.decode_planes(self.stack, first, last, block)
        return np.asarray(self.lut_fn(block)).astype(self.dtype, copy=False)


class RowRelabelledStack(RelabelledStack):
    """A ``RelabelledStack`` that also gives rows of a plane, so ``write_tiff`` never holds a plane larger than its block."""

    def rows(self, z: int, y0: int, y1: int) -> np.ndarray:
        block = file_utils.decode_rows(self.stack, z, z + 1, y0, y1)[0]
        return np.asarray(self.lut_fn(block)).astype(self.dtype, copy=False)


@functools.cache
def _compression_tag(compression):
    """The TIFF compression tag tifffile writes for ``compression`` (a name, an alias or a tag)."""
    import io

    buf = io.BytesIO()
    tifffile.imwrite(buf, np.zeros((2, 2), np.uint8), compression=compression)
    buf.seek(0)
    with tifffile.TiffFile(buf) as tf:
        return tf.pages[0].compression


def write_tiff(target, source, compression=None, compressionargs=None, workers: int | None = None, **kwargs) -> None:
    """``tifffile.imwrite(target, <source's volume>, compression=..., ...)``, byte for byte, a block at a time.

    ``source`` has ``shape``, ``dtype`` and ``block(first, last)``. A compressed stack of plain
    planes goes to tifffile as its strips, compressed on the stream threads with the codec and
    rows-per-strip tifffile itself uses (its per-plane path compressed on the writing thread
    and cost 0.84 s a lattice mask against 0.36 s for the whole array); anything else goes as
    planes, or whole when it is not 3-D.
    """
    shape, dtype = tuple(source.shape), np.dtype(source.dtype)
    # tifffile switches to BigTIFF by itself only for uncompressed data, so a compressed file past 4 GiB
    # would fail part-way. Popped, not left in kwargs: the strip and row paths below are taken only without them.
    bigtiff = kwargs.pop("bigtiff", None)
    if bigtiff is None and needs_bigtiff(int(np.prod(shape, dtype=np.int64)) * dtype.itemsize):
        bigtiff = True
    args = {} if compressionargs is None else dict(compressionargs)
    workers = file_utils.STREAM_WORKERS if workers is None else workers
    if len(shape) == 3:
        per = max(1, file_utils.STREAM_GROUP_BYTES // max(1, shape[1] * shape[2] * dtype.itemsize))
        ranges = [(z, min(z + per, shape[0])) for z in range(0, shape[0], per)]
    if len(shape) != 3 or shape[-1] <= 4:
        # Not a stack of plain planes to tifffile (a trailing axis of 3 or 4 reads as colour samples):
        # small enough to write whole, which is exactly the file the dense array gives.
        whole = source.dense() if len(shape) != 3 else np.concatenate([source.block(*r) for r in ranges])
        tifffile.imwrite(
            target, whole, compression=compression, compressionargs=args or None, bigtiff=bigtiff, **kwargs
        )
        return
    row_bytes = shape[2] * dtype.itemsize
    if compression and not kwargs and dtype.kind in "ui":
        data = _compressed_strips(source, _compression_tag(compression), args, ranges, workers)
    elif (
        not compression
        and not kwargs
        and hasattr(source, "rows")
        and shape[1] * row_bytes > file_utils.STREAM_GROUP_BYTES
    ):
        # Uncompressed planes larger than a stream block (an out-of-core frame's): tifffile writes the
        # pixels contiguously and checks only the total bytes, so groups of rows give the same file.
        group = max(1, file_utils.STREAM_GROUP_BYTES // row_bytes)
        items = [(z, g, min(g + group, shape[1])) for z in range(shape[0]) for g in range(0, shape[1], group)]
        data = file_utils.ordered_map(lambda item: source.rows(*item), items, workers)
    else:
        data = (
            plane for block in file_utils.ordered_map(lambda r: source.block(*r), ranges, workers) for plane in block
        )
    tifffile.imwrite(
        target,
        data,
        shape=shape,
        dtype=dtype,
        compression=compression,
        compressionargs=args or None,
        bigtiff=bigtiff,
        **kwargs,
    )


def _compressed_strips(source, tag, args: dict, ranges, workers: int):
    compressor = tifffile.TIFF.COMPRESSORS[tag]
    rows = source.shape[1]
    per_strip = max(1, min(262144 // (source.shape[2] * np.dtype(source.dtype).itemsize), rows))
    starts = range(0, rows, per_strip)
    empty: dict = {}

    def encode(r):
        out = []
        for plane in source.block(*r):
            if not plane.any():
                if not empty:
                    empty.update({s: compressor(plane[s : s + per_strip], **args) for s in starts})
                out.extend(empty[s] for s in starts)
                continue
            out.extend(compressor(plane[s : s + per_strip], **args) for s in starts)
        return out

    row_bytes = source.shape[2] * np.dtype(source.dtype).itemsize
    if hasattr(source, "rows") and rows * row_bytes > file_utils.STREAM_GROUP_BYTES:
        # A plane larger than a stream block (an out-of-core frame's): encoded a group of whole strips at a time,
        # the same strips in the same order, so a writer holds a few groups of rows, never a plane.
        group = max(per_strip, file_utils.STREAM_GROUP_BYTES // row_bytes // per_strip * per_strip)
        items = [(z, g, min(g + group, rows)) for z in range(source.shape[0]) for g in range(0, rows, group)]

        def encode_rows(item):
            z, g0, g1 = item
            block = source.rows(z, g0, g1)
            out = []
            for s in range(g0, g1, per_strip):
                strip = block[s - g0 : s - g0 + per_strip]
                if strip.any():
                    out.append(compressor(strip, **args))
                else:
                    if s not in empty:
                        empty[s] = compressor(np.zeros_like(strip), **args)
                    out.append(empty[s])
            return out

        for strips in file_utils.ordered_map(encode_rows, items, workers):
            yield from strips
        return
    for strips in file_utils.ordered_map(encode, ranges, workers):
        yield from strips
