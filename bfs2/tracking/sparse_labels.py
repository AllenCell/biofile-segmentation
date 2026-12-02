"""A label volume held as its foreground voxels only.

The tracker keeps every frame of its sliding window until that frame is linked and written,
and a segmentation is mostly background: 6% of an AICS61 lattice frame, 0.001% of a
Fluo-N3DL-TRIF marker frame (22,625 of 1.79 G voxels, each frame 3.6 GB as uint16). Holding
the window as flat indices plus labels costs 6 bytes per foreground voxel instead of 2 per
voxel, and every quantity the tracker reads off a mask -- voxel counts, label-pair overlaps,
the tracked mask it writes -- comes out of it as the same integers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class SparseLabels:
    """``shape``, and the flat C-order index (ascending) and label of every non-zero voxel.

    ``idx`` is int32 when the volume has fewer than 2**31 voxels, else int64; ``labels`` keeps
    the dense volume's dtype. ``labels`` is in the order ``mask[mask > 0]`` returns.
    """

    shape: tuple[int, ...]
    idx: np.ndarray
    labels: np.ndarray

    @classmethod
    def from_dense(cls, mask: np.ndarray) -> SparseLabels:
        mask = np.asarray(mask)
        flat = mask.ravel()
        idx = np.flatnonzero(flat)
        return cls(tuple(mask.shape), index_dtype(mask.size, idx), flat[idx])

    @property
    def size(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64))

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def dtype(self) -> np.dtype:
        return self.labels.dtype

    @property
    def nbytes(self) -> int:
        return int(self.idx.nbytes + self.labels.nbytes)

    def max(self) -> int:
        """The largest label, 0 for an empty volume (what ``dense().max()`` returns)."""
        return int(self.labels.max()) if self.labels.size else 0

    def dense(self, lut: np.ndarray | None = None) -> np.ndarray:
        """The volume, or ``lut[volume]`` when a lookup table with ``lut[0] == 0`` is given.

        Built on ``np.zeros``, whose pages the kernel maps lazily: only the pages holding
        foreground are ever written, so a sparse volume stays small in memory while a TIFF
        writer reads it plane by plane.
        """
        values = self.labels if lut is None else lut[self.labels]
        out = np.zeros(self.size, dtype=values.dtype)
        out[self.idx] = values
        return out.reshape(self.shape)

    def areas(self) -> np.ndarray:
        """``np.bincount(dense().ravel())``: voxel count per label, the background's at index 0."""
        counts = np.bincount(self.labels, minlength=1)
        counts[0] = self.size - self.labels.size
        return counts


def copy_labels(mask: np.ndarray) -> np.ndarray:
    """``mask.copy()`` for a label volume, built on zeros so that only its foreground's pages are written.

    ``np.copy`` writes every page of the copy; a segmentation is mostly background, and a corrective
    pass that copies a frame before relabelling one object in it held a second whole frame for that.
    """
    out = np.zeros(mask.shape, dtype=mask.dtype)
    flat, dst = np.ravel(mask), out.reshape(-1)
    full = flat.size // COPY_CHUNK_VOXELS * COPY_CHUNK_VOXELS
    if full:
        chunks = flat[:full].reshape(-1, COPY_CHUNK_VOXELS)
        targets = dst[:full].reshape(-1, COPY_CHUNK_VOXELS)
        for k in np.flatnonzero(chunks.any(axis=1)):  # only chunks holding a label are written
            targets[k] = chunks[k]
    dst[full:] = flat[full:]
    return out


#: Voxels ``copy_labels`` copies at a time (a few pages): a chunk without a label is never written.
COPY_CHUNK_VOXELS = 1 << 14


#: The largest label id a mask may hold: uint32 holds more, but the GPU matcher counts overlaps in int32.
MAX_LABEL_ID = int(np.iinfo(np.int32).max)


def label_dtype_for(max_id: int) -> np.dtype:
    """The dtype a mask's labels are held in: uint16 while ``max_id`` fits, else uint32.

    Raises ValueError for an id above ``MAX_LABEL_ID``.
    """
    if max_id <= np.iinfo(np.uint16).max:
        return np.dtype(np.uint16)
    if max_id <= MAX_LABEL_ID:
        return np.dtype(np.uint32)
    raise ValueError(
        f"label id {max_id} is above {MAX_LABEL_ID}, the largest BFS can hold; relabel the masks with "
        f"compact ids (1..N per frame)"
    )


def as_mask_labels(labels: np.ndarray, source: object = "a mask") -> np.ndarray:
    """``labels`` (a mask, or its foreground) in ``label_dtype_for`` its largest id, every value unchanged.

    Every mask used to be cast to uint16, which wrapped an id above 65,535 onto another: 65,536
    became background and 65,537 merged into object 1. Raises ValueError for a value no label
    dtype holds -- negative, fractional, or above ``MAX_LABEL_ID`` -- naming ``source``.
    """
    labels = np.asarray(labels)
    if labels.dtype == np.uint16:
        return labels
    if not labels.size or labels.dtype == np.bool_ or labels.dtype == np.uint8:
        return labels.astype(np.uint16)
    if labels.dtype.kind not in "iu":
        if labels.dtype.kind != "f" or not np.all(np.isfinite(labels)) or np.any(labels != np.floor(labels)):
            raise ValueError(f"{source} holds labels of dtype {labels.dtype} that are not whole numbers")
    low, high = labels.min(), labels.max()
    if low < 0:
        raise ValueError(f"{source} holds a negative label ({low}); label ids must be 0 (background) or positive")
    return labels.astype(label_dtype_for(int(high)), copy=False)


def widened_for(mask: np.ndarray, max_id: int) -> np.ndarray:
    """``mask`` itself when its dtype holds label ``max_id``, else a copy in ``label_dtype_for(max_id)``.

    For a pass about to write new ids: numpy slice assignment casts silently, so writing an id
    the mask's dtype cannot hold would wrap it onto another label.
    """
    if max_id <= np.iinfo(mask.dtype).max:
        return mask
    return mask.astype(np.promote_types(mask.dtype, label_dtype_for(max_id)))


def index_dtype(size: int, idx):
    """``idx`` narrowed to int32 when a volume of ``size`` voxels allows it (numpy or cupy)."""
    return idx.astype(np.int32) if size < 2**31 else idx


def as_sparse(mask) -> SparseLabels:
    """``mask`` itself when already sparse, else its foreground."""
    return mask if isinstance(mask, SparseLabels) else SparseLabels.from_dense(mask)


def overlap_pairs(prev_idx, prev_labels, curr_idx, curr_labels, xp):
    """``(prev label, curr label)`` of every voxel foreground in both frames, in ``curr`` index order.

    The same multiset of pairs as ``(prev[m], curr[m])`` over ``m = (prev > 0) & (curr > 0)``
    of the dense volumes; ``xp`` is numpy or cupy, matching the arrays.
    """
    if not prev_idx.size or not curr_idx.size:
        return prev_labels[:0], curr_labels[:0]
    pos = xp.searchsorted(prev_idx, curr_idx)
    pos = xp.minimum(pos, prev_idx.size - 1)
    hit = prev_idx[pos] == curr_idx
    return prev_labels[pos[hit]], curr_labels[hit]


#: Foreground voxels a frame-pair step puts on the device at once. The whole foreground of two
#: frames went up together (int64 indices, labels, searchsorted positions, encoded pairs and their
#: sort: ~50-80 bytes a voxel), which is ~80 GB for the 1 G foreground voxels of a frame of a
#: million nuclei.
FOREGROUND_BLOCK_VOXELS = 1 << 25


def _blocks(n: int, block: int) -> list[tuple[int, int]]:
    return [(a, min(a + block, n)) for a in range(0, n, max(1, block))]


def blocked_label_counts(labels: np.ndarray, xp, upload=None, block: int = FOREGROUND_BLOCK_VOXELS):
    """``xp.bincount(labels.astype(int32), minlength=1)``, a block of ``labels`` on the device at a time.

    ``upload`` moves a host block to ``xp`` (default ``xp.asarray``). The counts are integers, so
    the sum of the blocks' counts is the whole array's.
    """
    upload = upload or xp.asarray
    size = (int(labels.max()) if labels.size else 0) + 1
    counts = xp.zeros(size, dtype=xp.int64)
    for a, b in _blocks(labels.size, block):
        counts += xp.bincount(upload(labels[a:b]).astype(xp.int32), minlength=size)
    return counts


def blocked_pair_counts(prev: SparseLabels, curr: SparseLabels, xp, upload=None, block: int = FOREGROUND_BLOCK_VOXELS):
    """``(prev label, curr label, shared voxels)`` of every pair of labels sharing a voxel, sorted by the pair.

    What ``unique(prev_label * base + curr_label, return_counts=True)`` over ``overlap_pairs`` of the
    whole frames gives (``base`` = curr's largest label + 1), with a block of ``curr``'s foreground
    and the part of ``prev``'s in the same index range on the device at a time: both indices are
    ascending, so a voxel's partner can only be in the matching block. A pair that spans blocks
    has its counts added; the counts are integers, so the totals are the same.
    """
    upload = upload or xp.asarray
    empty = xp.zeros(0, dtype=xp.int64)
    if not prev.idx.size or not curr.idx.size:
        return empty, empty, empty
    base = int(curr.max() + 1)
    keys, counts = [], []
    for a, b in _blocks(curr.idx.size, block):
        lo = int(np.searchsorted(prev.idx, curr.idx[a], side="left"))
        hi = int(np.searchsorted(prev.idx, curr.idx[b - 1], side="right"))
        if hi <= lo:
            continue
        pid, cid = overlap_pairs(
            upload(prev.idx[lo:hi]),
            upload(prev.labels[lo:hi]).astype(xp.int32),
            upload(curr.idx[a:b]),
            upload(curr.labels[a:b]).astype(xp.int32),
            xp,
        )
        if pid.size:
            k, c = xp.unique(pid.astype(xp.int64) * base + cid.astype(xp.int64), return_counts=True)
            keys.append(k)
            counts.append(c)
        del pid, cid
    if not keys:
        return empty, empty, empty
    if len(keys) == 1:
        k, c = keys[0], counts[0]
    else:
        k, inverse = xp.unique(xp.concatenate(keys), return_inverse=True)
        c = xp.zeros(k.size, dtype=xp.int64)
        if xp is np:
            np.add.at(c, inverse.ravel(), np.concatenate(counts))
        else:  # pragma: no cover - GPU only
            import cupyx

            cupyx.scatter_add(c, inverse.ravel(), xp.concatenate(counts).astype(xp.int64))
    return k // base, k % base, c


@dataclass(frozen=True, eq=False)
class RunLengthLabels:
    """A ``SparseLabels`` as runs of consecutive voxels with one label: ``(start index, length, label)``.

    A nucleus is a few rows of voxels per plane, so a frame of a million nuclei of ~900 voxels is
    ~0.9 G foreground voxels (12 bytes each with an int64 index) but only ~0.1 G runs. ``decode``
    gives back the same index and label arrays, dtypes included.
    """

    shape: tuple[int, ...]
    idx_dtype: np.dtype
    label_dtype: np.dtype
    starts: np.ndarray
    lengths: np.ndarray
    labels: np.ndarray

    @classmethod
    def encode(cls, sparse: SparseLabels) -> RunLengthLabels | None:
        """The runs of ``sparse``, or None when they would not be smaller than ``sparse`` itself."""
        idx, labels = sparse.idx, sparse.labels
        if not idx.size:
            return None
        breaks = np.flatnonzero((np.diff(idx.astype(np.int64)) != 1) | (labels[1:] != labels[:-1])) + 1
        first = np.concatenate([[0], breaks])
        lengths = np.diff(np.concatenate([first, [idx.size]]))
        lengths = lengths.astype(np.uint32 if lengths.max() < 2**32 else np.int64)
        run = cls(sparse.shape, idx.dtype, labels.dtype, idx[first].astype(np.int64), lengths, labels[first])
        return run if run.nbytes < sparse.nbytes else None

    @property
    def nbytes(self) -> int:
        return int(self.starts.nbytes + self.lengths.nbytes + self.labels.nbytes)

    def decode(self) -> SparseLabels:
        lengths = self.lengths.astype(np.int64)
        first = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        idx = np.repeat(self.starts - first, lengths)
        idx += np.arange(idx.size, dtype=np.int64)
        return SparseLabels(self.shape, idx.astype(self.idx_dtype, copy=False), np.repeat(self.labels, lengths))


#: Frames ``ResidentFrames`` keeps decoded; the tracker reads the two oldest of its window and adds the newest.
RESIDENT_PLAIN_FRAMES = 3
#: Smaller frames are always kept decoded: encoding them would save little and cost a pass each.
RESIDENT_ENCODE_MIN_BYTES = 256 * 2**20


class ResidentFrames(dict):
    """``timepoint -> SparseLabels`` for the tracker's window, with all but the ``RESIDENT_PLAIN_FRAMES``
    most recently used frames held as ``RunLengthLabels``.

    A window of 7 frames of a million nuclei is ~75 GB of foreground as ``SparseLabels`` (int64 index,
    uint32 label) while the tracker only reads its two oldest frames and adds a newest. Reading a frame
    decodes it, with the same arrays; ``get`` and ``[]`` always return ``SparseLabels``.
    """

    def __init__(self) -> None:
        super().__init__()
        self._last_used: dict[int, int] = {}
        self._clock = 0

    def __setitem__(self, timepoint, sparse) -> None:
        super().__setitem__(timepoint, sparse)
        self._touch(timepoint)

    def __getitem__(self, timepoint):
        frame = super().__getitem__(timepoint)
        if isinstance(frame, RunLengthLabels):
            frame = frame.decode()
            super().__setitem__(timepoint, frame)
        self._touch(timepoint)
        return frame

    def get(self, timepoint, default=None):
        return self[timepoint] if timepoint in self else default

    def pop(self, timepoint, *default):
        self._last_used.pop(timepoint, None)
        return super().pop(timepoint, *default)

    def clear(self) -> None:
        self._last_used.clear()
        super().clear()

    def _touch(self, timepoint) -> None:
        self._clock += 1
        self._last_used[timepoint] = self._clock
        plain = [t for t, v in self.items() if isinstance(v, SparseLabels)]
        for t in sorted(plain, key=self._last_used.__getitem__)[: max(0, len(plain) - RESIDENT_PLAIN_FRAMES)]:
            frame = super().__getitem__(t)
            if frame.nbytes >= RESIDENT_ENCODE_MIN_BYTES:
                run = RunLengthLabels.encode(frame)
                if run is not None:
                    super().__setitem__(t, run)
