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
