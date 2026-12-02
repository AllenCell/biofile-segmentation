"""Give back voxels that Cellpose's 3-D flows carried from one nucleus into a neighbour, one z-plane at a time.

A flow bleed shows up as a small 2-D piece of nucleus L, in a plane where L itself barely is, stuck to the side of a
neighbour N. Every 4-connected piece of every label in its own plane is given to the neighbour it touches most when
more than ``CONTACT_FRAC`` of its outline touches that neighbour, and either

* it is at most ``AREA_FRAC`` of L's largest plane (the size rule), or
* it is a concave crescent pressed into N's piece (the notch rule): smaller than ``NOTCH_MAX_VS_N`` of N's touching
  piece, solidity under ``NOTCH_MAX_SOLIDITY``, and N's piece gains more than ``NOTCH_MIN_GAIN`` solidity with it
  back. An interphase nucleus is convex; a mitotic one is not, so only the RECEIVING piece is asked to be convex.

Thresholds were fitted on 1878 touching plane-pieces of the Liberali organoid series, labelled from 18 hand-edited
frames (the edit gave 363 to the neighbour). The size rule catches 333 of them, moving 8715 voxels to the edited
nucleus and 1598 away from it (leave-one-frame-out with refitted thresholds: +8681 / -4133). The notch rule fires
on 1 of those pieces and on 77 in 58 of 600 frames, the ones a random sample showed were crescents.

``fix_plane_disconnected_fragments`` cannot see these pieces: it only moves a piece that is NOT its label's largest
piece in that plane, and a bleed is usually the only piece of its label there. A 3-D intensity watershed between
touching nuclei was tried first and made 111 of 264 edited nuclei worse: with 2 um planes, flooding along z carries
an overhang further into the neighbour instead of back.

Decisions are made on the input and applied together, so the result does not depend on visiting order, and only
voxels that already belong to a nucleus change label. Planes are independent apart from each label's largest-plane
area, so the volume is processed in chunks of planes to bound memory on lattice-sized stacks.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

CONTACT_FRAC = 0.38
AREA_FRAC = 0.21
NOTCH_MAX_VS_N = 0.5
NOTCH_MAX_SOLIDITY = 0.85
NOTCH_MIN_GAIN = 0.05
#: Voxels per chunk of planes: a 970 x 1014 lattice plane gives ~65 planes per chunk.
CHUNK_VOXELS = 64_000_000

# In-plane 4-neighbour shifts as (axis, step) on a (Z, Y, X) chunk.
_SHIFTS = ((1, 1), (1, -1), (2, 1), (2, -1))


@dataclass
class PlaneBleedAudit:
    pieces_moved: int = 0
    by_size_rule: int = 0
    by_notch_rule: int = 0
    voxels_moved: int = 0

    def as_dict(self) -> dict[str, int]:
        return dict(vars(self))


def fix_plane_bleed(
    masks: np.ndarray, use_gpu: bool = True, only_labels: list[int] | None = None
) -> tuple[np.ndarray, PlaneBleedAudit]:
    """Return ``masks`` with flow-bleed pieces given to the neighbour they belong to, plus what moved.

    ``only_labels`` restricts the moves to pieces OF those labels or given TO them, e.g. the pieces a merge split
    just made, so the rest of the frame is left exactly as it was.
    """
    audit = PlaneBleedAudit()
    if masks is None or masks.ndim != 3 or masks.shape[0] < 2 or not masks.any():
        return masks, audit
    xp, on_gpu = _resolve_backend(use_gpu)
    try:
        out = _fix(masks, xp, audit, only_labels)
    except Exception as exc:  # pragma: no cover - GPU runtime fallback
        if not on_gpu:
            raise
        logger.warning(f"GPU plane-bleed fix failed ({exc}); running it on the CPU")
        audit = PlaneBleedAudit()
        out = _fix(masks, np, audit, only_labels)
    logger.info(
        f"Plane-bleed fix: {audit.pieces_moved} plane pieces ({audit.voxels_moved} voxels) given to the neighbour "
        f"they belong to (size rule {audit.by_size_rule}, notch rule {audit.by_notch_rule})"
    )
    return out, audit


def _resolve_backend(use_gpu: bool) -> tuple[Any, bool]:
    from bfs2.utils.xp import HAS_CUPY, get_array_module

    if use_gpu and HAS_CUPY:
        return get_array_module("gpu"), True
    return np, False


def _to_host(arr: Any) -> np.ndarray:
    return arr if isinstance(arr, np.ndarray) else arr.get()


def _fix(masks: np.ndarray, xp: Any, audit: PlaneBleedAudit, only_labels: list[int] | None) -> np.ndarray:
    n_labels = int(masks.max()) + 1
    plane = masks.shape[1] * masks.shape[2]
    step = max(1, CHUNK_VOXELS // plane)
    # Each label's largest plane, over the WHOLE volume: the only quantity that crosses chunks.
    max_area = xp.zeros(n_labels, dtype=xp.int64)
    for z0 in range(0, masks.shape[0], step):
        chunk = xp.asarray(masks[z0 : z0 + step]).astype(xp.int64)
        for z in range(chunk.shape[0]):
            max_area = xp.maximum(max_area, xp.bincount(chunk[z].ravel(), minlength=n_labels))
    out = masks.copy()
    for z0 in range(0, masks.shape[0], step):
        out[z0 : z0 + step] = _fix_chunk(masks[z0 : z0 + step], xp, max_area, n_labels, audit, only_labels)
    return out


def _plane_pieces(lab: Any, xp: Any) -> Any:
    """An id per voxel, equal for voxels in the same 4-connected same-label piece of one plane; -1 off the masks."""
    if xp is np:
        from skimage.measure import label

        ids = np.full(lab.shape, -1, dtype=np.int64)
        offset = 0
        for z in range(lab.shape[0]):
            pieces = np.asarray(label(lab[z], connectivity=1, background=0), dtype=np.int64)
            fg = pieces > 0
            ids[z][fg] = pieces[fg] + offset
            offset += int(pieces.max())
        return ids
    # GPU: min-label propagation along same-label in-plane edges, with pointer jumping, until stable.
    n = lab.size
    fg = lab > 0
    rep = xp.where(fg, xp.arange(n, dtype=xp.int64).reshape(lab.shape), n)
    same = []
    for axis in (1, 2):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        same.append((tuple(lo), tuple(hi), (lab[tuple(lo)] == lab[tuple(hi)]) & fg[tuple(lo)]))
    while True:
        new = rep.copy()
        for first, second, eq in same:
            new[first] = xp.where(eq, xp.minimum(new[first], rep[second]), new[first])
            new[second] = xp.where(eq, xp.minimum(new[second], rep[first]), new[second])
        flat = xp.concatenate([new.ravel(), xp.asarray([n], dtype=xp.int64)])
        new = flat[new]
        if bool((new == rep).all()):
            return xp.where(fg, rep, -1)
        rep = new


def _fix_chunk(
    masks: np.ndarray, xp: Any, max_area: Any, n_labels: int, audit: PlaneBleedAudit, only_labels: list[int] | None
) -> np.ndarray:
    lab = xp.asarray(masks).astype(xp.int64)
    fg = lab >= 1
    if not bool(fg.any()):
        return masks
    raw = _plane_pieces(lab, xp)
    uniq, inv = xp.unique(raw[fg], return_inverse=True)
    inv = inv.ravel()
    n_pieces = int(uniq.size)
    piece = xp.full(lab.shape, -1, dtype=xp.int64)
    piece[fg] = inv
    p_label = xp.zeros(n_pieces, dtype=xp.int64)
    p_label[inv] = lab[fg]
    zz = xp.broadcast_to(xp.arange(lab.shape[0], dtype=xp.int64)[:, None, None], lab.shape)
    p_z = xp.zeros(n_pieces, dtype=xp.int64)
    p_z[inv] = zz[fg]
    area = xp.bincount(inv, minlength=n_pieces)

    # Outline pixels: a pixel outside a piece but 4-adjacent to it, counted once per piece however many edges it
    # shares (as a binary dilation's ring is), then each pixel's label.
    n = lab.size
    flat_idx = xp.arange(n, dtype=xp.int64).reshape(lab.shape)
    keys = []
    for axis, d in _SHIFTS:
        src = [slice(None)] * 3
        dst = [slice(None)] * 3
        src[axis], dst[axis] = (slice(None, -1), slice(1, None)) if d == 1 else (slice(1, None), slice(None, -1))
        src_t, dst_t = tuple(src), tuple(dst)
        hit = (piece[src_t] >= 0) & (lab[dst_t] != lab[src_t])
        keys.append(piece[src_t][hit] * n + flat_idx[dst_t][hit])
    ring_keys = xp.unique(xp.concatenate(keys))
    ring_piece = ring_keys // n
    ring_pix = ring_keys % n
    ring_label = lab.ravel()[ring_pix]
    ring_size = xp.bincount(ring_piece, minlength=n_pieces)

    # The neighbour each piece touches most (ties to the smaller label, as argmax over a bincount does).
    touch = ring_label > 0
    pair = ring_piece[touch] * n_labels + ring_label[touch]
    pair_u, pair_n = xp.unique(pair, return_counts=True)
    pp, pl = pair_u // n_labels, pair_u % n_labels
    order = xp.lexsort(xp.stack([pl, -pair_n, pp]))
    pp, pl, pc = pp[order], pl[order], pair_n[order]
    first = xp.ones(pp.size, dtype=bool)
    first[1:] = pp[1:] != pp[:-1]
    best_label = xp.zeros(n_pieces, dtype=xp.int64)
    best_count = xp.zeros(n_pieces, dtype=xp.int64)
    best_label[pp[first]] = pl[first]
    best_count[pp[first]] = pc[first]

    contact = (best_label > 0) & (best_count > CONTACT_FRAC * ring_size)
    if only_labels is not None:
        only = xp.asarray(np.asarray(only_labels, dtype=np.int64))
        contact &= xp.isin(p_label, only) | xp.isin(best_label, only)
    size_rule = contact & (area <= AREA_FRAC * max_area[p_label])
    move = _to_host(size_rule).copy()
    notch_ids = np.flatnonzero(_to_host(contact & ~size_rule))
    if notch_ids.size:
        notch = _notch_rule(
            notch_ids,
            _to_host(piece),
            _to_host(p_z),
            _to_host(best_label),
            _to_host(ring_piece),
            _to_host(ring_pix),
            _to_host(ring_label),
        )
        move[notch_ids[notch]] = True
        audit.by_notch_rule += int(notch.sum())
    audit.by_size_rule += int(_to_host(size_rule).sum())
    if not move.any():
        return masks
    target = np.where(move, _to_host(best_label), 0)
    voxel_target = xp.asarray(target)[inv]
    new_fg = xp.where(voxel_target > 0, voxel_target, lab[fg])
    out = lab.copy()
    out[fg] = new_fg
    audit.pieces_moved += int(move.sum())
    audit.voxels_moved += int(_to_host(area)[move].sum())
    return _to_host(out).astype(masks.dtype, copy=False)


def _notch_rule(
    ids: np.ndarray,
    piece: np.ndarray,
    p_z: np.ndarray,
    best_label: np.ndarray,
    ring_piece: np.ndarray,
    ring_pix: np.ndarray,
    ring_label: np.ndarray,
) -> np.ndarray:
    """For each candidate, whether it is a concave crescent whose return makes the neighbour's piece convex."""
    from skimage.measure import regionprops

    def solidity(m: np.ndarray) -> float:
        return float(regionprops(m.astype(np.uint8))[0].solidity)

    flat = piece.ravel()
    order = np.argsort(ring_piece, kind="stable")
    starts = np.searchsorted(ring_piece[order], ids)
    ends = np.searchsorted(ring_piece[order], ids, side="right")
    keep = np.zeros(ids.size, dtype=bool)
    for k, (p, a, b) in enumerate(zip(ids, starts, ends, strict=True)):
        rows = order[a:b]
        n_label = best_label[p]
        n_pieces = np.unique(flat[ring_pix[rows][ring_label[rows] == n_label]])
        plane = piece[p_z[p]]
        mine = plane == p
        theirs = np.isin(plane, n_pieces)
        if mine.sum() >= NOTCH_MAX_VS_N * theirs.sum():
            continue
        yy, xx = np.nonzero(mine | theirs)
        box = (slice(yy.min(), yy.max() + 1), slice(xx.min(), xx.max() + 1))
        if solidity(mine[box]) >= NOTCH_MAX_SOLIDITY:
            continue
        keep[k] = solidity((mine | theirs)[box]) - solidity(theirs[box]) > NOTCH_MIN_GAIN
    return keep
