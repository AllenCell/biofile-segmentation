"""Verbatim reference copy of the Liberali fine-tuning scripts' mask logic, for equivalence tests.

Copied (only ruff-formatted) from Project_Liberali_Organoid/analysis/finetune_crop_review_napari.py (mask
operations), clean_finetune_masks.py (``clean``, ``split_nuclei``) and
make_finetune_candidates.py (``clusters``), minus their napari/file I/O, so
tests/test_training/test_crop_ops.py can assert the ported bfs2.training.crop_ops gives
identical output at the Liberali voxel size. Do not edit: it is the behaviour being preserved.
"""
# ruff: noqa
# mypy: ignore-errors

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

SCALE = (2.0, 0.26, 0.26)  # z, y, x um
STEPS = tuple(round(0.30 + 0.05 * i, 2) for i in range(11))  # 30, 35, ... 80% of the nucleus's p90 signal
_yy, _xx = np.mgrid[-2:3, -2:3]
DISK2 = _yy**2 + _xx**2 <= 4  # radius-2 in-plane disk: smooths an outline
DISK1 = ndi.generate_binary_structure(2, 1)  # one voxel of in-plane growth per Shift-F press
GROW_CLOSE_RADIUS = 3
TRIM_SIGMA = 2.0  # in-plane smoothing the trim line follows (measured: a normal nucleus keeps a median 98% at 30%)
_gy, _gx = np.mgrid[-GROW_CLOSE_RADIUS : GROW_CLOSE_RADIUS + 1, -GROW_CLOSE_RADIUS : GROW_CLOSE_RADIUS + 1]
GROW_CLOSE_DISK = _gy**2 + _gx**2 <= GROW_CLOSE_RADIUS**2  # fills a notch in the outline as it grows
MIN_SUSPECT_VOXELS = 500  # smaller objects are slivers cut by the crop edge
LEAK_SUSPECT = 0.15  # a nucleus the 30% trim shrinks by more than this is listed as a suspect
AUTOSAVE_MS = 20_000
SPLIT_MIN_SEP_UM = 2.5  # the two seeds of an automatic split are at least this far apart
SPLIT_SIGMA = (0.5, 1.5, 1.5)  # z, y, x voxels: smoothing before finding peaks and the saddle
NEW_FRAC = 0.35  # a new nucleus takes voxels above 35% of the way from background to its local peak (measured best)
NEW_MAX_RADIUS_UM = 8.0  # ... within this distance of the click


# ---------- mask operations ----------
def _signal(img: np.ndarray, background: np.ndarray) -> np.ndarray:
    bg = float(np.median(img[background])) if background.any() else 0.0
    return ndi.gaussian_filter(img.astype(np.float32), sigma=(0, 1.0, 1.0)) - bg


def _smooth(mask: np.ndarray) -> np.ndarray:
    return np.stack([ndi.binary_fill_holes(ndi.binary_opening(ndi.binary_closing(z, DISK2), DISK2)) for z in mask])


def _main_piece(mask: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """The connected piece of `mask` that overlaps `seed` most (the largest if none does)."""
    pieces, n = ndi.label(mask)
    if n <= 1:
        return mask
    overlap = ndi.sum(seed, pieces, range(1, n + 1))
    if overlap.max() == 0:
        overlap = ndi.sum(mask, pieces, range(1, n + 1))
    return pieces == 1 + int(np.argmax(overlap))


def trim_mask(img: np.ndarray, obj: np.ndarray, background: np.ndarray, frac: float = STEPS[0]) -> np.ndarray:
    """`obj` cut back to its bright core along a smooth line, staying inside `obj`.

    The cut follows the brightness falloff of a strongly smoothed image (in-plane sigma TRIM_SIGMA), not local dips:
    voxels above `frac` of the nucleus's p90 smoothed signal are kept. Then each plane is closed with a radius-3 disk
    INSIDE `obj`, so a dip narrower than ~6 voxels (a notch Shift-F filled) is not cut back in; broad haze still goes.
    Finally a radius-2 opening, hole fill and the main connected piece.
    """
    bg = float(np.median(img[background])) if background.any() else 0.0
    sig = ndi.gaussian_filter(img.astype(np.float32), sigma=(0, TRIM_SIGMA, TRIM_SIGMA)) - bg
    keep = obj & (sig >= frac * np.percentile(sig[obj], 90))
    pad = GROW_CLOSE_RADIUS + 1
    planes = []
    for z, o in zip(keep, obj, strict=True):
        closed = ndi.binary_closing(np.pad(z, pad), GROW_CLOSE_DISK)[pad:-pad, pad:-pad] & o
        planes.append(ndi.binary_fill_holes(ndi.binary_opening(closed, DISK2)))
    return _main_piece(np.stack(planes) & obj, obj)


def grow_mask(obj: np.ndarray, free: np.ndarray) -> np.ndarray:
    """`obj` grown by one voxel all round in every plane, into `free` voxels only (empty, never another nucleus's),
    then closed with a radius-3 disk and hole-filled so a notch in the outline fills in (measured: a ~3-voxel-deep
    notch refills in one press 76/116 times, radius 2 managed 37). No limit: press again to grow more."""
    allowed = obj | free
    grown = np.stack([ndi.binary_dilation(z, DISK1) for z in obj]) & allowed
    pad = GROW_CLOSE_RADIUS + 1
    closed = [
        ndi.binary_fill_holes(ndi.binary_closing(np.pad(z, pad), GROW_CLOSE_DISK)[pad:-pad, pad:-pad]) for z in grown
    ]
    return (np.stack(closed) & allowed) | obj


def shrink_mask(obj: np.ndarray) -> np.ndarray:
    """`obj` eroded by one voxel all round in every plane, holes filled, keeping the main body (the connected piece
    holding most of it); a plane that erodes away is dropped."""
    eroded = np.stack([ndi.binary_fill_holes(ndi.binary_erosion(z, DISK1)) for z in obj])
    return _main_piece(eroded, obj) if eroded.any() else eroded


def split_mask(img: np.ndarray, obj: np.ndarray, seeds: np.ndarray | None = None) -> tuple[np.ndarray, float] | None:
    """Split `obj` in two along the intensity saddle: a 3-D watershed of the smoothed image from two seeds.

    Seeds are `seeds` (an (n, 3) array of z, y, x voxel positions inside `obj`, the first two used) when given, else
    the two best peaks of (distance to the mask's edge x smoothed brightness) inside `obj` at least SPLIT_MIN_SEP_UM apart (physical distance, with the
    real z spacing). Returns (the second part's voxels, saddle depth) or None when no second seed is found. Saddle
    depth = 1 - (brightest voxel on the cut) / (dimmer seed's brightness): near 0 means no real dip between them."""
    sm = ndi.gaussian_filter(img.astype(np.float32), SPLIT_SIGMA)
    if seeds is None or len(seeds) < 2:
        # seed score = distance to the mask's edge x brightness: finds the two bodies either side of a neck and
        # prefers bright ones (measured on 209 joined touching pairs: 160 split right, 111 with brightness alone)
        dist = ndi.distance_transform_edt(obj, sampling=SCALE)
        norm = (sm - sm[obj].min()) / (np.ptp(sm[obj]) + 1e-6)
        score = dist * (0.5 + norm)
        peaks = peak_local_max(np.where(obj, score, 0), min_distance=2, labels=obj.astype(np.int32), num_peaks=80)
        if len(peaks) < 2:
            return None
        peaks = peaks[np.argsort(-score[tuple(peaks.T)])]
        first = peaks[0]
        far = [q for q in peaks[1:] if np.linalg.norm((q - first) * np.asarray(SCALE)) >= SPLIT_MIN_SEP_UM]
        if not far:
            return None
        seeds = np.array([first, far[0]])
    markers = np.zeros(obj.shape, np.int32)
    for i, (z, y, x) in enumerate(np.asarray(seeds[:2]).round().astype(int), start=1):
        markers[z, y, x] = i
    parts = watershed(-sm, markers, mask=obj)
    second = parts == 2
    if not second.any() or second.sum() == obj.sum():
        return None
    cut = (ndi.binary_dilation(second) & (parts == 1)) | (ndi.binary_dilation(parts == 1) & second)
    dimmer = min(sm[tuple(np.asarray(seeds[:2]).round().astype(int).T)])
    depth = float(1 - sm[cut].max() / dimmer) if cut.any() and dimmer > 0 else 0.0
    return second, depth


def grow_z_mask(obj: np.ndarray, free: np.ndarray, plane: int) -> np.ndarray:
    """`obj` extended into z-plane `plane` (empty voxels only): the footprint of the nucleus's nearest plane, shrunk by
    one voxel so the nucleus tapers. When `plane` already holds the nucleus, both ends grow by one plane instead."""
    zs = np.nonzero(obj.any(axis=(1, 2)))[0]
    targets = [plane] if not obj[plane].any() else [zs.min() - 1, zs.max() + 1]
    out = obj.copy()
    for t in targets:
        if not 0 <= t < obj.shape[0]:
            continue
        src = zs[np.argmin(np.abs(zs - t))]
        foot = ndi.binary_erosion(obj[src], DISK1)
        if not foot.any():
            foot = obj[src]
        out[t] |= ndi.binary_fill_holes(foot) & free[t]
    return out


def new_mask(img: np.ndarray, free: np.ndarray, seed: tuple[int, int, int]) -> np.ndarray:
    """A nucleus grown from `seed` (z, y, x): the empty voxels connected to it whose smoothed brightness is above
    NEW_FRAC of the way from the background to the brightest voxel near the seed, within NEW_MAX_RADIUS_UM, smoothed."""
    sm = ndi.gaussian_filter(img.astype(np.float32), SPLIT_SIGMA)
    bg = float(np.median(sm[free]))
    z, y, x = seed
    near = sm[max(z - 1, 0) : z + 2, max(y - 3, 0) : y + 4, max(x - 3, 0) : x + 4]
    thr = bg + NEW_FRAC * (float(near.max()) - bg)
    zz, yy, xx = np.indices(img.shape, sparse=True)
    ball = ((zz - z) * SCALE[0]) ** 2 + ((yy - y) * SCALE[1]) ** 2 + ((xx - x) * SCALE[2]) ** 2 <= NEW_MAX_RADIUS_UM**2
    region = (sm >= thr) & free & ball
    if not region[seed]:
        return np.zeros_like(free)
    pieces, _ = ndi.label(region)
    obj = pieces == pieces[seed]
    return _main_piece(_smooth(obj) & free, obj)


def leak_suspects(img: np.ndarray, lab: np.ndarray) -> list[int]:
    out = []
    for k in np.unique(lab[lab > 0]):
        obj = lab == k
        if obj.sum() >= MIN_SUSPECT_VOXELS and 1 - trim_mask(img, obj, lab == 0).sum() / obj.sum() > LEAK_SUSPECT:
            out.append(int(k))
    return out


# ---- clean_finetune_masks.py ----
DISK1 = ndi.generate_binary_structure(2, 1)  # 4-connected cross: connectivity and borders
SPUR_RADIUS = 2  # in-plane opening radius: a run of mask up to 2*SPUR_RADIUS voxels wide is a spur candidate
_yy, _xx = np.mgrid[-SPUR_RADIUS : SPUR_RADIUS + 1, -SPUR_RADIUS : SPUR_RADIUS + 1]
SPUR_DISK = _yy**2 + _xx**2 <= SPUR_RADIUS**2
MIN_PLANE_VOXELS = 20  # planes where a mask is smaller than this are left alone (a nucleus's tip)
FIT_FRAC = 0.5  # a spur moves to its neighbour only if at least this much of it survives the neighbour's opening
STRAY_FRAC = 0.10
MAX_PASSES = 4  # measured on the 48 crops (radius 2): 13567, 812, 177, 170, then 0 voxels changed per pass  # a detached 3-D piece under this fraction of its nucleus's largest piece is removed


def _most_contact(region: np.ndarray, labels: np.ndarray, exclude: int, structure: np.ndarray) -> int:
    """The label (other than `exclude` and background) sharing the most border with `region`, or 0 for none."""
    ring = ndi.binary_dilation(region, structure=structure) & ~region
    touching = labels[ring]
    touching = touching[(touching > 0) & (touching != exclude)]
    if not touching.size:
        return 0
    values, counts = np.unique(touching, return_counts=True)
    return int(values[np.argmax(counts)])


def clean(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(cleaned mask, moved voxels labelled by the nucleus they came FROM).

    A spur is given to the neighbour it runs along: in its plane, the nucleus it shares the most border with. Every
    plane's spurs are found on the original mask and moved together, so one move cannot create the next.
    """
    out = mask.copy()
    moved = np.zeros_like(mask)
    for z in range(mask.shape[0]):
        plane = mask[z]
        moves: list[tuple[np.ndarray, int, int]] = []
        for k in np.unique(plane[plane > 0]):
            obj = plane == k
            if obj.sum() < MIN_PLANE_VOXELS:
                continue
            thin = obj & ~ndi.binary_opening(obj, structure=SPUR_DISK)
            if not thin.any():
                continue
            pieces, n = ndi.label(thin, structure=DISK1)
            for i in range(1, n + 1):
                piece = pieces == i
                owner = _most_contact(piece, plane, int(k), DISK1)
                if not owner:
                    continue
                # it belongs to the neighbour only if it fits the neighbour's shape (is not thin there either);
                # otherwise it is an interface sliver neither nucleus owns, and becomes background
                fits = ndi.binary_opening((plane == owner) | piece, structure=SPUR_DISK) & piece
                moves.append(
                    (
                        piece,
                        int(k),
                        owner if fits.sum() >= FIT_FRAC * piece.sum() else 0,
                    )
                )
        for piece, k, owner in moves:
            out[z][piece] = owner
            moved[z][piece] = k
    # stray detached bits (often what is left once a spur is cut): to the neighbour they touch most, else background
    cube = ndi.generate_binary_structure(3, 1)
    for k in np.unique(out[out > 0]):
        pieces, n = ndi.label(out == k)
        if n > 1:
            sizes = ndi.sum(out == k, pieces, range(1, n + 1))
            for i, size in enumerate(sizes, start=1):
                if size < STRAY_FRAC * sizes.max():
                    stray = pieces == i
                    out[stray] = _most_contact(stray, out, int(k), cube)
                    moved[stray] = k
    return out, moved


def split_nuclei(mask: np.ndarray) -> list[int]:
    """Labels still in more than one 3-D piece: a nucleus split into parts, or two nuclei sharing a label."""
    return [int(k) for k in np.unique(mask[mask > 0]) if ndi.label(mask == k)[1] > 1]


# ---- make_finetune_candidates.py ----
def clusters(ids: np.ndarray, cents: np.ndarray, limit: int) -> list[np.ndarray]:
    """Split nuclei into spatial groups of at most `limit` by halving along the widest axis."""
    if len(ids) <= limit:
        return [ids]
    axis = int(np.argmax(np.ptp(cents[:, 1:], axis=0))) + 1  # split in y or x only
    order = np.argsort(cents[:, axis])
    half = len(ids) // 2
    return clusters(ids[order[:half]], cents[order[:half]], limit) + clusters(
        ids[order[half:]], cents[order[half:]], limit
    )
