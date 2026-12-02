"""Mask operations for curating Cellpose fine-tuning crops.

Every function here is pure (numpy in, numpy out) so the napari reviewer
(:mod:`bfs2.visualization.training_crop_review`) and the candidate cutter
(:mod:`bfs2.training.crop_candidates`) share one implementation that is testable
without Qt.

Masks are ``(z, y, x)`` volumes. ``voxel_size`` is ``(z, y, x)`` in micrometres and is
used wherever a distance is physical (split seed separation, the new-nucleus radius,
the split distance transform). The in-plane radii (grow, shrink, trim, spur cleaning)
are in voxels. Every calibration number below was measured on the Liberali mouse
intestinal organoid (voxel 2.0 x 0.26 x 0.26 um, denoised H2B nuclei).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

VoxelSize = tuple[float, float, float]

TRIM_STEPS = tuple(round(0.30 + 0.05 * i, 2) for i in range(11))  # 30, 35, ... 80% of the nucleus's p90 signal
_yy, _xx = np.mgrid[-2:3, -2:3]
DISK2 = _yy**2 + _xx**2 <= 4  # radius-2 in-plane disk: smooths an outline
DISK1 = ndi.generate_binary_structure(2, 1)  # one voxel of in-plane growth per grow
GROW_CLOSE_RADIUS = 3
TRIM_SIGMA = 2.0  # in-plane smoothing the trim line follows (measured: a normal nucleus keeps a median 98% at 30%)
_gy, _gx = np.mgrid[-GROW_CLOSE_RADIUS : GROW_CLOSE_RADIUS + 1, -GROW_CLOSE_RADIUS : GROW_CLOSE_RADIUS + 1]
GROW_CLOSE_DISK = _gy**2 + _gx**2 <= GROW_CLOSE_RADIUS**2  # fills a notch in the outline as it grows
MIN_SUSPECT_VOXELS = 500  # smaller objects are slivers cut by the crop edge
LEAK_SUSPECT = 0.15  # a nucleus the 30% trim shrinks by more than this is listed as a suspect
SPLIT_MIN_SEP_UM = 2.5  # the two seeds of an automatic split are at least this far apart
SPLIT_SIGMA = (0.5, 1.5, 1.5)  # z, y, x voxels: smoothing before finding peaks and the saddle
NEW_FRAC = 0.35  # a new nucleus takes voxels above 35% of the way from background to its local peak (measured best)
NEW_MAX_RADIUS_UM = 8.0  # ... within this distance of the click

SPUR_RADIUS = 2  # in-plane opening radius: a run of mask up to 2*SPUR_RADIUS voxels wide is a spur candidate
_sy, _sx = np.mgrid[-SPUR_RADIUS : SPUR_RADIUS + 1, -SPUR_RADIUS : SPUR_RADIUS + 1]
SPUR_DISK = _sy**2 + _sx**2 <= SPUR_RADIUS**2
MIN_PLANE_VOXELS = 20  # planes where a mask is smaller than this are left alone (a nucleus's tip)
FIT_FRAC = 0.5  # a spur moves to its neighbour only if at least this much of it survives the neighbour's opening
STRAY_FRAC = 0.10  # a detached 3-D piece under this fraction of its nucleus's largest piece is reassigned
MAX_PASSES = 4  # measured on 48 Liberali crops (radius 2): 13567, 812, 177, 170, then 0 voxels changed per pass


def smooth_mask(mask: np.ndarray) -> np.ndarray:
    """Each plane closed and opened with a radius-2 disk, holes filled."""
    return np.stack([ndi.binary_fill_holes(ndi.binary_opening(ndi.binary_closing(z, DISK2), DISK2)) for z in mask])


def main_piece(mask: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """The connected piece of `mask` that overlaps `seed` most (the largest if none does)."""
    pieces, n = ndi.label(mask)
    if n <= 1:
        return mask
    overlap = ndi.sum(seed, pieces, range(1, n + 1))
    if overlap.max() == 0:
        overlap = ndi.sum(mask, pieces, range(1, n + 1))
    return pieces == 1 + int(np.argmax(overlap))


def trim_mask(img: np.ndarray, obj: np.ndarray, background: np.ndarray, frac: float = TRIM_STEPS[0]) -> np.ndarray:
    """`obj` cut back to its bright core along a smooth line, staying inside `obj`.

    The cut follows the brightness falloff of a strongly smoothed image (in-plane sigma TRIM_SIGMA), not local dips:
    voxels above `frac` of the nucleus's p90 smoothed signal are kept. Then each plane is closed with a radius-3 disk
    INSIDE `obj`, so a dip narrower than ~6 voxels (a notch a grow filled) is not cut back in; broad haze still goes.
    Finally a radius-2 opening, hole fill and the main connected piece. `background` sets the zero of the signal.
    """
    bg = float(np.median(img[background])) if background.any() else 0.0
    sig = ndi.gaussian_filter(img.astype(np.float32), sigma=(0, TRIM_SIGMA, TRIM_SIGMA)) - bg
    keep = obj & (sig >= frac * np.percentile(sig[obj], 90))
    pad = GROW_CLOSE_RADIUS + 1
    planes = []
    for z, o in zip(keep, obj, strict=True):
        closed = ndi.binary_closing(np.pad(z, pad), GROW_CLOSE_DISK)[pad:-pad, pad:-pad] & o
        planes.append(ndi.binary_fill_holes(ndi.binary_opening(closed, DISK2)))
    return main_piece(np.stack(planes) & obj, obj)


def grow_mask(obj: np.ndarray, free: np.ndarray) -> np.ndarray:
    """`obj` grown by one voxel all round in every plane, into `free` voxels only (empty, never another nucleus's),
    then closed with a radius-3 disk and hole-filled so a notch in the outline fills in (measured: a ~3-voxel-deep
    notch refills in one press 76/116 times, radius 2 managed 37). No limit: call again to grow more."""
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
    return main_piece(eroded, obj) if eroded.any() else eroded


def split_mask(
    img: np.ndarray, obj: np.ndarray, voxel_size: VoxelSize, seeds: np.ndarray | None = None
) -> tuple[np.ndarray, float] | None:
    """Split `obj` in two along the intensity saddle: a 3-D watershed of the smoothed image from two seeds.

    Seeds are `seeds` (an (n, 3) array of z, y, x voxel positions inside `obj`, the first two used) when given, else
    the two best peaks of (distance to the mask's edge x smoothed brightness) inside `obj` at least SPLIT_MIN_SEP_UM
    apart (physical distance, with the real z spacing). Returns (the second part's voxels, saddle depth) or None when
    no second seed is found. Saddle depth = 1 - (brightest voxel on the cut) / (dimmer seed's brightness): near 0
    means no real dip between them."""
    sm = ndi.gaussian_filter(img.astype(np.float32), SPLIT_SIGMA)
    if seeds is None or len(seeds) < 2:
        # seed score = distance to the mask's edge x brightness: finds the two bodies either side of a neck and
        # prefers bright ones (measured on 209 joined touching pairs: 160 split right, 111 with brightness alone)
        dist = ndi.distance_transform_edt(obj, sampling=voxel_size)
        norm = (sm - sm[obj].min()) / (np.ptp(sm[obj]) + 1e-6)
        score = dist * (0.5 + norm)
        peaks = peak_local_max(np.where(obj, score, 0), min_distance=2, labels=obj.astype(np.int32), num_peaks=80)
        if len(peaks) < 2:
            return None
        peaks = peaks[np.argsort(-score[tuple(peaks.T)])]
        first = peaks[0]
        far = [q for q in peaks[1:] if np.linalg.norm((q - first) * np.asarray(voxel_size)) >= SPLIT_MIN_SEP_UM]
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


def new_mask(img: np.ndarray, free: np.ndarray, seed: tuple[int, int, int], voxel_size: VoxelSize) -> np.ndarray:
    """A nucleus grown from `seed` (z, y, x): the empty voxels connected to it whose smoothed brightness is above
    NEW_FRAC of the way from the background to the brightest voxel near the seed, within NEW_MAX_RADIUS_UM, smoothed."""
    sm = ndi.gaussian_filter(img.astype(np.float32), SPLIT_SIGMA)
    bg = float(np.median(sm[free]))
    z, y, x = seed
    near = sm[max(z - 1, 0) : z + 2, max(y - 3, 0) : y + 4, max(x - 3, 0) : x + 4]
    thr = bg + NEW_FRAC * (float(near.max()) - bg)
    zz, yy, xx = np.ogrid[: img.shape[0], : img.shape[1], : img.shape[2]]
    vz, vy, vx = voxel_size
    ball = ((zz - z) * vz) ** 2 + ((yy - y) * vy) ** 2 + ((xx - x) * vx) ** 2 <= NEW_MAX_RADIUS_UM**2
    region = (sm >= thr) & free & ball
    if not region[seed]:
        return np.zeros_like(free)
    pieces, _ = ndi.label(region)
    obj = pieces == pieces[seed]
    return main_piece(smooth_mask(obj) & free, obj)


def leak_suspects(img: np.ndarray, lab: np.ndarray) -> list[int]:
    """Labels of at least MIN_SUSPECT_VOXELS that the 30% trim shrinks by more than LEAK_SUSPECT (mask leaking
    into haze)."""
    out = []
    for k in np.unique(lab[lab > 0]):
        obj = lab == k
        if obj.sum() >= MIN_SUSPECT_VOXELS and 1 - trim_mask(img, obj, lab == 0).sum() / obj.sum() > LEAK_SUSPECT:
            out.append(int(k))
    return out


def _most_contact(region: np.ndarray, labels: np.ndarray, exclude: int, structure: np.ndarray) -> int:
    """The label (other than `exclude` and background) sharing the most border with `region`, or 0 for none."""
    ring = ndi.binary_dilation(region, structure=structure) & ~region
    touching = labels[ring]
    touching = touching[(touching > 0) & (touching != exclude)]
    if not touching.size:
        return 0
    values, counts = np.unique(touching, return_counts=True)
    return int(values[np.argmax(counts)])


def clean_spurs_once(mask: np.ndarray) -> np.ndarray:
    """One contact-spur cleaning pass over a label volume.

    Cellpose's flow following can hand a nucleus a 1-2 voxel strip along its neighbour's border. In every z plane,
    each mask (of at least MIN_PLANE_VOXELS) is opened with a radius-SPUR_RADIUS disk; a piece the opening removes is
    a spur when it touches another nucleus, and it goes to the neighbour it shares the most border with in that plane
    when it fits that neighbour's shape (at least FIT_FRAC of it survives the same opening of the neighbour plus the
    piece); a sliver thin in both becomes background. Pieces touching only background (a normal rough edge) are kept.
    Every plane's spurs are found on the input mask and moved together, so one move cannot create the next. Then a
    detached 3-D piece under STRAY_FRAC of its nucleus's largest piece goes to the neighbour it touches most, or to
    background when it touches none.
    """
    out = mask.copy()
    for z in range(mask.shape[0]):
        plane = mask[z]
        moves: list[tuple[np.ndarray, int]] = []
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
                fits = ndi.binary_opening((plane == owner) | piece, structure=SPUR_DISK) & piece
                moves.append((piece, owner if fits.sum() >= FIT_FRAC * piece.sum() else 0))
        for piece, owner in moves:
            out[z][piece] = owner
    cube = ndi.generate_binary_structure(3, 1)
    for k in np.unique(out[out > 0]):
        pieces, n = ndi.label(out == k)
        if n > 1:
            sizes = ndi.sum(out == k, pieces, range(1, n + 1))
            for i, size in enumerate(sizes, start=1):
                if size < STRAY_FRAC * sizes.max():
                    stray = pieces == i
                    out[stray] = _most_contact(stray, out, int(k), cube)
    return out


def clean_contact_spurs(mask: np.ndarray, max_passes: int = MAX_PASSES) -> tuple[np.ndarray, np.ndarray]:
    """(cleaned mask, changed voxels labelled with the nucleus they came FROM).

    Repeats :func:`clean_spurs_once` until nothing changes, at most `max_passes` times, since a move can leave the
    receiver a new spur.
    """
    cleaned = mask
    for _ in range(max_passes):
        again = clean_spurs_once(cleaned)
        if np.array_equal(again, cleaned):
            break
        cleaned = again
    removed = np.where(cleaned != mask, mask, 0).astype(mask.dtype)
    return cleaned, removed


def split_labels(mask: np.ndarray) -> list[int]:
    """Labels in more than one 3-D piece: a nucleus split into parts, or two nuclei sharing a label."""
    return [int(k) for k in np.unique(mask[mask > 0]) if ndi.label(mask == k)[1] > 1]
