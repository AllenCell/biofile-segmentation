"""Mitotic mask correction for strongly anisotropic nuclei (``seg_mitotic_correction``, OFF by default).

At 8:1 z sampling (2 um planes, 0.26 um pixels) Cellpose's 3-D flows cut a mitotic nucleus into pieces, hand pieces of
it to a touching neighbour, and fuse two stacked nuclei through one shared plane. The tracker then calls the pieces
daughters a few frames early, or links a daughter to a neighbour. These steps repair the masks of one frame before
tracking. They were fitted on a single-cell-derived mouse organoid (Liberali lab, 600 frames) against 18 hand-edited
frames; most datasets segment well without them, which is why the stage is opt-in.

The steps run in this order, each on the result of the one before:

1. ``merge_mitotic_pieces``: touching pieces of one bright (condensed-chromatin) figure become one label.
2. ``plane_bleed.fix_plane_bleed`` and ``complete_end_planes``: plane pieces a flow carried into a neighbour go back.
3. ``merge_oversplit_groups``: a nucleus cut into several touching pieces is joined, judged group by group.
4. ``split_two_bodies`` then ``join_small_to_mitotic``: two nuclei stacked in z are separated, and small dim rims
   join the mitotic figure they wrap.
5. ``apply_ellipse_cuts``: a boundary is moved to continue the free curve of the nucleus that lost voxels to a
   mitotic figure (or when both get more convex), and squeezed slivers are shared out.

With a membrane image (e.g. denoised CAAX), three more steps run:

6. ``apply_membrane_lips``: the part of a nucleus beyond a membrane ridge, and thin tabs lying on one, go to the
   neighbour beyond it, when convexity agrees.
7. ``split_by_membrane_basins``: a large label that holds two dark cell interiors is cut between them.
8. ``recut_seams_3d``: the seam between two touching interphase nuclei moves to the 3-D minimum cut on the membrane.

Every decision is taken on the frame alone, so frames are independent. The arithmetic follows the prototype it was
validated as (``sweeps/finetune/eval/bleedfix`` in the organoid project, "mitobleed8"); keep it voxel-identical when
editing, because the thresholds were fitted on that exact behaviour. The routines are CPU (scipy/scikit-image/OpenCV):
a 68 x 448 x 448 frame takes a few seconds.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from .plane_bleed import fix_plane_bleed

logger = logging.getLogger(__name__)

S4 = ndi.generate_binary_structure(2, 1)
S8 = ndi.generate_binary_structure(2, 2)
S6 = ndi.generate_binary_structure(3, 1)

# 1. mitotic merge
MITOTIC_BRIGHT = 1.15  # both pieces at least this x the frame's median nucleus intensity (condensed chromatin)
MITOTIC_CONTACT = 0.7  # shared faces / smaller piece's volume^(2/3)
MITOTIC_PAIR_VSUM = 1.6  # the two pieces together, x the frame's median nucleus volume
MITOTIC_GROUP_VSUM = 2.0  # a whole merged group, so pieces cannot chain into a cluster
# 2. end-plane completion
END_CONTACT = 0.3
END_MAX_VS_N = 1.0
END_NB_MAX_SOLIDITY = 0.85
END_MIN_GAIN = 0.10
# 3. over-split groups
MERGE_VSUM = 1.1
MERGE_CONTACT = 0.7
# 4. two bodies and small mitotic rims
PIECE_FRAC = 0.15
BODY_FRAC = 0.15
SMALL_VS_MEDIAN = 0.25
SMALL_MIN_INT = 0.9
BIG_MIN_INT = 1.15
# 5. ellipse cuts and slivers
MIN_FREE = 0.5
MAX_RESIDUAL = 1.0
MAX_FRAC_L = 0.3
MIN_GAIN = 0.01
BRIGHT_LOSER = 1.15
DIM_GAINER = 1.0
MUTUAL_GAIN_L = 0.05
MUTUAL_GAIN_N = 0.0
MUTUAL_MAX_FRAC_L = 0.5
SLIVER_HALF_WIDTH = 2.5
SLIVER_AREA_FRAC = 0.21
SLIVER_CONTACT = 0.38
# 6. membrane barrier and lips
RIDGE_Q = 97  # ridge pixels: above this percentile of the ridge response in nucleus interiors (eroded 3 px)
LIP_R = 2
LIP_CONTACT = 0.3
LIP_WALL = 1.0
MEMBRANE_Q = 99
MEMBRANE_GAIN_L = 0.02
MEMBRANE_GAIN_N = 0.0
MEMBRANE_MAX_FRAC = 0.5
# 7. two dark basins
BASIN_MIN_VOL = 1.5
BASIN_DARK = 1.3
BASIN_MIN_SEED = 0.15
BASIN_MIN_HALF = 0.4
BASIN_MIN_SEAM = 1.5
# 7 and 8: 3-D min cut and its judge
MITOTIC_INT = 1.5  # a label this bright (x the median) is a mitotic figure: never cut by the membrane steps
CUT_CORE = 0.5
CUT_ALPHA = 5.0
CUT_Z_WEIGHT = 0.25
CUT_SCALE = 100
SUM_LOSS = 0.005
EACH_LOSS = 0.025
MIN_SEAM_GAIN = 1.1
_CUT_OFFSETS = [((0, 0, 1), 1.0), ((0, 1, 0), 1.0), ((0, 1, 1), 2**-0.5), ((0, 1, -1), 2**-0.5)]


@dataclass
class MitoticCorrectionAudit:
    """Voxels relabelled by each step (0 for steps that did not run), and whether the membrane steps ran."""

    voxels_changed: dict[str, int] = field(default_factory=dict)
    membrane_used: bool = False

    def as_dict(self) -> dict:
        return {"membrane_used": self.membrane_used, **self.voxels_changed}


def correct_mitotic_masks(
    masks: np.ndarray,
    nuclei_image: np.ndarray,
    membrane_image: np.ndarray | None = None,
    voxel_um: tuple[float, float, float] = (2.0, 0.26, 0.26),
) -> tuple[np.ndarray, MitoticCorrectionAudit]:
    """Return the corrected label volume (same dtype, or wider if new labels need it) and what each step changed.

    ``nuclei_image`` is the intensity volume the masks were segmented from; ``membrane_image`` (same shape) enables
    steps 6-8; ``voxel_um`` is (z, y, x) in micrometres.
    """
    audit = MitoticCorrectionAudit()
    if masks.ndim != 3 or not masks.any():
        return masks, audit
    if nuclei_image.shape != masks.shape:
        raise ValueError(f"Mitotic correction: nuclei image {nuclei_image.shape} does not match masks {masks.shape}")
    if membrane_image is not None and membrane_image.shape != masks.shape:
        raise ValueError(
            f"Mitotic correction: membrane image {membrane_image.shape} does not match masks {masks.shape}"
        )
    # Two steps add labels (two_bodies, membrane_basins); each widens its own output to hold them.
    out = masks.astype(_label_dtype(masks), copy=False)

    def step(name, fn, *args):
        nonlocal out
        new = fn(out, *args)
        audit.voxels_changed[name] = int((new != out).sum())
        out = new

    step("mitotic_merge", merge_mitotic_pieces, nuclei_image)
    step("plane_bleed", lambda lab: fix_plane_bleed(lab, use_gpu=False)[0])
    step("end_planes", complete_end_planes)
    step("oversplit_groups", merge_oversplit_groups)
    step("two_bodies", split_two_bodies)
    step("small_mitotic", join_small_to_mitotic, nuclei_image)
    step("ellipse_cuts", apply_ellipse_cuts, nuclei_image)
    if membrane_image is not None:
        audit.membrane_used = True
        step("membrane_lips", apply_membrane_lips, membrane_image)
        step("membrane_basins", split_by_membrane_basins, nuclei_image, membrane_image)
        step("membrane_seams", recut_seams_3d, nuclei_image, membrane_image, voxel_um)
    return out, audit


def _with_room(lab: np.ndarray, extra: int) -> np.ndarray:
    """A copy of ``lab`` in a dtype that holds ``extra`` new ids past its maximum. Both label-adding steps start
    at max + 1 and add up to one id per label, so after both the ids can reach 4x the input's maximum."""
    need = int(lab.max()) + extra
    if np.issubdtype(lab.dtype, np.integer) and need <= np.iinfo(lab.dtype).max:
        return lab.copy()
    return lab.astype(np.result_type(lab.dtype, np.min_scalar_type(need)))


def _label_dtype(masks: np.ndarray) -> np.dtype:
    dtype = masks.dtype
    need = 2 * int(masks.max()) + 1
    if np.issubdtype(dtype, np.integer) and need <= np.iinfo(dtype).max:
        return dtype
    return np.result_type(dtype, np.min_scalar_type(need))


# --- shared measurements -------------------------------------------------------------------------------------------


def _faces(lab: np.ndarray) -> dict[tuple[int, int], int]:
    """Shared voxel faces of every touching label pair (x < y), over all three axes."""
    n = int(lab.max()) + 1
    faces: dict[tuple[int, int], int] = {}
    for ax in range(3):
        a = np.moveaxis(lab, ax, 0)
        u, v = a[:-1], a[1:]
        m = (u > 0) & (v > 0) & (u != v)
        keys, cnt = np.unique(np.minimum(u[m], v[m]).astype(np.int64) * n + np.maximum(u[m], v[m]), return_counts=True)
        for k, c in zip(keys, cnt, strict=True):
            key = divmod(int(k), n)
            faces[key] = faces.get(key, 0) + int(c)
    return faces


def _mean_intensity(lab: np.ndarray, img: np.ndarray, ids: np.ndarray) -> dict[int, float]:
    sm = ndi.gaussian_filter(img.astype(np.float32), (0.5, 1.5, 1.5))
    return dict(zip(ids.tolist(), ndi.mean(sm, lab, ids), strict=True))


def _solidity(m: np.ndarray) -> float:
    from skimage.measure import regionprops

    return float(regionprops(m.astype(np.uint8))[0].solidity) if m.any() else np.nan


def _mitotic_ids(lab: np.ndarray, img: np.ndarray) -> set[int]:
    mean = _mean_intensity(lab, img, np.unique(lab[lab > 0]))
    med = np.median(list(mean.values()))
    return {i for i, v in mean.items() if v >= MITOTIC_INT * med}


# --- 1. mitotic merge ----------------------------------------------------------------------------------------------


def merge_mitotic_pieces(lab: np.ndarray, img: np.ndarray) -> np.ndarray:
    """Join touching pieces of one mitotic figure: both bright, broad contact, together about one nucleus. On the 18
    edited frames it merges none of 478 touching distinct pairs."""
    ids = np.unique(lab[lab > 0])
    if ids.size < 2:
        return lab
    vol = np.bincount(lab.ravel())
    med = float(np.median(vol[ids]))
    mean = _mean_intensity(lab, img, ids)
    imed = float(np.median(list(mean.values())))
    n = int(lab.max()) + 1
    parent = {int(i): int(i) for i in ids}
    size = {int(i): int(vol[i]) for i in ids}

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for (x, y), nf in sorted(_faces(lab).items(), key=lambda kv: -kv[1]):
        if min(mean[x], mean[y]) < MITOTIC_BRIGHT * imed or nf < MITOTIC_CONTACT * min(vol[x], vol[y]) ** (2 / 3):
            continue
        if vol[x] + vol[y] > MITOTIC_PAIR_VSUM * med:
            continue
        rx, ry = root(x), root(y)
        if rx != ry and size[rx] + size[ry] <= MITOTIC_GROUP_VSUM * med:
            keep, drop = min(rx, ry), max(rx, ry)
            parent[drop] = keep
            size[keep] += size[drop]
    lut = np.arange(n, dtype=lab.dtype)
    for i in parent:
        lut[i] = root(i)
    return lut[lab]


# --- 2. end-plane completion ---------------------------------------------------------------------------------------


def complete_end_planes(lab: np.ndarray) -> np.ndarray:
    """A convex piece in its OWN label's first or last plane that turns the neighbour's notched piece into a convex
    disc goes to it. Decided on ``lab`` and applied together, once, so it cannot peel a nucleus plane by plane."""
    out = lab.copy()
    fg = lab > 0
    if not fg.any():
        return out
    zz = np.nonzero(fg)[0]
    pairs = np.unique(np.stack([lab[fg].astype(np.int64), zz]), axis=1)
    zmin = np.full(int(lab.max()) + 1, 10**6, np.int64)
    zmax = np.full(int(lab.max()) + 1, -1, np.int64)
    np.minimum.at(zmin, pairs[0], pairs[1])
    np.maximum.at(zmax, pairs[0], pairs[1])
    for z in np.unique(zz):
        s = lab[z]
        for lb in np.unique(s[s > 0]):
            if z not in (zmin[lb], zmax[lb]):
                continue
            cc, k = ndi.label(s == lb, S4)
            for j in range(1, k + 1):
                piece = cc == j
                ring = ndi.binary_dilation(piece, S4) & ~piece
                nb = s[ring]
                nb = nb[(nb > 0) & (nb != lb)]
                if not nb.size:
                    continue
                counts = np.bincount(nb)
                best = int(counts.argmax())
                if counts[best] > END_CONTACT * ring.sum() and _completes(s, piece, ring, best):
                    out[z][piece] = best
    return out


def _completes(s: np.ndarray, piece: np.ndarray, ring: np.ndarray, n: int) -> bool:
    nc, _ = ndi.label(s == n, S4)
    ids = np.unique(nc[ring & (s == n)])
    npiece = np.isin(nc, ids[ids > 0])
    if piece.sum() >= END_MAX_VS_N * npiece.sum():
        return False
    yy, xx = np.nonzero(piece | npiece)
    bb = (slice(yy.min(), yy.max() + 1), slice(xx.min(), xx.max() + 1))
    sol_n = _solidity(npiece[bb])
    return sol_n < END_NB_MAX_SOLIDITY and _solidity((piece | npiece)[bb]) - sol_n > END_MIN_GAIN


# --- 3. over-split groups ------------------------------------------------------------------------------------------


def merge_oversplit_groups(lab: np.ndarray) -> np.ndarray:
    """Join a nucleus Cellpose cut into several touching pieces. Pairs merge greedily, broadest contact first, and
    faces and volume are re-measured between whole groups after each merge, so a third piece that touches the two
    together broadly enough joins too. A merge needs group sum <= MERGE_VSUM x the median nucleus and shared faces
    >= MERGE_CONTACT x the smaller group's volume^(2/3)."""
    ids = np.unique(lab[lab > 0])
    if ids.size < 2:
        return lab
    vol = {int(i): int(v) for i, v in zip(ids, np.bincount(lab.ravel())[ids], strict=True)}
    med = float(np.median(list(vol.values())))
    faces = _faces(lab)
    group = {i: i for i in vol}
    gvol = dict(vol)
    while True:
        gf: dict[tuple[int, int], int] = {}
        for (x, y), f in faces.items():
            gx, gy = group[x], group[y]
            if gx != gy:
                key = (min(gx, gy), max(gx, gy))
                gf[key] = gf.get(key, 0) + f
        ok = [
            (f, x, y)
            for (x, y), f in gf.items()
            if gvol[x] + gvol[y] <= MERGE_VSUM * med and f >= MERGE_CONTACT * min(gvol[x], gvol[y]) ** (2 / 3)
        ]
        if not ok:
            break
        _, x, y = max(ok)
        for k, g in group.items():
            if g == y:
                group[k] = x
        gvol[x] += gvol.pop(y)
    lut = np.arange(int(lab.max()) + 1, dtype=lab.dtype)
    for k, g in group.items():
        lut[k] = g
    return lut[lab]


# --- 4. two bodies and small mitotic rims --------------------------------------------------------------------------


def _two_body_plan(m: np.ndarray) -> np.ndarray | None:
    """For one label's 3-D mask: body ids (1/2 per voxel, 0 elsewhere) when it is two nuclei stacked in z."""
    zz = np.nonzero(m.any((1, 2)))[0]
    maxa = max(int(m[z].sum()) for z in zz)
    best = None
    for z in zz:
        cc, k = ndi.label(m[z], S4)
        if k < 2:
            continue
        sizes = np.bincount(cc.ravel())[1:]
        big = np.argsort(sizes)[::-1][:2]
        if sizes[big[1]] < PIECE_FRAC * maxa:
            continue
        score = sizes[big[1]]
        if best is None or score > best[0]:
            best = (score, z, cc, big + 1)
    if best is None:
        return None
    _, z0, cc, (p1, p2) = best
    body = np.zeros(m.shape, np.uint8)
    body[z0][cc == p1] = 1
    body[z0][cc == p2] = 2
    for step in (-1, 1):
        z = z0 + step
        while 0 <= z < m.shape[0] and m[z].any():
            prev = body[z - step]
            pc, k = ndi.label(m[z], S4)
            for j in range(1, k + 1):
                piece = pc == j
                ov = np.bincount(prev[piece], minlength=3)[1:]
                if ov.sum() == 0:  # no overlap with the plane before: nearest body in that plane
                    d1 = ndi.distance_transform_edt(prev != 1)[piece].min() if (prev == 1).any() else np.inf
                    d2 = ndi.distance_transform_edt(prev != 2)[piece].min() if (prev == 2).any() else np.inf
                    body[z][piece] = 1 if d1 <= d2 else 2
                else:
                    body[z][piece] = int(ov.argmax()) + 1
            z += step
    body[~m] = 0
    if min(int((body == 1).sum()), int((body == 2).sum())) < BODY_FRAC * m.sum():
        return None
    return body


def split_two_bodies(lab: np.ndarray) -> np.ndarray:
    """Split a label that is two nuclei joined through one plane where it is two separate pieces: each piece is
    followed up and down the stack, and the label splits when both bodies are of real size."""
    ids = np.unique(lab[lab > 0])
    out = _with_room(lab, len(ids))
    nxt = int(lab.max()) + 1
    for lb in ids:
        box = ndi.find_objects((lab == lb).astype(np.uint8))[0]
        body = _two_body_plan(lab[box] == lb)
        if body is None:
            continue
        out[box][body == 2] = nxt
        nxt += 1
    return out


def join_small_to_mitotic(lab: np.ndarray, img: np.ndarray) -> np.ndarray:
    """A small piece (< SMALL_VS_MEDIAN x the median volume, at least SMALL_MIN_INT x the median intensity) broadly
    touching a bright mitotic label (>= BIG_MIN_INT) joins it: the dim rim of the figure."""
    ids = np.unique(lab[lab > 0])
    out = lab.copy()
    if ids.size < 2:
        return out
    vol = np.bincount(lab.ravel())
    med = float(np.median(vol[ids]))
    mean = _mean_intensity(lab, img, ids)
    imed = float(np.median(list(mean.values())))
    pairs = []
    for (x, y), f in _faces(lab).items():
        small, big = (x, y) if vol[x] < vol[y] else (y, x)
        pairs.append((f / vol[small] ** (2 / 3), small, big))
    for contact, small, big in sorted(pairs, key=lambda p: -p[0]):
        if (
            vol[small] / med < SMALL_VS_MEDIAN
            and mean[small] / imed >= SMALL_MIN_INT
            and mean[big] / imed >= BIG_MIN_INT
            and contact >= 0.7
            and (out == small).any()
        ):
            out[out == small] = big
    return out


# --- 5. ellipse cuts and slivers -----------------------------------------------------------------------------------


def _fit_ellipse(free: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray | None, float]:
    """Filled ellipse fitted to the outline points ``free``, and their mean distance from it."""
    import cv2

    yy, xx = np.nonzero(free)
    if len(yy) < 10:
        return None, np.inf
    box = cv2.fitEllipseDirect(np.column_stack([xx, yy]).astype(np.float32))
    (xc, yc), (w, h), _ = box
    if not (np.isfinite([xc, yc, w, h]).all() and min(w, h) > 4):
        return None, np.inf
    fill = np.zeros(shape, np.uint8)
    cv2.ellipse(fill, box, 1, -1)
    line = np.zeros(shape, np.uint8)
    cv2.ellipse(line, box, 1, 1)
    return fill.astype(bool), float(ndi.distance_transform_edt(~line.astype(bool))[yy, xx].mean())


def _without(s: np.ndarray, lb: int, take: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Plane ``s`` with ``take`` given from label lb to n, and the bits of lb left detached handed to the label they
    touch most; returns (new plane, lb's main piece afterwards)."""
    s = s.copy()
    s[take] = n
    cc, k = ndi.label(s == lb, S4)
    if k == 0:
        return s, cc > 0
    main = np.bincount(cc.ravel())[1:].argmax() + 1
    for j in range(1, k + 1):
        if j != main:
            bit = cc == j
            ring = s[ndi.binary_dilation(bit, S4) & ~bit]
            ring = ring[(ring > 0) & (ring != lb)]
            s[bit] = np.bincount(ring).argmax() if ring.size else 0
    return s, cc == main


def _ellipse_candidates(s: np.ndarray) -> list[dict]:
    out = []
    for n in np.unique(s[s > 0]):
        cc, _ = ndi.label(s == n, S4)
        npiece = cc == (np.bincount(cc.ravel())[1:].argmax() + 1)
        if npiece.sum() < 40:
            continue
        edge = npiece & ~ndi.binary_erosion(npiece, S4)
        for lb in np.unique(s[ndi.binary_dilation(npiece, S4) & ~npiece]):
            if lb == 0 or lb == n:
                continue
            free = edge & ~ndi.binary_dilation(s == lb, S4)
            if free.sum() < MIN_FREE * edge.sum():
                continue
            fill, res = _fit_ellipse(free, s.shape)
            if fill is None:
                continue
            take = fill & (s == lb)
            lt, _ = ndi.label(take, S4)
            hit = np.unique(lt[ndi.binary_dilation(npiece, S4) & take])
            take = np.isin(lt, hit[hit > 0])
            if take.sum() < 5:
                continue
            lcc, _ = ndi.label(s == lb, S4)
            lp = np.isin(lcc, np.unique(lcc[take]))  # lb's piece(s) the take comes from
            new, lmain = _without(s, lb, take, n)
            out.append(
                {
                    "L": int(lb),
                    "N": int(n),
                    "mask": take,
                    "frac_L": take.sum() / lp.sum(),
                    "res": res,
                    "gain_N": _solidity(new == n) - _solidity(npiece) if (new == n).any() else np.nan,
                    "gain_L": _solidity(lmain) - _solidity(lp) if lmain.any() else 1.0,
                }
            )
    return out


def _sliver_candidates(s: np.ndarray, maxarea: dict[int, int]) -> list[dict]:
    out = []
    for lb in np.unique(s[s > 0]):
        cc, k = ndi.label(s == lb, S4)
        for j in range(1, k + 1):
            p = cc == j
            if p.sum() > SLIVER_AREA_FRAC * maxarea[lb] or ndi.distance_transform_edt(p).max() > SLIVER_HALF_WIDTH:
                continue
            ring = s[ndi.binary_dilation(p, S4) & ~p]
            other = (ring > 0) & (ring != lb)
            if not other.any():
                continue
            nb = (s > 0) & (s != lb)
            _, (iy, ix) = ndi.distance_transform_edt(~nb, return_indices=True)
            out.append({"L": int(lb), "moved": p, "to": s[iy, ix], "contact": float(other.mean())})
    return out


def apply_ellipse_cuts(lab: np.ndarray, img: np.ndarray) -> np.ndarray:
    """Ellipse cuts where a bright (mitotic) label took a dimmer nucleus's voxels, or where both labels of a pair get
    more convex from the cut; the bits of the loser left detached in that plane go to the label they touch. Then
    sandwiched slivers (half-width <= 2.5 px, <= 21% of their label's largest plane) are split among their
    neighbours by nearest voxel."""
    ids = np.unique(lab[lab > 0])
    if ids.size < 2:
        return lab
    mean = _mean_intensity(lab, img, ids)
    med = float(np.median(list(mean.values())))
    out = lab.copy()
    for z in range(lab.shape[0]):
        if not lab[z].any():
            continue
        for c in _ellipse_candidates(lab[z]):
            lb, n = c["L"], c["N"]
            mitotic = mean[lb] >= BRIGHT_LOSER * med and mean[n] < DIM_GAINER * med and c["gain_N"] > MIN_GAIN
            mitotic = mitotic and c["frac_L"] <= MAX_FRAC_L and c["res"] <= MAX_RESIDUAL
            mutual = c["gain_L"] > MUTUAL_GAIN_L and c["gain_N"] > MUTUAL_GAIN_N and c["frac_L"] < MUTUAL_MAX_FRAC_L
            take = c["mask"] & (out[z] == lb)
            if (mitotic or mutual) and take.any():
                out[z], _ = _without(out[z], lb, take, n)
    maxarea = {int(i): 0 for i in np.unique(out[out > 0])}
    for z in range(out.shape[0]):
        u, k = np.unique(out[z][out[z] > 0], return_counts=True)
        for i, a in zip(u.tolist(), k.tolist(), strict=True):
            maxarea[i] = max(maxarea[i], a)
    for z in range(out.shape[0]):
        if not out[z].any():
            continue
        for c in _sliver_candidates(out[z], maxarea):
            if c["contact"] > SLIVER_CONTACT:
                p = c["moved"] & (out[z] == c["L"])
                out[z][p] = c["to"][p]
    return out


# --- 6. membrane barrier and lips ----------------------------------------------------------------------------------


def _ridges(membrane: np.ndarray) -> np.ndarray:
    from skimage.filters import sato

    return np.stack([sato(p.astype(np.float32), sigmas=(1, 2), black_ridges=False) for p in membrane])


def _membrane_candidates(s: np.ndarray, ridge_z: np.ndarray, thr: float) -> list[dict]:
    out = []
    wall = ridge_z > thr
    for lb in np.unique(s[s > 0]):
        cc, k = ndi.label(s == lb, S4)
        for j in range(1, k + 1):
            piece = cc == j
            if piece.sum() < 30:
                continue
            parts, n = ndi.label(piece & ~wall, S4)
            if n < 2:
                continue
            sizes = np.bincount(parts.ravel())
            body = int(sizes[1:].argmax()) + 1
            for i in range(1, n + 1):
                if i == body or sizes[i] < 4:
                    continue
                part = parts == i
                ring = s[ndi.binary_dilation(part, S8) & ~piece]
                other = ring[(ring > 0) & (ring != lb)]
                to = int(np.bincount(other).argmax()) if other.size else 0
                # the wall pixels of the piece nearer this part than the body go with it
                d_body = ndi.distance_transform_edt(parts != body)
                d_part = ndi.distance_transform_edt(~part)
                moved = part | (piece & wall & (d_part < d_body))
                rest, nr = ndi.label(piece & ~moved, S4)
                rest = rest == (np.bincount(rest.ravel())[1:].argmax() + 1) if nr else rest > 0
                gain_l = _solidity(rest) - _solidity(piece) if rest.any() else np.nan
                gain_n = np.nan
                if to:
                    ncc, _ = ndi.label(s == to, S4)
                    hit = np.unique(ncc[ndi.binary_dilation(moved, S8) & (s == to)])
                    npiece = np.isin(ncc, hit[hit > 0])
                    gain_n = _solidity(npiece | moved) - _solidity(npiece)
                out.append(
                    {
                        "L": int(lb),
                        "N": to,
                        "frac": moved.sum() / piece.sum(),
                        "gain_L": gain_l,
                        "gain_N": gain_n,
                        "moved": moved,
                    }
                )
    return out


def _lip_candidates(s: np.ndarray, ridge_z: np.ndarray, thr: float) -> list[dict]:
    from skimage.morphology import disk

    out = []
    for lb in np.unique(s[s > 0]):
        cc, k = ndi.label(s == lb, S4)
        for j in range(1, k + 1):
            piece = cc == j
            if piece.sum() < 30:
                continue
            tabs, n = ndi.label(piece & ~ndi.binary_opening(piece, disk(LIP_R)), S4)
            for i in range(1, n + 1):
                tab = tabs == i
                if tab.sum() < 3:
                    continue
                ring = s[ndi.binary_dilation(tab, S4) & ~piece]
                other = ring[(ring > 0) & (ring != lb)]
                if not other.size:
                    continue
                to = int(np.bincount(other).argmax())
                out.append(
                    {
                        "L": int(lb),
                        "N": to,
                        "contact": float((ring == to).mean()),
                        "wall": float(ridge_z[tab].mean() / thr),
                        "moved": tab,
                    }
                )
    return out


def apply_membrane_lips(lab: np.ndarray, membrane: np.ndarray) -> np.ndarray:
    """Membrane barrier with convexity, then membrane-supported lips. A membrane alone as a hard barrier was net
    wrong at every threshold tried; convexity of both labels is what makes it right."""
    rid = _ridges(membrane)
    inner = np.stack([ndi.binary_erosion(lab[z] > 0, iterations=3) for z in range(lab.shape[0])])
    if not inner.any():
        return lab
    lip_thr = float(np.percentile(rid[inner], RIDGE_Q))
    wall_thr = float(np.percentile(rid[inner], MEMBRANE_Q))
    out = lab.copy()
    for z in range(lab.shape[0]):
        if not lab[z].any():
            continue
        for c in _membrane_candidates(lab[z], rid[z], wall_thr):
            ok = c["N"] and c["gain_L"] > MEMBRANE_GAIN_L and c["gain_N"] > MEMBRANE_GAIN_N
            if ok and c["frac"] < MEMBRANE_MAX_FRAC:
                part = c["moved"] & (out[z] == c["L"])
                out[z][part] = c["N"]
        for c in _lip_candidates(out[z], rid[z], lip_thr):
            if c["contact"] > LIP_CONTACT and c["wall"] >= LIP_WALL:
                tab = c["moved"] & (out[z] == c["L"])
                out[z][tab] = c["N"]
    return out


# --- 7 and 8: 3-D min cut on the membrane --------------------------------------------------------------------------


def _shift_pairs(mask: np.ndarray, off: tuple[int, int, int]):
    dz, dy, dx = off
    zs, ys, xs = mask.shape
    sa = (slice(0, zs - dz), slice(0, ys - dy), slice(max(0, -dx), xs - max(0, dx)))
    sb = (slice(dz, zs), slice(dy, ys), slice(max(0, dx), xs - max(0, -dx)))
    return sa, sb, mask[sa] & mask[sb]


def _cut_pair_3d(c, a, b, voxel_um, seeds=None):
    """Minimum cut of the union of 3-D masks a and b on membrane ``c``: in-plane 8-neighbour edges (diagonals at
    1/sqrt 2) and z edges at CUT_Z_WEIGHT, each costing more where the membrane is weaker. Seeds default to each
    mask's core (distance transform in um at least CUT_CORE of its maximum). Returns the new (a, b)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, maximum_flow

    u = a | b
    idx = -np.ones(u.shape, np.int64)
    n = int(u.sum())
    idx[u] = np.arange(n)
    if seeds is None:
        seeds = []
        for m in (a, b):
            d = ndi.distance_transform_edt(np.pad(m, 1), sampling=voxel_um)[1:-1, 1:-1, 1:-1]
            seeds.append(m & (d >= CUT_CORE * d.max()))
    lo = float(np.median(c[seeds[0] | seeds[1]]))
    hi = float(np.percentile(c[u], 95))
    if hi <= lo:
        return a, b
    norm = np.clip((c - lo) / (hi - lo), 0, 1)
    rows, cols, caps = [], [], []
    for off, w0 in [*_CUT_OFFSETS, ((1, 0, 0), CUT_Z_WEIGHT)]:
        sa, sb, both = _shift_pairs(u, off)
        i, j = idx[sa][both], idx[sb][both]
        e = 0.5 * (norm[sa][both] + norm[sb][both])
        w = np.round(CUT_SCALE * w0 * (1.0 + CUT_ALPHA * (1.0 - e))).astype(np.int64)
        rows += [i, j]
        cols += [j, i]
        caps += [w, w]
    src, snk = n, n + 1
    big = np.int64(CUT_SCALE * 10**5)
    ka, kb = idx[seeds[0]], idx[seeds[1]]
    rows += [np.full(ka.size, src), kb]
    cols += [ka, np.full(kb.size, snk)]
    caps += [np.full(ka.size, big), np.full(kb.size, big)]
    g = coo_matrix((np.concatenate(caps), (np.concatenate(rows), np.concatenate(cols))), shape=(n + 2, n + 2)).tocsr()
    resid = (g - maximum_flow(g, src, snk).flow).tocsr()
    resid.data = (resid.data > 0).astype(np.int8)
    resid.eliminate_zeros()
    side = np.zeros(n + 2, bool)
    side[breadth_first_order(resid, src, directed=True, return_predecessors=False)] = True
    na = np.zeros(u.shape, bool)
    na[u] = side[:n]
    return na & u, ~na & u


def split_by_membrane_basins(lab: np.ndarray, img: np.ndarray, membrane: np.ndarray) -> np.ndarray:
    """Split a label (>= BASIN_MIN_VOL x the median volume, not mitotic) that holds two dark cell interiors: the two
    largest dark 3-D components seed a 3-D min cut, kept when both halves are nuclei and the seam lies on membrane."""
    sm = ndi.gaussian_filter(membrane.astype(np.float32), (0, 1.0, 1.0))
    inner = np.stack([ndi.binary_erosion(lab[z] > 0, iterations=3) for z in range(lab.shape[0])])
    ids = np.unique(lab[lab > 0])
    out = _with_room(lab, len(ids))
    if not inner.any():
        return out
    core = float(np.median(sm[inner]))
    vol = np.bincount(lab.ravel())
    med = float(np.median(vol[ids]))
    mit = _mitotic_ids(lab, img)
    nxt = int(lab.max()) + 1
    for lb in ids:
        if vol[lb] < BASIN_MIN_VOL * med or int(lb) in mit:
            continue
        box = ndi.find_objects((lab == lb).astype(np.uint8))[0]
        m = lab[box] == lb
        c = sm[box]
        dark, n = ndi.label(m & (c < BASIN_DARK * core), S6)
        if n < 2:
            continue
        sizes = np.bincount(dark.ravel())[1:]
        top = np.argsort(sizes)[::-1][:2] + 1
        if sizes[top[1] - 1] < BASIN_MIN_SEED * med:
            continue
        s1, s2 = dark == top[0], dark == top[1]
        h1, h2 = _cut_pair_3d(c, m & ~s2, m & ~s1, (1.0, 1.0, 1.0), seeds=[s1, s2])
        seam = (h1 & ndi.binary_dilation(h2, S6)) | (h2 & ndi.binary_dilation(h1, S6))
        seam_ratio = float(c[seam].mean() / np.median(c[s1 | s2])) if seam.any() else 0.0
        if min(h1.sum(), h2.sum()) / med >= BASIN_MIN_HALF and seam_ratio >= BASIN_MIN_SEAM:
            out[box][h2] = nxt
            nxt += 1
    return out


def _judge_cut(c, a, b, na, nb) -> bool:
    """Accept a 3-D cut when, over the planes it changes, the pair does not lose convexity and the seam is on
    brighter membrane."""
    changed = [z for z in range(a.shape[0]) if (a[z] != na[z]).any()]
    if not changed:
        return False
    da = db = 0.0
    for z in changed:
        if a[z].sum() >= 10 and na[z].sum() >= 10:
            da += _solidity(na[z]) - _solidity(a[z])
        if b[z].sum() >= 10 and nb[z].sum() >= 10:
            db += _solidity(nb[z]) - _solidity(b[z])
    k = len(changed)
    old_v, new_v = [], []
    for z in changed:
        old_v.append(c[z][(a[z] & ndi.binary_dilation(b[z], S4)) | (b[z] & ndi.binary_dilation(a[z], S4))])
        new_v.append(c[z][(na[z] & ndi.binary_dilation(nb[z], S4)) | (nb[z] & ndi.binary_dilation(na[z], S4))])
    old, new = np.concatenate(old_v), np.concatenate(new_v)
    gain = float(new.mean() / old.mean()) if old.size and new.size else 0.0
    return (da + db) / k >= -SUM_LOSS and min(da, db) / k >= -EACH_LOSS and gain >= MIN_SEAM_GAIN


def _touching_pairs_in_plane(lab: np.ndarray, skip: set[int]) -> list[tuple[int, int]]:
    n = int(lab.max()) + 1
    keys: set[int] = set()
    for ax in (1, 2):
        u = np.moveaxis(lab, ax, 0)
        p, q = u[:-1], u[1:]
        m = (p > 0) & (q > 0) & (p != q)
        keys |= set((np.minimum(p[m], q[m]).astype(np.int64) * n + np.maximum(p[m], q[m])).tolist())
    pairs = [divmod(k, n) for k in sorted(keys)]
    return [(x, y) for x, y in pairs if x not in skip and y not in skip]


def recut_seams_3d(lab: np.ndarray, img: np.ndarray, membrane: np.ndarray, voxel_um) -> np.ndarray:
    """Move the seam between every touching interphase pair to its 3-D min cut on the membrane, when the pair does
    not lose convexity and the new seam lies on clearly brighter membrane."""
    sm = ndi.gaussian_filter(membrane.astype(np.float32), (0, 1.0, 1.0))
    out = lab.copy()
    for lb, n in _touching_pairs_in_plane(lab, _mitotic_ids(lab, img)):
        in_lb, in_n = out == lb, out == n
        if not (in_lb.any() and in_n.any()):
            continue
        box = ndi.find_objects((in_lb | in_n).astype(np.uint8))[0]
        sub = out[box]
        a, b = sub == lb, sub == n
        na, nb = _cut_pair_3d(sm[box], a, b, tuple(float(v) for v in voxel_um))
        if _judge_cut(sm[box], a, b, na, nb):
            sub[na] = lb
            sub[nb] = n
    return out
