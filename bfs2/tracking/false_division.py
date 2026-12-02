"""Undo a division whose "daughter" is really a neighbour that the tracker let end.

AICS61 at T175: Cellpose cut two touching nuclei (131, 1242 um3, and 122, 1139 um3) into
three pieces for one frame. The division rewire took 131's two pieces as a division, and at
T176 -- two nuclei again -- the smaller "daughter" carried on as 122 at 122's size and
position while track 122 itself ended at T175. There was no division: one daughter is the
parent's continuation, the other is the neighbour's.
"""

from __future__ import annotations

import logging
import math

import numpy as np
from scipy.spatial import cKDTree

from .nucleus_tracker import Nucleus

logger = logging.getLogger(__name__)

# The neighbour must be an established nucleus, not a fragment track.
FALSE_DIVISION_NEIGHBOUR_MIN_LEN = 10
# The child's second detection within this distance of the neighbour's last one (seen: 3.9 um) ...
FALSE_DIVISION_MAX_DIST_UM = 6.0
# ... and at most this fraction of its distance to the parent (seen: 3.9 / 9.4 = 0.41).
FALSE_DIVISION_DIST_RATIO = 0.6
# The child's second detection is the neighbour's size (seen: 0.93 of the median over the
# neighbour's three frames before it ended) ...
FALSE_DIVISION_NEIGHBOUR_VOLUME = (0.75, 1.33)
# ... and not a daughter's: a real one is about half its parent (seen: 0.86).
FALSE_DIVISION_MIN_PARENT_FRACTION = 0.65


def return_daughters_to_ended_neighbours(
    tracks_dict: dict[int, list[Nucleus]],
    *,
    voxel_xy_um: float,
    voxel_z_um: float | None = None,
) -> list[tuple[int, int, int]]:
    """Undo a division P -> {C, S} at t whose child C continues a neighbour N that ended at t.

    N (at least ``FALSE_DIVISION_NEIGHBOUR_MIN_LEN`` detections, no children) has its last
    detection at t. C's detection at t+1 lies within ``FALSE_DIVISION_MAX_DIST_UM`` of N's
    last position and within ``FALSE_DIVISION_DIST_RATIO`` of its distance to P, is N's
    size (``FALSE_DIVISION_NEIGHBOUR_VOLUME`` of N's median over its three frames before t)
    and at least ``FALSE_DIVISION_MIN_PARENT_FRACTION`` of P. Exactly one (C, N) pair must
    qualify. Then C from t+1 on joins N, C's detection at t stays its own parentless track,
    and S becomes P's continuation.

    Returns the track moves ``[(old id, new id, from timepoint)]`` for the written masks.
    """
    if not tracks_dict or not math.isfinite(voxel_xy_um) or voxel_xy_um <= 0:
        return []
    vz = voxel_xy_um if voxel_z_um is None or not math.isfinite(voxel_z_um) or voxel_z_um <= 0 else voxel_z_um
    scale = np.asarray([vz, voxel_xy_um, voxel_xy_um], dtype=float)

    def dist(a: Nucleus, b: Nucleus) -> float:
        return float(
            np.linalg.norm((np.asarray(a.centroid, dtype=float) - np.asarray(b.centroid, dtype=float)) * scale)
        )

    def vol(n: Nucleus) -> float:
        v = float(getattr(n, "volume_um3", 0.0) or 0.0)
        return v if math.isfinite(v) and v > 0 else 0.0

    ordered = {int(t): sorted(ns, key=lambda n: int(n.timepoint)) for t, ns in tracks_dict.items() if ns}
    ended_at: dict[int, list[int]] = {}
    for tid, ns in ordered.items():
        if len(ns) >= FALSE_DIVISION_NEIGHBOUR_MIN_LEN and not any(getattr(n, "children_ids", None) for n in ns):
            ended_at.setdefault(int(ns[-1].timepoint), []).append(tid)
    # The neighbours that ended at t near a point, from a KD-tree over their last positions (a
    # superset of the distance gate, re-checked exactly below): scanning every track that ended
    # that frame for every division was quadratic in the nuclei a frame.
    ended_trees = {
        t: cKDTree(np.array([ordered[n][-1].centroid for n in ids], dtype=float) * scale) for t, ids in ended_at.items()
    }

    def ended_near(t: int, n: Nucleus) -> list[int]:
        if t not in ended_trees:
            return []
        reach = FALSE_DIVISION_MAX_DIST_UM * (1 + 1e-9) + 1e-9
        point = np.asarray(n.centroid, dtype=float) * scale
        return [ended_at[t][k] for k in sorted(ended_trees[t].query_ball_point(point, reach))]

    plans = []
    for p, ns in ordered.items():
        kids = sorted({int(k) for n in ns for k in (getattr(n, "children_ids", None) or [])})
        if len(kids) != 2 or any(k not in ordered for k in kids):
            continue
        t = int(ns[-1].timepoint) + 1
        parent = ns[-1]
        if vol(parent) <= 0 or any(int(ordered[k][0].timepoint) != t for k in kids):
            continue
        found = []
        for c in kids:
            if len(ordered[c]) < 2 or int(ordered[c][1].timepoint) != t + 1:
                continue
            nxt = ordered[c][1]
            for n in ended_near(t, nxt):
                if n == p or n in kids:
                    continue
                last = ordered[n][-1]
                d = dist(nxt, last)
                if d > FALSE_DIVISION_MAX_DIST_UM or d > FALSE_DIVISION_DIST_RATIO * dist(nxt, parent):
                    continue
                before = [vol(m) for m in ordered[n][-4:-1] if vol(m) > 0]
                if not before:
                    continue
                lo, hi = FALSE_DIVISION_NEIGHBOUR_VOLUME
                if not lo <= vol(nxt) / float(np.median(before)) <= hi:
                    continue
                if vol(nxt) / vol(parent) < FALSE_DIVISION_MIN_PARENT_FRACTION:
                    continue
                found.append((c, n))
        if len(found) == 1:
            c, n = found[0]
            plans.append((t, p, c, next(k for k in kids if k != c), n))

    moves: list[tuple[int, int, int]] = []
    used: set[int] = set()
    for t, p, c, s, n in plans:
        if used & {p, c, s, n}:
            continue
        used |= {p, c, s, n}
        tail = [m for m in tracks_dict[c] if int(m.timepoint) > t]
        tracks_dict[c] = [m for m in tracks_dict[c] if int(m.timepoint) <= t]
        tracks_dict[n].extend(tail)
        for m in tail:
            m.track_id = n
        tracks_dict[c][0].parent_id = None
        tracks_dict[c][0].parent_object_number = None
        tracks_dict[c][0].parent_image_number = None
        for m in tracks_dict[s]:
            m.track_id = p
        head = min(tracks_dict[s], key=lambda m: int(m.timepoint))
        head.parent_id = None
        head.parent_object_number = None
        head.parent_image_number = None
        tracks_dict[p].extend(tracks_dict.pop(s))
        for m in tracks_dict[p]:
            if getattr(m, "children_ids", None):
                m.children_ids = [k for k in m.children_ids if k not in (c, s)]
        # Divisions further down the moved tracks now descend from their new owners.
        for old, new in ((c, n), (s, p)):
            for k in {int(x) for m in tracks_dict[new] for x in (getattr(m, "children_ids", None) or [])}:
                for m in tracks_dict.get(k, ()):
                    if getattr(m, "parent_id", None) == old:
                        m.parent_id = new
        moves += [(s, p, t), (c, n, t + 1)]
        logger.info(
            "T%d: false division undone -- track %s continues as %s (not a daughter), and %s from T%d "
            "continues neighbour %s, which had ended at T%d",
            t,
            p,
            s,
            c,
            t + 1,
            n,
            t,
        )
    return moves


#: A "daughter" that is a piece of a NEIGHBOUR the segmentation cut that frame. AICS61 at
#: T226: once prophase nucleus 123's two pieces were re-joined at T225, Cellpose cut its
#: neighbour 116 in half (1762 -> 824 um3) and the division detector took the free half
#: (825) as 123's second daughter; 116 is whole again at T227 (1713). The half sits closer
#: to 116 (4.7 um) than to 123 (13.5 um). Dry run over every saved run of the series:
#: this event and no other.
PIECE_MAX_NEIGHBOUR_KEEP = 0.7
PIECE_CONSERVATION = (0.85, 1.15)
PIECE_RECOVERY = (0.8, 1.2)
PIECE_MAX_DIST_UM = 12.0
PIECE_MIN_CONTINUATION = 0.6


def detach_neighbour_pieces(
    tracks_dict: dict[int, list[Nucleus]],
    *,
    voxel_xy_um: float,
    voxel_z_um: float | None = None,
) -> list[tuple[int, int, int]]:
    """Undo a division P -> {A, C} at t where C is a piece a neighbour H lost that frame.

    H keeps at most ``PIECE_MAX_NEIGHBOUR_KEEP`` of its volume at t, H + C conserve it,
    H recovers at t+1, C lies within ``PIECE_MAX_DIST_UM`` of H and closer to H than to P,
    and A carries at least ``PIECE_MIN_CONTINUATION`` of P (a daughter carries about half).
    C is detached and A absorbed into P. Returns ``[(A, P, t)]`` for the written masks.
    """
    from .bead_filter import absorb_track

    if not tracks_dict or not math.isfinite(voxel_xy_um) or voxel_xy_um <= 0:
        return []
    vz = voxel_xy_um if voxel_z_um is None or not math.isfinite(voxel_z_um) or voxel_z_um <= 0 else voxel_z_um
    scale = np.asarray([vz, voxel_xy_um, voxel_xy_um], dtype=float)

    def pos(n: Nucleus) -> np.ndarray:
        return np.asarray(n.centroid, dtype=float) * scale

    def vol(n: Nucleus) -> float:
        v = float(getattr(n, "volume_um3", 0.0) or 0.0)
        return v if math.isfinite(v) and v > 0 else 0.0

    ordered = {int(t): sorted(ns, key=lambda n: int(n.timepoint)) for t, ns in tracks_dict.items() if ns}
    at: dict[int, dict[int, Nucleus]] = {}
    for tid, ns in ordered.items():
        for n in ns:
            at.setdefault(int(n.timepoint), {})[tid] = n

    # The neighbours at t - 1 near a point, from a KD-tree per frame (a superset of the distance
    # gate, re-checked exactly below): scanning every track of the frame for every division was
    # quadratic in the nuclei a frame.
    near_cache: dict[int, tuple[list[int], cKDTree | None]] = {}

    def neighbours(t: int, point: np.ndarray) -> list[int]:
        if t not in near_cache:
            ids = list(at.get(t, {}))
            points = np.array([pos(at[t][h]) for h in ids], dtype=float).reshape(-1, 3)
            near_cache[t] = (ids, cKDTree(points) if ids else None)
        ids, tree = near_cache[t]
        if tree is None:
            return []
        reach = PIECE_MAX_DIST_UM * (1 + 1e-9) + 1e-9
        return [ids[k] for k in sorted(tree.query_ball_point(point, reach))]

    plans = []
    for p, ns in ordered.items():
        kids = sorted({int(k) for n in ns for k in (getattr(n, "children_ids", None) or []) if int(k) in ordered})
        if len(kids) != 2:
            continue
        t = min(int(ordered[k][0].timepoint) for k in kids)
        parent = at.get(t - 1, {}).get(p)
        # A division in the strict sense: both children born at t, the parent over at t - 1.
        if any(int(ordered[k][0].timepoint) != t for k in kids) or int(ns[-1].timepoint) != t - 1:
            continue
        if parent is None or vol(parent) <= 0:
            continue
        found = []
        for piece, cont in ((kids[0], kids[1]), (kids[1], kids[0])):
            c, a = ordered[piece][0], ordered[cont][0]
            if vol(a) < PIECE_MIN_CONTINUATION * vol(parent):
                continue
            hosts = []
            for h in neighbours(t - 1, pos(c)):
                before = at[t - 1][h]
                now, after = at.get(t, {}).get(h), at.get(t + 1, {}).get(h)
                if h in (p, piece, cont) or now is None or after is None or vol(before) <= 0:
                    continue
                if vol(now) / vol(before) > PIECE_MAX_NEIGHBOUR_KEEP:
                    continue
                if not PIECE_CONSERVATION[0] <= (vol(now) + vol(c)) / vol(before) <= PIECE_CONSERVATION[1]:
                    continue
                if not PIECE_RECOVERY[0] <= vol(after) / vol(before) <= PIECE_RECOVERY[1]:
                    continue
                to_h, to_p = float(np.linalg.norm(pos(c) - pos(before))), float(np.linalg.norm(pos(c) - pos(parent)))
                if to_h <= PIECE_MAX_DIST_UM and to_h < to_p:
                    hosts.append(h)
            if len(hosts) == 1:
                found.append((t, p, cont, piece, hosts[0]))
        if len(found) == 1:
            plans.append(found[0])

    moves: list[tuple[int, int, int]] = []
    for t, p, cont, piece, h in plans:
        if any(x not in tracks_dict for x in (p, cont, piece)):
            continue
        for n in tracks_dict[p]:
            if getattr(n, "children_ids", None):
                n.children_ids = [k for k in n.children_ids if k != piece]
        first = min(tracks_dict[piece], key=lambda n: int(n.timepoint))
        first.parent_id = None
        first.parent_object_number = None
        first.parent_image_number = None
        moves.append((cont, p, absorb_track(tracks_dict, p, cont)))
        logger.info("T%d: %s is a piece of neighbour %s, not a daughter -- %s continues %s", t, piece, h, cont, p)
    return moves
