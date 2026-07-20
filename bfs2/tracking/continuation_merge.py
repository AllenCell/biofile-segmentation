"""Continuation-relabel merging (a post-tracking lineage-cleanup pass).

The tracker's division detector sometimes records a single-child parent->child link — a
track that continues under a new id (a "continuation relabel"), which inflates the unique
track count and shows up as fragmentation in the lineage tree. This module merges only the
**high-confidence relabels** back into one track:

- small temporal gap (``max_gap`` frames),
- child/parent volume ratio near 1 (``[ratio_lo, ratio_hi]``), and
- the child's first centroid close to the parent's last centroid (``max_dist_um``).

A ratio near 0.5 is the signature of a division whose second daughter was lost/unsegmented,
NOT a relabel — those are **left alone** so real mitoses are preserved. Chains
(A->B->C) collapse to their earliest id via union-find. The logic here is pure (dicts in,
remap out) so it is unit-testable; :class:`~bfs2.tracking.nucleus_tracker.NucleusTracker`
applies the remap to its tracks + masks.
"""

from __future__ import annotations

import math

from bfs2.analytics.lineage_qc import find_continuation_links

Centroid = tuple[float, float, float]


def _dist_um(a: Centroid | None, b: Centroid | None, voxel_xy_um: float, voxel_z_um: float | None = None) -> float:
    """Euclidean centroid distance in micrometers, scaling z separately for anisotropy.

    Centroids are ``(z, y, x)`` voxel indices. ``voxel_z_um`` defaults to
    ``voxel_xy_um`` (isotropic) when not provided.
    """
    if not a or not b:
        return math.inf
    vz = voxel_xy_um if voxel_z_um is None else voxel_z_um
    dz = (a[0] - b[0]) * vz
    dy = (a[1] - b[1]) * voxel_xy_um
    dx = (a[2] - b[2]) * voxel_xy_um
    return math.sqrt(dz * dz + dy * dy + dx * dx)


def plan_continuation_merges(
    graph: dict[int, list[int]],
    spans: dict[int, tuple[int, int]],
    first_volumes: dict[int, float],
    last_volumes: dict[int, float],
    first_centroids: dict[int, Centroid],
    last_centroids: dict[int, Centroid],
    *,
    max_gap: int = 2,
    ratio_lo: float = 0.7,
    ratio_hi: float = 1.4,
    max_dist_um: float = 15.0,
    voxel_um: float = 0.145,
    voxel_z_um: float | None = None,
) -> tuple[dict[int, int], dict[str, int]]:
    """Return ``(remap, stats)`` for high-confidence continuation relabels.

    ``remap`` maps every merged child track id to the earliest (root) id of its chain;
    tracks that are not merged are absent from it. ``stats`` reports the link counts for
    logging/QC. Pure — no I/O, no tracker state.
    """
    links = find_continuation_links(graph, spans, first_volumes, last_volumes)

    accepted: list[tuple[int, int]] = []
    rej_gap = rej_ratio = rej_dist = 0
    for lk in links:
        if lk.gap_frames is None or lk.gap_frames > max_gap:
            rej_gap += 1
            continue
        if not (lk.volume_ratio and ratio_lo <= lk.volume_ratio <= ratio_hi):
            rej_ratio += 1
            continue
        d = _dist_um(
            last_centroids.get(lk.parent_track_id), first_centroids.get(lk.child_track_id), voxel_um, voxel_z_um
        )
        if d > max_dist_um:
            rej_dist += 1
            continue
        accepted.append((lk.parent_track_id, lk.child_track_id))

    # Union-find: attach each accepted child under the root of its parent so chains
    # (A->B->C) all resolve to A (the earliest track id).
    parent_of: dict[int, int] = {}

    def find(x: int) -> int:
        while x in parent_of:
            x = parent_of[x]
        return x

    for p, c in accepted:
        rp = find(p)
        if find(c) != rp:
            parent_of[c] = rp

    remap = {tid: find(tid) for tid in parent_of if find(tid) != tid}
    stats = {
        "continuation_links": len(links),
        "merged": len(remap),
        "rejected_gap": rej_gap,
        "rejected_ratio": rej_ratio,
        "rejected_dist": rej_dist,
    }
    return remap, stats
