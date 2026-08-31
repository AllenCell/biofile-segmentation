"""Pure tracking-QC diagnostics: per-instance cost terms, candidates, failure modes.

This module is the **floor** of the LLM-grade lineage QC export (plan
``docs/plans/lineage-tracking-qc-diagnostics.md`` §5.1 + §6). It reconstructs,
per tracked-object instance (``track_id`` × ``timepoint``), the numbers an LLM
needs to say *which knob caused a mislabeled track*:

- velocity from the persisted displacement,
- the neighbor candidate set inside the tracking search radius (KD-tree),
- a proxy IoU (centroid-distance + volume-similarity, no mask I/O),
- every term of the tracking cost function for the chosen link, and
- a heuristic **failure-mode label** + a one-line reason naming the knob to tune.

It is deliberately **PURE**: no mask / DuckDB / GPU / subprocess imports. The
only array work is a small CPU spatial index (``scipy.spatial.cKDTree`` over the
previous frame's candidate centroids); it uses NumPy directly because cKDTree
requires host arrays — ``get_array_module()`` would hand it a CuPy array on GPU
hosts and raise. The impure glue (config snapshot, true-IoU from masks, optional
dump) lives in ``track_diagnostics_io`` so this module stays unit-testable on CI
without a GPU or a DuckDB / mask store.

The cost formula mirrors
``bfs2.tracking.cost_functions.build_overlap_cost_matrix``::

    cost = distance / search_radius
         + dist_weight  * (1 - IoU)
         + size_weight  * |area_prev - area_curr| / max(area_prev, area_curr)
         + motion_weight * motion_distance / search_radius
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "InstanceDiagnostics",
    "LinkCostTerms",
    "TrackingConfigSnapshot",
    "build_instance_diagnostics",
    "classify_failure_mode",
    "compute_velocity",
    "enumerate_candidates",
    "proxy_iou",
    "reconstruct_cost_terms",
    "summarize_failure_modes",
]


# --------------------------------------------------------------------------- #
# Dataclasses (asdict-serializable contracts shared with the impure consumers) #
# --------------------------------------------------------------------------- #
@dataclass
class TrackingConfigSnapshot:
    """The tracking parameters that produced a run, snapshotted for the export.

    Mirrors the knobs in
    :class:`bfs2.config.parameter_schema.TrackingParameters` that drive the
    overlap cost function + plausibility gates + mitosis detection, plus the
    ``frame_interval_min`` used to turn displacement into velocity. Built by the
    impure ``track_diagnostics_io.load_tracking_config_snapshot``; consumed here
    purely. ``search_radius_source`` is ``"config"`` for an explicit numeric
    radius or ``"auto"`` when it was resolved by ``estimate_search_radius``.
    """

    search_radius: float
    search_radius_source: str = "config"  # "config" | "auto"
    dist_weight: float = 0.03
    size_weight: float = 0.0
    motion_weight: float = 0.0
    cost_threshold: float = 1.0
    min_overlap_fraction: float = 0.05
    max_jump_factor: float = 1.8
    max_z_step: float = 6.0
    z_scale: float = 1.0
    frame_interval_min: float = 5.0
    # Mitosis fields (used by the split/merge heuristics' reasons).
    mitosis_cost_threshold: float = 0.7
    daughter_max_distance_factor: float = 2.0
    daughter_volume_ratio_max: float = 2.5


@dataclass
class LinkCostTerms:
    """The four additive terms of the tracking cost for a chosen link + total.

    ``dominant_term`` names which of ``{"distance", "iou", "size", "motion"}``
    contributed the most to ``total_cost`` so the LLM can point at the weight to
    tune. For an all-zero cost the dominant term is ``"distance"`` (the primary
    signal), matching the cost formula where distance is never weight-gated.
    """

    distance_term: float
    iou_term: float
    size_term: float
    motion_term: float
    total_cost: float
    dominant_term: str


@dataclass
class InstanceDiagnostics:
    """Per-(track_id, timepoint) diagnostics for one tracked object instance."""

    track_id: int
    timepoint: int
    object_id: int | None
    predicted_class: str | None
    class_probability: float | None
    centroid_x: float | None
    centroid_y: float | None
    centroid_z: float | None
    displacement: float | None
    velocity: float | None
    prev_track_id: int | None
    iou_with_prev: float | None
    iou_source: str  # "proxy" | "mask" | "dump"
    candidate_track_ids: list[int] = field(default_factory=list)
    candidate_object_ids: list[int] = field(default_factory=list)
    n_candidates: int = 0
    best_alt_cost: float | None = None
    search_radius_used: float | None = None
    cost: LinkCostTerms | None = None
    failure_mode: str = "none"
    failure_reason: str = ""


# --------------------------------------------------------------------------- #
# Pure functions                                                              #
# --------------------------------------------------------------------------- #
def compute_velocity(displacement: float | None, interval_min: float | None) -> float | None:
    """Return velocity (µm/min) = ``displacement`` (µm) / ``interval_min`` (min).

    Returns ``None`` when displacement is unknown or the interval is unusable
    (``None`` / non-positive), so a missing frame interval never yields a bogus
    or divide-by-zero velocity.
    """
    if displacement is None or interval_min is None:
        return None
    interval = float(interval_min)
    if interval <= 0:
        return None
    return float(displacement) / interval


def enumerate_candidates(
    curr_xyz: Sequence[float],
    prev_points: Sequence[Sequence[float]],
    prev_ids: Sequence[int],
    search_radius: float,
    z_scale: float = 1.0,
) -> tuple[list[int], list[float]]:
    """Return ``(ids, distances)`` for the previous-frame points within ``search_radius``.

    Builds a KD-tree on the anisotropy-corrected previous centroids and queries
    the (also z-scaled) current centroid, gating by ``search_radius`` — the same
    distance metric the tracker uses (z multiplied by ``z_scale`` so a physical
    radius is honored on anisotropic volumes; ``cost_functions`` scales the z
    diff identically). Centroids are ordered ``(x, y, z)``. Results are sorted by
    ascending distance and ``ids`` aligns with ``distances``. An empty
    ``prev_points`` (no previous frame) yields ``([], [])``.
    """
    if len(prev_points) == 0 or search_radius <= 0:
        return [], []
    if len(prev_points) != len(prev_ids):
        raise ValueError(
            f"prev_points has {len(prev_points)} rows but prev_ids has {len(prev_ids)}; they must align 1:1."
        )

    # NumPy (not get_array_module): scipy.spatial.cKDTree requires host arrays —
    # a CuPy array from a GPU host would raise. This is a small CPU-only index.
    import numpy as np
    from scipy.spatial import cKDTree

    scale = np.asarray([1.0, 1.0, float(z_scale)], dtype=float)
    pts = np.asarray(prev_points, dtype=float) * scale
    query = np.asarray(curr_xyz, dtype=float) * scale

    tree = cKDTree(pts)
    idx = tree.query_ball_point(query, r=float(search_radius))
    if not idx:
        return [], []

    diffs = pts[idx] - query
    dists = np.sqrt((diffs * diffs).sum(axis=1))
    order = np.argsort(dists)

    ids_arr = [int(prev_ids[i]) for i in idx]
    ids = [ids_arr[int(o)] for o in order]
    distances = [float(dists[int(o)]) for o in order]
    return ids, distances


def proxy_iou(vol_a: float | None, vol_b: float | None, distance: float, mean_radius: float) -> float:
    """Estimate IoU ∈ [0, 1] from centroid distance + volume similarity (no masks).

    Closed form, two factors multiplied:

    - **overlap factor** ``max(0, 1 - distance / (2·mean_radius))`` — two spheres
      of radius ``mean_radius`` stop overlapping once their centers are ``2r``
      apart, so this is 1 at zero distance and decays linearly to 0 at ``2r``.
    - **size-similarity factor** ``min(vol_a, vol_b) / max(vol_a, vol_b)`` — 1 for
      equal volumes, →0 as they diverge (a tiny object can't fully overlap a big
      one even when concentric).

    The product is monotonically ↓ in ``distance`` and ↑ in volume similarity, in
    [0, 1]. ``mean_radius<=0`` (no scale) or a missing volume falls back to the
    overlap factor alone / a volume factor of 1 respectively. Used as the default
    IoU when a true mask IoU or a tracking-phase dump is unavailable.
    """
    if mean_radius <= 0:
        overlap = 1.0 if distance <= 0 else 0.0
    else:
        overlap = max(0.0, 1.0 - float(distance) / (2.0 * float(mean_radius)))

    if vol_a is None or vol_b is None:
        size_factor = 1.0
    else:
        a = float(vol_a)
        b = float(vol_b)
        hi = max(a, b)
        size_factor = (min(a, b) / hi) if hi > 0 else 1.0

    return max(0.0, min(1.0, overlap * size_factor))


def reconstruct_cost_terms(
    distance: float,
    iou: float,
    area_prev: float | None,
    area_curr: float | None,
    motion_distance: float | None,
    cfg: TrackingConfigSnapshot,
) -> LinkCostTerms:
    """Reconstruct the four cost terms + total for a link using the run's weights.

    Exact ``build_overlap_cost_matrix`` formula::

        distance_term = distance / search_radius
        iou_term      = dist_weight * (1 - IoU)
        size_term     = size_weight * |area_prev - area_curr| / max(area_prev, area_curr)
        motion_term   = motion_weight * motion_distance / search_radius
        total_cost    = distance_term + iou_term + size_term + motion_term

    ``dominant_term`` is the largest of the four (ties / all-zero break to
    ``"distance"``, the un-gated primary signal). Missing areas / motion zero out
    the corresponding term.
    """
    radius = max(float(cfg.search_radius), 1e-6)

    distance_term = float(distance) / radius
    iou_term = float(cfg.dist_weight) * (1.0 - float(iou))

    if area_prev is None or area_curr is None:
        size_term = 0.0
    else:
        ap = float(area_prev)
        ac = float(area_curr)
        denom = max(ap, ac)
        size_term = float(cfg.size_weight) * (abs(ap - ac) / denom) if denom > 0 else 0.0

    if motion_distance is None:
        motion_term = 0.0
    else:
        motion_term = float(cfg.motion_weight) * float(motion_distance) / radius

    total = distance_term + iou_term + size_term + motion_term

    terms = {
        "distance": distance_term,
        "iou": iou_term,
        "size": size_term,
        "motion": motion_term,
    }
    # max() over (value, priority) so an all-zero / tie resolves to "distance"
    # (the un-gated primary signal), regardless of dict iteration order.
    priority = {"distance": 3, "iou": 2, "size": 1, "motion": 0}
    dominant = max(terms, key=lambda k: (terms[k], priority[k]))

    return LinkCostTerms(
        distance_term=distance_term,
        iou_term=iou_term,
        size_term=size_term,
        motion_term=motion_term,
        total_cost=total,
        dominant_term=dominant,
    )


def classify_failure_mode(
    inst: InstanceDiagnostics,
    ctx: Mapping[str, Any],
    cfg: TrackingConfigSnapshot,
) -> tuple[str, str]:
    """Heuristically label an instance's likely tracking failure mode + reason (§6).

    ``ctx`` carries the comparison signals the bare instance lacks:

    - ``track_median_volume`` — the instance's track median volume (µm³),
    - ``volume`` — this instance's volume (µm³),
    - ``prev_n_candidates`` — candidate count one frame earlier (merge signal),
    - ``is_continuation`` — instance starts a single-child relabel link,
    - ``conservation_direction`` — ``"low"``/``"high"`` if its parent is a
      conservation violation, else ``None``,
    - ``new_short_track_nearby`` — a new short-lived track appeared adjacent
      (split signal),
    - ``delta_z`` — |Δz| from the previous instance (gate signal).

    Returns ``(mode, reason)`` where ``reason`` names the knob to tune. Checked in
    priority order (the most specific / actionable first); ``("none", "")`` when
    nothing trips.
    """
    vol = ctx.get("volume")
    median = ctx.get("track_median_volume")
    prev_n = ctx.get("prev_n_candidates")
    cost = inst.cost

    # 1. volume-conservation violation (parent flagged off-band by the report).
    direction = ctx.get("conservation_direction")
    if direction in ("low", "high"):
        return (
            "volume_conservation_violation",
            "(D1+D2)/parent off-band → division miscalled; check mitosis volume gates "
            f"(daughter_volume_ratio_max={cfg.daughter_volume_ratio_max:g})",
        )

    # 2. continuation-relabel: a single-child link, esp. with a frame gap.
    if ctx.get("is_continuation"):
        return (
            "continuation_relabel",
            "track id relabel → search radius too small / enable gap closing (track_max_gap_length)",
        )

    # 3. merge / under-segmentation: volume spike + a previous candidate lost.
    if (
        vol is not None
        and median is not None
        and float(median) > 0
        and float(vol) > 1.5 * float(median)
        and prev_n is not None
        and int(prev_n) >= 2
        and inst.n_candidates <= 1
    ):
        return (
            "merge_undersegmentation",
            "volume spike + neighbor lost → raise track_size_weight, check segmentation merge",
        )

    # 4. split / over-segmentation: sharp volume drop + a new short track nearby.
    if (
        vol is not None
        and median is not None
        and float(median) > 0
        and float(vol) < 0.5 * float(median)
        and ctx.get("new_short_track_nearby")
    ):
        return (
            "split_oversegmentation",
            "fragmentation → check min_overlap_fraction, mitosis thresholds",
        )

    # 5. gate violation: displacement near the max-jump gate, or Δz near max_z_step.
    base_jump = cfg.search_radius
    if (
        inst.displacement is not None
        and base_jump > 0
        and float(inst.displacement) >= 0.9 * cfg.max_jump_factor * base_jump
    ):
        return (
            "gate_violation",
            "near hard gate → loosen track_max_jump_factor / track_max_z_step",
        )
    delta_z = ctx.get("delta_z")
    if delta_z is not None and cfg.max_z_step > 0 and abs(float(delta_z)) >= 0.9 * cfg.max_z_step:
        return (
            "gate_violation",
            "near hard gate → loosen track_max_jump_factor / track_max_z_step",
        )

    # 6. ambiguous candidates: >=2 in radius with a near-tie alternative cost.
    if (
        inst.n_candidates >= 2
        and cost is not None
        and inst.best_alt_cost is not None
        and abs(float(inst.best_alt_cost) - float(cost.total_cost)) < 0.1
    ):
        return (
            "ambiguous_candidates",
            "near-tie linking → search radius too large or dist_weight too low",
        )

    # 7. weak link: the reconstructed total cost is near the threshold.
    if cost is not None and cfg.cost_threshold > 0 and float(cost.total_cost) > 0.8 * cfg.cost_threshold:
        return (
            "weak_link_high_cost",
            f"link barely survived; dominant term = {cost.dominant_term} → tune its weight",
        )

    return ("none", "")


def build_instance_diagnostics(
    rows: Sequence[Mapping[str, Any]],
    graph: Mapping[int, Sequence[int]],
    time_spans: Mapping[int, tuple[int, int]],
    cfg: TrackingConfigSnapshot,
    *,
    iou_fn: Callable[[int, int], float | None] | None = None,
    dump: Mapping[tuple[int, int], Mapping[str, Any]] | None = None,
) -> list[InstanceDiagnostics]:
    """Assemble per-instance diagnostics from per-(track, t) records + the lineage.

    ``rows`` are per-instance records (dicts/namedtuples) with keys
    ``track_id``, ``timepoint`` and, when available, ``object_id``,
    ``centroid_x/y/z``, ``volume_um3``, ``predicted_class``, ``confidence``,
    ``trk_displacement``. ``graph`` is the ``{child: [parents]}`` lineage (to
    resolve ``prev_track_id`` at a relabel boundary and continuation flags);
    ``time_spans`` is ``{track_id: (t0, t1)}``.

    IoU source preference (plan §2): the optional ``dump`` (keyed ``(track_id, t)``,
    from the tracking-phase parquet) is used verbatim when present; else the
    injected ``iou_fn(track_id, t)`` (true mask IoU) when supplied; else the pure
    :func:`proxy_iou`. ``iou_source`` records which path was taken.

    Candidates are the previous frame's instances within
    :class:`TrackingConfigSnapshot.search_radius` (via :func:`enumerate_candidates`),
    cost terms via :func:`reconstruct_cost_terms`, and a failure-mode label via
    :func:`classify_failure_mode`. Stays mask-free — masks reach this function
    only through the injected ``iou_fn``.
    """
    dump = dump or {}
    # Build single-child continuation set (parent -> sole child) so a child that
    # continues a relabel can be flagged. graph is {child: [parents]}.
    children: dict[int, list[int]] = {}
    for child, parents in graph.items():
        for p in parents:
            children.setdefault(int(p), []).append(int(child))
    continuation_children: set[int] = {kids[0] for kids in children.values() if len(kids) == 1}

    # Index rows by track and by (track, timepoint), keeping per-track time order.
    by_track: dict[int, list[dict[str, Any]]] = {}
    for raw in rows:
        rec = dict(raw)
        tid = int(rec["track_id"])
        rec["track_id"] = tid
        rec["timepoint"] = int(rec["timepoint"])
        by_track.setdefault(tid, []).append(rec)
    for recs in by_track.values():
        recs.sort(key=lambda r: r["timepoint"])

    # All instances at each timepoint (for candidate KD-tree on the previous frame).
    by_timepoint: dict[int, list[dict[str, Any]]] = {}
    for recs in by_track.values():
        for rec in recs:
            by_timepoint.setdefault(rec["timepoint"], []).append(rec)

    # Per-track median volume for the merge/split heuristics.
    track_median_volume: dict[int, float | None] = {}
    for tid, recs in by_track.items():
        vols = sorted(float(r["volume_um3"]) for r in recs if r.get("volume_um3") is not None)
        if vols:
            mid = len(vols) // 2
            track_median_volume[tid] = vols[mid] if len(vols) % 2 else 0.5 * (vols[mid - 1] + vols[mid])
        else:
            track_median_volume[tid] = None

    # Conservation flags are reconstructed by the report layer; here we only know
    # continuation. Short-lived tracks (span <= 2) used for the split heuristic.
    short_tracks = {tid for tid, span in _as_spans(time_spans).items() if (span[1] - span[0]) <= 1}

    # Precompute each instance's (x, y, z) ONCE — it was previously recomputed for
    # every previous-frame neighbor of every instance (~O(instances x frame size),
    # ~39M _xyz calls on a 78k-instance scene). Stored on the private record copy.
    for recs in by_track.values():
        for rec in recs:
            rec["_xyz"] = _xyz(rec)

    # Per-timepoint spatial index built ONCE per timepoint (not per instance): all
    # instances at time t query the SAME previous-frame KD-tree + centroid arrays,
    # so building it inside the loop rebuilt the identical scipy cKDTree ~157k times
    # (once in the main body + once in the prev-candidate-count) instead of ~300.
    # Each entry is (tree, scaled_pts, track_ids, object_ids, {track_id: volume}).
    import numpy as np
    from scipy.spatial import cKDTree

    radius = float(cfg.search_radius)
    scale = np.asarray([1.0, 1.0, float(cfg.z_scale)], dtype=float)
    frame_index: dict[int, tuple] = {}
    for t, recs_t in by_timepoint.items():
        pts, tids, oids, vols = [], [], [], []
        for r in recs_t:
            p = r["_xyz"]
            if p is None:
                continue
            pts.append(p)
            tids.append(r["track_id"])
            oids.append(r.get("object_id"))
            vols.append(_as_float(r.get("volume_um3")))
        if pts:
            arr = np.asarray(pts, dtype=float) * scale
            # Look-ups by track id. object-id: last wins (matches the original
            # per-frame dict-comprehension). volume: first wins (matches the
            # original loop-with-break) — differs only on a duplicate track id in
            # one frame, which real tracks never have (one instance per timepoint).
            vol_by_track: dict[int, float | None] = {}
            for k, v in zip(tids, vols, strict=False):
                vol_by_track.setdefault(k, v)
            frame_index[t] = (cKDTree(arr), arr, tids, vol_by_track, dict(zip(tids, oids, strict=False)))

    def _candidates_at(t_prev: int, curr_xyz, exclude_tid: int):
        """Neighbors within ``radius`` at ``t_prev``, excluding ``exclude_tid``.

        Returns distance-sorted ``(ids, distances, obj_ids)`` from the precomputed
        per-timepoint index — the same metric as :func:`enumerate_candidates`
        (z-anisotropy corrected), with the chosen link's own track filtered out.
        """
        fi = frame_index.get(t_prev)
        if curr_xyz is None or fi is None or radius <= 0:
            return [], [], []
        tree, arr, tids, _vols, obj_by_track = fi
        query = np.asarray(curr_xyz, dtype=float) * scale
        hit = [i for i in tree.query_ball_point(query, r=radius) if tids[i] != exclude_tid]
        if not hit:
            return [], [], []
        diffs = arr[hit] - query
        dists = np.sqrt((diffs * diffs).sum(axis=1))
        order = np.argsort(dists)
        ids = [int(tids[hit[o]]) for o in order]
        distances = [float(dists[o]) for o in order]
        obj_ids = [_as_int(obj_by_track.get(i_id)) for i_id in ids]
        return ids, distances, obj_ids

    diags: list[InstanceDiagnostics] = []
    for tid in sorted(by_track):
        recs = by_track[tid]
        for i, rec in enumerate(recs):
            t = rec["timepoint"]
            prev_rec = recs[i - 1] if i > 0 else None
            prev_track_id = tid if prev_rec is not None else _first_parent(graph, tid)

            displacement = _as_float(rec.get("trk_displacement"))
            velocity = compute_velocity(displacement, cfg.frame_interval_min)

            curr_xyz = rec["_xyz"]
            cand_ids, cand_distances, cand_obj_ids = _candidates_at(t - 1, curr_xyz, tid)

            # Chosen-link distance is to the track's OWN previous-timepoint instance
            # (the actual predecessor), not the nearest other-track neighbor.
            link_distance = _link_distance(curr_xyz, prev_rec["_xyz"], cfg.z_scale) if prev_rec else None

            # IoU: dump > injected mask IoU > proxy.
            iou, iou_source = _resolve_iou(tid, t, rec, prev_rec, link_distance, cfg, dump, iou_fn)

            cost = reconstruct_cost_terms(
                distance=link_distance if link_distance is not None else (displacement or 0.0),
                iou=iou,
                area_prev=_as_float(prev_rec.get("volume_um3")) if prev_rec else None,
                area_curr=_as_float(rec.get("volume_um3")),
                motion_distance=None,
                cfg=cfg,
            )
            prev_vol_lookup = frame_index[t - 1][3] if (t - 1) in frame_index else {}
            best_alt_cost = _best_alt_cost(cand_distances, rec, prev_vol_lookup, cand_ids, cfg)

            inst = InstanceDiagnostics(
                track_id=tid,
                timepoint=t,
                object_id=_as_int(rec.get("object_id")),
                predicted_class=_as_str(rec.get("predicted_class")),
                class_probability=_as_float(rec.get("confidence")),
                centroid_x=_as_float(rec.get("centroid_x")),
                centroid_y=_as_float(rec.get("centroid_y")),
                centroid_z=_as_float(rec.get("centroid_z")),
                displacement=displacement,
                velocity=velocity,
                prev_track_id=prev_track_id,
                iou_with_prev=iou,
                iou_source=iou_source,
                candidate_track_ids=cand_ids,
                candidate_object_ids=cand_obj_ids,
                n_candidates=len(cand_ids),
                best_alt_cost=best_alt_cost,
                search_radius_used=radius,
                cost=cost,
            )

            # Candidate count one frame earlier (merge signal: >=2 prev -> 1
            # survivor); None when there is no predecessor or it lacks a centroid.
            if prev_rec is not None and prev_rec["_xyz"] is not None:
                prev_n_candidates = len(
                    _candidates_at(prev_rec["timepoint"] - 1, prev_rec["_xyz"], prev_rec["track_id"])[0]
                )
            else:
                prev_n_candidates = None

            ctx = {
                "volume": _as_float(rec.get("volume_um3")),
                "track_median_volume": track_median_volume.get(tid),
                "prev_n_candidates": prev_n_candidates,
                "is_continuation": (tid in continuation_children and i == 0),
                "conservation_direction": rec.get("conservation_direction"),
                "new_short_track_nearby": any(c in short_tracks and c != tid for c in cand_ids),
                "delta_z": _delta_z(rec, prev_rec),
            }
            inst.failure_mode, inst.failure_reason = classify_failure_mode(inst, ctx, cfg)
            diags.append(inst)

    return diags


def summarize_failure_modes(diags: Sequence[InstanceDiagnostics]) -> dict[str, int]:
    """Count instances per ``failure_mode`` (e.g. ``{"none": 12, "weak_link_high_cost": 3}``)."""
    return dict(Counter(d.failure_mode for d in diags))


# --------------------------------------------------------------------------- #
# Internal helpers (pure)                                                     #
# --------------------------------------------------------------------------- #
def _as_spans(time_spans: Mapping[int, tuple[int, int]]) -> dict[int, tuple[int, int]]:
    return {int(k): (int(v[0]), int(v[1])) for k, v in (time_spans or {}).items()}


def _first_parent(graph: Mapping[int, Sequence[int]], track_id: int) -> int | None:
    parents = graph.get(track_id) or graph.get(int(track_id))
    if not parents:
        return None
    return int(parents[0])


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_str(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value)
    return s if s else None


def _xyz(rec: Mapping[str, Any]) -> list[float] | None:
    x = _as_float(rec.get("centroid_x"))
    y = _as_float(rec.get("centroid_y"))
    z = _as_float(rec.get("centroid_z"))
    if x is None or y is None or z is None:
        return None
    return [x, y, z]


def _link_distance(
    curr_xyz: Sequence[float] | None,
    prev_xyz: Sequence[float] | None,
    z_scale: float = 1.0,
) -> float | None:
    """Z-scaled centroid distance between two ``(x, y, z)`` points (``None`` if either missing).

    Uses the same anisotropy correction as :func:`enumerate_candidates` (z diff
    multiplied by ``z_scale``) so the chosen-link distance is comparable to the
    candidate distances and to the tracker's own metric.
    """
    if curr_xyz is None or prev_xyz is None:
        return None
    dx = float(curr_xyz[0]) - float(prev_xyz[0])
    dy = float(curr_xyz[1]) - float(prev_xyz[1])
    dz = (float(curr_xyz[2]) - float(prev_xyz[2])) * float(z_scale)
    return float((dx * dx + dy * dy + dz * dz) ** 0.5)


def _resolve_iou(
    track_id: int,
    timepoint: int,
    rec: Mapping[str, Any],
    prev_rec: Mapping[str, Any] | None,
    link_distance: float | None,
    cfg: TrackingConfigSnapshot,
    dump: Mapping[tuple[int, int], Mapping[str, Any]],
    iou_fn: Callable[[int, int], float | None] | None,
) -> tuple[float, str]:
    """Pick IoU by preference dump > injected mask IoU > proxy; return ``(iou, source)``."""
    key = (int(track_id), int(timepoint))
    if key in dump and dump[key].get("iou") is not None:
        return float(dump[key]["iou"]), "dump"

    if iou_fn is not None:
        val = iou_fn(int(track_id), int(timepoint))
        if val is not None:
            return float(val), "mask"

    # Proxy: distance to the previously-linked instance (the same track one frame
    # back), with a mean radius derived from the two volumes (sphere-equivalent).
    distance = link_distance if link_distance is not None else 0.0
    vol_prev = _as_float(prev_rec.get("volume_um3")) if prev_rec else None
    vol_curr = _as_float(rec.get("volume_um3"))
    mean_radius = _mean_sphere_radius(vol_prev, vol_curr)
    return proxy_iou(vol_prev, vol_curr, distance, mean_radius), "proxy"


def _mean_sphere_radius(vol_a: float | None, vol_b: float | None) -> float:
    """Sphere-equivalent radius from the mean of the two volumes (0 when unknown)."""
    vols = [v for v in (vol_a, vol_b) if v is not None and v > 0]
    if not vols:
        return 0.0
    mean_vol = sum(vols) / len(vols)
    # r = (3V / 4π)^(1/3)
    return (3.0 * mean_vol / (4.0 * 3.141592653589793)) ** (1.0 / 3.0)


def _best_alt_cost(
    cand_distances: Sequence[float],
    rec: Mapping[str, Any],
    vol_by_track: Mapping[int, float | None],
    cand_ids: Sequence[int],
    cfg: TrackingConfigSnapshot,
) -> float | None:
    """Reconstruct the cost of the best alternative (other-track) link.

    Candidates here are OTHER tracks in the previous frame (the chosen link's own
    predecessor is excluded upstream), distance-sorted; index 0 is the nearest
    alternative. ``vol_by_track`` maps each previous-frame track id to its volume.
    Returns ``None`` with no candidates. Uses a proxy IoU for the alternative (no
    per-pair mask IoU available here).
    """
    if len(cand_distances) < 1:
        return None
    vol_curr = _as_float(rec.get("volume_um3"))
    # The nearest alternative's volume, matched back through the candidate track id.
    vol_alt = vol_by_track.get(cand_ids[0])
    alt_dist = cand_distances[0]
    mean_radius = _mean_sphere_radius(vol_alt, vol_curr)
    alt_iou = proxy_iou(vol_alt, vol_curr, alt_dist, mean_radius)
    return reconstruct_cost_terms(alt_dist, alt_iou, vol_alt, vol_curr, None, cfg).total_cost


def _delta_z(rec: Mapping[str, Any], prev_rec: Mapping[str, Any] | None) -> float | None:
    """|Δz| in centroid_z between this instance and the previous (gate signal)."""
    if prev_rec is None:
        return None
    z0 = _as_float(prev_rec.get("centroid_z"))
    z1 = _as_float(rec.get("centroid_z"))
    if z0 is None or z1 is None:
        return None
    return z1 - z0
