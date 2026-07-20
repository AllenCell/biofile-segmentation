"""Unit tests for the pure tracking-QC diagnostics module.

Covers every public function in ``bfs2.analytics.track_diagnostics`` plus one
test per failure mode in :func:`classify_failure_mode` (plan §6).
"""

from __future__ import annotations

import pytest

from bfs2.analytics.track_diagnostics import (
    InstanceDiagnostics,
    LinkCostTerms,
    TrackingConfigSnapshot,
    _link_distance,
    build_instance_diagnostics,
    classify_failure_mode,
    compute_velocity,
    enumerate_candidates,
    proxy_iou,
    reconstruct_cost_terms,
    summarize_failure_modes,
)


def _cfg(**kw) -> TrackingConfigSnapshot:
    base = {"search_radius": 10.0, "dist_weight": 0.03, "frame_interval_min": 5.0}
    base.update(kw)
    return TrackingConfigSnapshot(**base)


def _inst(**kw) -> InstanceDiagnostics:
    base = {
        "track_id": 1,
        "timepoint": 1,
        "object_id": 1,
        "predicted_class": None,
        "class_probability": None,
        "centroid_x": 0.0,
        "centroid_y": 0.0,
        "centroid_z": 0.0,
        "displacement": None,
        "velocity": None,
        "prev_track_id": None,
        "iou_with_prev": 0.5,
        "iou_source": "proxy",
    }
    base.update(kw)
    return InstanceDiagnostics(**base)


# --------------------------------------------------------------------------- #
# compute_velocity                                                            #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_compute_velocity_divides_displacement_by_interval():
    assert compute_velocity(10.0, 5.0) == pytest.approx(2.0)


@pytest.mark.unit
def test_compute_velocity_none_inputs_return_none():
    assert compute_velocity(None, 5.0) is None
    assert compute_velocity(10.0, None) is None


@pytest.mark.unit
def test_compute_velocity_nonpositive_interval_returns_none():
    assert compute_velocity(10.0, 0.0) is None
    assert compute_velocity(10.0, -1.0) is None


# --------------------------------------------------------------------------- #
# enumerate_candidates                                                        #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_enumerate_candidates_gates_by_radius_and_sorts():
    curr = [0.0, 0.0, 0.0]
    prev_points = [[1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [100.0, 0.0, 0.0]]
    prev_ids = [10, 20, 30]
    ids, dists = enumerate_candidates(curr, prev_points, prev_ids, search_radius=5.0)
    assert ids == [10, 20]  # 30 is outside the radius
    assert dists == pytest.approx([1.0, 3.0])


@pytest.mark.unit
def test_enumerate_candidates_applies_z_anisotropy():
    curr = [0.0, 0.0, 0.0]
    # 4 voxels away in z; with z_scale=2 the physical distance is 8.
    prev_points = [[0.0, 0.0, 4.0]]
    prev_ids = [7]
    # Within radius 5 at z_scale=1 (dist 4), but excluded at z_scale=2 (dist 8).
    in_ids, _ = enumerate_candidates(curr, prev_points, prev_ids, 5.0, z_scale=1.0)
    out_ids, _ = enumerate_candidates(curr, prev_points, prev_ids, 5.0, z_scale=2.0)
    assert in_ids == [7]
    assert out_ids == []


@pytest.mark.unit
def test_enumerate_candidates_empty_prev_returns_empty():
    assert enumerate_candidates([0, 0, 0], [], [], 5.0) == ([], [])


@pytest.mark.unit
def test_enumerate_candidates_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="align"):
        enumerate_candidates([0, 0, 0], [[1, 0, 0]], [1, 2], 5.0)


# --------------------------------------------------------------------------- #
# proxy_iou                                                                   #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_proxy_iou_in_unit_interval():
    val = proxy_iou(100.0, 90.0, distance=2.0, mean_radius=5.0)
    assert 0.0 <= val <= 1.0


@pytest.mark.unit
def test_proxy_iou_monotonic_decreasing_in_distance():
    near = proxy_iou(100.0, 100.0, distance=1.0, mean_radius=5.0)
    far = proxy_iou(100.0, 100.0, distance=4.0, mean_radius=5.0)
    assert near > far


@pytest.mark.unit
def test_proxy_iou_increasing_in_volume_similarity():
    similar = proxy_iou(100.0, 100.0, distance=1.0, mean_radius=5.0)
    dissimilar = proxy_iou(100.0, 10.0, distance=1.0, mean_radius=5.0)
    assert similar > dissimilar


@pytest.mark.unit
def test_proxy_iou_zero_at_separation_2r():
    assert proxy_iou(100.0, 100.0, distance=10.0, mean_radius=5.0) == pytest.approx(0.0)


@pytest.mark.unit
def test_proxy_iou_zero_radius_and_missing_volume_fallbacks():
    # No scale: overlap is 1 only at zero distance, else 0.
    assert proxy_iou(100.0, 100.0, distance=0.0, mean_radius=0.0) == pytest.approx(1.0)
    assert proxy_iou(100.0, 100.0, distance=1.0, mean_radius=0.0) == pytest.approx(0.0)
    # Missing volume -> size factor 1, so just the overlap factor.
    assert proxy_iou(None, 100.0, distance=5.0, mean_radius=5.0) == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# reconstruct_cost_terms                                                      #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_reconstruct_cost_terms_matches_hand_formula():
    cfg = _cfg(search_radius=10.0, dist_weight=0.03, size_weight=0.1, motion_weight=0.2)
    terms = reconstruct_cost_terms(distance=5.0, iou=0.8, area_prev=100.0, area_curr=80.0, motion_distance=2.0, cfg=cfg)
    assert terms.distance_term == pytest.approx(5.0 / 10.0)
    assert terms.iou_term == pytest.approx(0.03 * (1 - 0.8))
    assert terms.size_term == pytest.approx(0.1 * (20.0 / 100.0))
    assert terms.motion_term == pytest.approx(0.2 * 2.0 / 10.0)
    assert terms.total_cost == pytest.approx(0.5 + 0.006 + 0.02 + 0.04)


@pytest.mark.unit
def test_reconstruct_cost_terms_dominant_is_distance_by_default():
    cfg = _cfg(search_radius=10.0)
    terms = reconstruct_cost_terms(5.0, 0.9, None, None, None, cfg)
    assert terms.dominant_term == "distance"
    assert terms.size_term == 0.0 and terms.motion_term == 0.0


@pytest.mark.unit
def test_reconstruct_cost_terms_dominant_picks_largest_term():
    cfg = _cfg(search_radius=100.0, dist_weight=5.0)  # tiny distance, huge iou weight
    terms = reconstruct_cost_terms(1.0, 0.0, None, None, None, cfg)
    assert terms.iou_term > terms.distance_term
    assert terms.dominant_term == "iou"


@pytest.mark.unit
def test_reconstruct_cost_terms_all_zero_breaks_to_distance():
    cfg = _cfg(search_radius=10.0, dist_weight=0.0)
    terms = reconstruct_cost_terms(0.0, 1.0, None, None, None, cfg)
    assert terms.total_cost == pytest.approx(0.0)
    assert terms.dominant_term == "distance"


# --------------------------------------------------------------------------- #
# classify_failure_mode — one test per mode                                   #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_classify_volume_conservation_violation():
    cfg = _cfg()
    inst = _inst(cost=reconstruct_cost_terms(1.0, 0.9, None, None, None, cfg))
    mode, reason = classify_failure_mode(inst, {"conservation_direction": "high"}, cfg)
    assert mode == "volume_conservation_violation"
    assert "division" in reason


@pytest.mark.unit
def test_classify_continuation_relabel():
    cfg = _cfg()
    inst = _inst(cost=reconstruct_cost_terms(1.0, 0.9, None, None, None, cfg))
    mode, reason = classify_failure_mode(inst, {"is_continuation": True}, cfg)
    assert mode == "continuation_relabel"
    assert "gap closing" in reason


@pytest.mark.unit
def test_classify_merge_undersegmentation():
    cfg = _cfg()
    inst = _inst(n_candidates=1, cost=reconstruct_cost_terms(1.0, 0.9, None, None, None, cfg))
    ctx = {"volume": 300.0, "track_median_volume": 100.0, "prev_n_candidates": 2}
    mode, reason = classify_failure_mode(inst, ctx, cfg)
    assert mode == "merge_undersegmentation"
    assert "track_size_weight" in reason


@pytest.mark.unit
def test_classify_split_oversegmentation():
    cfg = _cfg()
    inst = _inst(n_candidates=1, cost=reconstruct_cost_terms(1.0, 0.9, None, None, None, cfg))
    ctx = {"volume": 30.0, "track_median_volume": 100.0, "new_short_track_nearby": True}
    mode, reason = classify_failure_mode(inst, ctx, cfg)
    assert mode == "split_oversegmentation"
    assert "min_overlap_fraction" in reason


@pytest.mark.unit
def test_classify_gate_violation_displacement():
    cfg = _cfg(search_radius=10.0, max_jump_factor=1.8)
    # base jump = search_radius=10; threshold = 0.9 * 1.8 * 10 = 16.2
    inst = _inst(displacement=17.0, cost=reconstruct_cost_terms(1.0, 0.9, None, None, None, cfg))
    mode, reason = classify_failure_mode(inst, {}, cfg)
    assert mode == "gate_violation"
    assert "max_jump_factor" in reason


@pytest.mark.unit
def test_classify_gate_violation_delta_z():
    cfg = _cfg(max_z_step=6.0)
    inst = _inst(displacement=0.1, cost=reconstruct_cost_terms(0.0, 1.0, None, None, None, cfg))
    mode, _ = classify_failure_mode(inst, {"delta_z": 5.9}, cfg)
    assert mode == "gate_violation"


@pytest.mark.unit
def test_classify_ambiguous_candidates():
    cfg = _cfg(search_radius=10.0, cost_threshold=1.0)
    cost = reconstruct_cost_terms(1.0, 0.9, None, None, None, cfg)
    inst = _inst(n_candidates=2, best_alt_cost=cost.total_cost + 0.05, cost=cost)
    mode, reason = classify_failure_mode(inst, {}, cfg)
    assert mode == "ambiguous_candidates"
    assert "near-tie" in reason


@pytest.mark.unit
def test_classify_weak_link_high_cost():
    cfg = _cfg(search_radius=1.0, cost_threshold=1.0)  # distance 0.9 -> total 0.9 > 0.8
    cost = reconstruct_cost_terms(0.9, 1.0, None, None, None, cfg)
    inst = _inst(n_candidates=1, best_alt_cost=None, cost=cost)
    mode, reason = classify_failure_mode(inst, {}, cfg)
    assert mode == "weak_link_high_cost"
    assert "dominant term" in reason


@pytest.mark.unit
def test_classify_none_when_nothing_trips():
    cfg = _cfg(search_radius=10.0, cost_threshold=1.0)
    cost = reconstruct_cost_terms(0.5, 1.0, None, None, None, cfg)  # total 0.05, well under 0.8
    inst = _inst(displacement=1.0, n_candidates=1, cost=cost)
    mode, reason = classify_failure_mode(inst, {"volume": 100.0, "track_median_volume": 100.0}, cfg)
    assert mode == "none"
    assert reason == ""


# --------------------------------------------------------------------------- #
# _link_distance                                                              #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_link_distance_euclidean_without_scale():
    assert _link_distance([3.0, 4.0, 0.0], [0.0, 0.0, 0.0]) == pytest.approx(5.0)


@pytest.mark.unit
def test_link_distance_applies_z_scale():
    # z diff of 1 scaled by 2 -> contributes 2 to the distance.
    assert _link_distance([0.0, 0.0, 1.0], [0.0, 0.0, 0.0], z_scale=2.0) == pytest.approx(2.0)


@pytest.mark.unit
def test_link_distance_none_when_either_point_missing():
    assert _link_distance(None, [0.0, 0.0, 0.0]) is None
    assert _link_distance([0.0, 0.0, 0.0], None) is None


# --------------------------------------------------------------------------- #
# build_instance_diagnostics                                                  #
# --------------------------------------------------------------------------- #
def _rows() -> list[dict]:
    # Track 1 across t0..t2; track 2 a neighbor at t0..t1.
    return [
        {
            "track_id": 1,
            "timepoint": 0,
            "object_id": 101,
            "centroid_x": 0.0,
            "centroid_y": 0.0,
            "centroid_z": 0.0,
            "volume_um3": 100.0,
            "predicted_class": "interphase",
            "confidence": 0.9,
            "trk_displacement": None,
        },
        {
            "track_id": 1,
            "timepoint": 1,
            "object_id": 102,
            "centroid_x": 2.0,
            "centroid_y": 0.0,
            "centroid_z": 0.0,
            "volume_um3": 105.0,
            "predicted_class": "interphase",
            "confidence": 0.88,
            "trk_displacement": 2.0,
        },
        {
            "track_id": 1,
            "timepoint": 2,
            "object_id": 103,
            "centroid_x": 4.0,
            "centroid_y": 0.0,
            "centroid_z": 0.0,
            "volume_um3": 102.0,
            "predicted_class": "interphase",
            "confidence": 0.91,
            "trk_displacement": 2.0,
        },
        {
            "track_id": 2,
            "timepoint": 0,
            "object_id": 201,
            "centroid_x": 3.0,
            "centroid_y": 0.0,
            "centroid_z": 0.0,
            "volume_um3": 95.0,
            "predicted_class": "mitotic",
            "confidence": 0.7,
            "trk_displacement": None,
        },
        {
            "track_id": 2,
            "timepoint": 1,
            "object_id": 202,
            "centroid_x": 3.0,
            "centroid_y": 2.0,
            "centroid_z": 0.0,
            "volume_um3": 96.0,
            "predicted_class": "mitotic",
            "confidence": 0.72,
            "trk_displacement": 2.0,
        },
    ]


@pytest.mark.unit
def test_build_instance_diagnostics_end_to_end_proxy():
    cfg = _cfg(search_radius=10.0, frame_interval_min=5.0)
    graph: dict[int, list[int]] = {}
    spans = {1: (0, 2), 2: (0, 1)}
    diags = build_instance_diagnostics(_rows(), graph, spans, cfg)
    assert len(diags) == 5
    by_key = {(d.track_id, d.timepoint): d for d in diags}

    t1 = by_key[(1, 1)]
    assert t1.velocity == pytest.approx(2.0 / 5.0)
    assert t1.iou_source == "proxy"
    assert t1.cost is not None
    # Track 2 sits within radius at t0, so it is a candidate for track 1 at t1.
    assert 2 in t1.candidate_track_ids
    assert t1.object_id == 102
    # Chosen-link distance is to track 1's OWN predecessor (t0 at x=0 -> dist 2.0),
    # NOT the nearer other-track neighbor (track 2 at x=3 -> dist 1.0).
    assert t1.cost.distance_term == pytest.approx(2.0 / cfg.search_radius)
    # best_alt_cost reflects the nearest other-track neighbor (the alternative link).
    assert t1.best_alt_cost is not None
    # First instance of a track has no prior frame -> no displacement/velocity.
    assert by_key[(1, 0)].velocity is None


@pytest.mark.unit
def test_build_instance_diagnostics_candidate_object_ids_align_with_tracks():
    """Each candidate track id resolves to its previous-frame object id.

    Covers the per-timepoint candidate index: track 2 (object_id 201 at t0) is the
    sole in-radius alternative for track 1 at t1, so its object id must be carried
    through in candidate_object_ids alongside candidate_track_ids.
    """
    cfg = _cfg(search_radius=10.0, frame_interval_min=5.0)
    spans = {1: (0, 2), 2: (0, 1)}
    diags = build_instance_diagnostics(_rows(), {}, spans, cfg)
    t1 = {(d.track_id, d.timepoint): d for d in diags}[(1, 1)]
    assert t1.candidate_track_ids == [2]
    assert t1.candidate_object_ids == [201]
    assert t1.n_candidates == 1


@pytest.mark.unit
def test_build_instance_diagnostics_prefers_dump_then_mask():
    cfg = _cfg(search_radius=10.0)
    spans = {1: (0, 2), 2: (0, 1)}
    dump = {(1, 1): {"iou": 0.42}}
    calls: list[tuple[int, int]] = []

    def iou_fn(tid: int, t: int) -> float | None:
        calls.append((tid, t))
        return 0.99

    diags = build_instance_diagnostics(_rows(), {}, spans, cfg, iou_fn=iou_fn, dump=dump)
    by_key = {(d.track_id, d.timepoint): d for d in diags}
    # Dump wins for (1,1); iou_fn supplies the rest.
    assert by_key[(1, 1)].iou_with_prev == pytest.approx(0.42)
    assert by_key[(1, 1)].iou_source == "dump"
    assert by_key[(1, 2)].iou_with_prev == pytest.approx(0.99)
    assert by_key[(1, 2)].iou_source == "mask"
    assert (1, 1) not in calls  # dump short-circuits the mask fn


@pytest.mark.unit
def test_build_instance_diagnostics_resolves_prev_track_from_lineage():
    cfg = _cfg(search_radius=10.0)
    # Track 5 continues from parent 1 (single child) at its first frame.
    graph = {5: [1]}
    rows = [
        {
            "track_id": 1,
            "timepoint": 0,
            "object_id": 1,
            "centroid_x": 0.0,
            "centroid_y": 0.0,
            "centroid_z": 0.0,
            "volume_um3": 100.0,
        },
        {
            "track_id": 5,
            "timepoint": 1,
            "object_id": 2,
            "centroid_x": 1.0,
            "centroid_y": 0.0,
            "centroid_z": 0.0,
            "volume_um3": 100.0,
        },
    ]
    diags = build_instance_diagnostics(rows, graph, {1: (0, 0), 5: (1, 1)}, cfg)
    by_key = {(d.track_id, d.timepoint): d for d in diags}
    first_of_5 = by_key[(5, 1)]
    assert first_of_5.prev_track_id == 1
    assert first_of_5.failure_mode == "continuation_relabel"


# --------------------------------------------------------------------------- #
# summarize_failure_modes                                                     #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_summarize_failure_modes_counts_by_label():
    diags = [
        _inst(failure_mode="none"),
        _inst(failure_mode="none"),
        _inst(failure_mode="weak_link_high_cost"),
    ]
    assert summarize_failure_modes(diags) == {"none": 2, "weak_link_high_cost": 1}


@pytest.mark.unit
def test_summarize_failure_modes_empty():
    assert summarize_failure_modes([]) == {}


# --------------------------------------------------------------------------- #
# dataclass serializability (asdict contract)                                 #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_dataclasses_are_asdict_serializable():
    from dataclasses import asdict

    cfg = _cfg()
    assert asdict(cfg)["search_radius"] == 10.0
    terms = reconstruct_cost_terms(1.0, 0.5, None, None, None, cfg)
    assert isinstance(terms, LinkCostTerms)
    inst = _inst(cost=terms)
    d = asdict(inst)
    assert d["cost"]["dominant_term"] == "distance"
