"""Tests for volume-based mitosis detection."""

from __future__ import annotations

import pytest

from bfs2.tracking.nucleus_tracker import Nucleus


def _make_nucleus(
    label_id: int,
    timepoint: int,
    centroid: tuple[float, float, float],
    area: int,
    track_id: int | None = None,
    track_length: int = 1,
) -> Nucleus:
    """Create a Nucleus with specified attributes."""
    n = Nucleus(label_id=label_id, mask=None, timepoint=timepoint, centroid=centroid, area=area)
    n.track_id = track_id
    n.track_length = track_length
    return n


def _build_parent_scenario(
    parent_normal_vol: int = 1000,
    parent_condensed_vol: int = 300,
    n_normal_frames: int = 4,
    daughter1_vol: int = 500,
    daughter2_vol: int = 500,
    daughter1_pos: tuple[float, float, float] = (10.0, 95.0, 100.0),
    daughter2_pos: tuple[float, float, float] = (10.0, 105.0, 100.0),
    population_vol: int = 1000,
):
    """Build a standard mitosis test scenario.

    Returns (prev_nuclei, curr_nuclei, tracks, history, parent_condensed, d1, d2).
    """
    # Parent track: n_normal_frames of normal volume, then condensed
    parent_track = [
        _make_nucleus(1, t, (10.0, 100.0, 100.0), area=parent_normal_vol, track_id=1)
        for t in range(1, n_normal_frames + 1)
    ]
    parent_condensed = _make_nucleus(
        1, n_normal_frames + 1, (10.0, 100.0, 100.0), area=parent_condensed_vol, track_id=1
    )
    parent_track.append(parent_condensed)

    # Other normal nuclei for population statistics
    t_prev = n_normal_frames + 1
    t_curr = n_normal_frames + 2
    other_prev = [
        _make_nucleus(i, t_prev, (10.0, 200.0 + i * 30, 200.0), area=population_vol, track_id=i) for i in range(2, 8)
    ]

    prev_nuclei = [parent_condensed] + other_prev

    d1 = _make_nucleus(10, t_curr, daughter1_pos, area=daughter1_vol, track_id=20)
    d2 = _make_nucleus(11, t_curr, daughter2_pos, area=daughter2_vol, track_id=21)
    other_curr = [
        _make_nucleus(i, t_curr, (10.0, 200.0 + i * 30, 200.0), area=population_vol, track_id=i) for i in range(2, 8)
    ]
    curr_nuclei = [d1, d2] + other_curr

    tracks: dict[int, list[Nucleus]] = {1: parent_track}
    history: dict[int, list[int]] = {1: list(range(1, t_prev + 1))}
    for n in other_prev + other_curr:
        tracks.setdefault(n.track_id, []).append(n)
        history.setdefault(n.track_id, []).append(n.timepoint)
    tracks[20] = [d1]
    tracks[21] = [d2]
    history[20] = [t_curr]
    history[21] = [t_curr]

    return prev_nuclei, curr_nuclei, tracks, history, parent_condensed, d1, d2


@pytest.mark.unit
class TestDetectMitosisByVolume:
    """Tests for detect_mitosis_by_volume function."""

    def test_no_daughter_pairs_returns_zero(self):
        """Nuclei well-separated so no candidate has 2 nearby daughters."""
        from bfs2.tracking.mitosis_detection import detect_mitosis_by_volume

        # Spacing >> 2*avg_diameter=40, so no nucleus has 2 nearby neighbors
        prev = [_make_nucleus(i, 1, (10.0, i * 200.0, 100.0), area=800 + i * 50, track_id=i) for i in range(1, 6)]
        curr = [_make_nucleus(i, 2, (10.0, i * 200.0, 100.0), area=800 + i * 50, track_id=i) for i in range(1, 6)]

        tracks: dict[int, list[Nucleus]] = {}
        history: dict[int, list[int]] = {}
        for n in prev + curr:
            tracks.setdefault(n.track_id, []).append(n)
            history.setdefault(n.track_id, []).append(n.timepoint)
        for tid in tracks:
            while len(tracks[tid]) < 4:
                extra = _make_nucleus(99, 0, (10.0, tid * 200.0, 100.0), area=800 + tid * 50, track_id=tid)
                tracks[tid].insert(0, extra)

        next_id = [100]
        result = detect_mitosis_by_volume(prev, curr, tracks, history, next_id, avg_diameter=20.0, z_scale=3.125)
        assert result == 0

    def test_condensed_parent_with_two_nearby_daughters(self):
        """Condensed parent + 2 nearby daughters -> mitosis detected."""
        from bfs2.tracking.mitosis_detection import detect_mitosis_by_volume

        prev, curr, tracks, history, parent, d1, d2 = _build_parent_scenario()

        next_id = [100]
        result = detect_mitosis_by_volume(prev, curr, tracks, history, next_id, avg_diameter=20.0, z_scale=3.125)

        assert result == 1
        assert len(parent.children_ids) == 2
        assert d1.parent_id == 1
        assert d2.parent_id == 1
        assert d1.parent_object_number == parent.label_id
        assert d2.parent_object_number == parent.label_id

    def test_multi_frame_condensation(self):
        """Parent condensed for multiple frames (mitotic phase) -> still detected."""
        from bfs2.tracking.mitosis_detection import detect_mitosis_by_volume

        # 6 normal frames, then 5 condensed frames (simulating mitotic phase)
        track = [_make_nucleus(1, t, (10.0, 100.0, 100.0), area=1000, track_id=1) for t in range(1, 7)]
        for t in range(7, 12):
            track.append(_make_nucleus(1, t, (10.0, 100.0, 100.0), area=400, track_id=1))
        parent_condensed = track[-1]

        other_prev = [_make_nucleus(i, 11, (10.0, 200.0 + i * 30, 200.0), area=1000, track_id=i) for i in range(2, 8)]
        prev_nuclei = [parent_condensed] + other_prev

        d1 = _make_nucleus(10, 12, (10.0, 95.0, 100.0), area=500, track_id=20)
        d2 = _make_nucleus(11, 12, (10.0, 105.0, 100.0), area=500, track_id=21)
        other_curr = [_make_nucleus(i, 12, (10.0, 200.0 + i * 30, 200.0), area=1000, track_id=i) for i in range(2, 8)]
        curr_nuclei = [d1, d2] + other_curr

        tracks: dict[int, list[Nucleus]] = {1: track}
        history: dict[int, list[int]] = {1: list(range(1, 12))}
        for n in other_prev + other_curr:
            tracks.setdefault(n.track_id, []).append(n)
            history.setdefault(n.track_id, []).append(n.timepoint)
        tracks[20] = [d1]
        tracks[21] = [d2]
        history[20] = [12]
        history[21] = [12]

        next_id = [100]
        # 75th percentile of [1000]*6 + [400]*5 = 1000 (robust to condensed tail)
        result = detect_mitosis_by_volume(
            prev_nuclei, curr_nuclei, tracks, history, next_id, avg_diameter=20.0, z_scale=3.125
        )
        assert result == 1
        assert d1.parent_id == 1

    def test_daughters_too_far_away(self):
        """Condensed parent but daughters beyond distance gate."""
        from bfs2.tracking.mitosis_detection import detect_mitosis_by_volume

        prev, curr, tracks, history, _, _, _ = _build_parent_scenario(
            daughter1_pos=(10.0, 500.0, 500.0),
            daughter2_pos=(10.0, 510.0, 500.0),
        )
        next_id = [100]
        result = detect_mitosis_by_volume(prev, curr, tracks, history, next_id, avg_diameter=20.0, z_scale=3.125)
        assert result == 0

    def test_detect_mitosis_by_volume_z_offset_daughters_rejected_by_anisotropy(self):
        """Daughters offset in z beyond the physical gate are rejected.

        The anisotropy correction must MULTIPLY dz by z_scale (physical units),
        not divide. Parent at z=10; daughters at z=24 (dz=14). With correct
        scaling the z-distance is 14*3.125=43.75 > gate(=2*20=40), so the pair
        is too far and no mitosis is detected. The old inverted ``/= z_scale``
        shrank dz to ~4.5, wrongly admitting the pair.
        """
        from bfs2.tracking.mitosis_detection import detect_mitosis_by_volume

        prev, curr, tracks, history, _, _, _ = _build_parent_scenario(
            daughter1_pos=(24.0, 95.0, 100.0),
            daughter2_pos=(24.0, 105.0, 100.0),
        )
        next_id = [100]
        result = detect_mitosis_by_volume(prev, curr, tracks, history, next_id, avg_diameter=20.0, z_scale=3.125)
        assert result == 0

    def test_detect_mitosis_by_volume_in_plane_daughters_detected(self):
        """Control: the same daughters at the parent's z are within the gate.

        Confirms the rejection above is due to the z anisotropy term, not some
        other gate: identical xy layout, only z differs.
        """
        from bfs2.tracking.mitosis_detection import detect_mitosis_by_volume

        prev, curr, tracks, history, _, _, _ = _build_parent_scenario(
            daughter1_pos=(10.0, 95.0, 100.0),
            daughter2_pos=(10.0, 105.0, 100.0),
        )
        next_id = [100]
        result = detect_mitosis_by_volume(prev, curr, tracks, history, next_id, avg_diameter=20.0, z_scale=3.125)
        assert result == 1

    def test_daughter_volume_ratio_too_extreme(self):
        """Daughters with very unequal volumes -> rejected."""
        from bfs2.tracking.mitosis_detection import detect_mitosis_by_volume

        # 800 vs 200 -> ratio 4.0 > default 3.0
        prev, curr, tracks, history, _, _, _ = _build_parent_scenario(daughter1_vol=800, daughter2_vol=200)
        next_id = [100]
        result = detect_mitosis_by_volume(prev, curr, tracks, history, next_id, avg_diameter=20.0, z_scale=3.125)
        assert result == 0

    def test_already_detected_mitosis_skipped(self):
        """Parent with children_ids already set -> skip (no double-count)."""
        from bfs2.tracking.mitosis_detection import detect_mitosis_by_volume

        prev, curr, tracks, history, parent, _, _ = _build_parent_scenario()
        parent.children_ids = [50, 51]

        next_id = [100]
        result = detect_mitosis_by_volume(prev, curr, tracks, history, next_id, avg_diameter=20.0, z_scale=3.125)
        assert result == 0

    def test_track_too_short(self):
        """Track shorter than min_track_length -> skip."""
        from bfs2.tracking.mitosis_detection import detect_mitosis_by_volume

        # Only 2 frames (below default min_track_length=3)
        prev, curr, tracks, history, _, _, _ = _build_parent_scenario(n_normal_frames=1)
        next_id = [100]
        result = detect_mitosis_by_volume(prev, curr, tracks, history, next_id, avg_diameter=20.0, z_scale=3.125)
        assert result == 0

    def test_too_few_nuclei_returns_zero(self):
        """Fewer than 3 prev nuclei or 2 curr nuclei -> 0."""
        from bfs2.tracking.mitosis_detection import detect_mitosis_by_volume

        prev = [_make_nucleus(1, 1, (10.0, 100.0, 100.0), area=300, track_id=1)]
        curr = [_make_nucleus(2, 2, (10.0, 100.0, 100.0), area=500, track_id=2)]
        next_id = [10]
        result = detect_mitosis_by_volume(
            prev, curr, {1: prev, 2: curr}, {1: [1], 2: [2]}, next_id, avg_diameter=20.0, z_scale=3.125
        )
        assert result == 0

    def test_fragment_parent_rejected(self):
        """Small segmentation fragment as parent -> rejected by min volume gate."""
        from bfs2.tracking.mitosis_detection import detect_mitosis_by_volume

        # Parent is tiny (50) vs population median (1000) -> < 20% threshold
        prev, curr, tracks, history, _, _, _ = _build_parent_scenario(parent_normal_vol=50, parent_condensed_vol=30)
        next_id = [100]
        result = detect_mitosis_by_volume(prev, curr, tracks, history, next_id, avg_diameter=20.0, z_scale=3.125)
        assert result == 0

    def test_daughter_larger_than_parent_normal_rejected(self):
        """A daughter larger than parent's normal volume -> not a real division."""
        from bfs2.tracking.mitosis_detection import detect_mitosis_by_volume

        # Daughter vol=1200 > parent normal vol=1000
        prev, curr, tracks, history, _, _, _ = _build_parent_scenario(daughter1_vol=1200, daughter2_vol=500)
        next_id = [100]
        result = detect_mitosis_by_volume(prev, curr, tracks, history, next_id, avg_diameter=20.0, z_scale=3.125)
        assert result == 0

    def test_not_condensed_relative_to_own_history(self):
        """Parent barely below population percentile but not vs own history -> skip."""
        from bfs2.tracking.mitosis_detection import detect_mitosis_by_volume

        # Parent vol=900 with normal_vol (75th pct) ~900 -> 900 > 0.7*900 -> not condensed
        prev, curr, tracks, history, _, _, _ = _build_parent_scenario(parent_normal_vol=900, parent_condensed_vol=900)
        next_id = [100]
        result = detect_mitosis_by_volume(prev, curr, tracks, history, next_id, avg_diameter=20.0, z_scale=3.125)
        assert result == 0

    def test_shared_daughter_not_claimed_twice_no_orphans(self):
        """T10: a daughter claimed by one parent must not be re-split by another.

        Two condensed parents sit close enough to share candidate daughters
        (dB is a top-2 neighbour of both). The first parent splits off dA+dB,
        creating fresh daughter tracks. Without re-claim protection, the second
        parent would re-split dB, emptying and DELETING dB's daughter track —
        leaving the first parent's ``children_ids`` pointing at a track that no
        longer exists in ``tracks`` (a dangling orphan that desyncs the
        per-track state). After the fix, dB is not re-claimed, so every
        ``children_ids`` reference and every ``track_id`` stays consistent with
        ``tracks``.
        """
        from bfs2.tracking.mitosis_detection import detect_mitosis_by_volume

        p1_track = [_make_nucleus(1, t, (10.0, 100.0, 100.0), area=1000, track_id=1) for t in range(1, 6)]
        p1 = _make_nucleus(1, 6, (10.0, 100.0, 100.0), area=300, track_id=1)
        p1_track.append(p1)

        p2_track = [_make_nucleus(2, t, (10.0, 140.0, 100.0), area=1000, track_id=2) for t in range(1, 6)]
        p2 = _make_nucleus(2, 6, (10.0, 140.0, 100.0), area=300, track_id=2)
        p2_track.append(p2)

        others_prev = [_make_nucleus(i, 6, (10.0, 300.0 + i * 30, 300.0), area=1000, track_id=i) for i in range(3, 9)]
        prev_nuclei = [p1, p2] + others_prev

        # Daughters lined up between the two parents; dB is shared.
        d_a = _make_nucleus(20, 7, (10.0, 110.0, 100.0), area=500, track_id=50)
        d_b = _make_nucleus(21, 7, (10.0, 120.0, 100.0), area=500, track_id=51)
        d_c = _make_nucleus(22, 7, (10.0, 130.0, 100.0), area=500, track_id=52)
        others_curr = [_make_nucleus(i, 7, (10.0, 300.0 + i * 30, 300.0), area=1000, track_id=i) for i in range(3, 9)]
        curr_nuclei = [d_a, d_b, d_c] + others_curr

        tracks: dict[int, list[Nucleus]] = {1: p1_track, 2: p2_track, 50: [d_a], 51: [d_b], 52: [d_c]}
        history: dict[int, list[int]] = {1: list(range(1, 7)), 2: list(range(1, 7)), 50: [7], 51: [7], 52: [7]}
        for n in others_prev + others_curr:
            tracks.setdefault(n.track_id, []).append(n)
            history.setdefault(n.track_id, []).append(n.timepoint)

        next_id = [100]
        detect_mitosis_by_volume(prev_nuclei, curr_nuclei, tracks, history, next_id, avg_diameter=20.0, z_scale=3.125)

        # No parent references a daughter track that no longer exists.
        for nuc in prev_nuclei:
            for cid in nuc.children_ids:
                assert cid in tracks, f"dangling child track {cid} on parent {nuc.track_id}"

        # Every nucleus's track_id maps to a live track that actually holds it.
        for nuc in prev_nuclei + curr_nuclei:
            if nuc.track_id is not None:
                assert nuc.track_id in tracks
                assert nuc in tracks[nuc.track_id]

        # The shared daughter belongs to exactly one parent lineage.
        parents_of_db = [p for p in (p1, p2) if any(c == d_b.track_id for c in p.children_ids)]
        assert len(parents_of_db) <= 1

    def test_combined_volume_out_of_range(self):
        """Daughters combined volume far from parent normal volume -> rejected."""
        from bfs2.tracking.mitosis_detection import detect_mitosis_by_volume

        # Each daughter is 800 -> combined 1600 > 1.5 * 1000 = 1500
        # Also daughter 800 < normal 1000 so per-daughter check passes
        prev, curr, tracks, history, _, _, _ = _build_parent_scenario(daughter1_vol=800, daughter2_vol=800)
        next_id = [100]
        result = detect_mitosis_by_volume(prev, curr, tracks, history, next_id, avg_diameter=20.0, z_scale=3.125)
        assert result == 0


def _established(label_id: int, centroid: tuple[float, float, float], area: int, track_id: int, last_t: int):
    """A nucleus with a steady history through ``last_t``; returns the track (last element = the frame at ``last_t``)."""
    return [_make_nucleus(label_id, t, centroid, area=area, track_id=track_id) for t in range(1, last_t + 1)]


def _condensing_mother_frames():
    """Track 1 (interphase 1000, condensed to 300 at t5) among six steady 1000-voxel nuclei, at t5 and t6."""
    mother_track = _established(1, (10.0, 100.0, 100.0), 1000, 1, 4)
    mother = _make_nucleus(1, 5, (10.0, 100.0, 100.0), area=300, track_id=1)
    mother_track.append(mother)
    tracks: dict[int, list[Nucleus]] = {1: mother_track}
    prev, curr = [mother], []
    for i in range(2, 8):
        track = _established(i, (10.0, 200.0 + i * 30, 200.0), 1000, i, 6)
        tracks[i] = track
        prev.append(track[4])
        curr.append(track[5])
    return tracks, mother, prev, curr


@pytest.mark.unit
def test_detect_mitosis_by_volume_never_divides_a_mother_that_continues_into_a_neighbour():
    """A condensed mother still on her own track plus an established neighbour is not a division.

    The detector used to take the two nearest nuclei whoever they were: on the Figure 5 lattice
    series 25 of its 26 calls were the mother's own continuation plus an established neighbour,
    mostly one to five frames before the real division, which cut the neighbour's track.
    """
    from bfs2.tracking.mitosis_detection import detect_mitosis_by_volume

    tracks, mother, prev, curr = _condensing_mother_frames()
    continuation = _make_nucleus(1, 6, (10.0, 95.0, 100.0), area=500, track_id=1)
    tracks[1].append(continuation)
    neighbour_track = _established(30, (10.0, 108.0, 100.0), 500, 30, 6)
    tracks[30] = neighbour_track
    neighbour = neighbour_track[-1]
    prev.append(neighbour_track[-2])
    curr += [continuation, neighbour]

    assert detect_mitosis_by_volume(prev, curr, tracks, {}, [100], avg_diameter=20.0, z_scale=1.0) == 0
    assert mother.children_ids == []
    assert neighbour.track_id == 30 and neighbour.parent_id is None and tracks[30][-1] is neighbour


@pytest.mark.unit
def test_detect_mitosis_by_volume_leaves_a_mother_that_continues_undivided_beside_two_newborns():
    """A mother still on her own track is not divided, even with two newborns beside her.

    Dividing her would give a track that both continues and has two daughters. She is either
    still condensing or a continuation-plus-newborn split, which detect_division_by_splitting decides.
    """
    from bfs2.tracking.mitosis_detection import detect_mitosis_by_volume

    tracks, mother, prev, curr = _condensing_mother_frames()
    continuation = _make_nucleus(1, 6, (10.0, 100.0, 100.0), area=300, track_id=1)
    tracks[1].append(continuation)
    d1 = _make_nucleus(10, 6, (10.0, 92.0, 100.0), area=500, track_id=20)
    d2 = _make_nucleus(11, 6, (10.0, 108.0, 100.0), area=500, track_id=21)
    tracks[20], tracks[21] = [d1], [d2]
    curr += [continuation, d1, d2]

    assert detect_mitosis_by_volume(prev, curr, tracks, {}, [100], avg_diameter=20.0, z_scale=1.0) == 0
    assert mother.children_ids == []
    assert d1.parent_id is None and d2.parent_id is None


@pytest.mark.unit
def test_detect_mitosis_by_volume_takes_newborn_daughters_past_a_nearer_neighbour():
    """The daughters are the two newborn tracks, not the established neighbour sitting closer to the mother."""
    from bfs2.tracking.mitosis_detection import detect_mitosis_by_volume

    tracks, mother, prev, curr = _condensing_mother_frames()
    neighbour_track = _established(30, (10.0, 103.0, 100.0), 500, 30, 6)
    tracks[30] = neighbour_track
    neighbour = neighbour_track[-1]
    prev.append(neighbour_track[-2])
    d1 = _make_nucleus(10, 6, (10.0, 92.0, 100.0), area=500, track_id=20)
    d2 = _make_nucleus(11, 6, (10.0, 110.0, 100.0), area=500, track_id=21)
    tracks[20], tracks[21] = [d1], [d2]
    curr += [neighbour, d1, d2]

    assert detect_mitosis_by_volume(prev, curr, tracks, {}, [100], avg_diameter=20.0, z_scale=1.0) == 1
    assert d1.parent_id == 1 and d2.parent_id == 1
    assert sorted(mother.children_ids) == sorted([d1.track_id, d2.track_id])
    assert neighbour.track_id == 30 and neighbour.parent_id is None and tracks[30][-1] is neighbour


@pytest.mark.unit
class TestEstimateNormalVolume:
    """Tests for _estimate_normal_volume helper."""

    def test_returns_75th_percentile(self):
        from bfs2.tracking.mitosis_detection import _estimate_normal_volume

        # 6 normal frames (1000) + 5 condensed (400) -> 75th pct = 1000
        track = [_make_nucleus(1, t, (0, 0, 0), area=1000) for t in range(6)]
        track += [_make_nucleus(1, t, (0, 0, 0), area=400) for t in range(6, 11)]
        result = _estimate_normal_volume(track)
        assert result == 1000.0

    def test_empty_track_returns_none(self):
        from bfs2.tracking.mitosis_detection import _estimate_normal_volume

        assert _estimate_normal_volume([]) is None

    def test_all_same_volume(self):
        from bfs2.tracking.mitosis_detection import _estimate_normal_volume

        track = [_make_nucleus(1, t, (0, 0, 0), area=500) for t in range(5)]
        assert _estimate_normal_volume(track) == 500.0
