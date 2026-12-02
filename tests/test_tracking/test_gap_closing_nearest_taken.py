"""Gap closing used to test ONLY the nearest nucleus in the next frame.

When that nucleus already belonged to an established track the candidate track was
abandoned, even though the true continuation was the second-nearest and unassigned.
In a dense field, where neighbours sit about one nucleus diameter apart, the nearest
nucleus two or three frames later is very often an already-tracked neighbour, so
real dropouts of 2-3 frames were left unclosed despite gap_closing being enabled
and the gap being within max_gap_length.
"""

import pytest

from bfs2.tracking.gap_closing import close_gaps_across_skip


class _N:
    def __init__(self, track_id, timepoint, centroid, area, label_id=1):
        self.track_id = track_id
        self.timepoint = timepoint
        self.centroid = centroid
        self.area = area
        self.label_id = label_id
        self.track_length = 1
        self.parent_object_number = None
        self.parent_image_number = None


def _scenario(decoy_track_length):
    """Track 1 ends at t=0; at t=2 a nearer decoy is owned by track 2 and the real
    continuation sits further out, unassigned."""
    ended = _N(1, 0, (0, 0, 0), 1000)
    decoy = _N(2, 2, (0, 0, 10), 1000)
    continuation = _N(None, 2, (0, 0, 20), 1000)
    tracks = {
        1: [ended],
        2: [_N(2, t, (0, 0, 10), 1000) for t in range(decoy_track_length - 1)] + [decoy],
    }
    timepoint_nuclei = {0: [ended], 2: [decoy, continuation]}
    close_gaps_across_skip(
        0,
        2,
        timepoint_nuclei,
        tracks,
        lambda a, b, frames=2: True,
        avg_diameter=100.0,
        search_radius=100.0,
    )
    return tracks, continuation


@pytest.mark.unit
def test_second_nearest_is_tried_when_the_nearest_is_already_tracked():
    tracks, continuation = _scenario(decoy_track_length=3)
    assert len(tracks[1]) == 2, "the gap must close onto the unassigned second-nearest nucleus"
    assert continuation.track_id == 1
    assert len(tracks[2]) == 3, "the established decoy track must be left intact"


@pytest.mark.unit
def test_a_single_frame_throwaway_is_still_absorbed():
    """The pre-existing behaviour for placeholder tracks must not regress."""
    tracks, _ = _scenario(decoy_track_length=1)
    assert len(tracks[1]) == 2
    assert 2 not in tracks, "the throwaway placeholder is consumed"


@pytest.mark.unit
def test_candidates_beyond_the_distance_gate_are_not_linked():
    ended = _N(1, 0, (0, 0, 0), 1000)
    far = _N(None, 2, (0, 0, 500), 1000)
    tracks = {1: [ended]}
    close_gaps_across_skip(
        0,
        2,
        {0: [ended], 2: [far]},
        tracks,
        lambda a, b, frames=2: True,
        avg_diameter=10.0,
        search_radius=10.0,
    )
    assert len(tracks[1]) == 1
    assert far.track_id is None


@pytest.mark.unit
def test_the_plausibility_check_receives_the_actual_gap_span():
    """It was hardcoded to frames=2, so a 3-frame gap was judged with a 2-frame
    motion allowance and legitimate movers were rejected."""
    seen = []
    ended = _N(1, 0, (0, 0, 0), 1000)
    nxt = _N(None, 3, (0, 0, 5), 1000)

    def spy(a, b, frames=2):
        seen.append(frames)
        return True

    close_gaps_across_skip(0, 3, {0: [ended], 3: [nxt]}, {1: [ended]}, spy, avg_diameter=100.0, search_radius=100.0)
    assert seen == [3]


@pytest.mark.unit
def test_window_frames_are_not_evicted_before_they_are_committed():
    """Retention was bounded by max_gap_length alone. Once the sliding window
    actually held global_window frames, a config with max_gap_length (2, from
    gap_frames) < global_window (6) evicted the mask for the frame about to be
    committed, and EVERY commit raised KeyError -- 197 of 200 timepoints failed
    while the run still reported success, because the commit path catches per
    frame and advances."""
    import numpy as np

    from bfs2.tracking.nucleus_tracker import NucleusTracker, extract_nuclei_from_mask

    tracker = NucleusTracker(search_radius=50.0, global_window=6, enable_gap_closing=True, max_gap_length=2)
    for t in range(1, 12):
        mask = np.zeros((6, 12, 12), dtype=np.uint16)
        mask[2:5, 3:7, 3:7] = 1
        tracker.add_timepoint(t, extract_nuclei_from_mask(mask, timepoint=t), mask)
        tracker.track_timepoint(t)
        oldest_in_window = min(tracker.window_timepoints) if tracker.window_timepoints else t
        assert oldest_in_window in tracker.timepoint_masks, (
            f"mask for t={oldest_in_window} evicted while still in the window"
        )


class _EveryPoint:
    """A ``cKDTree`` stand-in whose ball holds every point: gap closing's old whole-frame scan."""

    def __init__(self, points):
        self.n = len(points)

    def query_ball_point(self, x, r):
        return list(range(self.n))


def _crowd(seed, grid):
    """Tracks ending at t=0 among a crowd of owned and unowned nuclei at t=2 (integer grid: tied distances)."""
    import numpy as np

    rng = np.random.default_rng(seed)

    def at():
        c = rng.integers(0, 25, 3) if grid else rng.uniform(0, 120, 3)
        return tuple(float(v) for v in c)

    ended = [_N(k, 0, at(), int(rng.integers(300, 1500)), label_id=k) for k in range(1, 80)]
    tracks = {n.track_id: [n] for n in ended}
    later = []
    for k in range(120):
        owner = int(rng.integers(1000, 1100)) if rng.random() < 0.4 else None
        n = _N(owner, 2, at(), int(rng.integers(300, 1500)), label_id=500 + k)
        later.append(n)
        if owner is not None:
            tracks.setdefault(owner, []).append(n)
    return {0: ended, 2: later}, tracks


@pytest.mark.unit
@pytest.mark.parametrize("grid", [False, True])
def test_gap_closing_links_the_same_nuclei_with_the_neighbour_index(monkeypatch, grid):
    from bfs2.tracking import gap_closing

    for seed in range(10):
        results = []
        for tree in (None, _EveryPoint):
            if tree is not None:
                monkeypatch.setattr(gap_closing, "cKDTree", tree)
            timepoint_nuclei, tracks = _crowd(seed, grid)
            close_gaps_across_skip(
                0, 2, timepoint_nuclei, tracks, lambda a, b, frames=2: a.area < 1400, 20.0, 40.0, z_scale=1.5
            )
            monkeypatch.undo()
            results.append({tid: [(n.timepoint, n.label_id) for n in ns] for tid, ns in tracks.items()})
        assert results[0] == results[1]
        assert sum(len(ns) == 2 for tid, ns in results[0].items() if tid < 1000) > 5, "the scene must close gaps"


@pytest.mark.unit
@pytest.mark.parametrize("divided", [False, True])
def test_a_track_that_divided_is_not_extended_past_its_division(divided):
    """Liberali organoid gold masks: track 26 divided at T217 and gap closing carried it on to T218, onto
    another mother's daughter. A mother that divided ends at its division; one that did not still closes."""
    ended = _N(1, 0, (0, 0, 0), 1000)
    tracks = {1: [ended]}
    if divided:
        for tid, x in ((2, -8), (3, 8)):
            daughter = _N(tid, 1, (0, 0, x), 500)
            daughter.parent_id = 1
            tracks[tid] = [daughter]
    nearby = _N(None, 2, (0, 0, 2), 500)
    close_gaps_across_skip(
        0,
        2,
        {0: [ended], 2: [nearby]},
        tracks,
        lambda a, b, frames=2: True,
        avg_diameter=100.0,
        search_radius=100.0,
    )
    assert (len(tracks[1]) == 1) is divided
    assert (nearby.track_id is None) is divided
