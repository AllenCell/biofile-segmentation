"""Unit tests for continuation-relabel merge planning (pure logic)."""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.tracking.continuation_merge import plan_continuation_merges
from bfs2.tracking.nucleus_tracker import Nucleus, NucleusTracker


def _nuc(tid, tp, vol, *, parent=None, centroid=(0.0, 0.0, 0.0)):
    n = Nucleus(label_id=tid, mask=np.ones((1, 1, 1), dtype=np.uint8), timepoint=tp, centroid=centroid, area=100)
    n.track_id = tid
    n.volume_um3 = vol
    n.parent_id = parent
    n.children_ids = []
    return n


def _merge(graph, spans, fv, lv, *, first_c=None, last_c=None, **kw):
    first_c = first_c or dict.fromkeys(spans, (0.0, 0.0, 0.0))
    last_c = last_c or dict.fromkeys(spans, (0.0, 0.0, 0.0))
    return plan_continuation_merges(graph, spans, fv, lv, first_c, last_c, voxel_um=1.0, **kw)


@pytest.mark.unit
def test_clean_relabel_is_merged():
    # track 2 continues track 1 (single child, gap 1, ratio ~1, same place)
    graph = {2: [1]}
    spans = {1: (0, 5), 2: (6, 10)}
    fv = {1: 100.0, 2: 98.0}
    lv = {1: 100.0, 2: 98.0}
    remap, stats = _merge(graph, spans, fv, lv)
    assert remap == {2: 1}
    assert stats["merged"] == 1


@pytest.mark.unit
def test_half_division_is_not_merged():
    # single child but ratio ~0.5 -> a division with one missing daughter, leave alone
    graph = {2: [1]}
    spans = {1: (0, 5), 2: (6, 10)}
    fv = {1: 100.0, 2: 50.0}
    lv = {1: 100.0, 2: 50.0}
    remap, stats = _merge(graph, spans, fv, lv)
    assert remap == {}
    assert stats["rejected_ratio"] == 1


@pytest.mark.unit
def test_a_one_frame_fragmentation_that_recovers_is_merged():
    """The T220 case: a nucleus fragments for one frame, then comes straight back.

    Track 212 ends at 1239 um3 and its child 379 starts at 744 -- a ratio of 0.60, under
    ratio_lo -- then returns to 1258 the next frame. That is a segmentation fragmentation,
    not a division, and the reviewer's note is explicit: it "should have continued as 212".
    """
    graph = {2: [1]}
    spans = {1: (0, 5), 2: (6, 10)}
    fv = {1: 100.0, 2: 60.0}  # dips to 0.60 of the parent
    lv = {1: 100.0, 2: 101.0}
    remap, stats = _merge(graph, spans, fv, lv, child_peak_volumes={2: 101.0})
    assert remap == {2: 1}
    assert stats["accepted_on_recovery"] == 1
    assert stats["rejected_ratio"] == 0


@pytest.mark.unit
def test_a_half_division_that_never_recovers_is_still_left_alone():
    """The guard on the guard. A daughter sits at half and grows over a cell cycle, not
    over two frames: across 18 confirmed divisions the best daughter reached only 0.54 of
    its parent within this window, against 1.01 for the fragmentation above."""
    graph = {2: [1]}
    spans = {1: (0, 5), 2: (6, 10)}
    fv = {1: 100.0, 2: 50.0}
    lv = {1: 100.0, 2: 55.0}
    remap, stats = _merge(graph, spans, fv, lv, child_peak_volumes={2: 55.0})
    assert remap == {}
    assert stats["rejected_ratio"] == 1
    assert stats["accepted_on_recovery"] == 0


@pytest.mark.unit
def test_recovery_cannot_rescue_a_child_bigger_than_its_parent():
    """Only a DIP may be rescued. A child above ratio_hi is a merge, and later growth
    does not make it a relabel."""
    graph = {2: [1]}
    spans = {1: (0, 5), 2: (6, 10)}
    fv = {1: 100.0, 2: 200.0}
    lv = {1: 100.0, 2: 300.0}
    remap, stats = _merge(graph, spans, fv, lv, child_peak_volumes={2: 300.0})
    assert remap == {}
    assert stats["rejected_ratio"] == 1
    assert stats["accepted_on_recovery"] == 0


@pytest.mark.unit
def test_without_peak_volumes_the_band_is_exactly_as_before():
    """Back-compat: a caller that supplies no peaks gets the old behaviour, so the looser
    rule can never fire on a caller that did not opt into measuring recovery."""
    graph = {2: [1]}
    spans = {1: (0, 5), 2: (6, 10)}
    fv = {1: 100.0, 2: 60.0}
    lv = {1: 100.0, 2: 101.0}
    remap, stats = _merge(graph, spans, fv, lv)
    assert remap == {}
    assert stats["rejected_ratio"] == 1
    assert stats["accepted_on_recovery"] == 0


@pytest.mark.unit
def test_real_division_two_children_untouched():
    # 2 children = genuine division, never a continuation link
    graph = {2: [1], 3: [1]}
    spans = {1: (0, 5), 2: (6, 10), 3: (6, 10)}
    fv = {1: 100.0, 2: 50.0, 3: 50.0}
    lv = {1: 100.0, 2: 50.0, 3: 50.0}
    remap, stats = _merge(graph, spans, fv, lv)
    assert remap == {}
    assert stats["continuation_links"] == 0


@pytest.mark.unit
def test_chain_collapses_to_root():
    # 1 -> 2 -> 3, all clean relabels -> both remap to 1
    graph = {2: [1], 3: [2]}
    spans = {1: (0, 5), 2: (6, 10), 3: (11, 15)}
    fv = {1: 100.0, 2: 100.0, 3: 100.0}
    lv = {1: 100.0, 2: 100.0, 3: 100.0}
    remap, _ = _merge(graph, spans, fv, lv)
    assert remap == {2: 1, 3: 1}


@pytest.mark.unit
def test_rejected_by_gap_ratio_and_distance():
    graph = {2: [1], 4: [3], 6: [5]}
    spans = {1: (0, 5), 2: (10, 15), 3: (0, 5), 4: (6, 10), 5: (0, 5), 6: (6, 10)}
    fv = {1: 100.0, 2: 100.0, 3: 100.0, 4: 100.0, 5: 100.0, 6: 100.0}
    lv = dict(fv)
    # 2 far in time (gap 5 > max_gap), 6 far in space
    last_c = {1: (0, 0, 0), 2: (0, 0, 0), 3: (0, 0, 0), 4: (0, 0, 0), 5: (0, 0, 0), 6: (0, 0, 0)}
    first_c = {1: (0, 0, 0), 2: (0, 0, 0), 3: (0, 0, 0), 4: (0, 0, 0), 5: (0, 0, 0), 6: (0, 100, 0)}
    remap, stats = _merge(graph, spans, fv, lv, first_c=first_c, last_c=last_c, max_gap=2, max_dist_um=15.0)
    assert remap == {4: 3}  # only the near-in-time, near-in-space one merges
    assert stats["rejected_gap"] == 1
    assert stats["rejected_dist"] == 1


@pytest.mark.unit
def test_tracker_merge_continuation_relabels_applies_remap():
    tracker = NucleusTracker()
    # track 2 (parent_id=1, ratio~1, adjacent, same spot) is a clean relabel of track 1
    tracker.tracks = {
        1: [_nuc(1, 0, 100.0), _nuc(1, 1, 100.0)],
        2: [_nuc(2, 2, 100.0, parent=1), _nuc(2, 3, 100.0, parent=1)],
    }
    remap = tracker.merge_continuation_relabels(voxel_um=1.0)
    assert remap == {2: 1}
    assert set(tracker.tracks) == {1}
    merged = tracker.tracks[1]
    assert len(merged) == 4  # all detections now under track 1, sorted by timepoint
    assert [n.timepoint for n in merged] == [0, 1, 2, 3]
    assert all(n.track_id == 1 for n in merged)
    assert all(n.parent_id is None for n in merged)  # self-parent cleared after merge


@pytest.mark.unit
def test_tracker_merge_preserves_real_division():
    tracker = NucleusTracker()
    # real division: parent 1 -> daughters 2 and 3 (each ~half volume) must NOT merge
    tracker.tracks = {
        1: [_nuc(1, 0, 100.0), _nuc(1, 1, 100.0)],
        2: [_nuc(2, 2, 50.0, parent=1)],
        3: [_nuc(3, 2, 50.0, parent=1)],
    }
    remap = tracker.merge_continuation_relabels(voxel_um=1.0)
    assert remap == {}
    assert set(tracker.tracks) == {1, 2, 3}


@pytest.mark.unit
def test_a_relabel_hidden_behind_a_short_sibling_merges_on_the_SECOND_pass():
    """Why the orchestrator runs this once either side of the quality filter.

    A parent the division detector linked to two daughters is a DIVISION, so the pass
    skips it -- correctly. The quality filter then deletes the short second daughter, and
    what is left IS a single-child relabel. The first pass has already run by then, so
    without a second call the relabel is never merged.

    This is the reviewed T233 case: track 301 -> 435 (ratio 0.683, recovering to 0.940)
    was accepted by a replay of the planner on the finished data yet never merged in the
    run, and the reviewer had flagged it as "should have kept 301 label".
    """
    tracker = NucleusTracker()
    tracker.tracks = {
        1: [_nuc(1, 0, 100.0), _nuc(1, 1, 100.0)],
        2: [_nuc(2, 2, 98.0, parent=1), _nuc(2, 3, 98.0, parent=1)],  # the real continuation
        3: [_nuc(3, 2, 20.0, parent=1)],  # short sibling: makes the parent look like a division
    }

    assert tracker.merge_continuation_relabels(voxel_um=1.0) == {}, "two children is a division"
    assert set(tracker.tracks) == {1, 2, 3}

    del tracker.tracks[3]  # what filter_tracks_by_rules does to a too-short track

    assert tracker.merge_continuation_relabels(voxel_um=1.0) == {2: 1}
    assert set(tracker.tracks) == {1}
    assert [n.timepoint for n in tracker.tracks[1]] == [0, 1, 2, 3]


@pytest.mark.unit
def test_a_second_merge_with_nothing_left_to_do_is_a_no_op():
    """Calling it twice must be safe: it rebuilds its inputs from tracker.tracks and
    keeps no state between calls, so the second call on an already-merged set returns an
    empty remap and asks the caller to rewrite no masks."""
    tracker = NucleusTracker()
    tracker.tracks = {
        1: [_nuc(1, 0, 100.0), _nuc(1, 1, 100.0)],
        2: [_nuc(2, 2, 100.0, parent=1)],
    }
    assert tracker.merge_continuation_relabels(voxel_um=1.0) == {2: 1}
    assert tracker.merge_continuation_relabels(voxel_um=1.0) == {}
    assert tracker.last_continuation_timepoints == set(), "no masks to relabel on a no-op pass"
    assert set(tracker.tracks) == {1}


@pytest.mark.unit
def test_the_orchestrator_merges_continuations_on_BOTH_sides_of_the_quality_filter():
    """The tracker method was always re-entrant; what this guards is the two CALL SITES.

    A unit test on the tracker cannot notice someone deleting one of them, and the
    ordering is load-bearing in both directions: merging only before the filter loses a
    relabel hidden behind a short sibling, merging only after loses a short continuation
    child the filter has already deleted (track 98 lost its final two frames that way).
    """
    from pathlib import Path

    source = (Path(__file__).resolve().parents[2] / "bfs2" / "tracking" / "orchestrator.py").read_text(encoding="utf-8")
    before = source.find('_merge_continuation_relabels("before")')
    after = source.find('_merge_continuation_relabels("after")')
    filt = source.find("kept, removed_counts = filter_tracks_by_rules(")
    assert before != -1, "the continuation merge no longer runs before the quality filter"
    assert after != -1, "the continuation merge no longer runs after the quality filter"
    assert filt != -1, "the quality filter call moved; this guard needs updating"
    assert before < filt < after, (
        "the two continuation passes must straddle filter_tracks_by_rules "
        f"(before={before}, filter={filt}, after={after})"
    )


@pytest.mark.unit
def test_compose_remaps_chains_the_second_merge_onto_the_first():
    """The reason the two passes can share one mask sweep.

    The second pass runs after the first has been applied, so its keys are ids that
    survived that merge -- including ids the first pass mapped TO. If track 2 folded into
    1, and then 1 folded into 5, the masks must send 2 straight to 5. Leaving it at 1
    would point a label at a track that no longer exists.
    """
    from bfs2.tracking.orchestrator import _compose_remaps

    assert _compose_remaps({2: 1}, {1: 5}) == {2: 5, 1: 5}


@pytest.mark.unit
def test_compose_remaps_keeps_entries_the_other_pass_never_touched():
    from bfs2.tracking.orchestrator import _compose_remaps

    assert _compose_remaps({2: 1}, {4: 3}) == {2: 1, 4: 3}


@pytest.mark.unit
def test_compose_remaps_drops_an_entry_that_lands_back_on_itself():
    """A label composed back to its own id needs no rewrite, so it must not be handed to
    the relabeler as work."""
    from bfs2.tracking.orchestrator import _compose_remaps

    composed = _compose_remaps({2: 1}, {1: 2})
    assert 2 not in composed, "2 -> 1 -> 2 is a no-op and must not force a mask rewrite"


@pytest.mark.unit
def test_compose_remaps_handles_either_side_being_empty():
    """The common cases: only one pass found anything, or neither did."""
    from bfs2.tracking.orchestrator import _compose_remaps

    assert _compose_remaps({}, {3: 1}) == {3: 1}
    assert _compose_remaps({3: 1}, {}) == {3: 1}
    assert _compose_remaps({}, {}) == {}
