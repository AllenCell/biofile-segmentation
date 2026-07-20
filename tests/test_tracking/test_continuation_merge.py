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
