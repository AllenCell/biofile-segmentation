"""An unmatched nucleus must not be re-tracked if gap closing already claimed it.

Window path, traced on real frames: gap closing links a nucleus reappearing at
t0+2 to the track that ended at t0; the later t0+1 -> t0+2 match finds no
predecessor and gave it a fresh track anyway. It then sat in two track lists, the
gap-closed track kept only a stale 2-detection link, and the short-track filter
deleted it -- the break reappeared in the output.
"""

from __future__ import annotations

import pytest

from bfs2.tracking.nucleus_tracker import Nucleus, NucleusTracker


def _tracker():
    t = NucleusTracker.__new__(NucleusTracker)  # the helper only touches tracks + next_track_id
    t.tracks = {}
    t.next_track_id = 500
    return t


def _n(tp, tid=None):
    n = Nucleus(label_id=tp, mask=None, timepoint=tp, centroid=(1.0, 2.0, 3.0), area=10)
    n.track_id = tid
    return n


@pytest.mark.unit
def test_a_nucleus_claimed_by_gap_closing_keeps_its_track():
    t = _tracker()
    ended, reappeared = _n(210, 7), _n(212, 7)
    t.tracks[7] = [ended, reappeared]  # gap closing already linked T210 -> T212

    t._start_tracks_for_unmatched([reappeared], {0})

    assert reappeared.track_id == 7
    assert t.tracks[7] == [ended, reappeared]
    assert set(t.tracks) == {7}, "no second track may be created for the same nucleus"
    assert t.next_track_id == 500


@pytest.mark.unit
def test_an_unassigned_unmatched_nucleus_still_gets_a_new_track():
    t = _tracker()
    fresh = _n(212)

    t._start_tracks_for_unmatched([fresh], {0})

    assert fresh.track_id == 500 and t.tracks[500] == [fresh] and t.next_track_id == 501


@pytest.mark.unit
def test_a_stale_id_does_not_leave_the_nucleus_in_no_track():
    """An id naming a track that does not contain the nucleus is not a claim."""
    t = _tracker()
    t.tracks[7] = [_n(210, 7)]
    stale = _n(212, 7)  # says 7, but track 7 does not hold it

    t._start_tracks_for_unmatched([stale], {0})

    assert stale.track_id == 500 and t.tracks[500] == [stale]


@pytest.mark.unit
def test_new_ids_are_assigned_in_index_order():
    t = _tracker()
    ns = [_n(212), _n(212), _n(212)]

    t._start_tracks_for_unmatched(ns, {2, 0, 1})

    assert [n.track_id for n in ns] == [500, 501, 502]
