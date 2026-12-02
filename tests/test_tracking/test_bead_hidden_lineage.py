"""Lineage a bead hid: a nucleus whose track followed the bead off it, and divisions whose
second daughter fused with a bead the frame it formed.

Reviewed on the AICS61 lattice series: 137 at T200 and 432 at T237 were confirmed divisions
("one daughter merged with a neighbor bead"), and before the second one the tracker kept
nucleus 96's id on the bead it shed at T232. Geometry and volumes below are those events',
on a 1 um grid.
"""

from __future__ import annotations

import pytest

from bfs2.tracking.bead_filter import apply_bead_hidden_lineage, plan_bead_hidden_lineage, split_remaps
from bfs2.tracking.nucleus_tracker import Nucleus

BRIGHT, DIM = 55000, 20000


def _det(tp, label, um3, at=(0.0, 0.0, 0.0), children=(), parent=None):
    return {
        "timepoint": tp,
        "label_id": label,
        "area": um3,
        "centroid": list(at),
        "children_ids": list(children),
        "parent_id": parent,
    }


def _plan(tracks, p99):
    return plan_bead_hidden_lineage(tracks, p99, min_intensity=48000, scale_um=(1.0, 1.0, 1.0), voxel_volume_um3=1.0)


def _p99(tracks, bright=()):
    """Every detection dim except the ``(timepoint, label)`` pairs in ``bright``."""
    return {
        (d["timepoint"], d["label_id"]): (BRIGHT if (d["timepoint"], d["label_id"]) in bright else DIM)
        for v in tracks.values()
        for d in v
    }


def _handoff(history_um3=1588):
    """Nucleus 1 fused with a bead to T231; at T232 the track follows the bead piece."""
    return {
        "1": [_det(tp, 10, history_um3) for tp in range(228, 231)]
        + [_det(231, 10, 1588)]
        + [_det(232, 10, 820), _det(233, 10, 825), _det(234, 10, 443)],
        "2": [_det(232, 20, 756, at=(5.0, 5.0, 5.0))],
    }


def _hidden_division(parent_bright=False, free_at=(-5.0, 5.0, -4.0)):
    """Nucleus 1 divides at T200; its own track follows the daughter that fused with a bead."""
    tracks = {
        "1": [_det(tp, 10, 908) for tp in (197, 198, 199)] + [_det(200, 11, 828, at=(5.0, -5.0, 4.0))],
        "2": [_det(200, 20, 406, at=free_at)],
    }
    bright = {(200, 11)} | ({(199, 10)} if parent_bright else set())
    return tracks, _p99(tracks, bright)


@pytest.mark.unit
def test_a_nucleus_shedding_a_bead_its_track_followed_is_a_handoff():
    tracks = _handoff()
    p99 = _p99(tracks, {(tp, 10) for tp in range(228, 235)})
    assert _plan(tracks, p99) == [{"kind": "handoff", "t": 232, "bead": 10, "nucleus": 20}]


@pytest.mark.unit
def test_a_bead_track_that_briefly_carried_a_nucleus_keeps_its_id():
    tracks = _handoff(history_um3=400)
    p99 = _p99(tracks, {(tp, 10) for tp in range(228, 235)})
    assert _plan(tracks, p99) == []


@pytest.mark.unit
def test_a_division_whose_daughter_fused_with_a_bead_is_planned():
    tracks, p99 = _hidden_division()
    assert _plan(tracks, p99) == [{"kind": "division", "t": 200, "parent": 10, "free": 20, "fused": 11}]


@pytest.mark.unit
def test_a_bright_parent_is_not_a_hidden_division():
    tracks, p99 = _hidden_division(parent_bright=True)
    assert _plan(tracks, p99) == []


@pytest.mark.unit
def test_daughters_not_either_side_of_the_parent_are_not_a_division():
    tracks, p99 = _hidden_division(free_at=(9.0, 0.0, 0.0))
    assert _plan(tracks, p99) == []


@pytest.mark.unit
def test_a_daughter_fused_into_another_bead_track_is_planned_when_the_parent_ends():
    tracks = {
        "1": [_det(tp, 10, 918) for tp in (234, 235, 236)],
        "2": [_det(235, 30, 379, at=(-5.0, -5.0, -4.0)), _det(236, 30, 298, at=(-5.0, -5.0, -4.0))]
        + [_det(237, 31, 630, at=(-5.0, -5.0, -4.0))],
        "3": [_det(237, 20, 385, at=(5.0, 5.0, 4.0))],
    }
    p99 = _p99(tracks, {(235, 30), (236, 30), (237, 31)})
    assert _plan(tracks, p99) == [{"kind": "division", "t": 237, "parent": 10, "free": 20, "fused": 31}]
    tracks["1"].append(_det(237, 12, 900))  # the parent carries on: not a division
    assert _plan(tracks, _p99(tracks, {(235, 30), (236, 30), (237, 31)})) == []


def _nuclei(tracks):
    out = {}
    for tid, dets in tracks.items():
        for d in dets:
            n = Nucleus(label_id=d["label_id"], mask=None, timepoint=d["timepoint"], centroid=(0.0, 0.0, 0.0), area=1)
            n.track_id, n.parent_id, n.children_ids = int(tid), d.get("parent_id"), list(d["children_ids"])
            out.setdefault(int(tid), []).append(n)
    return out


def _lineage(td, tid):
    ns = sorted(td[tid], key=lambda n: n.timepoint)
    return ns[0].timepoint, ns[-1].timepoint, ns[0].parent_id, sorted(k for n in ns for k in n.children_ids)


@pytest.mark.unit
def test_apply_splits_the_track_at_the_hidden_division_and_links_both_daughters():
    tracks, _ = _hidden_division()
    tracks["1"].append(_det(201, 11, 900, children=[3]))
    tracks["3"] = [_det(202, 30, 500, parent=1)]  # the daughter coming off the bead
    td = _nuclei(tracks)
    splits = apply_bead_hidden_lineage(td, [{"kind": "division", "t": 200, "parent": 10, "free": 20, "fused": 11}], 9)
    assert splits == [(1, 9, 200), (3, 9, 202)]  # split, then its continuation absorbed
    assert _lineage(td, 1) == (197, 199, None, [2, 9])
    assert _lineage(td, 9) == (200, 202, 1, [])
    assert _lineage(td, 2) == (200, 200, 1, [])
    assert 3 not in td


@pytest.mark.unit
def test_apply_chains_a_handoff_into_the_division_that_follows():
    """96 at T232 then 439 at T237: the nucleus keeps its id, and the bead piece is split again."""
    tracks = {
        "1": [_det(231, 10, 1588), _det(232, 11, 820), _det(236, 11, 298), _det(237, 12, 630), _det(240, 12, 700)],
        "2": [_det(232, 20, 756), _det(236, 21, 918)],
        "3": [_det(237, 30, 385)],
    }
    td = _nuclei(tracks)
    plan = [
        {"kind": "handoff", "t": 232, "bead": 11, "nucleus": 20},
        {"kind": "division", "t": 237, "parent": 21, "free": 30, "fused": 12},
    ]
    splits = apply_bead_hidden_lineage(td, plan, 7)
    assert splits == [(1, 7, 232), (2, 1, 232), (7, 8, 237)]
    assert _lineage(td, 1) == (231, 236, None, [3, 8])  # the nucleus keeps its id and divides
    assert _lineage(td, 7) == (232, 236, None, [])  # the bead on its own
    assert _lineage(td, 8) == (237, 240, 1, [])
    assert 2 not in td
    assert split_remaps(splits, [231, 232, 237]) == {232: {1: 7, 2: 1}, 237: {1: 8, 2: 1, 7: 8}}


@pytest.mark.unit
def test_apply_skips_an_event_whose_free_daughter_already_has_a_parent():
    tracks, _ = _hidden_division()
    tracks["2"][0]["parent_id"] = 5
    td = _nuclei(tracks)
    plan = [{"kind": "division", "t": 200, "parent": 10, "free": 20, "fused": 11}]
    assert apply_bead_hidden_lineage(td, plan, 9) == []
    assert _lineage(td, 1) == (197, 200, None, [])
