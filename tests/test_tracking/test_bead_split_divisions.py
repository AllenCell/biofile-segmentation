"""A nucleus shedding a bead it had fused with is not a division.

Reviewed on the AICS61 lattice series: 136@T137, 319@T220, 96@T258, 452@T295 and 371@T225
were all recorded as divisions and all rejected by the reviewer ("merged with a bead ...
the bead was split off and the nucleus became ..."). Each had exactly one child at bead
brightness (53.9-56.3k p99) and one dim child (0.19-0.45x of it). The confirmed divisions
48@T139 and 50@T167 had matched children.
"""

from __future__ import annotations

import pytest

from bfs2.tracking.bead_filter import detach_bead_children, plan_bead_split_divisions
from bfs2.tracking.nucleus_tracker import Nucleus

VV = 0.003048


def _det(tp, label, um3, children=()):
    return {
        "timepoint": tp,
        "label_id": label,
        "area": int(um3 / VV),
        "volume_um3": um3,
        "centroid": [1.0, 2.0, 3.0],
        "children_ids": list(children),
    }


def _division(parent_um3, a, b):
    """a, b: (label, um3). Parent 1 divides at T100 into tracks 2 and 3."""
    return {
        "1": [_det(98, 5, parent_um3), _det(99, 5, parent_um3, children=[2, 3])],
        "2": [_det(100, a[0], a[1])],
        "3": [_det(100, b[0], b[1])],
    }


def _plan(tracks, p99):
    return plan_bead_split_divisions(tracks, p99, min_intensity=48000, voxel_volume_um3=VV)


@pytest.mark.unit
def test_a_bead_shed_by_a_nucleus_is_detached_from_the_division():
    tracks = _division(1541, (11, 404), (12, 1203))  # 136@T137: 181 bead + 182 nucleus
    assert _plan(tracks, {(100, 11): 54979, (100, 12): 24937}) == {100: {11}}


@pytest.mark.unit
def test_matched_daughters_are_a_real_division():
    tracks = _division(977, (11, 459), (12, 746))  # 48@T139
    assert _plan(tracks, {(100, 11): 26486, (100, 12): 27314}) == {}


@pytest.mark.unit
def test_two_bright_anaphase_daughters_are_a_real_division():
    tracks = _division(760, (11, 382), (12, 394))  # both condensed, both ~54k
    assert _plan(tracks, {(100, 11): 54500, (100, 12): 54000}) == {}


@pytest.mark.unit
def test_a_merely_brighter_daughter_is_not_a_bead():
    """92@T165 (unreviewed): 48.1k against 28.2k, 0.59x -- inside the margin, left alone."""
    tracks = _division(710, (11, 346), (12, 279))
    assert _plan(tracks, {(100, 11): 48100, (100, 12): 28200}) == {}


@pytest.mark.unit
def test_a_bright_child_too_big_to_be_a_bead_is_not_detached():
    tracks = _division(1100, (11, 902), (12, 689))
    assert _plan(tracks, {(100, 11): 54500, (100, 12): 14000}) == {}


@pytest.mark.unit
def test_detach_leaves_the_parent_with_its_nucleus_child_only():
    def n(tid, tp, label, parent=None, kids=None):
        x = Nucleus(label_id=label, mask=None, timepoint=tp, centroid=(1.0, 2.0, 3.0), area=100)
        x.track_id, x.parent_id, x.children_ids = tid, parent, list(kids or [])
        return x

    tracks = {1: [n(1, 99, 5, kids=[2, 3])], 2: [n(2, 100, 11, parent=1)], 3: [n(3, 100, 12, parent=1)]}

    assert detach_bead_children(tracks, {100: {11}}) == 1
    assert tracks[1][0].children_ids == [3]
    assert tracks[2][0].parent_id is None and tracks[3][0].parent_id == 1


def _windowed(parent_um3, a, b):
    """a, b: (label, [um3 per frame]). Parent 1 divides at T100 into tracks 2 and 3."""
    return {
        "1": [_det(98, 5, parent_um3), _det(99, 5, parent_um3, children=[2, 3])],
        "2": [_det(100 + i, a[0] + 10 * i, v) for i, v in enumerate(a[1])],
        "3": [_det(100 + i, b[0] + 10 * i, v) for i, v in enumerate(b[1])],
    }


def _p99(label, values):
    return {(100 + i, label + 10 * i): v for i, v in enumerate(values)}


@pytest.mark.unit
def test_a_bead_still_fused_at_separation_is_detached_over_its_window():
    """371@T242: 453 reads 902 um3 at the split and shrinks to bead size; 452 stays dim."""
    tracks = _windowed(1345, (11, [902, 660, 437, 484, 651]), (12, [689, 795, 828, 851, 896]))
    p99 = {**_p99(11, [55000, 55000, 54000, 55000, 54000]), **_p99(12, [14000, 12000, 10000, 14000, 10000])}
    assert _plan(tracks, p99) == {100: {11}}


@pytest.mark.unit
def test_a_nucleus_child_bright_only_at_separation_is_judged_over_its_window():
    """364@T214: the nucleus child 371 reads 44k in the first frame, then 16-26k."""
    tracks = _windowed(1141, (11, [408, 866, 571]), (12, [629, 677, 735, 747, 731]))
    p99 = {**_p99(11, [55000, 55000, 29000]), **_p99(12, [44000, 16000, 25000, 26000, 46000])}
    assert _plan(tracks, p99) == {100: {11}}


@pytest.mark.unit
def test_a_division_whose_daughter_carries_the_bead_is_kept():
    """136@T210: a mitosis. 364 carries the bead (never bead-sized); 361 is 0.42 of the parent."""
    tracks = _windowed(1083, (11, [674, 826, 956, 1141]), (12, [459, 404, 647, 578, 645]))
    p99 = {**_p99(11, [55000, 54000, 54000, 55000]), **_p99(12, [32000, 26000, 35000, 18000, 17000])}
    assert _plan(tracks, p99) == {}


@pytest.mark.unit
def test_a_bead_sized_bright_daughter_of_a_half_sized_split_is_kept():
    """The window's volume gate alone is not enough: a daughter at half the parent is a division."""
    tracks = _windowed(1083, (11, [560, 700, 800]), (12, [459, 404, 647, 578, 645]))
    p99 = {**_p99(11, [55000, 54000, 54000]), **_p99(12, [32000, 26000, 35000, 18000, 17000])}
    assert _plan(tracks, p99) == {}


@pytest.mark.unit
def test_a_daughter_that_fuses_with_a_bead_after_birth_is_kept():
    """133@T219: 385 is born dim (25k) and matched to its sister, then fuses with the bead."""
    tracks = _windowed(1070, (11, [589, 865, 651, 788, 963]), (12, [528, 523, 827, 603, 654]))
    p99 = {**_p99(11, [25000, 54000, 30000, 54000, 54000]), **_p99(12, [28000, 24000, 54000, 16000, 14000])}
    assert _plan(tracks, p99) == {}


@pytest.mark.unit
def test_detach_absorbs_each_nucleus_child_into_the_track_it_continues():
    """364 sheds the bead at T214 and continues as 371, which sheds it again at T242 and
    continues as 452: one track throughout. The continuation merge refused both links
    (1141 -> 629 um3 and 1345 -> 689 are outside its volume band)."""

    def n(tid, tp, label, parent=None, kids=None):
        x = Nucleus(label_id=label, mask=None, timepoint=tp, centroid=(1.0, 2.0, 3.0), area=100)
        x.track_id, x.parent_id, x.children_ids = tid, parent, list(kids or [])
        return x

    tracks = {
        1: [n(1, 213, 5, kids=[2, 3])],
        2: [n(2, 214, 11, parent=1)],  # bead
        3: [n(3, 214, 12, parent=1), n(3, 241, 13, kids=[4, 5])],  # nucleus
        4: [n(4, 242, 14, parent=3)],  # bead again
        5: [n(5, 242, 15, parent=3), n(5, 243, 16)],  # nucleus
    }
    moves: list = []
    assert detach_bead_children(tracks, {214: {11}, 242: {14}}, moves=moves) == 2
    assert moves == [(3, 1, 214), (5, 1, 242)]
    assert [x.timepoint for x in tracks[1]] == [213, 214, 241, 242, 243]
    assert {x.track_id for x in tracks[1]} == {1}
    assert not any(x.children_ids for x in tracks[1])
    assert 3 not in tracks and 5 not in tracks
