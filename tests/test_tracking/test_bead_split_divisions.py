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
