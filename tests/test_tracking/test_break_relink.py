"""A track that breaks is relinked only to its single possible continuation.

Reviewed case, AICS61 lattice series: track 156 moved ~1.5 um per frame until T187, then
its centroid jumped 11.2 um -- past the 9.5 um search radius -- and the same nucleus went
on as a new parentless track (288) from T188. Across the whole series the mutual-uniqueness
rule finds that pair and no other nucleus-sized one.
"""

from __future__ import annotations

import pytest

from bfs2.tracking.mitosis_detection import link_unique_breaks
from bfs2.tracking.nucleus_tracker import Nucleus

VX = 0.145


def _n(tid, tp, um3, x):
    n = Nucleus(label_id=tid * 10 + tp, mask=None, timepoint=tp, centroid=(100.0, 100.0, x), area=int(um3 / VX**3))
    n.volume_um3 = float(um3)
    n.track_id = tid
    return n


def _track(tid, tps, um3, x0, step=0.0):
    return [_n(tid, tp, um3, x0 + step * i) for i, tp in enumerate(tps)]


def _run(tracks):
    return link_unique_breaks(tracks, voxel_xy_um=VX, voxel_z_um=VX)


def _parent_of(tracks, tid):
    return tracks[tid][0].parent_id


@pytest.mark.unit
def test_the_only_possible_continuation_is_linked():
    tracks = {
        156: _track(156, range(180, 188), 798, 400.0),
        288: _track(288, range(188, 196), 694, 400.0 + 11.2 / VX),  # 11.2 um away
        7: _track(7, range(180, 196), 900, 1400.0),  # unrelated, far away, whole series
    }

    assert _run(tracks) == 1
    assert _parent_of(tracks, 288) == 156
    assert tracks[156][-1].children_ids == [288]


@pytest.mark.unit
def test_two_newborns_are_a_division_not_a_break():
    tracks = {
        5: _track(5, range(180, 188), 900, 400.0),
        6: _track(6, range(188, 196), 450, 400.0 + 40),
        8: _track(8, range(188, 196), 430, 400.0 - 40),
        7: _track(7, range(180, 196), 900, 1400.0),
    }

    assert _run(tracks) == 0
    assert _parent_of(tracks, 6) is None and _parent_of(tracks, 8) is None


@pytest.mark.unit
def test_a_rival_track_ending_nearby_makes_it_ambiguous():
    tracks = {
        5: _track(5, range(180, 188), 800, 400.0),
        9: _track(9, range(180, 188), 800, 400.0 + 60),  # also ends at T187, also in reach
        6: _track(6, range(188, 196), 780, 400.0 + 30),
        7: _track(7, range(180, 196), 900, 1400.0),
    }

    assert _run(tracks) == 0


@pytest.mark.unit
def test_half_the_volume_is_not_a_continuation():
    """137 -> 338 at T199 carries 0.45 of the volume: a division whose other daughter fused
    with a bead, which must not be turned into a relabel."""
    tracks = {
        137: _track(137, range(190, 200), 908, 400.0),
        338: _track(338, range(200, 210), 406, 400.0 + 60),
        7: _track(7, range(190, 210), 900, 1400.0),
    }

    assert _run(tracks) == 0


@pytest.mark.unit
def test_a_newborn_beyond_reach_is_not_linked():
    tracks = {
        5: _track(5, range(180, 188), 800, 400.0),
        6: _track(6, range(188, 196), 800, 400.0 + 25.0 / VX),  # 25 um
        7: _track(7, range(180, 196), 900, 1400.0),
    }

    assert _run(tracks) == 0


@pytest.mark.unit
def test_debris_is_not_relinked():
    """The rule's one sub-nuclear hit on the full series was 33 -> 36 um3 debris."""
    tracks = {
        5: _track(5, range(180, 188), 33, 400.0),
        6: _track(6, range(188, 196), 36, 400.0 + 60),
        **{k: _track(k, range(180, 196), 900, 1400.0 + 200 * k) for k in (7, 8, 9)},
    }

    assert _run(tracks) == 0
