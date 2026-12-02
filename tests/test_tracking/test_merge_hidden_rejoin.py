"""A nucleus the segmentation fused into a neighbour for a frame or two gets its id back.

Reviewed case, AICS61 lattice series: 134 ended at T136 (827 um3); its neighbour 94 read
2359 and 2362 um3 over T137-T138 against 1483 + 827 = 2310; at T139 Cellpose separated
them again and 134 carried on as a new parentless track (185, 825 um3, 8.8 um away).
"""

from __future__ import annotations

import pytest

from bfs2.tracking.mitosis_detection import rejoin_merge_hidden_tracks
from bfs2.tracking.nucleus_tracker import Nucleus

VX = 0.145


def _n(tid, tp, um3, x):
    n = Nucleus(label_id=tid * 1000 + tp, mask=None, timepoint=tp, centroid=(100.0, 100.0, x), area=int(um3 / VX**3))
    n.volume_um3 = float(um3)
    n.track_id = tid
    return n


def _scene(host_hidden=(2359, 2362), host_after=1514, reborn=825):
    """94 hosts 134 over T137-T138; 134 re-emerges as 185 at T139."""
    x = 8.8 / VX
    host = [_n(94, tp, 1483, 400.0) for tp in range(130, 137)]
    host += [_n(94, 137 + i, v, 400.0 + x / 2) for i, v in enumerate(host_hidden)]
    host += [_n(94, tp, host_after, 400.0) for tp in range(139, 145)]
    return {
        94: host,
        134: [_n(134, tp, 827, 400.0 + x) for tp in range(130, 137)],
        185: [_n(185, tp, reborn, 400.0 + 2 * x) for tp in range(139, 145)],
        7: [_n(7, tp, 900, 3000.0) for tp in range(130, 145)],
    }


def _run(tracks, moved=None):
    return rejoin_merge_hidden_tracks(tracks, voxel_xy_um=VX, voxel_z_um=VX, moved_timepoints=moved)


@pytest.mark.unit
def test_a_nucleus_reemerging_from_under_a_merge_gets_its_id_back():
    tracks = _scene()
    moved: set[int] = set()
    assert _run(tracks, moved) == {185: 134}
    assert 185 not in tracks
    assert [n.timepoint for n in tracks[134]] == [*range(130, 137), *range(139, 145)]
    assert {n.track_id for n in tracks[134]} == {134}
    assert moved == set(range(139, 145))
    assert tracks[134][7].hidden_before == 2  # T137-T138 inside 94: not gaps


@pytest.mark.unit
def test_a_host_that_did_not_absorb_the_volume_is_not_a_merge():
    tracks = _scene(host_hidden=(1500, 1490))
    assert _run(tracks) == {}
    assert 185 in tracks


@pytest.mark.unit
def test_a_host_that_keeps_the_volume_afterwards_is_not_a_merge():
    """The newborn is then a piece of the host, not the vanished nucleus."""
    tracks = _scene(host_after=2300)
    assert _run(tracks) == {}


@pytest.mark.unit
def test_a_newborn_of_another_size_is_not_the_vanished_nucleus():
    tracks = _scene(reborn=400)
    assert _run(tracks) == {}


@pytest.mark.unit
def test_two_newborns_that_could_both_be_it_are_left_alone():
    tracks = _scene()
    x = 8.8 / VX
    tracks[186] = [_n(186, tp, 830, 400.0 + 2 * x + 10) for tp in range(139, 145)]
    assert _run(tracks) == {}


@pytest.mark.unit
def test_the_newborns_children_follow_it_into_the_old_track():
    tracks = _scene()
    tracks[185][-1].children_ids = [300]
    tracks[300] = [_n(300, 145, 450, 400.0)]
    tracks[300][0].parent_id = 185
    assert _run(tracks) == {185: 134}
    assert tracks[300][0].parent_id == 134


@pytest.mark.unit
def test_a_nucleus_hidden_twice_ends_up_in_its_first_track():
    tracks = _scene()
    x = 8.8 / VX
    # 185 is hidden again under 94 over T145-T146 and re-emerges as 200 at T147.
    tracks[94] += [_n(94, 145 + i, v, 400.0 + x) for i, v in enumerate((2340, 2345))]
    tracks[94] += [_n(94, tp, 1514, 400.0) for tp in range(147, 150)]
    tracks[200] = [_n(200, tp, 825, 400.0 + 2 * x) for tp in range(147, 150)]
    assert _run(tracks) == {185: 134, 200: 134}
    assert [n.timepoint for n in tracks[134]][-3:] == [147, 148, 149]
    assert 185 not in tracks and 200 not in tracks


def _split_scene(vanished_frames=5):
    """AICS61 T278-T285: 480 hides under 479 over T283-T284, then 479 "divides" into 488 + 489.

    479 read 1307 and 1321 um3 against 792 + 484; at T285 488 (780 um3) carries 479 on and
    489 (503 um3, 2.8 um from where 480 ended) is 480 back again.
    """
    x = 5.0 / VX
    host = [_n(479, tp, 792, 400.0) for tp in range(278, 283)]
    host += [_n(479, 283 + i, v, 400.0 + x / 2) for i, v in enumerate((1307, 1321))]
    host[-1].children_ids = [488, 489]
    sister = [_n(488, tp, 780, 400.0) for tp in range(285, 291)]
    reborn = [_n(489, 285, 503, 400.0 + x)]
    for n in (*sister, *reborn):
        n.parent_id = 479
    return {
        479: host,
        480: [_n(480, tp, 484, 400.0 + x) for tp in range(283 - vanished_frames, 283)],
        488: sister,
        489: reborn,
        7: [_n(7, tp, 900, 3000.0) for tp in range(275, 291)],
    }


@pytest.mark.unit
def test_a_host_that_splits_as_the_nucleus_reemerges_is_the_merge_coming_apart():
    tracks = _split_scene()
    moved: set[int] = set()
    assert _run(tracks, moved) == {488: 479, 489: 480}
    assert 488 not in tracks and 489 not in tracks
    assert [n.timepoint for n in tracks[479]] == list(range(278, 291))
    assert [n.timepoint for n in tracks[480]] == [*range(278, 283), 285]
    assert all(n.parent_id is None and not n.children_ids for n in (*tracks[479], *tracks[480]))
    assert moved == set(range(285, 291))


@pytest.mark.unit
def test_a_mitotic_host_flickering_around_a_short_piece_keeps_its_division():
    """AICS61 133 at T214-T219 fits every volume; its 3-frame piece 360 is not a nucleus."""
    tracks = _split_scene(vanished_frames=3)
    assert _run(tracks) == {}
    assert tracks[479][-1].children_ids == [488, 489]
    assert tracks[489][0].parent_id == 479
