"""A nucleus the segmentation fused into a neighbour for a frame or two gets its id back.

Reviewed case, AICS61 lattice series: 134 ended at T136 (827 um3); its neighbour 94 read
2359 and 2362 um3 over T137-T138 against 1483 + 827 = 2310; at T139 Cellpose separated
them again and 134 carried on as a new parentless track (185, 825 um3, 8.8 um away).
"""

from __future__ import annotations

import numpy as np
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


def _newborn_scene():
    """Liberali organoid T119-T124: 12 divides into 25 + 24; 24 (one frame old) fuses into
    neighbour 21 over T121-T122 (289 + 179 against 502 and 487 um3), and 21 "divides" at T123
    into 26 (275 um3, 21 carrying on) and 27 (224 um3, 24 back again)."""
    x = 5.0 / VX
    mother = [_n(12, tp, 477, 400.0) for tp in range(110, 120)]
    mother[-1].children_ids = [24, 25]
    sisters = {24: [_n(24, 120, 179, 400.0 + x)], 25: [_n(25, tp, 215, 400.0 - x) for tp in range(120, 126)]}
    for ns in sisters.values():
        ns[0].parent_id = 12
    host = [_n(21, tp, 289, 400.0 + 2 * x) for tp in range(109, 121)]
    host += [_n(21, 121 + i, v, 400.0 + 1.5 * x) for i, v in enumerate((502, 487))]
    host[-1].children_ids = [26, 27]
    split = {
        26: [_n(26, tp, 275, 400.0 + 2 * x) for tp in range(123, 127)],
        27: [_n(27, tp, 224, 400.0 + x) for tp in range(123, 127)],
    }
    for ns in split.values():
        ns[0].parent_id = 21
    return {12: mother, **sisters, 21: host, **split, 7: [_n(7, tp, 900, 3000.0) for tp in range(109, 127)]}


@pytest.mark.unit
@pytest.mark.parametrize("newborn_daughters, expected", [(False, {}), (True, {26: 21, 27: 24})])
def test_a_newborn_daughter_hidden_in_a_neighbour_gets_her_track_back_when_asked(newborn_daughters, expected):
    tracks = _newborn_scene()
    remap = rejoin_merge_hidden_tracks(tracks, voxel_xy_um=VX, voxel_z_um=VX, newborn_daughters=newborn_daughters)
    assert remap == expected
    if newborn_daughters:
        assert [n.timepoint for n in tracks[24]] == [120, *range(123, 127)]
        assert tracks[24][0].parent_id == 12 and tracks[12][-1].children_ids == [24, 25]  # the division stays
        assert [n.timepoint for n in tracks[21]] == list(range(109, 127)) and not tracks[21][-1].children_ids


@pytest.mark.unit
def test_a_piece_of_the_host_is_not_a_newborn_daughter():
    """The flickering mitotic host's 3-frame piece has no mother of its own, so it stays refused."""
    tracks = _split_scene(vanished_frames=3)
    assert rejoin_merge_hidden_tracks(tracks, voxel_xy_um=VX, voxel_z_um=VX, newborn_daughters=True) == {}
    assert tracks[479][-1].children_ids == [488, 489]


@pytest.mark.unit
@pytest.mark.parametrize("newborn_daughters, expected", [(False, {}), (True, {488: 479, 489: 480})])
def test_a_nucleus_fitting_both_halves_of_a_host_goes_to_the_one_whose_sister_stayed_put(newborn_daughters, expected):
    """Liberali organoid T124-T131: the run on the gold masks keeps host 23 at the place of the
    child 3.2 um from it, and the hidden daughter at the other child's (9.3 um)."""
    tracks = _split_scene()
    tracks[488][0].volume_um3 = 640.0  # both children now fit the host and the vanished nucleus
    tracks[489][0].volume_um3 = 620.0
    remap = rejoin_merge_hidden_tracks(tracks, voxel_xy_um=VX, voxel_z_um=VX, newborn_daughters=newborn_daughters)
    assert remap == expected


@pytest.mark.unit
def test_the_orchestrator_forwards_the_merge_hidden_settings(tmp_path, monkeypatch):
    import tifffile

    from bfs2.tracking import mitosis_detection
    from bfs2.tracking.orchestrator import process_position_group

    seen = {}

    def spy(tracks, **kwargs):
        seen.update(kwargs)
        return {}

    monkeypatch.setattr(mitosis_detection, "rejoin_merge_hidden_tracks", spy)
    files = []
    for t in range(4):
        a = np.zeros((4, 20, 20), np.uint16)
        a[1:3, 5:10, 5:10] = 1
        p = tmp_path / f"S0_T{t:04d}_cp_masks.tif"
        tifffile.imwrite(p, a, photometric="minisblack")
        files.append((str(p), t))
    out = tmp_path / "out"
    out.mkdir()
    params = {
        "use_gpu": False,
        "write_outputs": True,
        "save_tracked_masks": True,
        "search_radius": 10,
        "voxel_xy_um": 1,
        "voxel_z_um": 1,
        "tracking_method": "overlap",
        "export_geff": False,
        "mask_writer_workers": 1,
        "track_merge_continuations": True,
        "track_merge_hidden_max_frames": 10,
        "track_merge_hidden_newborn_daughters": True,
    }
    process_position_group(position_key=("S0", "C0"), file_list=files, output_dir=out, params=params)
    assert (seen["max_frames"], seen["newborn_daughters"]) == (10, True)
