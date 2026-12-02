"""A division whose daughter carries on as a neighbour that ended the same frame.

AICS61 at T175 (FOLLOWUP3_FULL ids): Cellpose cut 131 and 122 into three pieces for one frame;
131 was linked to 258 + 256, and at T176 256 sat at 122's position with 122's volume while
122 ended at T175. Centroids and volumes below are that event's own (voxels, um3).
"""

from __future__ import annotations

import pytest

from bfs2.tracking.bead_filter import split_remaps
from bfs2.tracking.false_division import return_daughters_to_ended_neighbours
from bfs2.tracking.nucleus_tracker import Nucleus

VOXEL_UM = 0.14499219272808386


def _n(tid, tp, um3, at, parent=None, kids=()):
    n = Nucleus(label_id=tid * 1000 + tp, mask=None, timepoint=tp, centroid=at, area=int(um3))
    n.track_id, n.parent_id, n.children_ids, n.volume_um3 = tid, parent, list(kids), float(um3)
    return n


def _scene(child_next_um3=1073.0, neighbour_len=76):
    parent = [_n(131, tp, 1242, (546, 498, 657)) for tp in range(165, 175)]
    parent[-1].children_ids = [256, 258]
    neighbour = [_n(122, tp, 1139, (508, 542, 700)) for tp in range(175 - neighbour_len, 175)]
    neighbour.append(_n(122, 175, 854, (495, 545, 706)))
    return {
        131: parent,
        122: neighbour,
        256: [_n(256, 175, 640, (524, 524, 671), parent=131), _n(256, 176, child_next_um3, (495, 528, 684))],
        258: [_n(258, 175, 906, (542, 485, 651), parent=131), _n(258, 176, 1393, (535, 490, 640))],
    }


def _run(tracks):
    return return_daughters_to_ended_neighbours(tracks, voxel_xy_um=VOXEL_UM, voxel_z_um=VOXEL_UM)


@pytest.mark.unit
def test_false_division_is_undone_into_parent_and_ended_neighbour():
    tracks = _scene()
    assert _run(tracks) == [(258, 131, 175), (256, 122, 176)]
    assert not any(n.children_ids for n in tracks[131])
    assert [n.timepoint for n in tracks[131]][-2:] == [175, 176]
    assert all(n.track_id == 131 for n in tracks[131]) and tracks[131][-2].parent_id is None
    assert [n.timepoint for n in tracks[122]][-2:] == [175, 176] and tracks[122][-1].track_id == 122
    assert [n.timepoint for n in tracks[256]] == [175] and tracks[256][0].parent_id is None
    assert 258 not in tracks


@pytest.mark.unit
def test_false_division_moves_relabel_the_written_masks():
    moves = _run(_scene())
    assert split_remaps(moves, [174, 175, 176]) == {175: {258: 131}, 176: {258: 131, 256: 122}}


@pytest.mark.unit
def test_daughter_sized_child_near_an_ended_neighbour_stays_a_division():
    """A real daughter at t+1 is about half its parent, not the neighbour's size."""
    tracks = _scene(child_next_um3=560.0)
    assert _run(tracks) == []
    assert tracks[131][-1].children_ids == [256, 258]
    assert tracks[256][0].parent_id == 131


@pytest.mark.unit
def test_short_fragment_track_is_not_a_neighbour_to_return_a_daughter_to():
    tracks = _scene(neighbour_len=3)
    assert _run(tracks) == []
    assert tracks[131][-1].children_ids == [256, 258]


@pytest.mark.unit
def test_later_divisions_of_the_moved_tracks_follow_their_new_owners():
    tracks = _scene()
    tracks[258][-1].children_ids = [300]
    tracks[256][-1].children_ids = [301]
    tracks[300] = [_n(300, 177, 600, (530, 480, 640), parent=258)]
    tracks[301] = [_n(301, 177, 500, (490, 530, 690), parent=256)]
    _run(tracks)
    assert tracks[300][0].parent_id == 131
    assert tracks[301][0].parent_id == 122


@pytest.mark.unit
def test_orchestrator_feeds_the_repair_into_the_mask_relabel():
    """Its moves must reach ``track_moves`` before the relabel, or masks and JSON disagree.

    Each repair's result must be the argument of ``track_moves.extend`` itself: any extend
    merely sitting between two calls would pass for one whose moves were dropped.
    """
    import ast
    import inspect

    from bfs2.tracking import orchestrator

    def named(node: ast.AST, name: str) -> bool:
        return isinstance(node, ast.Call) and name in (getattr(node.func, "id", None), getattr(node.func, "attr", None))

    def calls(scope: ast.AST, name: str) -> list:
        return [c for c in ast.walk(scope) if named(c, name)]

    def is_track_moves(node: ast.AST | None) -> bool:
        return isinstance(node, ast.Name) and node.id == "track_moves"

    tree = ast.parse(inspect.getsource(orchestrator))
    (scope,) = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and calls(f, "split_remaps")]
    (relabel,) = [c.lineno for c in calls(scope, "split_remaps") if c.args and is_track_moves(c.args[0])]

    def fed(repair: str) -> int:
        lines = [
            c.lineno
            for c in calls(scope, "extend")
            if is_track_moves(getattr(c.func, "value", None)) and c.args and named(c.args[0], repair)
        ]
        assert len(lines) == 1, f"{repair}'s moves are not extended into track_moves exactly once"
        return lines[0]

    assert fed("repair_crossed_sisters") < fed("return_daughters_to_ended_neighbours") < relabel
    assert fed("repair_crossed_sisters") < fed("detach_neighbour_pieces") < relabel


def _pn(tid, tp, um3, at, parent=None, kids=()):
    from bfs2.tracking.nucleus_tracker import Nucleus

    n = Nucleus(label_id=tid * 1000 + tp, mask=None, timepoint=tp, centroid=at, area=int(um3))
    n.track_id, n.parent_id, n.children_ids, n.volume_um3 = tid, parent, list(kids), float(um3)
    return n


def _piece_scene(host_after=1713.0):
    """123 'divides' at T226 into 402 (its continuation) and 401 (the half 116 lost)."""
    return {
        123: [_pn(123, 224, 1648, (0.0, 0.0, 0.0)), _pn(123, 225, 1366, (0.0, 0.0, 0.0), kids=[401, 402])],
        402: [_pn(402, 226, 1014, (1.0, 1.0, 0.0), parent=123), _pn(402, 227, 996, (1.0, 1.0, 0.0))],
        401: [_pn(401, 226, 825, (12.0, 4.0, 0.0), parent=123), _pn(401, 227, 821, (12.0, 4.0, 0.0))],
        116: [
            _pn(116, 225, 1762, (15.0, 6.0, 0.0)),
            _pn(116, 226, 824, (16.0, 7.0, 0.0)),
            _pn(116, 227, host_after, (15.0, 6.0, 0.0)),
        ],
    }


@pytest.mark.unit
def test_a_daughter_that_is_a_piece_of_a_neighbour_is_detached():
    from bfs2.tracking.false_division import detach_neighbour_pieces

    tracks = _piece_scene()
    assert detach_neighbour_pieces(tracks, voxel_xy_um=1.0, voxel_z_um=1.0) == [(402, 123, 226)]
    assert [n.timepoint for n in tracks[123]] == [224, 225, 226, 227]
    assert not any(n.children_ids for n in tracks[123])
    assert tracks[401][0].parent_id is None and 402 not in tracks


@pytest.mark.unit
def test_a_neighbour_that_stays_small_does_not_explain_the_daughter():
    """If 116 does not recover, it lost the volume for good: no evidence the piece is its."""
    from bfs2.tracking.false_division import detach_neighbour_pieces

    tracks = _piece_scene(host_after=830.0)
    assert detach_neighbour_pieces(tracks, voxel_xy_um=1.0, voxel_z_um=1.0) == []
    assert sorted(k for n in tracks[123] for k in n.children_ids) == [401, 402]


@pytest.mark.unit
def test_a_parent_that_carries_on_past_its_children_is_not_judged_a_division():
    from bfs2.tracking.false_division import detach_neighbour_pieces

    tracks = _piece_scene()
    tracks[123].append(_pn(123, 226, 1000, (0.0, 0.0, 0.0)))
    assert detach_neighbour_pieces(tracks, voxel_xy_um=1.0, voxel_z_um=1.0) == []


class _EveryPoint:
    """A ``cKDTree`` stand-in whose ball holds every point: the passes' old scan of every track."""

    def __init__(self, points):
        self.n = len(points)

    def query_ball_point(self, x, r):
        return list(range(self.n))


def _tiled(scene, copies):
    """``copies`` of ``scene`` far apart, each with its own track ids."""
    tracks = {}
    for k in range(copies):
        shift = 10_000 * k
        for tid, ns in scene().items():
            for n in ns:
                n.centroid = (n.centroid[0], n.centroid[1] + 5_000.0 * k, n.centroid[2])
                n.track_id = tid + shift
                n.parent_id = None if n.parent_id is None else n.parent_id + shift
                n.children_ids = [c + shift for c in n.children_ids]
            tracks[tid + shift] = ns
    return tracks


@pytest.mark.unit
def test_false_division_passes_find_the_same_repairs_with_the_neighbour_index(monkeypatch):
    from bfs2.tracking import false_division
    from bfs2.tracking.false_division import detach_neighbour_pieces

    def both(run):
        indexed = run()
        monkeypatch.setattr(false_division, "cKDTree", _EveryPoint)
        scanned = run()
        monkeypatch.undo()
        return indexed, scanned

    indexed, scanned = both(lambda: _run(_tiled(_scene, 20)))
    assert indexed == scanned and len(indexed) == 40
    indexed, scanned = both(lambda: detach_neighbour_pieces(_tiled(_piece_scene, 20), voxel_xy_um=1.0, voxel_z_um=1.0))
    assert indexed == scanned == [(402 + 10_000 * k, 123 + 10_000 * k, 226) for k in range(20)]


@pytest.mark.unit
def test_a_second_neighbour_exactly_at_the_piece_distance_still_counts():
    """Two neighbours that could have lost the piece: neither is chosen, even at the gate's edge."""
    from bfs2.tracking.false_division import PIECE_MAX_DIST_UM, detach_neighbour_pieces

    tracks = _piece_scene()
    tracks[117] = [
        _pn(117, tp, n.volume_um3, (PIECE_MAX_DIST_UM, 4.0, 12.0))
        for tp, n in zip((225, 226, 227), tracks[116], strict=True)
    ]
    assert detach_neighbour_pieces(tracks, voxel_xy_um=1.0, voxel_z_um=1.0) == []
