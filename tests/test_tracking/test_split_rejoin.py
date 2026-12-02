"""A nucleus the segmentation split for a few frames is re-joined; nothing else is.

Every shape here is taken from the reviewed AICS61 lattice series: nucleus 91 split at
T240 into 860 + 1006 um3 and re-formed at T241 as 1866, which the tracker then gave the
id of the larger piece (455) for the rest of the series; 109 stayed split T253-T256. The
negative shapes are the ones the first version of the rule got wrong on the same data --
beads that fuse with a nucleus and come apart again, debris against a nucleus, and a
neighbour that drifted into the pieces.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.tracking.fragment_rejoin import FragmentRejoiner, plan_split_rejoins, union_labels

VOX = 0.003048  # um3 per voxel on the lattice series


def _det(tp, label, um3, c, parent=None):
    return {
        "timepoint": tp,
        "label_id": label,
        "volume_um3": float(um3),
        "area": int(um3 / VOX),
        "centroid": list(c),
        "parent_id": parent,
    }


def _series(tid_label, frames):
    """frames: [(tp, um3, centroid)] -> detections of one track."""
    return [_det(tp, tid_label, v, c) for tp, v, c in frames]


def _nucleus_91_shape(**kw):
    """91 is whole at T238-239, splits at T240, re-forms at T241 under the piece's id."""
    here = (300.0, 300.0, 300.0)
    tracks = {
        91: _series(11, [(238, 1826, here), (239, 1918, here), (240, 860, (300.0, 300.0, 270.0))]),
        455: _series(12, [(240, 1006, (300.0, 300.0, 330.0)), (241, 1866, here), (242, 1877, here), (243, 1796, here)]),
    }
    tracks.update(kw)
    return tracks


@pytest.mark.unit
def test_a_nucleus_split_for_one_frame_is_rejoined_at_that_frame():
    plan = plan_split_rejoins(_nucleus_91_shape())

    assert plan == {240: [[11, 12]]}


@pytest.mark.unit
def test_a_division_is_never_rejoined():
    """Both daughters carry on, and neither alone carries their combined volume."""
    here = (300.0, 300.0, 300.0)
    tracks = {
        5: _series(1, [(99, 900, here), (100, 470, (300.0, 300.0, 275.0))]),
        6: [
            _det(tp, 2, v, (300.0, 300.0, 325.0 + tp - 100), parent=5) for tp, v in ((100, 430), (101, 450), (102, 470))
        ],
    }
    tracks[5] += [_det(101, 1, 480, (300.0, 300.0, 270.0)), _det(102, 1, 500, (300.0, 300.0, 265.0))]

    assert plan_split_rejoins(tracks) == {}


@pytest.mark.unit
def test_a_bead_that_fuses_and_separates_again_is_not_a_piece():
    """Bead 262 at T175: newborn beside a nucleus, fused into it at T176, back at T177."""
    here = (300.0, 300.0, 300.0)
    tracks = {
        182: _series(3, [(174, 1260, here), (175, 1258, here), (176, 1632, here), (177, 1250, here)]),
        262: _series(4, [(175, 397, (300.0, 300.0, 345.0)), (177, 335, (300.0, 300.0, 345.0))]),
    }

    assert plan_split_rejoins(tracks) == {}


@pytest.mark.unit
def test_debris_against_a_nucleus_is_not_a_piece():
    """Apoptotic debris of 61-94 um3 beside a ~1300 um3 nucleus is not half of it."""
    here = (300.0, 300.0, 300.0)
    tracks = {
        116: _series(7, [(213, 1330, here), (214, 1334, here), (215, 1390, here)]),
        372: _series(8, [(214, 61, (300.0, 300.0, 345.0))]),
    }

    assert plan_split_rejoins(tracks) == {}


@pytest.mark.unit
def test_pieces_that_stop_summing_to_the_nucleus_are_not_rejoined():
    """116 at T226 split into 824 + 825, but at T227 it was whole again at 1713 while 418
    carried on beside it as a separate object. Here the two then fuse at T228, so the
    survivor does carry their combined volume -- only the per-frame sum, jumping 1.5x at
    T227, shows that the "pieces" there are two objects, not one nucleus in parts."""
    here = (300.0, 300.0, 300.0)
    tracks = {
        116: _series(9, [(225, 1762, here), (226, 824, (300.0, 300.0, 285.0)), (227, 1713, here), (228, 2450, here)]),
        418: _series(10, [(226, 825, (300.0, 300.0, 315.0)), (227, 821, (300.0, 300.0, 330.0))]),
    }

    assert plan_split_rejoins(tracks) == {}
    assert plan_split_rejoins(tracks, volume_band=(0.75, 1.6)) != {}, "the sum guard is what refuses it"


@pytest.mark.unit
def test_the_applier_joins_each_group_under_its_first_label():
    mask = np.zeros((3, 10, 10), dtype=np.uint16)
    mask[:, :, :4] = 12
    mask[:, :, 4:8] = 11
    mask[:, :, 9] = 30
    out, joined = union_labels(mask, [[11, 12]])

    assert joined == 1
    assert set(np.unique(out)) == {0, 11, 30}
    assert (out[:, :, :8] == 11).all()

    rejoiner = FragmentRejoiner(
        {}, previous_volumes={}, voxel_volume_um3=1.0, median_volume_um3=100.0, unions={5: [[11, 12]]}
    )
    assert (rejoiner.apply(mask, 4) == mask).all(), "only the planned frame is touched"
    assert (rejoiner.apply(mask, 5)[:, :, :8] == 11).all()
    assert rejoiner.summary()["split_nuclei_rejoined"] == 1


@pytest.mark.unit
def test_a_rejoined_nucleus_is_named_after_its_own_track_not_the_smallest_label():
    """The same split with the pieces' labels swapped: the nucleus keeps its anchor piece's label.

    Joined under the smallest id, the re-formed nucleus -- and every later plan keyed on it --
    took whichever label the segmentation happened to number lower.
    """
    swapped = {
        tid: [{**d, "label_id": {11: 12, 12: 11}[d["label_id"]]} for d in dets]
        for tid, dets in _nucleus_91_shape().items()
    }
    plan = plan_split_rejoins(swapped)
    assert plan == {240: [[12, 11]]}

    mask = np.zeros((3, 10, 10), dtype=np.uint16)
    mask[:, :, :4] = 12
    mask[:, :, 4:8] = 11
    out, joined = union_labels(mask, plan[240])
    assert joined == 1
    assert (out[:, :, :8] == 12).all(), "named after nucleus 91's piece, whatever its label"


def _prophase_123_shape():
    """123 split at T225 into 584 + 782 um3 and re-formed at T226 as 1014 while condensing
    towards metaphase. The break relinker continued piece 398 onto half of neighbour 116,
    14.7 um away, so 398's track carries on -- as a different object."""
    tracks = {
        123: _series(
            1,
            [
                (223, 1678, (542.0, 453.0, 614.0)),
                (224, 1648, (550.0, 465.0, 611.0)),
                (225, 584, (553.0, 469.0, 604.0)),
                (226, 1014, (533.0, 481.0, 620.0)),
                (227, 996, (533.0, 485.0, 617.0)),
                (228, 971, (530.0, 469.0, 619.0)),
            ],
        ),
        398: _series(
            2,
            [
                (225, 782, (560.0, 470.0, 651.0)),
                (226, 825, (596.0, 547.0, 596.0)),
                (227, 821, (596.0, 497.0, 595.0)),
                (228, 735, (589.0, 492.0, 595.0)),
            ],
        ),
    }
    return tracks


@pytest.mark.unit
def test_a_piece_whose_track_jumps_onto_another_object_is_rejoined():
    assert plan_split_rejoins(_prophase_123_shape()) == {225: [[1, 2]]}


@pytest.mark.unit
def test_a_division_whose_daughter_track_jumps_away_is_not_rejoined():
    """The departure rule ends the jumping daughter; the one left carries half, not all."""
    here = (300.0, 300.0, 300.0)
    tracks = {
        5: _series(1, [(99, 900, here), (100, 470, (300.0, 300.0, 275.0)), (101, 480, (300.0, 300.0, 270.0))]),
        6: [
            _det(100, 2, 430, (300.0, 300.0, 325.0), parent=5),
            _det(101, 2, 450, (300.0, 400.0, 400.0), parent=5),
            _det(102, 2, 470, (300.0, 400.0, 400.0), parent=5),
        ],
    }

    assert plan_split_rejoins(tracks) == {}


@pytest.mark.unit
def test_terminal_merge_daughter_is_not_rejoined_into_another_nucleus():
    tracks = _nucleus_91_shape()
    tracks[455][0]["terminal_merge"] = {
        "status": "segmentation_merge_candidate",
        "observed_timepoint": 240,
        "observed_object_id": 12,
        "host_previous_object_id": 99,
    }
    assert plan_split_rejoins(tracks) == {}
    tracks[455][0]["terminal_merge"]["host_previous_object_id"] = 11
    assert plan_split_rejoins(tracks) == {240: [[11, 12]]}


@pytest.mark.unit
def test_merge_host_cannot_be_rejoined_to_an_unrelated_anchor():
    tracks = _nucleus_91_shape()
    tracks[999] = _series(33, [(240, 500, (900, 900, 900))])
    tracks[999][0]["terminal_merge"] = {
        "observed_timepoint": 240,
        "observed_object_id": 33,
        "host_previous_object_id": 12,
    }
    assert plan_split_rejoins(tracks) == {}
