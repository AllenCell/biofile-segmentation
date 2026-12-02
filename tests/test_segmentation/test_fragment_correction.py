"""Track-informed fragment correction.

Volume alone cannot separate an over-segmented piece from a real mitotic nucleus
-- both are 150-600 um3. Duration can: at a ~5 min cadence a real mitotic figure
persists ~9-12 frames, so a sub-interphase object whose TRACK lives a few frames
is a piece of the nucleus beside it. This is the evidence a per-frame merger
structurally cannot have.
"""

import numpy as np
import pytest

from bfs2.segmentation.tracker_merge_correction import (
    fragment_targets_from_tracks,
    merge_fragment_labels,
)


def _track(tid, tps, volume, label_id=None):
    """label_id is the SEGMENTATION label, which is what the correction must key on --
    the masks it re-reads have no track ids in them."""
    return [
        {
            "timepoint": t,
            "volume_um3": volume,
            "centroid": [1.0, 1.0, 1.0],
            "label_id": (label_id if label_id is not None else tid) + t,
        }
        for t in tps
    ]


@pytest.mark.unit
def test_short_subinterphase_track_is_flagged():
    tracks = {"7": _track(7, [105, 106, 107], 300.0)}
    targets = fragment_targets_from_tracks(tracks, first_timepoint=100, last_timepoint=200)
    # keyed on label_id (7 + t), NOT the track id 7
    assert targets == {105: {112}, 106: {113}, 107: {114}}


@pytest.mark.unit
def test_a_long_lived_mitotic_nucleus_is_left_alone():
    """12 frames at 150-600 um3 is a real mitotic figure, not a fragment."""
    tracks = {"7": _track(7, list(range(105, 117)), 300.0)}
    assert fragment_targets_from_tracks(tracks, first_timepoint=100, last_timepoint=200) == {}


@pytest.mark.unit
def test_a_full_sized_nucleus_is_never_a_fragment():
    tracks = {"7": _track(7, [105, 106], 900.0)}
    assert fragment_targets_from_tracks(tracks, first_timepoint=100, last_timepoint=200) == {}


@pytest.mark.unit
@pytest.mark.parametrize("tps", [[100, 101], [199, 200]])
def test_tracks_at_the_series_ends_are_spared(tps):
    """A daughter born three frames before the end is legitimately short; merging
    it away would delete a real nucleus at the moment it appears."""
    tracks = {"7": _track(7, tps, 300.0)}
    assert fragment_targets_from_tracks(tracks, first_timepoint=100, last_timepoint=200) == {}


def _piece_and_parent():
    mask = np.zeros((8, 16, 16), dtype=np.uint16)
    mask[2:6, 2:10, 2:14] = 1  # parent
    mask[2:6, 10:12, 2:14] = 2  # piece, sharing a broad face with the parent
    return mask


@pytest.mark.unit
def test_piece_is_merged_into_its_largest_contact_larger_neighbour():
    out, merged, skipped = merge_fragment_labels(_piece_and_parent(), {2}, union_max_voxels=10**9, xp=np)
    assert (merged, skipped) == (1, 0)
    assert set(np.unique(out)) == {0, 1}


@pytest.mark.unit
def test_a_single_plane_mask_is_merged_not_rejected():
    """2D masks (the CTC 2D sequences) have two axes; asking for a third raised and the
    re-track dropped the whole frame."""
    out, merged, skipped = merge_fragment_labels(_piece_and_parent()[3], {2}, union_max_voxels=10**9, xp=np)
    assert (merged, skipped) == (1, 0)
    assert set(np.unique(out)) == {0, 1}


@pytest.mark.unit
def test_union_ceiling_blocks_gluing_a_piece_onto_a_whole_nucleus():
    out, merged, skipped = merge_fragment_labels(_piece_and_parent(), {2}, union_max_voxels=10, xp=np)
    assert (merged, skipped) == (0, 1)
    assert set(np.unique(out)) == {0, 1, 2}


@pytest.mark.unit
def test_a_piece_with_no_neighbour_is_left_alone_not_deleted():
    """Isolated sub-interphase objects are debris, but deleting them is a
    different decision (the volume floor) -- this pass must not do it silently."""
    mask = np.zeros((8, 16, 16), dtype=np.uint16)
    mask[2:6, 2:6, 2:6] = 1
    mask[2:6, 10:14, 10:14] = 2  # not touching
    out, merged, skipped = merge_fragment_labels(mask, {2}, union_max_voxels=10**9, xp=np)
    assert (merged, skipped) == (0, 1)
    assert 2 in set(np.unique(out))


@pytest.mark.unit
def test_two_targets_are_not_merged_into_each_other():
    """Both are pieces; gluing them together makes one bigger piece, not a nucleus."""
    mask = np.zeros((8, 16, 16), dtype=np.uint16)
    mask[2:6, 2:8, 2:14] = 1  # parent
    mask[2:6, 8:10, 2:14] = 2  # piece A
    mask[2:6, 10:12, 2:14] = 3  # piece B, touches A but not the parent
    out, merged, skipped = merge_fragment_labels(mask, {2, 3}, union_max_voxels=10**9, xp=np)
    assert merged == 1, "A merges into the parent; B has no non-target parent"
    assert skipped == 1


@pytest.mark.unit
def test_targets_are_segmentation_label_ids_not_track_ids():
    """The second pass re-reads SEGMENTATION masks, which contain label ids only.
    Keying on track ids matched nothing and the correction silently did nothing."""
    tracks = {"900": [{"timepoint": 105, "volume_um3": 300.0, "label_id": 42}]}
    targets = fragment_targets_from_tracks(tracks, first_timepoint=100, last_timepoint=200)
    assert targets == {105: {42}}, "must use label_id 42, not track id 900"


@pytest.mark.unit
def test_run_refuses_a_directory_holding_several_positions(tmp_path):
    """Targets are keyed on (timepoint, label) of ONE tracking file; applying the first
    position's targets to every position's masks would merge unrelated labels."""
    import json

    from bfs2.segmentation.tracker_merge_correction import run_fragment_correction

    for pos in ("S0", "S1"):
        d = tmp_path / pos
        d.mkdir()
        (d / "tracking_data.json").write_text(json.dumps({"tracks": {}}))
    with pytest.raises(ValueError, match="2 tracking_data.json"):
        run_fragment_correction(tmp_path, tmp_path / "out", voxel_volume_um3=1.0)


@pytest.mark.unit
def test_two_pieces_on_one_parent_must_fit_the_ceiling_together():
    """Each piece fits alongside the parent alone; both together exceed the cap."""
    mask = np.zeros((4, 16, 16), dtype=np.uint16)
    mask[:, 4:12, 4:12] = 1  # parent: 256 voxels
    mask[:, 4:12, 12:14] = 2  # piece A: 64
    mask[:, 4:12, 2:4] = 3  # piece B: 64, other side
    out, merged, skipped = merge_fragment_labels(mask, {2, 3}, union_max_voxels=256 + 64, xp=np)
    assert (merged, skipped) == (1, 1)
    assert int((out == 1).sum()) <= 256 + 64


@pytest.mark.unit
def test_run_reads_timepoints_longer_than_four_digits(tmp_path):
    import json

    import tifffile

    from bfs2.segmentation.tracker_merge_correction import run_fragment_correction

    tracks = {
        "7": [{"timepoint": 12345, "volume_um3": 64.0, "label_id": 2}],
        "8": [{"timepoint": t, "volume_um3": 5000.0, "label_id": 1} for t in (12300, 12400)],
    }
    (tmp_path / "tracking_data.json").write_text(json.dumps({"tracks": tracks}))
    tifffile.imwrite(tmp_path / "pos_C1_T12345_tracked.tif", _piece_and_parent())
    summary = run_fragment_correction(tmp_path, tmp_path / "out", voxel_volume_um3=1.0)
    out = tifffile.imread(tmp_path / "out" / "pos_C1_T12345_cp_masks.tif")
    assert 2 not in set(np.unique(out)), summary


@pytest.mark.unit
def test_which_of_two_pieces_fits_the_ceiling_does_not_depend_on_their_labels():
    """The fixture above with the pieces' labels swapped: the same piece is merged."""
    mask = np.zeros((4, 16, 16), dtype=np.uint16)
    mask[:, 4:12, 4:12] = 1
    mask[:, 4:12, 12:14] = 3  # piece A, now numbered after B
    mask[:, 4:12, 2:4] = 2  # piece B
    reference, _, _ = merge_fragment_labels(
        np.where(mask == 2, 3, np.where(mask == 3, 2, mask)).astype(np.uint16), {2, 3}, union_max_voxels=320, xp=np
    )
    out, merged, skipped = merge_fragment_labels(mask, {2, 3}, union_max_voxels=320, xp=np)

    assert (merged, skipped) == (1, 1)
    assert ((out == 1) == (reference == 1)).all(), "the same piece joins the parent"


@pytest.mark.parametrize("left, right", [(1, 3), (3, 1)])
@pytest.mark.unit
def test_a_piece_touching_two_neighbours_equally_joins_the_same_one_whatever_their_labels(left, right):
    """A contact tie used to go to the larger label; it now goes to the neighbour that comes first."""
    mask = np.zeros((4, 16, 24), dtype=np.uint16)
    mask[:, 4:12, 2:10] = left
    mask[:, 4:12, 10:12] = 2  # the piece, touching both over one face
    mask[:, 4:12, 12:20] = right

    out, merged, _ = merge_fragment_labels(mask, {2}, union_max_voxels=10**9, xp=np)

    assert merged == 1
    assert (out[:, 4:12, 10:12] == left).all()
