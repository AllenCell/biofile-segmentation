"""Tests for clean_mitotic_lineages post-processing function."""

import pytest

from bfs2.tracking.nucleus_tracker import Nucleus
from bfs2.tracking.track_postprocessing import clean_mitotic_lineages


def _make_nucleus(label_id, timepoint, area=1000, track_id=None, parent_id=None):
    """Create a Nucleus with minimal attributes for testing."""
    n = Nucleus(label_id, None, timepoint, (0.0, 0.0, 0.0), area)
    n.track_id = track_id
    n.parent_id = parent_id
    n.volume_um3 = area * 0.145**3  # ~0.00305 um^3 per voxel
    return n


def _make_tracks(specs):
    """Build tracks_dict from a list of (track_id, parent_id, timepoints, area) tuples."""
    tracks = {}
    for tid, parent_id, timepoints, area in specs:
        nuclei = []
        for tp in timepoints:
            n = _make_nucleus(tid, tp, area=area, track_id=tid, parent_id=parent_id)
            nuclei.append(n)
        # Only first nucleus has parent_id set (convention)
        for i, n in enumerate(nuclei):
            if i > 0:
                n.parent_id = None
        tracks[tid] = nuclei
    return tracks


@pytest.mark.unit
class TestCleanMitoticLineages:
    def test_single_frame_daughter_removed(self):
        """Single-frame daughter tracks should be removed."""
        parent = _make_nucleus(1, 10, area=2000, track_id=100)
        parent.children_ids = [101, 102]

        tracks = {
            100: [parent],
            101: [_make_nucleus(2, 11, area=900, track_id=101, parent_id=100)],  # 1 frame
            102: [
                _make_nucleus(3, 11, area=1000, track_id=102, parent_id=100),
                _make_nucleus(3, 12, area=1000, track_id=102),
                _make_nucleus(3, 13, area=1000, track_id=102),
            ],
        }

        stats = clean_mitotic_lineages(tracks, min_daughter_track_length=2)
        assert tracks[101][0].parent_id is None, "a rejected daughter is detached, not deleted"
        assert 102 in tracks
        assert stats["removed_short"] == 1
        assert 101 not in tracks[100][0].children_ids

    def test_multi_frame_daughter_kept(self):
        """Daughters with enough frames should survive."""
        parent = _make_nucleus(1, 10, area=2000, track_id=100)
        parent.children_ids = [101, 102]

        tracks = {
            100: [parent],
            101: [
                _make_nucleus(2, 11, area=900, track_id=101, parent_id=100),
                _make_nucleus(2, 12, area=950, track_id=101),
                _make_nucleus(2, 13, area=920, track_id=101),
            ],
            102: [
                _make_nucleus(3, 11, area=1000, track_id=102, parent_id=100),
                _make_nucleus(3, 12, area=1050, track_id=102),
            ],
        }

        stats = clean_mitotic_lineages(tracks, min_daughter_track_length=2)
        assert 101 in tracks
        assert 102 in tracks
        assert stats["removed_short"] == 0

    def test_multiway_split_reduced_to_two(self):
        """Parents with >2 daughters should keep only the best 2."""
        parent = _make_nucleus(1, 10, area=2000, track_id=100)
        parent.children_ids = [101, 102, 103, 104]

        tracks = {
            100: [parent],
            # Good daughter: 3 frames, ~half parent volume
            101: [
                _make_nucleus(2, 11, area=950, track_id=101, parent_id=100),
                _make_nucleus(2, 12, area=980, track_id=101),
                _make_nucleus(2, 13, area=960, track_id=101),
            ],
            # Good daughter: 3 frames, ~half parent volume
            102: [
                _make_nucleus(3, 11, area=1000, track_id=102, parent_id=100),
                _make_nucleus(3, 12, area=1020, track_id=102),
                _make_nucleus(3, 13, area=1010, track_id=102),
            ],
            # Bad: only 2 frames, tiny
            103: [
                _make_nucleus(4, 11, area=100, track_id=103, parent_id=100),
                _make_nucleus(4, 12, area=90, track_id=103),
            ],
            # Bad: only 2 frames, tiny
            104: [
                _make_nucleus(5, 11, area=50, track_id=104, parent_id=100),
                _make_nucleus(5, 12, area=40, track_id=104),
            ],
        }

        stats = clean_mitotic_lineages(tracks, min_daughter_track_length=2, max_daughters_per_parent=2)
        assert stats["removed_multiway"] == 2
        # Best 2 by length should be kept (101, 102 have 3 frames)
        assert 101 in tracks
        assert 102 in tracks

    def test_small_daughter_removed(self):
        """Daughters below min_daughter_volume_um3 should be removed."""
        parent = _make_nucleus(1, 10, area=2000, track_id=100)
        parent.children_ids = [101, 102]

        small_n = _make_nucleus(2, 11, area=50, track_id=101, parent_id=100)
        small_n.volume_um3 = 10.0  # Very small

        big_d1 = _make_nucleus(3, 11, area=1000, track_id=102, parent_id=100)
        big_d1.volume_um3 = 500.0  # Above threshold
        big_d2 = _make_nucleus(3, 12, area=1050, track_id=102)
        big_d2.volume_um3 = 520.0

        tracks = {
            100: [parent],
            101: [
                small_n,
                _make_nucleus(2, 12, area=50, track_id=101),
            ],
            102: [big_d1, big_d2],
        }

        stats = clean_mitotic_lineages(tracks, min_daughter_volume_um3=100.0)
        assert tracks[101][0].parent_id is None, "a rejected daughter is detached, not deleted"
        assert 101 not in tracks[100][0].children_ids
        assert 102 in tracks
        assert stats["removed_small"] == 1

    def test_dangling_reference_cleaned(self):
        """Parent children_ids pointing to nonexistent tracks should be cleaned."""
        parent = _make_nucleus(1, 10, area=2000, track_id=100)
        parent.children_ids = [101, 999]  # 999 doesn't exist

        tracks = {
            100: [parent],
            101: [
                _make_nucleus(2, 11, area=1000, track_id=101, parent_id=100),
                _make_nucleus(2, 12, area=1000, track_id=101),
            ],
        }

        stats = clean_mitotic_lineages(tracks)
        assert 999 not in tracks[100][0].children_ids
        assert 101 in tracks[100][0].children_ids
        assert stats["orphaned_refs_cleaned"] == 1


def _mother_with_two_events():
    """W1-P11 founder 4: the T3-T13 mother holds two long daughters from T6 (born while it
    lived) and the two from its real T14 division, which are shorter."""
    return _make_tracks(
        [
            (3, None, range(3, 14), 1000),
            (4, 3, range(6, 30), 900),
            (5, 3, range(6, 324), 900),
            (8, 3, range(14, 108), 500),
            (9, 3, range(14, 42), 500),
        ]
    )


@pytest.mark.unit
def test_clean_mitotic_lineages_birth_order_keeps_the_division_after_the_mother_ends():
    """Daughters born while their mother lived go first, so the T14 pair survives."""
    tracks = _mother_with_two_events()
    tracks[3][-1].children_ids = [4, 5, 8, 9]

    stats = clean_mitotic_lineages(tracks, drop_daughters_born_early=True)

    assert {k for k, ns in tracks.items() if ns[0].parent_id == 3} == {8, 9}
    assert tracks[4][0].parent_id is None and tracks[5][0].parent_id is None
    assert stats["removed_born_early"] == 2
    assert stats["removed_multiway"] == 0
    assert tracks[3][-1].children_ids == [8, 9]


@pytest.mark.unit
def test_clean_mitotic_lineages_without_birth_order_keeps_the_two_longest():
    """The default ranking is unchanged: the two longest daughters, here one from each event."""
    tracks = _mother_with_two_events()

    stats = clean_mitotic_lineages(tracks)

    assert {k for k, ns in tracks.items() if ns[0].parent_id == 3} == {5, 8}
    assert "removed_born_early" not in stats
    assert stats["removed_multiway"] == 2


@pytest.mark.unit
def test_clean_mitotic_lineages_birth_order_leaves_a_two_daughter_division_alone():
    """A mother with two daughters is not a multi-way split, whenever they were born."""
    tracks = _make_tracks([(3, None, range(3, 14), 1000), (4, 3, range(6, 30), 900), (8, 3, range(14, 40), 500)])

    stats = clean_mitotic_lineages(tracks, drop_daughters_born_early=True)

    assert tracks[4][0].parent_id == 3 and tracks[8][0].parent_id == 3
    assert stats["removed_born_early"] == 0


@pytest.mark.unit
def test_clean_mitotic_lineages_birth_order_still_ranks_three_daughters_after_the_mother():
    """Three daughters all born after the mother ended: the length ranking still decides."""
    tracks = _make_tracks(
        [
            (3, None, range(3, 14), 1000),
            (7, 3, range(14, 20), 500),
            (8, 3, range(14, 108), 500),
            (9, 3, range(14, 42), 500),
        ]
    )

    stats = clean_mitotic_lineages(tracks, drop_daughters_born_early=True)

    assert {k for k, ns in tracks.items() if ns[0].parent_id == 3} == {8, 9}
    assert stats["removed_born_early"] == 0
    assert stats["removed_multiway"] == 1


@pytest.mark.unit
def test_extract_nuclei_min_volume():
    """Verify min_volume_um3 filtering in extract_nuclei_from_mask."""
    import numpy as np

    from bfs2.tracking.nucleus_tracker import extract_nuclei_from_mask

    mask = np.zeros((10, 10, 10), dtype=np.uint16)
    mask[2:5, 2:5, 2:5] = 1  # 27 voxels
    mask[7, 7, 7] = 2  # 1 voxel

    voxel_size = (1.0, 1.0, 1.0)  # 1 um^3 per voxel

    # No filter: both nuclei
    nuclei = extract_nuclei_from_mask(mask, timepoint=1, voxel_size=voxel_size)
    assert len(nuclei) == 2

    # Filter at 10 um^3: only the 27-voxel nucleus
    nuclei = extract_nuclei_from_mask(mask, timepoint=1, voxel_size=voxel_size, min_volume_um3=10.0)
    assert len(nuclei) == 1
    assert nuclei[0].label_id == 1
    assert nuclei[0].volume_um3 == 27.0
