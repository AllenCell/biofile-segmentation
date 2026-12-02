"""Track ids must be able to come out contiguous.

Ids are handed out monotonically and then tracks are deleted -- by mitosis
rewiring, fragment correction, the continuation merge and the quality filters --
and nothing compacted what was left. The annotated lattice run produced 388
tracks numbered 1..565 with 177 holes.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.tracking.nucleus_tracker import Nucleus
from bfs2.tracking.orchestrator import apply_track_id_remap, compact_track_ids


def _n(tp, tid, parent=None, children=None):
    n = Nucleus(label_id=1, mask=None, timepoint=tp, centroid=(0.0, 0.0, 0.0), area=100)
    n.track_id = tid
    n.parent_id = parent
    n.children_ids = list(children or [])
    return n


@pytest.mark.unit
def test_holes_are_closed():
    tracks = {1: [_n(0, 1)], 5: [_n(1, 5)], 99: [_n(2, 99)]}
    remap = compact_track_ids(tracks)
    out = apply_track_id_remap(tracks, remap)
    assert sorted(out) == [1, 2, 3]


@pytest.mark.unit
def test_an_already_contiguous_set_is_untouched():
    """No remap means the caller can skip rewriting every mask on disk."""
    tracks = {1: [_n(0, 1)], 2: [_n(1, 2)], 3: [_n(2, 3)]}
    assert compact_track_ids(tracks) == {}


@pytest.mark.unit
def test_numbering_follows_first_appearance():
    """A lower id must still mean an earlier track."""
    tracks = {50: [_n(0, 50)], 7: [_n(9, 7)], 80: [_n(4, 80)]}
    out = apply_track_id_remap(tracks, compact_track_ids(tracks))
    assert min(n.timepoint for n in out[1]) == 0
    assert min(n.timepoint for n in out[2]) == 4
    assert min(n.timepoint for n in out[3]) == 9


@pytest.mark.unit
def test_lineage_is_carried_through_the_remap():
    """parent_id and children_ids must be rewritten, or lineage silently breaks."""
    tracks = {10: [_n(0, 10, children=[40, 60])], 40: [_n(1, 40, parent=10)], 60: [_n(1, 60, parent=10)]}
    out = apply_track_id_remap(tracks, compact_track_ids(tracks))
    parent_new = out[1][0]
    assert sorted(parent_new.children_ids) == [2, 3]
    assert out[2][0].parent_id == 1 and out[3][0].parent_id == 1


@pytest.mark.unit
def test_every_nucleus_in_a_track_is_renumbered():
    tracks = {77: [_n(0, 77), _n(1, 77), _n(2, 77)]}
    out = apply_track_id_remap(tracks, compact_track_ids(tracks))
    assert all(n.track_id == 1 for n in out[1])


@pytest.mark.unit
def test_empty_input():
    assert compact_track_ids({}) == {}
    assert apply_track_id_remap({}, {}) == {}


@pytest.mark.unit
def test_compaction_never_fuses_a_filtered_label_with_a_renumbered_survivor(tmp_path):
    """A filtered track's label must not end up sharing an id with a survivor.

    The quality filters drop tracks from the JSON but leave their labels in the
    already-written masks. Compaction then renumbers survivors 10,20,30 -> 1,2,3;
    a filtered label left at id 3 used to be fused with survivor 30 (now 3) --
    8 voxels under one label, two objects, measured on the pre-fix code.
    """
    import numpy as np
    import tifffile

    from bfs2.tracking.orchestrator import _relabel_tracked_masks

    mask = np.zeros((1, 10, 10), np.uint16)
    mask[0, 0:2, 0:2] = 10
    mask[0, 3:5, 3:5] = 20
    mask[0, 6:8, 6:8] = 30
    mask[0, 8:10, 0:2] = 3  # filtered track, label left behind in the mask
    tifffile.imwrite(tmp_path / "s_T0001_tracked.tif", mask)

    tracks = {10: [_n(1, 10)], 20: [_n(1, 20)], 30: [_n(1, 30)]}
    remap = compact_track_ids(tracks)
    _relabel_tracked_masks(tmp_path, remap, keep_old_ids=set(tracks), orphan_floor=len(tracks))

    out = tifffile.imread(tmp_path / "s_T0001_tracked.tif")
    for new_id in (1, 2, 3):
        assert int((out == new_id).sum()) == 4, f"survivor {new_id} must own exactly its own 4 voxels"
    orphan_labels = set(np.unique(out[0, 8:10, 0:2]).tolist())
    assert orphan_labels and orphan_labels.isdisjoint({0, 1, 2, 3}), orphan_labels


@pytest.mark.unit
def test_non_compacting_relabel_leaves_unlisted_labels_alone(tmp_path):
    """The continuation merge passes no keep set: other labels pass through."""
    import numpy as np
    import tifffile

    from bfs2.tracking.orchestrator import _relabel_tracked_masks

    mask = np.zeros((1, 4, 4), np.uint16)
    mask[0, 0:2, 0:2] = 7
    mask[0, 2:4, 2:4] = 9
    tifffile.imwrite(tmp_path / "s_T0001_tracked.tif", mask)
    _relabel_tracked_masks(tmp_path, {9: 5})
    out = tifffile.imread(tmp_path / "s_T0001_tracked.tif")
    assert int((out == 7).sum()) == 4 and int((out == 5).sum()) == 4


@pytest.mark.unit
def test_parallel_relabel_rewrites_every_file_and_leaves_no_temp_files(tmp_path):
    """Files are relabeled side by side; each must come out right and be renamed into place."""
    import tifffile

    from bfs2.tracking.orchestrator import _relabel_tracked_masks

    for t in range(8):
        m = np.zeros((4, 6, 6), dtype=np.uint16)
        m[:, :3] = 9
        m[:, 3:] = t + 1
        tifffile.imwrite(tmp_path / f"x_T{t:04d}_tracked.tif", m, compression="zlib")

    _relabel_tracked_masks(tmp_path, {9: 50}, max_workers=4)

    for t in range(8):
        out = tifffile.imread(tmp_path / f"x_T{t:04d}_tracked.tif")
        assert set(np.unique(out)) == {50, t + 1}
    assert not list(tmp_path.glob("*.tmp"))
