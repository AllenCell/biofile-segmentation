"""Basic tests for NucleusTracker class.

These tests validate core tracking functionality using synthetic data.
"""

import os
import sys
from unittest.mock import patch

import numpy as np
import pytest

# Skip all tests in this module if scipy is not available (required for tracking)
scipy = pytest.importorskip("scipy", reason="scipy not installed")

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

# Force CPU mode for tests to avoid CUDA driver issues in CI
import bfs2.tracking.nucleus_tracker as tracker_module

tracker_module.USE_GPU = False

from bfs2.tracking import Nucleus, NucleusTracker, extract_nuclei_from_mask


@pytest.mark.unit
def test_nucleus_creation():
    """Test Nucleus object creation."""
    centroid = (10.0, 20.0, 30.0)
    nucleus = Nucleus(label_id=1, mask=None, timepoint=1, centroid=centroid, area=100)

    assert nucleus.label_id == 1
    assert nucleus.timepoint == 1
    assert nucleus.centroid == centroid
    assert nucleus.area == 100
    assert nucleus.track_id is None


@pytest.mark.unit
def test_extract_nuclei_from_mask():
    """Test nucleus extraction from labeled mask."""
    # Create simple 3D mask with two nuclei
    mask = np.zeros((10, 10, 10), dtype=np.uint16)
    mask[2:5, 2:5, 2:5] = 1  # First nucleus
    mask[6:9, 6:9, 6:9] = 2  # Second nucleus

    nuclei = extract_nuclei_from_mask(mask, timepoint=1)

    assert len(nuclei) == 2
    assert all(n.timepoint == 1 for n in nuclei)
    assert all(n.area > 0 for n in nuclei)
    assert all(n.centroid is not None for n in nuclei)


@pytest.mark.unit
def test_tracker_initialization():
    """Test NucleusTracker initialization."""
    tracker = NucleusTracker(search_radius=50.0, enable_mitosis=True, max_jump_factor=1.9, z_scale=3.125)

    assert tracker.search_radius == 50.0
    assert tracker.enable_mitosis is True
    assert tracker.max_jump_factor == 1.9
    assert tracker.z_scale == 3.125
    assert tracker.next_track_id == 1
    assert len(tracker.tracks) == 0


@pytest.mark.unit
def test_first_timepoint_tracking():
    """Test tracking of first timepoint."""
    # Create simple mask
    mask = np.zeros((10, 10, 10), dtype=np.uint16)
    mask[2:5, 2:5, 2:5] = 1

    nuclei = extract_nuclei_from_mask(mask, timepoint=1)
    tracker = NucleusTracker(search_radius=50.0)

    tracker.add_timepoint(1, nuclei, mask)
    tracker.track_timepoint(1)

    assert len(tracker.tracks) == 1
    assert tracker.next_track_id == 2
    assert all(n.track_id == 1 for n in nuclei)


@pytest.mark.unit
def test_two_timepoint_tracking():
    """Test tracking across two timepoints."""
    from bfs2.utils.context import context_scope

    with context_scope(analysis_id="test", stage="tracking"):
        tracker = NucleusTracker(search_radius=50.0)

        # Frame 1: single nucleus at position (5, 5, 5)
        mask1 = np.zeros((10, 10, 10), dtype=np.uint16)
        mask1[3:6, 3:6, 3:6] = 1  # 3x3x3 cube = 27 voxels

        nuclei1 = extract_nuclei_from_mask(mask1, timepoint=1)
        tracker.add_timepoint(1, nuclei1, mask1)
        tracker.track_timepoint(1)

        # Frame 2: nucleus moved slightly - now with ~30% overlap
        mask2 = np.zeros((10, 10, 10), dtype=np.uint16)
        mask2[4:7, 4:7, 4:7] = 1  # 3x3x3 cube = 27 voxels, overlaps 2x2x2=8 voxels

        nuclei2 = extract_nuclei_from_mask(mask2, timepoint=2)
        tracker.add_timepoint(2, nuclei2, mask2)
        tracker.track_timepoint(2)

        # Should have one continuous track with 2 timepoints
        # The tracker may create tracks starting from ID 1
        assert len(tracker.tracks) == 1
        # Get the first (and only) track
        track_id = list(tracker.tracks.keys())[0]
        assert len(tracker.tracks[track_id]) == 2
        assert tracker.tracks[track_id][0].timepoint == 1
        assert tracker.tracks[track_id][1].timepoint == 2


@pytest.mark.unit
def test_build_tracked_mask():
    """Test building tracked mask from assignments."""
    tracker = NucleusTracker(search_radius=50.0)

    mask = np.zeros((10, 10, 10), dtype=np.uint16)
    mask[2:5, 2:5, 2:5] = 1
    mask[6:9, 6:9, 6:9] = 2

    nuclei = extract_nuclei_from_mask(mask, timepoint=1)
    tracker.add_timepoint(1, nuclei, mask)
    tracker.track_timepoint(1)

    tracked_mask = tracker.build_tracked_mask(1, mask)

    assert tracked_mask is not None
    assert tracked_mask.shape == mask.shape
    assert np.max(tracked_mask) > 0  # Has track IDs assigned


@pytest.mark.unit
def test_tracking_statistics():
    """Test tracking statistics computation."""
    tracker = NucleusTracker(search_radius=50.0)

    mask = np.zeros((10, 10, 10), dtype=np.uint16)
    mask[2:5, 2:5, 2:5] = 1

    nuclei = extract_nuclei_from_mask(mask, timepoint=1)
    tracker.add_timepoint(1, nuclei, mask)
    tracker.track_timepoint(1)

    stats = tracker.get_tracking_statistics()

    assert stats["total_tracks"] == 1
    assert stats["total_nuclei"] == 1
    assert stats["avg_track_length"] == 1.0
    assert stats["timepoints_processed"] == 1


@pytest.mark.unit
def test_tracker_has_no_dead_track_history_attribute():
    """ISSUE 10: the unused per-frame ``track_history`` state was removed.

    It was reset to {} on every add_timepoint (discarding whatever the matchers
    wrote) and never read back, so it was dead state. Confirm the attribute is
    gone and that multi-frame tracking still links a moving nucleus into one
    continuous track (i.e. cross-frame tracking never depended on it).
    """
    tracker = NucleusTracker(search_radius=50.0)
    assert not hasattr(tracker, "track_history")

    mask1 = np.zeros((10, 10, 10), dtype=np.uint16)
    mask1[3:6, 3:6, 3:6] = 1
    nuclei1 = extract_nuclei_from_mask(mask1, timepoint=1)
    tracker.add_timepoint(1, nuclei1, mask1)
    tracker.track_timepoint(1)

    mask2 = np.zeros((10, 10, 10), dtype=np.uint16)
    mask2[4:7, 4:7, 4:7] = 1  # overlaps frame 1
    nuclei2 = extract_nuclei_from_mask(mask2, timepoint=2)
    tracker.add_timepoint(2, nuclei2, mask2)
    tracker.track_timepoint(2)

    # add_timepoint no longer wipes any per-frame history attribute.
    assert not hasattr(tracker, "track_history")
    # One continuous 2-frame track.
    assert len(tracker.tracks) == 1
    (track,) = tracker.tracks.values()
    assert [n.timepoint for n in track] == [1, 2]


@pytest.mark.unit
def test_multiframe_overlap_with_gap_closing_disabled():
    """T16-latent: overlap tracking must work across frames when gap closing is off.

    With ``enable_gap_closing=False`` ``add_timepoint`` used to reset
    ``timepoint_masks`` to only the current frame, so the next
    ``_track_overlap`` raised ``KeyError`` looking up the previous frame's mask.
    The fix keeps just the frames overlap needs (the previous frame) while
    staying bounded. A moving nucleus must link into one continuous track.
    """
    tracker = NucleusTracker(search_radius=50.0, enable_gap_closing=False)

    frames = []
    for t, lo in enumerate((3, 4, 5), start=1):
        mask = np.zeros((10, 10, 10), dtype=np.uint16)
        mask[lo : lo + 3, lo : lo + 3, lo : lo + 3] = 1  # overlaps the prior frame
        nuclei = extract_nuclei_from_mask(mask, timepoint=t)
        tracker.add_timepoint(t, nuclei, mask)
        tracker.track_timepoint(t)  # must not KeyError on the prev-frame mask
        frames.append(mask)

    # One continuous 3-frame track (overlap linking survived all frames).
    assert len(tracker.tracks) == 1
    (track,) = tracker.tracks.values()
    assert [n.timepoint for n in track] == [1, 2, 3]

    # Memory stays bounded: only the most recent frames are retained.
    assert len(tracker.timepoint_masks) <= 2


@pytest.mark.unit
def test_add_timepoint_preserves_prev_mask_when_gap_closing_disabled():
    """T16-latent: the immediately preceding frame's mask is retained.

    Direct check on ``add_timepoint`` state: after adding a second frame with
    gap closing disabled, the previous frame's mask must still be present (so
    ``_track_overlap`` can read it) rather than dropped.
    """
    tracker = NucleusTracker(search_radius=50.0, enable_gap_closing=False)

    mask1 = np.zeros((6, 6, 6), dtype=np.uint16)
    mask1[1:4, 1:4, 1:4] = 1
    tracker.add_timepoint(1, extract_nuclei_from_mask(mask1, timepoint=1), mask1)

    mask2 = np.zeros((6, 6, 6), dtype=np.uint16)
    mask2[2:5, 2:5, 2:5] = 1
    tracker.add_timepoint(2, extract_nuclei_from_mask(mask2, timepoint=2), mask2)

    assert 1 in tracker.timepoint_masks  # prior frame preserved for overlap
    assert 2 in tracker.timepoint_masks


@pytest.mark.unit
def test_window_commit_does_not_wedge_when_overlap_raises():
    """Regression: a single frame's linking error must not wedge the window.

    Previously, if ``_track_overlap`` raised, ``window_timepoints`` was never
    advanced (the ``popleft`` sat after the call), so every subsequent frame
    retried the same head frame and — once its cached mask had been pruned —
    failed forever with ``KeyError`` on ``timepoint_masks[prev_timepoint]``.
    The window must always advance, converting a total-position failure into a
    single-frame warning.
    """
    tracker = NucleusTracker(search_radius=50.0, global_window=6)

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated linking failure")

    tracker._track_overlap = _boom  # emulate a per-frame tracking error

    committed = []
    for t in range(1, 11):
        mask = np.zeros((10, 10, 10), dtype=np.uint16)
        mask[3:6, 3:6, 3:6] = 1
        nuclei = extract_nuclei_from_mask(mask, timepoint=t)
        tracker.add_timepoint(t, nuclei, mask)
        committed.extend(tracker.track_timepoint(t))  # must not raise

    # Every frame past the first committed despite the linking failures, and the
    # window stayed bounded rather than growing unbounded.
    assert committed == list(range(1, 10))
    assert len(tracker.window_timepoints) <= max(2, tracker.global_window)

    # No silent data loss: every committed frame's nuclei still received a
    # track_id (degraded to singleton tracks) so build_tracked_mask keeps them
    # instead of dropping unlabeled nuclei to background.
    for t in committed:
        assert all(n.track_id is not None for n in tracker.timepoint_nuclei[t])


@pytest.mark.unit
def test_window_commit_survives_missing_cached_mask():
    """Regression for the reported ``KeyError`` on ``timepoint_masks[prev_timepoint]``.

    When the oldest window frame's mask has been pruned, committing it must not
    raise: the frame is still returned as committed and the window advances.
    """
    tracker = NucleusTracker(search_radius=50.0, global_window=6)

    for t in (1, 2):
        mask = np.zeros((10, 10, 10), dtype=np.uint16)
        mask[3:6, 3:6, 3:6] = 1
        tracker.add_timepoint(t, extract_nuclei_from_mask(mask, timepoint=t), mask)

    tracker.window_timepoints.clear()
    tracker.window_timepoints.extend([1, 2])
    del tracker.timepoint_masks[1]  # emulate the pruned-mask desync seen in the field

    committed = tracker._optimize_window_and_commit_first()  # must not KeyError

    assert committed == [1]
    assert list(tracker.window_timepoints) == [2]  # advanced past the stuck frame


@pytest.mark.unit
def test_save_tracking_data_writes_json_pickle_and_lut(tmp_path):
    """save_tracking_data writes tracking_data.json/.pkl + object_id_to_track_id.csv.

    Regression: all three write sites are wrapped in win_safe_path so that on
    Windows the file open() does not ENOENT for paths over MAX_PATH. On POSIX
    win_safe_path is a no-op so this test just validates the wiring works.
    """
    tracker = NucleusTracker(search_radius=50.0)

    mask = np.zeros((10, 10, 10), dtype=np.uint16)
    mask[2:5, 2:5, 2:5] = 1
    nuclei = extract_nuclei_from_mask(mask, timepoint=1)
    tracker.add_timepoint(1, nuclei, mask)
    tracker.track_timepoint(1)

    tracker.save_tracking_data(str(tmp_path), position_key="pos_test")

    pos_dir = tmp_path / "pos_test"
    assert (pos_dir / "tracking_data.json").is_file()
    assert (pos_dir / "tracking_data.pkl").is_file()
    assert (pos_dir / "object_id_to_track_id.csv").is_file()


@pytest.mark.unit
def test_object_id_lut_dataframe_carries_scene_id_and_track_id():
    """The in-memory LUT holds the same rows _save_object_id_lut writes."""
    tracker = NucleusTracker()
    tracker.tracks = {
        7: [Nucleus(label_id=3, mask=None, timepoint=1, centroid=(0.0, 0.0, 0.0), area=1)],
        99: [Nucleus(label_id=7, mask=None, timepoint=1, centroid=(0.0, 0.0, 0.0), area=1)],
    }

    lut = tracker.object_id_lut_dataframe("pos_test")

    assert list(lut.columns) == ["scene_id", "timepoint", "object_id", "track_id", "parent_id"]
    assert sorted(zip(lut["object_id"], lut["track_id"], strict=False)) == [(3, 7), (7, 99)]
    assert set(lut["scene_id"]) == {"pos_test"}
    assert "scene_id" not in tracker.object_id_lut_dataframe().columns


@pytest.mark.unit
def test_split_on_phenotype_resolves_labels_through_the_in_memory_lut():
    """Predictions are keyed by label_id: the split must land on the track owning that label."""
    pd = pytest.importorskip("pandas")

    tracker = NucleusTracker()
    tracker.tracks = {
        7: [Nucleus(label_id=3, mask=None, timepoint=t, centroid=(0.0, 0.0, 0.0), area=1) for t in (1, 2)],
        99: [Nucleus(label_id=7, mask=None, timepoint=t, centroid=(0.0, 0.0, 0.0), area=1) for t in (1, 2)],
    }
    tracker.next_track_id = 100
    predictions_df = pd.DataFrame(
        {
            "object_id": [7, 7],
            "timepoint": [1, 2],
            "predicted_class": ["mitotic", "interphase"],
            "confidence": [0.9, 0.9],
        }
    )

    num_splits = tracker.split_on_phenotype(
        predictions_df=predictions_df, split_transitions=[("mitotic", "interphase")]
    )

    assert num_splits == 1
    assert len(tracker.tracks[7]) == 2  # label 7 is not track 7
    assert len(tracker.tracks[99]) == 1
    assert tracker.tracks[100][0].parent_id == 99


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
