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

import bfs2.tracking.nucleus_tracker as tracker_module
from bfs2.tracking import Nucleus, NucleusTracker, extract_nuclei_from_mask


@pytest.fixture(autouse=True)
def _cpu_tracking(monkeypatch):
    """Force CPU mode for each test (avoids CUDA driver issues in CI), restored afterwards.

    Assigning it at import time never undid it, so the GPU path stayed off for every later
    tracking test on the same xdist worker, not just this file's.
    """
    monkeypatch.setattr(tracker_module, "USE_GPU", False)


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

    # Frames commit as the window SLIDES, so the trailing ``global_window`` frames
    # are still held (the caller flushes them -- see the global-window flush in
    # tracking/orchestrator.py). This used to assert every frame committed
    # immediately, which was the defect: the window was being committed and popped
    # on every timepoint, so it never grew past 2 and ``global_window`` was inert.
    windowed = list(committed)
    assert windowed == list(range(1, 10 - tracker.global_window + 1))
    assert len(tracker.window_timepoints) == tracker.global_window
    assert len(tracker.window_timepoints) <= max(2, tracker.global_window)

    # Flushing the tail the way the orchestrator does commits the rest, so no frame
    # is lost -- the anti-wedge guarantee this test exists for.
    while len(tracker.window_timepoints) > 0:
        if len(tracker.window_timepoints) >= 2:
            committed.extend(tracker._optimize_window_and_commit_first())
        else:
            committed.append(tracker.window_timepoints.popleft())
    assert committed == list(range(1, 11))

    # No silent data loss: every committed frame's nuclei still received a
    # track_id (degraded to singleton tracks) so build_tracked_mask keeps them
    # instead of dropping unlabeled nuclei to background.
    # Scoped to frames committed through the window path. The final frame of the
    # flush is popped without a link step, so when EVERY link raises (as here) it
    # legitimately has no track ids; in a normal run it is linked as t1 of the
    # preceding pair.
    for t in windowed:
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


@pytest.mark.unit
def test_gap_closing_bounds_the_real_timepoint_distance_not_the_window_index():
    """A missing frame must not let a gap exceed max_gap_length.

    The window holds whatever timepoints survived, so with a hole its k-th entry is
    more than k frames from t0. Bounding the index meant a max_gap_length of 3 could
    silently close a gap of 5. On a contiguous series the two agree, which is why this
    stayed invisible.
    """
    from bfs2.tracking.nucleus_tracker import _gap_skip_targets

    # Contiguous: unchanged behaviour, skips of 2 and 3.
    assert _gap_skip_targets([100, 101, 102, 103, 104], 3) == [102, 103]

    # Frames failed to load, so the window has holes: entries 2 and 3 are 5 and 7 frames
    # from t0, both past a bound of 3. The index-based code would have tried them anyway.
    assert _gap_skip_targets([100, 103, 105, 107], 3) == []

    # The regression in miniature: at max_gap_length=5 the old code computed
    # max_skip = min(5, len(t_list)-1) = 3 and called t_list[3] = 107 -- a gap of SEVEN.
    assert _gap_skip_targets([100, 103, 105, 107], 5) == [105]

    # The bound is honoured exactly at the edge.
    assert _gap_skip_targets([100, 101, 102, 103], 2) == [102]
    assert _gap_skip_targets([100, 101], 6) == []


def _cube_frame(t, offset=0):
    mask = np.zeros((10, 10, 10), dtype=np.uint16)
    mask[3 + offset : 6 + offset, 3:6, 3:6] = 1
    return extract_nuclei_from_mask(mask, timepoint=t), mask


@pytest.mark.unit
def test_mask_pruning_keeps_every_frame_the_window_still_holds():
    """Sparse timepoints (T0, T10, ...) exceed the numeric keep span at once; a frame the
    window has not committed yet must keep its mask or the commit reloads/KeyErrors."""
    tracker = NucleusTracker(search_radius=50.0, global_window=3, enable_gap_closing=True)
    for t in (0, 10, 20):
        nuclei, mask = _cube_frame(t)
        tracker.add_timepoint(t, nuclei, mask)
        missing = [w for w in tracker.window_timepoints if w not in tracker.timepoint_masks]
        assert not missing, f"window frames {missing} lost their masks at T{t}"
        tracker.track_timepoint(t)


@pytest.mark.parametrize("enable_mitosis", [False, True])
@pytest.mark.unit
def test_division_splitting_runs_only_with_mitosis_enabled(enable_mitosis):
    calls = []
    with patch.object(
        tracker_module.mitosis_detection,
        "detect_division_by_splitting",
        side_effect=lambda *a, **k: calls.append(1) or 0,
    ):
        tracker = NucleusTracker(search_radius=50.0, enable_mitosis=enable_mitosis)
        for t in (1, 2):
            nuclei, mask = _cube_frame(t, offset=t - 1)
            tracker.add_timepoint(t, nuclei, mask)
            tracker.track_timepoint(t)
    assert bool(calls) is enable_mitosis


def _dividing_series():
    """Four steady nuclei and a mother that condenses at T4 and splits into two daughters at T5."""
    shape = (24, 80, 140)
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]

    def sphere(mask, centre, r, label):
        mask[(zz - centre[0]) ** 2 + (yy - centre[1]) ** 2 + (xx - centre[2]) ** 2 <= r * r] = label

    steady = [(12, 20, 20), (12, 20, 120), (12, 60, 20), (12, 60, 120)]
    frames = []
    for t in range(9):
        mask = np.zeros(shape, np.uint16)
        # Distinct sizes: a frame whose detections mostly share one voxel count reads as markers.
        for label, (centre, r) in enumerate(zip(steady, (5.6, 6.0, 6.8, 7.2), strict=True), start=1):
            sphere(mask, centre, r, label)
        if t < 4:
            sphere(mask, (12, 40, 70), 6.5, 5)
        elif t == 4:
            sphere(mask, (12, 40, 70), 4.6, 5)  # condensed to ~0.35 of its volume
        else:
            sphere(mask, (12, 40, 63.5), 5.1, 5)  # two daughters of about half its volume
            sphere(mask, (12, 40, 76.5), 5.1, 6)
        frames.append(mask)
    return frames


@pytest.mark.unit
def test_track_timepoint_sliding_window_keeps_avg_diameter_unset_and_skips_volume_mitosis(monkeypatch, caplog):
    """The sliding-window path must keep its search-radius gates and never run the volume detector.

    Setting avg_diameter there (so detect_mitosis_by_volume and the diameter gates run, as on
    the per-frame path) regressed the Figure 5 lattice series from 106/106 confirmed divisions
    with 1 false call to 83/106 with 4. This pins the measured-good behaviour so that change
    is not made again without re-scoring that series.
    """
    calls = []
    monkeypatch.setattr(
        tracker_module.mitosis_detection,
        "detect_mitosis_by_volume",
        lambda *a, **k: calls.append(1) or 0,
    )
    tracker = NucleusTracker(search_radius=30.0, z_scale=1.0, global_window=6, enable_mitosis=True)
    with caplog.at_level("WARNING", logger=tracker_module.logger.name):
        for t, mask in enumerate(_dividing_series()):
            tracker.add_timepoint(t, extract_nuclei_from_mask(mask, t), mask)
            tracker.track_timepoint(t)
        while len(tracker.window_timepoints) >= 2:  # the orchestrator's flush
            tracker._optimize_window_and_commit_first()

    # A frame whose linking raised is committed unlinked, and would pass both checks below.
    assert not [r for r in caplog.records if "Tracking failed for window frame" in r.getMessage()]
    assert tracker.avg_diameter is None
    assert not calls


@pytest.mark.parametrize(
    ("global_window", "enable_mitosis", "overrides", "ignored"),
    [
        (6, True, {"daughter_max_distance_factor": 3.0}, ["track_daughter_max_distance_factor=3.0"]),
        (
            5,
            True,
            {"mitosis_volume_percentile": 30.0, "min_track_length_for_mitosis": 5},
            ["track_mitosis_volume_percentile=30.0", "track_min_track_length_for_mitosis=5"],
        ),
        (6, True, {}, []),
        (0, True, {"daughter_max_distance_factor": 3.0}, []),
        (6, False, {"daughter_volume_ratio_max": 2.0}, []),
    ],
)
@pytest.mark.unit
def test_nucleus_tracker_sliding_window_warns_only_for_changed_volume_mitosis_settings(
    caplog, global_window, enable_mitosis, overrides, ignored
):
    """A volume-mitosis setting the caller changed is named when the sliding window ignores it."""
    with caplog.at_level("WARNING", logger=tracker_module.logger.name):
        NucleusTracker(search_radius=30.0, global_window=global_window, enable_mitosis=enable_mitosis, **overrides)
    warnings = [r.getMessage() for r in caplog.records if "will not apply" in r.getMessage()]
    if ignored:
        assert len(warnings) == 1
        assert all(name in warnings[0] for name in ignored)
        assert f"track_global_window {global_window}" in warnings[0]
    else:
        assert not warnings
