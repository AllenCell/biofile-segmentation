"""Splitting a neighbour swollen by a newborn daughter, backward from the frame it comes apart in.

Liberali organoid series, fine-tuned masks: a daughter fuses into a neighbour's mask right after
her birth, the neighbour swells by her volume for a frame or two and then "divides" into its own
size plus her. The swollen frames held both nuclei all along (track_merge_split_backward).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from bfs2.tracking.merge_split import MergeSplitter, plan_backward_splits


def _track(tid, start, volumes, centroid, parent=None):
    dets = [
        {"timepoint": start + i, "label_id": tid, "volume_um3": float(v), "centroid": list(centroid)}
        for i, v in enumerate(volumes)
    ]
    if parent is not None:
        dets[0]["parent_id"] = parent
    return dets


def _hidden_daughter(swollen=(450, 450), children=(300, 160), mother_divides=True):
    """Host 21 (300 um3) swells from T105 while mother 12 beside it divides; it comes apart into 31 + 32."""
    t1 = 105 + len(swollen)
    tracks = {
        "21": _track(21, 100, [300] * 5 + list(swollen), (10, 10, 20)),
        "31": _track(31, t1, [children[0]] * 4, (10, 10, 20), parent=21),
        "32": _track(32, t1, [children[1]] * 4, (10, 10, 23), parent=21),
    }
    if mother_divides:
        tracks["12"] = _track(12, 100, [400] * 5, (10, 10, 26))
        tracks["40"] = _track(40, 105, [200] * (t1 - 101), (10, 10, 29), parent=12)
        tracks["41"] = _track(41, 105, [200], (10, 10, 23), parent=12)  # the daughter, seen once
    else:
        tracks["12"] = _track(12, 100, [400] * (t1 - 96), (10, 10, 26))
    for k in range(4):
        tracks[str(60 + k)] = _track(60 + k, 100, [300] * (t1 - 96), (100, 100, 100))
    return tracks


@pytest.mark.unit
def test_a_neighbour_swollen_by_a_newborn_daughter_is_planned_back_to_the_swelling():
    plan = plan_backward_splits(_hidden_daughter(), voxel_um=1.0)

    assert plan == {105: {21: (107, [(106, 21)], [31, 32])}, 106: {21: (107, [], [31, 32])}}


@pytest.mark.unit
def test_no_backward_split_without_a_division_beside_the_swelling():
    """A nucleus that simply grows and then divides is not hiding anyone."""
    assert plan_backward_splits(_hidden_daughter(mother_divides=False), voxel_um=1.0) == {}


@pytest.mark.unit
def test_a_swelling_longer_than_the_window_is_not_split():
    tracks = _hidden_daughter(swollen=(450,) * 5)

    assert plan_backward_splits(tracks, voxel_um=1.0) == {}
    assert set(plan_backward_splits(tracks, voxel_um=1.0, max_frames=10)) == set(range(105, 110))


@pytest.mark.unit
def test_children_that_do_not_hold_the_swollen_volume_are_not_split_back_into_it():
    assert plan_backward_splits(_hidden_daughter(children=(300, 330)), voxel_um=1.0) == {}


def _frames():
    """T104 the host alone; T105-T106 host + daughter as one label 21; T107 apart as 31 and 32."""
    host, daughter = (slice(2, 6), slice(2, 6), slice(3, 9)), (slice(2, 6), slice(2, 6), slice(11, 17))
    frames = {t: np.zeros((8, 8, 20), np.uint16) for t in range(104, 108)}
    frames[104][host] = 21
    frames[105][2:6, 2:6, 3:17] = 21
    frames[106][2:6, 2:6, 3:17] = 21
    frames[107][host], frames[107][daughter] = 31, 32
    return frames


_SEEDS = {105: {21: (107, [(106, 21)], [31, 32])}, 106: {21: (107, [], [31, 32])}}


@pytest.mark.unit
def test_the_swollen_frames_are_split_with_the_nuclei_they_come_apart_into():
    frames = _frames()
    splitter = MergeSplitter({105: {}, 106: {}}, backward_seeds=_SEEDS, use_gpu=False)
    splitter.apply(frames[104].copy(), 104)

    for t in (105, 106):
        out = splitter.apply(frames[t].copy(), t, frame_ahead=lambda k, t=t: frames[t + k].copy())
        assert 21 not in np.unique(out) and len([x for x in np.unique(out) if x]) == 2
        host_piece = out[3, 3, 4]
        assert (out[frames[107] == 31] == host_piece).all(), "the host's piece holds the host"
        assert (out[frames[107] == 32] != host_piece).all() and (out[frames[107] == 32] > 0).all()
    assert splitter.summary()["split_backward"] == 2


@pytest.mark.unit
def test_without_the_frames_ahead_the_backward_split_is_not_tried_and_says_so(caplog):
    frames = _frames()
    splitter = MergeSplitter({105: {}, 106: {}}, backward_seeds=_SEEDS, use_gpu=False)
    splitter.apply(frames[104].copy(), 104)

    with caplog.at_level("INFO", logger="bfs2.tracking.merge_split"):
        out = splitter.apply(frames[105].copy(), 105)

    assert np.array_equal(out, frames[105])
    assert "backward split(s) not tried" in caplog.text


@pytest.mark.unit
def test_a_broken_chain_leaves_the_frame_and_says_so(caplog):
    frames = _frames()
    splitter = MergeSplitter({105: {}}, backward_seeds={105: _SEEDS[105]}, use_gpu=False)
    splitter.apply(frames[104].copy(), 104)

    with caplog.at_level("INFO", logger="bfs2.tracking.merge_split"):
        out = splitter.apply(frames[105].copy(), 105, frame_ahead=lambda k: None if k == 1 else frames[105 + k])

    assert np.array_equal(out, frames[105])
    assert "NOT split backward, the chain to T107 broke" in caplog.text


@pytest.mark.unit
@pytest.mark.parametrize("backward", [False, True])
def test_backward_splits_are_planned_only_when_asked(tmp_path, backward):
    from bfs2.api import _split_targets_for_group

    (tmp_path / "P_C").mkdir()
    (tmp_path / "P_C" / "tracking_data.json").write_text(json.dumps({"tracks": _hidden_daughter()}))

    class _Request:
        merge_split_min_history = 5
        merge_split_min_own_median = 1.4
        merge_split_backward = backward

    group_params: dict = {"voxel_xy_um": 1.0, "voxel_z_um": 1.0}
    targets = _split_targets_for_group(tmp_path, {"position": "P", "channel": "C"}, group_params, _Request())

    # No forward merge here (450 um3 is under 1.6x the host's 300), so only the backward plan can visit a frame.
    assert targets == ({105: {}, 106: {}} if backward else {})
    assert ("_merge_split_backward_seeds" in group_params) is backward


@pytest.mark.unit
def test_the_tracker_splits_the_swollen_frames_it_reads(tmp_path):
    """The orchestrator hands the splitter the masks ahead of each frame, and the corrected masks hold the split."""
    import tifffile

    from bfs2.tracking.orchestrator import process_position_group

    seg = tmp_path / "segmented" / "Crop_3d_flows" / "S0"
    seg.mkdir(parents=True)
    files = []
    for t in range(4):
        m = np.zeros((4, 24, 40), np.uint16)
        if t == 0:
            m[1:3, 8:16, 6:16] = 1
        elif t == 3:
            m[1:3, 8:16, 6:16], m[1:3, 8:16, 18:26] = 3, 4
        else:
            m[1:3, 8:16, 6:26] = 5 if t == 1 else 7
        p = seg / f"S0_T{t:03d}_cp_masks.tif"
        tifffile.imwrite(p, m, photometric="minisblack")
        files.append((str(p), t))
    out = tmp_path / "tracked"
    out.mkdir()
    params = {
        "use_gpu": False,
        "write_outputs": True,
        "save_tracked_masks": True,
        "search_radius": 30.0,
        "voxel_xy_um": "0.16",
        "voxel_z_um": "0.5",
        "tracking_method": "overlap",
        "track_write_corrected_masks": True,
        "_merge_split_backward_seeds": {1: {5: (3, [(2, 7)], [3, 4])}, 2: {7: (3, [], [3, 4])}},
    }
    process_position_group(
        position_key=("S0", "C0"), file_list=files, output_dir=out, params=params, split_targets={1: {}, 2: {}}
    )

    corrected = tmp_path / "segmented" / "Crop_3d_flows_corrected" / "S0"
    for t, merged in ((1, 5), (2, 7)):
        frame = tifffile.imread(corrected / f"S0_T{t:03d}_cp_masks.tif")
        assert merged not in np.unique(frame) and len([x for x in np.unique(frame) if x]) == 2, f"T{t} split"
    assert 5 in np.unique(tifffile.imread(files[1][0])), "the Cellpose masks are never rewritten"


@pytest.mark.unit
def test_a_label_the_next_frame_already_split_is_not_split_again_backward():
    from tests.test_tracking.test_merge_split import _fused_before_separate_after

    previous, current, following = _fused_before_separate_after()
    calls = []
    splitter = MergeSplitter(
        {108: {7: [1, 2]}},
        next_seeds={108: {7: [3, 4]}},
        backward_seeds={108: {7: (110, [(109, 7)], [3, 4])}},
        use_gpu=False,
    )
    splitter.apply(previous, 107)

    out = splitter.apply(current.copy(), 108, next_frame=lambda: following, frame_ahead=lambda k: calls.append(k))

    assert 7 not in np.unique(out) and splitter.summary()["split_from_next_frame"] == 1
    assert calls == [], "the frames ahead are never read for a label that is already split"


@pytest.mark.unit
def test_the_frames_ahead_are_found_by_timepoint_across_a_gap(tmp_path):
    """T3 is missing: the frame two timepoints after T2 is T4, one place on in the file list."""
    import tifffile

    from bfs2.tracking.orchestrator import process_position_group

    seg = tmp_path / "segmented" / "Crop_3d_flows" / "S0"
    seg.mkdir(parents=True)
    files = []
    for t in (0, 1, 2, 4):
        m = np.zeros((4, 24, 40), np.uint16)
        if t == 4:
            m[1:3, 8:16, 6:16], m[1:3, 8:16, 18:26] = 3, 4
        elif t == 0:
            m[1:3, 8:16, 6:16] = 1
        else:
            m[1:3, 8:16, 6:26] = 7
        p = seg / f"S0_T{t:03d}_cp_masks.tif"
        tifffile.imwrite(p, m, photometric="minisblack")
        files.append((str(p), t))
    out = tmp_path / "tracked"
    out.mkdir()
    params = {
        "use_gpu": False,
        "write_outputs": True,
        "save_tracked_masks": True,
        "search_radius": 30.0,
        "voxel_xy_um": "0.16",
        "voxel_z_um": "0.5",
        "tracking_method": "overlap",
        "track_write_corrected_masks": True,
        "_merge_split_backward_seeds": {2: {7: (4, [], [3, 4])}},
    }
    process_position_group(
        position_key=("S0", "C0"), file_list=files, output_dir=out, params=params, split_targets={2: {}}
    )

    frame = tifffile.imread(tmp_path / "segmented" / "Crop_3d_flows_corrected" / "S0" / "S0_T002_cp_masks.tif")
    assert 7 not in np.unique(frame) and len([x for x in np.unique(frame) if x]) == 2, "T2 split with T4's nuclei"
