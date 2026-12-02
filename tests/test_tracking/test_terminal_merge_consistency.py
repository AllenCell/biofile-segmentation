"""Lost daughter and ghost-label regressions; no real dataset needed for CI."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from bfs2.tracking.nucleus_tracker import Nucleus
from bfs2.tracking.track_postprocessing import filter_tracks_by_rules


def _point(label, tp, area, tid):
    n = Nucleus(label, None, tp, (4, 4, 4), area)
    n.track_id = tid
    return n


def _filter(tracks, **kwargs):
    return filter_tracks_by_rules(
        tracks,
        image_shape=(20, 20, 20),
        min_track_length=3,
        max_track_length=0,
        min_displacement=0,
        max_displacement=0,
        must_start_before=0,
        must_end_after=0,
        max_gap_fraction=1,
        remove_edge=False,
        remove_incomplete=False,
        remove_division_artifacts=False,
        n_timepoints=5,
        series_bounds=(0, 4),
        **kwargs,
    )[0]


def _run_ghost_series(tmp_path, empty_frame=None):
    """Track a persistent nucleus plus a one-frame ghost at T1; return the final JSON tracks."""
    from bfs2.tracking.orchestrator import process_position_group

    files = []
    for t in range(4):
        a = np.zeros((6, 32, 32), np.uint16)
        if t != empty_frame:
            a[1:5, 3:8, 3:8] = 1
        if t == 1:
            a[1:5, 23:28, 23:28] = 2
        p = tmp_path / f"S0_T{t:04d}_cp_masks.tif"
        tifffile.imwrite(p, a, photometric="minisblack")
        files.append((str(p), t))
    out = tmp_path / "out"
    out.mkdir()
    process_position_group(
        position_key=("S0", "C0"),
        file_list=files,
        output_dir=out,
        params={
            "use_gpu": False,
            "write_outputs": True,
            "save_tracked_masks": True,
            "search_radius": 5,
            "voxel_xy_um": 1,
            "voxel_z_um": 1,
            "tracking_method": "overlap",
            "track_min_length": 3,
            "export_geff": False,
            "mask_writer_workers": 1,
        },
    )
    tracks = json.loads(next(out.rglob("tracking_data.json")).read_text())["tracks"]
    return out, tracks


def _ghost_ids(tracks):
    return {int(tid) for tid, ns in tracks.items() if [n["timepoint"] for n in ns] == [1]}


@pytest.mark.integration
def test_final_exports_remove_filtered_ghost(tmp_path):
    out, tracks = _run_ghost_series(tmp_path)
    for t in range(4):
        mask = tifffile.imread(next(out.rglob(f"*T{t:04d}_tracked.tif")))
        expected = {int(tid) for tid, ns in tracks.items() if any(n["timepoint"] == t for n in ns)}
        assert set(map(int, np.unique(mask))) - {0} == expected


@pytest.mark.integration
def test_frame_without_nuclei_still_writes_an_empty_tracked_mask(tmp_path):
    out, _ = _run_ghost_series(tmp_path, empty_frame=3)
    mask = tifffile.imread(next(out.rglob("*T0003_tracked.tif")))
    assert mask.shape == (6, 32, 32)
    assert not mask.any()
    assert json.loads(next(out.rglob("tracking_mask_consistency.json")).read_text())["status"] == "verified"


def _ghost_merge_evidence(tracks, files, min_length):
    return {
        tid: {
            "status": "segmentation_merge_candidate",
            "observed_timepoint": 1,
            "observed_object_id": 2,
            "merged_timepoint": 2,
            "merged_object_id": 1,
            "host_previous_object_id": 1,
        }
        for tid, rows in tracks.items()
        if [n.timepoint for n in rows] == [1]
    }


def _raise(*args, **kwargs):
    raise ValueError("boom")


@pytest.mark.integration
def test_failed_daughter_repair_keeps_detected_merge_evidence(tmp_path, monkeypatch):
    from bfs2.tracking import mitosis_detection, terminal_merge

    monkeypatch.setattr(terminal_merge, "find_terminal_merges", _ghost_merge_evidence)
    monkeypatch.setattr(mitosis_detection, "repair_terminal_merge_daughters", _raise)
    _, tracks = _run_ghost_series(tmp_path)
    assert _ghost_ids(tracks), "detected merge evidence must still protect the short track from cleanup"


@pytest.mark.integration
def test_failed_terminal_merge_detection_does_not_abort_tracking(tmp_path, monkeypatch):
    from bfs2.tracking import terminal_merge

    monkeypatch.setattr(terminal_merge, "find_terminal_merges", _raise)
    _, tracks = _run_ghost_series(tmp_path)
    assert tracks and not _ghost_ids(tracks)


@pytest.mark.unit
def test_merge_evidence_exempts_length_only():
    tracks = {349: [_point(208, 1, 100, 349)]}
    assert 349 not in _filter(tracks)
    assert 349 in _filter(tracks, terminal_merge_candidates={349})
    assert 349 not in _filter(tracks, terminal_merge_candidates={999})


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["merge", "disappearance", "tiny_fragment", "inflated_host", "stale_source"])
def test_terminal_merge_evidence_and_negative_controls(tmp_path, kind):
    from bfs2.tracking.terminal_merge import find_terminal_merges

    a = np.zeros((4, 20, 20), np.uint16)
    a[:, 2:7, 2:7] = 208
    a[:, 7:12, 2:7] = 182
    if kind == "tiny_fragment":
        a[a == 208] = 0
        a[1, 6, 3] = 208
    b = np.zeros_like(a)
    b[a > 0] = 181
    if kind == "disappearance":
        b[a == 208] = 0
    if kind == "inflated_host":
        b[:, :, :10] = 181
    tracks = {
        349: [_point(208, 1, int((a == 208).sum()), 349)],
        353: [_point(182, 1, int((a == 182).sum()), 353), _point(181, 2, int((b == 181).sum()), 353)],
    }
    if kind == "stale_source":
        tracks[349][0].area += 1
    files = []
    for t, arr in [(1, a), (2, b)]:
        p = tmp_path / f"{t}.tif"
        tifffile.imwrite(p, arr, photometric="minisblack")
        files.append((str(p), t))
    evidence = find_terminal_merges(tracks, files, 3)
    assert (349 in evidence) == (kind == "merge")
    if kind == "merge":
        kept = _filter(tracks, terminal_merge_candidates=set(evidence))
        assert 349 in kept
        assert evidence[349]["merged_object_id"] == 181
        assert tracks[349][0].parent_id is None  # no invented lineage


@pytest.mark.unit
def test_reconciliation_rejects_missing_mask_label(tmp_path):
    from bfs2.tracking.orchestrator import _reconcile_final_masks

    p = tmp_path / "S0_T0001_tracked.tif"
    tifffile.imwrite(p, np.ones((4, 4, 4), dtype=np.uint16), photometric="minisblack")
    with pytest.raises(RuntimeError, match="missing IDs"):
        _reconcile_final_masks(tmp_path, {349: [SimpleNamespace(timepoint=1)]}, {1: np.array([1])}, [(str(p), 1)], True)


@pytest.mark.unit
def test_short_daughter_merge_survives_lineage_cleanup():
    from bfs2.tracking.track_postprocessing import clean_mitotic_lineages

    daughter = _point(208, 1, 100, 349)
    daughter.parent_id = 334
    tracks = {
        334: [_point(193, 0, 200, 334)],
        349: [daughter],
        350: [_point(205, 1, 100, 350), _point(199, 2, 100, 350)],
    }
    clean_mitotic_lineages(tracks, terminal_merge_candidates={349})
    assert 349 in tracks
    assert daughter.parent_id == 334


@pytest.mark.unit
@pytest.mark.parametrize("host_parent, kept", [(334, False), (None, True)])
def test_short_daughter_fused_back_into_its_sister_is_not_a_division(host_parent, kept):
    """A one-frame daughter that the next segmentation fuses into its own sister is the mother
    split for one frame (9 of 9 extra held-out divisions on the Liberali mitotic run); fused into
    a neighbour it may be a real daughter hidden by the merge, so the edge stays."""
    from bfs2.tracking.track_postprocessing import clean_mitotic_lineages

    daughter = _point(208, 1, 100, 349)
    daughter.parent_id = 334
    daughter.terminal_merge = {"observed_timepoint": 1, "host_previous_object_id": 205}
    host = _point(205, 1, 100, 350)
    host.parent_id = host_parent
    tracks = {334: [_point(193, 0, 200, 334)], 349: [daughter], 350: [host, _point(199, 2, 200, 350)]}
    clean_mitotic_lineages(tracks, terminal_merge_candidates={349})
    assert 349 in tracks
    assert (daughter.parent_id == 334) is kept


@pytest.mark.integration
@pytest.mark.parametrize("host_parent, found", [(334, True), (None, False)])
def test_a_small_piece_rejoining_its_sister_is_a_refusion_whatever_its_size(tmp_path, host_parent, found):
    """0.19 and 0.24 of the sister on the Liberali run, under the 1:4 terminal-merge gate. Rejoining
    a neighbour (no shared parent) is not a refusion."""
    from bfs2.tracking.terminal_merge import find_sister_refusions

    a = np.zeros((4, 20, 20), np.uint16)
    a[:, 2:12, 2:12] = 205  # host, 400 voxels
    a[:, 12:14, 2:12] = 208  # piece, 80 voxels: 0.2 of the host
    b = np.zeros_like(a)
    b[a > 0] = 181
    files = []
    for t, arr in [(2, a), (3, b)]:
        p = tmp_path / f"{t}.tif"
        tifffile.imwrite(p, arr, photometric="minisblack")
        files.append((str(p), t))
    piece = [_point(207, 1, 80, 349), _point(208, 2, 80, 349)]
    piece[0].parent_id = 334
    host = [_point(204, 1, 400, 350), _point(205, 2, 400, 350), _point(181, 3, 480, 350)]
    host[0].parent_id = host_parent
    tracks = {334: [_point(193, 0, 500, 334)], 349: piece, 350: host}
    evidence = find_sister_refusions(tracks, files, 4)
    assert (349 in evidence) is found
    assert 349 not in find_sister_refusions(tracks, files, 1), "off at the default"


@pytest.mark.integration
@pytest.mark.parametrize(
    "fuses_into, max_frames, divides",
    [("sister", 1, True), ("sister", 4, False), ("neighbour", 4, True)],
)
def test_nucleus_cut_in_two_for_three_frames_is_not_a_division(tmp_path, fuses_into, max_frames, divides):
    """A nucleus segmented as two pieces for T3-T5 that re-form at T6 is called a division with
    3-frame daughters; ``track_sister_refusion_max_frames`` >= 3 removes it (10 of 20 false held-out
    divisions on the Liberali mitotic run, none of the gold ones). A piece fused into a neighbour
    may be a real daughter hidden by a merge, so that division stays."""
    from bfs2.tracking.orchestrator import process_position_group

    files = []
    for t in range(10):
        a = np.zeros((6, 40, 40), np.uint16)
        a[1:5, 10:20, 26:32] = 9  # neighbour
        if t < 3:
            a[1:5, 10:20, 8:22] = 1
        elif t <= 5:
            a[1:5, 10:20, 8:14] = 1
            a[1:5, 10:20, 16:22] = 2
        elif fuses_into == "sister":
            a[1:5, 10:20, 8:22] = 1
        else:
            a[1:5, 10:20, 8:14] = 1
            a[1:5, 10:20, 16:32] = 9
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
        "track_sister_refusion_max_frames": max_frames,
    }
    process_position_group(position_key=("S0", "C0"), file_list=files, output_dir=out, params=params)
    tracks = json.loads(next(out.rglob("tracking_data.json")).read_text())["tracks"]
    born_t3 = [ns for ns in tracks.values() if ns[0]["timepoint"] == 3]
    assert len(born_t3) == 2, "the tracker must still see the two pieces as T3 newborns"
    assert all(ns[0].get("parent_id") is not None for ns in born_t3) is divides


@pytest.mark.unit
def test_failed_relabel_aborts_instead_of_deleting_a_renamed_nucleus(tmp_path, monkeypatch):
    from bfs2.tracking import orchestrator

    monkeypatch.setattr(orchestrator, "_relabel_one_tracked_mask", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="final export aborted"):
        orchestrator._run_relabel_jobs([(tmp_path / "frame.tif", {349: 353}, 210)], None, 0, 1, {})


@pytest.mark.unit
def test_terminal_merge_evidence_is_exported(tmp_path):
    from bfs2.tracking.nucleus_tracker import NucleusTracker

    tracker = NucleusTracker(z_scale=1)
    n = _point(208, 210, 132552, 349)
    n.terminal_merge = {"status": "segmentation_merge_candidate", "merged_timepoint": 211, "merged_object_id": 181}
    tracker.tracks = {349: [n]}
    tracker.save_tracking_data(str(tmp_path), "review")
    record = json.loads((tmp_path / "review" / "tracking_data.json").read_text())["tracks"]["349"][0]
    assert record["terminal_merge"]["merged_object_id"] == 181
    assert record["parent_id"] is None


@pytest.mark.unit
@pytest.mark.parametrize(
    "signals,change,expected",
    [
        (True, "none", True),
        (False, "none", False),
        (True, "balanced_host", False),
        (True, "unbalanced_daughter", False),
        (True, "distant_daughter", False),
    ],
)
def test_merged_daughter_replaces_bright_neighbour_only_with_image_evidence(signals, change, expected):
    from bfs2.tracking.mitosis_detection import repair_terminal_merge_daughters

    mother = _point(193, 209, 355912, 334)
    mother.centroid = (550.3518, 586.2929, 422.2693)
    mother.children_ids = [350, 353]
    a = _point(208, 210, 132552, 349)
    a.centroid = (563.6168, 624.1269, 421.2894)
    b = _point(205, 210, 150760, 350)
    b.centroid = (573.8011, 524.2098, 457.9844)
    b.parent_id = 334
    host = _point(182, 210, 221056, 353)
    host.centroid = (516.5253, 618.1452, 429.2837)
    host.parent_id = 334
    for n, mean in [(mother, 14849.08), (a, 14433.87), (b, 12426.31), (host, 18808.0)]:
        n.volume_um3 = n.area * 0.003048
        if signals:
            n.intensity_mean = mean
            n.intensity_background = 4500
    if change == "balanced_host":
        host.intensity_mean = 10000
    elif change == "unbalanced_daughter":
        a.intensity_mean = 50000
    elif change == "distant_daughter":
        a.centroid = (900, 900, 900)
    a.terminal_merge = {"observed_timepoint": 210, "host_previous_object_id": 182}
    tracks = {334: [mother], 349: [a], 350: [b], 353: [host]}
    count = repair_terminal_merge_daughters(tracks, {349}, search_radius=65.52, z_scale=1)
    assert count == int(expected)
    assert mother.children_ids == ([350, 349] if expected else [350, 353])
    assert a.parent_id == (334 if expected else None)
    assert host.parent_id == (None if expected else 334)


@pytest.mark.unit
@pytest.mark.parametrize("offset", [0, 2**32])
def test_overlap_counts_preserve_large_labels(offset):
    from bfs2.tracking.terminal_merge import _overlap_counts

    a = np.array([0, 1, 1, 2, 2], dtype=np.uint64) + offset
    b = np.array([0, 3, 3, 3, 4], dtype=np.uint64) + offset
    assert _overlap_counts(a, b) == {
        (offset + 1, offset + 3): 2,
        (offset + 2, offset + 3): 1,
        (offset + 2, offset + 4): 1,
        **({(offset, offset): 1} if offset else {}),
    }
