"""Tests for CTC-format export of BFS tracks."""

import numpy as np
import pandas as pd
import pytest
import tifffile

from bfs2.tracking import Nucleus
from bfs2.tracking.ctc_export import build_ctc_lineage, validate_ctc_result, write_ctc_results


def _nucleus(t, label, track_id, parent_id=None):
    n = Nucleus(label, None, t, (0.0, 0.0, 0.0), 1)
    n.track_id = track_id
    n.parent_id = parent_id
    return n


@pytest.mark.unit
def test_build_ctc_lineage_continuous_track_single_segment():
    tracks = {1: [_nucleus(t, 5, 1) for t in range(4)]}

    node_to_label, ctc_tracks = build_ctc_lineage(tracks)

    assert ctc_tracks == [(1, 0, 3, 0)]
    assert {node_to_label[(t, 5)] for t in range(4)} == {1}


@pytest.mark.unit
def test_build_ctc_lineage_division_children_reference_mother():
    tracks = {
        1: [_nucleus(0, 1, 1), _nucleus(1, 1, 1)],
        2: [_nucleus(2, 3, 2, parent_id=1), _nucleus(3, 3, 2)],
        3: [_nucleus(2, 4, 3, parent_id=1)],
    }

    _, ctc_tracks = build_ctc_lineage(tracks)

    assert ctc_tracks == [(1, 0, 1, 0), (2, 2, 3, 1), (3, 2, 2, 1)]


@pytest.mark.unit
def test_build_ctc_lineage_gap_splits_track_with_parent_link():
    tracks = {1: [_nucleus(0, 1, 1), _nucleus(1, 1, 1), _nucleus(3, 2, 1)]}

    node_to_label, ctc_tracks = build_ctc_lineage(tracks)

    assert ctc_tracks == [(1, 0, 1, 0), (2, 3, 3, 1)]
    assert node_to_label[(3, 2)] == 2


@pytest.mark.unit
def test_build_ctc_lineage_duplicate_frame_raises():
    tracks = {1: [_nucleus(0, 1, 1), _nucleus(0, 2, 1)]}

    with pytest.raises(ValueError, match="same frame"):
        build_ctc_lineage(tracks)


@pytest.mark.unit
def test_write_ctc_results_relabels_masks_and_writes_lineage(tmp_path):
    masks = [np.zeros((1, 4, 4), dtype=np.uint16) for _ in range(3)]
    masks[0][0, 0, 0] = 7
    masks[1][0, 1, 1] = 9
    masks[2][0, 2, 2] = 9
    masks[2][0, 3, 3] = 2  # untracked label is dropped
    tracks = {1: [_nucleus(0, 7, 1), _nucleus(1, 9, 1), _nucleus(2, 9, 1)]}

    write_ctc_results(tracks, lambda t: masks[t], 3, tmp_path)

    assert (tmp_path / "res_track.txt").read_text() == "1 0 2 0\n"
    out = tifffile.imread(tmp_path / "mask002.tif")
    assert out[0, 2, 2] == 1
    assert out[0, 3, 3] == 0


@pytest.mark.unit
def test_write_ctc_results_writes_a_mask_past_the_classic_limit_as_bigtiff(tmp_path, monkeypatch):
    # zlib past 4 GiB raises part-way in a classic TIFF; the limit is lowered so a small mask crosses it.
    from bfs2.utils import tiff_writer

    monkeypatch.setattr(tiff_writer, "BIGTIFF_ABOVE_BYTES", 10)
    masks = [np.zeros((1, 4, 4), dtype=np.uint16) for _ in range(2)]
    masks[0][0, 0, 0] = masks[1][0, 1, 1] = 7
    write_ctc_results({1: [_nucleus(0, 7, 1), _nucleus(1, 7, 1)]}, lambda t: masks[t], 2, tmp_path)

    with tifffile.TiffFile(tmp_path / "mask001.tif") as tf:
        assert tf.is_bigtiff
        assert tf.asarray()[0, 1, 1] == 1


@pytest.mark.unit
def test_write_ctc_results_track_without_pixels_raises_and_writes_no_lineage(tmp_path):
    """BF-C2DL-MuSC 01: a lineage node whose label is missing from its mask is refused."""
    masks = [np.zeros((4, 4), dtype=np.uint16) for _ in range(3)]
    masks[0][0, 0] = 30
    masks[1][1, 1] = 39  # the written mask still carries the pre-fold track id
    masks[2][2, 2] = 30
    tracks = {30: [_nucleus(0, 30, 30), _nucleus(1, 30, 30), _nucleus(2, 30, 30)]}
    (tmp_path / "res_track.txt").write_text("stale\n")

    with pytest.raises(ValueError, match=r"track 1 \(0-2\) has no pixels in frame\(s\) \[1\]"):
        write_ctc_results(tracks, lambda t: masks[t], 3, tmp_path)

    assert not (tmp_path / "res_track.txt").exists()


@pytest.mark.unit
def test_validate_ctc_result_flags_parent_overlap_and_stray_pixels():
    present = [{1}, {1, 2}, {2, 3}]
    tracks = [(1, 0, 1, 0), (2, 1, 2, 1), (3, 2, 2, 9)]

    errors = validate_ctc_result(tracks, present)

    assert errors == [
        "track 2 begins at 1 but its parent 1 ends at 1",
        "track 3 names parent 9, which is not a track",
    ]
    assert validate_ctc_result([(1, 0, 0, 0)], [{1}, {1}]) == [
        "frame 1 has pixels for label(s) [1] outside their res_track span"
    ]
    assert validate_ctc_result([(1, 0, 1, 0), (2, 2, 2, 1)], [{1}, {1}, {2}]) == []


def _load_benchmark_module():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_ctc_tracking.py"
    spec = importlib.util.spec_from_file_location("benchmark_ctc_tracking", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.integration
def test_run_bfs_app_path_links_a_division_end_to_end(tmp_path):
    """A mother splitting into two half-volume daughters exports as one CTC division."""
    bench = _load_benchmark_module()
    det_dir, img_dir = tmp_path / "det", tmp_path / "img"
    det_dir.mkdir()
    img_dir.mkdir()
    zz, yy, xx = np.mgrid[:16, :96, :96]

    def ball(z, y, x, r):
        return ((zz - z) ** 2 * 4 + (yy - y) ** 2 + (xx - x) ** 2) <= r * r

    for t in range(12):
        mask = np.zeros((16, 96, 96), np.uint16)
        mask[ball(8, 20 + t, 70, 6)] = 1
        if t < 6:
            mask[ball(8, 50, 20 + t, 6)] = 2
        else:
            s = 3 + 2 * (t - 6)
            mask[ball(8, 46 - s, 26, 4.7)] = 3
            mask[ball(8, 54 + s, 26, 4.7)] = 4
        tifffile.imwrite(det_dir / f"t{t:03d}.tif", mask)
        tifffile.imwrite(img_dir / f"t{t:03d}.tif", (mask > 0).astype(np.uint16) * 1000 + 100)

    res_dir = tmp_path / "01_RES"
    bench.run_bfs(det_dir, img_dir, res_dir, (1.0, 0.5, 0.5), {})

    rows = [tuple(map(int, line.split())) for line in (res_dir / "res_track.txt").read_text().splitlines()]
    assert len(rows) == 4
    mother = next(r for r in rows if r[1] == 0 and r[2] == 5)
    daughters = [r for r in rows if r[3] == mother[0]]
    assert [(r[1], r[2]) for r in daughters] == [(6, 11), (6, 11)]
    assert len(list(res_dir.glob("mask*.tif"))) == 12


@pytest.mark.unit
def test_resource_monitor_records_cpu_ram_and_gpu_fields(monkeypatch):
    """The monitor reports every column the timing table carries, with sane values."""
    bench = _load_benchmark_module()
    monkeypatch.setattr(bench.shutil, "which", lambda _name: None)  # no nvidia-smi: GPU columns are NaN
    with bench.ResourceMonitor(interval=0.01) as monitor:
        block = np.ones(20_000_000, dtype=np.uint8)  # ~19 MB held while sampled
        sum(range(30_000_000))  # ~0.5 s of CPU, well above the 0.1 s rounding
        del block
    summary = monitor.summary()
    assert set(summary) == {"cpu_seconds", "peak_ram_gb", "ram_before_gb", "peak_gpu_gb", "gpu_idle_gb"}
    assert summary["cpu_seconds"] > 0
    assert summary["peak_ram_gb"] >= summary["ram_before_gb"] > 0
    assert np.isnan(summary["peak_gpu_gb"])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("visible", "expected"),
    [(None, "0"), ("", None), (" ", None), ("1", "1"), ("2,3", "2"), (" 3 , 0", "3"), ("GPU-8a1b", "GPU-8a1b")],
)
def test_monitor_gpu_selector_follows_the_first_visible_device(visible, expected):
    """The monitor watches the GPU the tracker's CUDA device 0 maps to; an empty list hides every GPU."""
    assert _load_benchmark_module().monitor_gpu_selector(visible) == expected


@pytest.mark.integration
def test_run_bfs_app_path_tracks_a_2d_division_with_perfect_ctc_scores(tmp_path):
    """A 2D time-lapse runs through the app path and scores CLB 1.0 against its own ground truth."""
    ctc_metrics = pytest.importorskip("ctc_metrics")
    bench = _load_benchmark_module()
    det_dir, img_dir, gt_dir = tmp_path / "det", tmp_path / "img", tmp_path / "01_GT" / "TRA"
    det_dir.mkdir()
    img_dir.mkdir()
    gt_dir.mkdir(parents=True)
    yy, xx = np.mgrid[:96, :96]

    def disk(y, x, r):
        return ((yy - y) ** 2 + (xx - x) ** 2) <= r * r

    for t in range(12):
        mask = np.zeros((96, 96), np.uint16)
        mask[disk(20 + t, 70, 6)] = 1
        if t < 6:
            mask[disk(50, 20 + t, 6)] = 2
        else:
            s = 3 + 2 * (t - 6)
            mask[disk(46 - s, 26, 4.3)] = 3
            mask[disk(54 + s, 26, 4.3)] = 4
        tifffile.imwrite(det_dir / f"t{t:03d}.tif", mask)
        tifffile.imwrite(gt_dir / f"man_track{t:03d}.tif", mask)
        tifffile.imwrite(img_dir / f"t{t:03d}.tif", (mask > 0).astype(np.uint16) * 1000 + 100)
    (gt_dir / "man_track.txt").write_text("1 0 11 0\n2 0 5 0\n3 6 11 2\n4 6 11 2\n")

    res_dir = tmp_path / "01_RES"
    bench.run_bfs(det_dir, img_dir, res_dir, (0.5, 0.5), {})

    assert tifffile.imread(res_dir / "mask000.tif").shape == (96, 96)
    scores = ctc_metrics.evaluate_sequence(str(res_dir), str(tmp_path / "01_GT"), metrics=list(bench.METRICS))
    assert (scores["OP_CLB(0)"], scores["gt_divisions"], scores["tp_div(0)"]) == (1.0, 1, 1)


@pytest.mark.integration
def test_run_bfs_fast_mover_folded_into_its_gap_closed_track_exports_valid(tmp_path):
    """A fold that renames an already-written frame must reach that frame's tracked mask.

    Reproduces CTC BF-C2DL-MuSC 01 (T1135-T1138): the cell jumps too far for the t5 -> t6
    link, gap closing attaches t8 to the old track, t6 -> t7 opens a new track, and the
    t7 -> t8 match folds that new track into the old one -- after t6 was written under the
    new track's id. The export listed track 1 over frames 0-11 with no pixels at t6.
    """
    bench = _load_benchmark_module()
    det_dir, img_dir = tmp_path / "det", tmp_path / "img"
    det_dir.mkdir()
    img_dir.mkdir()
    yy, xx = np.mgrid[:128, :128]
    for t, x in enumerate([30, 30, 30, 30, 30, 30, 80, 74, 45, 44, 44, 44]):
        mask = np.zeros((128, 128), np.uint16)
        mask[(yy - 48) ** 2 + (xx - x) ** 2 <= 100] = 1
        mask[(yy - 110) ** 2 + (xx - 20) ** 2 <= 100] = 2
        tifffile.imwrite(det_dir / f"t{t:03d}.tif", mask)
        tifffile.imwrite(img_dir / f"t{t:03d}.tif", (mask > 0).astype(np.uint16) * 1000 + 100)

    res_dir = tmp_path / "01_RES"
    bench.run_bfs(det_dir, img_dir, res_dir, (0.645, 0.645), {})

    assert (res_dir / "res_track.txt").read_text() == "1 0 11 0\n2 0 11 0\n"
    frame6 = tifffile.imread(res_dir / "mask006.tif")
    assert set(np.unique(frame6)) == {0, 1, 2}


@pytest.mark.unit
def test_prepare_detections_errseg_links_the_organizer_segmentation(tmp_path):
    """'errseg' reads <seq>_ERR_SEG, the Cell Linking Benchmark input, and records the keyword."""
    bench = _load_benchmark_module()
    root = tmp_path / "ctc"
    for sub in ("01", "01_GT/TRA", "01_ERR_SEG", "01_ST/SEG"):
        (root / "DS" / sub).mkdir(parents=True)
    for t in range(3):
        tifffile.imwrite(root / "DS" / "01" / f"t{t:03d}.tif", np.zeros((4, 4), np.uint16))
        tifffile.imwrite(root / "DS" / "01_GT" / "TRA" / f"man_track{t:03d}.tif", np.zeros((4, 4), np.uint16))
        tifffile.imwrite(root / "DS" / "01_ST" / "SEG" / f"man_seg{t:03d}.tif", np.full((4, 4), 9, np.uint16))
        tifffile.imwrite(root / "DS" / "01_ERR_SEG" / f"mask{t:03d}.tif", np.full((4, 4), t + 1, np.uint16))

    det_dir, _, source = bench.prepare_detections(root, "DS", "01", "errseg", tmp_path / "out")

    assert source == "errseg"
    assert [int(tifffile.imread(det_dir / f"t{t:03d}.tif")[0, 0]) for t in range(3)] == [1, 2, 3]


@pytest.mark.unit
def test_record_timing_keeps_rows_written_by_a_concurrent_run(tmp_path):
    """A run that started before another finished must not drop that run's row when it writes its own."""
    bench = _load_benchmark_module()
    path = tmp_path / "timings.csv"
    bench.record_timing(path, {"method": "bfs", "dataset": "A", "sequence": "01", "seconds": 1.0})
    bench.record_timing(path, {"method": "bfs", "dataset": "B", "sequence": "02", "seconds": 2.0})
    bench.record_timing(path, {"method": "bfs", "dataset": "A", "sequence": "01", "seconds": 3.0})

    rows = sorted(pd.read_csv(path, dtype={"sequence": str}).itertuples(index=False))
    assert [(r.dataset, r.sequence, r.seconds) for r in rows] == [("A", "01", 3.0), ("B", "02", 2.0)]
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.unit
def test_write_ctc_results_past_65535_tracks_writes_uint32_and_says_it_is_not_submittable(tmp_path, caplog):
    """65,536 one-frame tracks: the masks hold every id as uint32, and the warning says CTC will not take them."""
    import logging

    from bfs2.tracking.sparse_labels import SparseLabels

    n = 65536
    sparse = SparseLabels((1, 256, 256), np.arange(n, dtype=np.int32), np.arange(1, n + 1, dtype=np.uint32))
    tracks = {k: [_nucleus(0, k, k)] for k in range(1, n + 1)}
    with caplog.at_level(logging.WARNING, logger="bfs2.tracking.ctc_export"):
        write_ctc_results(tracks, lambda t: sparse, 1, tmp_path)
    out = tifffile.imread(tmp_path / "mask000.tif")
    assert out.dtype == np.uint32 and int(out.max()) == n and np.unique(out).size == n
    assert "NOT CTC-submittable" in caplog.text and "16-bit" in caplog.text
