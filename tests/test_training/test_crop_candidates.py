"""Tests for bfs2.training.crop_candidates: cutting, cleaning and staging fine-tuning crops."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from bfs2.training import crop_candidates as cc

VOXEL = (2.0, 0.26, 0.26)
GRID = [(y, x) for y in (12, 36) for x in (12, 36, 60, 84)]  # 8 nuclei


def _reference_clusters():
    path = Path(__file__).with_name("_crop_review_reference.py")
    spec = importlib.util.spec_from_file_location("_crop_review_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.clusters


def _write_series(root: Path, frames=range(6), merged_frame=3, suffix="_tracked"):
    """Image/mask folders: 8 tracked nuclei per frame; at ``merged_frame`` nucleus 5 is twice its usual size."""
    img_dir, mask_dir = root / "img", root / "masks"
    img_dir.mkdir()
    mask_dir.mkdir()
    shape = (6, 48, 96)
    zz, yy, xx = np.indices(shape)
    for t in frames:
        lab = np.zeros(shape, np.uint16)
        for k, (cy, cx) in enumerate(GRID, start=1):
            r = 9 if (k == 5 and t == merged_frame) else 6
            lab[((zz - 3) / 2.5) ** 2 + ((yy - cy) / r) ** 2 + ((xx - cx) / r) ** 2 <= 1] = k
        img = (100 + 900 * (lab > 0)).astype(np.uint16)
        tifffile.imwrite(img_dir / f"s_C0_T{t:04d}.tif", img)
        tifffile.imwrite(img_dir / f"s_C1_T{t:04d}.tif", img // 2)
        tifffile.imwrite(mask_dir / f"s_C0_T{t:04d}{suffix}.tif", lab)
    return img_dir, mask_dir


def _project(root: Path, z="2.0", xy="0.26") -> Path:
    (root / "configs").mkdir(parents=True)
    pd.DataFrame(
        [
            {"Parameter": "voxel_z_um", "Value": z, "Stage": "io", "Description": ""},
            {"Parameter": "voxel_xy_um", "Value": xy, "Stage": "io", "Description": ""},
        ]
    ).to_csv(root / "configs" / "processing_parameters.csv", index=False)
    return root


@pytest.mark.unit
def test_voxel_size_from_project_reads_voxel_rows(tmp_path):
    assert cc.voxel_size_from_project(_project(tmp_path)) == VOXEL


@pytest.mark.unit
def test_voxel_size_from_project_blank_row_raises(tmp_path):
    with pytest.raises(ValueError, match="voxel_z_um"):
        cc.voxel_size_from_project(_project(tmp_path, z=""))


@pytest.mark.unit
def test_resolve_voxel_size_explicit_project_and_missing(tmp_path):
    assert cc.resolve_voxel_size(1.0, 0.5) == (1.0, 0.5, 0.5)
    assert cc.resolve_voxel_size(project=_project(tmp_path)) == VOXEL
    with pytest.raises(ValueError, match="Voxel size unknown"):
        cc.resolve_voxel_size()


@pytest.mark.unit
@pytest.mark.parametrize(("z", "xy"), [(0.5, 0.0), (0.0, 0.26)])
def test_resolve_voxel_size_one_axis_only_raises(tmp_path, z, xy):
    """Test that a half-given override is refused instead of silently using the project's or recorded size."""
    with pytest.raises(ValueError, match="Pass both"):
        cc.resolve_voxel_size(z, xy, project=_project(tmp_path))


@pytest.mark.unit
def test_files_by_timepoint_channel_filter_and_duplicates(tmp_path):
    img_dir, _ = _write_series(tmp_path, frames=range(2))
    assert set(cc.files_by_timepoint(img_dir, channel=1)) == {0, 1}
    assert all("_C1_" in p.name for p in cc.files_by_timepoint(img_dir, channel=1).values())
    with pytest.raises(ValueError, match="Two files"):
        cc.files_by_timepoint(img_dir)
    with pytest.raises(FileNotFoundError):
        cc.files_by_timepoint(img_dir, channel=7)


@pytest.mark.unit
def test_cluster_ids_matches_original_script():
    rng = np.random.default_rng(1)
    ids = np.arange(1, 30)
    cents = rng.uniform(0, 100, (len(ids), 3))
    ours = cc.cluster_ids(ids, cents, 6)
    ref = _reference_clusters()(ids, cents, 6)
    assert [list(g) for g in ours] == [list(g) for g in ref]
    assert all(len(g) <= 6 for g in ours)


@pytest.mark.unit
def test_read_lineage_track_spans_and_per_detection_forms(tmp_path):
    spans = tmp_path / "lineage.csv"
    pd.DataFrame({"track_id": [1, 2, 3], "first": [0, 4, 4], "last": [3, 9, 9], "parent_id": [None, 1, 1]}).to_csv(
        spans, index=False
    )
    assert cc.read_lineage(spans) == ({2: 4, 3: 4}, {1: 3})
    detections = tmp_path / "tracks.csv"
    pd.DataFrame(
        {
            "timepoint": [0, 1, 2, 2],
            "object_id": [1, 1, 2, 3],
            "track_id": [1, 1, 2, 3],
            "parent_id": [None, None, 1, 1],
        }
    ).to_csv(detections, index=False)
    assert cc.read_lineage(detections) == ({2: 2, 3: 2}, {1: 1})
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"track_id": [1]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="parent_id"):
        cc.read_lineage(bad)


@pytest.mark.unit
def test_make_crop_candidates_frame_range_respected(tmp_path):
    img_dir, mask_dir = _write_series(tmp_path)
    out = tmp_path / "cands"
    result = cc.make_crop_candidates(img_dir, mask_dir, out, VOXEL, t_first=2, t_last=4, n=50, channel=0)
    df = pd.read_csv(result.candidates_csv)
    assert result.n_crops == len(df) > 0
    assert df.t.between(2, 4).all()
    for stem in df.stem:
        for suffix in (".tif", "_masks.tif", "_masks_removed.tif"):
            assert (out / f"{stem}{suffix}").exists()
        m = tifffile.imread(out / f"{stem}_masks.tif")
        assert set(np.unique(m[m > 0])) == set(range(1, m.max() + 1))  # renumbered 1..n
    assert cc.recorded_voxel_size(out) == VOXEL


@pytest.mark.unit
def test_make_crop_candidates_tracked_screen_drops_merged_nucleus_crops(tmp_path):
    img_dir, mask_dir = _write_series(tmp_path)
    tracked = cc.make_crop_candidates(img_dir, mask_dir, tmp_path / "a", VOXEL, n=50, channel=0, max_objects=2)
    df = pd.read_csv(tracked.candidates_csv)
    assert tracked.n_passed_screen < tracked.n_screened
    full = int((tifffile.imread(mask_dir / "s_C0_T0003_tracked.tif") == 5).sum())
    for r in df[df.t == 3].itertuples():  # nucleus 5 is never WHOLE in a kept T3 crop
        source = [int(v) for v in str(r.source_labels).split()]
        if 5 in source:
            crop = tifffile.imread(tmp_path / "a" / f"{r.stem}_masks.tif")
            assert (crop == source.index(5) + 1).sum() < 0.98 * full
    untracked = cc.make_crop_candidates(
        img_dir, mask_dir, tmp_path / "b", VOXEL, n=50, channel=0, max_objects=2, tracked=False
    )
    assert untracked.n_passed_screen == untracked.n_screened


@pytest.mark.unit
def test_make_crop_candidates_lineage_marks_divisions_and_extra_channel(tmp_path):
    img_dir, mask_dir = _write_series(tmp_path, suffix="")
    lineage = tmp_path / "lineage.csv"
    pd.DataFrame({"track_id": [1, 2], "first": [0, 2], "last": [1, 5], "parent_id": [None, 1]}).to_csv(
        lineage, index=False
    )
    out = tmp_path / "cands"
    result = cc.make_crop_candidates(
        img_dir, mask_dir, out, VOXEL, n=4, channel=0, extra_channel=1, lineage_csv=lineage, whole_frame_until=5
    )
    df = pd.read_csv(result.candidates_csv)
    assert (df.n_division_objects > 0).any() and df.whole_frame.all()
    assert all((out / f"{s}_c1.tif").exists() for s in df.stem)


@pytest.mark.unit
def test_make_crop_candidates_no_frame_in_range_raises(tmp_path):
    img_dir, mask_dir = _write_series(tmp_path, frames=range(2))
    with pytest.raises(ValueError, match="No timepoint"):
        cc.make_crop_candidates(img_dir, mask_dir, tmp_path / "c", VOXEL, t_first=10, channel=0)


@pytest.mark.unit
def test_make_crop_candidates_huge_label_ids_renumber_without_a_max_sized_lookup(tmp_path):
    """uint32 ids near 2**31 must not allocate a lookup sized by the largest id (~4 GB here)."""
    import tracemalloc

    img_dir, mask_dir = _write_series(tmp_path, frames=range(1))
    for f in mask_dir.iterdir():
        lab = tifffile.imread(f).astype(np.uint32)
        lab[lab > 0] += 2**31
        tifffile.imwrite(f, lab)
    out = tmp_path / "c"
    tracemalloc.start()
    try:
        result = cc.make_crop_candidates(img_dir, mask_dir, out, VOXEL, n=2, channel=0)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 256 * 2**20
    row = pd.read_csv(result.candidates_csv).iloc[0]
    crop = tifffile.imread(out / f"{row.stem}_masks.tif")
    assert crop.dtype == np.uint16
    assert sorted(np.unique(crop[crop > 0])) == list(range(1, int(row.n_objects) + 1))
    assert all(int(k) > 2**31 for k in str(row.source_labels).split())


@pytest.mark.unit
def test_make_crop_candidates_clean_off_writes_empty_removed(tmp_path):
    img_dir, mask_dir = _write_series(tmp_path, frames=range(1))
    out = tmp_path / "c"
    result = cc.make_crop_candidates(img_dir, mask_dir, out, VOXEL, n=2, channel=0, clean=False)
    stem = pd.read_csv(result.candidates_csv).stem[0]
    assert not tifffile.imread(out / f"{stem}_masks_removed.tif").any()


def _reviewed(tmp_path: Path) -> Path:
    src = tmp_path / "cands"
    src.mkdir()
    rows = []
    for i, stem in enumerate(("a", "b", "c", "d"), start=1):
        lab = np.zeros((2, 8, 8), np.uint16)
        lab[:, 1:4, 1:4] = 1
        tifffile.imwrite(src / f"{stem}.tif", np.full((2, 8, 8), i, np.uint16))
        tifffile.imwrite(src / f"{stem}_masks.tif", lab)
        rows.append({"candidate": i, "stem": stem, "t": 10 - i})
    edited = np.zeros((2, 8, 8), np.uint16)
    edited[:, 1:4, 1:4], edited[:, 5:7, 5:7] = 1, 2
    tifffile.imwrite(src / "a_masks_edited.tif", edited)
    pd.DataFrame(rows).to_csv(src / "candidates.csv", index=False)
    pd.DataFrame(
        {
            "stem": ["a", "b", "c", "c", "d", "d"],
            "verdict": ["accept", "accept", "accept", "reject", "reject", "accept"],
            "comment": [""] * 6,
        }
    ).to_csv(src / "review.csv", index=False)
    return src


@pytest.mark.unit
def test_stage_accepted_crops_only_last_accept_and_prefers_edited(tmp_path):
    src = _reviewed(tmp_path)
    out = tmp_path / "train"
    result = cc.stage_accepted_crops(src, out)
    manifest = pd.read_csv(result.manifest_csv)
    assert sorted(manifest.stem) == ["a", "b", "d"]  # c's last verdict is reject, d's is accept
    assert list(manifest.t) == sorted(manifest.t)
    a = manifest.set_index("stem").loc["a"]
    assert a.mask_source == "edited" and a.nuclei == 2
    assert manifest.set_index("stem").loc["b"].mask_source == "cleaned"
    np.testing.assert_array_equal(tifffile.imread(out / "a_masks.tif"), tifffile.imread(src / "a_masks_edited.tif"))
    assert not (out / "c.tif").exists()
    assert result.n_crops == 3 and result.n_nuclei == 4


@pytest.mark.unit
def test_stage_accepted_crops_refuses_nonempty_output_and_missing_review(tmp_path):
    src = _reviewed(tmp_path)
    out = tmp_path / "train"
    out.mkdir()
    (out / "x").write_text("x")
    with pytest.raises(FileExistsError):
        cc.stage_accepted_crops(src, out)
    (src / "review.csv").unlink()
    with pytest.raises(FileNotFoundError, match="review"):
        cc.stage_accepted_crops(src, tmp_path / "new")


@pytest.mark.unit
def test_stage_accepted_crops_no_accept_raises(tmp_path):
    src = _reviewed(tmp_path)
    pd.DataFrame({"stem": ["a"], "verdict": ["reject"], "comment": [""]}).to_csv(src / "review.csv", index=False)
    with pytest.raises(ValueError, match="accept"):
        cc.stage_accepted_crops(src, tmp_path / "new")


@pytest.mark.unit
def test_recorded_voxel_size_missing_columns_raises(tmp_path):
    pd.DataFrame({"stem": ["a"]}).to_csv(tmp_path / "candidates.csv", index=False)
    with pytest.raises(ValueError, match="voxel size"):
        cc.recorded_voxel_size(tmp_path)
