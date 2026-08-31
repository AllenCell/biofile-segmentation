"""Unit tests for volumetric per-object evaluation (matching, depth, CNR)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bfs2.training.volumetric_eval import (
    accuracy_by_bins,
    binned_metrics,
    compute_object_cnr,
    compute_object_pearson,
    match_objects_3d,
    object_z_centroids,
    per_object_eval,
    plot_accuracy_vs_by_class,
    plot_pearson_vs_by_class,
    plot_recall_vs_iou_by_class,
)


def _two_object_volume():
    gt = np.zeros((6, 16, 16), dtype=np.uint16)
    gt[1:3, 2:6, 2:6] = 1  # shallow object (z~1.5)
    gt[4:6, 10:14, 10:14] = 2  # deep object (z~4.5)
    return gt


@pytest.mark.unit
def test_match_objects_3d_perfect_match():
    """Test that an identical prediction matches every GT object at IoU 1."""
    gt = _two_object_volume()
    df = match_objects_3d(gt, gt.copy(), iou_threshold=0.5)
    assert len(df) == 2
    assert df["matched"].all()
    assert df["best_iou"].min() == pytest.approx(1.0)


@pytest.mark.unit
def test_match_objects_3d_missed_object():
    """Test that an absent prediction yields an unmatched GT object."""
    gt = _two_object_volume()
    pred = gt.copy()
    pred[pred == 2] = 0  # drop the deep object
    df = match_objects_3d(gt, pred, iou_threshold=0.5)
    matched = dict(zip(df["gt_label"], df["matched"]))
    assert matched[1] is True or matched[1]  # shallow still matched
    assert not matched[2]  # deep object missed
    assert df.loc[df["gt_label"] == 2, "best_iou"].iloc[0] == 0.0


@pytest.mark.unit
def test_match_objects_3d_partial_overlap_threshold():
    """Test that a low-overlap prediction fails a high IoU threshold."""
    gt = np.zeros((4, 10, 10), dtype=np.uint16)
    gt[0:4, 0:8, 0:8] = 1
    pred = np.zeros_like(gt)
    pred[0:4, 0:4, 0:8] = 1  # ~half overlap
    df = match_objects_3d(gt, pred, iou_threshold=0.9)
    assert not df["matched"].iloc[0]
    assert 0.0 < df["best_iou"].iloc[0] < 0.9


@pytest.mark.unit
def test_object_z_centroids():
    """Test that per-object z-centroids reflect object depth."""
    gt = _two_object_volume()
    zc = object_z_centroids(gt)
    assert zc[1] == pytest.approx(1.5)
    assert zc[2] == pytest.approx(4.5)


@pytest.mark.unit
def test_compute_object_cnr_brighter_object_higher_cnr():
    """Test that a brighter object has a higher CNR than a dim one."""
    gt = _two_object_volume()
    intensity = np.full(gt.shape, 10.0)
    rng = np.random.default_rng(0)
    intensity += rng.normal(0, 1.0, gt.shape)  # background noise
    intensity[gt == 1] = 200.0  # bright
    intensity[gt == 2] = 30.0  # dim
    cnr = compute_object_cnr(intensity, gt)
    assert cnr[1] > cnr[2]


@pytest.mark.unit
def test_per_object_eval_joins_depth_and_cnr():
    """Test that the per-object table carries match, z-centroid and CNR."""
    gt = _two_object_volume()
    intensity = np.full(gt.shape, 5.0)
    intensity[gt == 1] = 100.0
    intensity[gt == 2] = 80.0
    df = per_object_eval(gt, gt.copy(), intensity, iou_threshold=0.5, volume="fov1")
    assert {"volume", "gt_label", "matched", "best_iou", "z_centroid", "cnr"} <= set(df.columns)
    assert (df["volume"] == "fov1").all()
    assert df["z_centroid"].notna().all()
    assert df["cnr"].notna().all()


@pytest.mark.unit
def test_per_object_eval_intrinsic_cnr_defaults_to_cnr():
    """Test that without a reference image, intrinsic_cnr equals the evaluated-image cnr."""
    gt = _two_object_volume()
    intensity = np.full(gt.shape, 5.0)
    intensity[gt == 1] = 100.0
    intensity[gt == 2] = 80.0
    df = per_object_eval(gt, gt.copy(), intensity, iou_threshold=0.5)
    assert "intrinsic_cnr" in df.columns
    assert df["intrinsic_cnr"].equals(df["cnr"])


@pytest.mark.unit
def test_per_object_eval_intrinsic_cnr_uses_reference_image():
    """Test that intrinsic_cnr is computed on the reference image, not the evaluated one."""
    gt = _two_object_volume()
    evaluated = np.full(gt.shape, 5.0)  # high-contrast (e.g. preprocessed) image
    evaluated[gt == 1] = 100.0
    evaluated[gt == 2] = 80.0
    reference = np.full(gt.shape, 5.0)  # low-contrast (e.g. raw) reference
    reference[gt == 1] = 7.0
    reference[gt == 2] = 6.5
    df = per_object_eval(gt, gt.copy(), evaluated, reference_intensity=reference, iou_threshold=0.5)
    # intrinsic_cnr (from the low-contrast reference) must be well below cnr (from evaluated).
    assert (df["intrinsic_cnr"] < df["cnr"]).all()
    assert not df["intrinsic_cnr"].equals(df["cnr"])


@pytest.mark.unit
def test_per_object_eval_skips_class_objects():
    """Test that GT objects in skip_classes are dropped and others tagged with gt_class."""
    gt = _two_object_volume()  # labels 1 and 2
    class_lut = {("S0", 1): "apoptotic", ("S0", 2): "interphase"}
    df = per_object_eval(
        gt,
        gt.copy(),
        iou_threshold=0.5,
        volume="BR_S0_C1_T0001",
        class_lut=class_lut,
        skip_classes={"apoptotic"},
    )
    assert list(df["gt_label"]) == [2]  # apoptotic object 1 excluded
    assert df["gt_class"].iloc[0] == "interphase"


@pytest.mark.unit
def test_per_object_eval_tags_class_without_skip():
    """Test that gt_class is added even when nothing is skipped."""
    gt = _two_object_volume()
    df = per_object_eval(gt, gt.copy(), iou_threshold=0.5, volume="BR_S0_C1_T0001", class_lut={("S0", 1): "apoptotic"})
    assert "gt_class" in df.columns and len(df) == 2


@pytest.mark.unit
def test_per_object_eval_intrinsic_cnr_ignores_shape_mismatch():
    """Test that a reference of the wrong shape falls back to cnr (no crash)."""
    gt = _two_object_volume()
    intensity = np.full(gt.shape, 5.0)
    intensity[gt == 1] = 100.0
    df = per_object_eval(gt, gt.copy(), intensity, reference_intensity=np.zeros((2, 2)), iou_threshold=0.5)
    assert df["intrinsic_cnr"].equals(df["cnr"])


@pytest.mark.unit
def test_load_reference_intensity_resolves_by_name(tmp_path):
    """Test that the reference loader finds an image by basename under the reference dir."""
    import tifffile

    from bfs2.training.dataset import load_reference_intensity

    nested = tmp_path / "Raw_Crop" / "S0"
    nested.mkdir(parents=True)
    vol = np.arange(2 * 4 * 4, dtype=np.uint16).reshape(2, 4, 4)
    tifffile.imwrite(str(nested / "scene_S0_C1_T0001.tif"), vol)
    got = load_reference_intensity(tmp_path / "Raw_Crop", "scene_S0_C1_T0001.tif", stem="scene_S0_C1_T0001")
    assert got is not None and got.shape == (2, 4, 4)
    assert load_reference_intensity(tmp_path / "Raw_Crop", "missing.tif", stem="missing") is None


@pytest.mark.unit
def test_accuracy_by_bins_groups_by_depth():
    """Test that accuracy is aggregated into bins of a covariate."""
    import pandas as pd

    df = pd.DataFrame(
        {
            "matched": [True, True, False, False],
            "best_iou": [0.9, 0.8, 0.2, 0.1],
            "z_centroid": [0.0, 1.0, 9.0, 10.0],
        }
    )
    binned = accuracy_by_bins(df, "z_centroid", n_bins=2)
    assert len(binned) == 2
    # Shallow bin fully matched, deep bin fully missed.
    assert binned.iloc[0]["accuracy"] == pytest.approx(1.0)
    assert binned.iloc[-1]["accuracy"] == pytest.approx(0.0)


@pytest.mark.unit
def test_accuracy_by_bins_min_n_drops_sparse_bins():
    """Test that bins with fewer than min_n objects are dropped."""
    import pandas as pd

    # 6 objects at depth ~0, 1 lone object at depth ~10 -> 2 bins (5 and 1).
    df = pd.DataFrame(
        {
            "matched": [True] * 6 + [False],
            "best_iou": [0.9] * 6 + [0.1],
            "z_centroid": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 10.0],
        }
    )
    full = accuracy_by_bins(df, "z_centroid", n_bins=2)
    assert len(full) == 2  # both bins kept with no floor
    filtered = accuracy_by_bins(df, "z_centroid", n_bins=2, min_n=3)
    assert list(filtered["n"]) == [6]  # the lone-object bin (n=1) dropped


@pytest.mark.unit
def test_match_objects_3d_empty_gt():
    """Test that an all-background GT yields an empty table."""
    gt = np.zeros((3, 8, 8), dtype=np.uint16)
    df = match_objects_3d(gt, gt.copy())
    assert df.empty


@pytest.mark.unit
def test_per_object_eval_adds_z_centroid_um_when_voxel_given():
    """voxel_z_um converts the z-centroid (slices) to microns for cross-acquisition plots."""
    from bfs2.training.volumetric_eval import per_object_eval

    gt = np.zeros((4, 8, 8), dtype=np.uint16)
    gt[0:2, 1:4, 1:4] = 1  # object centered around z=0.5 slices
    pred = gt.copy()
    df = per_object_eval(gt, pred, iou_threshold=0.5, voxel_z_um=0.5)
    assert "z_centroid_um" in df.columns
    # z_centroid (slices) * 0.5 um/slice
    assert df["z_centroid_um"].iloc[0] == pytest.approx(df["z_centroid"].iloc[0] * 0.5)


@pytest.mark.unit
def test_accuracy_by_bins_x_min_drops_low_values():
    """x_min excludes objects below the floor (e.g. CNR < 0.1) before binning."""
    import pandas as pd

    df = pd.DataFrame(
        {
            "matched": [False, True, True],
            "best_iou": [0.0, 0.8, 0.9],
            "cnr": [0.05, 1.0, 2.0],  # 0.05 is below the 0.1 floor
        }
    )
    binned = accuracy_by_bins(df, "cnr", n_bins=2, x_min=0.1)
    assert int(binned["n"].sum()) == 2  # the 0.05-CNR object excluded


@pytest.mark.unit
def test_encode_per_object_value_paints_objects_and_nan_background():
    """encode_per_object_value writes each GT object's value into its voxels, NaN elsewhere."""
    import pandas as pd

    from bfs2.training.volumetric_eval import encode_per_object_value

    gt = np.zeros((2, 4, 4), dtype=np.uint16)
    gt[0, 0, 0] = 1
    gt[0, 1, 1] = 3  # non-contiguous labels are fine (LUT handles gaps)
    df = pd.DataFrame({"gt_label": [1, 3], "best_iou": [0.8, 0.2]})
    enc = encode_per_object_value(gt, df, "best_iou")
    assert enc.dtype == np.float32
    assert enc[0, 0, 0] == np.float32(0.8)
    assert enc[0, 1, 1] == np.float32(0.2)
    assert np.isnan(enc[0, 2, 2])  # background
    assert np.isnan(enc[1, 0, 0])


@pytest.mark.unit
def test_plot_accuracy_vs_by_class_writes_per_class_csv(tmp_path):
    """The per-class helper writes a datapoints CSV with a gt_class column (one curve per class)."""
    df = pd.DataFrame(
        {
            "matched": [True, False, True, True, False, True, True, False],
            "best_iou": [0.8, 0.3, 0.9, 0.7, 0.2, 0.6, 0.5, 0.4],
            "cnr": [1.0, 2.0, 3.0, 1.5, 2.5, 3.5, 1.2, 2.8],
            # last two rows carry an empty class -> pooled under "unlabeled"
            "gt_class": ["mitotic", "mitotic", "mitotic", "interphase", "interphase", "interphase", "", ""],
        }
    )
    out = plot_accuracy_vs_by_class(df, "cnr", tmp_path / "acc_by_class.png", n_bins=2, min_n=1, min_class_n=1)
    csv = (tmp_path / "acc_by_class.png").with_suffix(".csv")
    assert csv.exists()  # datapoints always written even if matplotlib is absent
    reloaded = pd.read_csv(csv)
    assert "gt_class" in reloaded.columns
    # empty gt_class is normalized to the "unlabeled" bucket, never dropped
    assert {"mitotic", "interphase", "unlabeled"} <= set(reloaded["gt_class"])
    # out is the PNG path when matplotlib rendered, else None; the CSV is the contract we assert.
    assert out is None or out.exists()


@pytest.mark.unit
def test_plot_accuracy_vs_by_class_single_panel_without_class_column(tmp_path):
    """Without a gt_class column the per-class plot collapses to a single 'all' panel (not None)."""
    df = pd.DataFrame(
        {"matched": [True, False, True, False], "best_iou": [0.8, 0.2, 0.7, 0.3], "cnr": [1.0, 2.0, 3.0, 4.0]}
    )
    out = plot_accuracy_vs_by_class(df, "cnr", tmp_path / "x.png", n_bins=2, min_n=1)
    assert out is not None and out.exists()


def test_compute_object_pearson_local_region_tracks_fidelity():
    """Per-object Pearson over each object + margin: ~1 when pred reproduces the object-vs-background
    contrast; NaN when the local region has no variance in the prediction."""
    gt = np.zeros((3, 12, 12), dtype=np.uint16)
    gt[1, 2:5, 2:5] = 1  # bright object 1
    gt[1, 8:11, 8:11] = 2  # bright object 2 (separated)
    real = np.zeros((3, 12, 12), dtype=np.float32)
    real[gt == 1] = 10.0
    real[gt == 2] = 8.0
    out = compute_object_pearson(real.copy(), real, gt, margin=2)  # perfect reproduction
    assert round(out[1], 2) == 1.0 and round(out[2], 2) == 1.0
    flat = np.full_like(real, 3.0)  # no contrast in the region -> zero variance -> NaN
    assert compute_object_pearson(flat, real, gt, margin=2)[1] != compute_object_pearson(flat, real, gt, margin=2)[1]
    out0 = compute_object_pearson(real.copy(), real, gt, margin=0)  # intra-object only; uniform -> NaN
    assert out0[1] != out0[1]


def test_per_object_eval_adds_pearson_when_pred_intensity_given():
    gt = np.zeros((2, 4, 4), dtype=np.uint16)
    gt[0, 0, 0:3] = 1
    real = np.zeros((2, 4, 4), dtype=np.float32)
    real[gt == 1] = [1.0, 2.0, 3.0]
    df = per_object_eval(gt, gt, real, pred_intensity=real * 3.0, volume="v")
    assert "pearson" in df.columns and round(float(df["pearson"].iloc[0]), 3) == 1.0
    # without pred_intensity there is no pearson column
    assert "pearson" not in per_object_eval(gt, gt, real, volume="v").columns


def test_binned_metrics_aggregates_mean_and_n():
    df = pd.DataFrame({"z": [1, 1, 9, 9], "pearson": [0.9, 0.7, 0.4, 0.2]})
    b = binned_metrics(df, "z", ["pearson"], n_bins=2, min_n=1)
    assert list(b.columns) == ["bin_center", "n", "pearson"]
    assert set(b["n"]) == {2}
    assert round(b.iloc[0]["pearson"], 2) == 0.80


def test_plot_pearson_vs_by_class_none_without_pearson_column(tmp_path):
    df = pd.DataFrame({"cnr": [1.0, 2.0], "gt_class": ["interphase", "interphase"]})
    assert plot_pearson_vs_by_class(df, "cnr", tmp_path / "p.png") is None


def test_plot_pearson_vs_by_class_renders_per_class(tmp_path):
    df = pd.DataFrame(
        {
            "cnr": [1, 2, 3, 4] * 3,
            "pearson": [0.9, 0.85, 0.4, 0.6] * 3,
            "gt_class": ["interphase", "interphase", "mitotic", "mitotic"] * 3,
        }
    )
    out = plot_pearson_vs_by_class(df, "cnr", tmp_path / "p.png", n_bins=2, min_n=1)
    assert out is not None and out.exists()
    assert (tmp_path / "p.csv").exists()  # per-class datapoints written alongside


def test_plot_by_class_min_class_n_drops_tiny_classes(tmp_path):
    """A class with fewer than min_class_n objects gets no panel (too noisy to read)."""
    df = pd.DataFrame(
        {
            "cnr": list(range(1, 13)) + [5, 6],  # 12 interphase + 2 metaphase
            "matched": [1, 1, 0, 1] * 3 + [1, 0],
            "best_iou": [0.8, 0.7, 0.2, 0.6] * 3 + [0.9, 0.1],
            "gt_class": ["interphase"] * 12 + ["metaphase"] * 2,
        }
    )
    out = plot_accuracy_vs_by_class(df, "cnr", tmp_path / "a.png", n_bins=3, min_n=1, min_class_n=5)
    assert out is not None
    b = pd.read_csv(tmp_path / "a.csv")
    assert set(b["gt_class"]) == {"interphase"}  # metaphase (n=2 < 5) dropped


@pytest.mark.unit
def test_plot_recall_vs_iou_by_class_renders_per_class(tmp_path):
    """Recall-vs-IoU-threshold subplots render per class and write the datapoints CSV."""
    df = pd.DataFrame(
        {
            "gt_class": ["interphase"] * 3 + ["mitotic"] * 3,
            "iou_threshold": [0.5, 0.7, 0.9] * 2,
            "recall": [0.9, 0.7, 0.3, 0.8, 0.5, 0.2],
            "n_objects": [40, 40, 40, 6, 6, 6],
        }
    )
    out = plot_recall_vs_iou_by_class(df, tmp_path / "recall.png", min_class_n=5)
    assert out is not None and out.exists()
    assert not (tmp_path / "recall.csv").exists()  # no sidecar (source CSV already holds the data)


@pytest.mark.unit
def test_plot_recall_vs_iou_by_class_all_tiny_classes_returns_none(tmp_path):
    """When every class falls below min_class_n there is nothing to plot -> None."""
    df = pd.DataFrame(
        {
            "gt_class": ["metaphase"] * 2 + ["prophase"] * 2,
            "iou_threshold": [0.5, 0.7, 0.5, 0.7],
            "recall": [0.9, 0.6, 0.5, 0.2],
            "n_objects": [2, 2, 3, 3],
        }
    )
    assert plot_recall_vs_iou_by_class(df, tmp_path / "r.png", min_class_n=5) is None
    assert not (tmp_path / "r.png").exists()


@pytest.mark.unit
def test_plot_recall_vs_iou_by_class_empty_returns_none(tmp_path):
    """Empty input returns None rather than raising."""
    assert plot_recall_vs_iou_by_class(pd.DataFrame(), tmp_path / "r.png") is None


@pytest.mark.unit
def test_fixed_width_bins_share_an_absolute_grid_across_frames():
    """Test that bin centres depend on the width alone, not each frame's minimum.

    Anchoring the grid at a frame's own lowest value gave every condition and
    laser power its own bin centres, so curves overlaid on one axis were being
    compared at slightly different CNR values -- invisible in the figure, and
    exactly the kind of mismatch that makes two conditions look offset.
    """
    pd = pytest.importorskip("pandas")

    def frame(offset):
        vals = [offset + 0.05 * i for i in range(200)]
        return pd.DataFrame(
            {"cnr": vals, "matched": [True] * 200, "best_iou": [0.8] * 200},
        )

    a = accuracy_by_bins(frame(0.30), "cnr", min_n=1, bin_width=0.5)
    b = accuracy_by_bins(frame(0.85), "cnr", min_n=1, bin_width=0.5)

    grid = [round(x, 6) for x in a["bin_center"].tolist()]
    assert grid == [round(0.25 + 0.5 * i, 6) for i in range(len(grid))], "centres must sit on absolute half-CNR steps"
    shared = set(grid) & {round(x, 6) for x in b["bin_center"].tolist()}
    assert shared, "two frames with different minima must land on the same grid"


@pytest.mark.unit
def test_local_object_cnr_uses_the_background_of_the_objects_own_planes():
    """Test that each object is scored against nearby background, not the whole volume.

    Scattered and out-of-focus light comes from fluorescence beyond the focal
    plane, so haze is largest where the most tissue lies beyond it. A single
    volume-wide background therefore overstates contrast at one end of a thick
    stack and understates it at the other.
    """
    from bfs2.training.volumetric_eval import local_object_cnr

    gt = np.zeros((8, 40, 40), dtype=np.int32)
    img = np.zeros(gt.shape, dtype=np.float32)
    rng = np.random.default_rng(0)

    # Plane 1: hazy background (high mean and SD). Plane 6: quiet background.
    img[0:3] = rng.normal(100.0, 20.0, size=img[0:3].shape)
    img[5:8] = rng.normal(10.0, 2.0, size=img[5:8].shape)
    gt[1, 5:15, 5:15] = 1
    img[1, 5:15, 5:15] = 200.0
    gt[6, 5:15, 5:15] = 2
    img[6, 5:15, 5:15] = 30.0

    cnr = local_object_cnr(img, gt, min_bg_voxels=500, span_object=True)

    # Object 1 sits on 200 over a 100+-20 background -> about 5 SD.
    # Object 2 sits on 30 over a 10+-2 background -> about 10 SD, despite being
    # five times dimmer in absolute counts.
    assert cnr[1] == pytest.approx(5.0, abs=1.5)
    assert cnr[2] == pytest.approx(10.0, abs=2.5)
    assert cnr[2] > cnr[1], "the dimmer object in quiet background must score HIGHER"


@pytest.mark.unit
def test_object_z_extent_finds_first_and_last_plane_per_label():
    """Test the plane range each object spans, which sets its background window."""
    from bfs2.training.volumetric_eval import object_z_extent

    gt = np.zeros((10, 4, 4), dtype=np.int32)
    gt[2:5, 0:2, 0:2] = 1
    gt[7, 2:4, 2:4] = 2

    z_min, z_max, any_z = object_z_extent(gt, n_labels=2)

    assert (int(z_min[1]), int(z_max[1])) == (2, 4)
    assert (int(z_min[2]), int(z_max[2])) == (7, 7)
    # Index 0 is the background label, which is present on every plane; the
    # caller skips it rather than the extent function pretending it is absent.
    assert bool(any_z[1]) and bool(any_z[2])


@pytest.mark.unit
def test_local_object_cnr_widens_the_window_when_a_plane_is_too_sparse():
    """Test that a thin background sample borrows neighbouring planes.

    A standard deviation from a handful of voxels is noise; widening is
    preferable to returning a confident-looking bad number.
    """
    from bfs2.training.volumetric_eval import local_object_cnr

    gt = np.zeros((9, 12, 12), dtype=np.int32)
    img = np.full(gt.shape, 5.0, dtype=np.float32)
    rng = np.random.default_rng(1)
    img += rng.normal(0.0, 1.0, size=img.shape)
    gt[4] = 1                      # this plane is ENTIRELY object: no background at all
    img[4] = 50.0

    cnr = local_object_cnr(img, gt, min_bg_voxels=200, span_object=True)

    assert 1 in cnr, "an object whose own plane has no background must still be scored"
    assert cnr[1] > 10


@pytest.mark.unit
def test_per_object_eval_reports_local_cnr_alongside_the_global_one():
    """Test that both CNR measures land in the per-object table.

    Global CNR is depth-biased: the haze it measures against comes from
    fluorescence beyond the focal plane, so it swings with where an object sits
    rather than with how detectable it is. Both are emitted so a figure can be
    built on either and the difference inspected.
    """
    # Planes large enough that each holds the 20k background voxels the default
    # window wants; a smaller volume makes it widen across the whole stack and
    # average the hazy planes together with the quiet ones, which is the correct
    # behaviour but not what this test is about.
    gt = np.zeros((6, 160, 160), dtype=np.int32)
    img = np.zeros(gt.shape, dtype=np.float32)
    rng = np.random.default_rng(3)
    img[0:3] = rng.normal(120.0, 25.0, size=img[0:3].shape)   # hazy near the coverslip
    img[3:6] = rng.normal(12.0, 2.5, size=img[3:6].shape)      # quiet further in
    gt[1, 20:40, 20:40] = 1
    img[1, 20:40, 20:40] = 260.0
    gt[4, 20:40, 20:40] = 2
    img[4, 20:40, 20:40] = 40.0

    df = per_object_eval(gt, gt, img, iou_threshold=0.5, volume="v", voxel_z_um=0.5)

    assert "local_cnr" in df.columns and "cnr" in df.columns
    local = dict(zip(df["gt_label"], df["local_cnr"], strict=True))
    glob = dict(zip(df["gt_label"], df["cnr"], strict=True))
    # Object 2 is five times dimmer but sits in quiet background, so it is the
    # more detectable of the two -- which only the local measure reflects.
    assert local[2] > local[1]
    assert glob[2] < glob[1]


@pytest.mark.unit
def test_match_objects_3d_handles_empty_and_non_integer_masks():
    """Test the guards before bincount.

    bincount needs non-negative integers. A float mask would raise deep inside
    the overlap computation, and an empty volume would fail on max() -- both far
    from the actual cause.
    """
    from bfs2.training.volumetric_eval import match_objects_3d

    empty = np.zeros((0, 4, 4), dtype=np.int32)
    assert match_objects_3d(empty, empty, iou_threshold=0.5).empty

    gt = np.zeros((2, 4, 4), dtype=np.float32)
    gt[0, 0:2, 0:2] = 1.0
    pred = gt.copy()
    df = match_objects_3d(gt, pred, iou_threshold=0.5)
    assert len(df) == 1 and bool(df["matched"].iloc[0]), "a float mask must be cast, not rejected"

    with pytest.raises(ValueError, match="non-negative"):
        match_objects_3d(np.full((2, 2, 2), -1, dtype=np.int32), np.zeros((2, 2, 2), dtype=np.int32))


@pytest.mark.unit
def test_match_objects_3d_falls_back_when_the_bincount_table_would_be_large():
    """Test the byte-budgeted guard on the overlap table.

    The fast path allocates an (n_gt+1)*(n_pred+1) intp table. Budgeting entries
    rather than bytes hid that 200 M entries is 1.6 GB; the fallback keeps the
    result identical when the table would be too big.
    """
    from bfs2.training.volumetric_eval import match_objects_3d

    gt = np.zeros((2, 6, 6), dtype=np.int64)
    pred = np.zeros_like(gt)
    gt[0, 0:3, 0:3] = 1
    pred[0, 0:3, 0:3] = 2_000_000          # forces a huge stride -> fallback path
    df = match_objects_3d(gt, pred, iou_threshold=0.5)

    assert len(df) == 1
    assert df["best_iou"].iloc[0] == pytest.approx(1.0)
    assert int(df["best_pred_label"].iloc[0]) == 2_000_000
