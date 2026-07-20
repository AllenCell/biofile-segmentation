"""Unit tests for volumetric per-object evaluation (matching, depth, CNR)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bfs2.training.volumetric_eval import (
    accuracy_by_bins,
    compute_object_cnr,
    match_objects_3d,
    object_z_centroids,
    per_object_eval,
    plot_accuracy_vs_by_class,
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
    out = plot_accuracy_vs_by_class(df, "cnr", tmp_path / "acc_by_class.png", n_bins=2)
    csv = (tmp_path / "acc_by_class.png").with_suffix(".csv")
    assert csv.exists()  # datapoints always written even if matplotlib is absent
    reloaded = pd.read_csv(csv)
    assert "gt_class" in reloaded.columns
    # empty gt_class is normalized to the "unlabeled" bucket, never dropped
    assert {"mitotic", "interphase", "unlabeled"} <= set(reloaded["gt_class"])
    # out is the PNG path when matplotlib rendered, else None; the CSV is the contract we assert.
    assert out is None or out.exists()


@pytest.mark.unit
def test_plot_accuracy_vs_by_class_none_without_class_column(tmp_path):
    df = pd.DataFrame({"matched": [True, False], "cnr": [1.0, 2.0]})
    assert plot_accuracy_vs_by_class(df, "cnr", tmp_path / "x.png") is None
