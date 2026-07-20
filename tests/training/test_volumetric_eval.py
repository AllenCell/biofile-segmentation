"""Unit tests for volumetric per-object evaluation (matching, depth, CNR)."""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.training.volumetric_eval import (
    accuracy_by_bins,
    compute_object_cnr,
    match_objects_3d,
    object_z_centroids,
    per_object_eval,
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
def test_match_objects_3d_empty_gt():
    """Test that an all-background GT yields an empty table."""
    gt = np.zeros((3, 8, 8), dtype=np.uint16)
    df = match_objects_3d(gt, gt.copy())
    assert df.empty
