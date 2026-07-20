"""Unit tests for the pure builders in ``bfs2.training.labelfree_seg_eval``.

The Cellpose + label-free inference orchestration is GPU-only (no-cover); these tests
cover the dataframe/CSV builders and gold-mask path resolution, which are pure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bfs2.training.labelfree_seg_eval import (
    build_accuracy_vs_iou_rows,
    build_depth_cnr_rows,
    compute_uint16_rescale_range,
    remap_pairs_to_gold_source,
    resolve_gold_mask_path,
    write_accuracy_vs_iou_csv,
    write_depth_cnr_csv,
)
from bfs2.training.labelfree_trainer import LFSourcePair


def _object_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "gt_label": range(1, 21),
            "best_iou": np.linspace(0.3, 0.95, 20),
            "matched": [True] * 15 + [False] * 5,
            "z_centroid": np.linspace(0, 40, 20),
            "cnr": np.linspace(1.0, 10.0, 20),
        }
    )


@pytest.mark.unit
def test_build_accuracy_vs_iou_rows_schema_and_sorting():
    """AP rows carry the reference schema and are ordered by IoU threshold."""
    df = build_accuracy_vs_iou_rows({0.7: 0.77, 0.5: 0.81}, model="lf_anm", condition="preprocessed")
    assert list(df.columns) == ["model", "condition", "iou_threshold", "average_precision"]
    assert df["iou_threshold"].tolist() == [0.5, 0.7]
    assert df.iloc[0]["average_precision"] == pytest.approx(0.81)
    assert set(df["model"]) == {"lf_anm"} and set(df["condition"]) == {"preprocessed"}


@pytest.mark.unit
def test_build_depth_cnr_rows_long_form_and_um_conversion():
    """Depth/CNR rows are long-form with depth converted to micrometers."""
    df = build_depth_cnr_rows(_object_df(), model="lf_anm", condition="raw", voxel_z_um=0.5, n_bins=4)
    assert list(df.columns) == ["row", "condition", "model", "x", "y"]
    assert set(df["row"].unique()) == {"accuracy_vs_z_centroid_um", "accuracy_vs_cnr"}
    # z-centroid spans 0..40 slices -> 0..20 um after *0.5; bin centers must stay <= 20.
    z_rows = df[df["row"] == "accuracy_vs_z_centroid_um"]
    assert z_rows["x"].max() <= 20.0
    # Accuracy (y) is a fraction.
    assert ((df["y"] >= 0.0) & (df["y"] <= 1.0)).all()


@pytest.mark.unit
def test_build_depth_cnr_rows_empty_input_returns_empty_with_columns():
    df = build_depth_cnr_rows(pd.DataFrame(), model="m", condition="c", voxel_z_um=0.5)
    assert df.empty
    assert list(df.columns) == ["row", "condition", "model", "x", "y"]


@pytest.mark.unit
def test_write_csvs_use_lf_line_endings(tmp_path):
    """CSV writers must emit LF-only line endings per repo policy."""
    iou_csv = write_accuracy_vs_iou_csv(
        build_accuracy_vs_iou_rows({0.5: 0.8}, model="m", condition="c"), tmp_path / "iou.csv"
    )
    dc_csv = write_depth_cnr_csv(
        build_depth_cnr_rows(_object_df(), model="m", condition="c", voxel_z_um=0.5), tmp_path / "dc.csv"
    )
    for path in (iou_csv, dc_csv):
        raw = path.read_bytes()
        assert b"\r\n" not in raw
    # Round-trips back to the same schema.
    assert list(pd.read_csv(iou_csv).columns) == ["model", "condition", "iou_threshold", "average_precision"]
    assert list(pd.read_csv(dc_csv).columns) == ["row", "condition", "model", "x", "y"]


@pytest.mark.unit
def test_resolve_gold_mask_path_matches_full_volume_mask(tmp_path):
    """Resolver returns the full-volume scene mask, not the downsampled PreprocessCrops one."""
    project = tmp_path / "proj"
    scene = "exp_S0"
    stem = f"{scene}_C1_T0001"
    correction = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
    target = project / "preprocessed" / correction / scene / f"{stem}.tif"
    target.parent.mkdir(parents=True)
    target.touch()

    scene_dir = project / "segmented" / f"{correction}_3d_flows" / scene
    scene_dir.mkdir(parents=True)
    gold = scene_dir / f"{stem}_cp_masks.tif"
    gold.touch()
    # The downsampled working crop must be ignored.
    crops = scene_dir / "PreprocessCrops"
    crops.mkdir()
    (crops / f"{stem}_nuclei_3d_flows_masks_preprocessed.tif").touch()

    assert resolve_gold_mask_path(target, project, "nuclei") == gold


@pytest.mark.unit
def test_resolve_gold_mask_path_falls_back_to_training_masks(tmp_path):
    """When no scene mask exists, fall back to Training/Masks/<stem>_cp_masks.tif."""
    project = tmp_path / "proj"
    scene = "exp_S2"
    stem = f"{scene}_C1_T0001"
    correction = "Raw_Crop"
    target = project / "preprocessed" / correction / scene / f"{stem}.tif"
    target.parent.mkdir(parents=True)
    target.touch()

    masks = project / "Training" / "Masks"
    masks.mkdir(parents=True)
    gold = masks / f"{stem}_cp_masks.tif"
    gold.touch()
    assert resolve_gold_mask_path(target, project, "nuclei") == gold


@pytest.mark.unit
def test_compute_uint16_rescale_range_mode_floor_and_percentile():
    """out_min tracks the modal background peak; out_max tracks the upper percentile."""
    rng = np.random.default_rng(0)
    # Background mode near -0.25 plus a sparse bright signal tail to ~2.5.
    bg = rng.normal(-0.25, 0.05, size=200_000)
    signal = rng.uniform(1.0, 2.5, size=5_000)
    vol = np.concatenate([bg, signal]).astype(np.float32)

    out_min, out_max = compute_uint16_rescale_range(vol, max_percentile=99.0)
    assert -0.45 < out_min < -0.05  # near the background mode, not the negative tail
    assert out_max > out_min
    assert out_max == pytest.approx(float(np.percentile(vol, 99.0)), rel=1e-6)


@pytest.mark.unit
def test_compute_uint16_rescale_range_mode_offset_and_degenerate():
    rng = np.random.default_rng(1)
    vol = rng.normal(0.0, 0.1, size=50_000).astype(np.float32)
    base_min, _ = compute_uint16_rescale_range(vol, mode_offset_bins=0)
    up_min, _ = compute_uint16_rescale_range(vol, mode_offset_bins=2)
    assert up_min > base_min  # positive offset raises the floor
    # Constant volume -> out_max strictly above out_min (no zero-width range).
    const_min, const_max = compute_uint16_rescale_range(np.full(1000, 3.0, dtype=np.float32))
    assert const_max > const_min


@pytest.mark.unit
def test_resolve_gold_mask_path_returns_none_when_absent(tmp_path):
    project = tmp_path / "proj"
    target = project / "preprocessed" / "Raw_Crop" / "exp_S9" / "exp_S9_C1_T0001.tif"
    target.parent.mkdir(parents=True)
    target.touch()
    assert resolve_gold_mask_path(target, project, "nuclei") is None


def _pair(stem: str, root: str) -> LFSourcePair:
    from pathlib import Path

    return LFSourcePair(
        stem=stem,
        input_path=Path(f"/raw/bf_{stem}.tif"),
        target_path=Path(f"{root}/fl_{stem}.tif"),
    )


@pytest.mark.unit
def test_remap_pairs_to_gold_source_swaps_target_keeps_input():
    """Gold remap swaps target_path to the matching gold pair (by stem) but keeps brightfield input."""
    test_pairs = [_pair("S0_T0", "/raw"), _pair("S1_T0", "/raw")]
    gold_pairs = [_pair("S0_T0", "/denoised")]  # only S0 has a denoised gold match

    remapped, dropped = remap_pairs_to_gold_source(test_pairs, gold_pairs)

    assert dropped == 1  # S1_T0 has no gold-source match -> dropped
    assert len(remapped) == 1
    assert remapped[0].stem == "S0_T0"
    # Compare Path objects (not stringified paths) so this is OS-agnostic (Windows uses backslashes).
    assert remapped[0].input_path == test_pairs[0].input_path  # brightfield input unchanged
    assert remapped[0].target_path == gold_pairs[0].target_path  # gold/intensity target swapped in


@pytest.mark.unit
def test_remap_pairs_to_gold_source_no_matches_drops_all():
    """When no gold pair matches, every test pair is dropped (caller falls back)."""
    test_pairs = [_pair("S0_T0", "/raw"), _pair("S1_T0", "/raw")]
    remapped, dropped = remap_pairs_to_gold_source(test_pairs, [])
    assert remapped == [] and dropped == 2
