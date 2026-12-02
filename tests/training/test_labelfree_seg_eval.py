"""Unit tests for the pure builders in ``bfs2.training.labelfree_seg_eval``.

The Cellpose + label-free inference orchestration is GPU-only (no-cover); these tests
cover the dataframe/CSV builders and gold-mask path resolution, which are pure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bfs2.training.labelfree_seg_eval import (
    MITOTIC_PHASE_CLASSES,
    build_accuracy_vs_iou_rows,
    build_class_recall_vs_iou_rows,
    build_depth_cnr_by_class_rows,
    build_depth_cnr_rows,
    compute_uint16_rescale_range,
    remap_pairs_to_gold_source,
    resolve_gold_mask_path,
    segment_downsampled,
    sibling_channel_path,
    write_accuracy_vs_iou_csv,
    write_class_recall_vs_iou_csv,
    write_depth_cnr_by_class_csv,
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
def test_build_class_recall_vs_iou_rows_uses_best_iou_per_class():
    """recall(class, t) = fraction of that class's gold objects with best_iou >= t."""
    obj_df = pd.DataFrame(
        {
            "volume": ["v"] * 6,
            "gt_label": [1, 2, 3, 4, 5, 6],
            "best_iou": [0.9, 0.4, 0.6, 0.8, 0.2, 0.55],
            "gt_class": ["mitotic", "mitotic", "mitotic", "interphase", "interphase", ""],
        }
    )
    df = build_class_recall_vs_iou_rows(obj_df, (0.5, 0.7), model="m", condition="preprocessed")

    assert set(df.columns) == {"model", "condition", "gt_class", "iou_threshold", "recall", "n_objects"}
    # mitotic best_ious [0.9, 0.4, 0.6]: recall@0.5 = 2/3, recall@0.7 = 1/3
    mito = df[df["gt_class"] == "mitotic"].set_index("iou_threshold")
    assert mito.loc[0.5, "recall"] == pytest.approx(2 / 3)
    assert mito.loc[0.7, "recall"] == pytest.approx(1 / 3)
    assert (mito["n_objects"] == 3).all()
    # empty gt_class is pooled under "unlabeled", never dropped
    assert "unlabeled" in set(df["gt_class"])


def test_build_class_recall_vs_iou_rows_empty_without_class_column():
    """No gt_class column (no classifier LUT) -> empty frame with the right columns, no crash."""
    obj_df = pd.DataFrame({"volume": ["v"], "gt_label": [1], "best_iou": [0.9]})
    df = build_class_recall_vs_iou_rows(obj_df, (0.5,), model="m", condition="c")
    assert df.empty
    assert list(df.columns) == ["model", "condition", "gt_class", "iou_threshold", "recall", "n_objects"]


def test_write_class_recall_vs_iou_csv_roundtrips(tmp_path):
    obj_df = pd.DataFrame(
        {"volume": ["v", "v"], "gt_label": [1, 2], "best_iou": [0.8, 0.3], "gt_class": ["mitotic", "mitotic"]}
    )
    df = build_class_recall_vs_iou_rows(obj_df, (0.5,), model="m", condition="c")
    out = write_class_recall_vs_iou_csv(df, tmp_path / "recall_vs_iou_by_class.csv")
    assert out.exists()
    reloaded = pd.read_csv(out)
    assert reloaded[reloaded["gt_class"] == "mitotic"]["recall"].iloc[0] == pytest.approx(0.5)


def test_build_depth_cnr_by_class_rows_splits_by_phenotype():
    """One accuracy-vs-depth/CNR curve per gt_class, long-form with a gt_class column."""
    obj_df = pd.DataFrame(
        {
            "volume": ["v"] * 8,
            "gt_label": range(1, 9),
            "matched": [True, True, False, True, True, False, True, False],
            "best_iou": np.linspace(0.4, 0.9, 8),
            "z_centroid": np.linspace(1, 100, 8),
            "cnr": np.linspace(0.5, 5.0, 8),
            "gt_class": ["interphase", "interphase", "mitotic", "interphase", "mitotic", "mitotic", "", ""],
        }
    )
    df = build_depth_cnr_by_class_rows(obj_df, model="m", condition="preprocessed", voxel_z_um=0.5, n_bins=3)
    assert set(df.columns) == {"row", "condition", "model", "gt_class", "x", "y"}
    assert set(df["row"]) <= {"accuracy_vs_z_centroid_um", "accuracy_vs_cnr"}
    # empty class is pooled to "unlabeled"; interphase + mitotic + unlabeled all present
    assert {"interphase", "mitotic", "unlabeled"} <= set(df["gt_class"])


def test_build_depth_cnr_by_class_rows_empty_without_class_column():
    obj_df = pd.DataFrame({"volume": ["v"], "gt_label": [1], "z_centroid": [10.0], "cnr": [1.0], "matched": [True]})
    df = build_depth_cnr_by_class_rows(obj_df, model="m", condition="c", voxel_z_um=0.5)
    assert df.empty
    assert list(df.columns) == ["row", "condition", "model", "gt_class", "x", "y"]


def test_write_depth_cnr_by_class_csv_roundtrips(tmp_path):
    obj_df = pd.DataFrame(
        {
            "volume": ["v"] * 4,
            "gt_label": [1, 2, 3, 4],
            "matched": [True, False, True, True],
            "best_iou": [0.8, 0.3, 0.7, 0.9],  # accuracy_by_bins reads best_iou for mean_iou
            "z_centroid": [1.0, 2.0, 3.0, 4.0],
            "cnr": [1.0, 2.0, 3.0, 4.0],
            "gt_class": ["mitotic", "mitotic", "interphase", "interphase"],
        }
    )
    df = build_depth_cnr_by_class_rows(obj_df, model="m", condition="c", voxel_z_um=1.0, n_bins=2)
    out = write_depth_cnr_by_class_csv(df, tmp_path / "by_class.csv")
    assert out.exists()
    assert "gt_class" in pd.read_csv(out).columns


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


@pytest.mark.unit
def test_sibling_channel_path_swaps_channel_token():
    """The cyto target's _C0_ token is swapped to the nuclei channel, same dir/scene/timepoint."""
    from pathlib import Path

    cyto = Path("/proj/preprocessed/Denoised_Crop/001_S0/001_S0_C0_T0001.tif")
    nuc = sibling_channel_path(cyto, 1)
    assert nuc == Path("/proj/preprocessed/Denoised_Crop/001_S0/001_S0_C1_T0001.tif")
    # Only the channel token changes; scene dir + timepoint are untouched.
    assert nuc.parent == cyto.parent
    # Idempotent for the same index, and works for multi-digit channel indices.
    assert sibling_channel_path(cyto, 0) == cyto
    assert sibling_channel_path(cyto, 12).name == "001_S0_C12_T0001.tif"


@pytest.mark.unit
def test_sibling_channel_path_requires_channel_token():
    """A filename without a _C<n>_ token is a hard error (label-free files always carry one)."""
    from pathlib import Path

    with pytest.raises(ValueError, match="channel token"):
        sibling_channel_path(Path("/proj/no_channel_token.tif"), 1)


@pytest.mark.unit
def test_class_recall_aggregates_fine_grained_mitotic_phases():
    """All five fine-grained phases roll up into one 'mitotic' recall row (union)."""
    obj_df = pd.DataFrame(
        {
            "volume": ["v"] * 7,
            "gt_label": list(range(1, 8)),
            # 5 mitotic-phase objects (best_iou 0.9,0.4,0.6,0.8,0.55) + interphase + apoptotic
            "best_iou": [0.9, 0.4, 0.6, 0.8, 0.55, 0.95, 0.2],
            "gt_class": [
                "prophase",
                "prometaphase",
                "metaphase",
                "anaphase",
                "telophase",
                "interphase",
                "apoptotic",
            ],
        }
    )
    df = build_class_recall_vs_iou_rows(obj_df, (0.5, 0.7), model="m", condition="c")

    # Every per-phase row still present, PLUS an aggregate "mitotic" row pooling all 5 phases.
    assert MITOTIC_PHASE_CLASSES | {"interphase", "apoptotic", "mitotic"} <= set(df["gt_class"])
    mito = df[df["gt_class"] == "mitotic"].set_index("iou_threshold")
    assert (mito["n_objects"] == 5).all()
    # pooled best_iou [0.9,0.4,0.6,0.8,0.55]: recall@0.5 = 4/5 (all but 0.4), recall@0.7 = 2/5 (0.9,0.8)
    assert mito.loc[0.5, "recall"] == pytest.approx(4 / 5)
    assert mito.loc[0.7, "recall"] == pytest.approx(2 / 5)


@pytest.mark.unit
def test_class_recall_mitotic_phase_matching_is_case_insensitive():
    """Capitalized phase labels ('Prophase', 'Metaphase') still aggregate into 'mitotic'."""
    obj_df = pd.DataFrame(
        {
            "volume": ["v"] * 3,
            "gt_label": [1, 2, 3],
            "best_iou": [0.9, 0.4, 0.95],
            "gt_class": ["Prophase", "Metaphase", "Interphase"],
        }
    )
    df = build_class_recall_vs_iou_rows(obj_df, (0.5,), model="m", condition="c")
    mito = df[df["gt_class"] == "mitotic"]
    assert (mito["n_objects"] == 2).all()  # Prophase + Metaphase pooled despite capitalization


@pytest.mark.unit
def test_class_recall_coarse_mitotic_not_double_counted():
    """A coarse classifier already emitting 'mitotic' gets no duplicate aggregate row."""
    obj_df = pd.DataFrame(
        {
            "volume": ["v"] * 3,
            "gt_label": [1, 2, 3],
            "best_iou": [0.9, 0.4, 0.95],
            "gt_class": ["mitotic", "mitotic", "interphase"],
        }
    )
    df = build_class_recall_vs_iou_rows(obj_df, (0.5,), model="m", condition="c")
    mito = df[df["gt_class"] == "mitotic"]
    # exactly one mitotic row per IoU threshold (n=2), not doubled
    assert (mito["n_objects"] == 2).all()
    assert len(mito) == 1  # one threshold, one row


@pytest.mark.unit
def test_class_recall_no_mitotic_row_without_phases():
    """No mitotic aggregate when the classifier has neither 'mitotic' nor any phase."""
    obj_df = pd.DataFrame(
        {"volume": ["v", "v"], "gt_label": [1, 2], "best_iou": [0.9, 0.2], "gt_class": ["interphase", "apoptotic"]}
    )
    df = build_class_recall_vs_iou_rows(obj_df, (0.5,), model="m", condition="c")
    assert "mitotic" not in set(df["gt_class"])


@pytest.mark.unit
def test_depth_cnr_by_class_aggregates_mitotic_phases():
    """The per-class depth/CNR builder emits an aggregate 'mitotic' curve == pooling all 5 phases."""
    obj_df = pd.DataFrame(
        {
            "volume": ["v"] * 7,
            "gt_label": range(1, 8),
            "matched": [True, False, True, True, False, True, False],
            "best_iou": [0.6, 0.3, 0.7, 0.8, 0.55, 0.9, 0.2],
            "z_centroid": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            "cnr": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            "gt_class": ["prophase", "prometaphase", "metaphase", "anaphase", "telophase", "interphase", "apoptotic"],
        }
    )
    df = build_depth_cnr_by_class_rows(obj_df, model="m", condition="c", voxel_z_um=1.0, n_bins=2)
    # aggregate curve present alongside every per-phase curve
    assert MITOTIC_PHASE_CLASSES | {"mitotic"} <= set(df["gt_class"])

    # The aggregate 'mitotic' rows must equal building curves from the 5 pooled phases directly.
    phases_only = obj_df[obj_df["gt_class"].isin(MITOTIC_PHASE_CLASSES)].assign(gt_class="mitotic")
    expected = build_depth_cnr_by_class_rows(phases_only, model="m", condition="c", voxel_z_um=1.0, n_bins=2)
    got_mito = df[df["gt_class"] == "mitotic"].reset_index(drop=True)
    assert got_mito[["row", "x", "y"]].equals(expected[["row", "x", "y"]].reset_index(drop=True))


@pytest.mark.unit
def test_segment_downsampled_round_trips_masks_to_full_resolution():
    """Volumes reach the segmenter at 1/ds resolution; masks come back at the original shape."""
    vol = np.arange(5 * 7 * 9, dtype=np.uint16).reshape(5, 7, 9)
    seen: list[tuple[int, ...]] = []

    def fake_segment(small):
        seen.append(tuple(small[0].shape))
        m = np.zeros(small[0].shape, dtype=np.int32)
        m[1:, 1:, 1:] = 7
        return m

    masks = segment_downsampled([vol], 2, fake_segment)
    assert seen == [(3, 4, 5)]  # ceil(5/2), ceil(7/2), ceil(9/2): edge-padded, not truncated
    assert masks.shape == vol.shape and masks.dtype == np.int32
    assert masks[0].max() == 0 and masks[4, 6, 8] == 7  # nearest-neighbour, labels preserved


@pytest.mark.unit
def test_segment_downsampled_passes_through_at_factor_one():
    vol = np.ones((4, 6, 6), dtype=np.uint16)
    calls = []

    def fake_segment(small):
        calls.append(small)
        return small[0] * 3

    out = segment_downsampled([vol, vol], 1, fake_segment)
    assert len(calls) == 1 and len(calls[0]) == 2 and calls[0][0] is vol
    assert out.shape == vol.shape and out.max() == 3
