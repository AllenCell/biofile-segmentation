"""Pure-helper tests for tracker-driven merge correction (WS3)."""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.segmentation.tracker_merge_correction import (
    bbox_from_label,
    intensity_variant_from_segmented,
    merged_targets_from_frame_stats,
)


@pytest.mark.unit
def test_intensity_variant_strips_segmentation_suffix():
    assert intensity_variant_from_segmented("FixedOffsetCorrected_Denoised_Crop_3d_flows") == (
        "FixedOffsetCorrected_Denoised_Crop"
    )
    assert intensity_variant_from_segmented("Raw_Crop_2d_stitched") == "Raw_Crop"
    assert intensity_variant_from_segmented("SomethingElse") == "SomethingElse"  # no suffix -> unchanged


@pytest.mark.unit
def test_merged_targets_from_frame_stats_parses_ids_and_skips_empty():
    rows = [
        {"timepoint": "1", "merged_object_ids": ""},
        {"timepoint": "2", "merged_object_ids": "12;13;0;-1"},  # 0 and -1 dropped
        {"timepoint": "3", "merged_object_ids": "7"},
        {"timepoint": "", "merged_object_ids": "9"},  # bad timepoint -> skipped
    ]
    out = merged_targets_from_frame_stats(rows)
    assert out == {2: [12, 13], 3: [7]}


@pytest.mark.unit
def test_bbox_from_label_half_open_and_missing():
    mask = np.zeros((5, 6, 7), dtype=np.uint16)
    mask[1:3, 2:4, 3:6] = 9  # z 1-2, y 2-3, x 3-5
    assert bbox_from_label(mask, 9) == (1, 2, 3, 3, 4, 6)  # max indices exclusive
    assert bbox_from_label(mask, 999) is None  # absent label


def _merge_correction_project(tmp_path, corrected, monkeypatch):
    """One scene, one flagged timepoint; the model's split stubbed to return ``corrected``."""
    import tifffile

    from bfs2.segmentation import tracker_merge_correction

    variant, scene = "Raw_Crop_3d_flows", "pos_S0"
    stats = tmp_path / "tracked" / f"{variant}_tracked" / scene
    masks = tmp_path / "segmented" / variant / scene
    volumes = tmp_path / "preprocessed" / "Raw_Crop" / scene
    for d in (stats, masks, volumes):
        d.mkdir(parents=True)
    (stats / "frame_statistics.csv").write_text("timepoint,merged_object_ids\n0,5\n", encoding="utf-8")
    tifffile.imwrite(masks / "pos_S0_C0_T0000_cp_masks.tif", np.where(corrected > 0, 5, 0).astype(np.uint16))
    tifffile.imwrite(volumes / "pos_S0_C0_T0000.tif", np.ones(corrected.shape, np.uint16))
    monkeypatch.setattr(
        tracker_merge_correction, "correct_merged_mask", lambda mask, volume, labels, model, **kw: (corrected, 1, [])
    )
    tracker_merge_correction.run_merge_correction(tmp_path, scene, variant, model=None, anisotropy=1.0, gpu_device=None)
    return tifffile.imread(
        tmp_path / "segmented" / f"{variant}_mergecorrected" / scene / "pos_S0_C0_T0000_cp_masks.tif"
    )


@pytest.mark.unit
def test_run_merge_correction_writes_new_ids_above_uint16_whole(tmp_path, monkeypatch):
    """A split's pieces past 65,535 are written as uint32, not wrapped (65,536 used to become background)."""
    corrected = np.zeros((2, 6, 6), np.uint32)
    corrected[0, :3] = 65536
    corrected[0, 3:] = 65537
    corrected[1] = 7
    written = _merge_correction_project(tmp_path, corrected, monkeypatch)
    assert written.dtype == np.uint32
    np.testing.assert_array_equal(written, corrected)


@pytest.mark.unit
def test_run_merge_correction_keeps_uint16_while_ids_fit_and_refuses_invalid_ids(tmp_path, monkeypatch):
    corrected = np.zeros((2, 6, 6), np.int64)
    corrected[0] = 9
    corrected[1, :2] = 65535
    written = _merge_correction_project(tmp_path / "fits", corrected, monkeypatch)
    assert written.dtype == np.uint16
    np.testing.assert_array_equal(written, corrected)
    corrected[1, 0, 0] = -1
    with pytest.raises(ValueError, match="negative"):
        _merge_correction_project(tmp_path / "negative", corrected, monkeypatch)
