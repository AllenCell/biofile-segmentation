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
