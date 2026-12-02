"""Tests for _resolve_features_raw_dir — feat_input_source resolution in batch features."""

from __future__ import annotations

import pytest

from bfs2.cli import _resolve_features_raw_dir

pytestmark = pytest.mark.unit


def test_resolves_first_existing_crop_variant(tmp_path):
    # crop enabled -> actual dirs carry a _Crop suffix; feat_input_source lacks it
    (tmp_path / "preprocessed/BROffsetCorrected_Crop").mkdir(parents=True)
    (tmp_path / "preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop").mkdir(parents=True)
    src = (
        "preprocessed/BROffsetCorrected"
        "|preprocessed/BROffsetCorrected_AttenuationCorrected"
        "|preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised"
    )
    # with no masks_dir hint, first candidate whose _Crop dir exists wins
    assert _resolve_features_raw_dir(tmp_path, src) == tmp_path / "preprocessed/BROffsetCorrected_Crop"


def test_aligns_raw_dir_to_masks_variant(tmp_path):
    # raw images must come from the SAME preprocessing variant as the masks, or
    # features finds 0 objects. masks dir carries a _3d_flows seg suffix.
    (tmp_path / "preprocessed/BROffsetCorrected_Crop").mkdir(parents=True)
    (tmp_path / "preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop").mkdir(parents=True)
    masks_dir = tmp_path / "segmented/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows"
    masks_dir.mkdir(parents=True)
    src = "preprocessed/BROffsetCorrected|preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised"
    # even though BROffsetCorrected_Crop exists first, the masks variant wins
    assert (
        _resolve_features_raw_dir(tmp_path, src, masks_dir)
        == tmp_path / "preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
    )


def test_aligns_raw_dir_to_a_2d_stitched_masks_variant(tmp_path):
    # segmentation names its folder <preproc>_2d_stitched; a 2-D plate (Raw) must map back to preprocessed/Raw
    (tmp_path / "preprocessed/Raw").mkdir(parents=True)
    masks_dir = tmp_path / "segmented/Raw_2d_stitched"
    masks_dir.mkdir(parents=True)
    assert _resolve_features_raw_dir(tmp_path, "", masks_dir) == tmp_path / "preprocessed/Raw"


def test_aligns_when_masks_dir_is_a_scene_subdir(tmp_path):
    # a fresh run passes masks_dir as the per-scene subdir under the variant dir,
    # not the variant dir itself — the variant must still be recovered.
    (tmp_path / "preprocessed/BROffsetCorrected_Crop").mkdir(parents=True)
    (tmp_path / "preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop").mkdir(parents=True)
    masks_dir = (
        tmp_path / "segmented/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows/3500008771_E9-124_S0"
    )
    masks_dir.mkdir(parents=True)
    src = "preprocessed/BROffsetCorrected|preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised"
    assert (
        _resolve_features_raw_dir(tmp_path, src, masks_dir)
        == tmp_path / "preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
    )


def test_prefers_crop_over_plain_but_uses_plain_when_no_crop(tmp_path):
    (tmp_path / "preprocessed/BROffsetCorrected").mkdir(parents=True)  # no crop suffix (crop disabled)
    assert (
        _resolve_features_raw_dir(tmp_path, "preprocessed/BROffsetCorrected")
        == tmp_path / "preprocessed/BROffsetCorrected"
    )


def test_falls_back_to_first_candidate_when_none_exist(tmp_path):
    # nothing on disk -> return first candidate so the not-found error names a real dir
    assert _resolve_features_raw_dir(tmp_path, "A|B|C") == tmp_path / "A"


def test_single_source_no_pipe(tmp_path):
    (tmp_path / "Raw_Crop").mkdir()
    assert _resolve_features_raw_dir(tmp_path, "Raw") == tmp_path / "Raw_Crop"


def test_crop_disabled_prefers_plain_over_stale_crop(tmp_path):
    # both dirs exist (reused output dir); a non-cropped run must NOT route to _Crop
    (tmp_path / "Raw").mkdir()
    (tmp_path / "Raw_Crop").mkdir()
    assert _resolve_features_raw_dir(tmp_path, "Raw", crop_enabled=False) == tmp_path / "Raw"
    # a cropped run still prefers the _Crop variant
    assert _resolve_features_raw_dir(tmp_path, "Raw", crop_enabled=True) == tmp_path / "Raw_Crop"


def test_crop_disabled_falls_back_to_crop_when_plain_missing(tmp_path):
    # only the cropped dir exists -> still resolvable (not a hard failure)
    (tmp_path / "Raw_Crop").mkdir()
    assert _resolve_features_raw_dir(tmp_path, "Raw", crop_enabled=False) == tmp_path / "Raw_Crop"
