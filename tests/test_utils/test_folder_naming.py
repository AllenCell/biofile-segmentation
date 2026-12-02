"""Tests for bfs2/utils/folder_naming.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.utils.folder_naming import (
    get_crop_suffix_from_params,
    get_display_name,
    get_input_source_display_name,
    get_preproc_folder_from_params,
    get_preproc_folder_name,
    get_seg_folder_from_params,
    get_seg_folder_name,
    get_step_input_options,
    get_track_folder_from_params,
    get_track_folder_name,
    parse_folder_name,
    resolve_preprocessing_paths,
    scan_mask_directories,
    scan_preproc_directories,
    scan_seg_directories,
)

# =============================================================================
# get_preproc_folder_name
# =============================================================================


@pytest.mark.unit
def test_get_preproc_folder_name_offset_default_returns_fixed():
    assert get_preproc_folder_name("offset") == "FixedOffsetCorrected"


@pytest.mark.unit
def test_get_preproc_folder_name_image_returns_br():
    assert get_preproc_folder_name("image") == "BROffsetCorrected"


@pytest.mark.unit
def test_get_preproc_folder_name_none_returns_raw():
    assert get_preproc_folder_name("none") == "Raw"


@pytest.mark.unit
def test_get_preproc_folder_name_with_attenuation():
    result = get_preproc_folder_name("offset", z_attenuation=True)
    assert result == "FixedOffsetCorrected_AttenuationCorrected"


@pytest.mark.unit
def test_get_preproc_folder_name_with_denoise():
    result = get_preproc_folder_name("none", denoise=True)
    assert result == "Raw_Denoised"


@pytest.mark.unit
def test_get_preproc_folder_name_with_crop():
    result = get_preproc_folder_name("none", crop=True)
    assert result == "Raw_Crop"


@pytest.mark.unit
def test_get_preproc_folder_name_all_flags():
    result = get_preproc_folder_name("image", z_attenuation=True, denoise=True, crop=True)
    assert result == "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"


@pytest.mark.unit
def test_get_preproc_folder_name_suffix_order():
    """Attenuation comes before Denoised, Denoised before Crop."""
    result = get_preproc_folder_name("offset", z_attenuation=True, denoise=True, crop=True)
    parts = result.split("_")
    atten_idx = parts.index("AttenuationCorrected")
    denoise_idx = parts.index("Denoised")
    crop_idx = parts.index("Crop")
    assert atten_idx < denoise_idx < crop_idx


@pytest.mark.unit
def test_get_preproc_folder_name_unknown_mode_defaults_to_fixed():
    result = get_preproc_folder_name("unknown_mode")
    assert result == "FixedOffsetCorrected"


# =============================================================================
# get_preproc_folder_from_params
# =============================================================================


@pytest.mark.unit
def test_get_preproc_folder_from_params_basic():
    params = {"blackref_mode": "none"}
    assert get_preproc_folder_from_params(params) == "Raw"


@pytest.mark.unit
def test_get_preproc_folder_from_params_string_booleans():
    params = {
        "blackref_mode": "offset",
        "z_attenuation": "true",
        "denoise": "false",
    }
    assert get_preproc_folder_from_params(params) == "FixedOffsetCorrected_AttenuationCorrected"


@pytest.mark.unit
def test_get_preproc_folder_from_params_crop_enabled():
    params = {"blackref_mode": "none", "crop_enabled": True}
    assert get_preproc_folder_from_params(params) == "Raw_Crop"


@pytest.mark.unit
def test_get_preproc_folder_from_params_empty_dict():
    assert get_preproc_folder_from_params({}) == "FixedOffsetCorrected"


@pytest.mark.unit
def test_get_preproc_folder_from_params_string_yes_no():
    params = {"blackref_mode": "image", "denoise": "yes", "z_attenuation": "no"}
    assert get_preproc_folder_from_params(params) == "BROffsetCorrected_Denoised"


# =============================================================================
# get_seg_folder_name
# =============================================================================


@pytest.mark.unit
def test_get_seg_folder_name_2d():
    result = get_seg_folder_name("FixedOffsetCorrected", "2d_stitched")
    assert result == "FixedOffsetCorrected_2d_stitched"


@pytest.mark.unit
def test_get_seg_folder_name_3d():
    result = get_seg_folder_name("Raw_Denoised", "3d_flow")
    assert result == "Raw_Denoised_3d_flow"


# =============================================================================
# get_seg_folder_from_params
# =============================================================================


@pytest.mark.unit
def test_get_seg_folder_from_params_default():
    params = {"blackref_mode": "none"}
    assert get_seg_folder_from_params(params) == "Raw_2d_stitched"


@pytest.mark.unit
def test_get_seg_folder_from_params_3d_flow():
    params = {"blackref_mode": "offset", "seg_method": "3d_flow"}
    assert get_seg_folder_from_params(params) == "FixedOffsetCorrected_3d_flow"


@pytest.mark.unit
def test_get_seg_folder_from_params_normalizes_method():
    params = {"blackref_mode": "none", "seg_method": "3D-Flow"}
    assert get_seg_folder_from_params(params) == "Raw_3d_flow"


@pytest.mark.unit
def test_get_seg_folder_from_params_defaults_to_2d_stitched():
    params = {"blackref_mode": "none", "seg_method": "something_else"}
    assert get_seg_folder_from_params(params) == "Raw_2d_stitched"


# =============================================================================
# get_track_folder_name
# =============================================================================


@pytest.mark.unit
def test_get_track_folder_name_appends_tracked():
    result = get_track_folder_name("FixedOffsetCorrected_2d_stitched")
    assert result == "FixedOffsetCorrected_2d_stitched_tracked"


# =============================================================================
# get_track_folder_from_params
# =============================================================================


@pytest.mark.unit
def test_get_track_folder_from_params_full_chain():
    params = {"blackref_mode": "image", "seg_method": "3d_flow"}
    assert get_track_folder_from_params(params) == "BROffsetCorrected_3d_flow_tracked"


# =============================================================================
# get_display_name
# =============================================================================


@pytest.mark.unit
def test_get_display_name_exact_preproc_match():
    assert get_display_name("Raw") == "Raw (no preprocessing)"
    assert get_display_name("FixedOffsetCorrected_Denoised") == "Fixed Offset Corrected Denoised"


@pytest.mark.unit
def test_get_display_name_cropped_variant():
    assert get_display_name("Raw_Denoised_Crop") == "Raw Denoised (Cropped)"


@pytest.mark.unit
def test_get_display_name_segmentation_folder():
    result = get_display_name("FixedOffsetCorrected_3d_flow")
    assert result == "Fixed Offset Corrected -> 3d_flow"


@pytest.mark.unit
def test_get_display_name_tracked_folder():
    result = get_display_name("Raw_2d_stitched_tracked")
    assert result == "Raw (no preprocessing) -> 2d_stitched (tracked)"


@pytest.mark.unit
def test_get_display_name_unknown_returns_as_is():
    assert get_display_name("SomethingRandom") == "SomethingRandom"


@pytest.mark.unit
def test_get_display_name_cropped_seg():
    result = get_display_name("Raw_Crop_2d_stitched")
    assert result == "Raw (no preprocessing) (Cropped) -> 2d_stitched"


# =============================================================================
# parse_folder_name
# =============================================================================


@pytest.mark.unit
def test_parse_folder_name_raw():
    result = parse_folder_name("Raw")
    assert result["blackref_mode"] == "none"
    assert result["z_attenuation"] is False
    assert result["denoise"] is False
    assert result["crop"] is False
    assert result["seg_method"] is None
    assert result["tracked"] is False


@pytest.mark.unit
def test_parse_folder_name_full_chain():
    result = parse_folder_name("FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flow_tracked")
    assert result["blackref_mode"] == "offset"
    assert result["z_attenuation"] is True
    assert result["denoise"] is True
    assert result["crop"] is True
    assert result["seg_method"] == "3d_flow"
    assert result["tracked"] is True


@pytest.mark.unit
def test_parse_folder_name_br_with_attenuation():
    result = parse_folder_name("BROffsetCorrected_AttenuationCorrected")
    assert result["blackref_mode"] == "image"
    assert result["z_attenuation"] is True


@pytest.mark.unit
def test_parse_folder_name_seg_method_2d():
    result = parse_folder_name("Raw_2d_stitched")
    assert result["seg_method"] == "2d_stitched"
    assert result["tracked"] is False


@pytest.mark.unit
def test_parse_folder_name_tracked():
    result = parse_folder_name("Raw_2d_stitched_tracked")
    assert result["tracked"] is True
    assert result["seg_method"] == "2d_stitched"


# =============================================================================
# scan_preproc_directories
# =============================================================================


@pytest.mark.unit
def test_scan_preproc_directories_finds_dirs_with_tifs(tmp_path: Path):
    raw_dir = tmp_path / "Raw"
    raw_dir.mkdir()
    (raw_dir / "image.tif").touch()

    result = scan_preproc_directories(tmp_path)
    assert len(result) == 1
    assert result[0][1] == "Raw"


@pytest.mark.unit
def test_scan_preproc_directories_ignores_empty_dirs(tmp_path: Path):
    (tmp_path / "Raw").mkdir()
    result = scan_preproc_directories(tmp_path)
    assert len(result) == 0


@pytest.mark.unit
def test_scan_preproc_directories_nonexistent_root(tmp_path: Path):
    result = scan_preproc_directories(tmp_path / "nonexistent")
    assert result == []


@pytest.mark.unit
def test_scan_preproc_directories_multiple(tmp_path: Path):
    for name in ["Raw", "FixedOffsetCorrected"]:
        d = tmp_path / name
        d.mkdir()
        (d / "data.tif").touch()

    result = scan_preproc_directories(tmp_path)
    assert len(result) == 2
    dir_names = [r[1] for r in result]
    assert "Raw" in dir_names
    assert "FixedOffsetCorrected" in dir_names


@pytest.mark.unit
def test_scan_preproc_directories_tiff_extension(tmp_path: Path):
    d = tmp_path / "Raw_Denoised"
    d.mkdir()
    (d / "image.tiff").touch()

    result = scan_preproc_directories(tmp_path)
    assert len(result) == 1
    assert result[0][1] == "Raw_Denoised"


# =============================================================================
# scan_seg_directories
# =============================================================================


@pytest.mark.unit
def test_scan_seg_directories_finds_seg_dirs(tmp_path: Path):
    d = tmp_path / "Raw_2d_stitched"
    d.mkdir()

    result = scan_seg_directories(tmp_path)
    assert len(result) == 1
    assert result[0][1] == "Raw_2d_stitched"


@pytest.mark.unit
def test_scan_seg_directories_finds_tracked(tmp_path: Path):
    (tmp_path / "Raw_2d_stitched").mkdir()
    (tmp_path / "Raw_2d_stitched_tracked").mkdir()

    result = scan_seg_directories(tmp_path)
    assert len(result) == 2
    dir_names = [r[1] for r in result]
    assert "Raw_2d_stitched" in dir_names
    assert "Raw_2d_stitched_tracked" in dir_names


@pytest.mark.unit
def test_scan_seg_directories_nonexistent_root(tmp_path: Path):
    result = scan_seg_directories(tmp_path / "nonexistent")
    assert result == []


# =============================================================================
# scan_mask_directories
# =============================================================================


@pytest.mark.unit
def test_scan_mask_directories_finds_masks(tmp_path: Path):
    seg_dir = tmp_path / "segmented" / "Raw_2d_stitched"
    seg_dir.mkdir(parents=True)
    (seg_dir / "t001_cp_masks.tif").touch()

    result = scan_mask_directories(tmp_path)
    assert len(result) == 1
    assert result[0][1] == "segmented/Raw_2d_stitched"


@pytest.mark.unit
def test_scan_mask_directories_skips_tracked(tmp_path: Path):
    seg_dir = tmp_path / "segmented" / "Raw_2d_stitched_tracked"
    seg_dir.mkdir(parents=True)
    (seg_dir / "t001_cp_masks.tif").touch()

    result = scan_mask_directories(tmp_path)
    assert len(result) == 0


@pytest.mark.unit
def test_scan_mask_directories_no_segmented_dir(tmp_path: Path):
    result = scan_mask_directories(tmp_path)
    assert result == []


@pytest.mark.unit
def test_scan_mask_directories_ignores_dir_without_masks(tmp_path: Path):
    seg_dir = tmp_path / "segmented" / "Raw_2d_stitched"
    seg_dir.mkdir(parents=True)
    (seg_dir / "other_file.tif").touch()

    result = scan_mask_directories(tmp_path)
    assert len(result) == 0


# =============================================================================
# get_input_source_display_name
# =============================================================================


@pytest.mark.unit
def test_get_input_source_display_name_known():
    assert get_input_source_display_name("auto") == "Auto (use previous stage output)"
    assert get_input_source_display_name("raw") == "Raw"
    assert get_input_source_display_name("custom") == "Custom Path"


@pytest.mark.unit
def test_get_input_source_display_name_unknown():
    assert get_input_source_display_name("something") == "something"


# =============================================================================
# get_crop_suffix_from_params
# =============================================================================


@pytest.mark.unit
def test_get_crop_suffix_from_params_enabled():
    assert get_crop_suffix_from_params({"crop_enabled": True}) == "_Crop"


@pytest.mark.unit
def test_get_crop_suffix_from_params_disabled():
    assert get_crop_suffix_from_params({"crop_enabled": False}) == ""


@pytest.mark.unit
def test_get_crop_suffix_from_params_string_true():
    assert get_crop_suffix_from_params({"crop_enabled": "true"}) == "_Crop"


@pytest.mark.unit
def test_get_crop_suffix_from_params_missing():
    assert get_crop_suffix_from_params({}) == ""


# =============================================================================
# get_step_input_options
# =============================================================================


@pytest.mark.unit
def test_get_step_input_options_black_reference():
    result = get_step_input_options("black_reference")
    assert result == ["raw"]


@pytest.mark.unit
def test_get_step_input_options_z_attenuation():
    result = get_step_input_options("z_attenuation")
    assert "auto" in result
    assert "raw" in result


@pytest.mark.unit
def test_get_step_input_options_denoise():
    result = get_step_input_options("denoise")
    assert "auto" in result
    assert "custom" in result


@pytest.mark.unit
def test_get_step_input_options_unknown_step():
    assert get_step_input_options("nonexistent") == []


# =============================================================================
# resolve_preprocessing_paths
# =============================================================================


@pytest.mark.unit
def test_resolve_preprocessing_paths_black_reference_offset(tmp_path: Path):
    preprocessed = tmp_path / "preprocessed"
    raw_dir = preprocessed / "Raw"
    raw_dir.mkdir(parents=True)

    params = {"blackref_mode": "offset"}
    result = resolve_preprocessing_paths(tmp_path, params, "black_reference")

    assert result["input_source"] == "raw"
    assert result["input_folder"] == "Raw"
    assert result["output_folder"] == "FixedOffsetCorrected"
    assert result["input_exists"] is True
    assert result["output_exists"] is False


@pytest.mark.unit
def test_resolve_preprocessing_paths_black_reference_image(tmp_path: Path):
    preprocessed = tmp_path / "preprocessed"
    (preprocessed / "Raw").mkdir(parents=True)

    params = {"blackref_mode": "image"}
    result = resolve_preprocessing_paths(tmp_path, params, "black_reference")

    assert result["output_folder"] == "BROffsetCorrected"


@pytest.mark.unit
def test_resolve_preprocessing_paths_z_attenuation_auto(tmp_path: Path):
    preprocessed = tmp_path / "preprocessed"
    (preprocessed / "FixedOffsetCorrected").mkdir(parents=True)

    params = {"zatt_input_source": "auto"}
    result = resolve_preprocessing_paths(tmp_path, params, "z_attenuation")

    assert result["input_source"] == "fixedoffset_corrected"
    assert result["input_folder"] == "FixedOffsetCorrected"
    assert result["output_folder"] == "FixedOffsetCorrected_AttenuationCorrected"


@pytest.mark.unit
def test_resolve_preprocessing_paths_z_attenuation_auto_fallback_raw(tmp_path: Path):
    preprocessed = tmp_path / "preprocessed"
    preprocessed.mkdir(parents=True)

    params = {"zatt_input_source": "auto"}
    result = resolve_preprocessing_paths(tmp_path, params, "z_attenuation")

    assert result["input_source"] == "raw"
    assert result["input_folder"] == "Raw"


@pytest.mark.unit
def test_resolve_preprocessing_paths_z_attenuation_explicit(tmp_path: Path):
    preprocessed = tmp_path / "preprocessed"
    (preprocessed / "BROffsetCorrected").mkdir(parents=True)

    params = {"zatt_input_source": "br_corrected"}
    result = resolve_preprocessing_paths(tmp_path, params, "z_attenuation")

    assert result["input_source"] == "br_corrected"
    assert result["input_folder"] == "BROffsetCorrected"
    assert result["output_folder"] == "BROffsetCorrected_AttenuationCorrected"


@pytest.mark.unit
def test_resolve_preprocessing_paths_denoise_auto(tmp_path: Path):
    preprocessed = tmp_path / "preprocessed"
    (preprocessed / "FixedOffsetCorrected_AttenuationCorrected").mkdir(parents=True)

    params = {"denoise_input_source": "auto"}
    result = resolve_preprocessing_paths(tmp_path, params, "denoise")

    assert result["input_source"] == "fixedoffset_attenuationcorrected"
    assert result["output_folder"] == "FixedOffsetCorrected_AttenuationCorrected_Denoised"


@pytest.mark.unit
def test_resolve_preprocessing_paths_denoise_custom(tmp_path: Path):
    preprocessed = tmp_path / "preprocessed"
    preprocessed.mkdir(parents=True)

    params = {"denoise_input_source": "custom", "denoise_input_path": "/some/path/MyFolder"}
    result = resolve_preprocessing_paths(tmp_path, params, "denoise")

    assert result["input_source"] == "custom"
    assert result["input_folder"] == "MyFolder"
    assert result["output_folder"] == "MyFolder_Denoised"


@pytest.mark.unit
def test_resolve_preprocessing_paths_output_exists_with_content(tmp_path: Path):
    preprocessed = tmp_path / "preprocessed"
    raw_dir = preprocessed / "Raw"
    raw_dir.mkdir(parents=True)
    out_dir = preprocessed / "FixedOffsetCorrected"
    out_dir.mkdir(parents=True)
    (out_dir / "data.tif").touch()

    params = {"blackref_mode": "offset"}
    result = resolve_preprocessing_paths(tmp_path, params, "black_reference")

    assert result["output_exists"] is True
    assert result["output_path"] == out_dir


@pytest.mark.unit
def test_resolve_preprocessing_paths_output_exists_empty(tmp_path: Path):
    preprocessed = tmp_path / "preprocessed"
    (preprocessed / "Raw").mkdir(parents=True)
    (preprocessed / "FixedOffsetCorrected").mkdir(parents=True)

    params = {"blackref_mode": "offset"}
    result = resolve_preprocessing_paths(tmp_path, params, "black_reference")

    assert result["output_exists"] is False


@pytest.mark.unit
def test_resolve_preprocessing_paths_crop_suffix(tmp_path: Path):
    preprocessed = tmp_path / "preprocessed"
    (preprocessed / "Raw_Crop").mkdir(parents=True)

    params = {"blackref_mode": "offset", "crop_enabled": True}
    result = resolve_preprocessing_paths(tmp_path, params, "black_reference")

    assert result["input_folder"] == "Raw_Crop"
    assert result["output_folder"] == "FixedOffsetCorrected_Crop"


@pytest.mark.unit
def test_resolve_preprocessing_paths_invalid_input_source(tmp_path: Path):
    preprocessed = tmp_path / "preprocessed"
    preprocessed.mkdir(parents=True)

    params = {"zatt_input_source": "invalid_source"}
    result = resolve_preprocessing_paths(tmp_path, params, "z_attenuation")

    # Should fall back to auto
    assert result["input_source"] == "raw"


@pytest.mark.unit
def test_resolve_preprocessing_paths_output_with_scene_subdirs(tmp_path: Path):
    preprocessed = tmp_path / "preprocessed"
    (preprocessed / "Raw").mkdir(parents=True)
    out_dir = preprocessed / "FixedOffsetCorrected"
    scene_dir = out_dir / "experiment_S0"
    scene_dir.mkdir(parents=True)
    (scene_dir / "frame.tif").touch()

    params = {"blackref_mode": "offset"}
    result = resolve_preprocessing_paths(tmp_path, params, "black_reference")

    assert result["output_exists"] is True


@pytest.mark.unit
@pytest.mark.parametrize(
    ("source", "folder"),
    [
        ("Raw (no preprocessing)", "Raw"),
        ("Raw + Attenuation + Denoised", "Raw_AttenuationCorrected_Denoised"),
        ("Fixed Offset + Attenuation Corrected", "FixedOffsetCorrected_AttenuationCorrected"),
        ("Black Ref + Attenuation + Denoised", "BROffsetCorrected_AttenuationCorrected_Denoised"),
        ("Label-Free", "LabelFree"),
        ("Label Free", "LabelFree"),
    ],
)
def test_preproc_source_folders_maps_every_input_source(source, folder):
    from bfs2.utils.folder_naming import PREPROC_SOURCE_FOLDERS

    assert PREPROC_SOURCE_FOLDERS[source] == folder


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "main"),
    [
        ("BROffsetCorrected_Crop_features.parquet", True),
        ("features.csv", True),
        ("Raw_features_20260924_101500.csv", True),
        ("cp_features.csv", False),
        ("Raw_features_structure_megaseg_C1.csv", False),
        ("Raw_features_nellie_organelles.csv", False),
        ("Raw_features_nuclei.csv", False),
        ("Raw_features_S0.csv", False),
    ],
)
def test_is_main_features_table_excludes_the_tables_written_beside_it(name, main):
    """A newest-file fallback must not pick a structure/Nellie/compartment table written after the main one."""
    from bfs2.utils.folder_naming import is_main_features_table

    assert is_main_features_table(name) is main


@pytest.mark.unit
def test_prefer_main_features_tables_falls_back_to_any_file():
    from pathlib import Path

    from bfs2.utils.folder_naming import prefer_main_features_tables

    tables = [Path("X_features.csv"), Path("X_features_structure_megaseg_C1.csv")]
    assert prefer_main_features_tables(tables) == [Path("X_features.csv")]
    assert prefer_main_features_tables([Path("f.parquet")]) == [Path("f.parquet")], "a renamed table still works"
