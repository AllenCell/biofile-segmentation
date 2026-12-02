"""The viewer must open a flat single-scene stage folder, not only a nested one.

A segment or track run over an externally stitched series writes its masks
directly into the stage folder (``segmented/<stage>/*_cp_masks.tif``), because
the preprocessed input is one scene. ``discover_positions`` only ever listed
SUBDIRECTORIES, so every such run returned zero positions and the napari
launcher exited 1 -- the window opened and closed with no usable message.
"""

from pathlib import Path

import pytest

from bfs2.utils.folder_naming import scenes_in_filenames, sole_scene_from_filenames
from bfs2.visualization.napari_viewer import (
    dir_holds_masks,
    discover_channels,
    discover_positions,
    resolve_position_mask_dir,
    resolve_position_raw_dir,
    source_folder_label,
)

SCENE = "stitched_with_metadata_S0"


@pytest.mark.unit
def test_source_folder_label_is_the_processing_chain_folder(tmp_path):
    stage = tmp_path / "tracked" / "FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop"
    assert source_folder_label(stage, SCENE) == "FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop"


@pytest.mark.unit
def test_source_folder_label_uses_the_parent_when_the_folder_is_the_scene(tmp_path):
    assert source_folder_label(tmp_path / "segmented" / SCENE, SCENE) == "segmented"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("is_tracked", "folder", "expected"),
    [
        (True, "Denoised_Crop", f"{SCENE}_C1 Denoised_Crop tracked"),
        (False, "segmented", f"{SCENE}_C1 segmented masks"),
        (False, "", f"{SCENE}_C1 masks"),
        # ZarrOut/tracked: the folder only repeats the suffix.
        (True, "tracked", f"{SCENE}_C1 tracked"),
        # Consumers detect the tracked layer by "tracked" in the name.
        (False, "untracked", f"{SCENE}_C1 masks"),
    ],
)
def test_labels_layer_name_carries_its_source_folder(is_tracked, folder, expected):
    from types import SimpleNamespace

    import numpy as np

    from bfs2.visualization.napari_viewer import add_labels_layer

    class _Viewer:
        def add_labels(self, data, *, name, **kwargs):
            return SimpleNamespace(name=name, get_value=lambda *a, **k: None)

    layer = add_labels_layer(
        _Viewer(), np.zeros((1, 2, 2, 2)), f"{SCENE}_C1", (1.0, 1.0, 1.0), is_tracked=is_tracked, layer_folder=folder
    )

    assert layer.name == expected


def _write(directory: Path, *names: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_bytes(b"")


@pytest.mark.unit
def test_discover_positions_returns_the_scene_for_a_flat_mask_folder(tmp_path):
    stage = tmp_path / "segmented" / "Denoised_Crop"
    _write(stage, f"{SCENE}_C1_T0100_cp_masks.tif", f"{SCENE}_C1_T0101_cp_masks.tif")

    assert discover_positions(str(stage)) == [SCENE]


@pytest.mark.unit
def test_discover_positions_falls_back_to_the_folder_name_without_a_scene_token(tmp_path):
    # The denoise stage renames the stem to its input folder, so the filenames
    # carry no _S<idx> token and there is no scene to read out of them.
    stage = tmp_path / "tracked" / "AttenuationCorrected_Crop"
    _write(stage, "AttenuationCorrected_Crop_C1_T0100_tracked.tif")

    assert discover_positions(str(stage)) == ["AttenuationCorrected_Crop"]


@pytest.mark.unit
def test_flat_masks_outrank_a_by_product_subdirectory(tmp_path):
    # roi_viz/ is an overlay by-product, not a scene. A stray .tif in it must not
    # become THE position while the 200 real masks beside it go unlisted.
    stage = tmp_path / "segmented" / "Denoised_Crop"
    _write(stage, f"{SCENE}_C1_T0100_cp_masks.tif")
    _write(stage / "roi_viz", "overlay_T0100.tif")

    positions = discover_positions(str(stage))

    assert positions[0] == SCENE
    assert resolve_position_mask_dir(str(stage), positions[0]) == str(stage)


@pytest.mark.unit
def test_nested_layout_is_unchanged(tmp_path):
    stage = tmp_path / "tracked" / "Denoised_Crop"
    _write(stage / SCENE, f"{SCENE}_C1_T0100_tracked.tif")

    assert discover_positions(str(stage)) == [SCENE]
    assert resolve_position_mask_dir(str(stage), SCENE) == str(stage / SCENE)


@pytest.mark.unit
def test_a_missing_mask_dir_returns_no_positions_instead_of_raising(tmp_path):
    # It used to raise FileNotFoundError out of the generated launcher script, so
    # napari died on a traceback instead of the caller's actionable message.
    assert discover_positions(str(tmp_path / "does_not_exist")) == []


@pytest.mark.unit
def test_dir_holds_masks_is_false_for_a_nested_only_folder(tmp_path):
    stage = tmp_path / "segmented" / "Denoised_Crop"
    _write(stage / SCENE, f"{SCENE}_C1_T0100_cp_masks.tif")

    assert not dir_holds_masks(str(stage))
    assert dir_holds_masks(str(stage / SCENE))


@pytest.mark.unit
def test_resolve_position_raw_dir_uses_the_sole_scene_subdirectory(tmp_path):
    # The mask folder's position name comes from its own filenames, which a stage
    # rename leaves different from the raw scene folder -- without this the masks
    # loaded and the image silently did not.
    raw = tmp_path / "preprocessed" / "Denoised_Crop"
    _write(raw / SCENE, f"{SCENE}_C1_T0100.tif")

    assert resolve_position_raw_dir(str(raw), "AttenuationCorrected_Crop", allow_sole_scene=True) == str(raw / SCENE)


@pytest.mark.unit
def test_resolve_position_raw_dir_sole_scene_fallback_is_off_by_default(tmp_path):
    # Only a flat-mask position may borrow the sole scene; any other name must
    # match its own folder rather than silently load an unrelated scene.
    raw = tmp_path / "preprocessed" / "Denoised_Crop"
    _write(raw / SCENE, f"{SCENE}_C1_T0100.tif")

    assert resolve_position_raw_dir(str(raw), "unrelated_position") is None


@pytest.mark.unit
def test_discover_channels_uses_sole_scene_only_for_a_flat_mask_position(tmp_path):
    raw = tmp_path / "preprocessed" / "Denoised_Crop"
    _write(raw / SCENE, f"{SCENE}_C1_T0100.tif")
    flat_masks = tmp_path / "segmented" / "flat"
    _write(flat_masks, "AttenuationCorrected_Crop_C1_T0100_cp_masks.tif")
    nested_masks = tmp_path / "segmented" / "nested"
    _write(nested_masks / "other_S1", "other_S1_C1_T0100_cp_masks.tif")

    assert discover_channels(str(raw), str(flat_masks), "AttenuationCorrected_Crop")[0] == [1]
    assert discover_channels(str(raw), str(nested_masks), "other_S1")[0] == []


@pytest.mark.unit
def test_resolve_position_raw_dir_prefers_an_exact_position_subdirectory(tmp_path):
    raw = tmp_path / "preprocessed" / "Denoised_Crop"
    _write(raw / SCENE, f"{SCENE}_C1_T0100.tif")
    _write(raw / "other_S1", "other_S1_C1_T0100.tif")

    assert resolve_position_raw_dir(str(raw), SCENE) == str(raw / SCENE)


@pytest.mark.unit
def test_resolve_position_raw_dir_refuses_to_guess_between_two_scenes(tmp_path):
    raw = tmp_path / "preprocessed" / "Denoised_Crop"
    _write(raw / SCENE, f"{SCENE}_C1_T0100.tif")
    _write(raw / "other_S1", "other_S1_C1_T0100.tif")

    assert resolve_position_raw_dir(str(raw), "unmatched_name", allow_sole_scene=True) is None


@pytest.mark.unit
def test_resolve_position_raw_dir_returns_none_for_a_genuinely_flat_raw_folder(tmp_path):
    raw = tmp_path / "preprocessed" / "Denoised_Crop"
    _write(raw, f"{SCENE}_C1_T0100.tif")

    assert resolve_position_raw_dir(str(raw), SCENE, allow_sole_scene=True) is None


@pytest.mark.unit
def test_sole_scene_from_filenames_refuses_a_mixed_folder(tmp_path):
    mixed = tmp_path / "mixed"
    _write(mixed, f"{SCENE}_C1_T0100_cp_masks.tif", "other_S1_C1_T0100_cp_masks.tif")

    assert sole_scene_from_filenames(mixed) is None
    assert scenes_in_filenames(mixed) == {SCENE, "other_S1"}


@pytest.mark.unit
def test_discover_positions_rejects_a_flat_folder_mixing_scenes(tmp_path):
    # The loader globs the whole flat folder by channel, not by scene, so a
    # synthetic position here would stack both scenes' timepoints into one series.
    mixed = tmp_path / "mixed"
    _write(mixed, f"{SCENE}_C1_T0100_cp_masks.tif", "other_S1_C1_T0100_cp_masks.tif")

    assert discover_positions(str(mixed)) == []


@pytest.mark.unit
def test_a_stray_tif_does_not_make_a_nested_folder_flat(tmp_path):
    """Only mask suffixes mark a flat folder; a QC export beside the scene folders must not."""
    stage = tmp_path / "tracked" / "Denoised_Crop"
    _write(stage / SCENE, f"{SCENE}_C1_T0100_tracked.tif")
    _write(stage, "lineage_overview.tif")

    assert not dir_holds_masks(str(stage))
    assert discover_positions(str(stage)) == [SCENE]
