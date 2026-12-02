"""``bfs segment --input_path <preprocessed folder> --params_csv`` segments the folder it is given (#906).

The ``--input_path`` + ``--params_csv`` escape hatch hands a directory to the batch pipeline,
which derived the scene stem from the DIRECTORY's name. The stage folder
(``BROffsetCorrected_AttenuationCorrected_Denoised_Crop``) was found, but no
``BROffsetCorrected_..._Crop_S*`` subfolder exists inside it; the scene folders are named after
the source file. Every such run failed with "Expected a preprocessed folder matching
'<the folder that exists>'". The existing escape-hatch test mocked out the run, so it never
reached the resolver. These tests go through the console, as ``bfs`` does.
"""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import patch

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS

STAGE = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
SOURCE = "Black Ref + Attenuation + Denoised"


def _stage_with(project: Path, *scenes: str, stage: str = STAGE) -> Path:
    stage_dir = project / "preprocessed" / stage
    for scene in scenes:
        (stage_dir / scene).mkdir(parents=True)
        (stage_dir / scene / f"{scene}_C0_T0001.tif").touch()
    return stage_dir


def _params(**overrides: str) -> dict[str, str]:
    params = {str(row["Parameter"]): str(row["Value"]) for row in DEFAULT_PARAMS}
    params.update(
        {
            "seg_nuclei_input_source": SOURCE,
            "crop_enabled": "true",
            "nuclei_channel_index": "0",
            "anisotropy_ratio": "3.125",
            "seg_anisotropy_override": "true",
            "seg_anisotropy_override_value": "3.125",
            "seg_gpu_auto_tune": "false",
        }
    )
    params.update(overrides)
    return params


def _segment(input_path: Path, project: Path, params: dict[str, str], monkeypatch) -> list[Path]:
    """Run `bfs segment --input_path ... --params_csv ...` through the console; return what it segmented."""
    from bfs2.cli_parity import CSVParityBFS2CLI

    csv = project / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True, exist_ok=True)
    csv.write_text("Parameter,Value,Stage,Description\n", encoding="utf-8")
    monkeypatch.setattr("bfs2.cli_parity.load_params_csv", lambda _p: dict(params))
    with patch("bfs2.cli.run_segmentation") as run:
        CSVParityBFS2CLI().segment(input_path=str(input_path), params_csv=str(csv), output_dir=str(project), gpu=False)
    return [call.args[0].input_path for call in run.call_args_list]


@pytest.mark.unit
def test_the_stage_folder_as_input_path_segments_its_scene(tmp_path, monkeypatch):
    project = tmp_path / "project"
    stage_dir = _stage_with(project, "plate_25_5_S8")

    assert _segment(stage_dir, project, _params(), monkeypatch) == [stage_dir / "plate_25_5_S8"]


@pytest.mark.unit
def test_a_scene_folder_as_input_path_segments_that_scene(tmp_path, monkeypatch):
    project = tmp_path / "project"
    stage_dir = _stage_with(project, "plate_25_5_S7", "plate_25_5_S8")

    assert _segment(stage_dir / "plate_25_5_S8", project, _params(), monkeypatch) == [stage_dir / "plate_25_5_S8"]


@pytest.mark.unit
def test_an_uncropped_stage_folder_resolves_too(tmp_path, monkeypatch):
    """With cropping off in Load Data the stage folder has no _Crop suffix; the stem bug was the same."""
    project = tmp_path / "project"
    stage_dir = _stage_with(project, "plate_25_5_S8", stage=STAGE.removesuffix("_Crop"))

    got = _segment(stage_dir, project, _params(crop_enabled="false"), monkeypatch)
    assert got == [stage_dir / "plate_25_5_S8"]


@pytest.mark.unit
def test_a_stage_folder_with_several_scenes_refuses_instead_of_segmenting_the_first(tmp_path, monkeypatch):
    project = tmp_path / "project"
    stage_dir = _stage_with(project, "plate_25_5_S7", "plate_25_5_S8")

    with pytest.raises(ValueError, match=r"holds 2 scene folders \(plate_25_5_S7, plate_25_5_S8\)"):
        _segment(stage_dir, project, _params(), monkeypatch)


@pytest.mark.unit
def test_the_scene_param_narrows_a_stage_folder_input(tmp_path, monkeypatch):
    project = tmp_path / "project"
    stage_dir = _stage_with(project, "plate_25_5_S7", "plate_25_5_S8")

    assert _segment(stage_dir, project, _params(scene="8"), monkeypatch) == [stage_dir / "plate_25_5_S8"]


@pytest.mark.unit
def test_a_matched_folder_with_no_resolvable_scene_says_so(tmp_path, monkeypatch):
    """The old message claimed a folder that was present was missing."""
    project = tmp_path / "project"
    stage_dir = _stage_with(project, "plate_25_5_S8")

    with pytest.raises(FileNotFoundError) as excinfo:
        _segment(tmp_path / "elsewhere.czi", project, _params(), monkeypatch)
    message = str(excinfo.value)
    assert f"Found {stage_dir}" in message
    assert "looked for 'elsewhere_S*'" in message
    assert "Expected a preprocessed folder matching" not in message


@pytest.mark.unit
def test_an_explicit_scene_selecting_several_folders_refuses(tmp_path, monkeypatch):
    """scene="7,8" took the first folder and reported success without the second (review on #907)."""
    project = tmp_path / "project"
    stage_dir = _stage_with(project, "plate_25_5_S7", "plate_25_5_S8")

    with pytest.raises(ValueError, match=r"'scene' selects 2 scene folders"):
        _segment(stage_dir, project, _params(scene="7,8"), monkeypatch)


@pytest.mark.unit
def test_an_explicit_multi_scene_selection_refuses_on_the_source_stem_path_too(tmp_path, monkeypatch):
    """`bfs batch` resolves by the source file's stem; the same silent drop happened there."""
    project = tmp_path / "project"
    _stage_with(project, "plate_S0", "plate_S1")

    with pytest.raises(ValueError, match=r"'scene' selects 2 scene folders for plate"):
        _segment(tmp_path / "plate.czi", project, _params(scene="0,1"), monkeypatch)


@pytest.mark.unit
def test_scene_all_on_the_source_stem_path_keeps_its_first_match_warning(tmp_path, monkeypatch, capsys):
    """'all' parses to no selection, so it keeps the existing warn-and-take-first behaviour."""
    project = tmp_path / "project"
    stage_dir = _stage_with(project, "plate_S0", "plate_S1")

    assert _segment(tmp_path / "plate.czi", project, _params(scene="all"), monkeypatch) == [stage_dir / "plate_S0"]
    assert "multiple scene directories matched for plate" in capsys.readouterr().out


@pytest.mark.unit
def test_a_stage_folder_input_is_not_narrowed_by_a_scene_that_matches_its_own_name(tmp_path, monkeypatch):
    """`preprocessed/Raw` holding `Raw_S0` and `sample_S1`: the stem lookup alone would pick `Raw_S0`
    and segment one of two scenes, so the path decides first (review on #907)."""
    project = tmp_path / "project"
    stage_dir = _stage_with(project, "Raw_S0", "sample_S1", stage="Raw")

    with pytest.raises(ValueError, match=r"holds 2 scene folders \(Raw_S0, sample_S1\)"):
        _segment(stage_dir, project, _params(seg_nuclei_input_source="Raw (no preprocessing)"), monkeypatch)


@pytest.mark.unit
@pytest.mark.parametrize("crop_enabled", ["false", "true"])
def test_a_named_selection_with_no_match_does_not_fall_back_to_the_other_crop_variant(
    tmp_path, monkeypatch, crop_enabled
):
    """`--input_path Raw`, scene=1: `Raw` has only S0, so nothing the path names matches. `Raw_Crop/Raw_S1`
    matches by stem. Crop off: the loop went on to `Raw_Crop` after `Raw` came up empty. Crop on: it tried
    `Raw_Crop` FIRST and its stem match won before `Raw` was looked at. Both segmented a scene the
    path never named (reviews on #907)."""
    project = tmp_path / "project"
    stage_dir = _stage_with(project, "sample_S0", stage="Raw")
    _stage_with(project, "Raw_S1", stage="Raw_Crop")
    params = _params(seg_nuclei_input_source="Raw (no preprocessing)", crop_enabled=crop_enabled, scene="1")

    # re.escape: a Windows path's backslashes are regex escapes.
    with pytest.raises(
        FileNotFoundError,
        match=re.escape(f"points into {stage_dir}, but no scene folder there holds TIFFs for scene=1"),
    ):
        _segment(stage_dir, project, params, monkeypatch)


@pytest.mark.unit
def test_a_named_fallback_variant_is_segmented_over_a_stem_match_in_the_preferred_one(tmp_path, monkeypatch):
    """Crop on prefers `Raw_Crop`, whose `Raw_S1` matches the path's stem ("Raw"), but `--input_path Raw`
    names the uncropped folder, so its own scene is what runs."""
    project = tmp_path / "project"
    stage_dir = _stage_with(project, "sample_S1", stage="Raw")
    _stage_with(project, "Raw_S1", stage="Raw_Crop")
    params = _params(seg_nuclei_input_source="Raw (no preprocessing)", crop_enabled="true")

    assert _segment(stage_dir, project, params, monkeypatch) == [stage_dir / "sample_S1"]


@pytest.mark.unit
def test_a_named_folder_with_no_tiffs_refuses_instead_of_falling_back(tmp_path, monkeypatch):
    project = tmp_path / "project"
    stage_dir = _stage_with(project, "plate_S8")
    (stage_dir / "LoadData").mkdir()

    with pytest.raises(FileNotFoundError, match=r"but no scene folder there holds TIFFs\. "):
        _segment(stage_dir / "LoadData", project, _params(), monkeypatch)


def _flat_raw_with_a_crop_decoy(project: Path, decoy_scene: int) -> Path:
    """`Raw` holds plate_S8's TIFFs directly (flat); `Raw_Crop/Raw_S<n>` is what a stem lookup on "Raw" finds."""
    raw = project / "preprocessed" / "Raw"
    raw.mkdir(parents=True)
    (raw / "plate_S8_C0_T0001.tif").touch()
    _stage_with(project, f"Raw_S{decoy_scene}", stage="Raw_Crop")
    return raw


@pytest.mark.unit
def test_a_named_flat_stage_folder_wins_over_a_stem_match_in_the_preferred_crop_variant(tmp_path, monkeypatch):
    """Crop on prefers `Raw_Crop`. A flat folder has no scene subfolders, so "named" used to be read as "not
    named", and `Raw_Crop/Raw_S8` won over the `Raw` folder the path names (review on #907)."""
    project = tmp_path / "project"
    raw = _flat_raw_with_a_crop_decoy(project, decoy_scene=8)
    params = _params(seg_nuclei_input_source="Raw (no preprocessing)", crop_enabled="true", scene="8")

    assert _segment(raw, project, params, monkeypatch) == [raw]


@pytest.mark.unit
def test_a_named_flat_stage_folder_with_no_matching_scene_refuses(tmp_path, monkeypatch):
    project = tmp_path / "project"
    raw = _flat_raw_with_a_crop_decoy(project, decoy_scene=9)
    params = _params(seg_nuclei_input_source="Raw (no preprocessing)", crop_enabled="true", scene="9")

    with pytest.raises(
        FileNotFoundError, match=re.escape(f"points into {raw}, but no scene folder there holds TIFFs for scene=9")
    ):
        _segment(raw, project, params, monkeypatch)


@pytest.mark.unit
def test_a_flat_stage_folder_input_still_segments_the_folder(tmp_path, monkeypatch):
    """TIFFs held directly in the stage folder (the TIFF-folder + crop layout) take the existing flat path."""
    project = tmp_path / "project"
    stage_dir = project / "preprocessed" / STAGE
    stage_dir.mkdir(parents=True)
    (stage_dir / "plate_S8_C0_T0001.tif").touch()

    assert _segment(stage_dir, project, _params(), monkeypatch) == [stage_dir]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("relative", "expected"),
    [
        (STAGE, ["plate_S8"]),  # the stage folder: its scene subfolders
        (f"{STAGE}/plate_S8", ["plate_S8"]),  # one scene folder inside it
        (f"{STAGE}/LoadData", []),  # a folder in the stage that holds no TIFFs: named, but empty
        ("OtherStage", None),  # a sibling stage: not this folder's input, the stem lookup decides
        (f"{STAGE}/plate_S8/deeper", None),  # below a scene: not this folder's input
    ],
)
def test_scene_dirs_named_by_input_only_reads_paths_into_the_stage_folder(tmp_path, relative, expected):
    from bfs2.cli import BFS2CLI

    stage_dir = _stage_with(tmp_path, "plate_S8")
    (stage_dir / "LoadData").mkdir()  # a non-scene subfolder is never a scene
    (stage_dir / "plate_S8" / "deeper").mkdir()
    (tmp_path / "preprocessed" / "OtherStage").mkdir()

    got = BFS2CLI._scene_dirs_named_by_input(tmp_path / "preprocessed" / relative, stage_dir, scene_value=None)
    assert (None if got is None else [d.name for d in got]) == expected
