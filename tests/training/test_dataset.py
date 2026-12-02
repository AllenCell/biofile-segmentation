"""Unit tests for training source-pair collection."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

from bfs2.training.dataset import collect_pairs, load_pair_volumes, load_volume


def _write_volume(path, shape=(5, 8, 8), value=1):
    arr = np.full(shape, value, dtype=np.uint16)
    tifffile.imwrite(str(path), arr)
    return arr


def _write_params_csv(project_root, rows):
    configs = project_root / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    lines = ["Parameter,Value,Stage,Description"]
    for k, v in rows.items():
        lines.append(f"{k},{v},io,")
    (configs / "processing_parameters.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.unit
def test_collect_pairs_nuclei_matches_image_and_mask(tmp_path):
    """Test that nuclei pairs match image to mask by stem."""
    _write_volume(tmp_path / "sample_a.tif")
    _write_volume(tmp_path / "sample_a_masks.tif")

    pairs = collect_pairs([tmp_path], compartment="nuclei")

    assert len(pairs) == 1
    assert pairs[0].stem == "sample_a"
    assert pairs[0].image_paths == [tmp_path / "sample_a.tif"]
    assert pairs[0].mask_path == tmp_path / "sample_a_masks.tif"


@pytest.mark.unit
def test_collect_pairs_skips_mask_without_image(tmp_path):
    """Test that masks lacking a matching image are skipped."""
    _write_volume(tmp_path / "orphan_masks.tif")

    pairs = collect_pairs([tmp_path], compartment="nuclei")

    assert pairs == []


@pytest.mark.unit
def test_collect_pairs_pools_multiple_dirs(tmp_path):
    """Test that pairs are pooled across multiple dataset directories."""
    d1 = tmp_path / "proj1"
    d2 = tmp_path / "proj2"
    d1.mkdir()
    d2.mkdir()
    for d, name in ((d1, "a"), (d2, "b")):
        _write_volume(d / f"{name}.tif")
        _write_volume(d / f"{name}_masks.tif")

    pairs = collect_pairs([d1, d2], compartment="nuclei")

    assert {p.stem for p in pairs} == {"a", "b"}


@pytest.mark.unit
def test_collect_pairs_cell_requires_both_channels(tmp_path):
    """Test that cell compartment needs both nuclei and cell images."""
    _write_volume(tmp_path / "c1_nuclei.tif")
    _write_volume(tmp_path / "c1_masks.tif")
    # cell channel missing -> skipped
    pairs = collect_pairs([tmp_path], compartment="cell")
    assert pairs == []

    _write_volume(tmp_path / "c1_cell.tif")
    pairs = collect_pairs([tmp_path], compartment="cell")
    assert len(pairs) == 1
    assert len(pairs[0].image_paths) == 2


@pytest.mark.unit
def test_collect_pairs_empty_dirs_raises(tmp_path):
    """Test that an empty dataset_dirs list raises a clear error."""
    with pytest.raises(ValueError, match="dataset_dirs is empty"):
        collect_pairs([], compartment="nuclei")


@pytest.mark.unit
def test_collect_pairs_invalid_compartment_raises(tmp_path):
    """Test that an unknown compartment raises."""
    with pytest.raises(ValueError, match="compartment must be"):
        collect_pairs([tmp_path], compartment="bogus")


@pytest.mark.unit
def test_load_volume_rejects_non_3d(tmp_path):
    """Test that a 2D volume is rejected with a descriptive error."""
    tifffile.imwrite(str(tmp_path / "flat.tif"), np.zeros((8, 8), dtype=np.uint16))
    with pytest.raises(ValueError, match="Expected a 3D volume"):
        load_volume(tmp_path / "flat.tif")


@pytest.mark.unit
def test_load_pair_volumes_cell_composites_two_channels(tmp_path):
    """Test that cell compartment loads a (Z, 2, Y, X) composite."""
    _write_volume(tmp_path / "x_nuclei.tif", value=2)
    _write_volume(tmp_path / "x_cell.tif", value=3)
    _write_volume(tmp_path / "x_masks.tif", value=1)

    pairs = collect_pairs([tmp_path], compartment="cell")
    image, mask = load_pair_volumes(pairs[0], compartment="cell")

    assert image.shape == (5, 2, 8, 8)
    assert mask.shape == (5, 8, 8)


@pytest.mark.unit
def test_collect_pairs_explicit_channel_filters_by_token(tmp_path):
    """Test that an explicit channel keeps only that channel's _C<n>_ pairs."""
    for ch in (0, 1):
        _write_volume(tmp_path / f"img_S0_C{ch}_T0001.tif")
        _write_volume(tmp_path / f"img_S0_C{ch}_T0001_masks.tif")

    pairs = collect_pairs([tmp_path], compartment="nuclei", channel=1)

    assert len(pairs) == 1
    assert pairs[0].stem == "img_S0_C1_T0001"
    assert pairs[0].mask_path == tmp_path / "img_S0_C1_T0001_masks.tif"


@pytest.mark.unit
def test_collect_pairs_explicit_channel_one_not_matched_by_ten(tmp_path):
    """Test that channel=1 does not pick up _C10_ files."""
    _write_volume(tmp_path / "img_C1_masks.tif")
    _write_volume(tmp_path / "img_C1.tif")
    _write_volume(tmp_path / "img_C10_masks.tif")
    _write_volume(tmp_path / "img_C10.tif")

    pairs = collect_pairs([tmp_path], compartment="nuclei", channel=1)

    assert {p.stem for p in pairs} == {"img_C1"}


@pytest.mark.unit
def test_collect_pairs_auto_detects_channel_from_project(tmp_path):
    """Test that the nuclei channel is auto-detected from processing_parameters.csv."""
    _write_params_csv(tmp_path, {"nuclei_channel_index": "1"})
    data = tmp_path / "segmented" / "run"
    data.mkdir(parents=True)
    for ch in (0, 1):
        _write_volume(data / f"img_C{ch}_T0001.tif")
        _write_volume(data / f"img_C{ch}_T0001_masks.tif")

    pairs = collect_pairs([data], compartment="nuclei")  # channel=None -> auto

    assert {p.stem for p in pairs} == {"img_C1_T0001"}


@pytest.mark.unit
def test_collect_pairs_untokenized_folder_inside_project_is_unfiltered(tmp_path):
    """Staged crops inside a project carry no _C<n>_ token, so the project's channel must not drop them."""
    _write_params_csv(tmp_path, {"nuclei_channel_index": "0"})
    data = tmp_path / "finetune" / "train_v1"
    data.mkdir(parents=True)
    _write_volume(data / "crop_T0007.tif")
    _write_volume(data / "crop_T0007_masks.tif")

    pairs = collect_pairs([data], compartment="nuclei")

    assert {p.stem for p in pairs} == {"crop_T0007"}


@pytest.mark.unit
def test_collect_pairs_no_channel_no_project_is_unfiltered(tmp_path):
    """Test that without an explicit channel or project, all pairs are kept (regression)."""
    for ch in (0, 1):
        _write_volume(tmp_path / f"img_C{ch}.tif")
        _write_volume(tmp_path / f"img_C{ch}_masks.tif")

    pairs = collect_pairs([tmp_path], compartment="nuclei")

    assert {p.stem for p in pairs} == {"img_C0", "img_C1"}


@pytest.mark.unit
def test_collect_pairs_explicit_channel_no_match_warns_and_empty(tmp_path, monkeypatch):
    """Test that an explicit channel matching no files warns and returns empty."""
    import bfs2.training.dataset as dataset_mod

    _write_volume(tmp_path / "img_C0.tif")
    _write_volume(tmp_path / "img_C0_masks.tif")

    warnings: list[str] = []
    monkeypatch.setattr(
        dataset_mod.logger,
        "warning",
        lambda msg, *args, **kwargs: warnings.append(msg % args if args else msg),
    )

    pairs = collect_pairs([tmp_path], compartment="nuclei", channel=2)

    assert pairs == []
    assert any("matched none" in w for w in warnings)


@pytest.mark.unit
def test_collect_pairs_auto_pairs_cp_masks(tmp_path):
    """Cellpose '<image>_cp_masks.tif' masks pair with '<image>.tif' under default suffix."""
    # App-style names: image without _cp, mask with _cp_masks.
    _write_volume(tmp_path / "exp_C1_T0001.tif")
    _write_volume(tmp_path / "exp_C1_T0001_cp_masks.tif")

    pairs = collect_pairs([tmp_path], compartment="nuclei")  # default mask_suffix=_masks.tif

    assert len(pairs) == 1
    # Stem keeps the _cp (it only names output slices); the image strips it.
    assert pairs[0].image_paths == [tmp_path / "exp_C1_T0001.tif"]
    assert pairs[0].mask_path == tmp_path / "exp_C1_T0001_cp_masks.tif"


@pytest.mark.unit
def test_collect_pairs_cp_fallback_not_used_when_direct_exists(tmp_path):
    """The direct '<stem>.tif' image wins over the _cp-stripped fallback."""
    _write_volume(tmp_path / "exp_cp_masks.tif")
    _write_volume(tmp_path / "exp_cp.tif", value=7)  # direct match for stem 'exp_cp'
    _write_volume(tmp_path / "exp.tif", value=9)  # _cp-stripped fallback

    pairs = collect_pairs([tmp_path], compartment="nuclei")

    assert pairs[0].image_paths == [tmp_path / "exp_cp.tif"]


@pytest.mark.unit
def test_resolve_image_path_cp_fallback(tmp_path):
    """resolve_image_path returns the _cp-stripped image when the direct one is absent."""
    from bfs2.training.dataset import resolve_image_path

    (tmp_path / "a.tif").write_bytes(b"")
    assert resolve_image_path(tmp_path, "a_cp", ".tif") == tmp_path / "a.tif"
    assert resolve_image_path(tmp_path, "missing", ".tif") is None


@pytest.mark.unit
def test_training_request_rejects_negative_channel(tmp_path):
    """An explicit negative channel fails fast with a clear error."""
    from bfs2.types.requests import TrainingRequest

    with pytest.raises(ValueError, match="channel must be >= 0"):
        TrainingRequest(channel=-1, output_dir=str(tmp_path))

    # None and non-negative are accepted.
    assert TrainingRequest(channel=None, output_dir=str(tmp_path)).channel is None
    assert TrainingRequest(channel=0, output_dir=str(tmp_path)).channel == 0


@pytest.mark.unit
def test_collect_pairs_separate_masks_dir_mirrors_scene_subpath(tmp_path):
    """masks_dir pairs images (preprocessed tree) with GT masks (segmented tree) by subpath."""
    import numpy as np
    import tifffile

    from bfs2.training.dataset import collect_pairs

    vol = np.zeros((3, 8, 8), dtype=np.uint16)
    # BFS layout: images under preprocessed/<variant>/<scene>/, masks under segmented/<v>_3d_flows/<scene>/
    for root in ("preprocessed/Raw_Crop", "preprocessed/Denoised_Crop"):
        for scene in ("proj_S0", "proj_S1"):
            d = tmp_path / root / scene
            d.mkdir(parents=True)
            tifffile.imwrite(str(d / f"{scene}_C1_T0001.tif"), vol)
    seg = tmp_path / "segmented" / "Denoised_Crop_3d_flows"
    for scene in ("proj_S0", "proj_S1"):
        d = seg / scene
        d.mkdir(parents=True)
        m = vol.copy()
        m[0, :2, :2] = 1
        tifffile.imwrite(str(d / f"{scene}_C1_T0001_cp_masks.tif"), m)

    for variant in ("Raw_Crop", "Denoised_Crop"):
        pairs = collect_pairs(
            dataset_dirs=[tmp_path / "preprocessed" / variant],
            masks_dir=seg,
            compartment="nuclei",
            mask_suffix="_cp_masks.tif",
            channel=1,
            recursive=True,
        )
        assert len(pairs) == 2
        for p in pairs:
            # image comes from the image variant, mask from the segmented tree, same scene+stem
            assert variant in str(p.image_paths[0]) and "segmented" in str(p.mask_path)
            assert p.image_paths[0].exists() and p.mask_path.exists()
            assert p.image_paths[0].parent.name == p.mask_path.parent.name  # same scene subfolder
