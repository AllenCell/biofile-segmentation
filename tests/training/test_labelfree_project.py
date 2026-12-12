"""Unit tests for label-free project-folder channel autodiscovery."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

from bfs2.training.labelfree_project import (
    _resolve_existing_model,
    _wslify,
    cellpose_eval_kwargs,
    discover_pairs,
    discover_project_pairs,
    discover_seg_eval_config,
    read_training_csv,
    select_input_folder,
    select_target_folder,
)


def _make_project(root, *, n_scenes=3, channels=(0, 1, 3), corrected_channels=(0, 1)):
    """Build a minimal BFS project: param CSV + Raw_Crop + a corrected FL folder."""
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "configs" / "processing_parameters.csv").write_text(
        "Parameter,Value,Stage,Description\n"
        "nuclei_channel_index,1,io,Nuclei channel\n"
        "cyto_channel_index,0,io,Cyto channel\n"
        "bf_channel_index,3,io,Brightfield channel\n"
        "channel_count,4,io,Channels\n"
    )
    stem = "exp"
    raw = root / "preprocessed" / "Raw_Crop"
    deep = root / "preprocessed" / "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
    for s in range(n_scenes):
        sd_raw = raw / f"{stem}_S{s}"
        sd_raw.mkdir(parents=True, exist_ok=True)
        for c in channels:
            tifffile.imwrite(str(sd_raw / f"{stem}_S{s}_C{c}_T0001.tif"), np.ones((4, 8, 8), np.uint16))
        sd_deep = deep / f"{stem}_S{s}"
        sd_deep.mkdir(parents=True, exist_ok=True)
        for c in corrected_channels:
            tifffile.imwrite(str(sd_deep / f"{stem}_S{s}_C{c}_T0001.tif"), np.ones((4, 8, 8), np.uint16) * 2)
    return root


@pytest.mark.unit
def test_discover_project_pairs_nuclei_raw(tmp_path):
    """Nuclei/raw pairs input C3 (brightfield) with target C1 from the raw folder."""
    proj = _make_project(tmp_path / "proj")
    pairs = discover_project_pairs(proj, compartment="nuclei", fl_source="raw")
    assert len(pairs) == 3
    assert all("_C3_" in p.input_path.name for p in pairs)
    assert all("_C1_" in p.target_path.name for p in pairs)
    assert all("Raw_Crop" in str(p.target_path) for p in pairs)


@pytest.mark.unit
def test_discover_project_pairs_cell_preprocessed(tmp_path):
    """Cell/preprocessed pairs target C0 from the deepest-correction folder."""
    proj = _make_project(tmp_path / "proj")
    pairs = discover_project_pairs(proj, compartment="cell", fl_source="preprocessed")
    assert len(pairs) == 3
    assert all("_C0_" in p.target_path.name for p in pairs)
    assert all("Denoised" in str(p.target_path) for p in pairs)


@pytest.mark.unit
def test_select_folders_raw_vs_preprocessed(tmp_path):
    """Input is the raw folder; preprocessed target resolves to the deepest correction."""
    proj = _make_project(tmp_path / "proj")
    assert select_input_folder(proj).name == "Raw_Crop"
    assert select_target_folder(proj, "raw").name == "Raw_Crop"
    assert select_target_folder(proj, "preprocessed").name == "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"


@pytest.mark.unit
def test_a_project_that_has_run_label_free_still_pairs_brightfield_with_fluorescence(tmp_path):
    """The label-free stage's output folder sorts before Raw_Crop and carries no correction: it is not the input."""
    proj = _make_project(tmp_path / "proj")
    for name in ("LabelFree_Crop", "LabelFree"):
        scene = proj / "preprocessed" / name / "exp_S0"
        scene.mkdir(parents=True)
        tifffile.imwrite(str(scene / "exp_S0_C4_T0001.tif"), np.ones((4, 8, 8), np.uint16))
    assert select_input_folder(proj).name == "Raw_Crop"
    assert select_target_folder(proj, "raw").name == "Raw_Crop"
    pairs = discover_project_pairs(proj, compartment="nuclei", fl_source="preprocessed")
    assert len(pairs) == 3 and all(p.input_path.parent.parent.name == "Raw_Crop" for p in pairs)


@pytest.mark.unit
def test_select_target_folder_explicit_missing_raises(tmp_path):
    """An explicit fl_source folder that does not exist is rejected."""
    proj = _make_project(tmp_path / "proj")
    with pytest.raises(ValueError, match="not found"):
        select_target_folder(proj, "NoSuchFolder")


def _mark_aligned(folder):
    """Write the dir-level bead-alignment provenance marker into a preprocessed folder."""
    from bfs2.preprocessing.channel_alignment import write_alignment_manifest

    write_alignment_manifest(folder, channels=["640"], crop_applied=False)


@pytest.mark.unit
def test_select_target_folder_use_aligned_auto_ignores_provenance(tmp_path):
    """use_aligned='auto' resolves the folder regardless of alignment state."""
    proj = _make_project(tmp_path / "proj")
    # Unaligned target still resolves under auto.
    assert select_target_folder(proj, "preprocessed", "auto").name.endswith("_Crop")


@pytest.mark.unit
def test_select_target_folder_use_aligned_requires_marker(tmp_path):
    """use_aligned='aligned' fails on an unaligned target and passes once marked aligned."""
    proj = _make_project(tmp_path / "proj")
    with pytest.raises(ValueError, match="no bead-alignment provenance"):
        select_target_folder(proj, "preprocessed", "aligned")
    target = proj / "preprocessed" / "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
    _mark_aligned(target)
    assert select_target_folder(proj, "preprocessed", "aligned") == target


@pytest.mark.unit
def test_select_target_folder_use_aligned_unaligned_rejects_marker(tmp_path):
    """use_aligned='unaligned' passes on an unaligned target and fails once it is aligned."""
    proj = _make_project(tmp_path / "proj")
    target = proj / "preprocessed" / "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
    assert select_target_folder(proj, "preprocessed", "unaligned") == target
    _mark_aligned(target)
    with pytest.raises(ValueError, match="is bead-aligned"):
        select_target_folder(proj, "preprocessed", "unaligned")


@pytest.mark.unit
def test_select_target_folder_use_aligned_invalid_raises(tmp_path):
    """An unknown use_aligned token is rejected with an actionable error."""
    proj = _make_project(tmp_path / "proj")
    with pytest.raises(ValueError, match="use_aligned must be"):
        select_target_folder(proj, "preprocessed", "bogus")


@pytest.mark.unit
def test_discover_project_pairs_honors_use_aligned(tmp_path):
    """discover_project_pairs propagates the use_aligned gate to target selection."""
    proj = _make_project(tmp_path / "proj")
    with pytest.raises(ValueError, match="no bead-alignment provenance"):
        discover_project_pairs(proj, compartment="cell", fl_source="preprocessed", use_aligned="aligned")


@pytest.mark.unit
def test_discover_pairs_pools_multiple_projects(tmp_path):
    """discover_pairs pools across multiple project dirs."""
    a = _make_project(tmp_path / "a", n_scenes=2)
    b = _make_project(tmp_path / "b", n_scenes=3)
    pairs = discover_pairs([a, b], None, compartment="nuclei", fl_source="raw")
    assert len(pairs) == 5


@pytest.mark.unit
def test_read_training_csv_with_header(tmp_path):
    """A training CSV with a project_path column yields the listed paths."""
    csv = tmp_path / "train.csv"
    csv.write_text("project_path,note\n/data/p1,first\n/data/p2,second\n# comment\n")
    paths = read_training_csv(csv)
    # as_posix() so the assertion is platform-agnostic (str(Path) backslashes on Windows)
    assert [p.as_posix() for p in paths] == ["/data/p1", "/data/p2"]


@pytest.mark.unit
def test_read_training_csv_plain_lines(tmp_path):
    """A plain one-path-per-line file (no header) is accepted."""
    csv = tmp_path / "plain.txt"
    csv.write_text("/data/p1\n/data/p2\n")
    paths = read_training_csv(csv)
    assert len(paths) == 2


@pytest.mark.unit
def test_discover_project_pairs_missing_param_csv_raises(tmp_path):
    """A project without a parameter CSV gives an actionable error."""
    (tmp_path / "preprocessed").mkdir()
    with pytest.raises(FileNotFoundError, match="processing_parameters"):
        discover_project_pairs(tmp_path, compartment="nuclei", fl_source="raw")


@pytest.mark.unit
def test_wslify_rewrites_windows_drive():
    assert _wslify("C:\\dev\\models\\m.ckpt") == "/mnt/c/dev/models/m.ckpt"
    assert _wslify("D:/data/x") == "/mnt/d/data/x"
    # A POSIX path is returned unchanged (only backslashes normalized).
    assert _wslify("/mnt/c/dev/x") == "/mnt/c/dev/x"


@pytest.mark.unit
def test_resolve_existing_model_prefers_existing_and_wslifies(tmp_path):
    model = tmp_path / "model.ckpt"
    model.touch()
    assert _resolve_existing_model(str(model)) == model
    assert _resolve_existing_model("") is None
    assert _resolve_existing_model("/no/such/path.ckpt") is None


@pytest.mark.unit
def test_discover_seg_eval_config_reads_models_and_anisotropy(tmp_path):
    """Seg-eval config pulls model paths, voxel size, and effective anisotropy."""
    (tmp_path / "configs").mkdir()
    nuc = tmp_path / "nuc.ckpt"
    nuc.touch()
    rows = [
        ("seg_model_nuc", str(nuc)),
        ("seg_model_cyto", "/missing/cyto.ckpt"),
        ("voxel_z_um", "0.5"),
        ("voxel_xy_um", "0.325"),
        ("seg_anisotropy_override", "true"),
        ("seg_anisotropy_override_value", "1.0"),
        ("anisotropy_ratio", "3.08"),
        ("seg_nuclei_min_size", "1000"),
        ("seg_cell_min_size", "2000"),
    ]
    body = "Parameter,Value,Stage,Description\n" + "".join(f"{k},{v},segment,desc\n" for k, v in rows)
    (tmp_path / "configs" / "processing_parameters.csv").write_text(body)

    cfg = discover_seg_eval_config(tmp_path)
    assert cfg.nuclei_model == nuc
    assert cfg.cell_model is None  # missing path -> None
    assert cfg.voxel_z_um == 0.5
    assert cfg.voxel_xy_um == 0.325  # feeds the physical-unit shape metrics, not a hardcoded 0.15
    assert cfg.anisotropy == 1.0  # override on -> uses override value, not anisotropy_ratio
    assert cfg.nuclei_min_size == 1000 and cfg.cell_min_size == 2000


@pytest.mark.unit
def test_discover_seg_eval_config_anisotropy_ratio_when_no_override(tmp_path):
    (tmp_path / "configs").mkdir()
    body = (
        "Parameter,Value,Stage,Description\n"
        "seg_anisotropy_override,false,segment,desc\n"
        "anisotropy_ratio,3.08,metadata,desc\n"
    )
    (tmp_path / "configs" / "processing_parameters.csv").write_text(body)
    cfg = discover_seg_eval_config(tmp_path)
    assert cfg.anisotropy == 3.08
    assert cfg.voxel_z_um == 1.0  # default when absent
    assert cfg.voxel_xy_um == 0.15


@pytest.mark.unit
def test_discover_seg_eval_config_mirrors_the_segment_stage_recipe(tmp_path):
    """The gold masks were made at seg_downsample with the project's Cellpose thresholds; the
    eval must segment the prediction with the SAME recipe, not the wrapper defaults."""
    (tmp_path / "configs").mkdir()
    rows = [
        ("seg_downsample", "2"),
        ("seg_use_bfloat16", "True"),
        ("seg_use_tensorrt", "true"),
        ("seg_batch_size", "16"),
        ("seg_nuclei_cellprob_threshold", "-3.0"),
        ("seg_nuclei_flow3d_smooth_z", "1.0"),
        ("seg_nuclei_flow3d_smooth_xy", "0.0"),
        ("seg_nuclei_niter", "1000"),
        ("seg_nuclei_normalize", "true"),
        ("seg_cell_flow_threshold", "0.4"),
        ("seg_cell_flow3d_smooth_z", "2.0"),
        ("seg_cell_flow3d_smooth_xy", "2.0"),
    ]
    body = "Parameter,Value,Stage,Description\n" + "".join(f"{k},{v},segment,desc\n" for k, v in rows)
    (tmp_path / "configs" / "processing_parameters.csv").write_text(body)

    cfg = discover_seg_eval_config(tmp_path)
    assert cfg.downsample == 2
    assert cfg.use_bfloat16 is True and cfg.use_tensorrt is True
    assert cfg.nuclei_cellpose_kwargs == {
        "flow_threshold": 0.0,
        "cellprob_threshold": -3.0,
        "flow3D_smooth": [1.0, 0.0, 0.0],  # unequal sigmas -> anisotropic [z, y, x]
        "normalize": True,
        "niter": 1000,
        "batch_size": 16,
    }
    assert cfg.cell_cellpose_kwargs["flow_threshold"] == 0.4
    assert cfg.cell_cellpose_kwargs["flow3D_smooth"] == 2.0  # equal sigmas -> one isotropic sigma
    assert cfg.cell_cellpose_kwargs["cellprob_threshold"] == 0.0  # segment-stage default


@pytest.mark.unit
def test_cellpose_eval_kwargs_defaults_match_the_segment_stage():
    """Absent or blank rows fall back to run_segmentation_pipeline's defaults."""
    kw = cellpose_eval_kwargs({"seg_nuclei_flow3d_smooth_z": "", "seg_nuclei_flow3d_smooth_xy": "0"}, "nuclei")
    assert kw == {
        "flow_threshold": 0.0,
        "cellprob_threshold": 0.0,
        "flow3D_smooth": [3.0, 0.0, 0.0],  # z defaults to 3.0, xy to 0.0
        "normalize": True,
        "niter": 0,
        "batch_size": 32,
    }
    assert cellpose_eval_kwargs({"seg_cell_flow3d_smooth_z": "0"}, "cell")["flow3D_smooth"] == 0
