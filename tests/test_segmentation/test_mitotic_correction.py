"""Mitotic mask correction for anisotropic nuclei (bfs2.segmentation.mitotic_correction), and its opt-in gate."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.segmentation import mitotic_correction as mc
from bfs2.segmentation.orchestrator import apply_mitotic_correction, membrane_file_for


def _ball(shape, c, r, scale=(1.0, 1.0, 1.0)):
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    return ((zz - c[0]) * scale[0]) ** 2 + ((yy - c[1]) * scale[1]) ** 2 + ((xx - c[2]) * scale[2]) ** 2 <= r * r


def _field(shape=(12, 64, 96)):
    """Four interphase nuclei of one size, so the frame's median volume is a nucleus."""
    lab = np.zeros(shape, np.uint16)
    for i, cx in enumerate((14, 38, 62, 86), start=1):
        lab[_ball(shape, (6, 16, cx), 8, (2.0, 1.0, 1.0))] = i
    return lab


@pytest.mark.unit
def test_the_two_bright_halves_of_a_mitotic_figure_become_one_label():
    lab = _field()
    fig = _ball(lab.shape, (6, 46, 48), 8, (2.0, 1.0, 1.0))
    xx = np.arange(lab.shape[2])[None, None, :]
    lab[fig & (xx < 48)] = 5
    lab[fig & (xx >= 48)] = 6
    img = np.full(lab.shape, 100, np.uint16)
    img[lab > 0] = 1000
    img[fig] = 3000  # condensed chromatin
    out = mc.merge_mitotic_pieces(lab, img)
    assert len(np.unique(out[fig])) == 1
    assert {int(v) for v in np.unique(out[(lab > 0) & (lab <= 4)])} == {1, 2, 3, 4}


@pytest.mark.unit
def test_dim_touching_halves_are_not_a_mitotic_figure():
    lab = _field()
    fig = _ball(lab.shape, (6, 46, 48), 8, (2.0, 1.0, 1.0))
    xx = np.arange(lab.shape[2])[None, None, :]
    lab[fig & (xx < 48)] = 5
    lab[fig & (xx >= 48)] = 6
    img = np.full(lab.shape, 100, np.uint16)
    img[lab > 0] = 1000
    assert np.array_equal(mc.merge_mitotic_pieces(lab, img), lab)


@pytest.mark.unit
def test_a_nucleus_cut_into_three_touching_pieces_is_joined():
    lab = _field()
    nuc = _ball(lab.shape, (6, 46, 48), 8, (2.0, 1.0, 1.0))
    xx = np.arange(lab.shape[2])[None, None, :]
    lab[nuc & (xx < 45)] = 5
    lab[nuc & (xx >= 45) & (xx < 51)] = 6
    lab[nuc & (xx >= 51)] = 7
    out = mc.merge_oversplit_groups(lab)
    assert len(np.unique(out[nuc])) == 1


@pytest.mark.unit
def test_two_nuclei_stacked_in_z_and_joined_through_one_plane_are_split():
    lab = np.zeros((14, 40, 60), np.uint16)
    top = _ball(lab.shape, (3, 20, 20), 7, (2.0, 1.0, 1.0))
    bottom = _ball(lab.shape, (10, 20, 38), 7, (2.0, 1.0, 1.0))
    lab[top | bottom] = 1
    lab[6][:, :] = 0
    lab[6][_ball((1, 40, 60), (0, 20, 20), 6)[0]] = 1  # the shared plane holds both bodies as two pieces
    lab[6][_ball((1, 40, 60), (0, 20, 38), 6)[0]] = 1
    out = mc.split_two_bodies(lab)
    assert len(np.unique(out[out > 0])) == 2
    assert out[3, 20, 20] != out[10, 20, 38]


@pytest.mark.unit
def test_correct_mitotic_masks_reports_every_step_and_skips_the_membrane_steps_without_a_membrane():
    lab = _field()
    img = np.where(lab > 0, 1000, 100).astype(np.uint16)
    out, audit = mc.correct_mitotic_masks(lab, img)
    assert np.array_equal(out, lab)  # four clean nuclei: nothing to repair
    assert not audit.membrane_used
    assert set(audit.voxels_changed) == {
        "mitotic_merge", "plane_bleed", "end_planes", "oversplit_groups", "two_bodies", "small_mitotic",
        "ellipse_cuts",
    }  # fmt: skip
    _, audit = mc.correct_mitotic_masks(lab, img, np.zeros_like(img))
    assert audit.membrane_used and "membrane_seams" in audit.voxels_changed


@pytest.mark.unit
def test_correct_mitotic_masks_refuses_images_of_another_shape():
    lab = _field()
    with pytest.raises(ValueError, match="does not match"):
        mc.correct_mitotic_masks(lab, np.zeros((2, 2, 2), np.uint16))
    with pytest.raises(ValueError, match="membrane image"):
        mc.correct_mitotic_masks(lab, np.zeros_like(lab), np.zeros((2, 2, 2), np.uint16))


@pytest.mark.unit
def test_a_split_at_the_top_of_the_label_range_gets_a_wider_dtype_instead_of_overflowing():
    """The two-body split adds id max + 1; at 65535 that does not fit uint16, and the membrane-basin split can
    add another id per label after it, past the room the first widening reserved."""
    lab = np.zeros((14, 40, 60), np.uint16)
    top = _ball(lab.shape, (3, 20, 20), 7, (2.0, 1.0, 1.0))
    bottom = _ball(lab.shape, (10, 20, 38), 7, (2.0, 1.0, 1.0))
    lab[top | bottom] = 65535
    lab[6][:, :] = 0
    lab[6][_ball((1, 40, 60), (0, 20, 20), 6)[0]] = 65535
    lab[6][_ball((1, 40, 60), (0, 20, 38), 6)[0]] = 65535
    out = mc.split_two_bodies(lab)
    assert out.dtype.itemsize > 2
    assert {int(out[3, 20, 20]), int(out[10, 20, 38])} == {65535, 65536}
    assert mc._with_room(np.array([[[0, 1, 2]]], np.uint16), 5).dtype == np.uint16


@pytest.mark.unit
def test_label_dtype_widens_only_when_new_labels_could_overflow():
    small = np.array([[[0, 1, 40000]]], np.uint16)
    assert mc._label_dtype(np.array([[[0, 1, 2]]], np.uint16)) == np.uint16
    assert mc._label_dtype(small) == np.uint32


@pytest.mark.unit
def test_the_correction_is_off_by_default_and_returns_the_masks_untouched():
    lab = _field()
    assert apply_mitotic_correction(lab, {}) is lab
    assert apply_mitotic_correction(lab, {"seg_mitotic_correction": "false"}, intensity_path="x.tif") is lab
    assert apply_mitotic_correction(None, {"seg_mitotic_correction": "true"}) is None


@pytest.mark.unit
def test_when_on_it_refuses_to_run_without_the_intensity_image_it_needs(tmp_path):
    lab = _field()
    with pytest.raises(ValueError, match="intensity image"):
        apply_mitotic_correction(lab, {"seg_mitotic_correction": "true"})
    wrong = tmp_path / "s_C0_T0001.tif"
    tifffile.imwrite(wrong, np.zeros((2, 3, 4), np.uint16))
    with pytest.raises(ValueError, match="shape"):
        apply_mitotic_correction(lab, {"seg_mitotic_correction": "true"}, intensity_path=wrong)


@pytest.mark.unit
def test_membrane_file_is_the_nuclei_name_with_the_cell_channel_token(tmp_path):
    params = {
        "seg_mitotic_correction_membrane_dir": str(tmp_path),
        "nuclei_channel_index": "0",
        "cyto_channel_index": "1",
    }
    assert membrane_file_for("/a/fused.ome_S0_C0_T0012.tif", params) == tmp_path / "fused.ome_S0_C1_T0012.tif"
    assert membrane_file_for("/a/fused.ome_S0_C0_T0012.tif", {}) is None
    with pytest.raises(ValueError, match="cyto_channel_index"):
        membrane_file_for("/a/x_C0_T1.tif", {**params, "cyto_channel_index": "-1"})
    with pytest.raises(ValueError, match="channel token"):
        membrane_file_for("/a/no_token.tif", params)


@pytest.mark.unit
def test_a_missing_membrane_file_runs_the_other_steps_and_says_so(tmp_path, caplog):
    lab = _field()
    img = tmp_path / "s_C0_T0001.tif"
    tifffile.imwrite(img, np.where(lab > 0, 1000, 100).astype(np.uint16))
    params = {
        "seg_mitotic_correction": "true",
        "seg_mitotic_correction_membrane_dir": str(tmp_path / "membrane"),
        "nuclei_channel_index": "0",
        "cyto_channel_index": "1",
        "voxel_xy_um": "0.26",
        "voxel_z_um": "2.0",
    }
    with caplog.at_level(logging.WARNING):
        out = apply_mitotic_correction(lab, params, intensity_path=img)
    assert np.array_equal(out, lab)
    assert "no membrane file" in caplog.text


@pytest.mark.unit
def test_the_membrane_pairing_replaces_the_channel_token_nearest_the_timepoint(tmp_path):
    params = {
        "seg_mitotic_correction_membrane_dir": str(tmp_path),
        "nuclei_channel_index": "0",
        "cyto_channel_index": "1",
    }
    assert membrane_file_for("/a/plate_C0_A1_S0_C0_T0001.tif", params) == tmp_path / "plate_C0_A1_S0_C1_T0001.tif"
    # The file's own channel decides, not nuclei_channel_index: a label-free nuclei input is another channel.
    assert membrane_file_for("/a/plate_S0_C2_T0001.tif", params) == tmp_path / "plate_S0_C1_T0001.tif"
    assert membrane_file_for("/a/plate_S0_C02_T0001.tif", params) == tmp_path / "plate_S0_C01_T0001.tif"


@pytest.mark.unit
def test_a_relative_membrane_folder_is_read_from_the_nuclei_files_folder():
    """'.' pairs a frame with the run's own denoised membrane channel, so a project CSV needs no output path."""
    params = {"seg_mitotic_correction_membrane_dir": ".", "nuclei_channel_index": "0", "cyto_channel_index": "1"}
    nuclei = Path("/run/preprocessed/Denoised_Crop/fused.ome_S0/fused.ome_S0_C0_T0012.tif")
    assert membrane_file_for(nuclei, params) == nuclei.parent / "fused.ome_S0_C1_T0012.tif"
    params["seg_mitotic_correction_membrane_dir"] = "../membrane"
    assert membrane_file_for(nuclei, params) == nuclei.parent / "../membrane/fused.ome_S0_C1_T0012.tif"
    # A drive-letter folder is absolute even where Path (POSIX) would call it relative.
    params["seg_mitotic_correction_membrane_dir"] = r"D:\membrane"
    assert membrane_file_for(nuclei, params) == Path(r"D:\membrane") / "fused.ome_S0_C1_T0012.tif"
