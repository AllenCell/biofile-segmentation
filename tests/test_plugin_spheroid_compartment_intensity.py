"""Tests for the compartment-intensity helpers in plugin_spheroid_thickness.

Covers:
* 4-compartment × per-colony label mask construction from the per-cell rows.
* Scene/timepoint-tagged intensity pairing.
* CPU bincount fallback matches hand-computed means and variances.
* Widget wiring on the plugin.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bfs2.plugins.plugin_spheroid_thickness import (
    SpheroidThicknessPlugin,
    _build_compartment_label_mask,
    _cpu_label_reductions,
    _find_intensity_files,
    _parse_channel_filter,
)


def _touch(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    return p


# ---------------------------------------------------------------------------
# _parse_channel_filter
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_parse_channel_filter_empty_returns_none():
    assert _parse_channel_filter("") is None
    assert _parse_channel_filter("   ") is None


@pytest.mark.unit
def test_parse_channel_filter_single_and_multi():
    assert _parse_channel_filter("0") == {0}
    assert _parse_channel_filter("0,2") == {0, 2}
    assert _parse_channel_filter(" 1 , 3 , 5 ") == {1, 3, 5}


@pytest.mark.unit
def test_parse_channel_filter_skips_garbage_tokens():
    assert _parse_channel_filter("0,foo,2") == {0, 2}


# ---------------------------------------------------------------------------
# _build_compartment_label_mask
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_build_compartment_label_mask_two_colonies():
    """Colony 7 has cells 1,2 (basal_only, both); colony 3 has cell 4 (apical_only)."""
    cell_mask = np.array(
        [
            [[1, 1, 0, 4, 4]],
            [[2, 2, 0, 4, 4]],
        ],
        dtype=np.int32,
    )
    all_cell_rows = [
        {"cell_id": 1, "colony_id": 7, "interface_class": "basal_only"},
        {"cell_id": 2, "colony_id": 7, "interface_class": "both"},
        {"cell_id": 4, "colony_id": 3, "interface_class": "apical_only"},
    ]
    combined, mapping = _build_compartment_label_mask(cell_mask, all_cell_rows)

    # Mapping must list all 4 compartments per colony in ascending colony order.
    assert mapping == [
        (3, 1),
        (3, 2),
        (3, 3),
        (3, 4),
        (7, 1),
        (7, 2),
        (7, 3),
        (7, 4),
    ]

    # colony 3 is index 0 → label for (3, apical_only=2) = 0*4 + 2 = 2
    # colony 7 is index 1 → label for (7, basal_only=1) = 1*4 + 1 = 5
    # colony 7, both=3 → label 1*4 + 3 = 7
    assert (combined == 5).sum() == (cell_mask == 1).sum()  # cell 1, basal_only
    assert (combined == 7).sum() == (cell_mask == 2).sum()  # cell 2, both
    assert (combined == 2).sum() == (cell_mask == 4).sum()  # cell 4, apical_only
    # Background stays 0
    assert (combined == 0).sum() == (cell_mask == 0).sum()


@pytest.mark.unit
def test_build_compartment_label_mask_with_classification_volume_adds_exterior_and_lumen():
    """Classification volume should tack exterior + lumen slots onto mapping."""
    cell_mask = np.zeros((2, 4, 4), dtype=np.int32)
    cell_mask[0, 1:3, 1:3] = 1  # a few cell-voxels
    all_cell_rows = [{"cell_id": 1, "colony_id": 2, "interface_class": "basal_only"}]

    cv = np.zeros((2, 4, 4), dtype=np.uint8)
    cv[1, 0:2, 0:2] = 1  # exterior
    cv[1, 2:4, 2:4] = 2  # lumen

    combined, mapping = _build_compartment_label_mask(cell_mask, all_cell_rows, classification_volume=cv)

    # 4 cell classes × 1 colony + exterior + lumen = 6 slots
    assert mapping == [
        (2, 1),
        (2, 2),
        (2, 3),
        (2, 4),
        (0, 5),
        (0, 6),
    ]
    # Exterior slot = 5 (after 4 cell slots), lumen = 6.
    assert (combined == 5).sum() == (cv == 1).sum()
    assert (combined == 6).sum() == (cv == 2).sum()
    # Cell voxels (label 1 = colony_idx 0 * 4 + basal_only(1)) are preserved.
    assert (combined == 1).sum() == (cell_mask == 1).sum()


@pytest.mark.unit
def test_build_compartment_label_mask_classification_shape_mismatch_skipped(caplog):
    import logging

    cell_mask = np.zeros((2, 4, 4), dtype=np.int32)
    cell_mask[0, 0, 0] = 1
    rows = [{"cell_id": 1, "colony_id": 1, "interface_class": "both"}]
    cv_bad = np.zeros((3, 4, 4), dtype=np.uint8)  # wrong shape

    with caplog.at_level(logging.WARNING, logger="bfs2_plugin_plugin_spheroid_thickness"):
        combined, mapping = _build_compartment_label_mask(cell_mask, rows, classification_volume=cv_bad)

    # Only the 4 per-colony cell slots; no exterior/lumen entries.
    assert len(mapping) == 4
    assert all(cls in (1, 2, 3, 4) for _, cls in mapping)
    assert any("skipping exterior/lumen" in rec.message for rec in caplog.records)
    # Cell voxel still carries its label.
    assert (combined > 0).sum() == 1


@pytest.mark.unit
def test_measure_compartment_intensities_emits_exterior_and_lumen_rows(tmp_path):
    """With classification_volume, rows for exterior+lumen must appear."""
    import numpy as _np
    import tifffile as _tf

    from bfs2.plugins.plugin_spheroid_thickness import _measure_compartment_intensities

    cell_mask = _np.zeros((2, 4, 4), dtype=_np.int32)
    cell_mask[0, 1, 1] = 1
    all_cell_rows = [{"cell_id": 1, "colony_id": 3, "interface_class": "both"}]

    cv = _np.zeros((2, 4, 4), dtype=_np.uint8)
    cv[1, 0, 0] = 1  # 1 exterior voxel
    cv[1, 3, 3] = 2  # 1 lumen voxel

    # Intensity: 5 everywhere except exterior=10, lumen=20, cell=30.
    intensity = _np.full((2, 4, 4), 5.0, dtype=_np.float32)
    intensity[0, 1, 1] = 30.0
    intensity[1, 0, 0] = 10.0
    intensity[1, 3, 3] = 20.0

    labels = tmp_path / "segmented" / "expt_S0_C0_T0001_cp_masks.tif"
    intensity_path = tmp_path / "preprocessed" / "BROffsetCorrected_Crop" / "expt_S0_C0_T0001.tif"
    labels.parent.mkdir(parents=True)
    intensity_path.parent.mkdir(parents=True)
    _tf.imwrite(str(intensity_path), intensity)

    rows = _measure_compartment_intensities(
        cell_mask=cell_mask,
        all_cell_rows=all_cell_rows,
        labels_path=str(labels),
        intensity_dir=intensity_path.parent,
        channels_filter={0},
        spacing=(1.0, 1.0, 1.0),
        classification_volume=cv,
    )

    by_name = {r["compartment_name"]: r for r in rows}
    assert "exterior" in by_name
    assert "lumen" in by_name
    # Exterior row: single voxel of value 10, colony_id tag is 0.
    assert by_name["exterior"]["colony_id"] == 0
    assert by_name["exterior"]["int_mean"] == 10.0
    assert by_name["exterior"]["voxels"] == 1
    # Lumen row: single voxel of value 20.
    assert by_name["lumen"]["colony_id"] == 0
    assert by_name["lumen"]["int_mean"] == 20.0
    # 'both' cell class row: the single cell voxel carrying intensity 30.
    assert by_name["both"]["colony_id"] == 3
    assert by_name["both"]["int_mean"] == 30.0


@pytest.mark.unit
def test_build_compartment_label_mask_purifies_exterior_and_lumen_with_original_cells(caplog):
    """Voxels flagged as original cells must be skipped in exterior+lumen slots."""
    import logging

    cell_mask = np.zeros((2, 4, 4), dtype=np.int32)
    cell_mask[0, 1, 1] = 1
    rows = [{"cell_id": 1, "colony_id": 3, "interface_class": "both"}]

    cv = np.zeros((2, 4, 4), dtype=np.uint8)
    # 2 exterior voxels: one clean, one flagged as apoptotic.
    cv[1, 0, 0] = 1
    cv[1, 0, 1] = 1
    # 2 lumen voxels: one clean, one flagged as a small-colony filtered cell.
    cv[1, 3, 3] = 2
    cv[1, 3, 2] = 2

    ocb = np.zeros((2, 4, 4), dtype=bool)
    ocb[1, 0, 1] = True  # apoptotic in exterior
    ocb[1, 3, 2] = True  # debris in lumen

    with caplog.at_level(logging.INFO):
        combined, mapping = _build_compartment_label_mask(
            cell_mask, rows, classification_volume=cv, original_cells_binary=ocb
        )

    # Mapping still appends exterior and lumen slots (always present when CV given).
    assert mapping[-2:] == [(0, 5), (0, 6)]

    # Exterior slot = first extra label after 4 cell classes = 5. Lumen = 6.
    ext_slot = 5
    lum_slot = 6
    # Clean voxels made it into the slots.
    assert (combined == ext_slot).sum() == 1
    assert (combined == lum_slot).sum() == 1
    # Polluted voxels remained at label 0 — not measured at all.
    assert combined[1, 0, 1] == 0
    assert combined[1, 3, 2] == 0
    # Cell voxel is untouched: colony 3 is the only colony so colony_idx=0, both=3 → label 3.
    assert combined[0, 1, 1] == 3

    assert any("Purified compartments" in rec.message for rec in caplog.records)


@pytest.mark.unit
def test_measure_compartment_intensities_excludes_apoptotic_voxels_from_exterior(tmp_path):
    """End-to-end: apoptotic voxels in the exterior / lumen are excluded from the mean."""
    import numpy as _np
    import tifffile as _tf

    from bfs2.plugins.plugin_spheroid_thickness import _measure_compartment_intensities

    # No cell-class voxels — focus purely on exterior/lumen purification.
    cell_mask = _np.zeros((2, 4, 4), dtype=_np.int32)
    all_cell_rows: list[dict] = []  # empty → function returns []

    # So instead we seed a single colony_id via a dummy cell and confirm exterior/lumen math.
    cell_mask[0, 0, 0] = 9
    all_cell_rows = [{"cell_id": 9, "colony_id": 1, "interface_class": "basal_only"}]

    cv = _np.zeros((2, 4, 4), dtype=_np.uint8)
    cv[1, 0, 0] = 1  # exterior clean
    cv[1, 0, 1] = 1  # exterior clean
    cv[1, 0, 2] = 1  # exterior POLLUTED
    cv[1, 0, 3] = 1  # exterior POLLUTED
    cv[1, 3, 0] = 2  # lumen clean
    cv[1, 3, 1] = 2  # lumen clean
    cv[1, 3, 2] = 2  # lumen POLLUTED
    cv[1, 3, 3] = 2  # lumen POLLUTED

    ocb = _np.zeros((2, 4, 4), dtype=bool)
    ocb[1, 0, 2] = True
    ocb[1, 0, 3] = True
    ocb[1, 3, 2] = True
    ocb[1, 3, 3] = True

    intensity = _np.zeros((2, 4, 4), dtype=_np.float32)
    # Exterior: clean voxels = 100, polluted = 999 (would skew mean badly if included).
    intensity[1, 0, 0] = 100.0
    intensity[1, 0, 1] = 100.0
    intensity[1, 0, 2] = 999.0
    intensity[1, 0, 3] = 999.0
    # Lumen: clean = 50, polluted = 500.
    intensity[1, 3, 0] = 50.0
    intensity[1, 3, 1] = 50.0
    intensity[1, 3, 2] = 500.0
    intensity[1, 3, 3] = 500.0

    labels = tmp_path / "segmented" / "expt_S0_C0_T0001_cp_masks.tif"
    intensity_path = tmp_path / "preprocessed" / "BROffsetCorrected_Crop" / "expt_S0_C0_T0001.tif"
    labels.parent.mkdir(parents=True)
    intensity_path.parent.mkdir(parents=True)
    _tf.imwrite(str(intensity_path), intensity)

    rows = _measure_compartment_intensities(
        cell_mask=cell_mask,
        all_cell_rows=all_cell_rows,
        labels_path=str(labels),
        intensity_dir=intensity_path.parent,
        channels_filter={0},
        spacing=(1.0, 1.0, 1.0),
        classification_volume=cv,
        original_cells_binary=ocb,
    )

    by_name = {r["compartment_name"]: r for r in rows}
    assert by_name["exterior"]["voxels"] == 2
    assert by_name["exterior"]["int_mean"] == 100.0  # polluted 999s excluded
    assert by_name["lumen"]["voxels"] == 2
    assert by_name["lumen"]["int_mean"] == 50.0  # polluted 500s excluded


@pytest.mark.unit
def test_build_compartment_label_mask_empty_rows():
    cell_mask = np.zeros((2, 2, 2), dtype=np.int32)
    combined, mapping = _build_compartment_label_mask(cell_mask, [])
    assert mapping == []
    assert combined.max() == 0


@pytest.mark.unit
def test_build_compartment_label_mask_unknown_class_ignored():
    cell_mask = np.array([[[1, 2]]], dtype=np.int32)
    rows = [
        {"cell_id": 1, "colony_id": 1, "interface_class": "basal_only"},
        {"cell_id": 2, "colony_id": 1, "interface_class": "bogus"},  # unknown
    ]
    combined, mapping = _build_compartment_label_mask(cell_mask, rows)
    # Cell 2's class couldn't be resolved → LUT leaves it at 0 (background).
    assert (combined == 0).sum() == 1  # where cell_id was 2
    assert (combined == 1).sum() == 1  # cell 1 → colony_idx 0 * 4 + 1
    assert mapping == [(1, 1), (1, 2), (1, 3), (1, 4)]


# ---------------------------------------------------------------------------
# _find_intensity_files
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_find_intensity_files_matches_scene_timepoint(tmp_path):
    labels = _touch(tmp_path / "segmented" / "expt_S01_C1_T0003_cp_masks.tif")
    intensity_dir = tmp_path / "preprocessed"
    _touch(intensity_dir / "expt_S01_C0_T0003_preproc.tif")
    _touch(intensity_dir / "expt_S01_C1_T0003_preproc.tif")
    _touch(intensity_dir / "expt_S02_C0_T0003_preproc.tif")  # wrong scene
    _touch(intensity_dir / "expt_S01_C0_T0007_preproc.tif")  # wrong time

    pairs = _find_intensity_files(str(labels), intensity_dir, channels_filter=None)
    assert sorted(p.name for _ch, p in pairs) == [
        "expt_S01_C0_T0003_preproc.tif",
        "expt_S01_C1_T0003_preproc.tif",
    ]
    assert sorted(ch for ch, _p in pairs) == [0, 1]


@pytest.mark.unit
def test_find_intensity_files_skips_mask_stems(tmp_path):
    labels = _touch(tmp_path / "segmented" / "expt_S00_C0_T0001_cp_masks.tif")
    intensity_dir = tmp_path / "segmented"
    _touch(intensity_dir / "expt_S00_C1_T0001_tracked.tif")
    _touch(intensity_dir / "expt_S00_C0_T0001_classification.tif")
    _touch(intensity_dir / "expt_S00_C0_T0001_cell_interface_mask.tif")
    _touch(intensity_dir / "expt_S00_C2_T0001_preproc.tif")

    pairs = _find_intensity_files(str(labels), intensity_dir, channels_filter=None)
    # Only the plain preprocessed TIFF should survive the mask-stem filter.
    assert [p.name for _ch, p in pairs] == ["expt_S00_C2_T0001_preproc.tif"]


@pytest.mark.unit
def test_find_intensity_files_channel_filter(tmp_path):
    labels = _touch(tmp_path / "segmented" / "expt_S00_C0_T0001_cp_masks.tif")
    intensity_dir = tmp_path / "preprocessed"
    _touch(intensity_dir / "expt_S00_C0_T0001_preproc.tif")
    _touch(intensity_dir / "expt_S00_C1_T0001_preproc.tif")
    _touch(intensity_dir / "expt_S00_C2_T0001_preproc.tif")

    pairs = _find_intensity_files(str(labels), intensity_dir, channels_filter={1})
    assert [ch for ch, _p in pairs] == [1]


@pytest.mark.unit
def test_find_intensity_files_digit_boundary_scene_match(tmp_path):
    """Scene 1 must NOT match scenes 10, 11, 17, 19 (substring leakage bug)."""
    labels = _touch(tmp_path / "segmented" / "expt_S1_C0_T0001_cp_masks.tif")
    intensity_dir = tmp_path / "preprocessed"
    _touch(intensity_dir / "expt_S1_C0_T0001.tif")  # correct
    _touch(intensity_dir / "expt_S10_C0_T0001.tif")  # decoy
    _touch(intensity_dir / "expt_S17_C0_T0001.tif")  # decoy
    _touch(intensity_dir / "expt_S19_C0_T0001.tif")  # decoy

    pairs = _find_intensity_files(str(labels), intensity_dir, channels_filter=None)
    assert [p.name for _ch, p in pairs] == ["expt_S1_C0_T0001.tif"]


@pytest.mark.unit
def test_find_intensity_files_digit_boundary_time_match(tmp_path):
    """Timepoint 1 must NOT match timepoints 10, 100, 1000."""
    labels = _touch(tmp_path / "segmented" / "expt_S0_C0_T1_cp_masks.tif")
    intensity_dir = tmp_path / "preprocessed"
    _touch(intensity_dir / "expt_S0_C0_T1.tif")  # correct
    _touch(intensity_dir / "expt_S0_C0_T10.tif")  # decoy
    _touch(intensity_dir / "expt_S0_C0_T100.tif")  # decoy

    pairs = _find_intensity_files(str(labels), intensity_dir, channels_filter=None)
    assert [p.name for _ch, p in pairs] == ["expt_S0_C0_T1.tif"]


@pytest.mark.unit
def test_find_intensity_files_missing_scene_tag_returns_empty(tmp_path, caplog):
    labels = _touch(tmp_path / "segmented" / "no_tags.tif")
    intensity_dir = tmp_path / "preprocessed"
    _touch(intensity_dir / "x_S00_T0001.tif")

    import logging

    with caplog.at_level(logging.WARNING, logger="bfs2_plugin_plugin_spheroid_thickness"):
        pairs = _find_intensity_files(str(labels), intensity_dir, channels_filter=None)
    assert pairs == []


# ---------------------------------------------------------------------------
# _cpu_label_reductions
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_cpu_label_reductions_matches_numpy_per_label():
    """Hand-compute mean/std/min/max for two labels and compare."""
    # 3 voxels of label 1 with values [2, 4, 6], 2 voxels of label 2 with [10, 20].
    mask = np.array([[[1, 1, 1, 2, 2]]], dtype=np.int32)
    img = np.array([[[2.0, 4.0, 6.0, 10.0, 20.0]]], dtype=np.float32)
    labels_sorted = np.array([1, 2], dtype=np.int32)

    out = _cpu_label_reductions(mask, img, labels_sorted, ["voxels", "int_mean", "int_std", "min", "max"])

    assert out["gpu_voxels"].tolist() == [3, 2]
    np.testing.assert_allclose(out["gpu_int_mean"], [4.0, 15.0], rtol=1e-6)
    # std (population): sqrt(mean((x - mean)**2))
    expected_std_1 = float(np.std([2, 4, 6]))
    expected_std_2 = float(np.std([10, 20]))
    np.testing.assert_allclose(out["gpu_int_std"], [expected_std_1, expected_std_2], rtol=1e-6)
    np.testing.assert_allclose(out["gpu_int_min"], [2.0, 10.0])
    np.testing.assert_allclose(out["gpu_int_max"], [6.0, 20.0])


@pytest.mark.unit
def test_cpu_label_reductions_skips_empty_label():
    mask = np.array([[[1, 1]]], dtype=np.int32)
    img = np.array([[[5.0, 7.0]]], dtype=np.float32)
    # Ask for labels 1 and 2, but label 2 has zero voxels.
    labels_sorted = np.array([1, 2], dtype=np.int32)
    out = _cpu_label_reductions(mask, img, labels_sorted, ["voxels", "int_mean"])
    assert out["gpu_voxels"].tolist() == [2, 0]
    # Mean for empty label is 0.0 (safe division).
    np.testing.assert_allclose(out["gpu_int_mean"], [6.0, 0.0])


# ---------------------------------------------------------------------------
# Widget presence
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_plugin_exposes_compartment_intensity_widgets():
    plugin = SpheroidThicknessPlugin()
    widgets = {w.key: w for w in plugin.get_widgets()}
    assert "measure_compartment_intensity" in widgets
    assert widgets["measure_compartment_intensity"].widget_type == "checkbox"
    assert widgets["measure_compartment_intensity"].default is False
    assert "intensity_preproc_subdir" in widgets
    assert widgets["intensity_preproc_subdir"].widget_type == "selectbox"
    assert "intensity_channels_selected" in widgets
    assert widgets["intensity_channels_selected"].widget_type == "multiselect"


@pytest.mark.unit
def test_get_widgets_for_render_populates_intensity_options(tmp_path):
    """Channels should display as '<idx>: <name>' when ch<i>_name is in the CSV."""
    from pathlib import Path as _Path

    scene = tmp_path / "preprocessed" / "BROffsetCorrected_Crop" / "Scene"
    scene.mkdir(parents=True)
    (scene / "expt_S0_C0_T0001.tif").touch()
    (scene / "expt_S0_C1_T0001.tif").touch()
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "processing_parameters.csv").write_text(
        "Parameter,Value,Stage,Description\n"
        "ch0_name,488,preprocessing,test\n"
        "ch1_name,640,preprocessing,test\n"
        "cyto_channel_index,0,preprocessing,test\n"
    )

    plugin = SpheroidThicknessPlugin()
    widgets = {w.key: w for w in plugin.get_widgets_for_render(_Path(tmp_path))}
    assert "BROffsetCorrected_Crop" in widgets["intensity_preproc_subdir"].options
    assert widgets["intensity_preproc_subdir"].default == "BROffsetCorrected_Crop"
    assert widgets["intensity_channels_selected"].options == ["0: 488", "1: 640"]
    # Cyto default follows cyto_channel_index (0), matched to the formatted label.
    assert widgets["intensity_channels_selected"].default == ["0: 488"]


@pytest.mark.unit
def test_discover_channel_labels_falls_back_when_no_names(tmp_path):
    from bfs2.plugins.plugin_spheroid_thickness import _discover_channel_labels

    subdir = tmp_path / "BROffsetCorrected_Crop"
    subdir.mkdir()
    (subdir / "expt_S0_C0_T0001.tif").touch()
    (subdir / "expt_S0_C2_T0001.tif").touch()
    # No processing_parameters.csv — should default to C<idx> name.
    labels = _discover_channel_labels(subdir, project_root=tmp_path)
    assert labels == ["0: C0", "2: C2"]


@pytest.mark.unit
def test_channel_index_from_label_handles_formats():
    from bfs2.plugins.plugin_spheroid_thickness import _channel_index_from_label

    assert _channel_index_from_label("0: 488") == 0
    assert _channel_index_from_label("1: 640") == 1
    assert _channel_index_from_label("C2") == 2  # legacy fallback
    assert _channel_index_from_label("") is None
    assert _channel_index_from_label("banana") is None


@pytest.mark.unit
def test_read_channel_names_parses_processing_parameters_csv(tmp_path):
    from bfs2.plugins.plugin_spheroid_thickness import _read_channel_names

    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "processing_parameters.csv").write_text(
        "Parameter,Value,Stage,Description\n"
        "ch0_name,488,preprocessing,test\n"
        "ch1_name,640,preprocessing,test\n"
        "unrelated,value,other,test\n"
    )
    assert _read_channel_names(tmp_path) == {0: "488", 1: "640"}


@pytest.mark.unit
def test_read_channel_names_missing_csv_returns_empty(tmp_path):
    from bfs2.plugins.plugin_spheroid_thickness import _read_channel_names

    assert _read_channel_names(tmp_path) == {}


@pytest.mark.unit
def test_pick_default_preproc_subdir_priority():
    from bfs2.plugins.plugin_spheroid_thickness import _pick_default_preproc_subdir

    assert _pick_default_preproc_subdir([]) == ""
    assert _pick_default_preproc_subdir(["Something_Else"]) == "Something_Else"
    assert _pick_default_preproc_subdir(["Raw_Crop", "BROffsetCorrected_Crop"]) == "BROffsetCorrected_Crop"


@pytest.mark.unit
def test_ordered_fieldnames_leads_with_metadata():
    from bfs2.plugins.plugin_spheroid_thickness import _ordered_fieldnames

    rows = [
        {"zz_metric": 1.0, "source_name": "a.tif", "label": 3, "spacing_z_um": 0.5, "aa_metric": 0.0},
    ]
    out = _ordered_fieldnames(rows)
    # source_name must come first; non-metadata keys sort alphabetically after.
    assert out[0] == "source_name"
    assert out.index("label") < out.index("aa_metric")
    assert out.index("spacing_z_um") < out.index("aa_metric")
    assert out[-1] == "zz_metric"


@pytest.mark.unit
def test_has_valid_core_metrics_detects_nan_and_missing():
    from bfs2.plugins.plugin_spheroid_thickness import _has_valid_core_metrics

    good = {"bottom_mean_thickness_um": 1.5, "shell_volume_um3": 5000, "outer_eq_diam_um": 20.0}
    assert _has_valid_core_metrics(good)

    bad_nan = {**good, "bottom_mean_thickness_um": float("nan")}
    assert not _has_valid_core_metrics(bad_nan)

    missing = {"bottom_mean_thickness_um": 1.5, "shell_volume_um3": 5000}
    assert not _has_valid_core_metrics(missing)


@pytest.mark.unit
def test_row_with_context_does_not_emit_timepoint_str():
    from bfs2.plugins.plugin_spheroid_thickness import _row_with_context

    row: dict = {}
    out = _row_with_context(row, "path/expt_S3_C0_T0007.tif", (0.5, 0.16, 0.16))
    assert "timepoint_str" not in out
    assert out["scene_id"] == "3"
    assert out["timepoint_index"] == 7


@pytest.mark.unit
def test_measure_compartment_intensities_emits_channel_name(tmp_path):
    """Compartment-intensity rows must carry channel_name from processing_parameters.csv."""
    import numpy as _np
    import tifffile as _tf

    from bfs2.plugins.plugin_spheroid_thickness import _measure_compartment_intensities

    cell_mask = _np.zeros((2, 4, 4), dtype=_np.int32)
    cell_mask[:, 0:2, 0:2] = 1
    all_cell_rows = [{"cell_id": 1, "colony_id": 1, "interface_class": "basal_only"}]

    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "processing_parameters.csv").write_text(
        "Parameter,Value,Stage,Description\nch0_name,488,preprocessing,test\n"
    )

    intensity = _np.full((2, 4, 4), 12.0, dtype=_np.float32)
    labels = tmp_path / "segmented" / "expt_S0_C0_T0001_cp_masks.tif"
    intensity_path = tmp_path / "preprocessed" / "BROffsetCorrected_Crop" / "expt_S0_C0_T0001.tif"
    labels.parent.mkdir(parents=True)
    intensity_path.parent.mkdir(parents=True)
    _tf.imwrite(str(intensity_path), intensity)

    rows = _measure_compartment_intensities(
        cell_mask=cell_mask,
        all_cell_rows=all_cell_rows,
        labels_path=str(labels),
        intensity_dir=intensity_path.parent,
        channels_filter={0},
        spacing=(1.0, 1.0, 1.0),
    )
    assert rows, "expected at least one compartment row"
    assert rows[0]["channel"] == 0
    assert rows[0]["channel_name"] == "488"


@pytest.mark.unit
def test_measure_compartment_intensities_channel_name_empty_when_no_csv(tmp_path):
    import numpy as _np
    import tifffile as _tf

    from bfs2.plugins.plugin_spheroid_thickness import _measure_compartment_intensities

    cell_mask = _np.zeros((2, 4, 4), dtype=_np.int32)
    cell_mask[:, 0:2, 0:2] = 1
    all_cell_rows = [{"cell_id": 1, "colony_id": 1, "interface_class": "basal_only"}]

    # No configs/processing_parameters.csv anywhere above labels_path.
    intensity = _np.full((2, 4, 4), 3.0, dtype=_np.float32)
    labels = tmp_path / "expt_S0_C0_T0001_cp_masks.tif"
    intensity_path = tmp_path / "expt_S0_C0_T0001.tif"
    _tf.imwrite(str(intensity_path), intensity)

    rows = _measure_compartment_intensities(
        cell_mask=cell_mask,
        all_cell_rows=all_cell_rows,
        labels_path=str(labels),
        intensity_dir=intensity_path.parent,
        channels_filter={0},
        spacing=(1.0, 1.0, 1.0),
    )
    assert rows[0]["channel_name"] == ""


@pytest.mark.unit
def test_measure_compartment_intensities_upsamples_half_res_intensity(tmp_path):
    """Half-res intensity must be replicated onto full-res mask and stats computed."""
    import numpy as _np
    import tifffile as _tf

    from bfs2.plugins.plugin_spheroid_thickness import _measure_compartment_intensities

    # Full-res cell mask (2,4,4) with one cell-id=1 in basal_only class.
    cell_mask = _np.zeros((2, 4, 4), dtype=_np.int32)
    cell_mask[:, 0:2, 0:2] = 1  # cell 1 occupies an 2×2×2 block (8 voxels full-res)
    all_cell_rows = [{"cell_id": 1, "colony_id": 5, "interface_class": "basal_only"}]

    # Half-res intensity (1,2,2) with constant value 7. Upsampled to (2,4,4) → 8 voxels of 7.
    intensity = _np.full((1, 2, 2), 7.0, dtype=_np.float32)
    labels = tmp_path / "segmented" / "expt_S0_C0_T0001_cp_masks.tif"
    intensity_path = tmp_path / "preprocessed" / "BROffsetCorrected_Crop" / "expt_S0_C0_T0001.tif"
    labels.parent.mkdir(parents=True)
    intensity_path.parent.mkdir(parents=True)
    _tf.imwrite(str(intensity_path), intensity)

    rows = _measure_compartment_intensities(
        cell_mask=cell_mask,
        all_cell_rows=all_cell_rows,
        labels_path=str(labels),
        intensity_dir=intensity_path.parent,
        channels_filter={0},
        spacing=(1.0, 1.0, 1.0),
    )
    basal_rows = [r for r in rows if r["compartment_class"] == 1 and r["colony_id"] == 5]
    assert len(basal_rows) == 1
    assert basal_rows[0]["int_mean"] == 7.0
    assert basal_rows[0]["voxels"] == 8  # full-res count after kron upsample


@pytest.mark.unit
def test_measure_compartment_intensities_rejects_non_integer_factor(tmp_path, caplog):
    import logging

    import numpy as _np
    import tifffile as _tf

    from bfs2.plugins.plugin_spheroid_thickness import _measure_compartment_intensities

    cell_mask = _np.zeros((10, 10, 10), dtype=_np.int32)
    cell_mask[0:5, 0:5, 0:5] = 1
    all_cell_rows = [{"cell_id": 1, "colony_id": 1, "interface_class": "basal_only"}]

    intensity = _np.full((3, 3, 3), 1.0, dtype=_np.float32)
    labels = tmp_path / "segmented" / "expt_S0_C0_T0001_cp_masks.tif"
    intensity_path = tmp_path / "preprocessed" / "BROffsetCorrected_Crop" / "expt_S0_C0_T0001.tif"
    labels.parent.mkdir(parents=True)
    intensity_path.parent.mkdir(parents=True)
    _tf.imwrite(str(intensity_path), intensity)

    with caplog.at_level(logging.WARNING, logger="bfs2_plugin_plugin_spheroid_thickness"):
        rows = _measure_compartment_intensities(
            cell_mask=cell_mask,
            all_cell_rows=all_cell_rows,
            labels_path=str(labels),
            intensity_dir=intensity_path.parent,
            channels_filter={0},
            spacing=(1.0, 1.0, 1.0),
        )
    assert rows == []
    assert any("not an integer multiple" in rec.message for rec in caplog.records)
