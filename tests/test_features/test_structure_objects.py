"""Structure masks in segmented/<input>_<engine>/ and the per-structure-object table."""

from __future__ import annotations

import os
import shutil
import time

import numpy as np
import pandas as pd
import pytest
import tifffile

from bfs2.features.structure_features import (
    discover_structure_masks,
    measure_structure_for_scene,
    structure_scene_dirs,
)
from bfs2.segmentation.structure_segmentation import structure_output_dir

pytestmark = pytest.mark.unit


def _write(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(path), np.asarray(arr))
    return path


# --------------------------------------------------------------------------
# Writers: segmented/<preprocessing folder>_<engine>/<scene>
# --------------------------------------------------------------------------


def test_structure_output_dir_scene_folder_maps_to_input_named_folder(tmp_path):
    src = tmp_path / "proj" / "preprocessed" / "BROffsetCorrected_AttenuationCorrected_Denoised_Crop" / "S0"
    assert structure_output_dir(src, "MegaSeg") == (
        tmp_path / "proj" / "segmented" / "BROffsetCorrected_AttenuationCorrected_Denoised_Crop_megaseg" / "S0"
    )


def test_structure_output_dir_without_scene_folder_has_no_scene_level(tmp_path):
    src = tmp_path / "proj" / "preprocessed" / "Raw"
    assert structure_output_dir(src, "nellie") == tmp_path / "proj" / "segmented" / "Raw_nellie"


def test_structure_output_dir_outside_preprocessed_raises(tmp_path):
    with pytest.raises(ValueError, match="preprocessed"):
        structure_output_dir(tmp_path / "somewhere" / "S0", "nellie")


# --------------------------------------------------------------------------
# Reader: which folder the features step takes structure masks from
# --------------------------------------------------------------------------


def test_structure_scene_dirs_prefers_configured_input_then_newest(tmp_path):
    seg = tmp_path / "segmented"
    old_pref = seg / "BROffsetCorrected_Crop_megaseg" / "S0"
    newer = seg / "Raw_Crop_megaseg" / "S0"
    nellie = seg / "Raw_nellie" / "S0"
    for d in (old_pref, newer, nellie):
        d.mkdir(parents=True)
    (seg / "LabelFree_Crop_3d_flows" / "S0").mkdir(parents=True)  # a Cellpose folder, not structure
    past = time.time() - 100
    os.utime(old_pref, (past, past))

    assert structure_scene_dirs(seg, "S0", "BROffsetCorrected") == [old_pref, newer, nellie]
    assert structure_scene_dirs(seg, "S0", None) == [newer, old_pref, nellie]


def test_discover_structure_masks_takes_each_method_from_one_folder(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    _write(first / "s_C1_T1_megaseg_masks.tif", np.zeros((1, 2, 2), np.uint8))
    _write(second / "s_C1_T2_megaseg_masks.tif", np.zeros((1, 2, 2), np.uint8))
    _write(second / "s_C1_T1_nellie_masks.tif", np.zeros((1, 2, 2), np.uint16))

    found = discover_structure_masks([first, second])

    assert set(found["megaseg"]) == {(1, 1)}, "the second folder's megaseg T2 must not be mixed in"
    assert set(found["nellie"]) == {(1, 1)}


# --------------------------------------------------------------------------
# Per-structure-object table and per-compartment aggregates
# --------------------------------------------------------------------------


def _scene(tmp_path, struct, *, intensity=None):
    comp = np.zeros((4, 12, 12), np.uint16)
    comp[:, :6, :] = 1
    comp[:, 6:, :] = 2
    _write(tmp_path / "comp" / "s_T1_cp_masks.tif", comp)
    _write(tmp_path / "struct" / "s_C1_T1_megaseg_masks.tif", struct)
    if intensity is not None:
        _write(tmp_path / "raw" / "s_C1_T1.tif", intensity)
    (tmp_path / "raw").mkdir(exist_ok=True)


def _measure(tmp_path, **kw):
    return measure_structure_for_scene(
        "S0",
        tmp_path / "struct",
        {"nuclei": tmp_path / "comp"},
        {"nuclei": "*_cp_masks*.tif"},
        tmp_path / "raw",
        **kw,
    )


def test_objects_table_one_row_per_instance_with_shape_intensity_and_owner(tmp_path):
    struct = np.zeros((4, 12, 12), np.uint8)
    struct[0:2, 1:3, 1:3] = 1  # 2x2x2 cube in nucleus 1
    struct[1, 8, 2:6] = 1  # 1x1x4 rod in nucleus 2
    intensity = np.full(struct.shape, 10, np.uint16)
    intensity[0, 1:3, 1:3] = 100
    intensity[1, 1:3, 1:3] = 300
    intensity[1, 8, 2:6] = [1, 2, 3, 10]
    _scene(tmp_path, struct, intensity=intensity)

    objects = _measure(tmp_path, voxel_xy_um=0.5, voxel_z_um=1.0).objects.set_index("structure_id")

    assert list(objects.index) == [1, 2]
    assert set(objects["method"]) == {"megaseg"} and set(objects["channel"]) == {1}
    cube, rod = objects.loc[1], objects.loc[2]
    assert cube["volume_voxels"] == 8
    assert cube["volume_um3"] == pytest.approx(2.0)  # 1 x 1 x 2 um
    assert cube["surface_area_um2"] == pytest.approx(10.0)  # 2 z-faces of 1 + 4 sides of 2
    assert cube["extent"] == pytest.approx(1.0)
    assert (cube["centroid_z_px"], cube["centroid_y_px"], cube["centroid_x_px"]) == (0.5, 1.5, 1.5)
    assert cube["elongation"] == pytest.approx(2.0)  # z spread 1 um vs xy 0.5 um
    assert cube["sphericity"] == pytest.approx(np.pi ** (1 / 3) * 12 ** (2 / 3) / 10)
    assert (cube["int_mean"], cube["int_min"], cube["int_max"], cube["int_sum"]) == (200, 100, 300, 1600)
    assert cube["int_median"] == pytest.approx(200)
    assert cube["parent_nuclei_id"] == 1 and cube["nuclei_overlap_frac"] == 1.0
    assert rod["bbox_x_px"] == 4 and np.isnan(rod["elongation"]), "a one-voxel-thick rod has no minor axis"
    assert rod["int_median"] == pytest.approx(2.5)
    assert rod["parent_nuclei_id"] == 2


def test_intensity_comes_from_the_image_the_structure_was_segmented_from(tmp_path, caplog):
    """Tom20: the features raw folder was label-free (C2/C3 only), so every structure intensity was dropped.

    Masks in segmented/<input>_<engine>/<scene> read the structure channel from preprocessed/<input>/<scene>;
    a mask whose source image is missing keeps its other metrics, borrows no other image, and says why.
    """
    proj = tmp_path / "proj"
    comp = np.zeros((4, 12, 12), np.uint16)
    comp[:, :6, :] = 1
    _write(proj / "segmented" / "LabelFree_Crop_3d_flows" / "S0" / "S0_C2_T1_cp_masks.tif", comp)
    struct = np.zeros((4, 12, 12), np.uint8)
    struct[0:2, 1:3, 1:3] = 1
    engine = proj / "segmented" / "Denoised_Crop_megaseg" / "S0"
    _write(engine / "S0_C1_T1_megaseg_masks.tif", struct)
    _write(proj / "preprocessed" / "Denoised_Crop" / "S0" / "S0_C1_T1.tif", np.full(struct.shape, 7, np.uint16))
    label_free = proj / "preprocessed" / "LabelFree_Crop" / "S0"
    _write(label_free / "S0_C2_T1.tif", np.zeros(struct.shape, np.uint16))

    def measure():
        return measure_structure_for_scene(
            "S0",
            engine,
            {"nuclei": proj / "segmented" / "LabelFree_Crop_3d_flows" / "S0"},
            {"nuclei": "*_C2_*_cp_masks*.tif"},
            label_free,
            voxel_xy_um=0.5,
            voxel_z_um=1.0,
        )

    tables = measure()
    assert tables.objects.loc[0, "int_mean"] == 7
    assert tables.compartments.set_index("object_id").loc[1, "struct_megaseg_C1_int_mean_nuclei"] == 7

    # The mask's own source is gone and the features raw folder has a same-shaped C1: it must not be borrowed.
    shutil.rmtree(proj / "preprocessed" / "Denoised_Crop")
    _write(label_free / "S0_C1_T1.tif", np.full(struct.shape, 99, np.uint16))
    tables = measure()
    assert "int_mean" not in tables.objects and tables.objects.loc[0, "volume_voxels"] == 8
    assert "No C1 image for megaseg structure masks" in caplog.text


def test_tracked_structure_objects_carry_track_and_lineage_ids(tmp_path, caplog):
    """Per-object rows take track_id / lineage_id from the tracking lookup table; specks stay empty.

    A lookup table naming objects the masks do not have was made from other masks: no track columns.
    """
    from bfs2.segmentation.structure_segmentation import structure_tracked_dir
    from bfs2.segmentation.structure_tracking import track_structure_series

    proj = tmp_path / "proj"
    masks = proj / "segmented" / "Denoised_nellie_organelle" / "S0"
    comp = np.ones((1, 4, 16), np.uint16)
    _write(proj / "segmented" / "LabelFree_3d_flows" / "S0" / "S0_C2_T1_cp_masks.tif", comp)
    _write(proj / "segmented" / "LabelFree_3d_flows" / "S0" / "S0_C2_T2_cp_masks.tif", comp)
    for t, objects in ((1, [(1, 0, 10)]), (2, [(1, 0, 6), (2, 7, 10), (3, 12, 13)])):
        f = np.zeros((1, 4, 16), np.uint16)
        for label, x0, x1 in objects:
            f[0, 1, x0:x1] = label
        _write(masks / f"S0_C1_T{t}_nellie_organelle_masks.tif", f)
    # Object 3 (1 voxel) is below the 2-voxel tracking floor.
    track_structure_series(
        sorted(masks.glob("*.tif")),
        structure_tracked_dir(masks, 1),
        scene_id="S0",
        voxel_xy_um=1.0,
        voxel_z_um=1.0,
        frame_interval_min=1.0,
        min_volume_um3=2.0,
    )

    def objects():
        return measure_structure_for_scene(
            "S0",
            masks,
            {"nuclei": proj / "segmented" / "LabelFree_3d_flows" / "S0"},
            {"nuclei": "*_cp_masks*.tif"},
            tmp_path / "raw",
            voxel_xy_um=1.0,
            voxel_z_um=1.0,
        ).objects.set_index(["timepoint", "structure_id"])

    got = objects()
    assert got.loc[(2, 1), "track_id"] == 1 and got.loc[(2, 1), "lineage_id"] == 1
    assert got.loc[(2, 2), "track_id"] == 2 and got.loc[(2, 2), "lineage_id"] == 1, "a split piece keeps the lineage"
    assert pd.isna(got.loc[(2, 3), "track_id"]), "an untracked speck has no track"

    # Re-segmented without re-tracking: T2 lost object 2, which the lookup table still lists.
    f = np.zeros((1, 4, 16), np.uint16)
    f[0, 1, 0:10] = 1
    _write(masks / "S0_C1_T2_nellie_organelle_masks.tif", f)
    got = objects()
    assert "track_id" not in got.columns or pd.isna(got.loc[(2, 1), "track_id"])
    assert "made from other masks" in caplog.text

    # Re-segmented with the SAME ids for different objects (Nellie numbers every frame from 1): ids alone
    # would pass; the moved centroids do not.
    caplog.clear()
    f = np.zeros((1, 4, 16), np.uint16)
    f[0, 1, 8:14] = 1
    f[0, 1, 0:3] = 2
    f[0, 1, 15] = 3
    _write(masks / "S0_C1_T2_nellie_organelle_masks.tif", f)
    got = objects()
    assert "track_id" not in got.columns or pd.isna(got.loc[(2, 1), "track_id"])
    assert "made from other masks" in caplog.text


def _lut(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["scene_id", "timepoint", "object_id", "track_id", "parent_id", "lineage_id"]).to_csv(
        path, index=False
    )
    return path


def test_relink_rewrites_one_scenes_track_columns_in_existing_tables(tmp_path):
    """Tracking after features: the per-object table takes the new tracks; other scenes and files are untouched."""
    from bfs2.features.structure_features import relink_structure_tracks

    feats = tmp_path / "features"
    feats.mkdir()
    table = feats / "features_structure_nellie_organelle_C1.csv"
    pd.DataFrame(
        {
            "scene_id": ["S0", "S0", "S0", "S1"],
            "timepoint": [1, 1, 2, 1],
            "object_id": [1, 2, 1, 1],
            "volume_um3": [1.0, 0.05, 1.1, 2.0],
            "track_id": [9, 9, 9, 7],  # from an older tracking run
            "lineage_id": [9, 9, 9, 7],
        }
    ).to_csv(table, index=False)
    lookalike = feats / "features_S0_split_structure_nellie_organelle_C1.csv"  # a per-scene split, not a table
    lookalike.write_text("scene_id,timepoint,object_id\nS0,1,1\n")
    lut = _lut(tmp_path / "lut.csv", [("S0", 1, 1, 1, 0, 1), ("S0", 2, 1, 3, 0, 1)])  # object 2 is a speck

    assert relink_structure_tracks(tmp_path, "nellie_organelle", 1, "S0", lut) == [table]

    got = pd.read_csv(table, dtype={"track_id": "Int64", "lineage_id": "Int64"})
    assert list(got["track_id"]) == [1, pd.NA, 3, 7] and list(got["lineage_id"]) == [1, pd.NA, 1, 7]
    assert list(got["volume_um3"]) == [1.0, 0.05, 1.1, 2.0]
    assert lookalike.read_text() == "scene_id,timepoint,object_id\nS0,1,1\n"


def test_relink_refuses_reused_ids_that_are_other_objects(tmp_path, caplog):
    """Nellie numbers every frame from 1: masks re-segmented after features reuse the table's ids for new objects.

    Seen on Tom20: tracking relinked the previous run's 172,225 rows because every new id existed in the old
    table. The centroids in track_events.csv tell the two apart.
    """
    from bfs2.features.structure_features import relink_structure_tracks

    feats = tmp_path / "features"
    feats.mkdir()
    table = feats / "features_structure_nellie_organelle_C1.csv"
    old = "scene_id,timepoint,object_id,centroid_z_um,centroid_y_um,centroid_x_um\nS0,1,1,1.0,2.0,3.0\nS0,1,2,1.0,9.0,9.0\n"
    table.write_text(old)
    lut = _lut(tmp_path / "tracked" / "lut.csv", [("S0", 1, 1, 1, 0, 1)])
    events = tmp_path / "tracked" / "track_events.csv"
    events.write_text("timepoint,object_id,centroid_z_um,centroid_y_um,centroid_x_um\n1,1,1.0,5.0,3.0\n")  # 3 um away

    assert relink_structure_tracks(tmp_path, "nellie_organelle", 1, "S0", lut) == []
    assert table.read_text() == old and "re-run features to relink it" in caplog.text

    events.write_text("timepoint,object_id,centroid_z_um,centroid_y_um,centroid_x_um\n1,1,1.0,2.0,3.0\n")
    assert relink_structure_tracks(tmp_path, "nellie_organelle", 1, "S0", lut) == [table], "same object: relinked"


def test_relink_leaves_a_table_measured_on_other_masks_alone(tmp_path, caplog):
    from bfs2.features.structure_features import relink_structure_tracks

    feats = tmp_path / "features"
    feats.mkdir()
    table = feats / "features_structure_nellie_branch_C1.csv"
    table.write_text("scene_id,timepoint,object_id,volume_um3\nS0,1,1,1.0\n")
    lut = _lut(tmp_path / "lut.csv", [("S0", 1, 1, 1, 0, 1), ("S0", 1, 5, 2, 1, 1)])  # object 5 is not in the table

    assert relink_structure_tracks(tmp_path, "nellie_branch", 1, "S0", lut) == []
    assert table.read_text() == "scene_id,timepoint,object_id,volume_um3\nS0,1,1,1.0\n"
    assert "re-run features to relink it" in caplog.text


def test_compartment_row_aggregates_owned_objects_and_leaves_owner_less_rows_nan(tmp_path):
    struct = np.zeros((4, 12, 12), np.uint8)
    struct[0, 1, 1] = 1  # 1 voxel
    struct[0, 3, 3:6] = 1  # 3 voxels
    _scene(tmp_path, struct, intensity=np.full(struct.shape, 7, np.uint16))

    df = _measure(tmp_path, voxel_xy_um=1.0, voxel_z_um=1.0).compartments.set_index("object_id")

    p = "struct_megaseg_C1_"
    one, two = df.loc[1], df.loc[2]
    assert one[f"{p}n_objects_nuclei"] == 2
    assert one[f"{p}vol_voxels_nuclei"] == 4
    assert one[f"{p}obj_vol_sum_um3_nuclei"] == pytest.approx(4.0)
    assert one[f"{p}obj_vol_max_um3_nuclei"] == pytest.approx(3.0)
    assert one[f"{p}obj_vol_std_um3_nuclei"] == pytest.approx(1.0)
    assert one[f"{p}obj_int_mean_mean_nuclei"] == pytest.approx(7.0)
    assert one[f"{p}int_sum_nuclei"] == pytest.approx(28.0)
    assert two[f"{p}n_objects_nuclei"] == 0 and two[f"{p}vol_voxels_nuclei"] == 0
    assert np.isnan(two[f"{p}obj_vol_mean_um3_nuclei"]), "no objects -> no mean, not a fake 0"


# A real SubCellSeg TOM20 object (T92, object 333): one voxel thick in y, spread over
# 3 z-planes and 11 x-columns. At z 68-70, y 100 the uncentred covariance gave it
# minor_axis 8e-9 um and elongation 2.4e8; at the origin it gave 0 and nan.
_FLAT_IN_Y = np.array(
    [
        [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
    ],
    bool,
)


def _flat_in_y_props(z0, y0):
    from bfs2.features.structure_features import _object_props

    inst = np.zeros((z0 + 4, y0 + 5, 12), np.uint16)
    inst[z0 : z0 + 3, y0, 0:11][_FLAT_IN_Y] = 1
    inst[z0 : z0 + 3, y0 + 2 : y0 + 5, 2:9] = 2  # a solid block, for contrast
    return _object_props(inst, None, voxel_xy_um=0.1625, voxel_z_um=0.3)


@pytest.mark.parametrize(("z0", "y0"), [(0, 0), (68, 100)])
def test_flat_object_has_no_minor_axis_wherever_it_sits(z0, y0):
    props = _flat_in_y_props(z0, y0)

    flat, block = props.loc[1], props.loc[2]
    assert flat["minor_axis_um"] == 0.0
    assert np.isnan(flat["elongation"]), "a one-voxel-thick object has no minor axis"
    assert flat["major_axis_um"] > 0
    assert np.isfinite(block["elongation"]) and 1.0 < block["elongation"] < 10.0


def test_object_shape_does_not_depend_on_where_it_sits():
    cols = ["major_axis_um", "minor_axis_um", "elongation"]
    near, far = _flat_in_y_props(0, 0), _flat_in_y_props(68, 100)
    np.testing.assert_allclose(near.loc[2, cols].to_numpy(float), far.loc[2, cols].to_numpy(float), rtol=1e-9)
    np.testing.assert_allclose(near.loc[1, cols[:2]].to_numpy(float), far.loc[1, cols[:2]].to_numpy(float), rtol=1e-9)


def test_uncalibrated_scene_omits_physical_shape_columns(tmp_path):
    struct = np.zeros((4, 12, 12), np.uint8)
    struct[0, 1, 1:3] = 1
    _scene(tmp_path, struct)

    tables = _measure(tmp_path, measure_intensity=False)

    assert "volume_voxels" in tables.objects and "volume_um3" not in tables.objects
    assert "sphericity" not in tables.objects
    assert not any("_obj_vol_" in c for c in tables.compartments.columns)


def test_measure_instances_off_gives_no_objects_table(tmp_path):
    struct = np.zeros((4, 12, 12), np.uint8)
    struct[0, 1, 1:3] = 1
    _scene(tmp_path, struct)

    tables = _measure(tmp_path, measure_instances=False)

    assert tables.objects.empty
    assert "struct_megaseg_C1_vol_voxels_nuclei" in tables.compartments


# --------------------------------------------------------------------------
# Features step: new layout end to end, and the objects table on disk
# --------------------------------------------------------------------------


def _gpu_stage_feeding(scene, frame):
    """A GPU feature stage that hands ``frame`` to its sink (the per-timepoint part store), as the real one does."""

    def run(**kw):
        kw["sink"](0, scene, "nuclei", 1, frame)
        return {}, []

    return run


def test_feature_pipeline_reads_input_named_structure_folder_and_writes_objects_table(tmp_path, monkeypatch):
    from bfs2.features import batch_processor as bp

    scene = "plate_S0"
    seg = tmp_path / "segmented" / "LabelFree_Crop_3d_flows" / scene
    raw = tmp_path / "preprocessed" / "BROffsetCorrected_Crop" / scene
    struct_dir = tmp_path / "segmented" / "BROffsetCorrected_Crop_megaseg" / scene
    nuc = np.zeros((2, 8, 8), np.uint16)
    nuc[:, :4, :] = 1
    nuc[:, 4:, :] = 2
    struct = np.zeros((2, 8, 8), np.uint8)
    struct[0, 1, 1:3] = 1
    _write(seg / f"{scene}_C0_T0001_cp_masks.tif", nuc)
    _write(raw / f"{scene}_C1_T0001.tif", np.full(nuc.shape, 5, np.uint16))
    _write(struct_dir / f"{scene}_C1_T0001_megaseg_masks.tif", struct)

    base = pd.DataFrame({"scene_id": [scene, scene], "timepoint": [1, 1], "object_id": [1, 2]})
    monkeypatch.setattr(bp, "_run_gpu_features_flat", _gpu_stage_feeding(scene, base))

    result = bp.run_feature_extraction_pipeline(
        masks_dir=seg.parent,
        raw_dir=raw.parent,
        output_dir=tmp_path / "features",
        channels=["1"],
        use_gpu=False,
        params={"voxel_xy_um": 1.0, "voxel_z_um": 1.0, "seg_structure_input_source": "Black Ref Subtracted"},
    )

    main = pd.read_csv(result["output_path"]).set_index("object_id")
    assert main.loc[1, "struct_megaseg_C1_n_objects_nuclei"] == 1
    assert main.loc[2, "struct_megaseg_C1_n_objects_nuclei"] == 0
    objects = pd.read_csv(bp.structure_table_path(result["output_path"], "megaseg", 1))
    assert list(objects.columns[:3]) == ["scene_id", "timepoint", "object_id"], "keyed like the nuclei table"
    assert "method" not in objects and "channel" not in objects, "one engine and channel per table"
    assert list(objects["object_id"]) == [1]
    assert objects.loc[0, "parent_nuclei_id"] == 1 and objects.loc[0, "volume_um3"] == 2.0


def _objects(scene, tp, ids, *, method="megaseg", channel=1):
    return pd.DataFrame(
        {
            "scene_id": scene,
            "timepoint": tp,
            "method": method,
            "channel": channel,
            "structure_id": ids,
            "volume_voxels": [9] * len(ids),
        }
    )


def test_write_structure_object_tables_one_table_per_engine_and_channel(tmp_path):
    from bfs2.features.batch_processor import structure_table_path, write_structure_object_tables

    out = tmp_path / "X_features.csv"
    objects = pd.concat([_objects("S0", 1, [1, 2]), _objects("S0", 1, [7], method="nellie_organelle", channel=2)])

    written = write_structure_object_tables(out, objects, {("S0", 1)}, retain_existing=False)

    assert [p.name for p in written] == [
        "X_features_structure_megaseg_C1.csv",
        "X_features_structure_nellie_organelle_C2.csv",
    ]
    meg = pd.read_csv(structure_table_path(out, "megaseg", 1))
    assert list(meg.columns) == ["scene_id", "timepoint", "object_id", "volume_voxels"]
    assert list(meg["object_id"]) == [1, 2]


def test_an_untracked_engines_table_has_no_empty_track_columns(tmp_path):
    """MegaSeg is never tracked; sharing a frame with tracked Nellie rows must not give it empty track columns."""
    from bfs2.features.batch_processor import structure_table_path, write_structure_object_tables

    out = tmp_path / "features.csv"
    objects = pd.DataFrame(
        {
            "scene_id": ["S0", "S0"],
            "timepoint": [1, 1],
            "method": ["nellie_organelle", "megaseg"],
            "channel": [1, 1],
            "structure_id": [1, 1],
            "track_id": pd.array([4, pd.NA], dtype="Int64"),
            "lineage_id": pd.array([4, pd.NA], dtype="Int64"),
        }
    )
    write_structure_object_tables(out, objects, {("S0", 1)}, retain_existing=False)

    assert "track_id" in pd.read_csv(structure_table_path(out, "nellie_organelle", 1)).columns
    megaseg = pd.read_csv(structure_table_path(out, "megaseg", 1))
    assert "track_id" not in megaseg.columns and "lineage_id" not in megaseg.columns

    # An older MegaSeg table that still carries empty track columns, whose rows are retained, does not bring them back.
    old = structure_table_path(out, "megaseg", 1)
    pd.DataFrame(
        {"scene_id": ["S0"], "timepoint": [2], "object_id": [5], "track_id": [pd.NA], "lineage_id": [pd.NA]}
    ).to_csv(old, index=False)
    write_structure_object_tables(out, objects, {("S0", 1)}, retain_existing=True)
    megaseg = pd.read_csv(old)
    assert list(megaseg["timepoint"]) == [1, 2] and "track_id" not in megaseg.columns


def test_write_structure_object_tables_keeps_skipped_timepoints_and_replaces_remeasured(tmp_path):
    from bfs2.features.batch_processor import structure_table_path, write_structure_object_tables

    out = tmp_path / "X_features.csv"
    first = pd.concat([_objects("S0", 1, [1, 2]), _objects("S0", 2, [1]), _objects("S0", 3, [4])])
    write_structure_object_tables(out, first, {("S0", 1), ("S0", 2), ("S0", 3)}, retain_existing=False)

    # T2 re-measured with three objects, T3 re-measured with none, T1 skipped.
    write_structure_object_tables(out, _objects("S0", 2, [1, 2, 3]), {("S0", 2), ("S0", 3)}, retain_existing=True)

    got = pd.read_csv(structure_table_path(out, "megaseg", 1))
    assert list(zip(got["timepoint"], got["object_id"], strict=True)) == [(1, 1), (1, 2), (2, 1), (2, 2), (2, 3)]


@pytest.mark.parametrize("new_ids", [[1], []], ids=["new_rows", "no_new_rows"])
def test_write_structure_object_tables_unreadable_prior_table_is_left_alone(tmp_path, new_ids):
    """A prior table that cannot be read raises instead of being overwritten (or removed) without its kept rows."""
    from bfs2.features.batch_processor import structure_table_path, write_structure_object_tables

    out = tmp_path / "X_features.csv"
    prior = structure_table_path(out, "megaseg", 1)
    prior.write_bytes(b"")  # pd.read_csv: "No columns to parse from file"
    objects = _objects("S0", 2, new_ids) if new_ids else pd.DataFrame()

    with pytest.raises(RuntimeError, match=prior.name):
        write_structure_object_tables(out, objects, {("S0", 2)}, retain_existing=True)

    assert prior.exists() and prior.read_bytes() == b""


def test_write_structure_object_tables_removes_tables_left_empty_and_the_old_combined_table(tmp_path):
    from bfs2.features.batch_processor import structure_table_path, write_structure_object_tables

    out = tmp_path / "X_features.csv"
    write_structure_object_tables(out, _objects("S0", 1, [1]), {("S0", 1)}, retain_existing=False)
    legacy = tmp_path / "X_features_structure_objects.csv"
    legacy.write_text("old\n")

    written = write_structure_object_tables(out, pd.DataFrame(), {("S0", 1)}, retain_existing=False)

    assert written == [] and not structure_table_path(out, "megaseg", 1).exists() and not legacy.exists()


def test_nellie_mask_with_only_label_one_is_not_relabelled(tmp_path):
    """Nellie labels are instances as written: two disjoint pieces of label 1 stay ONE object."""
    comp = np.zeros((4, 12, 12), np.uint16)
    comp[:, :6, :] = 1
    _write(tmp_path / "comp" / "s_T1_cp_masks.tif", comp)
    struct = np.zeros((4, 12, 12), np.uint16)
    struct[0, 1, 1] = 1
    struct[0, 4, 4] = 1
    _write(tmp_path / "struct" / "s_C1_T1_nellie_masks.tif", struct)
    (tmp_path / "raw").mkdir()

    objects = _measure(tmp_path, measure_intensity=False).objects

    assert list(objects["structure_id"]) == [1]
    assert objects.loc[0, "volume_voxels"] == 2


# --------------------------------------------------------------------------
# Nellie: organelle and branch masks, tracks, Nellie's own feature tables
# --------------------------------------------------------------------------


def test_nellie_organelle_and_branch_masks_are_measured_as_separate_methods(tmp_path):
    comp = np.zeros((2, 8, 8), np.uint16)
    comp[:, :4, :] = 1
    _write(tmp_path / "comp" / "s_T1_cp_masks.tif", comp)
    organelle = np.zeros((2, 8, 8), np.uint16)
    organelle[0, 1, 1:4] = 5
    branch = np.zeros((2, 8, 8), np.uint16)
    branch[0, 1, 1:2] = 1
    branch[0, 1, 2:4] = 2
    _write(tmp_path / "org" / "s_C1_T1_nellie_organelle_masks.tif", organelle)
    _write(tmp_path / "br" / "s_C1_T1_nellie_branch_masks.tif", branch)
    (tmp_path / "raw").mkdir()

    tables = measure_structure_for_scene(
        "S0",
        [tmp_path / "org", tmp_path / "br"],
        {"nuclei": tmp_path / "comp"},
        {"nuclei": "*_cp_masks*.tif"},
        tmp_path / "raw",
        measure_intensity=False,
    )

    row = tables.compartments.set_index("object_id").loc[1]
    assert row["struct_nellie_organelle_C1_n_objects_nuclei"] == 1
    assert row["struct_nellie_branch_C1_n_objects_nuclei"] == 2
    assert sorted(tables.objects["method"].unique()) == ["nellie_branch", "nellie_organelle"]


def test_collect_nellie_feature_tables_prepends_scene_and_source(tmp_path):
    from bfs2.features.structure_features import collect_nellie_feature_tables

    org = tmp_path / "org"
    org.mkdir()
    pd.DataFrame({"timepoint": [1, 2], "t": [0, 1], "label": [3, 4]}).to_csv(
        org / "S0_C1_nellie_features_organelles.csv", index=False
    )

    tables = collect_nellie_feature_tables([tmp_path / "empty", org], "S0")

    assert list(tables) == ["organelles"]
    assert list(tables["organelles"].columns[:2]) == ["scene_id", "source_table"]
    assert set(tables["organelles"]["scene_id"]) == {"S0"}


def test_write_nellie_feature_tables_writes_levels_and_removes_stale(tmp_path):
    from bfs2.features.batch_processor import write_nellie_feature_tables

    for scene in ("S0", "S1"):
        d = tmp_path / scene
        d.mkdir()
        pd.DataFrame({"t": [0], "label": [1]}).to_csv(d / f"{scene}_C1_nellie_features_organelles.csv", index=False)
    stale = tmp_path / "features_nellie_branches.csv"
    stale.write_text("old\n")

    written = write_nellie_feature_tables(
        tmp_path / "features.csv", [("S0", [tmp_path / "S0"]), ("S1", [tmp_path / "S1"])]
    )

    assert [p.name for p in written] == ["features_nellie_organelles.csv"]
    assert list(pd.read_csv(written[0])["scene_id"]) == ["S0", "S1"]
    assert not stale.exists()


def test_feature_pipeline_fails_when_the_objects_table_cannot_be_written(tmp_path, monkeypatch):
    """With skip-if-exists the main table would make the next run skip these rows for good."""
    from bfs2.features import batch_processor as bp

    scene = "plate_S0"
    seg = tmp_path / "segmented" / "LabelFree_Crop_3d_flows" / scene
    raw = tmp_path / "preprocessed" / "BROffsetCorrected_Crop" / scene
    nuc = np.ones((2, 8, 8), np.uint16)
    struct = np.zeros((2, 8, 8), np.uint8)
    struct[0, 1, 1:3] = 1
    _write(seg / f"{scene}_C0_T0001_cp_masks.tif", nuc)
    _write(raw / f"{scene}_C1_T0001.tif", np.full(nuc.shape, 5, np.uint16))
    _write(
        tmp_path / "segmented" / "BROffsetCorrected_Crop_megaseg" / scene / f"{scene}_C1_T0001_megaseg_masks.tif",
        struct,
    )
    base = pd.DataFrame({"scene_id": [scene], "timepoint": [1], "object_id": [1]})
    monkeypatch.setattr(bp, "_run_gpu_features_flat", _gpu_stage_feeding(scene, base))

    def broken(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(bp, "write_structure_object_tables", broken)

    with pytest.raises(RuntimeError, match="could not write the structure object tables"):
        bp.run_feature_extraction_pipeline(
            masks_dir=seg.parent,
            raw_dir=raw.parent,
            output_dir=tmp_path / "features",
            channels=["1"],
            use_gpu=False,
            params={"voxel_xy_um": 1.0, "voxel_z_um": 1.0},
        )


def test_write_structure_object_tables_leaves_look_alike_files_alone(tmp_path):
    """A per-scene split whose scene name fits the glob is not a structure table to reconcile or delete."""
    from bfs2.features.batch_processor import write_structure_object_tables

    out = tmp_path / "X_features.csv"
    lookalike = tmp_path / "X_features_structure_notanengine_C1.csv"
    lookalike.write_text("scene_id,timepoint,object_id\n")

    write_structure_object_tables(out, pd.DataFrame(), {("S0", 1)}, retain_existing=False)

    assert lookalike.exists()


@pytest.mark.parametrize(
    ("masks", "root"),
    [
        ("proj/segmented/LabelFree_Crop_3d_flows", "proj/segmented"),
        ("proj/tracked/LabelFree_Crop_3d_flows_tracked", "proj/segmented"),  # features on tracked masks
        ("proj/tracked/run1/LabelFree_Crop_3d_flows_tracked", "proj/segmented"),
        ("elsewhere/masks", "elsewhere"),
    ],
)
def test_structure_segmented_root_finds_the_projects_segmented_folder(tmp_path, masks, root):
    """Structure masks live under segmented/, also when the compartment masks are tracked ones."""
    from bfs2.features.batch_processor import structure_segmented_root

    assert structure_segmented_root(tmp_path / masks) == tmp_path / root


def test_compartment_loader_keeps_only_the_current_timepoint(tmp_path):
    """A scene's whole series of int64 masks would be tens of GB; only one timepoint may stay resident."""
    import gc
    import weakref

    from bfs2.features.structure_features import _load_compartment

    for tp in (1, 2):
        _write(tmp_path / f"s_T{tp}_cp_masks.tif", np.ones((2, 4, 4), np.uint16))
    load = _load_compartment(tmp_path, "*_cp_masks*.tif")

    first = weakref.ref(load(1)[0])
    assert load(1)[0] is first(), "the same timepoint is served from the cache"
    load(2)
    gc.collect()

    assert first() is None
