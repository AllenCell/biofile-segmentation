"""Plate site table + perturbation annotation join onto feature tables."""

from __future__ import annotations

import pandas as pd
import pytest

from bfs2.io import plate_metadata as pm

pytestmark = pytest.mark.unit

_PLATE = "110000293081"


def _sites_csv(tmp_path, wells=("A01", "A02")):
    rows = [
        {
            "scene_id": pm.site_scene_id(_PLATE, w, s),
            "Metadata_Source": "source_6",
            "Metadata_Batch": "b1",
            "Metadata_Plate": _PLATE,
            "Metadata_Well": w,
            "Metadata_Site": str(s),
            "channel_names": "DNA,ER",
        }
        for w in wells
        for s in (1, 2)
    ]
    path = tmp_path / "plate_sites.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _annotations(tmp_path, suffix=".parquet"):
    df = pd.DataFrame(
        {
            "Metadata_Source": ["source_6", "source_6", "source_6"],
            "Metadata_Batch": ["b1", "b1", "b1"],
            "Metadata_Plate": [_PLATE, _PLATE, "999"],
            "Metadata_Well": ["A1", "A02", "A01"],  # unpadded A1 must still meet A01
            "Metadata_JCP2022": ["JCP2022_043547", "JCP2022_033924", "JCP2022_x"],
            "Metadata_pert_type": ["trt", "control", "trt"],
            "target_list": ["GJA1|GJB4", None, "X"],
        }
    )
    path = tmp_path / f"wells{suffix}"
    if suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)
    return path


def _features(scenes, n=2):
    rows = [
        {"scene_id": sc, "timepoint": 1, "object_id": i, "gpu_C0_int_mean": float(i)}
        for sc in scenes
        for i in range(1, n + 1)
    ]
    return pd.DataFrame(rows)


@pytest.mark.parametrize(("well", "expected"), [("a1", "A01"), ("A01", "A01"), ("P24", "P24"), ("AF48", "AF48")])
def test_normalize_well_pads_columns(well, expected):
    assert pm.normalize_well(well) == expected


def test_normalize_well_leaves_non_wells_alone():
    assert pm.normalize_well(" Scene 3 ") == "Scene 3"
    assert pm.normalize_well(None) == ""


@pytest.mark.parametrize("suffix", [".parquet", ".csv"])
def test_attach_plate_metadata_puts_plate_and_annotation_on_every_row(tmp_path, suffix):
    sites = _sites_csv(tmp_path)
    plate = pm.load_plate_metadata(sites, _annotations(tmp_path), ["Metadata_JCP2022", "Metadata_pert_type"])
    table = tmp_path / f"features{suffix}"
    df = _features(pd.read_csv(sites)["scene_id"])
    df.to_parquet(table, index=False) if suffix == ".parquet" else df.to_csv(table, index=False)

    assert pm.attach_plate_metadata(table, plate) == 8

    out = pd.read_parquet(table) if suffix == ".parquet" else pd.read_csv(table, dtype={"Metadata_Plate": str})
    assert list(out.columns[:3]) == ["scene_id", "timepoint", "object_id"]
    assert list(out.columns[3:8]) == list(pm.PLATE_COLUMNS)
    assert list(out.columns[-1:]) == ["gpu_C0_int_mean"]
    assert out["Metadata_Plate"].tolist() == [_PLATE] * 8  # the barcode stays text
    a01 = out[out["Metadata_Well"] == "A01"]
    assert set(a01["Metadata_JCP2022"]) == {"JCP2022_043547"}
    assert set(out.loc[out["Metadata_Well"] == "A02", "Metadata_pert_type"]) == {"control"}
    assert "Metadata_channel_names" not in out.columns and "channel_names" not in out.columns


def test_attach_plate_metadata_is_idempotent(tmp_path):
    sites = _sites_csv(tmp_path)
    plate = pm.load_plate_metadata(sites, _annotations(tmp_path))
    table = tmp_path / "features.parquet"
    _features(pd.read_csv(sites)["scene_id"]).to_parquet(table, index=False)
    pm.attach_plate_metadata(table, plate)
    first = pd.read_parquet(table)
    pm.attach_plate_metadata(table, plate)
    pd.testing.assert_frame_equal(pd.read_parquet(table), first)


def test_annotation_columns_without_prefix_get_metadata_prefix(tmp_path):
    ann = pm.read_perturbation_annotations(_annotations(tmp_path))
    assert "Metadata_target_list" in ann.columns
    assert all(c.startswith("Metadata_") for c in ann.columns)


def test_annotation_unknown_column_raises(tmp_path):
    with pytest.raises(ValueError, match="not in"):
        pm.read_perturbation_annotations(_annotations(tmp_path), ["Metadata_compound"])


def test_annotation_conflicting_rows_for_one_well_raise_but_exact_duplicates_pass(tmp_path):
    df = pd.read_parquet(_annotations(tmp_path))
    dup_path = tmp_path / "dup.parquet"
    pd.concat([df, df.iloc[[0]]]).to_parquet(dup_path, index=False)
    assert len(pm.read_perturbation_annotations(dup_path)) == 3  # exact duplicate dropped
    clash = df.iloc[[0]].assign(Metadata_JCP2022="other")
    pd.concat([df, clash]).to_parquet(dup_path, index=False)
    with pytest.raises(ValueError, match="different rows for the same well"):
        pm.read_perturbation_annotations(dup_path)


def test_annotations_matching_no_scene_raise(tmp_path):
    sites = pm.read_plate_sites(_sites_csv(tmp_path, wells=("H12",)))
    with pytest.raises(ValueError, match="No scene's well matched"):
        pm.plate_metadata_frame(sites, pm.read_perturbation_annotations(_annotations(tmp_path)))


def test_attach_raises_when_no_feature_scene_is_in_the_site_table(tmp_path):
    plate = pm.load_plate_metadata(_sites_csv(tmp_path))
    table = tmp_path / "features.parquet"
    _features(["other_S0"]).to_parquet(table, index=False)
    with pytest.raises(ValueError, match="is in the site table"):
        pm.attach_plate_metadata(table, plate)


def test_attach_leaves_unmatched_scenes_blank(tmp_path):
    sites = _sites_csv(tmp_path)
    plate = pm.load_plate_metadata(sites)
    table = tmp_path / "features.parquet"
    _features([*pd.read_csv(sites)["scene_id"], "extra_S0"]).to_parquet(table, index=False)
    assert pm.attach_plate_metadata(table, plate) == 8
    out = pd.read_parquet(table)
    assert out.loc[out["scene_id"] == "extra_S0", "Metadata_Plate"].isna().all()


def test_read_plate_sites_from_filelist_derives_scene_ids(tmp_path):
    path = tmp_path / "filelist.csv"
    pd.DataFrame(
        {
            "path": [r"C:\data\3500008771_A1-Scene-01.czi", "/data/3500008771_A2-Scene-02.czi"],
            "scene_index": [0, 0],
            "Metadata_Plate": [3500008771, 3500008771],  # read as text, not int
            "Metadata_Well": ["A1", "A2"],
            "Metadata_Site": ["1", "2"],
        }
    ).to_csv(path, index=False)
    sites = pm.read_plate_sites(path)
    assert sites["scene_id"].tolist() == ["3500008771_A1-Scene-01_S0", "3500008771_A2-Scene-02_S0"]
    assert sites["Metadata_Well"].tolist() == ["A01", "A02"]
    assert sites["Metadata_Plate"].tolist() == ["3500008771", "3500008771"]


def test_read_plate_sites_rejects_tables_it_cannot_key(tmp_path):
    path = tmp_path / "x.csv"
    pd.DataFrame({"Metadata_Plate": ["p"], "Metadata_Well": ["A01"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="scene_id"):
        pm.read_plate_sites(path)
    pd.DataFrame({"scene_id": ["s"], "Metadata_Well": ["A01"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Metadata_Plate"):
        pm.read_plate_sites(path)


def test_read_plate_sites_conflicting_scene_raises(tmp_path):
    path = tmp_path / "x.csv"
    pd.DataFrame({"scene_id": ["s", "s"], "Metadata_Plate": ["p", "p"], "Metadata_Well": ["A01", "A02"]}).to_csv(
        path, index=False
    )
    with pytest.raises(ValueError, match="conflicting"):
        pm.read_plate_sites(path)


def test_batch_join_skipped_when_sites_have_no_batch(tmp_path):
    path = tmp_path / "sites.csv"
    pd.DataFrame(
        {"scene_id": ["s1"], "Metadata_Batch": [None], "Metadata_Plate": [_PLATE], "Metadata_Well": ["A02"]}
    ).to_csv(path, index=False)
    plate = pm.load_plate_metadata(path, _annotations(tmp_path))
    assert plate.loc[0, "Metadata_JCP2022"] == "JCP2022_033924"


def test_normalize_well_na_is_blank_and_na_wells_stay_na(tmp_path):
    assert pm.normalize_well(pd.NA) == ""
    path = tmp_path / "s.csv"
    pd.DataFrame({"scene_id": ["a", "b"], "Metadata_Plate": ["p", "p"], "Metadata_Well": ["A1", None]}).to_csv(
        path, index=False
    )
    wells = pm.read_plate_sites(path)["Metadata_Well"]
    assert wells.iloc[0] == "A01" and pd.isna(wells.iloc[1])  # never the text '<NA>'


def test_parquet_float_barcode_reads_without_a_decimal(tmp_path):
    path = tmp_path / "wells.parquet"
    pd.DataFrame(
        {"Metadata_Plate": [110000293081.0, None], "Metadata_Well": ["A01", "A02"], "Metadata_dose": [0.5, 1.0]}
    ).to_parquet(path, index=False)
    ann = pm.read_perturbation_annotations(path)
    assert ann["Metadata_Plate"].iloc[0] == "110000293081"
    assert ann["Metadata_dose"].tolist() == ["0.5", "1.0"]  # real fractions untouched


def test_attach_streams_in_chunks_and_keeps_source_dtypes(tmp_path, monkeypatch):
    monkeypatch.setattr(pm, "_CHUNK_ROWS", 3)  # 8 rows -> three chunks
    sites = _sites_csv(tmp_path)
    plate = pm.load_plate_metadata(sites, _annotations(tmp_path))
    table = tmp_path / "features.parquet"
    df = _features(pd.read_csv(sites)["scene_id"])
    df["count"] = pd.array(range(8), dtype="int64")
    df.to_parquet(table, index=False)
    assert pm.attach_plate_metadata(table, plate) == 8
    out = pd.read_parquet(table)
    assert len(out) == 8 and out["count"].dtype == "int64"
    assert out["Metadata_Plate"].tolist() == [_PLATE] * 8
    assert not list(tmp_path.glob("*.tmp"))


def test_reattach_with_fewer_annotation_columns_drops_the_old_ones(tmp_path):
    sites = _sites_csv(tmp_path)
    table = tmp_path / "features.parquet"
    _features(pd.read_csv(sites)["scene_id"]).to_parquet(table, index=False)
    pm.attach_plate_metadata(table, pm.load_plate_metadata(sites, _annotations(tmp_path)))
    pm.attach_plate_metadata(table, pm.load_plate_metadata(sites, _annotations(tmp_path), ["Metadata_pert_type"]))
    cols = [c for c in pd.read_parquet(table).columns if c.startswith("Metadata_")]
    assert cols == [*pm.PLATE_COLUMNS, "Metadata_pert_type"]


def test_failed_attach_leaves_the_table_untouched(tmp_path):
    plate = pm.load_plate_metadata(_sites_csv(tmp_path))
    table = tmp_path / "features.csv"
    _features(["other_S0"]).to_csv(table, index=False)
    before = table.read_bytes()
    with pytest.raises(ValueError, match="is in the site table"):
        pm.attach_plate_metadata(table, plate)
    assert table.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))


def test_metadata_csv_dtypes_keep_leading_zeros(tmp_path):
    path = tmp_path / "f.csv"
    path.write_text("scene_id,object_id,Metadata_Plate,gpu_area\ns_S0,1,0012345,3.5\n")
    df = pd.read_csv(path, dtype=pm.metadata_csv_dtypes(path))
    assert df.loc[0, "Metadata_Plate"] == "0012345"
    assert df["gpu_area"].dtype == "float64"


def test_file_plate_values_refuses_one_well_for_many_scenes():
    values = {"Metadata_Plate": "P1", "Metadata_Well": "a1", "Metadata_Site": None, "path": "x"}
    assert pm.file_plate_values(values, 1, "x.nd2") == {"Metadata_Plate": "P1", "Metadata_Well": "A01"}
    assert pm.file_plate_values({"Metadata_Plate": "P1"}, 96, "x.nd2") == {"Metadata_Plate": "P1"}
    with pytest.raises(ValueError, match="96 scenes"):
        pm.file_plate_values(values, 96, "x.nd2")


def test_missing_tables_and_annotations_without_keys_raise(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        pm.read_plate_sites(tmp_path / "absent.csv")
    keyless = tmp_path / "keyless.csv"
    pd.DataFrame({"Metadata_JCP2022": ["x"]}).to_csv(keyless, index=False)
    with pytest.raises(ValueError, match="missing Metadata_Plate, Metadata_Well"):
        pm.read_perturbation_annotations(keyless)


def test_partly_annotated_sites_keep_their_rows(tmp_path):
    sites = pm.read_plate_sites(_sites_csv(tmp_path, wells=("A01", "H12")))
    frame = pm.plate_metadata_frame(sites, pm.read_perturbation_annotations(_annotations(tmp_path)))
    assert frame.loc[frame["Metadata_Well"] == "H12", "Metadata_JCP2022"].isna().all()
    assert frame.loc[frame["Metadata_Well"] == "A01", "Metadata_JCP2022"].notna().all()


@pytest.mark.parametrize("suffix", [".parquet", ".csv"])
def test_attach_refuses_a_table_without_scene_ids(tmp_path, suffix):
    plate = pm.load_plate_metadata(_sites_csv(tmp_path))
    table = tmp_path / f"features{suffix}"
    df = _features(["x_S0"]).drop(columns=["scene_id"])
    df.to_parquet(table, index=False) if suffix == ".parquet" else df.to_csv(table, index=False)
    with pytest.raises(ValueError, match="has no scene_id column"):
        pm.attach_plate_metadata(table, plate)


def test_a_bool_annotation_column_attaches_when_some_wells_are_unannotated(tmp_path):
    """target2_wells.parquet carries bool columns (Metadata_in_paper). On a partial match
    the left join made them object with missing values, the Arrow schema built from
    the empty column was null-typed, and the attach raised ArrowInvalid."""
    annotations = tmp_path / "wells.parquet"
    pd.DataFrame({"Metadata_Plate": [_PLATE], "Metadata_Well": ["A01"], "Metadata_in_paper": [True]}).to_parquet(
        annotations, index=False
    )
    plate = pm.load_plate_metadata(_sites_csv(tmp_path, wells=("A01", "A02")), annotations)
    table = tmp_path / "features.parquet"
    _features(pm.read_plate_sites(_sites_csv(tmp_path, wells=("A01", "A02")))["scene_id"]).to_parquet(table, index=False)
    assert pm.attach_plate_metadata(table, plate) == 8
    out = pd.read_parquet(table)
    assert out.loc[out["Metadata_Well"] == "A01", "Metadata_in_paper"].eq("True").all()
    assert out.loc[out["Metadata_Well"] == "A02", "Metadata_in_paper"].isna().all()
