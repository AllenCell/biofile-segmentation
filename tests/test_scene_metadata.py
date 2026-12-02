"""Unit tests for the Data Viewer's per-scene metadata (bfs2.analytics.scene_metadata)."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics import scene_metadata as sm
from bfs2.analytics.plate_map import write_plate_map
from bfs2.analytics.scene_metadata import (
    HARVEST_NOT_JOINED,
    MetadataInputs,
    SceneMetadata,
    build_scene_metadata,
    harvested_metadata,
    load_scene_metadata,
    merged_select_sql,
    metadata_inputs,
    metadata_overrides_path,
    metadata_update_sql,
    metadata_values_sql,
    needs_text_cast,
    read_metadata_overrides,
)

duckdb = pytest.importorskip("duckdb")

pytestmark = pytest.mark.unit

STEM = "3500008161_20251118_Nikon1_3.15_40.6"
SCENES = [f"{STEM}_S{i}" for i in (0, 1, 2, 10)]


def _frame(**columns: list) -> pd.DataFrame:
    return pd.DataFrame(columns).astype("string")


def _overrides(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["scene_id", "column", "value"]).astype("string")


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _filelist(root: Path, wells: dict[int, str]) -> Path:
    """A paths_csv file list whose rows give the scenes of SCENES their wells."""
    lines = ["path,scene_index,scenes,br_path"]
    for index, well in wells.items():
        lines.append(f'//server/share/raw/{STEM}.nd2,{index},"Scene_{index} (X=-1, Y=2) [{well}]",')
    return _write(root / "paths_csv" / "file_list_20251118_120000.csv", "\n".join(lines) + "\n")


# --------------------------------------------------------------------- inputs


def test_metadata_inputs_lists_only_files_that_exist(tmp_path):
    assert metadata_inputs(tmp_path) == MetadataInputs()
    assert metadata_inputs(tmp_path).files == ()
    plate = _write(tmp_path / ".data_viewer" / "plate_map.csv", "scene_id,Metadata_Plate,Metadata_Well\n")
    overrides = _write(metadata_overrides_path(tmp_path), "scene_id,column,value\n")
    b = _filelist(tmp_path, {0: "B10"})
    a = _write(tmp_path / "paths_csv" / "a.csv", "path,scene_index\n")
    (tmp_path / "paths_csv" / "notes.txt").write_text("x", encoding="utf-8")
    batch = _write(tmp_path / "features" / "batch_metadata.csv", "scene_id\n")
    inputs = metadata_inputs(tmp_path)
    assert inputs.plate_map == plate
    assert inputs.overrides == overrides
    assert inputs.filelists == (a, b)
    assert inputs.batch_metadata == batch
    assert inputs.files == (plate, overrides, batch, a, b)


def test_metadata_overrides_path_is_under_data_viewer(tmp_path):
    assert metadata_overrides_path(tmp_path) == tmp_path / ".data_viewer" / "metadata_overrides.csv"


# ------------------------------------------------------------------ overrides


def test_read_metadata_overrides_strips_and_keeps_blanks_as_na(tmp_path):
    path = _write(
        tmp_path / "o.csv",
        f"scene_id,column,value,note\n {SCENES[0]} ,Metadata_Batch, b1 ,x\n,Metadata_Operator,ann,\n"
        f"{SCENES[1]},Metadata_Batch,,\n",
    )
    df = read_metadata_overrides(path)
    assert list(df.columns) == ["scene_id", "column", "value"]
    assert df["scene_id"].tolist()[0] == SCENES[0]
    assert pd.isna(df["scene_id"].iloc[1])
    assert df["value"].iloc[0] == "b1"
    assert pd.isna(df["value"].iloc[2])


def test_read_metadata_overrides_names_missing_columns(tmp_path):
    path = _write(tmp_path / "o.csv", "scene,column,value\nS0,Metadata_Batch,1\n")
    with pytest.raises(ValueError, match=r"missing column\(s\) \['scene_id'\].*blank scene_id applies"):
        read_metadata_overrides(path)


@pytest.mark.parametrize("column", ["Batch", "Metadata_Batch name", "Metadata__source_Well", "Metadata_"])
def test_read_metadata_overrides_refuses_non_metadata_columns(tmp_path, column):
    path = _write(tmp_path / "o.csv", f"scene_id,column,value\nS0,{column},1\n")
    with pytest.raises(ValueError, match="only Metadata_<name> columns can be overridden"):
        read_metadata_overrides(path)


# -------------------------------------------------------------------- harvest


def test_harvested_metadata_keeps_scene_facts_and_drops_identifiers(tmp_path):
    _filelist(tmp_path, {0: "B10", 1: "C10"})
    frame = harvested_metadata(tmp_path, SCENES, features_file=str(tmp_path / "features" / "features.csv"))
    assert frame["scene_id"].tolist() == SCENES
    assert {"Metadata_Plate", "Metadata_Well", "Metadata_Instrument", "Metadata_AcquisitionDate"} <= set(frame)
    assert not set(frame.columns) & HARVEST_NOT_JOINED
    assert not [c for c in frame.columns if c.startswith(("Metadata__", "Metadata_Ch"))]
    # No scene has an objective without the CZI/ND2 header, so the empty column is dropped.
    assert "Metadata_Objective" not in frame.columns
    row = frame.set_index("scene_id").loc[SCENES[1]]
    assert (row["Metadata_Plate"], row["Metadata_Well"], row["Metadata_Instrument"]) == ("3500008161", "C10", "Nikon1")
    assert row["Metadata_AcquisitionDate"] == "2025-11-18"


def test_harvested_metadata_never_reads_headers(tmp_path, monkeypatch):
    seen = {}

    def fake_harvest(root, scene_ids, **kwargs):
        seen.update(kwargs)
        return pd.DataFrame({"scene_id": list(scene_ids)}).astype("string")

    monkeypatch.setattr(sm, "harvest_batch_metadata", fake_harvest)
    harvested_metadata(tmp_path, ["S0"], features_file="F:/p/features/BROffsetCorrected_Crop_features.csv")
    assert seen == {"features_file": "F:/p/features/BROffsetCorrected_Crop_features.csv", "read_headers": False}


CHAIN_TABLE = "BROffsetCorrected_Crop_features_20260101_120000.csv"


def _features_table(root: Path, name: str = CHAIN_TABLE, *, age_s: float = 60.0) -> str:
    """A features table ``root/features/<name>`` written ``age_s`` seconds ago, as the store names it."""
    path = _write(root / "features" / name, "scene_id\n")
    stamp = time.time() - age_s
    os.utime(path, (stamp, stamp))
    return path.as_posix()


def _features_stage_table(
    root: Path, scenes: list[str], chain: str = "BROffsetCorrected_Crop", table: str | None = None
) -> Path:
    """A features/batch_metadata.csv as the features stage writes it, with a header-only objective.

    ``table`` is the features table it was harvested for (``<chain>_features_20260101_120000.csv``).
    """
    table = table or f"{chain}_features_20260101_120000.csv"
    frame = pd.DataFrame(
        {
            "scene_id": scenes,
            "Metadata_Project": ["p"] * len(scenes),
            "Metadata_FeatureChain": [chain] * len(scenes),
            "Metadata_Instrument": ["Nikon1"] * len(scenes),
            "Metadata_Objective": ["Plan Apo 40x"] * len(scenes),
            "Metadata__source_FeatureChain": [f"features_file:{table}"] * len(scenes),
            "Metadata__source_Objective": ["header"] * len(scenes),
        }
    )
    path = root / "features" / "batch_metadata.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")
    return path


def test_harvested_metadata_prefers_the_features_stage_table(tmp_path):
    _filelist(tmp_path, {0: "B10", 1: "C10"})
    features_file = _features_table(tmp_path)
    _features_stage_table(tmp_path, [*SCENES, f"{STEM}_S99"])
    frame = harvested_metadata(tmp_path, SCENES, features_file=features_file)
    assert frame["scene_id"].tolist() == SCENES
    assert frame["Metadata_Objective"].tolist() == ["Plan Apo 40x"] * 4
    assert not set(frame.columns) & HARVEST_NOT_JOINED
    assert not [c for c in frame.columns if c.startswith("Metadata__")]


@pytest.mark.parametrize(
    ("chain", "scenes", "table", "features_name"),
    [
        ("Raw_Crop", SCENES, None, CHAIN_TABLE),  # written for another chain
        ("BROffsetCorrected_Crop", SCENES[:3], None, CHAIN_TABLE),  # a scene the table has is missing
        ("BROffsetCorrected_Crop", SCENES, None, "features.parquet"),  # a table that names no chain
        # Written for another table of the chain: another run's timestamped table, or its CSV.
        ("BROffsetCorrected_Crop", SCENES, "BROffsetCorrected_Crop_features_20260102_120000.csv", CHAIN_TABLE),
        (
            "BROffsetCorrected_Crop",
            SCENES,
            "BROffsetCorrected_Crop_features.csv",
            "BROffsetCorrected_Crop_features.parquet",
        ),
    ],
    ids=["other_chain", "missing_scene", "no_chain", "other_run_of_the_chain", "other_format"],
)
def test_harvested_metadata_harvests_when_the_features_stage_table_does_not_fit(
    tmp_path, chain, scenes, table, features_name
):
    _filelist(tmp_path, {0: "B10", 1: "C10"})
    features_file = _features_table(tmp_path, features_name)
    _features_stage_table(tmp_path, scenes, chain=chain, table=table)
    frame = harvested_metadata(tmp_path, SCENES, features_file=features_file)
    assert "Metadata_Objective" not in frame.columns
    assert frame.set_index("scene_id").loc[SCENES[1], "Metadata_Well"] == "C10"


def test_harvested_metadata_harvests_when_a_newer_run_rewrote_the_table_without_it(tmp_path):
    """A plain table rewritten by a run that did not rewrite batch_metadata.csv (hook off, harvest failed).

    The file still names the table and its chain, but it describes the run before: it is older than the table.
    """
    _filelist(tmp_path, {0: "B10", 1: "C10"})
    table = "BROffsetCorrected_Crop_features.csv"
    features_file = _features_table(tmp_path, table)
    stage_table = _features_stage_table(tmp_path, SCENES, table=table)
    assert harvested_metadata(tmp_path, SCENES, features_file=features_file)["Metadata_Objective"].notna().all()

    now = time.time()
    os.utime(stage_table, (now - 30, now - 30))
    os.utime(features_file, (now, now))  # the newer run's table
    frame = harvested_metadata(tmp_path, SCENES, features_file=features_file)
    assert "Metadata_Objective" not in frame.columns
    assert frame.set_index("scene_id").loc[SCENES[1], "Metadata_Well"] == "C10"


@pytest.mark.parametrize(
    ("features_file", "passed"),
    [
        ("p/features/BROffsetCorrected_Crop_features_20260101_120000.csv", True),
        ("p/features/features.parquet", False),
        ("p/features/features_20260101_120000.csv", False),
        ("p/features/*.parquet", False),
        ("p/features/x_nellie_object.csv", False),
        (None, False),
    ],
)
def test_harvest_gets_the_features_file_only_when_its_name_encodes_a_chain(features_file, passed):
    assert sm._chain_named(features_file) == (features_file if passed else None)


# ---------------------------------------------------------------------- build


def test_build_precedence_override_over_plate_map_over_harvest(caplog):
    harvested = _frame(scene_id=SCENES[:3], Metadata_Well=["B10", "C10", "D10"], Metadata_Instrument=["N1"] * 3)
    plate = _frame(
        scene_id=[SCENES[0], SCENES[1]],
        Metadata_Well=["A01", None],
        Metadata_Compound=["DMSO", "Taxol"],
    )
    overrides = _overrides(
        [
            (None, "Metadata_Batch", "b1"),
            (SCENES[2], "Metadata_Batch", "b2"),
            (SCENES[1], "Metadata_Compound", None),
            (SCENES[0], "Metadata_Instrument", "N2"),
        ]
    )
    meta = build_scene_metadata(SCENES, harvested=harvested, plate_map=plate, overrides=overrides)
    f = meta.frame.set_index("scene_id")
    stated = meta.stated.set_axis(meta.frame["scene_id"])
    # The plate map wins over the harvest where it states a value; a blank plate-map cell states nothing.
    assert f.loc[SCENES[0], "Metadata_Well"] == "A01" and stated.loc[SCENES[0], "Metadata_Well"]
    assert f.loc[SCENES[1], "Metadata_Well"] == "C10" and not stated.loc[SCENES[1], "Metadata_Well"]
    # A blank override clears; a scene override wins over the every-scene row.
    assert pd.isna(f.loc[SCENES[1], "Metadata_Compound"]) and stated.loc[SCENES[1], "Metadata_Compound"]
    assert f["Metadata_Batch"].tolist() == ["b1", "b1", "b2", "b1"]
    assert f.loc[SCENES[0], "Metadata_Instrument"] == "N2"
    assert f.loc[SCENES[1], "Metadata_Instrument"] == "N1" and not stated.loc[SCENES[1], "Metadata_Instrument"]


def test_build_orders_scenes_naturally_and_drops_scenes_without_values():
    plate = _frame(scene_id=[SCENES[3], SCENES[2]], Metadata_Compound=["a", "b"])
    meta = build_scene_metadata(reversed(SCENES), plate_map=plate)
    assert meta.frame["scene_id"].tolist() == [SCENES[2], SCENES[3]]
    assert meta.columns == ["Metadata_Compound"]
    assert str(meta.frame["Metadata_Compound"].dtype) == "string"


def test_build_drops_unknown_scenes_and_bad_columns_with_a_warning(caplog):
    plate = _frame(scene_id=[SCENES[0], "S99"], Metadata_Compound=["a", "b"], Metadata_Cell_line_x=["c", "d"])
    plate["Metadata_Bad name"] = pd.array(["x", "y"], dtype="string")
    overrides = _overrides([("ghost", "Metadata_Batch", "1")])
    with caplog.at_level(logging.WARNING, logger="bfs2.analytics.scene_metadata"):
        meta = build_scene_metadata(SCENES, plate_map=plate, overrides=overrides)
    assert meta.frame["scene_id"].tolist() == [SCENES[0]]
    assert meta.columns == ["Metadata_Compound", "Metadata_Cell_line_x"]
    assert "S99" in caplog.text and STEM in caplog.text
    assert "'Metadata_Bad name'" in caplog.text
    assert "ghost" in caplog.text


def test_build_refuses_a_source_with_repeated_scenes():
    plate = _frame(scene_id=[SCENES[0], SCENES[0]], Metadata_Compound=["a", "b"])
    with pytest.raises(ValueError, match="more than one row"):
        build_scene_metadata(SCENES, plate_map=plate)


def test_build_with_nothing_is_empty():
    meta = build_scene_metadata(SCENES)
    assert meta.empty and meta.columns == [] and meta.frame.empty
    assert build_scene_metadata([], plate_map=_frame(scene_id=["S0"], Metadata_X=["1"])).empty


def test_build_joins_names_that_differ_only_in_case_as_one_column(caplog):
    # DuckDB names ignore case: 'Metadata_plate' beside 'Metadata_Plate' failed to ADD COLUMN.
    harvested = _frame(scene_id=SCENES[:2], Metadata_Plate=["3500008161", "3500008161"])
    plate = _frame(scene_id=SCENES[:1], Metadata_WELL=["A01"], Metadata_Well=["B02"])
    overrides = _overrides([(SCENES[1], "Metadata_plate", "P2")])
    with caplog.at_level(logging.INFO, logger="bfs2.analytics.scene_metadata"):
        meta = build_scene_metadata(SCENES[:2], harvested=harvested, plate_map=plate, overrides=overrides)
    assert meta.columns == ["Metadata_Plate", "Metadata_WELL"]
    assert meta.frame["Metadata_WELL"].tolist()[0] == "B02"  # the later spelling's value, the first spelling
    assert meta.frame["Metadata_Plate"].tolist() == ["3500008161", "P2"]
    assert meta.stated["Metadata_Plate"].tolist() == [False, True]
    assert "Metadata_plate as Metadata_Plate" in caplog.text


def test_build_keeps_a_harvested_value_when_a_case_variant_is_blank():
    # Regression: the harvested loop assigned Metadata_Well's null over the value Metadata_WELL harvested.
    harvested = _frame(scene_id=SCENES[:2], Metadata_WELL=["A01", None], Metadata_Well=[None, "B02"])
    meta = build_scene_metadata(SCENES[:2], harvested=harvested)
    assert meta.columns == ["Metadata_WELL"]
    assert meta.frame["Metadata_WELL"].tolist() == ["A01", "B02"]
    assert not meta.stated["Metadata_WELL"].any()


def test_build_keeps_a_column_an_override_cleared_everywhere():
    meta = build_scene_metadata(SCENES[:2], overrides=_overrides([(None, "Metadata_Well", None)]))
    assert meta.columns == ["Metadata_Well"]
    assert meta.frame["Metadata_Well"].isna().all() and meta.stated["Metadata_Well"].all()


def test_relation_uses_positional_names():
    meta = build_scene_metadata(
        SCENES[:2],
        harvested=_frame(scene_id=SCENES[:2], Metadata_Well=["B10", "C10"]),
        plate_map=_frame(scene_id=SCENES[:2], Metadata_Compound=["a", None]),
    )
    rel = meta.relation()
    assert list(rel.columns) == ["scene_id", "v0", "s0", "v1", "s1"]
    assert rel["s0"].tolist() == [False, False]
    assert rel["s1"].tolist() == [True, False]
    assert rel["v1"].tolist()[0] == "a" and pd.isna(rel["v1"].tolist()[1])


# ----------------------------------------------------------------------- load


def test_load_reads_every_source(tmp_path):
    _filelist(tmp_path, {0: "B10"})
    plate = write_plate_map(
        tmp_path / ".data_viewer" / "plate_map.csv",
        _frame(scene_id=SCENES[:2], Metadata_Plate=["3500008161"] * 2, Metadata_Well=["B10", "C10"]).assign(
            Metadata_Compound=["DMSO", "Taxol"], Metadata_Concentration=["0", "100 nM"]
        ),
    )
    overrides = _write(metadata_overrides_path(tmp_path), f"scene_id,column,value\n{SCENES[3]},Metadata_Batch,7\n")
    meta = load_scene_metadata(SCENES, project_root=tmp_path, plate_map=plate, overrides=overrides)
    f = meta.frame.set_index("scene_id")
    assert f.loc[SCENES[1], "Metadata_Concentration"] == "0.1"
    assert f.loc[SCENES[1], "Metadata_ConcentrationUnit"] == "uM"
    assert f.loc[SCENES[3], "Metadata_Batch"] == "7"
    assert f.loc[SCENES[3], "Metadata_Instrument"] == "Nikon1"


def test_load_skips_unreadable_sources_with_a_warning(tmp_path, caplog, monkeypatch):
    plate = _write(tmp_path / "plate_map.csv", "scene_id,Metadata_Compound\nS0,a\n")  # no Plate/Well columns
    overrides = _write(tmp_path / "o.csv", "scene_id,column,value\nS0,Batch,1\n")

    def broken_harvest(*args, **kwargs):
        raise ValueError("Invalid parameters CSV")

    monkeypatch.setattr(sm, "harvest_batch_metadata", broken_harvest)
    with caplog.at_level(logging.WARNING, logger="bfs2.analytics.scene_metadata"):
        meta = load_scene_metadata(["S0"], project_root=tmp_path, plate_map=plate, overrides=overrides)
    assert meta.empty
    assert "Plate map" in caplog.text and "Metadata_Plate" in caplog.text
    assert "Metadata overrides" in caplog.text
    assert "Invalid parameters CSV" in caplog.text


def test_load_without_a_project_root_does_not_harvest(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "harvest_batch_metadata", lambda *a, **k: pytest.fail("harvested"))
    assert load_scene_metadata(SCENES).empty


# ------------------------------------------------------------------------ SQL


def test_needs_text_cast():
    assert needs_text_cast({"Metadata_Concentration": "DOUBLE", "x": "DOUBLE"})
    assert not needs_text_cast({"Metadata_Well": "VARCHAR", "volume": "DOUBLE"})
    assert not needs_text_cast({})


def _apply(con, base_sql: str, meta: SceneMetadata, shape: str) -> str:
    """Give ``base`` the metadata as a view over a table, a view over inline VALUES, or in place."""
    con.execute(f"CREATE OR REPLACE TABLE base AS {base_sql}")
    types = {r[0]: r[1] for r in con.execute("DESCRIBE base").fetchall()}
    if shape == "inline":
        relation = metadata_values_sql(meta)
    else:
        con.register("rel_df", meta.relation())
        con.execute("CREATE OR REPLACE TABLE rel AS SELECT * FROM rel_df")
        relation = "rel"
    kwargs = {"metadata_table": relation, "metadata_columns": meta.columns, "scene_column": "scene_id"}
    if shape == "update":
        for statement in metadata_update_sql("base", types, **kwargs):
            con.execute(statement)
        return "base"
    con.execute(f"CREATE OR REPLACE VIEW v AS {merged_select_sql('base', list(types), **kwargs)}")
    return "v"


@pytest.mark.parametrize("shape", ["table", "inline", "update"])
def test_metadata_sql_precedence_types_and_order(shape):
    con = duckdb.connect()
    meta = build_scene_metadata(
        ["a", "b", "c"],
        harvested=_frame(scene_id=["a", "b", "c"], Metadata_Well=["H1", "H2", "H3"]),
        plate_map=_frame(scene_id=["a"], Metadata_Concentration=["10"], Metadata_Compound=["it's"]),
    )
    base = (
        "SELECT * FROM (VALUES ('a', 1, 1.5, 'F1'), ('a', 2, 2.0, NULL), ('b', 1, 3.0, 'F2'), ('d', 1, 0.5, NULL)) "
        "AS t(scene_id, object_id, Metadata_Concentration, Metadata_Well)"
    )
    rel = _apply(con, base, meta, shape)
    described = con.execute(f"DESCRIBE {rel}").fetchall()
    assert [r[0] for r in described] == [
        "scene_id",
        "object_id",
        "Metadata_Concentration",
        "Metadata_Well",
        "Metadata_Compound",
    ]
    assert {r[0]: r[1] for r in described}["Metadata_Concentration"] == "VARCHAR"
    rows = con.execute(f"SELECT * FROM {rel} ORDER BY scene_id, object_id").fetchall()
    assert rows == [
        # stated plate-map value beats the features column; the features column beats the harvest
        ("a", 1, "10", "F1", "it's"),
        ("a", 2, "10", "H1", "it's"),
        ("b", 1, "3.0", "F2", None),
        ("d", 1, "0.5", None, None),
    ]


def test_metadata_update_sql_without_metadata_only_casts():
    statements = metadata_update_sql("t", {"scene_id": "VARCHAR", "Metadata_Site": "BIGINT", "Metadata_W": "VARCHAR"})
    assert statements == ['ALTER TABLE t ALTER COLUMN "Metadata_Site" SET DATA TYPE VARCHAR']
    assert metadata_update_sql("t", {"x": "DOUBLE"}) == []


def test_metadata_update_sql_needs_a_scene_column():
    with pytest.raises(ValueError, match="scene column"):
        metadata_update_sql("t", {"x": "DOUBLE"}, metadata_table="m0", metadata_columns=["Metadata_X"])


def test_merged_select_sql_without_metadata_only_casts():
    sql = merged_select_sql("b0", ["scene_id", "Metadata_Site", "v"])
    assert sql == 'SELECT b."scene_id", CAST(b."Metadata_Site" AS VARCHAR) AS "Metadata_Site", b."v" FROM b0 b'


def test_merged_select_sql_needs_a_scene_column():
    with pytest.raises(ValueError, match="scene column"):
        merged_select_sql("b0", ["x"], metadata_table="m0", metadata_columns=["Metadata_X"])


def test_metadata_values_sql_escapes_and_types():
    meta = build_scene_metadata(
        ["s'1", "s2"], plate_map=_frame(scene_id=["s'1", "s2"], Metadata_Compound=["O'Brien", None])
    )
    con = duckdb.connect()
    sql = metadata_values_sql(meta)
    assert con.execute(f"SELECT * FROM {sql} ORDER BY scene_id").fetchall() == [("s'1", "O'Brien", True)]
    assert [r[1] for r in con.execute(f"DESCRIBE SELECT * FROM {sql}").fetchall()] == ["VARCHAR", "VARCHAR", "BOOLEAN"]


def test_case_variants_names_the_tables_own_spelling():
    base = ["scene_id", "metadata_plate", "Metadata_Well", "METADATA_SITE"]
    columns = ["Metadata_Plate", "Metadata_Well", "Metadata_Site", "Metadata_Compound"]
    assert sm.case_variants(columns, base) == {"Metadata_Plate": "metadata_plate", "Metadata_Site": "METADATA_SITE"}
    assert sm.case_variants(columns, []) == {}


@pytest.mark.parametrize("shape", ["table", "inline", "update"])
@pytest.mark.parametrize("own", ["metadata_plate", "Metadata_plate"])
def test_metadata_sql_joins_a_case_variant_into_the_tables_own_column(shape, own):
    # Regression: a features table's lowercase metadata_plate beside the harvested Metadata_Plate
    # raised CatalogException 'Column with name "Metadata_Plate" already exists!' (DuckDB names ignore case).
    con = duckdb.connect()
    meta = build_scene_metadata(
        ["a", "b", "c"],
        harvested=_frame(scene_id=["a", "b", "c"], Metadata_Plate=["H1", "H2", "H3"]),
        plate_map=_frame(scene_id=["c"], Metadata_Plate=["M3"], Metadata_Well=["A01"]),
    )
    base = f"SELECT * FROM (VALUES ('a', 1, 7), ('b', 1, NULL), ('c', 1, 9)) AS t(scene_id, object_id, {own})"
    rel = _apply(con, base, meta, shape)
    described = con.execute(f"DESCRIBE {rel}").fetchall()
    assert [r[0] for r in described] == ["scene_id", "object_id", own, "Metadata_Well"]
    assert {r[0]: r[1] for r in described}[own] == "VARCHAR"
    rows = con.execute(f"SELECT * FROM {rel} ORDER BY scene_id").fetchall()
    # The table's own value beats the harvest, the harvest fills its blank, the plate map wins where it states.
    assert rows == [("a", 1, "7", None), ("b", 1, "H2", None), ("c", 1, "M3", "A01")]
