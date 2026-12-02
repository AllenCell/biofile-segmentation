"""The Data Viewer store's per-scene metadata join (TrackDataStore._build_view + scene_metadata)."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import pandas as pd
import pytest

duckdb = pytest.importorskip("duckdb")

from bfs2.analytics import store_cache  # noqa: E402
from bfs2.analytics.multi_store import project_select_sql  # noqa: E402
from bfs2.analytics.plate_map import plate_map_path, write_plate_map  # noqa: E402
from bfs2.analytics.scene_metadata import metadata_overrides_path  # noqa: E402
from bfs2.analytics.track_data import TrackDataStore, _merge_code_fingerprint, discover_sources  # noqa: E402

pytestmark = pytest.mark.unit

STEM = "3500008161_20251118_Nikon1_3.15_40.6"
HOUR_AGO = time.time() - 3600


def _scene(i: int, stem: str = STEM) -> str:
    return f"{stem}_S{i}"


def _project(
    root: Path,
    *,
    stem: str = STEM,
    parquet: bool = False,
    scenes: tuple[int, ...] = (0, 1, 2, 10),
    extra: dict[str, list] | None = None,
    tracked: bool = False,
    name: str = "BROffsetCorrected_Crop_features",
) -> Path:
    rows = [
        {"scene_id": _scene(s, stem), "timepoint": 0, "object_id": i, "gpu_volume_um3_C0_nuclei": 100.0 * s + i}
        for s in scenes
        for i in (1, 2, 3)
    ]
    df = pd.DataFrame(rows)
    for col, values in (extra or {}).items():
        df[col] = values
    (root / "features").mkdir(parents=True, exist_ok=True)
    if parquet:
        df.to_parquet(root / "features" / f"{name}.parquet", index=False)
    else:
        df.to_csv(root / "features" / f"{name}.csv", index=False)
    if tracked:
        lut_dir = root / "tracked" / _scene(scenes[0], stem)
        lut_dir.mkdir(parents=True)
        pd.DataFrame(
            {
                "scene_id": [_scene(scenes[0], stem)] * 3,
                "timepoint": [0, 0, 0],
                "object_id": [1, 2, 3],
                "track_id": [7, 8, 9],
                "parent_id": [-1, -1, -1],
            }
        ).to_csv(lut_dir / "object_id_to_track_id.csv", index=False)
    return root


def _plate_map(root: Path, compounds: dict[int, tuple[str, str]], stem: str = STEM) -> Path:
    scenes = sorted(compounds)
    frame = pd.DataFrame(
        {
            "scene_id": [_scene(s, stem) for s in scenes],
            "Metadata_Plate": ["3500008161"] * len(scenes),
            "Metadata_Well": [f"B{s + 1:02d}" for s in scenes],
            "Metadata_Compound": [compounds[s][0] for s in scenes],
            "Metadata_Concentration": [compounds[s][1] for s in scenes],
        }
    )
    return write_plate_map(plate_map_path(root), frame)


def _age(root: Path, when: float = HOUR_AGO) -> None:
    for p in root.rglob("*"):
        if p.is_file() and "cache" not in p.parts:
            os.utime(p, (when, when))


def _store(root: Path, **kwargs) -> TrackDataStore:
    return TrackDataStore(discover_sources(root), **kwargs)


def _types(store: TrackDataStore) -> dict[str, str]:
    return {r[0]: r[1] for r in store._con.execute("DESCRIBE merged").fetchall()}


def _count(store: TrackDataStore) -> int:
    row = store._con.execute("SELECT COUNT(*) FROM merged").fetchone()
    return int(row[0]) if row else -1


def _kind(store: TrackDataStore) -> str:
    row = store._con.execute("SELECT table_type FROM information_schema.tables WHERE table_name = 'merged'").fetchone()
    return row[0] if row else ""


def _by_scene(store: TrackDataStore, column: str) -> dict[str, str | None]:
    rows = store._con.execute(f'SELECT DISTINCT scene_id, "{column}" FROM merged').fetchall()
    return dict(rows)


# ------------------------------------------------------------------- sources


def test_discover_sources_records_the_metadata_inputs(tmp_path):
    root = _project(tmp_path)
    bare = discover_sources(root)
    assert bare.plate_map_path is None and bare.metadata_overrides_path is None and bare.metadata_filelists == ()
    assert bare.metadata_files == ()
    plate = _plate_map(root, {0: ("DMSO", "0")})
    overrides = metadata_overrides_path(root)
    overrides.write_text("scene_id,column,value\n,Metadata_Batch,1\n", encoding="utf-8")
    filelist = root / "paths_csv" / "file_list.csv"
    filelist.parent.mkdir()
    filelist.write_text("path,scene_index\n", encoding="utf-8")
    sources = discover_sources(root)
    assert sources.plate_map_path == plate.as_posix()
    assert sources.metadata_overrides_path == overrides.as_posix()
    assert sources.metadata_filelists == (filelist.as_posix(),)
    assert sources.metadata_files == (plate.as_posix(), overrides.as_posix(), filelist.as_posix())
    signed = {p for p, _ in sources.mtime_signature}
    assert {str(plate), str(overrides), str(filelist)} <= signed


def test_the_features_stage_batch_metadata_is_joined_and_keys_the_store(tmp_path):
    root = _project(tmp_path)
    table = root / "features" / "batch_metadata.csv"
    pd.DataFrame(
        {
            "scene_id": [_scene(s) for s in (0, 1, 2, 10)],
            "Metadata_FeatureChain": ["BROffsetCorrected_Crop"] * 4,
            "Metadata_Objective": ["Plan Apo 40x"] * 4,
            "Metadata__source_FeatureChain": ["features_file:BROffsetCorrected_Crop_features.csv"] * 4,
        }
    ).to_csv(table, index=False)
    _age(root)
    sources = discover_sources(root)
    assert sources.batch_metadata_path == table.as_posix()
    assert table.as_posix() in sources.metadata_files
    assert str(table) in {p for p, _ in sources.mtime_signature}
    key = store_cache.cache_entry(sources, fingerprint="f").key
    store = _store(root, use_cache=False)
    try:
        assert set(_by_scene(store, "Metadata_Objective").values()) == {"Plan Apo 40x"}
    finally:
        store.close()
    table.write_text(table.read_text(encoding="utf-8").replace("40x", "60x"), encoding="utf-8")
    os.utime(table, (HOUR_AGO + 60, HOUR_AGO + 60))
    assert store_cache.cache_entry(discover_sources(root), fingerprint="f").key != key


def test_editing_the_plate_map_makes_the_store_stale(tmp_path):
    root = _project(tmp_path)
    plate = _plate_map(root, {0: ("DMSO", "0")})
    _age(root)
    store = _store(root, use_cache=False)
    try:
        assert not store.is_stale()
        _plate_map(root, {0: ("Taxol", "1 uM")})
        os.utime(plate, (HOUR_AGO + 60, HOUR_AGO + 60))
        assert store.is_stale()
    finally:
        store.close()


# ---------------------------------------------------------------------- join


@pytest.mark.parametrize("parquet", [False, True])
def test_plate_map_columns_join_as_categorical_varchar(tmp_path, parquet):
    root = _project(tmp_path, parquet=parquet)
    without = _store(root, use_cache=False)
    n_without, cols_without = _count(without), set(without.all_columns())
    without.close()
    _plate_map(root, {0: ("DMSO", "0"), 1: ("Taxol", "10 uM"), 2: ("Taxol", "3 uM"), 10: ("Taxol", "100 nM")})
    store = _store(root, use_cache=False)
    try:
        types = _types(store)
        for col in ("Metadata_Compound", "Metadata_Concentration", "Metadata_ConcentrationUnit", "Metadata_Well"):
            assert types[col] == "VARCHAR", col
            assert col in store.categorical_columns(), col
            assert col not in store.numeric_feature_columns()
        assert _count(store) == n_without == 12
        assert cols_without <= set(store.all_columns())
        conc = _by_scene(store, "Metadata_Concentration")
        assert conc[_scene(1)] == "10" and conc[_scene(10)] == "0.1" and conc[_scene(0)] == "0"
        assert _by_scene(store, "Metadata_Well")[_scene(2)] == "B03"
        assert sorted(store.category_values("Metadata_Compound")) == ["DMSO", "Taxol"]
        assert store.category_values("Metadata_Concentration") == ["0", "0.1", "3", "10"]
        # filters and scenes keep working through the view
        assert store.scenes() == ["S0", "S1", "S2", "S10"]
        rows = store._con.execute(
            "SELECT COUNT(*) FROM merged WHERE scene_key = 'S1' AND Metadata_Compound = 'Taxol'"
        ).fetchone()
        assert rows == (3,)
    finally:
        store.close()


def test_harvested_instrument_and_date_join_when_available(tmp_path):
    root = _project(tmp_path)
    filelist = root / "paths_csv" / "file_list_20251118_120000.csv"
    filelist.parent.mkdir()
    filelist.write_text(
        f'path,scene_index,scenes\n//server/share/raw/{STEM}.nd2,1,"Scene_1 (X=1, Y=2) [C10]"\n',
        encoding="utf-8",
        newline="\n",
    )
    store = _store(root, use_cache=False)
    try:
        types = _types(store)
        for col in ("Metadata_Instrument", "Metadata_AcquisitionDate", "Metadata_Plate", "Metadata_Well"):
            assert types[col] == "VARCHAR", col
            assert col in store.categorical_columns(), col
        assert set(_by_scene(store, "Metadata_Instrument").values()) == {"Nikon1"}
        assert set(_by_scene(store, "Metadata_AcquisitionDate").values()) == {"2025-11-18"}
        assert _by_scene(store, "Metadata_Well") == {
            _scene(0): None,
            _scene(1): "C10",
            _scene(2): None,
            _scene(10): None,
        }
        assert not [c for c in store.all_columns() if c.startswith(("Metadata__", "Metadata_Ch"))]
        assert "Metadata_StageXY" not in store.all_columns()
        assert _count(store) == 12
    finally:
        store.close()


def test_a_project_without_metadata_is_unchanged(tmp_path):
    root = _project(tmp_path, stem="lumenoid_tp100-399", tracked=True)
    store = _store(root, use_cache=False)
    try:
        assert _kind(store) == "BASE TABLE"
        assert not [c for c in store.all_columns() if c.startswith("Metadata_")]
        assert _count(store) == 12
        tables = {r[0] for r in store._con.execute("SELECT table_name FROM duckdb_tables()").fetchall()}
        assert tables == {"merged"}
    finally:
        store.close()


def test_tracked_project_rows_are_identical_with_and_without_a_plate_map(tmp_path):
    root = _project(tmp_path, tracked=True)
    base = _store(root, use_cache=False)
    before = base._con.execute("SELECT scene_id, object_id, track_id FROM merged ORDER BY ALL").fetchall()
    base_cols = base.all_columns()
    assert "Metadata_Instrument" in base_cols  # the AICS stem alone gives harvested facts
    base.close()
    _plate_map(root, {0: ("DMSO", "0")})
    store = _store(root, use_cache=False)
    try:
        after = store._con.execute("SELECT scene_id, object_id, track_id FROM merged ORDER BY ALL").fetchall()
        assert after == before and len(after) == 12
        assert store.track_ids("S0") == [7, 8, 9]
        # merged stays one table, columns in their order with the plate map's appended
        assert _kind(store) == "BASE TABLE"
        assert store.all_columns()[: len(base_cols)] == base_cols
        tables = {r[0] for r in store._con.execute("SELECT table_name FROM duckdb_tables()").fetchall()}
        assert tables == {"merged"}
    finally:
        store.close()


def test_features_metadata_is_text_and_the_plate_map_wins_where_it_states(tmp_path, caplog):
    concentrations = [1.5] * 3 + [2.0] * 3 + [3.0] * 3 + [4.0] * 3
    root = _project(tmp_path, stem="plate7", extra={"Metadata_Concentration": concentrations})
    store = _store(root, use_cache=False)
    try:
        assert _types(store)["Metadata_Concentration"] == "VARCHAR"
        assert "Metadata_Concentration" in store.categorical_columns()
        assert _by_scene(store, "Metadata_Concentration")["plate7_S0"] == "1.5"
    finally:
        store.close()
    _plate_map(root, {1: ("Taxol", "10 uM")}, stem="plate7")
    with caplog.at_level(logging.INFO, logger="bfs2.analytics.track_data"):
        store = _store(root, use_cache=False)
    try:
        conc = _by_scene(store, "Metadata_Concentration")
        assert conc["plate7_S1"] == "10"  # stated by the plate map
        assert conc["plate7_S0"] == "1.5"  # the features table where the plate map says nothing
        assert "replace the features table's ['Metadata_Concentration'" in caplog.text
    finally:
        store.close()


def test_overrides_apply_on_top_of_the_plate_map(tmp_path):
    root = _project(tmp_path)
    _plate_map(root, {0: ("DMSO", "0"), 1: ("Taxol", "1 uM")})
    metadata_overrides_path(root).write_text(
        f"scene_id,column,value\n,Metadata_Batch,day1\n{_scene(10)},Metadata_Batch,day2\n"
        f"{_scene(1)},Metadata_Compound,Paclitaxel\n{_scene(0)},Metadata_Instrument,\n",
        encoding="utf-8",
    )
    store = _store(root, use_cache=False)
    try:
        assert _by_scene(store, "Metadata_Batch") == {
            _scene(0): "day1",
            _scene(1): "day1",
            _scene(2): "day1",
            _scene(10): "day2",
        }
        assert _by_scene(store, "Metadata_Compound")[_scene(1)] == "Paclitaxel"
        instruments = _by_scene(store, "Metadata_Instrument")
        assert instruments[_scene(0)] is None and instruments[_scene(1)] == "Nikon1"
    finally:
        store.close()


@pytest.mark.parametrize("own", ["metadata_plate", "Metadata_plate"])
def test_a_features_column_spelled_otherwise_takes_the_metadata_and_the_store_opens(tmp_path, caplog, own):
    # Regression: the barcode stem harvests Metadata_Plate, and DuckDB refused to add it beside the
    # table's own metadata_plate (CatalogException 'Column with name "Metadata_Plate" already exists!').
    root = _project(tmp_path, parquet=True, extra={own: ["P1"] * 9 + [None] * 3})
    with caplog.at_level(logging.WARNING, logger="bfs2.analytics.track_data"):
        store = _store(root, use_cache=False)
    try:
        assert [c for c in store.all_columns() if c.casefold() == "metadata_plate"] == [own]
        plates = _by_scene(store, own)
        assert plates[_scene(0)] == "P1"  # the table's own value beats the harvested barcode
        assert plates[_scene(10)] == "3500008161"  # the harvest fills the table's blank
        assert f"Metadata_Plate as {own}" in caplog.text
        assert _count(store) == 12
    finally:
        store.close()
    _plate_map(root, {0: ("DMSO", "0")})
    store = _store(root, use_cache=False)
    try:
        assert _by_scene(store, own)[_scene(0)] == "3500008161"  # the plate map states the plate
    finally:
        store.close()


def test_multi_store_select_joins_a_features_column_spelled_otherwise(tmp_path):
    root = _project(tmp_path, parquet=True, extra={"metadata_plate": ["P1"] * 12})
    sources = discover_sources(root)
    store = TrackDataStore(sources, use_cache=False)
    try:
        expected = store._con.execute("SELECT * FROM merged ORDER BY scene_id, object_id").fetch_df()
        got = store._con.execute(
            f"SELECT * FROM ({project_select_sql(sources)}) ORDER BY scene_id, object_id"
        ).fetch_df()
    finally:
        store.close()
    pd.testing.assert_frame_equal(got, expected)
    assert [c for c in got.columns if c.casefold() == "metadata_plate"] == ["metadata_plate"]


def test_an_override_spelled_otherwise_joins_into_the_harvested_column(tmp_path):
    root = _project(tmp_path)
    metadata_overrides_path(root).parent.mkdir(parents=True)
    metadata_overrides_path(root).write_text(
        f"scene_id,column,value\n{_scene(1)},Metadata_plate,P2\n", encoding="utf-8", newline="\n"
    )
    store = _store(root, use_cache=False)
    try:
        assert [c for c in store.all_columns() if c.casefold() == "metadata_plate"] == ["Metadata_Plate"]
        plates = _by_scene(store, "Metadata_Plate")
        assert plates[_scene(1)] == "P2" and plates[_scene(0)] == "3500008161"
    finally:
        store.close()


def test_a_broken_plate_map_is_skipped_and_the_store_still_opens(tmp_path, caplog):
    root = _project(tmp_path)
    path = plate_map_path(root)
    path.parent.mkdir(parents=True)
    path.write_text(f"scene_id,Metadata_Compound\n{_scene(0)},DMSO\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="bfs2.analytics.scene_metadata"):
        store = _store(root, use_cache=False)
    try:
        assert "Metadata_Compound" not in store.all_columns()
        assert "was not applied" in caplog.text
        assert _count(store) == 12
    finally:
        store.close()


def test_features_without_a_scene_column_only_cast_metadata(tmp_path):
    (tmp_path / "features").mkdir()
    pd.DataFrame({"timepoint": [0, 0], "object_id": [1, 2], "Metadata_Dose": [1.0, 2.0]}).to_csv(
        tmp_path / "features" / "features.csv", index=False
    )
    _plate_map(tmp_path, {0: ("DMSO", "0")})
    store = _store(tmp_path, use_cache=False)
    try:
        assert _types(store)["Metadata_Dose"] == "VARCHAR"
        assert "Metadata_Compound" not in store.all_columns()
        assert _count(store) == 2
    finally:
        store.close()


def test_multi_store_select_carries_the_plate_map(tmp_path):
    root = _project(tmp_path, tracked=True)
    _plate_map(root, {0: ("DMSO", "0"), 2: ("Taxol", "1 uM")})
    sources = discover_sources(root)
    store = TrackDataStore(sources, use_cache=False)
    try:
        expected = store._con.execute("SELECT * FROM merged ORDER BY scene_id, object_id").fetch_df()
        got = store._con.execute(
            f"SELECT * FROM ({project_select_sql(sources)}) ORDER BY scene_id, object_id"
        ).fetch_df()
    finally:
        store.close()
    pd.testing.assert_frame_equal(got, expected)
    assert "Metadata_Compound" in got.columns


# --------------------------------------------------------------------- cache


def test_store_cache_key_includes_the_metadata_files(tmp_path):
    root = _project(tmp_path)
    plate = _plate_map(root, {0: ("DMSO", "0")})
    _age(root)
    entry = store_cache.cache_entry(discover_sources(root), fingerprint="fp")
    assert entry is not None and entry.racy_reason is None
    assert "plate_map.csv" in " ".join(entry.payload["metadata"])
    assert any(rel.endswith("plate_map.csv") for rel, _, _ in entry.inputs)
    _plate_map(root, {0: ("Taxol", "1 uM")})
    os.utime(plate, (HOUR_AGO + 60, HOUR_AGO + 60))
    changed = store_cache.cache_entry(discover_sources(root), fingerprint="fp")
    assert changed is not None and changed.key != entry.key
    plate.unlink()
    removed = store_cache.cache_entry(discover_sources(root), fingerprint="fp")
    assert removed is not None and removed.key not in (entry.key, changed.key)


def test_merge_fingerprint_covers_the_metadata_code():
    assert len(_merge_code_fingerprint()) == 16


def test_store_cache_invalidates_when_the_plate_map_changes(tmp_path):
    root = _project(tmp_path)
    plate = _plate_map(root, {0: ("DMSO", "0"), 1: ("Taxol", "1 uM")})
    _age(root)
    first = _store(root)
    assert first._cache_writer is not None, "an aged project should be written to the cache"
    first._cache_writer.join()
    hit = _store(root)
    try:
        assert _kind(hit) == "VIEW" and hit._cache_release is not None, "unchanged inputs should hit the cache"
        assert _by_scene(hit, "Metadata_Compound")[_scene(1)] == "Taxol"
        assert _types(hit)["Metadata_Concentration"] == "VARCHAR"
    finally:
        hit.close()
        first.close()

    _plate_map(root, {0: ("DMSO", "0"), 1: ("Nocodazole", "1 uM")})
    os.utime(plate, (HOUR_AGO + 60, HOUR_AGO + 60))
    rebuilt = _store(root)
    try:
        assert rebuilt._cache_release is None, "an edited plate map must miss the cache"
        assert _by_scene(rebuilt, "Metadata_Compound")[_scene(1)] == "Nocodazole"
        assert rebuilt._cache_writer is not None
        rebuilt._cache_writer.join()
    finally:
        rebuilt.close()
    again = _store(root)
    try:
        assert again._cache_release is not None
        assert _by_scene(again, "Metadata_Compound")[_scene(1)] == "Nocodazole"
    finally:
        again.close()
