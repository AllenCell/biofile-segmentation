"""Unit tests for the multi-project Data Viewer store (bfs2.analytics.multi_store)."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from bfs2.analytics import multi_store
from bfs2.analytics.multi_store import (
    FEATURE_CHAIN_COLUMN,
    ChainMismatchError,
    MultiProjectDataStore,
    available_chains,
    build_schema_report,
    canonical_column_names,
    dataset_clause,
    decode_scene,
    encode_scene,
    features_chain,
    infer_chain,
    is_intensity_derived,
    load_feature_frame,
    one_tracking_run_per_scene,
    project_select_sql,
    resolve_project,
)
from bfs2.analytics.track_data import DataSources, TrackDataStore, discover_sources
from bfs2.analytics.workspace import ProjectEntry, ViewerWorkspace

pytestmark = pytest.mark.unit

BR = "BROffsetCorrected_Crop"
DN = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"


def _features(chain: str | None, scenes: tuple[str, ...], n: int, offset: float, stem: str) -> pd.DataFrame:
    suffix = f"_{chain}" if chain else ""
    rows = []
    for s in scenes:
        for i in range(1, n + 1):
            rows.append(
                {
                    "scene_id": f"{stem}_{s}",
                    "timepoint": 0,
                    "object_id": i,
                    f"gpu_int_mean_C0_nuclei{suffix}": offset + i,
                    f"gpu_volume_um3_C0_nuclei{suffix}": 100.0 + i,
                    "cp_Intensity_MeanIntensity_C0_nuclei": offset * 2 + i,
                    "cp_Solidity_C0_nuclei": 0.9,
                }
            )
    return pd.DataFrame(rows)


def _project(
    root: Path,
    *,
    chain: str | None = BR,
    scenes: tuple[str, ...] = ("S0", "S1", "S10", "S2"),
    n: int = 3,
    offset: float = 10.0,
    stem: str = "3500008161_20251118_Nikon1_3.15_40.6",
    parquet: bool = False,
    extra: dict[str, list] | None = None,
    morphology_only: bool = False,
) -> Path:
    fdir = root / "features"
    fdir.mkdir(parents=True, exist_ok=True)
    df = _features(chain, scenes, n, offset, stem)
    if morphology_only:
        df = df[[c for c in df.columns if not is_intensity_derived(c)]]
    for col, values in (extra or {}).items():
        df[col] = values
    name = f"{chain}_features" if chain else "features"
    if parquet:
        df.to_parquet(fdir / f"{name}.parquet", index=False)
    else:
        df.to_csv(fdir / f"{name}.csv", index=False)
    return root


def _track(
    root: Path,
    run: str,
    scene_folder: str,
    track_ids: list[int],
    *,
    mtime: float | None = None,
    scene_id: str | None = None,
) -> Path:
    d = root / "tracked" / run / scene_folder
    d.mkdir(parents=True, exist_ok=True)
    scene_id = scene_id or scene_folder
    n = len(track_ids)
    lut = pd.DataFrame(
        {
            "scene_id": [scene_id] * n,
            "timepoint": [0] * n,
            "object_id": list(range(1, n + 1)),
            "track_id": track_ids,
            "parent_id": [-1] * n,
        }
    )
    path = d / "object_id_to_track_id.csv"
    lut.to_csv(path, index=False)
    stats = pd.DataFrame(
        {
            "scene_id": [scene_id] * n,
            "timepoint": [0] * n,
            "object_id": list(range(1, n + 1)),
            "track_id": track_ids,
            "displacement": [float(t) for t in track_ids],
        }
    )
    stats.to_csv(d / "tracking_statistics.csv", index=False)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
        os.utime(d / "tracking_statistics.csv", (mtime, mtime))
    return path


def _entry(root: Path, dataset_id: str, **kwargs) -> ProjectEntry:
    return ProjectEntry(root=root, dataset_id=dataset_id, **kwargs)


@pytest.fixture
def two_projects(tmp_path):
    a = _project(tmp_path / "plate_L3", offset=10.0)
    b = _project(tmp_path / "plate_L25", offset=90.0, scenes=("S0", "S1"), stem="3500008161_20251118_Nikon1_25_40.6")
    return [_entry(a, "L3", display_name="Laser 3"), _entry(b, "L25")]


# --------------------------------------------------------------- pure helpers


def test_encode_and_decode_composite_scene():
    assert encode_scene("L3", "S0") == "L3::S0"
    assert decode_scene("L3::S0") == ("L3", "S0")
    assert decode_scene("S0") == (None, "S0")


def test_dataset_clause_binds_values_and_is_empty_without_selection():
    assert dataset_clause([]) == ("", [])
    sql, params = dataset_clause(["A", "B", "A"])
    assert sql == '"dataset_id" IN (?, ?)'
    assert params == ["A", "B"]
    with pytest.raises(ValueError):
        dataset_clause(["A"], column="x; DROP")


def test_features_chain_reads_the_main_table_name():
    assert features_chain("f/BROffsetCorrected_Crop_features.csv") == BR
    assert features_chain(f"f/{DN}_features_20260101_120000.parquet") == DN
    assert features_chain("f/features.csv") is None
    assert features_chain("f/cp_features_S0.csv") is None
    assert features_chain(f"f/{BR}_features_nuclei_structure_cellpose_C1.csv") is None


def test_infer_chain_takes_the_common_gpu_suffix():
    cols = [f"gpu_int_mean_C0_nuclei_{BR}", f"gpu_volume_um3_C0_nuclei_{BR}", "cp_Solidity_C0_nuclei", "scene_id"]
    assert infer_chain(cols) == BR
    assert infer_chain(["gpu_int_mean_C0_nuclei", "cp_Area_C0_nuclei"]) is None
    assert infer_chain([f"gpu_int_mean_C0_nuclei_{BR}"]) is None


def test_is_intensity_derived_separates_intensity_and_texture_from_morphology():
    for col in (
        f"gpu_int_mean_C0_nuclei_{BR}",
        "cp_Intensity_MeanIntensity_C0_nuclei",
        "cp_Contrast_3_00_64_C1_nuclei",
        "cp_RadialDistribution_FracAtD_1of4_C0_nuclei",
        "nuclei_C0_C1_ratio",
    ):
        assert is_intensity_derived(col), col
    for col in (f"gpu_volume_um3_C0_nuclei_{BR}", "cp_Solidity_C0_nuclei", "cp_Zernike_0_0_XY_C0_nuclei", "scene_id"):
        assert not is_intensity_derived(col), col


def test_canonical_column_names_strips_the_chain_and_keeps_both_on_collision():
    cols = ["scene_id", f"gpu_a_C0_n_{BR}", f"gpu_b_C0_n_{BR}", "gpu_b_C0_n", BR]
    renames, collisions = canonical_column_names(cols, BR)
    assert renames == {f"gpu_a_C0_n_{BR}": "gpu_a_C0_n"}
    assert collisions == (f"gpu_b_C0_n_{BR}",)
    assert canonical_column_names(cols, None) == ({}, ())


def test_scene_token_takes_the_trailing_token():
    assert multi_store._scene_token("Lattice_AICS61_H2B_S3") == "S3"
    assert multi_store._scene_token("stem_S0_C1") == "S0"
    assert multi_store._scene_token("weird") == "weird"


def test_build_schema_report_lists_shared_partial_conflicts_and_high_nulls():
    report = build_schema_report(
        {"A": {"x": "DOUBLE", "y": "DOUBLE", "z": "VARCHAR"}, "B": {"x": "BIGINT", "y": "DOUBLE"}},
        chains={"A": BR, "B": DN},
        renamed={"A": 2, "B": 0},
        collisions={"A": ["q"], "B": []},
        null_fractions={"A": {"x": 0.0, "y": 0.2}, "B": {"x": 0.06}},
        null_threshold=0.05,
    )
    assert report.shared == ("x", "y")
    assert report.partial == {"z": ("A",)}
    assert report.missing("B") == ("z",)
    assert report.missing("A") == ()
    assert report.type_conflicts == {"x": {"A": "DOUBLE", "B": "BIGINT"}}
    assert report.high_null == {"A": {"y": 0.2}, "B": {"x": 0.06}}
    assert report.mixed_chains
    assert report.collisions == {"A": ("q",)}
    as_dict = report.to_dict()
    assert as_dict["missing"] == {"A": [], "B": ["z"]}
    assert as_dict["n_shared"] == 2


# ------------------------------------------------------------- resolution


def test_available_chains_lists_main_tables_only(tmp_path):
    root = _project(tmp_path / "p", chain=BR)
    _project(root, chain=DN)
    (root / "features" / "cp_features_S0.csv").write_text("a\n1\n", encoding="utf-8")
    assert available_chains(root) == sorted([BR, DN])
    assert available_chains(tmp_path / "empty") == []


def test_resolve_project_reads_the_requested_chain(tmp_path):
    root = _project(tmp_path / "p", chain=BR)
    _project(root, chain=DN, parquet=True)
    resolved = resolve_project(_entry(root, "p"), chain=BR)
    assert resolved.chain == BR
    assert resolved.features_file.endswith(f"{BR}_features.csv")
    assert not resolved.sources.features_is_parquet
    own = resolve_project(_entry(root, "p", chain=DN), chain=BR)
    assert own.chain == DN and own.sources.features_is_parquet


def test_resolve_project_without_chain_uses_discover_sources(tmp_path):
    root = _project(tmp_path / "p", chain=BR)
    resolved = resolve_project(_entry(root, "p"))
    assert resolved.sources.features_glob == discover_sources(root).features_glob
    assert resolved.chain == BR


def test_resolve_project_names_the_chains_it_has_when_one_is_missing(tmp_path):
    root = _project(tmp_path / "p", chain=BR)
    with pytest.raises(FileNotFoundError, match=BR):
        resolve_project(_entry(root, "p"), chain=DN)


def test_resolve_project_without_features_is_actionable(tmp_path):
    (tmp_path / "p").mkdir()
    with pytest.raises(FileNotFoundError, match="no features table"):
        resolve_project(_entry(tmp_path / "p", "p"))


def test_features_resolver_maps_csv_to_parquet_outside_features(tmp_path):
    root = _project(tmp_path / "p")
    calls: list[Path] = []

    def resolver(csv: Path) -> Path:
        calls.append(csv)
        out = tmp_path / "cache" / (csv.stem + ".parquet")
        out.parent.mkdir(exist_ok=True)
        pd.read_csv(csv).to_parquet(out, index=False)
        return out

    resolved = resolve_project(_entry(root, "p"), features_resolver=resolver)
    assert len(calls) == 1
    assert resolved.sources.features_is_parquet
    assert "cache" in resolved.sources.features_glob
    assert resolved.features_file.endswith(f"{BR}_features.csv")
    assert resolved.chain == BR
    pq_root = _project(tmp_path / "q", parquet=True)
    resolve_project(_entry(pq_root, "q"), features_resolver=resolver)
    assert len(calls) == 1


def test_one_tracking_run_per_scene_keeps_the_newest_run(tmp_path):
    root = _project(tmp_path / "p", scenes=("S0", "S1"))
    old = time.time() - 3600
    stem = "3500008161_20251118_Nikon1_3.15_40.6"
    luts = [
        _track(root, "run_old", f"{stem}_S0", [1, 2, 3], mtime=old),
        _track(root, "run_new", f"{stem}_S0", [7, 8, 9]),
        _track(root, "run_old", f"{stem}_S1", [4, 5, 6], mtime=old),
    ]
    # Every run's files, as discover_sources returned them before it picked one run per scene.
    sources = DataSources(
        features_glob="features.csv",
        features_is_parquet=False,
        lut_globs=sorted(p.as_posix() for p in luts),
        tracking_stats_globs=sorted((p.parent / "tracking_statistics.csv").as_posix() for p in luts),
    )
    narrowed, dropped = one_tracking_run_per_scene(sources)
    assert dropped == 2
    assert narrowed.lut_globs == sorted([luts[1].as_posix(), luts[2].as_posix()])
    stats_dirs = {Path(g).parent for g in narrowed.tracking_stats_globs}
    assert stats_dirs == {Path(g).parent for g in narrowed.lut_globs}
    again, dropped_again = one_tracking_run_per_scene(narrowed)
    assert dropped_again == 0 and again == narrowed


def test_one_tracking_run_per_scene_never_borrows_another_runs_statistics(tmp_path, caplog):
    """Follow-up 13: the newest LUT's folder has no statistics, so the scene gets none (and says why)."""
    root = _project(tmp_path / "p", scenes=("S0",))
    stem = "3500008161_20251118_Nikon1_3.15_40.6"
    old = _track(root, "run_old", f"{stem}_S0", [1, 2, 3], mtime=time.time() - 3600)
    new = _track(root, "run_new", f"{stem}_S0", [7, 8, 9])
    (new.parent / "tracking_statistics.csv").unlink()
    sources = DataSources(
        features_glob="features.csv",
        features_is_parquet=False,
        lut_globs=sorted([old.as_posix(), new.as_posix()]),
        tracking_stats_globs=[(old.parent / "tracking_statistics.csv").as_posix()],
    )
    with caplog.at_level("WARNING", logger="bfs2.analytics.track_data"):
        narrowed, dropped = one_tracking_run_per_scene(sources)
    assert narrowed.lut_globs == [new.as_posix()]
    assert narrowed.tracking_stats_globs == []
    assert dropped == 2
    assert "tracking_statistics.csv" in caplog.text


def test_one_tracking_run_per_scene_groups_positions_without_a_scene_token(tmp_path):
    """Follow-up 15: ``Pos1_C1`` and ``Pos1_C2`` both hold position ``Pos1``'s LUT; one of them joins."""
    root = tmp_path / "p"
    c1 = _track(root, "run", "Pos1_C1", [1, 2, 3], mtime=time.time() - 3600, scene_id="Pos1")
    c2 = _track(root, "run", "Pos1_C2", [7, 8, 9], scene_id="Pos1")
    other = _track(root, "run", "Pos2_C1", [4, 5, 6], scene_id="Pos2")
    sources = DataSources(
        features_glob="features.csv",
        features_is_parquet=False,
        lut_globs=sorted(p.as_posix() for p in (c1, c2, other)),
        tracking_stats_globs=sorted((p.parent / "tracking_statistics.csv").as_posix() for p in (c1, c2, other)),
    )
    narrowed, dropped = one_tracking_run_per_scene(sources)
    assert narrowed.lut_globs == sorted([c2.as_posix(), other.as_posix()])
    assert {Path(g).parent for g in narrowed.tracking_stats_globs} == {c2.parent, other.parent}
    assert dropped == 2


def test_project_select_sql_is_the_single_project_merged_select(tmp_path):
    root = _project(tmp_path / "p")
    _track(root, "run", "3500008161_20251118_Nikon1_3.15_40.6_S0", [1, 2, 3])
    sources = discover_sources(root)
    store = TrackDataStore(sources)
    try:
        expected = store._con.execute("SELECT * FROM merged ORDER BY scene_id, object_id").fetch_df()
        got = store._con.execute(
            f"SELECT * FROM ({project_select_sql(sources)}) ORDER BY scene_id, object_id"
        ).fetch_df()
    finally:
        store.close()
    pd.testing.assert_frame_equal(got, expected)


def _age_project(root: Path) -> None:
    """Move every input out of the store cache's racy window, so a TrackDataStore would cache it."""
    hour_ago = time.time() - 3600
    for path in root.rglob("*"):
        if path.is_file():
            os.utime(path, (hour_ago, hour_ago))


def _join_cache_writers() -> None:
    for thread in threading.enumerate():
        if thread.name == "bfs-dv-store-cache":
            thread.join(timeout=60)


def test_project_select_sql_records_a_select_when_the_project_has_a_store_cache(tmp_path):
    root = _project(tmp_path / "p")
    _age_project(root)
    sources = discover_sources(root)
    store = TrackDataStore(sources)
    _join_cache_writers()
    expected = store._con.execute("SELECT * FROM merged ORDER BY scene_id, object_id").fetch_df()
    store.close()
    assert list((root / ".data_viewer" / "cache").glob("*.parquet")), "the viewer did not cache the project"

    select = project_select_sql(sources)
    assert select.strip().upper().startswith("SELECT")
    con = duckdb.connect()
    try:
        got = con.execute(f"SELECT * FROM ({select}) ORDER BY scene_id, object_id").fetch_df()
    finally:
        con.close()
    pd.testing.assert_frame_equal(got, expected)


def test_project_select_sql_writes_nothing_into_the_project(tmp_path):
    root = _project(tmp_path / "p")
    _age_project(root)
    assert project_select_sql(discover_sources(root))
    _join_cache_writers()
    assert not (root / ".data_viewer").exists()


def test_project_select_sql_fails_loudly_when_the_store_build_changes(tmp_path, monkeypatch):
    root = _project(tmp_path / "p")
    monkeypatch.setattr(TrackDataStore, "_build_view", lambda self: self._con.execute("SELECT 1"))
    with pytest.raises(RuntimeError, match="project_select_sql"):
        project_select_sql(discover_sources(root))


# ------------------------------------------------------------------- store


def test_store_unions_projects_with_dataset_columns(two_projects):
    store = MultiProjectDataStore(two_projects)
    try:
        assert store.datasets() == ["L3", "L25"]
        assert store.dataset_labels() == {"L3": "Laser 3", "L25": "L25"}
        assert store.dataset_row_counts() == {"L3": 12, "L25": 6}
        merged = store._con.execute("SELECT dataset_id, dataset_name, COUNT(*) FROM merged GROUP BY ALL").fetchall()
        assert sorted(merged) == [("L25", "L25", 6), ("L3", "Laser 3", 12)]
        assert {"dataset_id", "dataset_name", FEATURE_CHAIN_COLUMN} <= set(store.categorical_columns())
        assert "dataset_id" not in store.numeric_feature_columns()
        assert store.chains == {"L3": BR, "L25": BR}
        assert store.materialized  # CSV sources are always materialized
        assert store.project("L25").root == two_projects[1].root
        with pytest.raises(KeyError):
            store.project("nope")
    finally:
        store.close()


def test_store_strips_the_chain_suffix_so_projects_align(two_projects):
    store = MultiProjectDataStore(two_projects)
    try:
        cols = store.all_columns()
        assert "gpu_int_mean_C0_nuclei" in cols
        assert not any(c.endswith(BR) for c in cols)
        medians = dict(
            store._con.execute("SELECT dataset_id, median(gpu_int_mean_C0_nuclei) FROM merged GROUP BY 1").fetchall()
        )
        assert medians == {"L3": 12.0, "L25": 92.0}
        chains = store._con.execute(f"SELECT DISTINCT {FEATURE_CHAIN_COLUMN} FROM merged").fetchall()
        assert chains == [(BR,)]
    finally:
        store.close()


def test_store_keeps_full_names_when_canonicalization_is_off(two_projects):
    store = MultiProjectDataStore(two_projects, canonicalize_chains=False)
    try:
        assert f"gpu_int_mean_C0_nuclei_{BR}" in store.all_columns()
    finally:
        store.close()


def test_single_project_store_has_the_single_project_rows(tmp_path):
    root = _project(tmp_path / "p")
    _track(root, "run", "3500008161_20251118_Nikon1_3.15_40.6_S0", [1, 2, 3])
    single = TrackDataStore(discover_sources(root))
    multi = MultiProjectDataStore([_entry(root, "p")], canonicalize_chains=False)
    try:
        expected = single._con.execute("SELECT * FROM merged ORDER BY scene_id, object_id").fetch_df()
        got = multi._con.execute(
            f"SELECT * EXCLUDE (dataset_id, dataset_name, {FEATURE_CHAIN_COLUMN}) FROM merged "
            "ORDER BY scene_id, object_id"
        ).fetch_df()
    finally:
        single.close()
        multi.close()
    pd.testing.assert_frame_equal(got, expected)


def test_tracked_and_untracked_projects_mix(tmp_path):
    a = _project(tmp_path / "a", scenes=("S0",))
    _track(a, "run", "3500008161_20251118_Nikon1_3.15_40.6_S0", [5, 6, 7])
    b = _project(tmp_path / "b", scenes=("S0",))
    store = MultiProjectDataStore([_entry(a, "a"), _entry(b, "b")])
    try:
        rows = dict(store._con.execute("SELECT dataset_id, COUNT(track_id) FROM merged GROUP BY dataset_id").fetchall())
        assert rows == {"a": 3, "b": 0}
        assert "trk_displacement" in store.all_columns()
    finally:
        store.close()


def test_store_never_fans_out_over_several_tracking_runs(tmp_path, caplog):
    root = _project(tmp_path / "p", scenes=("S0",))
    stem = "3500008161_20251118_Nikon1_3.15_40.6"
    _track(root, "run_old", f"{stem}_S0", [1, 2, 3], mtime=time.time() - 3600)
    _track(root, "run_new", f"{stem}_S0", [7, 8, 9])
    # discover_sources unions every run until the store hotfix picks one; the outcome must not depend on it.
    found = discover_sources(root)
    expected_drop = len(found.lut_globs) + len(found.tracking_stats_globs) - 2
    with caplog.at_level("WARNING", logger="bfs2.analytics.multi_store"):
        store = MultiProjectDataStore([_entry(root, "p")])
    try:
        rows = store._con.execute("SELECT track_id FROM merged ORDER BY track_id").fetchall()
        assert [r[0] for r in rows] == [7, 8, 9]
        assert store.projects[0].dropped_tracking_files == expected_drop
    finally:
        store.close()
    assert ("one tracking run per scene" in caplog.text) is (expected_drop > 0)


def test_mixed_chains_with_intensity_features_are_refused(tmp_path):
    a = _project(tmp_path / "a", chain=BR)
    _project(a, chain=DN)
    b = _project(tmp_path / "b", chain=DN)
    _project(b, chain=BR)
    with pytest.raises(ChainMismatchError, match=r"chain='BROffsetCorrected_AttenuationCorrected_Denoised_Crop'"):
        MultiProjectDataStore([_entry(a, "a", chain=BR), _entry(b, "b", chain=DN)])


def test_mixed_chains_are_aligned_when_asked(tmp_path, caplog):
    a = _project(tmp_path / "a", chain=BR)
    b = _project(tmp_path / "b", chain=DN)
    with caplog.at_level("WARNING", logger="bfs2.analytics.multi_store"):
        store = MultiProjectDataStore([_entry(a, "a"), _entry(b, "b")], allow_mixed_chains=True)
    try:
        assert store.chains == {"a": BR, "b": DN}
        assert store._con.execute("SELECT COUNT(gpu_int_mean_C0_nuclei) FROM merged").fetchone() == (24,)
        report = store.schema_report(null_threshold=None)
        assert report.mixed_chains
    finally:
        store.close()
    assert "different preprocessing chains" in caplog.text


def test_mixed_chains_without_intensity_features_are_aligned(tmp_path):
    a = _project(tmp_path / "a", chain=BR, morphology_only=True)
    b = _project(tmp_path / "b", chain=DN, morphology_only=True)
    store = MultiProjectDataStore([_entry(a, "a"), _entry(b, "b")])
    try:
        assert "gpu_volume_um3_C0_nuclei" in store.all_columns()
    finally:
        store.close()


def test_unnamed_features_table_chain_is_inferred_from_gpu_columns(tmp_path):
    root = tmp_path / "p"
    (root / "features").mkdir(parents=True)
    _features(BR, ("S0",), 3, 1.0, "stem").to_csv(root / "features" / "features.csv", index=False)
    store = MultiProjectDataStore([_entry(root, "p")])
    try:
        assert store.chains == {"p": BR}
        assert "gpu_int_mean_C0_nuclei" in store.all_columns()
    finally:
        store.close()


def test_store_reports_collisions_and_keeps_both_columns(tmp_path, caplog):
    root = _project(tmp_path / "p", scenes=("S0",), extra={"gpu_int_mean_C0_nuclei": [1.0, 2.0, 3.0]})
    with caplog.at_level("WARNING", logger="bfs2.analytics.multi_store"):
        store = MultiProjectDataStore([_entry(root, "p")])
    try:
        cols = store.all_columns()
        assert "gpu_int_mean_C0_nuclei" in cols and f"gpu_int_mean_C0_nuclei_{BR}" in cols
        assert store.schema_report(null_threshold=None).collisions == {"p": (f"gpu_int_mean_C0_nuclei_{BR}",)}
    finally:
        store.close()
    assert "keep their full chain-suffixed names" in caplog.text


def test_store_overrides_a_features_column_named_like_a_structural_one(tmp_path, caplog):
    root = _project(tmp_path / "p", scenes=("S0",), extra={"dataset_id": ["x", "y", "z"]})
    with caplog.at_level("WARNING", logger="bfs2.analytics.multi_store"):
        store = MultiProjectDataStore([_entry(root, "p")])
    try:
        assert store._con.execute("SELECT DISTINCT dataset_id FROM merged").fetchall() == [("p",)]
    finally:
        store.close()
    assert "sets itself" in caplog.text


def test_dataset_scenes_are_natural_ordered_per_dataset(two_projects):
    store = MultiProjectDataStore(two_projects)
    try:
        assert store.dataset_scenes() == [
            ("L3", "S0"),
            ("L3", "S1"),
            ("L3", "S2"),
            ("L3", "S10"),
            ("L25", "S0"),
            ("L25", "S1"),
        ]
        raw = store.scene_ids_by_dataset()
        assert raw["L25"] == ["3500008161_20251118_Nikon1_25_40.6_S0", "3500008161_20251118_Nikon1_25_40.6_S1"]
        assert len(raw["L3"]) == 4
    finally:
        store.close()


def test_dataset_level_metadata_joins_as_varchar(two_projects):
    meta = pd.DataFrame({"dataset_id": ["L3", "L25"], "Metadata_LaserPower": [3.15, 25.0]})
    store = MultiProjectDataStore(two_projects, metadata=meta)
    try:
        types = store._merged_types()
        assert types["Metadata_LaserPower"].upper().startswith("VARCHAR")
        rows = dict(store._con.execute("SELECT DISTINCT dataset_id, Metadata_LaserPower FROM merged").fetchall())
        assert rows == {"L3": "3.15", "L25": "25.0"}
        assert store._con.execute("SELECT COUNT(*) FROM merged").fetchone() == (18,)
        assert "Metadata_LaserPower" in store.categorical_columns()
        assert "Metadata_LaserPower" not in store.numeric_feature_columns()
    finally:
        store.close()


def test_scene_level_metadata_from_a_harvester_frame(two_projects, caplog):
    frame = pd.DataFrame(
        {
            "scene_id": ["3500008161_20251118_Nikon1_3.15_40.6_S0", "3500008161_20251118_Nikon1_25_40.6_S1"],
            "Metadata_Project": ["L3", "L25"],
            "Metadata_Well": ["F10", "C10"],
            "Metadata_FeatureChain": [BR, BR],
            "Metadata__source_Well": ["filelist", "filelist"],
        }
    ).astype("string")
    store = MultiProjectDataStore(two_projects)
    try:
        with caplog.at_level("WARNING", logger="bfs2.analytics.multi_store"):
            store.set_metadata(frame)
        wells = store._con.execute(
            "SELECT dataset_id, scene_key, Metadata_Well FROM merged WHERE Metadata_Well IS NOT NULL "
            "GROUP BY ALL ORDER BY 1"
        ).fetchall()
        assert wells == [("L25", "S1", "C10"), ("L3", "S0", "F10")]
        cols = store.all_columns()
        assert "Metadata__source_Well" not in cols
        assert cols.count(FEATURE_CHAIN_COLUMN) == 1
        assert store.metadata_frame is not None and "Metadata_Project" in store.metadata_frame.columns
        # Provenance is not joined, but it stays on the stored frame.
        assert store.metadata_frame["Metadata__source_Well"].tolist() == ["filelist", "filelist"]
        assert "already exist" not in caplog.text
        store.set_metadata(None)
        assert "Metadata_Well" not in store.all_columns()
    finally:
        store.close()


def test_scene_key_metadata_joins_on_the_normalized_scene(two_projects):
    meta = pd.DataFrame({"dataset_id": ["L3"], "scene_key": ["S10"], "Metadata_Treatment": ["DMSO"]})
    store = MultiProjectDataStore(two_projects, metadata=meta)
    try:
        rows = store._con.execute(
            "SELECT DISTINCT dataset_id, scene_key FROM merged WHERE Metadata_Treatment = 'DMSO'"
        ).fetchall()
        assert rows == [("L3", "S10")]
    finally:
        store.close()


def test_metadata_with_repeated_keys_is_refused(two_projects):
    meta = pd.DataFrame({"dataset_id": ["L3", "L3"], "Metadata_Batch": ["1", "2"]})
    store = MultiProjectDataStore(two_projects)
    try:
        with pytest.raises(ValueError, match="repeated"):
            store.set_metadata(meta)
    finally:
        store.close()


def test_metadata_needs_a_dataset_column(two_projects):
    store = MultiProjectDataStore(two_projects)
    try:
        with pytest.raises(ValueError, match="dataset_id"):
            store.set_metadata(pd.DataFrame({"Metadata_Batch": ["1"]}))
    finally:
        store.close()


def test_metadata_columns_the_store_has_are_ignored_with_a_warning(two_projects, caplog):
    meta = pd.DataFrame({"dataset_id": ["L3", "L25", "ghost"], "scene_key": ["x", "y", "z"], "Metadata_B": list("abc")})
    meta["cp_Solidity_C0_nuclei"] = "1"
    store = MultiProjectDataStore(two_projects)
    try:
        with caplog.at_level("WARNING", logger="bfs2.analytics.multi_store"):
            store.set_metadata(meta)
        assert store.ignored_metadata_columns == ("cp_Solidity_C0_nuclei",)
        assert store._merged_types()["cp_Solidity_C0_nuclei"].upper() == "DOUBLE"
    finally:
        store.close()
    assert "already exist" in caplog.text
    assert "ghost" in caplog.text


def test_schema_report_on_a_store_lists_partial_columns_and_nulls(tmp_path):
    a = _project(tmp_path / "a", scenes=("S0",), extra={"cp_Contrast_3_00_64_C0_nuclei": [1.0, None, None]})
    b = _project(tmp_path / "b", scenes=("S0",))
    store = MultiProjectDataStore([_entry(a, "a"), _entry(b, "b")])
    try:
        report = store.schema_report()
        assert report.partial["cp_Contrast_3_00_64_C0_nuclei"] == ("a",)
        assert report.missing("b") == ("cp_Contrast_3_00_64_C0_nuclei",)
        assert report.high_null["a"]["cp_Contrast_3_00_64_C0_nuclei"] == pytest.approx(0.6667, abs=1e-3)
        assert "predicted_class" in report.high_null["a"]  # all NULL: no classifier
        assert "cp_Contrast_3_00_64_C0_nuclei" not in report.high_null.get("b", {})
        assert report.renamed == {"a": 2, "b": 2}
        assert report.chains == {"a": BR, "b": BR}
        assert store.schema_report(null_threshold=None).high_null == {}
    finally:
        store.close()


def test_materialization_follows_source_format_and_budget(tmp_path):
    a = _project(tmp_path / "a", parquet=True)
    b = _project(tmp_path / "b", parquet=True)
    entries = [_entry(a, "a"), _entry(b, "b")]
    cases = [({}, True), ({"cells_budget": 1}, False), ({"materialize": True, "cells_budget": 1}, True)]
    for kwargs, expected in cases:
        store = MultiProjectDataStore(entries, **kwargs)
        try:
            assert store.materialized is expected, kwargs
            kinds = {r[0] for r in store._con.execute("SELECT table_name FROM duckdb_tables()").fetchall()}
            assert ("__dv_union" in kinds) is expected
            assert store.dataset_row_counts() == {"a": 12, "b": 12}
        finally:
            store.close()


def test_load_feature_frame_projects_columns_and_caps_each_group(two_projects):
    store = MultiProjectDataStore(two_projects)
    try:
        full = load_feature_frame(store, ["gpu_int_mean_C0_nuclei"])
        assert list(full.columns) == ["dataset_id", "scene_key", "gpu_int_mean_C0_nuclei"]
        assert len(full) == 18
        one = load_feature_frame(store, ["gpu_int_mean_C0_nuclei"], max_rows_per_group=5, seed=1)
        two = load_feature_frame(store, ["gpu_int_mean_C0_nuclei"], max_rows_per_group=5, seed=1)
        assert one["dataset_id"].value_counts().to_dict() == {"L3": 5, "L25": 5}
        pd.testing.assert_frame_equal(
            one.sort_values(list(one.columns)).reset_index(drop=True),
            two.sort_values(list(two.columns)).reset_index(drop=True),
        )
        with pytest.raises(KeyError, match="nope"):
            load_feature_frame(store, ["nope"])
        with pytest.raises(ValueError, match="positive"):
            load_feature_frame(store, ["gpu_int_mean_C0_nuclei"], max_rows_per_group=0)
    finally:
        store.close()


def test_load_feature_frame_reads_any_column_name_the_store_has(tmp_path):
    # Regression: the projection refused names that are not plain identifiers, so batch QC could
    # not group by a plate-map column such as 'Metadata_Compound Name'. Quoting keeps them safe.
    odd = {"Metadata_Compound Name": ["DMSO", "Taxol", "DMSO"] * 4, 'ratio "raw"': [1.0, 2.0, 3.0] * 4}
    a = _project(tmp_path / "plate_a", extra=odd)
    store = MultiProjectDataStore([_entry(a, "A")])
    try:
        frame = load_feature_frame(store, ['ratio "raw"'], group_column="Metadata_Compound Name", max_rows_per_group=2)
        assert list(frame.columns) == ["dataset_id", "scene_key", "Metadata_Compound Name", 'ratio "raw"']
        assert frame["Metadata_Compound Name"].value_counts().to_dict() == {"DMSO": 2, "Taxol": 2}
        with pytest.raises(KeyError, match="DROP"):
            load_feature_frame(store, ['x"; DROP TABLE merged; --'])
    finally:
        store.close()


def test_store_rejects_bad_arguments(tmp_path, two_projects):
    with pytest.raises(ValueError, match="at least one"):
        MultiProjectDataStore([])
    with pytest.raises(ValueError, match="more than one project"):
        MultiProjectDataStore([two_projects[0], two_projects[0]])
    with pytest.raises(ValueError, match="memory_limit"):
        MultiProjectDataStore(two_projects, memory_limit="lots; DROP")


def test_store_applies_duckdb_settings(tmp_path, two_projects):
    store = MultiProjectDataStore(two_projects, memory_limit="1GB", temp_directory=tmp_path / "spill")
    try:
        assert "spill" in store._con.execute("SELECT current_setting('temp_directory')").fetchone()[0]
        assert store._con.execute("SELECT current_setting('memory_limit')").fetchone()[0]
    finally:
        store.close()


def test_from_workspace_uses_its_chain_policy(tmp_path):
    a = _project(tmp_path / "a", chain=BR)
    _project(a, chain=DN)
    b = _project(tmp_path / "b", chain=DN)
    ws = ViewerWorkspace(name="w", projects=[_entry(a, "a"), _entry(b, "b")], chain=DN)
    store = MultiProjectDataStore.from_workspace(ws)
    try:
        assert store.chains == {"a": DN, "b": DN}
    finally:
        store.close()


def test_is_stale_detects_a_changed_features_table(two_projects):
    store = MultiProjectDataStore(two_projects)
    try:
        assert not store.is_stale()
        csv = two_projects[1].root / "features" / f"{BR}_features.csv"
        later = time.time() + 10
        os.utime(csv, (later, later))
        assert store.is_stale()
        csv.unlink()
        assert store.is_stale()
    finally:
        store.close()


def test_store_has_predictions_from_any_project(tmp_path):
    a = _project(tmp_path / "a", scenes=("S0",))
    b = _project(tmp_path / "b", scenes=("S0",))
    pdir = b / "classifier_predictions" / "rf_run"
    pdir.mkdir(parents=True)
    pd.DataFrame(
        {
            "scene_id": ["3500008161_20251118_Nikon1_3.15_40.6_S0"] * 3,
            "timepoint": [0, 0, 0],
            "object_id": [1, 2, 3],
            "predicted_class": ["interphase", "mitotic", "interphase"],
            "confidence": [0.9, 0.8, 0.7],
        }
    ).to_csv(pdir / "predictions.csv", index=False)
    store = MultiProjectDataStore([_entry(a, "a"), _entry(b, "b")])
    try:
        assert isinstance(store.sources, DataSources)
        assert store.sources.predictions_name == "classifier_predictions/rf_run"
        rows = dict(store._con.execute("SELECT dataset_id, COUNT(predicted_class) FROM merged GROUP BY 1").fetchall())
        assert rows == {"a": 0, "b": 3}
    finally:
        store.close()


# ------------------------------------------------------- composite scenes (P3-11)


def test_scenes_are_composite_and_labelled_by_project(two_projects):
    store = MultiProjectDataStore(two_projects)
    try:
        assert store.scenes() == ["L3::S0", "L3::S1", "L3::S2", "L3::S10", "L25::S0", "L25::S1"]
        labels = store.scene_labels()
        assert labels["L3::S10"] == "Laser 3 :: S10" and labels["L25::S1"] == "L25 :: S1"
    finally:
        store.close()


def test_a_composite_scene_narrows_to_its_own_project_and_caches_apart(two_projects):
    # The query memo keys on the scene: before composite scenes kept their dataset,
    # L3::S0 and L25::S0 both reduced to S0 and shared one cached (wrong) result.
    from bfs2.analytics.track_data import FilterSpec

    store = MultiProjectDataStore(two_projects)
    try:
        first = store.get_object_rows(["dataset_id", "object_id"], scene="L3::S0", spec=FilterSpec(), limit=100)
        second = store.get_object_rows(["dataset_id", "object_id"], scene="L25::S0", spec=FilterSpec(), limit=100)
        assert set(first["dataset_id"]) == {"L3"} and len(first) == 3
        assert set(second["dataset_id"]) == {"L25"} and len(second) == 3
        spec = FilterSpec(scene="L25::S1")
        assert set(store.get_object_rows(["dataset_id"], spec=spec, limit=100)["dataset_id"]) == {"L25"}
        # The scene clause keeps its "scene" key, so leave-one-out impacts can omit it.
        assert [p[0] for p in store._ordinary_parts(spec)] == ["scene"]
        # A plain scene key still matches that scene in every project.
        plain = store.get_object_rows(["dataset_id"], scene="S0", spec=FilterSpec(), limit=100)
        assert set(plain["dataset_id"]) == {"L3", "L25"}
    finally:
        store.close()


def test_track_ids_of_a_composite_scene_come_from_its_project(tmp_path):
    a = _project(tmp_path / "a", scenes=("S0",))
    b = _project(tmp_path / "b", scenes=("S0",))
    _track(a, "run_20250101_000000", "3500008161_20251118_Nikon1_3.15_40.6_S0", [7, 8, 9])
    _track(b, "run_20250101_000000", "3500008161_20251118_Nikon1_3.15_40.6_S0", [1, 2, 3])
    store = MultiProjectDataStore([_entry(a, "a"), _entry(b, "b")])
    try:
        assert store.track_ids("a::S0") == [7, 8, 9]
        assert store.track_ids("b::S0") == [1, 2, 3]
        assert store.track_ids("S0") == [1, 2, 3, 7, 8, 9]
    finally:
        store.close()


def _tracked_copies(tmp_path):
    """Two copies of one tracked project (one scene, tracks 7-9 in "a" and 1-3 in "b"), with centroids."""
    stem = "3500008161_20251118_Nikon1_3.15_40.6"
    extra = {
        "gpu_centroid_x_um_C0_nuclei": [1.0, 2.0, 3.0],
        "gpu_centroid_y_um_C0_nuclei": [4.0, 5.0, 6.0],
        "gpu_centroid_z_um_C0_nuclei": [7.0, 8.0, 9.0],
    }
    a = _project(tmp_path / "a", scenes=("S0",), extra=extra)
    b = _project(tmp_path / "b", scenes=("S0",), extra=extra)
    _track(a, "run_20250101_000000", f"{stem}_S0", [7, 8, 9])
    _track(b, "run_20250101_000000", f"{stem}_S0", [1, 2, 3])
    return MultiProjectDataStore([_entry(a, "a"), _entry(b, "b")])


def test_track_only_queries_narrow_a_composite_scene_to_its_project(tmp_path):
    # Regression: get_track_centroids, short_tracks and the lineage diagnostics frame
    # compared the composite "b::S0" with plain scene keys (scene_key = ?) and returned
    # nothing when two tracked projects were compared.
    store = _tracked_copies(tmp_path)
    try:
        centroids = store.get_track_centroids(2, scene="b::S0")
        assert centroids["object_id"].tolist() == [2]
        assert centroids["gpu_centroid_x_um_C0_nuclei"].tolist() == [2.0]
        assert store.get_track_centroids(2, scene="a::S0").empty  # track 2 is b's
        assert sorted(store.short_tracks(2, scene="a::S0")["track_id"]) == [7, 8, 9]
        assert sorted(store.short_tracks(2, scene="b::S0")["track_id"]) == [1, 2, 3]
        frame = store.get_instance_diagnostics_frame("b::S0")
        assert frame["track_id"].tolist() == [1, 2, 3] and frame["centroid_z"].tolist() == [7.0, 8.0, 9.0]
        # The 3-D centroid view was already narrowed (it goes through the filter clauses).
        assert sorted(store.get_track_centroids_3d(scene="a::S0")["track_id"]) == [7, 8, 9]
        # A plain scene key still spans every project.
        assert sorted(store.short_tracks(2, scene="S0")["track_id"]) == [1, 2, 3, 7, 8, 9]
    finally:
        store.close()


def test_a_plain_scene_keeps_each_projects_same_numbered_tracks_apart(tmp_path):
    # Regression: _track_scope dropped dataset_id for any single scene, but a plain "S0" is that scene
    # of every project, so both projects' track 1 became one track (averaged centroids and volumes).
    from bfs2.analytics.track_data import FilterSpec

    stem = "3500008161_20251118_Nikon1_3.15_40.6"
    a = _project(tmp_path / "a", scenes=("S0",), extra={"gpu_centroid_x_um_C0_nuclei": [1.0, 2.0, 3.0]})
    b = _project(tmp_path / "b", scenes=("S0",), extra={"gpu_centroid_x_um_C0_nuclei": [11.0, 12.0, 13.0]})
    _track(a, "run_20250101_000000", f"{stem}_S0", [1, 2, 3])
    _track(b, "run_20250101_000000", f"{stem}_S0", [1, 2, 3])
    store = MultiProjectDataStore([_entry(a, "a"), _entry(b, "b")])
    try:
        assert store.track_count(scene="S0") == 6
        plain = store.get_track_centroids_3d(scene="S0")
        assert plain.set_index(["dataset_id", "track_id"])["centroid_x"].to_dict() == {
            ("a", 1): 1.0,
            ("a", 2): 2.0,
            ("a", 3): 3.0,
            ("b", 1): 11.0,
            ("b", 2): 12.0,
            ("b", 3): 13.0,
        }
        assert store.track_volumes(scene="S0") == {}  # every id names a track in both projects
        # A composite scene, or a plain one with spec.datasets naming one project, is one project's scene.
        one = store.get_track_centroids_3d(spec=FilterSpec(scene="S0", datasets=("b",)))
        assert "dataset_id" not in one.columns and one["centroid_x"].tolist() == [11.0, 12.0, 13.0]
        composite = store.get_track_centroids_3d(scene="a::S0")
        assert "dataset_id" not in composite.columns and composite["centroid_x"].tolist() == [1.0, 2.0, 3.0]
        assert store.track_count(scene="a::S0") == 3
    finally:
        store.close()


def test_project_select_never_writes_a_cache_into_the_project(tmp_path):
    # Settled inputs (no racy-mtime skip): a caching store would write <root>/.data_viewer/cache.
    root = _project(tmp_path / "p", parquet=True)
    old = time.time() - 3600
    for path in root.rglob("*"):
        os.utime(path, (old, old))
    recorder = multi_store._ProjectSelect(discover_sources(root))
    try:
        assert recorder.select_sql.upper().startswith("SELECT")
    finally:
        recorder.close()
    writer = getattr(recorder, "_cache_writer", None)
    if writer is not None:
        writer.join(10)
    assert not (root / ".data_viewer").exists()


def test_viewer_features_resolver_keeps_parquet_copies_outside_the_project(tmp_path, monkeypatch):
    from bfs2.analytics.feature_cache import USER_CACHE_HOME

    assert multi_store.viewer_cache_root() == USER_CACHE_HOME / "batch_qc"
    cache = tmp_path / "user"
    monkeypatch.setattr(multi_store, "viewer_cache_root", lambda: cache)
    root = _project(tmp_path / "p")
    before = sorted(p.as_posix() for p in root.rglob("*"))
    resolved = multi_store.viewer_features_resolver()(root / "features" / f"{BR}_features.csv")
    assert resolved.is_relative_to(cache) and resolved.suffix == ".parquet"
    assert sorted(p.as_posix() for p in root.rglob("*")) == before
    explicit = multi_store.viewer_features_resolver(tmp_path / "other")(root / "features" / f"{BR}_features.csv")
    assert explicit.is_relative_to(tmp_path / "other")
