"""Store queries behind the Data Viewer's embedding panel (``StoreEmbeddingMixin``).

Each test builds a tiny project under ``tmp_path``; the dedup tests then replace the store's
``merged`` table with crafted rows so a fanned-out object can be expressed directly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("duckdb")

from bfs2.analytics import embedding as emb
from bfs2.analytics.store_embedding import EMBEDDING_UNIT_KEYS, _aggregate, _unit, is_prediction_column
from bfs2.analytics.track_data import FilterSpec, TrackDataStore, discover_sources


def _project(root: Path, sizes: dict[str, int], *, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    rows = []
    for scene, n in sizes.items():
        for i in range(n):
            rows.append(
                {
                    "scene_id": scene,
                    "timepoint": 0,
                    "object_id": i + 1,
                    "gpu_volume_um3_C0_nuclei": float(rng.uniform(100, 1000)),
                    "gpu_int_mean_C0_nuclei": float(rng.uniform(0, 1)),
                    "cp_Center_X_C0_nuclei": float(i),
                }
            )
    feat = root / "features"
    feat.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(feat / "features.parquet")
    return root


def _store(root: Path) -> TrackDataStore:
    return TrackDataStore(discover_sources(root), use_cache=False)


def _replace_merged(store: TrackDataStore, frame: pd.DataFrame) -> None:
    store._con.register("__test_merged", frame)
    store._con.execute("CREATE OR REPLACE TABLE merged AS SELECT * FROM __test_merged")
    store._con.unregister("__test_merged")
    store._query_cache.clear()


def _fanned_out() -> pd.DataFrame:
    """Object 1 of S0 appears three times (two runs' tracks plus an untracked row)."""
    return pd.DataFrame(
        {
            "scene_key": ["S0", "S0", "S0", "S0", "S1"],
            "timepoint": [0, 0, 0, 0, 0],
            "object_id": [1, 1, 1, 2, 1],
            "track_id": pd.array([None, 7, 9, None, 3], dtype="Int64"),
            "predicted_class": ["a", "b", "c", "a", None],
            "f1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "f2": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )


@pytest.fixture
def store(tmp_path):
    s = _store(_project(tmp_path, {"S0": 1000, "S1": 1000, "S2": 20}))
    yield s
    s.close()


@pytest.mark.unit
def test_embedding_unit_keys_lists_the_present_key_columns(store):
    assert store.embedding_unit_keys("object") == ["scene_key", "timepoint", "object_id"]
    assert store.embedding_unit_keys("track") == ["scene_key", "track_id"]
    assert store.embedding_unit_keys("site") == ["scene_key"]
    with pytest.raises(ValueError, match="Unknown embedding unit"):
        store.embedding_unit_keys("well")


@pytest.mark.unit
def test_unit_rejects_unknown_names():
    assert _unit("object") == "object"
    assert set(EMBEDDING_UNIT_KEYS) == set(emb.EMBEDDING_UNITS)
    with pytest.raises(ValueError, match="object, track, site"):
        _unit("cell")


@pytest.mark.unit
def test_aggregate_uses_median_for_numbers_and_mode_otherwise():
    types = {"v": "DOUBLE", "c": "VARCHAR"}
    assert _aggregate("v", types) == 'median("v") AS "v"'
    assert _aggregate("c", types) == 'mode("c") AS "c"'


@pytest.mark.unit
def test_embedding_frame_object_unit_returns_every_object_with_its_total(store):
    frame, n_total = store.embedding_frame(["gpu_volume_um3_C0_nuclei"])
    assert n_total == 2020
    assert len(frame) == 2020
    assert list(frame.columns) == ["scene_key", "timepoint", "object_id", "track_id", "gpu_volume_um3_C0_nuclei"]
    assert frame["track_id"].isna().all()
    assert frame[["scene_key", "timepoint", "object_id"]].duplicated().sum() == 0


@pytest.mark.unit
def test_embedding_frame_object_unit_keeps_one_row_per_object_tracked_first(store):
    _replace_merged(store, _fanned_out())
    frame, n_total = store.embedding_frame(["f1"])
    assert n_total == 3
    s0 = frame[(frame.scene_key == "S0") & (frame.object_id == 1)]
    assert len(s0) == 1
    # The tracked rows win over the untracked one (NULLS LAST), lowest track id first.
    assert float(s0["f1"].iloc[0]) == 2.0
    assert int(s0["track_id"].iloc[0]) == 7


@pytest.mark.unit
def test_embedding_frame_stratified_cap_keeps_small_strata_and_is_reproducible(store):
    frame, n_total = store.embedding_frame(["gpu_volume_um3_C0_nuclei"], cap=300, seed=1)
    assert n_total == 2020
    assert len(frame) == 300
    counts = frame.groupby("scene_key").size().to_dict()
    assert counts["S2"] == 20  # the floor keeps every row of the small scene
    again, _ = store.embedding_frame(["gpu_volume_um3_C0_nuclei"], cap=300, seed=1)
    pd.testing.assert_frame_equal(frame, again)
    other, _ = store.embedding_frame(["gpu_volume_um3_C0_nuclei"], cap=300, seed=2)
    assert set(other.object_id[other.scene_key == "S0"]) != set(frame.object_id[frame.scene_key == "S0"])


@pytest.mark.unit
def test_the_stratified_sample_does_not_depend_on_the_tables_row_order(store):
    # Regression (found by the follow-up 22 live check): the strata reached the largest-remainder
    # quota in the order DuckDB's GROUP BY returned them, which follows the table's row order, so
    # tied strata traded their extra row and the same seed drew another sample (a plate map
    # embedded 2,513 objects on one run and 2,514 on the next).
    rows = pd.DataFrame(
        {
            "scene_key": np.repeat([f"S{s}" for s in range(7)], 30),
            "timepoint": 0,
            "object_id": np.tile(np.arange(1, 31), 7),
            "track_id": pd.array([None] * 210, dtype="Int64"),
            "f1": np.arange(210, dtype=np.float64),
        }
    )
    samples = []
    for ordered in (rows, rows.sort_values(["scene_key", "object_id"], ascending=False, ignore_index=True)):
        _replace_merged(store, ordered)
        sample, n_total = store.embedding_frame(["f1"], cap=100, floor=0)
        samples.append(sample)
    # 100 over seven strata of 30 is 14 each plus two extra rows, which tie on every stratum.
    assert n_total == 210 and len(samples[0]) == 100
    pd.testing.assert_frame_equal(samples[0], samples[1])


@pytest.mark.unit
def test_embedding_frame_cap_without_strata_samples_by_hash(store):
    frame, n_total = store.embedding_frame(["gpu_volume_um3_C0_nuclei"], cap=50, strata=())
    assert n_total == 2020
    assert len(frame) == 50
    assert list(frame.columns)[:3] == ["scene_key", "timepoint", "object_id"]


@pytest.mark.unit
def test_embedding_frame_floor_overrides_the_default(store):
    frame, _ = store.embedding_frame(["gpu_volume_um3_C0_nuclei"], cap=300, floor=5)
    assert len(frame) == 300
    assert frame.groupby("scene_key").size()["S2"] < 20


@pytest.mark.unit
def test_embedding_frame_scene_and_spec_narrow_the_rows(store):
    frame, n_total = store.embedding_frame(["gpu_volume_um3_C0_nuclei"], scene="Position_S2")
    assert n_total == 20
    assert set(frame.scene_key) == {"S2"}
    spec = FilterSpec(numeric_ranges=(("gpu_volume_um3_C0_nuclei", 0.0, 500.0),))
    narrowed, n = store.embedding_frame(["gpu_volume_um3_C0_nuclei"], spec=spec)
    assert n == len(narrowed)
    assert narrowed["gpu_volume_um3_C0_nuclei"].max() <= 500.0


@pytest.mark.unit
def test_embedding_frame_defaults_to_every_numeric_feature(store):
    frame, _ = store.embedding_frame(cap=10)
    assert {"gpu_volume_um3_C0_nuclei", "gpu_int_mean_C0_nuclei", "cp_Center_X_C0_nuclei"} <= set(frame.columns)


@pytest.mark.unit
def test_embedding_frame_track_unit_takes_medians_and_first_timepoint(store):
    merged = pd.DataFrame(
        {
            "scene_key": ["S0"] * 4 + ["S1"] * 2,
            "timepoint": [0, 1, 2, 0, 3, 4],
            "object_id": [1, 1, 1, 2, 1, 1],
            "track_id": pd.array([5, 5, 5, None, 5, 5], dtype="Int64"),
            "f1": [1.0, 2.0, 9.0, 100.0, 4.0, 6.0],
            "batch": ["x", "x", "y", "z", "q", "q"],
        }
    )
    _replace_merged(store, merged)
    frame, n_total = store.embedding_frame(["f1"], unit="track", extra_columns=["batch"])
    assert n_total == 2
    by_scene = frame.set_index("scene_key")
    assert by_scene.loc["S0", "f1"] == 2.0
    assert by_scene.loc["S0", "timepoint"] == 0
    assert by_scene.loc["S1", "timepoint"] == 3
    assert by_scene.loc["S0", "batch"] == "x"


@pytest.mark.unit
def test_embedding_frame_track_unit_refuses_an_untracked_table(store):
    with pytest.raises(ValueError, match="no tracked objects"):
        store.embedding_frame(["gpu_volume_um3_C0_nuclei"], unit="track")


@pytest.mark.unit
def test_embedding_frame_site_unit_gives_one_median_row_per_scene(store):
    frame, n_total = store.embedding_frame(["cp_Center_X_C0_nuclei"], unit="site")
    assert n_total == 3
    medians = frame.set_index("scene_key")["cp_Center_X_C0_nuclei"]
    assert medians["S2"] == pytest.approx(9.5)
    assert medians["S0"] == pytest.approx(499.5)


@pytest.mark.unit
@pytest.mark.parametrize("bad", ["x; DROP TABLE merged", "not_a_column"])
def test_embedding_frame_rejects_unsafe_and_unknown_columns(store, bad):
    with pytest.raises(ValueError):
        store.embedding_frame([bad])


@pytest.mark.unit
def test_embedding_frame_for_pulls_the_kept_columns_at_the_method_cap(store):
    cfg = emb.EmbeddingConfig(method="tsne", max_objects=100)
    frame, n_total = store.embedding_frame_for(cfg)
    assert n_total == 2020
    assert len(frame) == 100
    # Position columns are never embedded, so they are not even pulled.
    assert "cp_Center_X_C0_nuclei" not in frame.columns
    assert "gpu_volume_um3_C0_nuclei" in frame.columns


@pytest.mark.unit
def test_embedding_frame_for_honours_columns_scene_and_filtered_only(store):
    spec = FilterSpec(numeric_ranges=(("gpu_volume_um3_C0_nuclei", 0.0, 400.0),))
    cfg = emb.EmbeddingConfig(scene="S0", filtered_only=True, filter_spec=spec)
    frame, n_total = store.embedding_frame_for(cfg, columns=["gpu_volume_um3_C0_nuclei", "missing_col"])
    assert set(frame.scene_key) == {"S0"}
    assert n_total == len(frame) < 1000
    assert "gpu_int_mean_C0_nuclei" not in frame.columns
    unfiltered, n_all = store.embedding_frame_for(emb.EmbeddingConfig(filter_spec=spec))
    assert n_all == 2020


@pytest.mark.unit
def test_embedding_frame_for_carries_the_batch_column(store):
    _replace_merged(store, _fanned_out())
    frame, _ = store.embedding_frame_for(emb.EmbeddingConfig(batch_column="predicted_class"), columns=["f1", "f2"])
    assert "predicted_class" in frame.columns


@pytest.mark.unit
def test_object_rows_for_keys_follows_the_keys_order_and_flags_the_filter(store):
    keys = pd.DataFrame(
        {"scene_key": ["S1", "S0", "S0", "S9"], "timepoint": [0, 0, 0, 0], "object_id": [5, 3, 1000, 1]}
    )
    spec = FilterSpec(scene="S0")
    rows = store.object_rows_for_keys(keys, ["gpu_volume_um3_C0_nuclei", "scene_key"], spec)
    assert list(rows.columns) == ["gpu_volume_um3_C0_nuclei", "scene_key", "__in_filter"]
    assert rows["scene_key"].tolist()[:3] == ["S1", "S0", "S0"]
    assert rows["__in_filter"].tolist() == [False, True, True, False]
    assert pd.isna(rows["scene_key"].iloc[3])  # a key the table does not hold


@pytest.mark.unit
def test_object_rows_for_keys_without_a_filter_marks_every_row_in(store):
    keys = pd.DataFrame({"scene_key": ["S0", "S2"], "timepoint": [0.0, 0.0], "object_id": [1.0, 2.0]})
    rows = store.object_rows_for_keys(keys, [])
    assert rows["__in_filter"].tolist() == [True, True]
    assert list(rows.columns) == ["__in_filter"]


@pytest.mark.unit
def test_object_rows_for_keys_dedups_a_fanned_out_object(store):
    _replace_merged(store, _fanned_out())
    keys = pd.DataFrame({"scene_key": ["S0", "S1"], "timepoint": [0, 0], "object_id": [1, 1]})
    rows = store.object_rows_for_keys(keys, ["predicted_class", "track_id"], FilterSpec(classes=("b",)))
    assert len(rows) == 2
    assert rows["track_id"].tolist() == [7, 3]
    assert rows["__in_filter"].tolist() == [True, False]


@pytest.mark.unit
def test_object_rows_for_keys_aggregates_tracks_and_sites(store):
    _replace_merged(store, _fanned_out())
    tracks = pd.DataFrame({"scene_key": ["S0", "S1", "S0"], "track_id": [9, 3, 7]})
    rows = store.object_rows_for_keys(tracks, ["f1", "predicted_class"], FilterSpec(classes=("c",)), unit="track")
    assert rows["f1"].tolist() == [3.0, 5.0, 2.0]
    assert rows["__in_filter"].tolist() == [True, False, False]
    sites = pd.DataFrame({"scene_key": ["S1", "S0"]})
    site_rows = store.object_rows_for_keys(sites, ["f2"], unit="site")
    assert site_rows["f2"].tolist() == [50.0, 25.0]
    assert site_rows["__in_filter"].tolist() == [True, True]


@pytest.mark.unit
def test_object_rows_for_keys_needs_the_unit_key_columns(store):
    with pytest.raises(ValueError, match="key columns"):
        store.object_rows_for_keys(pd.DataFrame({"x": [1.0]}), ["gpu_volume_um3_C0_nuclei"])


@pytest.mark.unit
def test_object_rows_for_keys_repeats_a_track_group_for_repeated_keys(store):
    merged = pd.DataFrame({"scene_key": ["S0", "S0"], "track_id": pd.array([1, 1], dtype="Int64"), "v": [1.0, 2.0]})
    _replace_merged(store, merged)
    keys = pd.DataFrame({"scene_key": ["S0", "S0"], "track_id": [1, 1]})
    rows = store.object_rows_for_keys(keys, ["v"], unit="track")
    assert rows["v"].tolist() == [1.5, 1.5]


@pytest.mark.unit
def test_object_rows_for_keys_rejects_keys_that_match_several_rows(store):
    merged = pd.DataFrame({"scene_key": ["S0", "S0"], "timepoint": [0, 1], "object_id": [1, 1], "v": [1.0, 2.0]})
    _replace_merged(store, merged)
    # Without the timepoint, (scene_key, object_id) names an object at two timepoints.
    keys = pd.DataFrame({"scene_key": ["S0"], "object_id": [1]})
    with pytest.raises(ValueError, match="do not identify one row each"):
        store.object_rows_for_keys(keys, ["v"])


# ------------------------------------------------------------------ signature


def _classifier_run(root: Path, run: str, classes: tuple[str, ...]) -> None:
    """A prediction run naming every object of the project's features table."""
    objects = pd.read_parquet(root / "features" / "features.parquet")[["scene_id", "timepoint", "object_id"]]
    objects["predicted_class"] = [classes[i % len(classes)] for i in range(len(objects))]
    objects["confidence"] = 0.9
    folder = root / "classifier_predictions" / run
    folder.mkdir(parents=True)
    objects.to_csv(folder / "predictions.csv", index=False)


def _metadata_override(root: Path, value: str) -> None:
    folder = root / ".data_viewer"
    folder.mkdir(exist_ok=True)
    pd.DataFrame({"scene_id": ["S0"], "column": ["Metadata_Compound"], "value": [value]}).to_csv(
        folder / "metadata_overrides.csv", index=False
    )


def _sources_store(root: Path, **kwargs) -> TrackDataStore:
    return TrackDataStore(discover_sources(root, **kwargs), use_cache=False)


@pytest.fixture
def classified(tmp_path):
    """A project with two classifier runs and a metadata override, opened three ways."""
    root = _project(tmp_path / "proj", {"S0": 30, "S1": 30})
    _classifier_run(root, "run1", ("a", "b"))
    _classifier_run(root, "run2", ("b", "a"))
    _metadata_override(root, "DMSO")
    stores = {
        "run1": _sources_store(root, predictions_name="classifier_predictions/run1"),
        "run2": _sources_store(root, predictions_name="classifier_predictions/run2"),
        "compared": _sources_store(
            root,
            predictions_name="classifier_predictions/run2",
            extra_predictions_names=["classifier_predictions/run1"],
        ),
    }
    yield root, stores
    for s in stores.values():
        s.close()


@pytest.mark.unit
def test_is_prediction_column_names_the_classifier_outputs():
    for column in ("predicted_class", "confidence", "class__run1", "conf__run1"):
        assert is_prediction_column(column)
    for column in ("gpu_volume_um3_C0_nuclei", "Metadata_Plate", "scene_key", "classes", "confidence_x"):
        assert not is_prediction_column(column)


@pytest.mark.unit
def test_embedding_signature_ignores_the_classifier_and_the_metadata_files(classified):
    # Follow-up 22: the map key covered the prediction files, so a classifier switch threw away
    # every computed UMAP, PaCMAP and t-SNE map, although its coordinates depend only on the
    # feature values and the rows. The metadata files (a plate-map save) are the same case.
    root, stores = classified
    config = emb.EmbeddingConfig(method="umap")
    signatures = [s.embedding_signature(config) for s in stores.values()]
    assert signatures[0] == signatures[1] == signatures[2]
    assert [Path(path).name for path, _ in signatures[0]] == ["features.parquet"]
    # ... while the store's own signature (its staleness check) does list them.
    assert len({s.sources.mtime_signature for s in stores.values()}) == 3
    _metadata_override(root, "Taxol")
    saved = _sources_store(root, predictions_name="classifier_predictions/run2")
    try:
        assert saved.sources.mtime_signature != stores["run2"].sources.mtime_signature
        assert saved.embedding_signature(config) == signatures[0]
    finally:
        saved.close()


@pytest.mark.unit
def test_embedding_signature_keeps_the_files_a_config_reads(classified):
    _, stores = classified
    run1, run2 = stores["run1"], stores["run2"]

    def names(store, config):
        return sorted(Path(path).parent.name + "/" + Path(path).name for path, _ in store.embedding_signature(config))

    # An "embed filtered objects only" map: its filter may name a class or a Metadata_ column.
    filtered = emb.EmbeddingConfig(filtered_only=True, filter_spec=FilterSpec(classes=("a",)))
    assert run1.embedding_signature(filtered) != run2.embedding_signature(filtered)
    assert names(run1, filtered) == [
        ".data_viewer/metadata_overrides.csv",
        "features/features.parquet",
        "run1/predictions.csv",
    ]
    by_class = emb.EmbeddingConfig(stratify_by=("predicted_class",))
    assert names(run2, by_class) == ["features/features.parquet", "run2/predictions.csv"]
    assert names(run1, emb.EmbeddingConfig(stratify_by=("scene_key", "conf__x"))) == [
        "features/features.parquet",
        "run1/predictions.csv",
    ]
    by_batch = emb.EmbeddingConfig(batch_column="Metadata_Compound")
    assert names(run1, by_batch) == [".data_viewer/metadata_overrides.csv", "features/features.parquet"]
    # A mapping is read like an EmbeddingRequest; no config keeps every file.
    assert run1.embedding_signature({"stratify_by": ["predicted_class"]}) == run1.embedding_signature(by_class)
    assert run1.embedding_signature() == [(p, m) for p, m in run1.sources.mtime_signature]


@pytest.mark.unit
def test_embedding_signature_tells_the_primary_run_from_a_compared_one(classified):
    # Regression (#913 review): with run1 compared against run2, swapping which run is primary
    # listed the same sorted files, so a filtered map kept the previous classifier's objects.
    root, stores = classified
    swapped = _sources_store(
        root,
        predictions_name="classifier_predictions/run1",
        extra_predictions_names=["classifier_predictions/run2"],
    )
    try:
        compared = stores["compared"]
        filtered = emb.EmbeddingConfig(filtered_only=True, filter_spec=FilterSpec(classes=("a",)))
        # The two stores embed different objects for the same filter...
        assert not compared.embedding_frame_for(filtered)[0].equals(swapped.embedding_frame_for(filtered)[0])
        # ... so they must not share a map.
        assert compared.embedding_signature(filtered) != swapped.embedding_signature(filtered)
        by_class = emb.EmbeddingConfig(stratify_by=("predicted_class",))
        assert compared.embedding_signature(by_class) != swapped.embedding_signature(by_class)
        assert compared.embedding_signature(by_class)[-1] == [
            "predictions",
            "classifier_predictions/run2",
            [[compared.sources.extra_predictions[0].suffix, "classifier_predictions/run1"]],
        ]
        # A map that reads no prediction column is still kept across the swap.
        plain = emb.EmbeddingConfig()
        assert compared.embedding_signature(plain) == swapped.embedding_signature(plain)
    finally:
        swapped.close()


@pytest.mark.unit
def test_a_comparisons_batch_map_sees_a_set_metadata_column_of_any_name(tmp_path):
    # Regression (#913 review): set_metadata joins any column name, but the metadata frame's
    # digest was only added for a config reading a Metadata_ column, so a map batch-corrected
    # (or stratified) by a joined "Plate" column survived a new plate assignment.
    from bfs2.analytics.multi_store import MultiProjectDataStore
    from bfs2.analytics.workspace import project_entries

    roots = {name: _project(tmp_path / name, {"S0": 10}) for name in ("A", "B")}
    ab = MultiProjectDataStore(project_entries([roots["A"], roots["B"]]))
    try:
        ab.set_metadata(pd.DataFrame({"dataset_id": ["A", "B"], "Plate": ["P1", "P2"]}))
        configs = {
            "batch": emb.EmbeddingConfig(batch_column="Plate"),
            "strata": emb.EmbeddingConfig(stratify_by=("scene_key", "Plate")),
            "plain": emb.EmbeddingConfig(),
        }
        before = {name: ab.embedding_signature(cfg) for name, cfg in configs.items()}
        ab.set_metadata(pd.DataFrame({"dataset_id": ["A", "B"], "Plate": ["P1", "P1"]}))
        assert ab.embedding_signature(configs["batch"]) != before["batch"]
        assert ab.embedding_signature(configs["strata"]) != before["strata"]
        assert ab.embedding_signature(configs["plain"]) == before["plain"]
    finally:
        ab.close()


@pytest.mark.unit
def test_embedding_signature_of_a_comparison_names_every_project(tmp_path):
    # Regression: a comparison store's sources are its FIRST project's, so the map of A+B was
    # served for A+C (same first project, same feature columns) with B's points on it.
    from bfs2.analytics.multi_store import MultiProjectDataStore
    from bfs2.analytics.workspace import project_entries

    roots = {name: _project(tmp_path / name, {"S0": 10}) for name in ("A", "B", "C")}
    _classifier_run(roots["B"], "run1", ("a", "b"))
    ab = MultiProjectDataStore(project_entries([roots["A"], roots["B"]]))
    ac = MultiProjectDataStore(project_entries([roots["A"], roots["C"]]))
    try:
        config = emb.EmbeddingConfig()
        signature = ab.embedding_signature(config)
        assert [dataset for dataset, _ in signature] == ["A", "B"]
        assert [[Path(path).name for path, _ in files] for _, files in signature] == [
            ["features.parquet"],
            ["features.parquet"],
        ]
        assert ac.embedding_signature(config) != signature
        assert len(ab.embedding_signature(emb.EmbeddingConfig(stratify_by=("predicted_class",)))[1][1]) == 2
    finally:
        ab.close()
        ac.close()


@pytest.mark.unit
def test_a_comparisons_filtered_map_sees_a_metadata_edit(tmp_path):
    """Follow-up 21: a comparison's signature named no project's metadata files and not the
    comparison's own metadata frame, so a filtered-only map kept the rows a metadata edit changed."""
    import os

    from bfs2.analytics.multi_store import MultiProjectDataStore
    from bfs2.analytics.workspace import project_entries

    roots = {name: _project(tmp_path / name, {"S0": 10}) for name in ("A", "B")}
    _metadata_override(roots["B"], "DMSO")
    entries = project_entries([roots["A"], roots["B"]])
    built = MultiProjectDataStore(entries)
    try:
        filtered = emb.EmbeddingConfig(filtered_only=True, filter_spec=FilterSpec())
        by_batch = emb.EmbeddingConfig(batch_column="Metadata_Compound")
        plain = emb.EmbeddingConfig()
        before = {
            name: built.embedding_signature(cfg) for name, cfg in (("f", filtered), ("b", by_batch), ("p", plain))
        }
        assert [Path(p).name for p, _ in before["f"][1][1]] == ["features.parquet", "metadata_overrides.csv"]
    finally:
        built.close()
    override = roots["B"] / ".data_viewer" / "metadata_overrides.csv"
    _metadata_override(roots["B"], "Taxol")
    stamp = override.stat().st_mtime_ns + 5_000_000_000
    os.utime(override, ns=(stamp, stamp))
    # The store built after the edit reads it (the one built before keeps its rows and its key).
    ab = MultiProjectDataStore(entries)
    try:
        assert ab.embedding_signature(filtered) != before["f"]
        assert ab.embedding_signature(by_batch) != before["b"]
        # A map that reads no Metadata_ column is kept, as in one project.
        assert ab.embedding_signature(plain) == before["p"]
        edited = ab.embedding_signature(filtered)
        ab.set_metadata(pd.DataFrame({"dataset_id": ["A", "B"], "Metadata_Dose": ["1", "2"]}))
        dosed = ab.embedding_signature(filtered)
        assert dosed != edited
        ab.set_metadata(pd.DataFrame({"dataset_id": ["A", "B"], "Metadata_Dose": ["1", "3"]}))
        redosed = ab.embedding_signature(filtered)
        assert redosed != dosed
        # The same metadata set again keeps the map.
        ab.set_metadata(pd.DataFrame({"dataset_id": ["A", "B"], "Metadata_Dose": ["1", "3"]}))
        assert ab.embedding_signature(filtered) == redosed
        assert ab.embedding_signature(plain) == before["p"]
    finally:
        ab.close()


@pytest.mark.unit
def test_a_comparisons_signature_names_the_metadata_its_rows_were_built_from(tmp_path):
    """W7-05: a comparison read its metadata files' CURRENT mtimes while its rows keep the values
    the build read, so a map computed after an on-disk edit (and before a rebuild) was cached
    under the edited files' key with the old rows, and the rebuilt store then reused it."""
    import os

    from bfs2.analytics.multi_store import MultiProjectDataStore
    from bfs2.analytics.workspace import project_entries

    roots = {name: _project(tmp_path / name, {"S0": 10}) for name in ("A", "B")}
    _metadata_override(roots["B"], "DMSO")
    entries = project_entries([roots["A"], roots["B"]])
    filtered = emb.EmbeddingConfig(filtered_only=True, filter_spec=FilterSpec())

    def compounds(store: MultiProjectDataStore) -> list[str]:
        sql = "SELECT DISTINCT Metadata_Compound FROM merged WHERE dataset_id = 'B'"
        return [r[0] for r in store._con.execute(sql).fetchall()]

    built = MultiProjectDataStore(entries)
    try:
        before = built.embedding_signature(filtered)
        override = roots["B"] / ".data_viewer" / "metadata_overrides.csv"
        _metadata_override(roots["B"], "Taxol")
        stamp = override.stat().st_mtime_ns + 5_000_000_000
        os.utime(override, ns=(stamp, stamp))
        # The store still holds the rows its build read, so its maps keep their key.
        assert compounds(built) == ["DMSO"]
        assert built.embedding_signature(filtered) == before
        rebuilt = MultiProjectDataStore(entries)
        try:
            assert compounds(rebuilt) == ["Taxol"]
            assert rebuilt.embedding_signature(filtered) != before
        finally:
            rebuilt.close()
    finally:
        built.close()


@pytest.mark.unit
def test_frame_digest_follows_the_frames_columns_and_values():
    from bfs2.analytics.store_embedding import _frame_digest

    frame = pd.DataFrame({"dataset_id": ["A", "B"], "Metadata_Dose": ["1", None]})
    assert _frame_digest(frame) == _frame_digest(frame.copy())
    assert _frame_digest(frame) != _frame_digest(frame.assign(Metadata_Dose=["1", "2"]))
    assert _frame_digest(frame) != _frame_digest(frame.rename(columns={"Metadata_Dose": "Metadata_Time"}))
