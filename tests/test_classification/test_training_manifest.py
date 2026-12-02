"""Stage 2: pooling several projects into one training table.

The two things that must never be quiet: a feature-column intersection (it
changes what the model sees while looking like success) and a duplicate
dataset_id (it defeats the column's whole purpose — the plates stop being
separable and leave-one-plate-out trains and tests on the same batch).
"""

from __future__ import annotations

import pandas as pd
import pytest

from bfs2.classification.training_manifest import (
    TrainingManifest,
    TrainingSource,
    assemble_training_table,
    describe_assembly,
    load_source,
    reconcile_feature_columns,
)


@pytest.fixture
def two_projects():
    a = pd.DataFrame({"object_id": [1, 2], "volume": [10.0, 11.0], "int_mean": [5.0, 6.0]})
    b = pd.DataFrame({"object_id": [1, 2], "volume": [20.0, 21.0], "int_mean": [7.0, 8.0]})
    return {"plateA": a, "plateB": b}


@pytest.mark.unit
def test_a_blank_dataset_id_is_refused():
    with pytest.raises(ValueError, match="dataset_id is required"):
        TrainingSource(dataset_id="   ", features_csv="f.csv")


@pytest.mark.unit
def test_duplicate_dataset_ids_are_refused():
    with pytest.raises(ValueError, match="Duplicate dataset_id"):
        TrainingManifest(
            sources=[
                TrainingSource(dataset_id="plateA", features_csv="a.csv"),
                TrainingSource(dataset_id="plateA", features_csv="b.csv"),
            ]
        )


@pytest.mark.unit
def test_a_manifest_round_trips_through_json(tmp_path):
    manifest = TrainingManifest(
        sources=[
            TrainingSource(dataset_id="plateA", features_csv="a.csv", annotations_file="a.json"),
            TrainingSource(dataset_id="plateB", features_csv="b.csv"),
        ],
        notes="two plates, same microscope settings",
    )
    path = manifest.save(tmp_path / "manifest.json")

    loaded = TrainingManifest.load(path)

    assert loaded.dataset_ids == ["plateA", "plateB"]
    assert loaded.notes == manifest.notes


@pytest.mark.unit
def test_every_row_is_tagged_with_its_project(two_projects):
    pooled, report = assemble_training_table(two_projects, id_columns={"object_id"})

    assert len(pooled) == 4
    assert pooled["dataset_id"].tolist() == ["plateA", "plateA", "plateB", "plateB"]
    assert report["rows_per_dataset"] == {"plateA": 2, "plateB": 2}


@pytest.mark.unit
def test_a_stale_dataset_id_column_is_overwritten_by_the_manifest():
    """The manifest is the authority on provenance, not the incoming table."""
    frames = {
        "plateA": pd.DataFrame({"volume": [1.0], "dataset_id": ["something_old"]}),
        "plateB": pd.DataFrame({"volume": [2.0], "dataset_id": ["something_old"]}),
    }

    pooled, _ = assemble_training_table(frames)

    assert set(pooled["dataset_id"]) == {"plateA", "plateB"}


@pytest.mark.unit
def test_unshared_feature_columns_are_reported_not_just_dropped():
    frames = {
        "plateA": pd.DataFrame({"volume": [1.0], "zernike_0": [0.5]}),
        "plateB": pd.DataFrame({"volume": [2.0], "texture_x": [0.7]}),
    }

    pooled, report = assemble_training_table(frames)

    assert report["shared_features"] == ["volume"]
    assert report["dropped_features"] == {"plateA": ["zernike_0"], "plateB": ["texture_x"]}
    assert "zernike_0" not in pooled.columns
    assert "dropped" in describe_assembly(report)


@pytest.mark.unit
def test_projects_with_no_features_in_common_raise():
    frames = {
        "plateA": pd.DataFrame({"zernike_0": [0.5]}),
        "plateB": pd.DataFrame({"texture_x": [0.7]}),
    }

    with pytest.raises(ValueError, match="share no feature columns"):
        assemble_training_table(frames)


@pytest.mark.unit
def test_an_empty_manifest_raises_rather_than_returning_nothing():
    with pytest.raises(ValueError, match="manifest is empty"):
        assemble_training_table({})


@pytest.mark.unit
def test_id_columns_are_kept_and_not_treated_as_features(two_projects):
    shared, _ = reconcile_feature_columns(two_projects, id_columns={"object_id"})
    pooled, _ = assemble_training_table(two_projects, id_columns={"object_id"})

    assert "object_id" not in shared
    assert "object_id" in pooled.columns


def _write_source(tmp_path, labels):
    """One project's features CSV plus a matching annotations CSV."""
    n = len(labels)
    features_csv = tmp_path / "features.csv"
    annotations_csv = tmp_path / "annotations.csv"
    pd.DataFrame({"object_id": range(1, n + 1), "timepoint": [1] * n, "volume": [10.0 + i for i in range(n)]}).to_csv(
        features_csv, index=False
    )
    pd.DataFrame({"object_id": range(1, n + 1), "timepoint": [1] * n, "class_label": labels}).to_csv(
        annotations_csv, index=False
    )
    return TrainingSource(dataset_id="plateA", features_csv=str(features_csv), annotations_file=str(annotations_csv))


@pytest.mark.unit
def test_the_unlabeled_sentinel_is_not_pooled_as_a_class(tmp_path):
    """'unlabeled' means no label; pooled encoding would make it a prediction class."""
    frame = load_source(_write_source(tmp_path, ["A", "B", "unlabeled"]))

    assert set(frame["class_label"]) == {"A", "B"}
    assert len(frame) == 2


@pytest.mark.unit
def test_real_class_labels_survive_loading(tmp_path):
    frame = load_source(_write_source(tmp_path, ["A", "B"]))

    assert set(frame["class_label"]) == {"A", "B"}
    assert len(frame) == 2


@pytest.mark.unit
def test_a_source_whose_annotations_are_all_unlabeled_raises(tmp_path):
    with pytest.raises(ValueError, match="are 'unlabeled'"):
        load_source(_write_source(tmp_path, ["unlabeled", "unlabeled"]))


@pytest.mark.unit
def test_the_statistics_population_is_every_feature_row_not_the_labelled_ones(tmp_path):
    from bfs2.classification.training_manifest import population_batch_stats

    for name, offset in (("plateA", 0.0), ("plateB", 10.0)):
        (tmp_path / name).mkdir()
        pd.DataFrame(
            {"object_id": range(50), "volume": [10.0 + offset] * 50, "int_mean": [5.0] * 50, "extra": [1.0] * 50}
        ).to_csv(tmp_path / name / "features.csv", index=False)

    manifest = TrainingManifest(
        sources=[
            TrainingSource(dataset_id="plateA", features_csv=str(tmp_path / "plateA" / "features.csv")),
            TrainingSource(dataset_id="plateB", features_csv=str(tmp_path / "plateB" / "features.csv")),
        ]
    )

    stats = population_batch_stats(manifest, ["volume", "int_mean"])

    assert {name: s.n_rows for name, s in stats.items()} == {"plateA": 50, "plateB": 50}
    assert sorted(stats["plateA"].median) == ["int_mean", "volume"], "only the feature columns are read"
    assert stats["plateB"].median["volume"] == 20.0


@pytest.mark.unit
def test_a_features_csv_missing_a_pooled_feature_says_what_to_do(tmp_path):
    from bfs2.classification.training_manifest import population_batch_stats

    pd.DataFrame({"object_id": [1, 2], "volume": [10.0, 11.0]}).to_csv(tmp_path / "features.csv", index=False)
    manifest = TrainingManifest(
        sources=[TrainingSource(dataset_id="plateA", features_csv=str(tmp_path / "features.csv"))]
    )

    with pytest.raises(ValueError, match="batch_normalize=False"):
        population_batch_stats(manifest, ["volume", "int_mean"])


def _pooled_project(tmp_path, name: str, seed: int, parquet: bool):
    """A features table and an annotations JSON for one plate, with duplicate and missing keys."""
    import numpy as np

    from bfs2.classification.annotation_manager import CellAnnotationManager

    rng = np.random.default_rng(seed)
    n = 400
    features = pd.DataFrame(
        {
            "scene_id": rng.choice(["S0", "S1"], n),
            "timepoint": rng.integers(1, 5, n),
            "object_id": rng.integers(1, 60, n),
            "volume": rng.normal(100, 20, n),
            "int_mean": rng.integers(0, 50, n),
            "neighbors": [f"{a},{b}" for a, b in rng.integers(0, 9, (n, 2))],
        }
    )
    features.loc[rng.random(n) < 0.05, "volume"] = np.nan
    folder = tmp_path / name
    folder.mkdir()
    path = folder / ("features.parquet" if parquet else "features.csv")
    if parquet:
        features.to_parquet(path, index=False, row_group_size=37)
    else:
        features.to_csv(path, index=False)
    manager = CellAnnotationManager(class_names=["unlabeled", "A", "B"])
    for row in features.sample(n=40, random_state=seed).itertuples():
        manager.annotate(
            object_id=int(row.object_id),
            timepoint=int(row.timepoint),
            class_label=str(rng.choice(["A", "B", "unlabeled"])),
            scene_id=row.scene_id,
        )
    annotations = folder / "annotations.json"
    manager.save(annotations)
    return TrainingSource(dataset_id=name, features_csv=str(path), annotations_file=str(annotations))


@pytest.mark.unit
@pytest.mark.parametrize("parquet", [False, True])
def test_streamed_load_source_equals_the_whole_table_merge(tmp_path, monkeypatch, parquet):
    """Only labelled rows are kept, block by block; the result is the old whole-table merge."""
    from bfs2.classification.feature_table import FeatureTable

    from ._legacy_classification import legacy_load_source

    source = _pooled_project(tmp_path, "plateA", seed=3, parquet=parquet)
    expected = legacy_load_source(source) if not parquet else None
    original = FeatureTable.block_rows
    monkeypatch.setattr(
        FeatureTable, "block_rows", lambda self, n=None: 29 if self.format == "parquet" else original(self, n)
    )
    got = load_source(source)
    if parquet:
        # The old code could only read CSV; the same table as CSV is the reference.
        csv_path = tmp_path / "plateA" / "features.csv"
        pd.read_parquet(source.features_csv).to_csv(csv_path, index=False)
        expected = legacy_load_source(
            TrainingSource(dataset_id="plateA", features_csv=str(csv_path), annotations_file=source.annotations_file)
        )
        expected = expected.astype({"neighbors": got["neighbors"].dtype})
    pd.testing.assert_frame_equal(got, expected)


@pytest.mark.unit
def test_population_batch_stats_equal_the_old_population_frame_statistics(tmp_path):
    from bfs2.classification.batch_normalization import compute_batch_stats
    from bfs2.classification.training_manifest import population_batch_stats

    from ._legacy_classification import legacy_load_population_frames

    manifest = TrainingManifest(
        sources=[_pooled_project(tmp_path, name, seed, parquet=False) for seed, name in enumerate(("pA", "pB"))]
    )
    features = ["volume", "int_mean"]
    population = legacy_load_population_frames(manifest, features)
    expected = {
        str(name): compute_batch_stats(rows, features, dataset_id=str(name))
        for name, rows in population.groupby("dataset_id", sort=False)
    }
    got = population_batch_stats(manifest, features)
    assert {k: v.to_dict() for k, v in got.items()} == {k: v.to_dict() for k, v in expected.items()}
