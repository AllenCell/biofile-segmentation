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
