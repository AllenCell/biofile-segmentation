"""Stages 1-4 composed: pool two projects and measure whether it was sound.

Stage 1 is the one with teeth here. Without dataset_id in the key, two plates
holding the same (scene_id, object_id, timepoint) collapse into one annotation
and one plate's cells quietly acquire the other's labels — data corruption
that fails silently, which is why the plan puts provenance first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# sklearn is in requirements-ci today, but the guard is one line and the
# alternative is a collection ERROR rather than a skip if that changes.
pytest.importorskip("sklearn")

from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from bfs2.classification.annotations import AnnotationManager, AnnotationTemplate
from bfs2.classification.batch_normalization import normalize_per_batch
from bfs2.classification.cross_validation import batch_effect_report
from bfs2.classification.training_manifest import assemble_training_table


@pytest.mark.unit
def test_two_plates_sharing_a_scene_id_do_not_collapse():
    """Stage 1. The same key in two projects must stay two annotations."""
    manager = AnnotationManager(AnnotationTemplate())

    manager.add_annotation(object_id=5, timepoint=1, label="interphase", scene_id="S0", dataset_id="plateA")
    manager.add_annotation(object_id=5, timepoint=1, label="anaphase", scene_id="S0", dataset_id="plateB")

    rows = manager.get_all_annotations()
    assert len(rows) == 2
    assert {r["label"] for r in rows} == {"interphase", "anaphase"}
    assert {r["dataset_id"] for r in rows} == {"plateA", "plateB"}


@pytest.mark.unit
def test_without_provenance_they_still_collapse_as_before():
    """Back-compat: a single-project file behaves exactly as it always did."""
    manager = AnnotationManager(AnnotationTemplate())

    manager.add_annotation(object_id=5, timepoint=1, label="interphase", scene_id="S0")
    manager.add_annotation(object_id=5, timepoint=1, label="anaphase", scene_id="S0")

    assert len(manager.get_all_annotations()) == 1, "same key, same project — still an update"


@pytest.mark.unit
def test_the_feature_join_respects_dataset_id():
    """Stage 1. A pooled feature table must not take another plate's labels."""
    manager = AnnotationManager(AnnotationTemplate())
    manager.add_annotation(object_id=5, timepoint=1, label="interphase", scene_id="S0", dataset_id="plateA")
    manager.add_annotation(object_id=5, timepoint=1, label="anaphase", scene_id="S0", dataset_id="plateB")

    features = pd.DataFrame(
        {
            "object_id": [5, 5],
            "timepoint": [1, 1],
            "scene_id": ["S0", "S0"],
            "dataset_id": ["plateA", "plateB"],
            "volume": [10.0, 20.0],
        }
    )

    merged = manager.merge_with_features(features)

    by_plate = dict(zip(merged["dataset_id"], merged["annotation"], strict=False))
    assert by_plate == {"plateA": "interphase", "plateB": "anaphase"}


@pytest.mark.unit
def test_stages_two_through_four_compose():
    """Assemble -> normalise -> measure, on plates with a deliberate offset."""
    rng = np.random.default_rng(11)

    def plate(offset):
        rows = []
        for label in (0, 1):
            rows.append(
                pd.DataFrame(
                    {
                        "object_id": range(30),
                        "volume": rng.normal(10 + 5 * label + offset, 0.5, 30),
                        "y": label,
                    }
                )
            )
        return pd.concat(rows, ignore_index=True)

    frames = {"plateA": plate(0.0), "plateB": plate(40.0), "plateC": plate(80.0)}

    # Stage 2
    pooled, report = assemble_training_table(frames, id_columns={"object_id", "y"})
    assert report["n_rows"] == 180
    assert set(pooled["dataset_id"]) == {"plateA", "plateB", "plateC"}

    # Stage 4 first — the plan runs the measurement BEFORE building Stage 3.
    before = batch_effect_report(
        pooled[["volume"]].to_numpy(),
        pooled["y"].to_numpy(),
        pooled["dataset_id"],
        lambda: DecisionTreeClassifier(random_state=0),
    )
    assert before["accuracy_gap"] > 0.1, "the offset should show up as a real gap"

    # Stage 3, now justified by that number.
    normalized, _, _ = normalize_per_batch(pooled, ["volume"])
    after = batch_effect_report(
        normalized[["volume"]].to_numpy(),
        normalized["y"].to_numpy(),
        normalized["dataset_id"],
        lambda: DecisionTreeClassifier(random_state=0),
    )

    assert after["accuracy_gap"] < before["accuracy_gap"], (
        "per-batch normalisation should close the gap it was built to close"
    )
    assert after["leave_one_plate_out"]["mean_accuracy"] > 0.9


@pytest.mark.unit
def test_a_pooled_set_survives_a_json_round_trip(tmp_path):
    """Saving and reloading must not collapse two plates into one.

    load() rebuilt the key without dataset_id, so a saved pooled set came
    back with one annotation where there were two — the exact corruption the
    column exists to prevent, reintroduced at the persistence layer.
    """
    from bfs2.classification.annotation_manager import CellAnnotationManager

    manager = CellAnnotationManager()
    manager.annotate(object_id=5, timepoint=1, class_label="interphase", scene_id="S0", dataset_id="plateA")
    manager.annotate(object_id=5, timepoint=1, class_label="anaphase", scene_id="S0", dataset_id="plateB")
    path = tmp_path / "pooled.json"
    manager.save(path)

    reloaded = CellAnnotationManager.load(path)

    assert len(reloaded.annotations) == 2
    assert {a.dataset_id for a in reloaded.annotations.values()} == {"plateA", "plateB"}
    assert {a.class_label for a in reloaded.annotations.values()} == {"interphase", "anaphase"}


@pytest.mark.unit
def test_csv_import_keeps_dataset_provenance():
    import pandas as pd

    from bfs2.classification.annotation_csv import apply_rows_to_manager
    from bfs2.classification.annotations import AnnotationManager, AnnotationTemplate

    manager = AnnotationManager(AnnotationTemplate())
    rows = pd.DataFrame(
        {
            "object_id": [5, 5],
            "timepoint": [1, 1],
            "scene_id": ["S0", "S0"],
            "dataset_id": ["plateA", "plateB"],
            "class_label": ["interphase", "anaphase"],
        }
    )

    result = apply_rows_to_manager(manager, rows)

    assert result["applied"] == 2, "without dataset_id the second row would overwrite the first"
    assert {a["dataset_id"] for a in manager.get_all_annotations()} == {"plateA", "plateB"}


def _partly_annotated_project(root, dataset_id: str, offset: float, n_rows: int, n_labelled: int, seed: int):
    """A project whose features table is far larger than its annotations.

    That is the normal case — an annotator labels a few hundred of a plate's
    cells — and the case in which the statistics population matters.
    """
    from bfs2.classification.annotation_manager import CellAnnotationManager

    rng = np.random.default_rng(seed)
    (root / "features").mkdir(parents=True, exist_ok=True)
    (root / "annotations").mkdir(parents=True, exist_ok=True)

    rows = []
    for i in range(n_rows):
        label = "interphase" if i % 2 == 0 else "anaphase"
        rows.append(
            {
                "object_id": i,
                "timepoint": 1,
                "scene_id": "S0",
                "volume": rng.normal(100 + (30 if label == "anaphase" else 0) + offset, 3),
                "int_mean": rng.normal(50 + offset, 2),
            }
        )
    pd.DataFrame(rows).to_csv(root / "features" / "features.csv", index=False)

    manager = CellAnnotationManager()
    for i in range(n_labelled):
        label = "interphase" if i % 2 == 0 else "anaphase"
        manager.annotate(object_id=i, timepoint=1, class_label=label, scene_id="S0", dataset_id=dataset_id)
    manager.save(root / "annotations" / "annotations.json")
    return root


@pytest.mark.unit
def test_a_partly_annotated_pool_trains_in_the_coordinates_it_predicts_in(tmp_path):
    """BFS-07. The labelled rows are not the population the statistics belong to.

    Training normalised each plate against the rows an annotator happened to
    label — and left a plate with fewer than 30 of them raw — while
    BatchClassifier normalises the whole plate it is handed. The same real
    cell therefore reached the model as one number while training and another
    while predicting, with nothing failing on either side.
    """
    from bfs2.classification import batch_normalization
    from bfs2.classification.batch_classifier import BatchClassifier
    from bfs2.classification.multi_project import manifest_from_projects, run_multi_project_training

    a = _partly_annotated_project(tmp_path / "plateA", "plateA", 0.0, n_rows=120, n_labelled=20, seed=1)
    b = _partly_annotated_project(tmp_path / "plateB", "plateB", 60.0, n_rows=120, n_labelled=40, seed=2)

    result = run_multi_project_training(manifest_from_projects([a, b]), batch_normalize=True, measure=False)

    assert result["batch_normalized"] is True
    assert result["normalization"]["batches_left_alone"] == {}, "20 labelled rows is not 20 rows to estimate from"
    assert result["normalization"]["stats_rows_per_batch"] == {"plateA": 120, "plateB": 120}

    pooled = result["pooled"]
    trained = pooled[(pooled["dataset_id"] == "plateA") & (pooled["object_id"] == 0)]

    model_path = tmp_path / "pooled.pkl"
    result["trainer"].save(model_path)
    classifier = BatchClassifier.from_model_file(model_path)
    assert classifier.trainer.batch_normalized is True, "the contract must survive save/load"

    captured: list[pd.DataFrame] = []
    real_normalize_new_batch = batch_normalization.normalize_new_batch

    def _capture(frame, feature_columns, dataset_id=""):
        normalized, stats = real_normalize_new_batch(frame, feature_columns, dataset_id=dataset_id)
        captured.append(normalized)
        return normalized, stats

    batch_normalization.normalize_new_batch = _capture
    try:
        predictions = classifier.predict(str(a / "features" / "features.csv"))
    finally:
        batch_normalization.normalize_new_batch = real_normalize_new_batch

    assert len(predictions) == 120
    inferred = captured[0].iloc[0]
    for column in result["feature_columns"]:
        assert trained[column].iloc[0] == pytest.approx(inferred[column]), (
            f"{column} differs between training and prediction for the same cell"
        )


@pytest.mark.unit
def test_a_plate_too_small_to_normalise_refuses_instead_of_shipping_a_mixed_model(tmp_path):
    """The flag is global, so a batch left raw makes the whole model dishonest."""
    from bfs2.classification.multi_project import manifest_from_projects, run_multi_project_training

    a = _partly_annotated_project(tmp_path / "plateA", "plateA", 0.0, n_rows=120, n_labelled=40, seed=3)
    b = _partly_annotated_project(tmp_path / "plateB", "plateB", 60.0, n_rows=12, n_labelled=12, seed=4)

    with pytest.raises(ValueError, match="batch_normalize=False"):
        run_multi_project_training(manifest_from_projects([a, b]), batch_normalize=True, measure=False)
