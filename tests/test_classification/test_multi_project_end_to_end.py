"""The pooled path, driven from files on disk exactly as the CLI drives it.

Covers the seam the unit tests cannot: real features CSVs, real annotation
files, the manifest, the join, and the decision about normalisation.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

# Every test here fits a RandomForest through run_multi_project_training, so
# without sklearn this module errors rather than skips. Its siblings
# (test_cross_validation, test_multi_project_pipeline) already guard the same way.
pytest.importorskip("sklearn")

from bfs2.classification.annotation_manager import CellAnnotationManager
from bfs2.classification.multi_project import (
    manifest_from_projects,
    run_multi_project_training,
    summarize_run,
)
from bfs2.classification.training_manifest import (
    TrainingManifest,
    TrainingSource,
    check_prerequisites,
    load_source,
)


def _make_project(root, dataset_id: str, offset: float, n=40, seed=0, scene="S0"):
    """A project root with features/ and annotations/, like a real one."""
    rng = np.random.default_rng(seed)
    (root / "features").mkdir(parents=True, exist_ok=True)
    (root / "annotations").mkdir(parents=True, exist_ok=True)

    rows, labels = [], []
    for i in range(n):
        label = "interphase" if i % 2 == 0 else "anaphase"
        rows.append(
            {
                "object_id": i,
                "timepoint": 1,
                "scene_id": scene,
                "volume": rng.normal(100 + (30 if label == "anaphase" else 0) + offset, 3),
                "int_mean": rng.normal(50 + offset, 2),
            }
        )
        labels.append((i, label))

    pd.DataFrame(rows).to_csv(root / "features" / "features.csv", index=False)

    manager = CellAnnotationManager()
    for object_id, label in labels:
        manager.annotate(object_id=object_id, timepoint=1, class_label=label, scene_id=scene, dataset_id=dataset_id)
    manager.save(root / "annotations" / "annotations.json")
    return root


@pytest.fixture
def two_projects(tmp_path):
    a = _make_project(tmp_path / "plateA", "plateA", offset=0.0, seed=1)
    b = _make_project(tmp_path / "plateB", "plateB", offset=60.0, seed=2)
    return a, b


@pytest.mark.unit
def test_a_manifest_is_discovered_from_project_roots(two_projects):
    a, b = two_projects

    manifest = manifest_from_projects([a, b])

    assert manifest.dataset_ids == ["plateA", "plateB"]
    assert all(s.annotations_file.endswith(".json") for s in manifest.sources)


@pytest.mark.unit
def test_a_project_missing_its_artifacts_is_named_not_silently_skipped(tmp_path):
    (tmp_path / "empty").mkdir()

    with pytest.raises(ValueError, match="No usable projects"):
        manifest_from_projects([tmp_path / "empty"])


@pytest.mark.unit
def test_features_and_labels_join_on_scene_object_timepoint(two_projects):
    a, _ = two_projects
    manifest = manifest_from_projects([a])

    frame = load_source(manifest.sources[0])

    assert len(frame) == 40
    assert set(frame["class_label"]) == {"interphase", "anaphase"}
    assert set(frame["dataset_id"]) == {"plateA"}


@pytest.mark.unit
def test_a_features_table_from_a_different_segmentation_run_says_so(tmp_path):
    root = _make_project(tmp_path / "plateA", "plateA", offset=0.0)
    # Renumber the objects, as a re-segmentation would.
    features = pd.read_csv(root / "features" / "features.csv")
    features["object_id"] += 10_000
    features.to_csv(root / "features" / "features.csv", index=False)

    source = TrainingSource(
        dataset_id="plateA",
        features_csv=str(root / "features" / "features.csv"),
        annotations_file=str(root / "annotations" / "annotations.json"),
    )

    with pytest.raises(ValueError, match="none of the .* annotations matched"):
        load_source(source)


@pytest.mark.unit
def test_a_missing_features_file_names_the_dataset(tmp_path):
    source = TrainingSource(dataset_id="plateX", features_csv=str(tmp_path / "nope.csv"))

    with pytest.raises(FileNotFoundError, match="plateX"):
        load_source(source)


@pytest.mark.unit
def test_pooling_two_plates_measures_the_batch_effect_and_acts_on_it(two_projects):
    a, b = two_projects
    manifest = manifest_from_projects([a, b])

    result = run_multi_project_training(manifest, batch_normalize="auto")

    assert result["n_rows"] == 80
    assert result["assembly"]["rows_per_dataset"] == {"plateA": 40, "plateB": 40}
    assert result["batch_effect"] and "accuracy_gap" in result["batch_effect"]
    # A 60-unit offset between plates is a real batch effect; auto must catch it.
    assert result["batch_normalized"] is True
    assert "enabling per-batch normalisation" in result["batch_normalize_decision"]
    assert result["validation"]["mean_accuracy"] > 0.9


@pytest.mark.unit
def test_plates_that_already_agree_are_left_un_normalised(tmp_path):
    a = _make_project(tmp_path / "plateA", "plateA", offset=0.0, seed=3)
    b = _make_project(tmp_path / "plateB", "plateB", offset=0.0, seed=4)

    result = run_multi_project_training(manifest_from_projects([a, b]), batch_normalize="auto")

    assert result["batch_normalized"] is False
    assert "already travel" in result["batch_normalize_decision"]


@pytest.mark.unit
def test_normalisation_can_be_forced_regardless_of_the_measurement(two_projects):
    a, b = two_projects

    off = run_multi_project_training(manifest_from_projects([a, b]), batch_normalize=False)

    assert off["batch_normalized"] is False
    assert "explicit" in off["batch_normalize_decision"]


@pytest.mark.unit
def test_disagreeing_feature_columns_are_a_prerequisite_problem(tmp_path):
    a = _make_project(tmp_path / "plateA", "plateA", offset=0.0, seed=5)
    b = _make_project(tmp_path / "plateB", "plateB", offset=0.0, seed=6)
    features = pd.read_csv(b / "features" / "features.csv")
    features["extra_texture"] = 1.0
    features.to_csv(b / "features" / "features.csv", index=False)

    manifest = manifest_from_projects([a, b])
    frames = {s.dataset_id: load_source(s) for s in manifest.sources}
    checks = check_prerequisites(frames)

    assert not checks["ok"]
    assert any("disagree on feature columns" in p for p in checks["problems"])


@pytest.mark.unit
def test_a_shared_scene_id_is_flagged_as_probably_the_same_plate_twice(tmp_path):
    a = _make_project(tmp_path / "plateA", "plateA", offset=0.0, seed=7, scene="SHARED")
    b = _make_project(tmp_path / "plateB", "plateB", offset=0.0, seed=8, scene="SHARED")

    frames = {s.dataset_id: load_source(s) for s in manifest_from_projects([a, b]).sources}
    checks = check_prerequisites(frames)

    assert any("share 1 scene id" in w for w in checks["warnings"])
    assert checks["ok"], "dataset_id keeps the rows apart, so this is a warning not a failure"


@pytest.mark.unit
def test_a_single_project_warns_that_it_cannot_be_validated(tmp_path):
    a = _make_project(tmp_path / "plateA", "plateA", offset=0.0, seed=9)

    frames = {s.dataset_id: load_source(s) for s in manifest_from_projects([a]).sources}

    assert any("cannot run at all" in w for w in check_prerequisites(frames)["warnings"])


@pytest.mark.unit
def test_the_summary_reports_the_evidence_not_just_a_score(two_projects):
    a, b = two_projects

    lines = summarize_run(run_multi_project_training(manifest_from_projects([a, b])))
    text = "\n".join(lines)

    assert "leave-one-plate-out" in text
    assert "random-split accuracy" in text
    assert "plateA" in text and "plateB" in text


@pytest.mark.unit
def test_the_summarised_batch_effect_numbers_subtract():
    """The gap is baseline minus the POOLED score, so that is what is printed.

    Printing the plate mean beside a pooled-derived gap left a reader with
    three numbers that do not subtract (two real plates: 0.877 - 0.825 = 0.052
    read against a reported gap of 0.079). The plate mean is still shown,
    labelled as such.
    """
    effect = {
        "random_split": {"accuracy": 0.877},
        "leave_one_plate_out": {"pooled_accuracy": 0.798, "mean_accuracy": 0.825},
        "accuracy_gap": 0.877 - 0.798,
    }
    result = {
        "n_rows": 2449,
        "assembly": {"n_rows": 2449, "n_datasets": 2, "n_shared_features": 318, "dropped_features": {}},
        "class_names": ["interphase", "mitotic"],
        "batch_effect": effect,
        "batch_normalize_decision": "leaving it off",
        "validation": {"error": "not run in this test"},
        "prerequisites": {"problems": [], "warnings": []},
    }

    line = next(line for line in summarize_run(result) if "random-split accuracy" in line)
    baseline, lopo, gap = (float(v) for v in re.findall(r"\d\.\d{3}", line)[:3])

    assert baseline - lopo == pytest.approx(gap, abs=1e-3), line
    assert "pooled leave-one-plate-out" in line
    assert "plate mean 0.825" in line


@pytest.mark.unit
def test_a_manifest_round_trips_through_disk_into_a_run(two_projects, tmp_path):
    a, b = two_projects
    saved = manifest_from_projects([a, b]).save(tmp_path / "m.json")

    result = run_multi_project_training(TrainingManifest.load(saved), batch_normalize=False)

    assert result["n_rows"] == 80


@pytest.mark.unit
def test_a_pooled_annotations_file_only_contributes_its_own_rows(tmp_path):
    """An annotations file can itself be pooled; taking every row leaks labels."""
    root = _make_project(tmp_path / "plateA", "plateA", offset=0.0, seed=20)
    manager = CellAnnotationManager.load(root / "annotations" / "annotations.json")
    # Add another plate's annotation for the SAME (scene, object, timepoint).
    manager.annotate(object_id=0, timepoint=1, class_label="anaphase", scene_id="S0", dataset_id="plateB")
    manager.save(root / "annotations" / "annotations.json")

    frame = load_source(
        TrainingSource(
            dataset_id="plateA",
            features_csv=str(root / "features" / "features.csv"),
            annotations_file=str(root / "annotations" / "annotations.json"),
        )
    )

    assert len(frame) == 40, "plateB's row must not join onto plateA's features"
    object_zero = frame[frame["object_id"] == 0]
    assert object_zero["class_label"].tolist() == ["interphase"]


@pytest.mark.unit
def test_an_annotations_file_from_another_project_is_refused(tmp_path):
    root = _make_project(tmp_path / "plateA", "plateA", offset=0.0, seed=21)

    source = TrainingSource(
        dataset_id="plateZ",  # matches nothing in the file
        features_csv=str(root / "features" / "features.csv"),
        annotations_file=str(root / "annotations" / "annotations.json"),
    )

    with pytest.raises(ValueError, match="none of them match"):
        load_source(source)


@pytest.mark.unit
class TestPooledModelCanActuallyPredict:
    """A pooled model that cannot predict is not a pooled model.

    Found by CodeRabbit: the pooled path fitted on the raw label STRINGS while
    the single-project path fits on integer class ids. Training and saving both
    succeeded, so nothing looked wrong — and then BatchClassifier.predict does
    `int(p)` on every prediction to map it through the model's own classes_,
    which raised `invalid literal for int()` at the first predict. Every pooled
    model ever produced was unusable.
    """

    def test_the_model_is_fitted_on_integer_class_ids(self, two_projects):
        a, b = two_projects
        result = run_multi_project_training(manifest_from_projects([a, b]), batch_normalize="off", measure=False)
        classes = result["trainer"].model.classes_
        assert np.issubdtype(classes.dtype, np.integer), f"fitted on {classes.dtype}, not ids"

    def test_class_names_are_in_class_id_order(self, two_projects):
        """class_names[i] must be the name of class id i, or every label shifts."""
        a, b = two_projects
        result = run_multi_project_training(manifest_from_projects([a, b]), batch_normalize="off", measure=False)
        trainer = result["trainer"]
        assert trainer.class_names == sorted(trainer.class_names)
        assert len(trainer.class_names) == len(trainer.model.classes_)

    def test_a_saved_pooled_model_round_trips_through_the_prediction_path(self, two_projects, tmp_path):
        """The seam that was broken: save -> from_model_file -> predict."""
        from bfs2.classification.batch_classifier import BatchClassifier

        a, b = two_projects
        result = run_multi_project_training(manifest_from_projects([a, b]), batch_normalize="off", measure=False)
        model_path = tmp_path / "pooled.pkl"
        result["trainer"].save(model_path)

        predictions = BatchClassifier.from_model_file(model_path).predict(str(a / "features" / "features.csv"))

        assert len(predictions) == 40
        # Real class names, not the "class_N" fallback that a broken id map yields.
        assert set(predictions["predicted_class"]) <= {"interphase", "anaphase"}
        assert predictions["predicted_class"].notna().all()

    def test_every_prediction_id_maps_to_the_name_the_model_learned(self, two_projects, tmp_path):
        """Guards the alignment, not just that predict() ran."""
        from bfs2.classification.batch_classifier import BatchClassifier

        a, b = two_projects
        result = run_multi_project_training(manifest_from_projects([a, b]), batch_normalize="off", measure=False)
        trainer = result["trainer"]
        model_path = tmp_path / "pooled.pkl"
        trainer.save(model_path)

        predictions = BatchClassifier.from_model_file(model_path).predict(str(a / "features" / "features.csv"))
        expected = dict(enumerate(trainer.class_names))
        for _, row in predictions.iterrows():
            assert row["predicted_class"] == expected[int(row["predicted_class_id"])]

    def test_the_validation_report_labels_its_confusion_matrix(self, two_projects):
        """Without class_names the matrix is integer ids and unreadable."""
        a, b = two_projects
        result = run_multi_project_training(manifest_from_projects([a, b]), batch_normalize="off", measure=False)
        validation = result["validation"]
        if "error" not in validation:
            assert validation.get("class_names") == result["trainer"].class_names

    def test_it_still_works_with_per_batch_normalisation_on(self, two_projects, tmp_path):
        """Normalisation rebuilds X; y and the ids must stay aligned with it."""
        from bfs2.classification.batch_classifier import BatchClassifier

        a, b = two_projects
        result = run_multi_project_training(manifest_from_projects([a, b]), batch_normalize="on", measure=False)
        model_path = tmp_path / "pooled.pkl"
        result["trainer"].save(model_path)

        predictions = BatchClassifier.from_model_file(model_path).predict(str(a / "features" / "features.csv"))
        assert set(predictions["predicted_class"]) <= {"interphase", "anaphase"}


@pytest.mark.unit
class TestFeatureGroupDiagnosticSeesTrainingData:
    """The diagnostic must run on the data the model is trained on.

    Found by CodeRabbit: it received the raw frame while training received the
    NaN-filled matrix, so on any pooled table with gaps the comparison failed
    and was reported as "could not compare feature groups" — a diagnostic that
    quietly stops working is worse than one that was never added.
    """

    def test_it_still_runs_when_the_pooled_table_has_gaps(self, two_projects):
        a, b = two_projects
        # A gap of the kind pooling produces when one plate lacks a measurement.
        features_path = a / "features" / "features.csv"
        frame = pd.read_csv(features_path)
        frame.loc[frame.index[:5], "int_mean"] = np.nan
        frame.to_csv(features_path, index=False)

        result = run_multi_project_training(manifest_from_projects([a, b]), batch_normalize="off", measure=True)
        groups = result["feature_groups"]
        assert groups is not None
        assert "error" not in groups, f"the diagnostic failed on NaNs: {groups.get('error')}"


@pytest.mark.unit
class TestCsvAnnotationsAreDiscoverable:
    """A project whose annotations are CSV must not be silently empty.

    Found by CodeRabbit: discover_poolable_projects accepts a project on JSON
    OR CSV, and load_source reads .csv through CellAnnotationManager.load_csv —
    but manifest_from_projects globbed only *.json. A CSV-only project passed
    discovery, appeared in the pool list, and then contributed nothing, reported
    as having no annotations.
    """

    def _csv_project(self, root, dataset_id, offset, seed):
        _make_project(root, dataset_id, offset=offset, seed=seed)
        # Convert the annotations to the CSV form the pooling path supports.
        annotations = root / "annotations" / "annotations.json"
        CellAnnotationManager.load(annotations).save_csv(root / "annotations" / "annotations.csv")
        annotations.unlink()
        return root

    def test_a_csv_only_project_is_still_discovered_as_poolable(self, tmp_path):
        from bfs2.classification.multi_project import discover_poolable_projects

        self._csv_project(tmp_path / "plateA", "plateA", 0.0, 1)
        assert [p.name for p in discover_poolable_projects(tmp_path)] == ["plateA"]

    def test_the_manifest_finds_its_csv_annotations(self, tmp_path):
        a = self._csv_project(tmp_path / "plateA", "plateA", 0.0, 1)
        manifest = manifest_from_projects([a])
        assert manifest.sources[0].annotations_file.endswith(".csv")

    def test_a_csv_only_project_actually_contributes_rows(self, tmp_path):
        """The point: discovered, listed, and its labels reach the training set."""
        a = self._csv_project(tmp_path / "plateA", "plateA", 0.0, 1)
        b = self._csv_project(tmp_path / "plateB", "plateB", 60.0, 2)

        result = run_multi_project_training(manifest_from_projects([a, b]), batch_normalize="off", measure=False)
        assert result["n_rows"] == 80
        assert result["assembly"]["n_datasets"] == 2

    def test_the_newest_wins_across_both_formats(self, tmp_path):
        """Mixed projects exist; the picker must not prefer a format over recency."""
        import os
        import time

        a = _make_project(tmp_path / "plateA", "plateA", offset=0.0, seed=1)
        csv_path = a / "annotations" / "newer.csv"
        CellAnnotationManager.load(a / "annotations" / "annotations.json").save_csv(csv_path)
        os.utime(a / "annotations" / "annotations.json", (time.time() - 500, time.time() - 500))

        assert manifest_from_projects([a]).sources[0].annotations_file.endswith("newer.csv")
