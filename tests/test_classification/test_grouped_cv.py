"""Scene-grouped cross-validation and the report's ranked-importance CSV."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs2.classification.annotation_manager import CellAnnotationManager as AnnotationManager
from bfs2.classification.classifier_trainer import ClassifierTrainer, make_cv_splitter
from bfs2.classification.feature_loader import FeatureLoader
from bfs2.classification.report_generator import ReportGenerator


def _scene_confounded(n_scenes: int = 10, per_scene: int = 24):
    """Each scene carries a signature feature and one dominant class.

    An object-level split sees every scene in training, so the signature predicts the
    label; held-out scenes carry a signature the model has never seen.
    """
    rng = np.random.default_rng(0)
    rows, y, groups = [], [], []
    for s in range(n_scenes):
        dominant = s % 2
        for _ in range(per_scene):
            label = dominant if rng.random() < 0.9 else 1 - dominant
            rows.append([s + rng.normal(0, 0.05), rng.normal()])
            y.append(label)
            groups.append(f"S{s}")
    return np.array(rows), np.array(y), np.array(groups)


@pytest.mark.unit
def test_make_cv_splitter_without_groups_is_object_level():
    from sklearn.model_selection import StratifiedKFold

    assert isinstance(make_cv_splitter(5, 0), StratifiedKFold)


@pytest.mark.unit
def test_make_cv_splitter_with_groups_never_splits_a_scene():
    X, y, groups = _scene_confounded()
    cv = make_cv_splitter(5, 0, groups)
    for train, test in cv.split(X, y, groups):
        assert not set(groups[train]) & set(groups[test])


@pytest.mark.unit
def test_make_cv_splitter_single_scene_falls_back_to_object_level():
    from sklearn.model_selection import StratifiedKFold

    groups = np.array(["S0"] * 20)
    assert isinstance(make_cv_splitter(5, 0, groups), StratifiedKFold)


@pytest.mark.unit
def test_fit_with_groups_reports_lower_cv_accuracy_on_scene_confounded_data():
    X, y, groups = _scene_confounded()
    object_level = ClassifierTrainer(model_type="random_forest").fit(X, y, cv_folds=5)
    scene_level = ClassifierTrainer(model_type="random_forest").fit(X, y, cv_folds=5, groups=groups)
    assert scene_level.cv_scores.mean() < object_level.cv_scores.mean() - 0.1


@pytest.mark.unit
def test_tune_hyperparameters_accepts_groups_and_grid_includes_leaf_three():
    from bfs2.classification.classifier_trainer import AVAILABLE_CLASSIFIERS

    assert 3 in AVAILABLE_CLASSIFIERS["random_forest"]["param_grid"]["min_samples_leaf"]
    X, y, groups = _scene_confounded()
    trainer = ClassifierTrainer(model_type="random_forest")
    best = trainer.tune_hyperparameters(
        X, y, param_grid={"min_samples_leaf": [1, 3]}, cv_folds=5, n_jobs=1, groups=groups
    )
    assert best["min_samples_leaf"] in (1, 3)


@pytest.mark.unit
def test_get_training_data_exposes_the_scene_of_each_row():
    features = pd.DataFrame(
        {
            "object_id": [1, 2, 1, 2],
            "timepoint": [1, 1, 1, 1],
            "scene_id": ["A", "A", "B", "B"],
            "int_mean": [1.0, 2.0, 3.0, 4.0],
        }
    )
    manager = AnnotationManager()
    for scene, obj, label in (("A", 1, "x"), ("A", 2, "y"), ("B", 1, "x"), ("B", 2, "y")):
        manager.annotate(object_id=obj, timepoint=1, class_label=label, scene_id=scene)
    loader = FeatureLoader(features, feature_columns=["int_mean"], id_columns=["object_id", "timepoint", "scene_id"])
    X, _, _ = loader.get_training_data(manager)
    assert sorted(loader.last_training_groups.tolist()) == ["A", "A", "B", "B"]
    assert len(loader.last_training_groups) == len(X)


@pytest.mark.unit
def test_get_training_data_keys_groups_on_dataset_and_scene():
    features = pd.DataFrame(
        {
            "object_id": [1, 2, 1, 2],
            "timepoint": [1, 1, 1, 1],
            "scene_id": ["Pos0", "Pos0", "Pos0", "Pos0"],
            "dataset_id": ["D1", "D1", "D2", "D2"],
            "int_mean": [1.0, 2.0, 3.0, 4.0],
        }
    )
    manager = AnnotationManager()
    for ds, obj, label in (("D1", 1, "x"), ("D1", 2, "y"), ("D2", 1, "x"), ("D2", 2, "y")):
        manager.annotate(object_id=obj, timepoint=1, class_label=label, scene_id="Pos0", dataset_id=ds)
    loader = FeatureLoader(
        features, feature_columns=["int_mean"], id_columns=["object_id", "timepoint", "scene_id", "dataset_id"]
    )
    loader.get_training_data(manager)
    assert sorted(set(loader.last_training_groups.tolist())) == ["D1/Pos0", "D2/Pos0"]


@pytest.mark.unit
def test_fit_with_groups_raises_when_grouped_cv_cannot_run():
    X = np.arange(40, dtype=float).reshape(20, 2)
    y = np.array([0] * 10 + [0] * 5 + [1] * 5)
    groups = np.array(["A"] * 10 + ["B"] * 10)  # scene A holds only class 0
    with pytest.raises(ValueError, match="Scene-grouped cross-validation failed"):
        ClassifierTrainer(model_type="logistic_regression").fit(X, y, cv_folds=2, groups=groups)


@pytest.mark.unit
def test_feature_selection_curve_holds_out_whole_scenes(monkeypatch):
    from bfs2.classification import classifier_trainer as ct

    X, y, groups = _scene_confounded(n_scenes=6, per_scene=12)
    trainer = ClassifierTrainer(model_type="random_forest")
    trainer.fit(X, y, feature_names=["sig", "noise"], cv_folds=3, groups=groups)
    seen = []
    real = ct.make_cv_splitter
    monkeypatch.setattr(ct, "make_cv_splitter", lambda *a: seen.append(a[2]) or real(*a))
    curve = trainer.compute_feature_selection_curve(X, y, feature_counts=[1, 2], cv_folds=3, groups=groups)
    assert curve["n_features"] == [1, 2]
    assert seen and all(g is groups for g in seen)


@pytest.mark.unit
def test_report_save_removes_stale_importance_csv_when_importances_unavailable(tmp_path: Path):
    from tests.test_classification.test_report_generator import _make_minimal_training_result

    result = _make_minimal_training_result()
    result.feature_importances = np.array([0.2, 0.8])
    ReportGenerator().generate(result).save(tmp_path, prefix="evaluation")
    csv = tmp_path / "evaluation_feature_importance.csv"
    assert csv.exists()
    result.feature_importances = None
    saved = ReportGenerator().generate(result).save(tmp_path, prefix="evaluation")
    assert not csv.exists()
    assert csv not in saved


@pytest.mark.unit
def test_report_save_writes_ranked_importance_csv(tmp_path: Path):
    from tests.test_classification.test_report_generator import _make_minimal_training_result

    result = _make_minimal_training_result()
    result.feature_importances = np.array([0.2, 0.8])
    saved = ReportGenerator().generate(result).save(tmp_path, prefix="evaluation")
    csv = tmp_path / "evaluation_feature_importance.csv"
    assert csv in saved
    table = pd.read_csv(csv)
    assert table["feature"].tolist() == ["f2", "f1"]
    assert table["rank"].tolist() == [1, 2]


@pytest.mark.unit
def test_supports_min_samples_leaf_for_forests_only():
    from bfs2.classification.classifier_trainer import supports_min_samples_leaf

    assert supports_min_samples_leaf("random_forest")
    assert not supports_min_samples_leaf("logistic_regression")


@pytest.mark.unit
def test_compare_min_samples_leaf_returns_one_row_per_leaf_with_every_metric():
    from bfs2.classification.classifier_trainer import compare_min_samples_leaf

    X, y, groups = _scene_confounded()
    table = compare_min_samples_leaf(X, y, leaves=(1, 5, 20), cv_folds=5, groups=groups)
    assert table["min_samples_leaf"].tolist() == [1, 5, 20]
    for column in ("accuracy", "balanced_accuracy", "macro_false_positive_rate", "macro_auroc"):
        assert table[column].between(0, 1).all()


@pytest.mark.unit
def test_report_save_writes_leaf_comparison_csv_and_html_table(tmp_path: Path):
    from tests.test_classification.test_report_generator import _make_minimal_training_result

    table = pd.DataFrame(
        {
            "min_samples_leaf": [1, 5],
            "accuracy": [0.9, 0.88],
            "balanced_accuracy": [0.7, 0.8],
            "macro_false_positive_rate": [0.02, 0.06],
            "macro_auroc": [0.97, 0.96],
        }
    )
    report = ReportGenerator().generate(_make_minimal_training_result(), leaf_comparison=table)
    saved = report.save(tmp_path, prefix="report")
    assert tmp_path / "report_leaf_comparison.csv" in saved
    assert pd.read_csv(tmp_path / "report_leaf_comparison.csv")["min_samples_leaf"].tolist() == [1, 5]
    assert "Minimum samples per leaf" in (tmp_path / "report.html").read_text()


@pytest.mark.unit
def test_leaf_params_are_registered_with_scikit_learn_defaults():
    from bfs2.config._default_params import DEFAULT_PARAMS

    rows = {r["Parameter"]: r for r in DEFAULT_PARAMS} if isinstance(DEFAULT_PARAMS, list) else None
    if rows is None:
        pytest.skip("registry is not a row list")
    assert rows["cls_min_samples_leaf"]["Value"] == "1"
    assert rows["cls_compare_leaf_sizes"]["Value"] == "False"
