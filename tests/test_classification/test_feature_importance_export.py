"""The ranked feature list must be exportable and untruncated.

Training with "top 50 features" used to leave no record of which 50: the
ranking lived only in the model pickle, the report summary kept
``importance_df.head(20)``, and the GUI table showed 20 rows with nothing
saying the list was cut short.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# scikit-learn is in requirements-ci.txt today, but these modules FIT a model
# rather than monkeypatching one, so without the guard an environment that
# lacks it errors instead of skipping. Same pattern as test_cross_validation.
pytest.importorskip("sklearn")

from bfs2.classification.classifier_trainer import ClassifierTrainer


@pytest.fixture
def trained_trainer():
    rng = np.random.default_rng(0)
    n_features = 30
    X = rng.normal(size=(80, n_features))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    trainer = ClassifierTrainer(model_type="random_forest", model_params={"n_estimators": 10})
    trainer.fit(
        X,
        y,
        class_names=["a", "b"],
        feature_names=[f"f{i}" for i in range(n_features)],
        compute_cv=False,
    )
    return trainer


@pytest.mark.unit
def test_export_writes_every_feature_ranked(trained_trainer, tmp_path):
    out = trained_trainer.export_feature_importance(tmp_path / "feature_importance.csv")

    assert out is not None and out.exists()
    df = pd.read_csv(out)
    assert list(df.columns) == ["rank", "feature", "importance", "selected"]
    assert len(df) == 30, "the export must not truncate the way the report and table did"
    assert df["rank"].tolist() == list(range(1, 31))
    assert df["importance"].is_monotonic_decreasing
    assert df["selected"].all()


@pytest.mark.unit
def test_export_marks_which_features_were_selected(trained_trainer, tmp_path):
    ranked = trained_trainer.get_feature_importance_df()
    chosen = ranked.head(5)["feature"].tolist()

    out = trained_trainer.export_feature_importance(tmp_path / "fi.csv", selected_features=chosen)

    df = pd.read_csv(out)
    assert df["selected"].sum() == 5
    assert set(df.loc[df["selected"], "feature"]) == set(chosen)
    assert len(df) == 30, "rejected features stay in the CSV — that is the point of the selected column"


@pytest.mark.unit
def test_export_creates_missing_parent_directories(trained_trainer, tmp_path):
    out = trained_trainer.export_feature_importance(tmp_path / "nested" / "deeper" / "fi.csv")
    assert out is not None and out.exists()


@pytest.mark.unit
def test_export_returns_none_rather_than_an_empty_file(tmp_path):
    trainer = ClassifierTrainer(model_type="random_forest")
    target = tmp_path / "fi.csv"

    assert trainer.export_feature_importance(target) is None
    assert not target.exists(), "an empty CSV would look like a model with no important features"


@pytest.mark.unit
def test_summary_reports_every_trained_feature_not_a_fixed_twenty(trained_trainer):
    summary = trained_trainer.get_evaluation_summary()

    assert summary is not None
    assert len(summary["top_features"]) == 30, "the summary used to stop at 20 regardless of the model"
    assert summary["n_features"] == 30
