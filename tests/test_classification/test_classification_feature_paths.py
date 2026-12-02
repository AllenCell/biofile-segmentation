"""The values a model trains and predicts on are the values in the features table.

Two paths used to hand the model something else:

* the Streamlit page read a Parquet table, wrote it to a temporary CSV and read
  that back, and pandas' CSV float parser does not round-trip -- a large share
  of the values came back changed in the last bit, float32 columns almost all;
  the temporary file was never deleted either;
* the classify stage trained on FeatureLoader's data (text columns detected as
  numeric parsed into numbers) but predicted on the raw frame, where those
  columns were still text.
"""

from __future__ import annotations

import io
import tempfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pyarrow")

from bfs2.classification.annotation_manager import CellAnnotationManager  # noqa: E402
from bfs2.classification.batch_classifier import BatchClassifier  # noqa: E402
from bfs2.classification.classifier_trainer import ClassifierTrainer  # noqa: E402
from bfs2.classification.feature_loader import FeatureLoader  # noqa: E402

pytestmark = pytest.mark.unit


def _features(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "scene_id": "S0",
            "timepoint": 1,
            "object_id": np.arange(1, n + 1),
            "int_mean": rng.standard_normal(n) * 10.0 ** rng.uniform(-4, 4, n),
            "texture": (rng.standard_normal(n) * 1e3).astype(np.float32),
            "volume": rng.integers(10, 900, n),
        }
    )


def _annotations(path, n: int = 80) -> None:
    manager = CellAnnotationManager(class_names=["unlabeled", "A", "B"])
    for i in range(1, n + 1):
        manager.annotate(object_id=i, timepoint=1, class_label="A" if i % 2 else "B", scene_id="S0")
    manager.save(path)


def test_the_fixture_does_not_survive_a_csv_round_trip():
    frame = _features()
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    buffer.seek(0)
    back = pd.read_csv(buffer)
    # pandas >= 3.1 parses float64 back exactly, so int_mean can survive; the float32
    # column still comes back as different float64 values, which is what the tests
    # below need to detect a CSV intermediate.
    assert (back["texture"].to_numpy() != frame["texture"].to_numpy().astype(np.float64)).sum() > 0


@pytest.fixture
def private_tempdir(tmp_path, monkeypatch):
    folder = tmp_path / "tmp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


def test_training_from_parquet_sees_the_stored_values(tmp_path, monkeypatch, private_tempdir):
    pytest.importorskip("streamlit")
    from bfs2.ui.streamlit_app import background_jobs as bj
    from bfs2.ui.streamlit_app.pages import classification

    features = _features()
    features_path = tmp_path / "features.parquet"
    features.to_parquet(features_path, index=False)
    annotations_path = tmp_path / "annotations.json"
    _annotations(annotations_path)

    seen = {}
    original_fit = ClassifierTrainer.fit

    def recording_fit(self, X, y, **kwargs):
        seen["X"] = X.copy()
        return original_fit(self, X, y, **kwargs)

    monkeypatch.setattr(ClassifierTrainer, "fit", recording_fit)
    result = classification._train_classifier(
        bj.JobState(key="k", stage="classification", project_root=tmp_path),
        features_path=str(features_path),
        annotations_path=str(annotations_path),
        project_root=tmp_path,
        model_type="random_forest",
        cv_folds=2,
        normalize_method="none",
        generate_report=False,
        add_timestamp_model=False,
        cuml_available=False,
        use_top_features=False,
        n_top_features=5,
        use_balanced_weights=False,
    )
    assert result["ok"], result

    expected, _, _ = FeatureLoader(pd.read_parquet(features_path)).get_training_data(
        CellAnnotationManager.load(annotations_path)
    )
    assert seen["X"].dtype == expected.dtype
    assert np.array_equal(seen["X"].view(np.uint64), expected.view(np.uint64))
    assert list(private_tempdir.iterdir()) == [], "no temporary copy of the features is left behind"


def test_prediction_from_parquet_predicts_the_stored_values(tmp_path, private_tempdir):
    pytest.importorskip("streamlit")
    from bfs2.ui.streamlit_app import background_jobs as bj
    from bfs2.ui.streamlit_app.pages import classification

    features = _features()
    features_path = tmp_path / "features.parquet"
    features.to_parquet(features_path, index=False)
    loader = FeatureLoader(pd.read_parquet(features_path))
    X, y, _ = loader.get_training_data(_manager())
    trainer = ClassifierTrainer("random_forest", {"n_estimators": 20, "n_jobs": 1})
    trainer.fit(
        X, y, class_names=loader.get_training_class_names(), feature_names=loader.feature_columns, compute_cv=False
    )
    model_path = tmp_path / "models" / "rf.pkl"
    trainer.save(model_path)

    result = classification._predict_all_cells(
        bj.JobState(key="k", stage="classification", project_root=tmp_path),
        features_path=features_path,
        project_root=tmp_path,
        model_path=model_path,
        min_confidence=0.0,
    )
    assert result["ok"], result
    expected = tmp_path / "expected.csv"
    BatchClassifier(ClassifierTrainer.load(model_path)).predict(FeatureLoader(pd.read_parquet(features_path))).to_csv(
        expected, index=False
    )
    assert open(result["predictions_path"], "rb").read() == expected.read_bytes()
    assert list(private_tempdir.iterdir()) == []


def _manager() -> CellAnnotationManager:
    manager = CellAnnotationManager(class_names=["unlabeled", "A", "B"])
    for i in range(1, 81):
        manager.annotate(object_id=i, timepoint=1, class_label="A" if i % 2 else "B", scene_id="S0")
    return manager


def test_classify_stage_predicts_text_numeric_columns_as_numbers(tmp_path):
    """A column FeatureLoader parses (mostly numbers, a few Windows inf tokens) is a feature both times."""
    from bfs2.api import run_classification
    from bfs2.types.requests import ClassificationRequest

    features = _features()
    poisoned = features["int_mean"].map(repr).astype(object)
    poisoned[::50] = "1.#INF"
    features["int_mean"] = poisoned
    features_path = tmp_path / "features.csv"
    features.to_csv(features_path, index=False)
    annotations_path = tmp_path / "annotations.json"
    _annotations(annotations_path)

    result = run_classification(
        ClassificationRequest(
            features_path=features_path,
            output_dir=tmp_path / "out",
            annotations_path=annotations_path,
            classifier_type="random_forest",
            use_gpu=False,
        )
    )
    assert result.success, result.error_message

    loader = FeatureLoader(pd.read_csv(features_path))
    assert "int_mean" in loader.feature_columns
    expected = BatchClassifier(ClassifierTrainer.load(result.model_path)).predict(loader)
    got = pd.read_csv(result.predictions_path)
    pd.testing.assert_series_equal(got["predicted_class"], expected["predicted_class"], check_dtype=False)
