"""The page workers and the classify stage stream the features table instead of loading it.

FeatureLoader is the in-memory loader (the whole table as one DataFrame);
these paths must not construct it, and must still produce what it produced
(the byte-for-byte comparisons live in test_classification_feature_paths.py
and test_streaming_prediction.py).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pyarrow")

from bfs2.classification import feature_loader  # noqa: E402
from bfs2.classification.annotation_manager import CellAnnotationManager  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.fixture
def no_in_memory_loader(monkeypatch):
    def refuse(self, *args, **kwargs):
        raise AssertionError("the whole features table was loaded into a FeatureLoader")

    monkeypatch.setattr(feature_loader.FeatureLoader, "__init__", refuse)


def _project(tmp_path, n=400):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "scene_id": rng.choice(["S0", "S1"], n),
            "timepoint": rng.integers(1, 4, n),
            "object_id": np.arange(1, n + 1),
            "int_mean": rng.normal(100, 20, n),
            "volume": rng.integers(10, 900, n),
        }
    )
    features = tmp_path / "features.parquet"
    frame.to_parquet(features, index=False)
    manager = CellAnnotationManager(class_names=["unlabeled", "A", "B"])
    for row in frame.iloc[:120].itertuples():
        manager.annotate(
            object_id=int(row.object_id),
            timepoint=int(row.timepoint),
            class_label="A" if row.int_mean > 100 else "B",
            scene_id=row.scene_id,
        )
    annotations = tmp_path / "annotations.json"
    manager.save(annotations)
    return features, annotations


def test_page_trains_and_predicts_without_loading_the_table(tmp_path, no_in_memory_loader):
    pytest.importorskip("streamlit")
    from bfs2.ui.streamlit_app import background_jobs as bj
    from bfs2.ui.streamlit_app.pages import classification

    features, annotations = _project(tmp_path)
    job = bj.JobState(key="k", stage="classification", project_root=tmp_path)
    trained = classification._train_classifier(
        job,
        features_path=str(features),
        annotations_path=str(annotations),
        project_root=tmp_path,
        model_type="random_forest",
        cv_folds=2,
        normalize_method="standard",
        generate_report=False,
        add_timestamp_model=False,
        cuml_available=False,
        use_top_features=False,
        n_top_features=5,
        use_balanced_weights=False,
    )
    assert trained["ok"], trained
    predicted = classification._predict_all_cells(
        job,
        features_path=features,
        project_root=tmp_path,
        model_path=Path(trained["model_path"]),
        min_confidence=0.0,
    )
    assert predicted["ok"], predicted
    summary = predicted["summary"]
    assert summary.n_predictions == 400
    assert predicted["notes"][1:] == ["Loaded 400 total cells", "Scenes: 2", "Timepoints: 3"]
    assert len(pd.read_csv(predicted["predictions_path"])) == 400


def test_classify_stage_trains_and_predicts_without_loading_the_table(tmp_path, no_in_memory_loader):
    from bfs2.api import run_classification
    from bfs2.types.requests import ClassificationRequest

    features, annotations = _project(tmp_path)
    result = run_classification(
        ClassificationRequest(
            features_path=features,
            output_dir=tmp_path / "out",
            annotations_path=annotations,
            classifier_type="random_forest",
            use_gpu=False,
        )
    )
    assert result.success, result.error_message
    assert result.num_classified == 400
    predictions = pd.read_csv(result.predictions_path)
    assert result.class_distribution == {
        str(k): int(v) for k, v in predictions["predicted_class"].value_counts().items()
    }
