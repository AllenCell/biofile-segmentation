"""Regression test: run_classification must read the features file into a DataFrame.

The headless classify stage previously did ``FeatureLoader(request.features_path)`` —
passing a Path to a loader that expects a DataFrame (``data.copy()``), crashing with
``'PosixPath' object has no attribute 'copy'``. It now reads the Parquet/CSV file first.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_run_classification_reads_csv_features_no_path_copy(tmp_path):
    pytest.importorskip("sklearn")  # BatchClassifier training deps
    import pandas as pd

    from bfs2.api import run_classification
    from bfs2.types.requests import ClassificationRequest

    feat = tmp_path / "features.csv"
    pd.DataFrame({"label": [0, 1], "feat_a": [1.0, 2.0], "feat_b": [3.0, 4.0]}).to_csv(feat, index=False)

    req = ClassificationRequest(
        features_path=feat,
        output_dir=tmp_path / "out",
        model_path=None,
        annotations_path=None,  # no model + no annotations
        classifier_type="random_forest",
        use_gpu=False,
    )
    res = run_classification(req)

    # The features CSV was read (no Path.copy() crash); it reaches the annotations check.
    assert res.success is False
    assert "copy" not in (res.error_message or "")
    assert "Annotations required" in (res.error_message or "")


def test_run_classification_predicts_with_model_path(tmp_path):
    """Regression: the model_path branch called BatchClassifier.load (nonexistent) -> the classify
    stage raised AttributeError and produced no predictions. It must load via from_model_file and
    write predictions.csv."""
    pytest.importorskip("sklearn")
    import numpy as np
    import pandas as pd

    from bfs2.api import run_classification
    from bfs2.classification.classifier_trainer import ClassifierTrainer
    from bfs2.types.requests import ClassificationRequest

    # Train + save a tiny 2-feature classifier the way the real pkl is saved.
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 2))
    y = (X[:, 0] > 0).astype(int)
    trainer = ClassifierTrainer(model_type="random_forest")
    trainer.fit(X, y, feature_names=["feat_a", "feat_b"], class_names=["neg", "pos"])
    model_file = tmp_path / "clf.pkl"
    trainer.save(model_file)

    feat = tmp_path / "features.csv"
    pd.DataFrame(
        {"object_id": [1, 2, 3], "feat_a": [1.5, -1.2, 0.8], "feat_b": [0.1, 0.2, -0.3]}
    ).to_csv(feat, index=False)

    req = ClassificationRequest(
        features_path=feat,
        output_dir=tmp_path / "out",
        model_path=model_file,
        classifier_type="random_forest",
        use_gpu=False,
    )
    res = run_classification(req)

    assert res.success is True, res.error_message  # no AttributeError from a bad loader
    preds = pd.read_csv(tmp_path / "out" / "classification" / "predictions.csv")
    assert "predicted_class" in preds.columns and len(preds) == 3
