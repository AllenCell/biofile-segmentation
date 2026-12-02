"""Streamed prediction must write the pre-change predictions, byte for byte.

The reference is the frozen pre-change ``BatchClassifier.predict`` on the whole
table loaded as a FeatureLoader, written with ``to_csv(index=False)`` -- what
the Streamlit page and the classify stage did. ``predict_to_csv`` reads the
same table from disk in small row blocks; the files are compared as bytes and
the summary against the whole predictions table.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from bfs2.classification.batch_classifier import BatchClassifier
from bfs2.classification.classifier_trainer import (
    AVAILABLE_CLASSIFIERS,
    ClassifierTrainer,
    _predict_is_argmax_of_proba,
)
from bfs2.classification.feature_loader import FeatureLoader
from bfs2.classification.feature_table import FeatureTable

from ._legacy_classification import (
    LegacyBatchClassifier,
    LegacyBatchClassifierMethods,
    LegacyFeatureLoader,
    legacy_predict_with_confidence,
)

pytest.importorskip("pyarrow")

pytestmark = pytest.mark.unit

# Small but deterministic models: forests single-threaded so the per-tree
# probability sum is added in one order on every run.
FAST_PARAMS = {
    "random_forest": {"n_estimators": 15, "n_jobs": 1},
    "extra_trees": {"n_estimators": 15, "n_jobs": 1},
    "gradient_boosting": {"n_estimators": 15},
    "adaboost": {"n_estimators": 10},
    "knn": {"n_jobs": 1},
}


def _table(seed: int, n: int = 2000, with_dataset: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "scene_id": rng.choice(["S0", "S1", "S2"], n),
            "timepoint": rng.integers(1, 7, n),
            "object_id": rng.integers(1, 200, n),
            "int_mean": rng.normal(100, 20, n),
            "volume": rng.integers(10, 900, n),
            "texture": rng.standard_normal(n),
        }
    )
    # Enough coarse features that KNN searches by brute force and meets exact
    # distance ties, the case whose tie-breaking depends on how rows are batched.
    for k in range(16):
        frame[f"shape_{k}"] = np.round(rng.standard_normal(n), 1)
    frame.loc[rng.random(n) < 0.08, "texture"] = np.nan
    if with_dataset:
        frame["dataset_id"] = rng.choice(["plateA", "plateB"], n)
        frame.loc[frame["dataset_id"] == "plateB", "int_mean"] += 35
    return frame


def _trained(model_type: str, table: pd.DataFrame, normalize: str, batch_normalized: bool, seed: int):
    rng = np.random.default_rng(seed + 100)
    loader = FeatureLoader(table.copy())
    if normalize != "none":
        loader.normalize(normalize)
    labelled = loader.data.sample(n=min(240, len(loader.data)), random_state=seed)
    X = labelled[loader.feature_columns].fillna(0.0).to_numpy()
    y = (labelled["int_mean"].to_numpy() > np.median(labelled["int_mean"])).astype(int) + rng.integers(0, 2, len(X))
    trainer = ClassifierTrainer(model_type=model_type, model_params=FAST_PARAMS.get(model_type))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trainer.fit(X, y + 1, class_names=["a", "b", "c"], feature_names=loader.feature_columns, compute_cv=False)
    trainer.scaler = loader.scaler
    trainer.batch_normalized = batch_normalized
    return trainer


@pytest.fixture
def small_blocks(monkeypatch):
    """97-row reads and 256-row prediction blocks, so every table spans several of each."""
    import bfs2.classification.batch_classifier as batch_classifier

    original = FeatureTable.block_rows
    monkeypatch.setattr(
        FeatureTable, "block_rows", lambda self, n=None: 97 if self.format == "parquet" else original(self, n)
    )
    monkeypatch.setattr(batch_classifier, "_PREDICTION_BLOCK_CELLS", 1)


def _reference(trainer, table: pd.DataFrame, min_confidence: float, tmp_path) -> tuple[pd.DataFrame, bytes]:
    whole = LegacyBatchClassifier(trainer).predict(LegacyFeatureLoader(table.copy()), min_confidence=min_confidence)
    path = tmp_path / "reference.csv"
    whole.to_csv(path, index=False)
    return whole, path.read_bytes()


def _assert_summary_matches(summary, whole: pd.DataFrame):
    assert summary.n_predictions == len(whole)
    assert np.float64(summary.mean_confidence).tobytes() == np.float64(whole["confidence"].mean()).tobytes()
    pd.testing.assert_series_equal(summary.class_counts, whole["predicted_class"].value_counts())
    pd.testing.assert_series_equal(summary.scene_class_sizes, whole.groupby(["scene_id", "predicted_class"]).size())
    pd.testing.assert_series_equal(
        summary.timepoint_class_sizes, whole.groupby(["timepoint", "predicted_class"]).size()
    )
    assert summary.n_scenes == whole["scene_id"].nunique()
    assert summary.n_timepoints == whole["timepoint"].nunique()


@pytest.mark.parametrize("model_type", sorted(AVAILABLE_CLASSIFIERS))
@pytest.mark.parametrize("normalize", ["none", "standard"])
def test_streamed_predictions_equal_pre_change_predict(tmp_path, small_blocks, model_type, normalize):
    table = _table(seed=len(model_type))
    trainer = _trained(model_type, table, normalize, batch_normalized=False, seed=1)
    whole, expected = _reference(trainer, table, 0.0, tmp_path)

    source = tmp_path / "features.parquet"
    table.to_parquet(source, index=False)
    summary = BatchClassifier(trainer).predict_to_csv(source, tmp_path / "out" / "predictions.csv")

    assert (tmp_path / "out" / "predictions.csv").read_bytes() == expected
    _assert_summary_matches(summary, whole)
    in_memory = BatchClassifier(trainer).predict(FeatureLoader(table.copy()))
    pd.testing.assert_frame_equal(in_memory, whole)


@pytest.mark.parametrize("with_dataset", [False, True])
def test_streamed_batch_normalized_predictions_equal_pre_change_predict(tmp_path, small_blocks, with_dataset):
    table = _table(seed=5, with_dataset=with_dataset)
    trainer = _trained("random_forest", table, "standard", batch_normalized=True, seed=2)
    whole, expected = _reference(trainer, table, 0.4, tmp_path)

    for name, write in (
        ("f.parquet", lambda p: table.to_parquet(p, index=False)),
        ("f.csv", lambda p: table.to_csv(p, index=False)),
    ):
        source = tmp_path / name
        write(source)
        out = tmp_path / f"{name}.predictions.csv"
        summary = BatchClassifier(trainer).predict_to_csv(source, out, min_confidence=0.4)
        assert out.read_bytes() == expected, name
        _assert_summary_matches(summary, whole)


def test_streamed_prediction_refuses_a_plate_too_small_to_normalise(tmp_path):
    table = _table(seed=6, n=200, with_dataset=True)
    table.loc[table.index[:-5], "dataset_id"] = "plateA"
    table.loc[table.index[-5:], "dataset_id"] = "tiny"
    trainer = _trained("random_forest", table, "none", batch_normalized=True, seed=3)
    with pytest.raises(ValueError, match="Only 5 rows for dataset 'tiny'"):
        LegacyBatchClassifier(trainer).predict(LegacyFeatureLoader(table.copy()))
    source = tmp_path / "f.parquet"
    table.to_parquet(source, index=False)
    with pytest.raises(ValueError, match="Only 5 rows for dataset 'tiny'"):
        BatchClassifier(trainer).predict_to_csv(source, tmp_path / "p.csv")
    assert not (tmp_path / "p.csv").exists(), "a failed run must not leave a predictions file"


@pytest.mark.parametrize("model_type", ["logistic_regression", "random_forest"])
def test_nan_anywhere_clips_infinities_in_every_block(tmp_path, small_blocks, model_type):
    """predict() fills NaN and clips inf across the whole X when ANY value is NaN.

    The clipped value (float64 max) is then too large for a forest's float32
    input, so the forest fails -- in the old code and the new alike.
    """
    table = _table(seed=7)
    trainer = _trained(model_type, table, "none", batch_normalized=False, seed=4)
    table.loc[len(table) - 3, "int_mean"] = np.inf  # far from the NaN rows, in another block
    source = tmp_path / "f.parquet"
    table.to_parquet(source, index=False)
    try:
        _, expected = _reference(trainer, table, 0.0, tmp_path)
    except ValueError as exc:
        with pytest.raises(ValueError, match="too large"):
            BatchClassifier(trainer).predict_to_csv(source, tmp_path / "p.csv")
        assert "too large" in str(exc)
        return
    BatchClassifier(trainer).predict_to_csv(source, tmp_path / "p.csv")
    assert (tmp_path / "p.csv").read_bytes() == expected


def test_forest_label_comes_from_its_probabilities_including_ties():
    """One pass for forests: their predict() is classes_.take(argmax(predict_proba))."""
    rng = np.random.default_rng(0)
    # Half of the training rows are identical with opposite labels: any test row
    # that lands in their leaf gets probability exactly 0.5 / 0.5.
    X = np.vstack([np.zeros((40, 3)), rng.standard_normal((40, 3)) + 3])
    y = np.concatenate([np.repeat([1, 2], 20), rng.integers(1, 3, 40)])
    trainer = ClassifierTrainer("random_forest", {"n_estimators": 3, "n_jobs": 1, "bootstrap": False})
    trainer.fit(X, y, class_names=["a", "b"], feature_names=["f0", "f1", "f2"], compute_cv=False)
    Xt = np.vstack([np.zeros((50, 3)), rng.standard_normal((5000, 3)) + 3])
    proba = trainer.predict_proba(Xt)
    assert (proba[:, 0] == proba[:, 1]).any(), "the fixture must contain exact ties"
    assert _predict_is_argmax_of_proba(trainer.model)
    labels, confidences, probabilities = trainer.predict_with_confidence(Xt)
    np.testing.assert_array_equal(labels, trainer.model.predict(Xt))
    reference = legacy_predict_with_confidence(trainer, Xt)
    for got, want in zip((labels, confidences, probabilities), reference, strict=True):
        np.testing.assert_array_equal(got, want)


def test_logistic_label_can_differ_from_its_probabilities_so_it_keeps_predict():
    """Why only forests take the one-pass path: a decision of +1e-20 rounds to a 0.5/0.5 tie."""
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression().fit(np.array([[0.0], [1.0]]), [0, 1])
    model.coef_[:] = 0.0
    model.intercept_[:] = 1e-20
    X = np.zeros((3, 1))
    assert model.predict(X).tolist() == [1, 1, 1]
    assert model.classes_.take(np.argmax(model.predict_proba(X), axis=1)).tolist() == [0, 0, 0]
    assert not _predict_is_argmax_of_proba(model)
    trainer = ClassifierTrainer("logistic_regression")
    trainer.model = model
    np.testing.assert_array_equal(trainer.predict_with_confidence(X)[0], model.predict(X))


def test_predict_to_annotations_and_tracking_update_equal_pre_change(tmp_path):
    table = _table(seed=8, n=300)
    trainer = _trained("random_forest", table, "none", batch_normalized=False, seed=5)
    new = BatchClassifier(trainer)
    old = LegacyBatchClassifierMethods(trainer)
    for min_confidence in (0.0, 0.5, 0.8):
        got = new.predict_to_annotations(table.copy(), min_confidence=min_confidence)
        want = old.predict_to_annotations(table.copy(), min_confidence=min_confidence)
        assert (
            got.to_dataframe()
            .drop(columns=["timestamp"], errors="ignore")
            .equals(want.to_dataframe().drop(columns=["timestamp"], errors="ignore"))
        )
    tracks = {"tracks": {str(o): [{"timepoint": int(t)} for t in range(1, 7)] for o in range(1, 200, 7)}}
    path = tmp_path / "tracking_data.json"
    path.write_text(__import__("json").dumps(tracks))
    got = new.update_tracking_data(path, table.copy(), output_path=tmp_path / "new.json")
    want = old.update_tracking_data(path, table.copy(), output_path=tmp_path / "old.json")
    got["classification_metadata"].pop("classified_at")
    want["classification_metadata"].pop("classified_at")
    assert got == want


def test_knn_blocks_keep_the_whole_tables_neighbour_ties(tmp_path, small_blocks):
    """Coarse features make exact distance ties; how scikit-learn breaks them depends on batching."""
    rng = np.random.default_rng(11)
    n_train, n_rows, n_features = 3000, 7000, 20
    names = [f"shape_{k}" for k in range(n_features)]
    X = np.round(rng.standard_normal((n_train, n_features)), 1)
    y = (X[:, 0] + rng.standard_normal(n_train) > 0).astype(int) + 1
    trainer = ClassifierTrainer("knn", {"n_jobs": 1})
    trainer.fit(X, y, class_names=["a", "b"], feature_names=names, compute_cv=False)
    table = pd.DataFrame(np.round(rng.standard_normal((n_rows, n_features)), 1), columns=names)
    table.insert(0, "object_id", np.arange(n_rows))
    table.insert(1, "timepoint", 1)
    _, expected = _reference(trainer, table, 0.0, tmp_path)
    source = tmp_path / "f.parquet"
    table.to_parquet(source, index=False)

    BatchClassifier(trainer).predict_to_csv(source, tmp_path / "p.csv")
    assert (tmp_path / "p.csv").read_bytes() == expected

    # The policy is load-bearing: 256-row blocks (fewer rows than the training
    # set, so scikit-learn parallelises over the training rows on several
    # threads and merges per-thread heaps) break some ties differently.
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads

    if _openmp_effective_n_threads() > 1:
        values = table[names].values
        blocked = np.concatenate([trainer.model.predict_proba(values[i : i + 256]) for i in range(0, n_rows, 256)])
        assert not np.array_equal(blocked, trainer.model.predict_proba(values))


def test_predictions_file_gets_the_umask_permissions(tmp_path):
    import os
    import stat

    table = _table(seed=9, n=300)
    trainer = _trained("random_forest", table, "none", batch_normalized=False, seed=6)
    source = tmp_path / "f.parquet"
    table.to_parquet(source, index=False)
    old_mask = os.umask(0o022)
    try:
        BatchClassifier(trainer).predict_to_csv(source, tmp_path / "p.csv")
        table.to_csv(tmp_path / "reference.csv")
    finally:
        os.umask(old_mask)
    mode = stat.S_IMODE((tmp_path / "p.csv").stat().st_mode)
    assert mode == stat.S_IMODE((tmp_path / "reference.csv").stat().st_mode)
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == [], "no temporary file is left"
