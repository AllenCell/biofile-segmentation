"""Tests for BatchClassifier.from_model_file."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from bfs2.classification.batch_classifier import BatchClassifier


@pytest.mark.unit
def test_from_model_file_with_absolute_path(tmp_path: Path) -> None:
    """from_model_file resolves and loads an absolute .pkl path."""
    model_file = tmp_path / "classifier.pkl"
    model_file.write_bytes(b"fake")

    mock_trainer = MagicMock()
    with patch("bfs2.classification.batch_classifier.ClassifierTrainer.load", return_value=mock_trainer) as mock_load:
        bc = BatchClassifier.from_model_file(str(model_file))

    mock_load.assert_called_once_with(Path(str(model_file)))
    assert bc.trainer is mock_trainer


@pytest.mark.unit
def test_from_model_file_default_model_dir_used_when_none(tmp_path: Path) -> None:
    """from_model_file defaults classification_model_dir to 'models/classification'."""
    mock_trainer = MagicMock()
    with patch("bfs2.classification.batch_classifier.ClassifierTrainer.load", return_value=mock_trainer):
        with patch(
            "bfs2.classification.batch_classifier.resolve_classification_model",
            return_value=tmp_path / "model.pkl",
        ) as mock_resolve:
            BatchClassifier.from_model_file("mymodel")

    mock_resolve.assert_called_once_with("mymodel", "models/classification")


@pytest.mark.unit
def test_from_model_file_explicit_model_dir(tmp_path: Path) -> None:
    """from_model_file uses the provided classification_model_dir."""
    mock_trainer = MagicMock()
    with patch("bfs2.classification.batch_classifier.ClassifierTrainer.load", return_value=mock_trainer):
        with patch(
            "bfs2.classification.batch_classifier.resolve_classification_model",
            return_value=tmp_path / "model.pkl",
        ) as mock_resolve:
            BatchClassifier.from_model_file("mymodel", classification_model_dir=str(tmp_path))

    mock_resolve.assert_called_once_with("mymodel", str(tmp_path))


@pytest.mark.unit
class TestGroupedNormalizationDtype:
    """Integer feature columns must widen before receiving z-scores.

    Found by CodeRabbit: writing float z-scores into an int64 column through
    .loc is deprecated in pandas ("Setting an item of incompatible dtype ...
    will raise an error in a future version"). It happens to upcast today, so
    the values are right and nothing fails — until the pandas that raises.
    """

    def _frame(self, n=40):
        rng = np.random.default_rng(0)
        return pd.DataFrame(
            {
                "dataset_id": ["A"] * n + ["B"] * n,
                "object_id": list(range(2 * n)),
                "timepoint": [1] * (2 * n),
                # Integer dtype on purpose: a voxel count is a natural int.
                "volume": np.concatenate([rng.integers(10, 100, n), rng.integers(1000, 2000, n)]),
            }
        )

    def test_the_columns_are_float_before_the_grouped_assignment(self):
        import warnings

        from bfs2.classification.batch_normalization import normalize_new_batch

        features_df = self._frame()
        assert features_df["volume"].dtype == np.int64, "fixture must start as int"

        # The production sequence: widen, then assign per group.
        for column in ["volume"]:
            features_df[column] = pd.to_numeric(features_df[column], errors="coerce").astype(float)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for dataset_id, group in features_df.groupby("dataset_id", sort=False):
                normalized, _ = normalize_new_batch(group, ["volume"], dataset_id=str(dataset_id))
                features_df.loc[group.index, ["volume"]] = normalized[["volume"]].to_numpy()
            dtype_warnings = [w for w in caught if "incompatible dtype" in str(w.message)]

        assert not dtype_warnings, f"pandas still warns: {[str(w.message)[:80] for w in dtype_warnings]}"
        assert features_df["volume"].dtype == np.float64

    def test_the_predict_path_widens_them(self):
        """Guards the production code, not just the pattern."""
        repo_root = Path(__file__).resolve().parents[2]
        source = (repo_root / "bfs2/classification/batch_classifier.py").read_text(encoding="utf-8")
        grouped = source[source.index("Predicting several plates at once") - 900 :]
        assert "astype(float)" in grouped[:900], "the grouped branch no longer widens before assigning"
