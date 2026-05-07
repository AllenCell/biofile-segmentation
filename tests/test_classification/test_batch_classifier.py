"""Tests for BatchClassifier.from_model_file."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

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
