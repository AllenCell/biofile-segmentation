"""Tests for the run_training API entry point (dry-run, no cellpose/GPU)."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

from bfs2.api import run_training
from bfs2.types import TrainingRequest, TrainingResult


def _make_dataset(d, n=3):
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        tifffile.imwrite(str(d / f"v{i}.tif"), np.random.randint(0, 255, (5, 16, 16), dtype=np.uint16))
        mask = np.zeros((5, 16, 16), dtype=np.uint16)
        mask[1:4, 2:8, 2:8] = 1
        mask[1:4, 10:14, 10:14] = 2
        tifffile.imwrite(str(d / f"v{i}_masks.tif"), mask)


@pytest.mark.unit
def test_run_training_dry_run_stages_without_model(tmp_path):
    """Test that a dry run stages slices but produces no model."""
    data = tmp_path / "data"
    _make_dataset(data)

    request = TrainingRequest(
        dataset_dirs=[data],
        output_dir=tmp_path / "out",
        compartment="nuclei",
        planes=("YX",),
        dry_run=True,
    )
    result = run_training(request)

    assert isinstance(result, TrainingResult)
    assert result.success
    assert result.model_path is None
    assert result.n_source_volumes == 3
    assert result.n_train_samples > 0


@pytest.mark.unit
def test_run_training_reports_failure_on_missing_data(tmp_path):
    """Test that missing pairs produce a failed result, not an exception."""
    empty = tmp_path / "empty"
    empty.mkdir()
    request = TrainingRequest(dataset_dirs=[empty], output_dir=tmp_path / "out", dry_run=True)

    result = run_training(request)

    assert not result.success
    assert "No (image, mask) pairs" in (result.error_message or "")


@pytest.mark.unit
def test_training_result_to_dict_roundtrips_fields():
    """Test that TrainingResult serializes its training-specific fields."""
    from pathlib import Path

    result = TrainingResult(
        success=True,
        model_path=Path("/models/m.pth"),
        compartment="nuclei",
        base_model="cpsam",
        eval_metrics={"0.5": 0.8},
        train_losses=[1.0, 0.5],
    )
    d = result.to_dict()
    # to_dict stringifies the Path; compare via Path so it holds on Windows (backslashes).
    assert Path(d["model_path"]) == Path("/models/m.pth")
    assert d["compartment"] == "nuclei"
    assert d["eval_metrics"] == {"0.5": 0.8}
    assert d["train_losses"] == [1.0, 0.5]


@pytest.mark.unit
def test_training_request_rejects_invalid_dataset_dir(tmp_path):
    """Test that a non-path dataset_dirs entry raises a clear error."""
    with pytest.raises(ValueError, match="not a valid path"):
        TrainingRequest(dataset_dirs=[tmp_path, 123], output_dir=tmp_path / "out")
