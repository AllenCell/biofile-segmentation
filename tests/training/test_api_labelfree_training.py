"""Tests for the run_labelfree_training API entry point (dry-run, no GPU)."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

from bfs2.api import run_labelfree_training
from bfs2.types import LabelFreeTrainingRequest, LabelFreeTrainingResult


def _make_dataset(d, n=3):
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        tifffile.imwrite(str(d / f"fov{i}_input.tif"), np.random.randint(0, 255, (5, 16, 16), dtype=np.uint16))
        tifffile.imwrite(str(d / f"fov{i}_target.tif"), np.random.randint(0, 255, (5, 16, 16), dtype=np.uint16))


@pytest.mark.unit
def test_run_labelfree_training_dry_run_stages_without_model(tmp_path):
    """A dry run stages volume pairs but produces no trained model."""
    data = tmp_path / "data"
    _make_dataset(data)

    request = LabelFreeTrainingRequest(
        dataset_dirs=[data],
        base_ckpt=tmp_path / "acm_v2.ckpt",
        output_dir=tmp_path / "out",
        dry_run=True,
    )
    result = run_labelfree_training(request)

    assert isinstance(result, LabelFreeTrainingResult)
    assert result.success
    assert result.model_path is None
    assert result.n_source_volumes == 3
    assert result.n_train_samples > 0


@pytest.mark.unit
def test_run_labelfree_training_reports_failure_on_missing_data(tmp_path):
    """Missing pairs produce a failed result, not an exception."""
    empty = tmp_path / "empty"
    empty.mkdir()
    request = LabelFreeTrainingRequest(
        dataset_dirs=[empty],
        base_ckpt=tmp_path / "acm_v2.ckpt",
        output_dir=tmp_path / "out",
        dry_run=True,
    )
    result = run_labelfree_training(request)

    assert not result.success
    assert "No (input, target) pairs" in (result.error_message or "")


@pytest.mark.unit
def test_labelfree_training_result_to_dict_roundtrips_fields():
    """LabelFreeTrainingResult serializes its training-specific fields."""
    from pathlib import Path

    model_path = Path("/tmp/m")
    base_ckpt = Path("/tmp/acm_v2.ckpt")
    result = LabelFreeTrainingResult(
        success=True,
        model_path=model_path,
        base_model="acm_v2",
        base_ckpt=base_ckpt,
        n_source_volumes=4,
        eval_metrics={"volume": {"psnr": 22.0, "pearson": 0.9, "mse": 0.01}},
    )
    d = result.to_dict()
    # Compare via str(Path(...)) so the assertion is OS-agnostic (Windows uses backslashes).
    assert d["model_path"] == str(model_path)
    assert d["base_model"] == "acm_v2"
    assert d["base_ckpt"] == str(base_ckpt)
    assert d["eval_metrics"]["volume"]["pearson"] == 0.9
