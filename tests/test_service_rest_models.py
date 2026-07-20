"""REST parity: the new preprocess/classify endpoints build their requests via
the single-source CSV adapters, so an API caller's params map reproduces CLI/GUI.
"""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.unit

pytest.importorskip("fastapi")
pytest.importorskip("pydantic")

from bfs2.service import app as service_app  # noqa: E402


class _FakeResult:
    success = True

    def to_dict(self):
        return {"success": True}


@pytest.mark.unit
def test_preprocess_job_builds_request_via_adapter(tmp_path):
    """POST-body params flow through params_to_preprocess_request: br_path ->
    black_reference_path, and --no-gpu (use_gpu=False) forces crop_use_gpu off."""
    captured = {}

    def _fake_run(req, progress_callback=None):
        captured["req"] = req
        return _FakeResult()

    model = service_app.PreprocessRequestModel(
        input_path=str(tmp_path / "in.nd2"),
        output_dir=str(tmp_path / "out"),
        params={"blackref_enabled": "true", "br_path": str(tmp_path / "ref.tif"), "crop_use_gpu": "true"},
        use_gpu=False,
    )
    job = service_app._create_job("preprocess")
    with patch("bfs2.api.run_preprocessing", _fake_run):
        asyncio.run(service_app._run_preprocessing_job(job.job_id, model))

    req = captured["req"]
    assert req.black_reference is True
    assert str(req.black_reference_path).endswith("ref.tif")
    assert req.crop_use_gpu is False  # use_gpu=False overrides the CSV True
    assert service_app._jobs[job.job_id].status == service_app.JobStatus.COMPLETED


@pytest.mark.unit
def test_classification_job_builds_request_via_adapter(tmp_path):
    """POST-body params flow through params_to_classification_request:
    cls_model_type -> classifier_type, and an explicit model_path is honored."""
    captured = {}

    def _fake_run(req, progress_callback=None):
        captured["req"] = req
        return _FakeResult()

    model = service_app.ClassificationRequestModel(
        features_path=str(tmp_path / "features.parquet"),
        output_dir=str(tmp_path / "out"),
        params={"cls_model_type": "xgboost"},
        model_path=str(tmp_path / "m.joblib"),
    )
    job = service_app._create_job("classification")
    with patch("bfs2.api.run_classification", _fake_run):
        asyncio.run(service_app._run_classification_job(job.job_id, model))

    req = captured["req"]
    assert req.classifier_type == "xgboost"
    assert str(req.model_path).endswith("m.joblib")
    assert str(req.features_path).endswith("features.parquet")
    assert service_app._jobs[job.job_id].status == service_app.JobStatus.COMPLETED


@pytest.mark.unit
def test_new_endpoints_registered():
    """Both new routes exist on the app."""
    app = service_app.create_app()
    paths = {r.path for r in app.routes if hasattr(r, "path")}
    assert "/api/v1/preprocess" in paths
    assert "/api/v1/classify" in paths
