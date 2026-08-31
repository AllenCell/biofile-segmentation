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
    job = service_app._create_job("preprocess", tmp_path / "out")
    with patch("bfs2.api.run_preprocessing", _fake_run):
        asyncio.run(service_app._run_preprocessing_job(job.job_id, model))

    req = captured["req"]
    assert req.black_reference is True
    assert str(req.black_reference_path).endswith("ref.tif")
    assert req.crop_use_gpu is False  # use_gpu=False overrides the CSV True
    assert service_app._jobs[job.job_id].status == service_app.JobStatus.COMPLETED


@pytest.mark.unit
@pytest.mark.parametrize(
    "url",
    ["s3://bucket/scene.nd2", "gs://bucket/scene.nd2", "https://host/scene.nd2", "az://c/scene.nd2"],
)
def test_preprocess_job_preserves_a_remote_input_url(tmp_path, url):
    """A remote input URL must reach the reader intact, not resolved to a path.

    ``Path("s3://bucket/scene.nd2").resolve()`` yields
    ``<cwd>/s3:/bucket/scene.nd2``, which no reader can ever fetch. The endpoint
    deliberately exempts a remote input from confinement and _run_pipeline_job
    already preserves it; the preprocessing worker must too.
    """
    captured = {}

    def _fake_run(req, progress_callback=None):
        captured["req"] = req
        return _FakeResult()

    model = service_app.PreprocessRequestModel(
        input_path=url,
        output_dir=str(tmp_path / "out"),
    )
    job = service_app._create_job("preprocess", tmp_path / "out")
    with patch("bfs2.api.run_preprocessing", _fake_run):
        asyncio.run(service_app._run_preprocessing_job(job.job_id, model))

    assert service_app._jobs[job.job_id].status == service_app.JobStatus.COMPLETED, (
        f"preprocess job failed: {service_app._jobs[job.job_id].error}"
    )
    req = captured["req"]
    assert isinstance(req.input_path, str), f"remote URL was converted to {type(req.input_path).__name__}"
    assert req.input_path == url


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
    job = service_app._create_job("classification", tmp_path / "out")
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
