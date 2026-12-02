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


@pytest.mark.unit
@pytest.mark.parametrize(("given", "expected"), [("auto", "auto"), (12, 12.0), ("12.5", 12.5)])
def test_tracking_search_radius_accepts_auto_or_a_number(given, expected):
    model = service_app.TrackingRequestModel(masks_dir="/m", search_radius=given)
    assert model.search_radius == expected


@pytest.mark.unit
def test_tracking_search_radius_rejects_any_other_text_at_submit():
    """A typo is a 422 when the job is submitted, not a float() error inside the job later."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        service_app.TrackingRequestModel(masks_dir="/m", search_radius="autoo")


@pytest.fixture
def rest_client(tmp_path, monkeypatch):
    """A loopback TestClient over a service rooted at tmp_path, with no API key."""
    from fastapi.testclient import TestClient

    monkeypatch.setenv("BFS_SERVICE_ROOT", str(tmp_path))
    monkeypatch.delenv("BFS_API_KEY", raising=False)
    monkeypatch.delenv("BFS_CORS_ORIGINS", raising=False)
    return TestClient(service_app.create_app(), client=("127.0.0.1", 50000))


@pytest.fixture
def captured_segmentation(monkeypatch):
    """Stub run_segmentation (no Cellpose) and capture the SegmentationRequest it is handed."""
    import bfs2.api

    captured: dict = {}

    def _fake_run(req, progress_callback=None):
        captured["req"] = req
        return _FakeResult()

    # _run_segmentation_job imports run_segmentation from bfs2.api inside its body.
    monkeypatch.setattr(bfs2.api, "run_segmentation", _fake_run)
    return captured


@pytest.mark.unit
@pytest.mark.parametrize(
    "fields,expected",
    [
        ({"nuclei_method": "3d_flows"}, "3d_flows"),
        ({"nuclei_method": "2d_stitched"}, "2d_stitched"),
        ({}, "3d_flows"),
        ({"use_3d": False}, "2d_stitched"),
        ({"use_3d": True}, "3d_flows"),
        ({"use_3d": True, "nuclei_method": "3d_flows"}, "3d_flows"),
    ],
)
def test_segment_endpoint_runs_the_requested_nuclei_method(
    rest_client, captured_segmentation, tmp_path, fields, expected
):
    """Test that POST /api/v1/segment hands the runner the method the client asked for.

    The job used to pass only use_3d, which SegmentationRequest overwrote from its
    nuclei_method default, so every REST job ran 2d_stitched.
    """
    payload = {"input_path": str(tmp_path / "in"), "output_dir": str(tmp_path / "out"), "channel": "0", **fields}

    r = rest_client.post("/api/v1/segment", json=payload)

    assert r.status_code == 200, r.text
    job = rest_client.get(f"/api/v1/jobs/{r.json()['job_id']}").json()
    assert not (job.get("error") or ""), f"segmentation job failed: {job.get('error')}"
    req = captured_segmentation["req"]
    assert req.nuclei_method == expected
    assert req.use_3d is (expected == "3d_flows")


@pytest.mark.unit
@pytest.mark.parametrize(
    "fields",
    [{"use_3d": True, "nuclei_method": "2d_stitched"}, {"use_3d": False, "nuclei_method": "3d_flows"}],
)
def test_segment_endpoint_rejects_a_conflicting_use_3d_and_nuclei_method(
    rest_client, captured_segmentation, tmp_path, fields
):
    """Test that a client sending both method fields with values that disagree gets 422, not a guess."""
    payload = {"input_path": str(tmp_path / "in"), "output_dir": str(tmp_path / "out"), "channel": "0", **fields}

    r = rest_client.post("/api/v1/segment", json=payload)

    assert r.status_code == 422, r.text
    assert "use_3d" in r.text and "nuclei_method" in r.text
    assert "req" not in captured_segmentation


@pytest.mark.unit
@pytest.mark.parametrize("fields,expected", [({}, "3d_flows"), ({"nuclei_method": "2d_stitched"}, "2d_stitched")])
def test_pipeline_endpoint_runs_the_requested_nuclei_method(rest_client, monkeypatch, tmp_path, fields, expected):
    """Test that /api/v1/pipeline segments with the requested method, defaulting to 3d_flows like the CLI/GUI."""
    import types

    import bfs2.api

    captured: dict = {}

    def _fake_run_pipeline(request, progress_callback=None, output_callback=None):
        captured["request"] = request
        return types.SimpleNamespace(to_dict=dict)

    monkeypatch.setattr(bfs2.api, "run_pipeline", _fake_run_pipeline)
    payload = {"input_path": str(tmp_path / "in"), "output_dir": str(tmp_path / "out"), **fields}

    r = rest_client.post("/api/v1/pipeline", json=payload)

    assert r.status_code == 200, r.text
    assert captured["request"].segmentation.nuclei_method == expected


@pytest.mark.unit
def test_health_and_openapi_report_the_installed_version(rest_client):
    """Test that /health and the OpenAPI document report bfs2.__version__, not a hardcoded "2.0.0"."""
    import bfs2

    assert rest_client.get("/health").json()["version"] == bfs2.__version__
    assert rest_client.app.version == bfs2.__version__
    assert rest_client.get("/openapi.json").json()["info"]["version"] == bfs2.__version__
