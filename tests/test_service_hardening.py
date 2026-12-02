"""Unit tests for REST service hardening (C1, C2, C5, C12, N34, N35).

Every route was previously reachable unauthenticated and accepted arbitrary
filesystem paths, ``/api/v1/pipeline`` raised TypeError on every call, cancelling
a job did nothing, and pipeline progress was non-monotonic.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import bfs2.service.app as service_app  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_stop_flag():
    """Clear the shared stop flag around every test.

    Cancellation raises a stop flag; a leaked one makes a later test's job stop
    immediately, which shows up as an unrelated failure elsewhere in the suite.
    """
    from bfs2.utils.stop_flag import clear_stop

    clear_stop()
    yield
    clear_stop()


@pytest.fixture
def root(tmp_path, monkeypatch):
    """Point the service root at a tmp dir and clear any inherited API key."""
    monkeypatch.setenv("BFS_SERVICE_ROOT", str(tmp_path))
    monkeypatch.delenv("BFS_API_KEY", raising=False)
    monkeypatch.delenv("BFS_CORS_ORIGINS", raising=False)
    importlib.reload(service_app)
    return tmp_path


@pytest.fixture
def client(root):
    # An unauthenticated service serves loopback clients only, so the test client
    # has to declare a loopback peer; TestClient's default is "testclient".
    return TestClient(service_app.create_app(), client=("127.0.0.1", 50000))


# --------------------------------------------------------------------- C1
@pytest.mark.unit
def test_local_use_needs_no_credential(client):
    """Test that with no key configured the API stays open, as before."""
    assert client.get("/health").status_code == 200
    assert client.get("/api/v1/jobs").status_code == 200


@pytest.mark.unit
def test_configured_key_is_required_on_api_routes(root, monkeypatch):
    """Test that once a key is configured, /api/v1 requires it but /health does not."""
    monkeypatch.setenv("BFS_API_KEY", "s3cret")
    c = TestClient(service_app.create_app())
    assert c.get("/health").status_code == 200, "liveness probe must stay open"
    assert c.get("/api/v1/jobs").status_code == 401
    assert c.get("/api/v1/jobs", headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/api/v1/jobs", headers={"X-API-Key": "s3cret"}).status_code == 200


@pytest.mark.unit
@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", " 127.0.0.1 "])
def test_loopback_binds_without_a_key(host, monkeypatch):
    """Test that loopback binds are allowed with no key."""
    monkeypatch.delenv("BFS_API_KEY", raising=False)
    service_app.require_api_key_for_host(host)  # must not raise


@pytest.mark.unit
@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.10", "::"])
def test_exposed_bind_without_a_key_is_refused(host, monkeypatch):
    """Test that binding a non-loopback interface without a key fails at startup.

    Failing loudly is the point: silently serving an unauthenticated API on a
    reachable interface is the condition being fixed.
    """
    monkeypatch.delenv("BFS_API_KEY", raising=False)
    with pytest.raises(ValueError, match="Refusing to bind"):
        service_app.require_api_key_for_host(host)


@pytest.mark.unit
def test_exposed_bind_with_a_key_is_allowed(monkeypatch):
    """Test that a configured key permits an exposed bind."""
    monkeypatch.setenv("BFS_API_KEY", "s3cret")
    service_app.require_api_key_for_host("0.0.0.0")  # must not raise


@pytest.mark.unit
@pytest.mark.parametrize("peer", ["203.0.113.7", "192.168.1.10", "2001:db8::1", ""])
def test_direct_uvicorn_launch_refuses_remote_clients_without_a_key(root, peer):
    """Test that the documented `uvicorn bfs2.service.app:app` path is authenticated.

    That launch imports the module-level app and never runs
    require_api_key_for_host, so the bind host cannot be trusted. With no key
    configured the service must serve this machine only.
    """
    c = TestClient(service_app.app, client=(peer, 40000))
    r = c.get("/api/v1/jobs")
    assert r.status_code == 401, "an unauthenticated service must not serve a remote client"
    assert service_app.API_KEY_ENV in r.json()["detail"], "the 401 must say how to fix it"
    assert c.get("/health").status_code == 200, "liveness probe must stay open"


@pytest.mark.unit
@pytest.mark.parametrize("peer", ["127.0.0.1", "127.0.0.5", "::1", "::ffff:127.0.0.1"])
def test_every_loopback_spelling_is_served_without_a_key(root, peer):
    """Test that a local client is not locked out by the peer check.

    A dual-stack socket reports the IPv4-mapped form, and 127.0.0.0/8 is all
    loopback; treating either as remote would break local use.
    """
    c = TestClient(service_app.app, client=(peer, 40000))
    assert c.get("/api/v1/jobs").status_code == 200


@pytest.mark.unit
def test_a_configured_key_admits_a_remote_client(root, monkeypatch):
    """Test that the API key is what opens the service to other hosts."""
    monkeypatch.setenv("BFS_API_KEY", "s3cret")
    c = TestClient(service_app.create_app(), client=("203.0.113.7", 40000))
    assert c.get("/api/v1/jobs").status_code == 401
    assert c.get("/api/v1/jobs", headers={"X-API-Key": "s3cret"}).status_code == 200


# --------------------------------------------------------------------- C2
@pytest.mark.unit
@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"input_path": "/etc/passwd", "output_dir": "/tmp/evil", "channel": "0"}, id="both_outside"),
        pytest.param({"input_path": "/etc", "channel": "0"}, id="input_outside"),
    ],
)
def test_paths_outside_the_service_root_are_rejected(client, payload):
    """Test that a client cannot name a path outside the service root."""
    assert client.post("/api/v1/segment", json=payload).status_code == 403


@pytest.mark.unit
def test_traversal_out_of_the_root_is_rejected(client, root):
    """Test that ../ escapes are resolved before the confinement check."""
    r = client.post(
        "/api/v1/segment",
        json={"input_path": f"{root}/../../etc", "output_dir": str(root / "out"), "channel": "0"},
    )
    assert r.status_code == 403


@pytest.mark.unit
def test_paths_inside_the_root_are_accepted(client, root):
    """Test that legitimate in-root paths are not blocked."""
    r = client.post(
        "/api/v1/segment",
        json={"input_path": str(root / "in"), "output_dir": str(root / "out"), "channel": "0"},
    )
    assert r.status_code == 200


@pytest.mark.unit
@pytest.mark.parametrize(
    "path",
    [
        pytest.param("/api/v1/runs", id="list_runs"),
        pytest.param("/api/v1/runs/run_a/features", id="query_features"),
        pytest.param("/api/v1/runs/run_a/summary", id="run_summary"),
    ],
)
def test_analytics_project_dir_outside_the_service_root_is_rejected(client, tmp_path, path):
    """Test that the read-only analytics endpoints confine project_dir too.

    They opened a FeatureCatalog on any directory the client named, so a sibling
    project's features were queryable from outside the root. The two query
    endpoints also wrap everything in `except Exception`, which would downgrade
    the 403 to a 400 if the check moved inside the try.
    """
    outside = tmp_path.parent / "outside_project"
    outside.mkdir(exist_ok=True)
    r = client.get(path, params={"project_dir": str(outside)})
    assert r.status_code == 403
    assert "project_dir" in r.json()["detail"]


@pytest.mark.unit
def test_rejection_is_synchronous_not_deferred_to_the_job(client):
    """Test that the 403 reaches the caller instead of failing a queued job.

    Confining inside the background task would return 200 with a job id, so the
    client would only learn of the rejection by polling.
    """
    r = client.post("/api/v1/features", json={"masks_dir": "/etc", "raw_dir": "/etc", "output_dir": "/tmp/x"})
    assert r.status_code == 403
    assert "job_id" not in r.json()


@pytest.mark.unit
def test_confine_path_returns_a_resolved_path(root):
    """Test that confine_path yields the resolved path when it is inside root."""
    out = service_app.confine_path(str(root / "a" / ".." / "b"), root, "output_dir")
    assert out == (root / "b").resolve()


@pytest.mark.unit
def test_every_job_creating_endpoint_validates_paths_first():
    """Test that no job-creating endpoint can skip the confinement gate.

    The endpoint is the trust boundary — handlers receive already-validated
    values, so an endpoint added later that forgets this call would accept
    arbitrary paths again. Structural, so it fails on the omission itself.
    """
    import ast
    import inspect
    import re
    import textwrap

    # Anchored to the enclosing endpoint function, not a fixed character window:
    # the endpoint bodies are short enough that a lookback of a few hundred
    # characters reaches into the PREVIOUS endpoint, so an endpoint that omitted
    # the call would still find its neighbour's and pass.
    tree = ast.parse(textwrap.dedent(inspect.getsource(service_app.create_app)))
    creators = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef) or node.name == "create_app":
            continue
        body_src = ast.unparse(node)
        if "_create_job(" not in body_src:
            continue
        job_type = re.search(r'_create_job\(["\']([a-z]+)', body_src).group(1)
        creators.append(job_type)
        assert "validate_request_paths(request)" in body_src[: body_src.index("_create_job(")], (
            f"endpoint creating job type {job_type!r} does not validate paths first"
        )
    assert creators, "expected to find job-creating endpoints"


@pytest.mark.unit
def test_handlers_do_not_raise_http_errors_outside_a_request():
    """Test that job handlers no longer re-confine paths.

    Re-confining inside a background task raised HTTPException where no request
    context exists to render it, and broke direct invocation of the handlers.
    """
    import inspect

    for handler in (
        service_app._run_segmentation_job,
        service_app._run_features_job,
        service_app._run_preprocessing_job,
        service_app._run_classification_job,
    ):
        src = inspect.getsource(handler)
        assert "confine_path(" not in src, f"{handler.__name__} re-confines; that belongs at the endpoint"


# --------------------------------------------------------------------- C5
@pytest.mark.unit
def test_no_cors_middleware_without_configured_origins(root):
    """Test that no cross-origin access is granted by default."""
    app = service_app.create_app()
    assert not [m for m in app.user_middleware if "CORS" in str(m)]


@pytest.mark.unit
def test_configured_origins_are_used_verbatim(root, monkeypatch):
    """Test that origins come from config and the wildcard is gone."""
    monkeypatch.setenv("BFS_CORS_ORIGINS", "https://lab.example.org, https://other.example")
    app = service_app.create_app()
    cors = [str(m) for m in app.user_middleware if "CORS" in str(m)]
    assert cors, "expected CORS middleware when origins are configured"
    assert "https://lab.example.org" in cors[0]
    assert "'*'" not in cors[0]


# --------------------------------------------------------------------- C12
@pytest.fixture
def pipeline_call(monkeypatch):
    """Stub run_pipeline and capture the PipelineRequest the handler built.

    The stage inputs are directories the stages themselves create, so a real run
    cannot reach COMPLETED from an empty tmp dir. Stubbing the executor keeps the
    request construction — the thing under test — fully exercised.
    """
    import types

    import bfs2.api

    captured: dict = {}

    def fake_run_pipeline(request, progress_callback=None, output_callback=None):
        captured["request"] = request
        return types.SimpleNamespace(to_dict=dict)

    # _run_pipeline_job imports run_pipeline from bfs2.api inside its body, so
    # patching the module attribute takes effect.
    monkeypatch.setattr(bfs2.api, "run_pipeline", fake_run_pipeline)
    return captured


@pytest.mark.unit
def test_pipeline_request_is_built_from_fields_that_exist(client, root, pipeline_call):
    """Test that /api/v1/pipeline no longer raises TypeError on construction.

    PipelineRequest takes a stage list plus nested per-stage requests; the seven
    flat kwargs previously passed did not exist on it. Asserted as "the job
    reached COMPLETED with no error", not as "the error text lacks two
    substrings" — the latter passes for any other failure too.
    """
    r = client.post("/api/v1/pipeline", json={"input_path": str(root / "in"), "output_dir": str(root / "out")})
    assert r.status_code == 200
    job = client.get(f"/api/v1/jobs/{r.json()['job_id']}").json()
    assert not (job.get("error") or ""), f"pipeline job failed: {job.get('error')}"
    assert job["status"] == service_app.JobStatus.COMPLETED
    assert "request" in pipeline_call, "run_pipeline was never reached"


@pytest.mark.unit
@pytest.mark.parametrize(
    "flags,expected",
    [
        ({}, ["preprocess", "segment", "track", "features"]),
        ({"run_preprocessing": False}, ["segment", "track", "features"]),
        ({"run_tracking": False, "run_features": False}, ["preprocess", "segment"]),
    ],
)
def test_stage_list_follows_the_run_flags(client, root, flags, expected, pipeline_call):
    """Test that the run_* booleans map onto the stage list."""
    body = {"input_path": str(root / "in"), "output_dir": str(root / "out"), **flags}
    assert client.post("/api/v1/pipeline", json=body).status_code == 200
    assert list(pipeline_call["request"].stages) == expected


@pytest.mark.unit
def test_stage_paths_point_where_the_stages_actually_write(client, root, pipeline_call):
    """Test that each nested stage request reads what the previous stage wrote.

    run_preprocessing writes to output_dir/"preprocessed" and run_segmentation
    writes its masks straight into output_dir, so pointing tracking/features at
    output_dir/"masks" failed every run with "Masks directory not found", and a
    segmentation input of the raw file failed the "directory of TIFFs" glob.
    """
    out = root / "out"
    r = client.post(
        "/api/v1/pipeline",
        json={"input_path": str(root / "scene.nd2"), "output_dir": str(out)},
    )
    assert r.status_code == 200
    req = pipeline_call["request"]

    assert req.segmentation.input_path == out / "preprocessed", "segmentation must read the preprocessing output"
    assert req.tracking.masks_dir == out, "segmentation writes masks into output_dir"
    assert req.features.masks_dir == out
    assert req.features.raw_dir == out / "preprocessed", "raw_dir must not fall back to Path('.')"


@pytest.mark.unit
def test_segmentation_reads_the_raw_input_when_preprocessing_is_skipped(client, root, pipeline_call):
    """Test that skipping preprocessing does not point segmentation at a dir that is never written."""
    r = client.post(
        "/api/v1/pipeline",
        json={
            "input_path": str(root / "already_preprocessed"),
            "output_dir": str(root / "out"),
            "run_preprocessing": False,
        },
    )
    assert r.status_code == 200
    assert pipeline_call["request"].segmentation.input_path == root / "already_preprocessed"


# --------------------------------------------------------------------- N34
@pytest.mark.unit
def test_cancelling_a_running_job_records_the_request(client, root):
    """Test that cancelling marks the job and records it for the completion guard."""
    r = client.post("/api/v1/segment", json={"input_path": str(root / "in"), "channel": "0"})
    job_id = r.json()["job_id"]
    service_app._jobs[job_id].status = service_app.JobStatus.RUNNING

    d = client.delete(f"/api/v1/jobs/{job_id}")
    assert d.status_code == 200
    assert d.json()["status"] == service_app.JobStatus.CANCELLED
    assert job_id in service_app._cancelled_jobs
    assert service_app._jobs[job_id].status == service_app.JobStatus.CANCELLED


@pytest.mark.unit
def test_cancelling_a_finished_job_does_not_claim_success(client, root):
    """Test that DELETE reports the real outcome for an already-finished job.

    Returning "cancelled" unconditionally meant a caller could not tell a real
    cancellation from a no-op.
    """
    r = client.post("/api/v1/segment", json={"input_path": str(root / "in"), "channel": "0"})
    job_id = r.json()["job_id"]
    service_app._jobs[job_id].status = service_app.JobStatus.COMPLETED

    body = client.delete(f"/api/v1/jobs/{job_id}").json()
    assert body["status"] == service_app.JobStatus.COMPLETED
    assert "already finished" in body["detail"]


def _drive_segmentation_worker(monkeypatch, root, job_id, worker):
    """Run _run_segmentation_job for ``job_id`` with ``worker`` standing in for the run.

    _run_segmentation_job imports run_segmentation from bfs2.api inside its body,
    so patching the module attribute takes effect; ``worker`` then executes in the
    handler's thread-pool executor — the same place a cancellation lands mid-run.
    """
    import asyncio

    import bfs2.api

    monkeypatch.setattr(bfs2.api, "run_segmentation", worker)
    asyncio.run(
        service_app._run_segmentation_job(
            job_id,
            service_app.SegmentationRequestModel(
                input_path=str(root / "in"), output_dir=str(root / "out"), channel="0"
            ),
        )
    )
    return service_app._jobs[job_id]


def _pending_segmentation_job(root) -> str:
    """A PENDING segmentation job, created without running the endpoint's background task.

    Posting to /api/v1/segment would run the real run_segmentation first and leave
    a finished status and result behind, which is exactly what the guard is
    supposed to protect.
    """
    return service_app._create_job("segmentation", root / "out").job_id


@pytest.mark.unit
def test_cancelled_status_survives_the_worker_finishing(client, root, monkeypatch):
    """Test that a cancelled job is not overwritten to COMPLETED afterwards.

    Drives the worker through its completion path, which is where the guard
    lives; asserting only on the state right after DELETE never reaches it. The
    DELETE is issued from inside the running worker, which is the real sequence —
    the handler sets RUNNING before a cancellation can arrive.
    """
    import types

    job_id = _pending_segmentation_job(root)
    cancel: dict = {}

    def worker(req, progress_callback=None):
        cancel["response"] = client.delete(f"/api/v1/jobs/{job_id}").json()
        return types.SimpleNamespace(to_dict=dict)

    job = _drive_segmentation_worker(monkeypatch, root, job_id, worker)

    assert cancel["response"]["status"] == service_app.JobStatus.CANCELLED
    assert job.status == service_app.JobStatus.CANCELLED, "a cancelled job must not be resurrected"
    assert job.result is None
    assert job_id not in service_app._cancelled_jobs, "the guard must release the cancellation state"


@pytest.mark.unit
def test_cancelled_worker_failure_is_not_reported_as_a_failure(client, root, monkeypatch):
    """Test that an exception raised by the aborting worker keeps the job CANCELLED."""
    job_id = _pending_segmentation_job(root)

    def worker(req, progress_callback=None):
        client.delete(f"/api/v1/jobs/{job_id}")
        raise RuntimeError("stopped by user request")

    job = _drive_segmentation_worker(monkeypatch, root, job_id, worker)

    assert job.status == service_app.JobStatus.CANCELLED, "an aborted job is not a failed job"
    assert job.error is None


@pytest.mark.unit
def test_an_uncancelled_worker_still_completes(client, root, monkeypatch):
    """Test that the guard does not swallow the normal completion path."""
    import types

    job_id = _pending_segmentation_job(root)
    job = _drive_segmentation_worker(
        monkeypatch, root, job_id, lambda req, progress_callback=None: types.SimpleNamespace(to_dict=dict)
    )

    assert job.status == service_app.JobStatus.COMPLETED
    assert job.progress == 1.0


# --------------------------------------------------------------------- N35
@pytest.mark.unit
def test_progress_bases_are_monotonic_and_distinct():
    """Test that each stage starts where the previous one ended.

    The old expression compared weights instead of using stage order, so
    tracking and features (both 0.2) shared a base of 0.1 and progress could
    jump to 1.0 then fall back.
    """
    order = ("preprocessing", "segmentation", "tracking", "features")
    weights = {"preprocessing": 0.1, "segmentation": 0.5, "tracking": 0.2, "features": 0.2}
    bases = [sum(weights[s] for s in order[: order.index(stage)]) for stage in order]

    assert bases == pytest.approx([0.0, 0.1, 0.6, 0.8])
    assert bases == sorted(bases), "progress must not go backwards"
    assert len(set(bases)) == len(bases), "no two stages may share a band"
    assert bases[-1] + weights[order[-1]] == pytest.approx(1.0), "bands must cover exactly 1.0"


@pytest.mark.unit
def test_old_progress_formula_was_actually_wrong():
    """Test that the replaced expression really did collide two stages.

    Pins the defect so the fix cannot be silently reverted.
    """
    weights = {"preprocessing": 0.1, "segmentation": 0.5, "tracking": 0.2, "features": 0.2}

    def old_base(stage: str) -> float:
        return sum(w for s, w in weights.items() if weights.get(stage, 0) > w)

    assert old_base("tracking") == old_base("features") == pytest.approx(0.1)
    assert old_base("segmentation") == pytest.approx(0.5)  # overlaps tracking's own band


# --------------------------------------------------------------------- misc
@pytest.mark.unit
def test_service_root_defaults_to_cwd(monkeypatch, tmp_path):
    """Test that the service root falls back to the working directory."""
    monkeypatch.delenv("BFS_SERVICE_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    assert service_app.service_root() == Path(tmp_path).resolve()


@pytest.mark.unit
def test_api_key_comparison_is_constant_time():
    """Test that key checking uses compare_digest, not ==."""
    import inspect

    src = inspect.getsource(service_app.verify_api_key)
    assert "compare_digest" in src
    assert "x_api_key ==" not in src


# ------------------------------------------------- review follow-ups (lane 01)
@pytest.mark.unit
@pytest.mark.parametrize(
    "url",
    ["s3://bucket/scene.nd2", "gs://bucket/scene.nd2", "https://host/scene.nd2", "az://c/scene.nd2"],
)
def test_remote_urls_are_not_treated_as_local_paths(url):
    """Test that a remote input URL is not mangled into a local pseudo-path.

    Resolving "s3://bucket/x.nd2" yields "<cwd>/s3:/bucket/x.nd2", which the
    readers can never fetch. This repo already fixed that once for the CLI
    ("preserve cloud URLs in batch preprocess input"); confinement must not
    reintroduce it.
    """
    assert service_app.is_remote_url(url)


@pytest.mark.unit
def test_remote_input_passes_validation_while_output_is_still_confined(client, root):
    """Test that a remote input is accepted but a local output is still confined."""
    ok = client.post(
        "/api/v1/preprocess",
        json={"input_path": "s3://bucket/scene.nd2", "output_dir": str(root / "out")},
    )
    assert ok.status_code == 200, "a remote input must not be rejected as an out-of-root path"

    bad = client.post(
        "/api/v1/preprocess",
        json={"input_path": "s3://bucket/scene.nd2", "output_dir": "/tmp/evil"},
    )
    assert bad.status_code == 403, "the local output must still be confined"


@pytest.mark.unit
def test_confine_path_refuses_to_mangle_a_url(root):
    """Test that confine_path rejects a URL rather than silently resolving it."""
    with pytest.raises(Exception) as exc:
        service_app.confine_path("s3://bucket/x.nd2", root, "input_path")
    assert getattr(exc.value, "status_code", None) == 400


@pytest.mark.unit
def test_non_ascii_api_key_is_rejected_without_raising(root, monkeypatch):
    """Test that a non-ASCII credential yields 401 rather than a TypeError.

    ``secrets.compare_digest`` raises TypeError on a non-ASCII str, which would
    surface as a 500. This is exercised against the dependency directly: httpx
    refuses to send a non-ASCII header at all, but a proxy or non-conformant
    client can deliver latin-1 bytes that Starlette decodes to such a string.
    """
    import asyncio
    from types import SimpleNamespace

    monkeypatch.setenv("BFS_API_KEY", "s3cret")
    fake_request = SimpleNamespace(url=SimpleNamespace(path="/api/v1/jobs"))

    with pytest.raises(Exception) as exc:
        asyncio.run(service_app.verify_api_key(fake_request, "ké¥-with-ünïcode"))
    assert getattr(exc.value, "status_code", None) == 401, f"expected 401, got {exc.value!r}"


@pytest.mark.unit
def test_every_enabled_stage_gets_its_nested_request():
    """Test that no enabled stage is left with a None request.

    Listing "track"/"features" in `stages` while their requests are None made
    run_pipeline skip them and still report success — a silently partial run.
    """
    import inspect

    src = inspect.getsource(service_app._run_pipeline_job)
    for field in ("preprocess=", "segmentation=", "tracking=", "features="):
        assert field in src, f"pipeline request does not populate {field!r}"


@pytest.mark.unit
def test_pipeline_output_dir_is_never_none(client, root):
    """Test that omitting output_dir does not crash BaseRequest.__post_init__.

    __post_init__ calls .is_absolute() on output_dir, so None raises.
    """
    r = client.post("/api/v1/pipeline", json={"input_path": str(root / "in")})
    assert r.status_code == 200
    job = client.get(f"/api/v1/jobs/{r.json()['job_id']}").json()
    assert "is_absolute" not in (job.get("error") or "")
    assert "NoneType" not in (job.get("error") or "")


@pytest.mark.unit
def test_cancellation_state_is_released(client, root):
    """Test that a cancelled job's id and stop flag do not leak.

    A retained flag stops the next job immediately; a retained id grows the set
    for the process lifetime.
    """
    r = client.post("/api/v1/segment", json={"input_path": str(root / "in"), "channel": "0"})
    job_id = r.json()["job_id"]
    service_app._jobs[job_id].status = service_app.JobStatus.RUNNING
    client.delete(f"/api/v1/jobs/{job_id}")
    assert job_id in service_app._cancelled_jobs

    service_app._release_cancelled(job_id)
    assert job_id not in service_app._cancelled_jobs
    assert job_id not in service_app._job_roots

    from bfs2.utils.stop_flag import is_stop_requested

    assert not is_stop_requested(), "stop flag must not leak to the next job"


# ------------------------------------------------- review follow-ups (lane 02)
@pytest.mark.unit
@pytest.mark.parametrize(
    "endpoint,body_key,params",
    [
        ("preprocess", "input_path", {"br_path": "/etc/passwd"}),
        ("preprocess", "input_path", {"label_free_model_dir": "/etc"}),
        ("preprocess", "input_path", {"label_free_model_dir": "../../../etc"}),
        ("classify", "features_path", {"cls_model_file": "/etc/passwd"}),
        ("classify", "features_path", {"cls_annotations_file": "../../../etc/passwd"}),
    ],
)
def test_path_valued_params_cannot_escape_the_service_root(client, root, endpoint, body_key, params):
    """Test that a path smuggled through `params` is confined like a declared field.

    validate_request_paths only sees the model's own fields, so these reached the
    CSV adapters — and then the file readers — unconfined.
    """
    body = {body_key: str(root / "in"), "output_dir": str(root / "out"), "params": params}
    r = client.post(f"/api/v1/{endpoint}", json=body)
    assert r.status_code == 403, f"{params} escaped the service root"
    assert "job_id" not in r.json(), "the job must be refused, not queued"


@pytest.mark.unit
def test_in_root_params_paths_are_still_accepted(client, root):
    """Test that the params guard does not block legitimate in-root values."""
    r = client.post(
        "/api/v1/preprocess",
        json={
            "input_path": str(root / "in"),
            "output_dir": str(root / "out"),
            "params": {"br_path": str(root / "blackref.tif"), "label_free_model_dir": "models/labelfree"},
        },
    )
    assert r.status_code == 200


@pytest.mark.unit
def test_a_job_without_an_output_dir_still_gets_its_own_cancellation_scope(client, root):
    """Test that cancelling never raises the shared default stop flag.

    With no root recorded, request_stop(None) wrote ~/.bfs2/.stop_requested,
    which every worker polls — so cancelling one job stopped unrelated ones, and
    releasing it cleared their cancellation too.
    """
    from bfs2.utils.stop_flag import is_stop_requested

    r = client.post("/api/v1/segment", json={"input_path": str(root / "in"), "channel": "0"})
    job_id = r.json()["job_id"]
    service_app._jobs[job_id].status = service_app.JobStatus.RUNNING
    assert job_id in service_app._job_roots, "every job needs a recorded root"

    client.delete(f"/api/v1/jobs/{job_id}")
    job_root = service_app._job_roots[job_id]
    assert is_stop_requested(job_root), "the job's own stop flag must be raised"
    assert not is_stop_requested(), "the shared default flag must never be touched"


@pytest.mark.unit
def test_unknown_stage_does_not_drive_progress_backwards():
    """Test that an unrecognised stage name is ignored rather than reset to 0.1.

    run_pipeline emits "pipeline" for its own bookkeeping; treating it as a
    0.0 base with 0.1 weight dragged a job's progress backwards mid-run.
    """
    import inspect

    src = inspect.getsource(service_app._run_pipeline_job)
    assert "max(job.progress" in src, "progress must be monotonic"

    # The else-branch for an unrecognised stage must bail out rather than fall
    # through to the 0.0-base/0.1-weight computation.
    else_branch = src.split("else:")[-1].split("job.progress =")[0]
    assert "return" in else_branch, f"unknown stages must be skipped, got: {else_branch[:200]}"
