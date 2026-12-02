# Python API and FastAPI Service

<!-- bfs:md-only-banner-start -->
> 🌐 **Prefer the styled version?** View it rendered: [interactive HTML page](https://allencell.github.io/biofile-segmentation/latest/workflows/python-api-and-service.html). The live [docs site](https://allencell.github.io/biofile-segmentation/workflows/python-api-and-service/) deploys after each merge to `main`.
<!-- bfs:md-only-banner-end -->

Embed BFS2 in another Python program with the typed `bfs2.api` entry points, or run it as an HTTP service with the FastAPI app under `bfs2/service/app.py`.

> **Use a different doc if…** you only need to run the pipeline from the shell (use [Direct CLI](direct-cli.md) or [Single-File Pipeline](single-file-pipeline.md)).

---

## When to use this

- You are building a desktop app, web app, or pipeline orchestrator that calls BFS2 as a library.
- You want a long-running BFS2 server that other services submit jobs to over HTTP.
- You are running BFS2 inside a Jupyter notebook and want typed Python objects rather than parsing CLI output.

---

## Section A — Python API

### Entry points (defined in `bfs2/api.py`)

| Function | Request type | Returns |
|---|---|---|
| `run_preprocessing(req)` | `PreprocessRequest` | `PreprocessResult` |
| `run_segmentation(req)` | `SegmentationRequest` | `SegmentationResult` |
| `run_features(req)` | `FeatureRequest` | `FeatureResult` |
| `run_classification(req)` | `ClassificationRequest` | `ClassificationResult` |
| `run_tracking(req)` | `TrackingRequest` | `TrackingResult` |
| `run_plugins(req)` | `PluginsRequest` | `PluginsResult` |
| `run_pipeline(req)` | `PipelineRequest` | `PipelineResult` |
| `run_training(req)` | `TrainingRequest` | `TrainingResult` |
| `run_labelfree_training(req)` | `LabelFreeTrainingRequest` | `LabelFreeTrainingResult` |
| `run_denoise_profile(req)` | `DenoiseProfileRequest` | `DenoiseProfileResult` |

All requests share the `BaseRequest` fields (`analysis_id`, `run_id`, `config_path`, `config_hash`, `output_dir`, `project_root`, `dry_run`); `output_dir` must be absolute unless an absolute `project_root` is given to anchor it. All results share `BaseResult` (`success`, `error_message`, `manifest_path`, `started_at`, `completed_at`, `duration_seconds`).

### Single-stage example: segmentation

```python
from pathlib import Path

from bfs2.api import run_segmentation
from bfs2.types.requests import SegmentationRequest

request = SegmentationRequest(
    input_path=Path("/path/to/project/preprocessed/Raw_Crop/experiment_001_S0"),
    channel="H2B",
    output_dir=Path("/path/to/project"),
    model_nuc="cpsam",
    nuclei_method="3d_flows",
    nuclei_flow_threshold=0.4,
    nuclei_cellprob_threshold=0.0,
    nuclei_min_size=100,
    diameter=None,
    use_gpu=True,
)

result = run_segmentation(request)
if not result.success:
    raise RuntimeError(result.error_message)

print(f"Segmented {result.num_objects} objects in {result.duration_seconds:.1f}s")
print(f"Manifest: {result.manifest_path}")
```

`input_path` is a folder holding the TIFFs directly (one scene); masks are written straight into `output_dir`. Choose 2-D or 3-D segmentation with `nuclei_method`: `"2d_stitched"` (the default) or `"3d_flows"`. Settings are per compartment: `model_nuc`, `nuclei_method`, `nuclei_flow_threshold` and the other `nuclei_*` fields for nuclei, and their `cell_*` twins for whole cells (with `run_cyto=True`). The single-compartment fields (`model_type`, `flow_threshold`, `min_size`, `use_3d`) are still accepted, but prefer the per-compartment fields. `use_3d=True` is an alternative to `nuclei_method="3d_flows"`, and passing `use_3d=False` with `nuclei_method="3d_flows"` raises `ValueError`.

### Full-pipeline example

`PipelineRequest` composes nested per-stage requests. Set a stage's request to `None` (or omit it from `stages`) to skip it. Valid stage names are `preprocess`, `segment`, `track`, `features`, `classify` and `plugins`; stages run in the order listed. `run_pipeline` overwrites every nested request's `output_dir` with the pipeline's own, and segmentation writes its masks straight into that directory, so tracking and features read their masks from `output_dir`.

```python
from pathlib import Path

from bfs2.api import run_pipeline
from bfs2.types.requests import (
    FeatureRequest,
    PipelineRequest,
    PreprocessRequest,
    SegmentationRequest,
    TrackingRequest,
)

output_dir = Path("/path/to/project")
input_path = Path("/data/experiment_001.nd2")

request = PipelineRequest(
    input_path=input_path,
    output_dir=output_dir,
    stages=["preprocess", "segment", "features", "track"],
    preprocess=PreprocessRequest(
        input_path=input_path,
        output_dir=output_dir,
        channels=["H2B", "Membrane", "BF"],
    ),
    segmentation=SegmentationRequest(
        # A folder holding the preprocessed TIFFs directly.
        input_path=output_dir / "preprocessed/Raw_Crop/experiment_001_S0",
        output_dir=output_dir,
        channel="H2B",
        model_nuc="cpsam",
        nuclei_method="3d_flows",
        use_gpu=True,
    ),
    features=FeatureRequest(
        masks_dir=output_dir,
        raw_dir=output_dir / "preprocessed/Raw_Crop/experiment_001_S0",
        output_dir=output_dir,
        channels=["H2B", "Membrane"],
    ),
    tracking=TrackingRequest(
        masks_dir=output_dir,
        output_dir=output_dir,
    ),
)

result = run_pipeline(request)
print("ok" if result.success else result.error_message)
```

### Loading parameters from a saved CSV

For GUI parity, build the requests from the saved `processing_parameters.csv` with the same adapters `bfs batch` uses, rather than constructing every request field by hand:

```python
from pathlib import Path

from bfs2.adapters import params_to_pipeline_request
from bfs2.api import load_params_csv, run_pipeline

params = load_params_csv("/path/to/project/configs/processing_parameters.csv")
request = params_to_pipeline_request(
    params,
    input_path=Path("/data/experiment_001.nd2"),
    output_dir=Path("/path/to/project"),
)
# Stages come from the CSV's pipeline_run_* rows; inspect or override the
# nested requests (request.segmentation, request.tracking, ...) before running.
result = run_pipeline(request)
```

The CSV must carry voxel sampling (`voxel_xy_um` and `voxel_z_um`, or `anisotropy_ratio`); building the segmentation request raises when it cannot resolve one. Per-stage adapters (`params_to_preprocess_request`, `params_to_segmentation_request`, `params_to_tracking_request`, `params_to_feature_request`, `params_to_classification_request`) are exported from `bfs2.adapters` as well. `bfs2.config.parameter_manager.ParameterManager.load_csv()` loads the same file into a `BFS2Configuration` when you want the typed configuration rather than requests.

For most embedding scenarios the CLI form (`bfs batch <params_csv> <file_list_csv> --output-dir ...` via `subprocess`) is simpler than rebuilding the request graph in Python.

---

## Section B — FastAPI Service

The FastAPI app lives at `bfs2/service/app.py`. It exposes pipeline operations as REST endpoints, runs long jobs in FastAPI background tasks, and tracks job status in memory.

### Endpoints

| Method + Path | Body | Purpose |
|---|---|---|
| `GET /health` | — | Liveness check. Returns `{"status": "healthy", "version": "..."}`. |
| `POST /api/v1/segment` | `SegmentationRequestModel` | Start a segmentation job. Returns `JobInfo` with a `job_id`. |
| `POST /api/v1/track` | `TrackingRequestModel` | Start a tracking job. |
| `POST /api/v1/preprocess` | `PreprocessRequestModel` | Start a preprocessing job. `params` holds processing-CSV keys. |
| `POST /api/v1/denoise/profile` | `DenoiseProfileRequestModel` | Profile denoise intensities across plates and write each plate's constant recast to its own processing CSV. |
| `POST /api/v1/features` | `FeatureRequestModel` | Start a feature extraction job. |
| `POST /api/v1/classify` | `ClassificationRequestModel` | Start a classification job. |
| `POST /api/v1/pipeline` | `PipelineRequestModel` | Start a full pipeline job. |
| `GET /api/v1/jobs` | — | List jobs. Optional `?status=` and `?job_type=` filters. |
| `GET /api/v1/jobs/{job_id}` | — | Get job status, progress, and result. |
| `DELETE /api/v1/jobs/{job_id}` | — | Cancel a pending or running job. |
| `GET /api/v1/runs?project_dir=...` | — | List analysis runs in a project. Requires DuckDB. |
| `GET /api/v1/runs/{run_id}/features?project_dir=...` | — | Query features for a run. Requires DuckDB. |
| `GET /api/v1/runs/{run_id}/summary?project_dir=...` | — | Run summary statistics. Requires DuckDB. |
| `GET /api/v1/catalog/runs` | — | List runs in the global catalog. Optional `?tag=` and `?catalog_dir=`. |
| `GET /api/v1/catalog/runs/{run_id}` | — | One catalog run's metadata and summary statistics. |
| `POST /api/v1/catalog/runs` | `RegisterRunModel` | Register a feature directory with the global catalog. |
| `POST /api/v1/catalog/runs/{run_id}/tags` | `TagRunModel` | Add tags to a run (`"replace": true` replaces them). |
| `DELETE /api/v1/catalog/runs/{run_id}/tags` | `TagRunModel` | Remove tags from a run. |
| `GET /api/v1/catalog/tags` | — | List every tag and its run IDs. |
| `POST /api/v1/catalog/training-sets/export` | `ExportTrainingSetModel` | Write a pooled training set; `output_path` must be inside the catalog directory. |

Every catalog endpoint accepts an optional `?catalog_dir=`; without it the server-owned global catalog is used (see [Analytics](analytics.md)). The catalog endpoints also require DuckDB.

The Pydantic request models are defined at the top of `bfs2/service/app.py`; their fields mirror the dataclasses in `bfs2/types/requests.py`.

### Launch the service

```bash
# Local development (loopback only, no credential needed)
bfs service --host 127.0.0.1 --port 8000
uvicorn bfs2.service.app:app --host 127.0.0.1 --port 8000

# With auto-reload during development
uvicorn bfs2.service.app:app --reload --port 8000

# Reachable from other hosts — requires an API key
export BFS_API_KEY='...'
bfs service --host 0.0.0.0 --port 8000
```

**Authentication.** With `BFS_API_KEY` unset, the service answers requests from this machine only; a request from any other address is rejected with 401 (`/health` and the docs stay open). Set `BFS_API_KEY` to serve other hosts, and send it in the `X-API-Key` header:

```bash
curl -s -H "X-API-Key: $BFS_API_KEY" http://server:8000/api/v1/jobs
```

`bfs service` additionally refuses to start on a non-loopback `--host` when no key is set, rather than coming up unauthenticated.

**Path confinement.** Every client-supplied path (including path-valued entries of a `params` map) must resolve inside the service root — the working directory the service started in, or `BFS_SERVICE_ROOT`. Paths outside it are rejected with 403 by the endpoint, before a job is created. A remote input URL (`s3://`, `gs://`, `az://`, `http(s)://`) is exempt — it is fetched by the readers rather than opened from disk — but the local `output_dir` it writes to is still confined. This covers the analytics `project_dir` and the global catalog's `catalog_dir` and `features_path`; the one exemption is a `catalog_dir` the client does *not* send, which resolves to the server-owned global catalog (`BFS2_CATALOG_DIR`, config, or `~/.bfs2/catalog`) and is allowed to sit outside the root.

**Browser clients (CORS).** No cross-origin access is granted by default. To let a browser app on another origin call the API, list the allowed origins in `BFS_CORS_ORIGINS` as a comma-separated string; with the variable unset or empty, the CORS middleware is not installed at all. There is no wildcard — each origin must be named exactly, scheme and port included:

```bash
export BFS_CORS_ORIGINS='https://lab.example.org,http://localhost:5173'
bfs service --host 127.0.0.1 --port 8000
```

Configured origins are permitted for `GET`, `POST` and `DELETE` with the `Content-Type` and `X-API-Key` headers, and credentials are allowed — so pair this with `BFS_API_KEY` rather than relying on the origin list alone.

For production, run behind nginx or a similar reverse proxy and replace the in-memory job store. The default in-process job map is fine for single-process or single-host deployments only.

### Health check

```bash
curl -s http://localhost:8000/health
# {"status": "healthy", "version": "2.x.y"}
```

The `version` field is the installed BFS2 release (`bfs2.__version__`), the same version the OpenAPI document at `/docs` reports.

### Submit a segmentation job

```bash
curl -s -X POST http://localhost:8000/api/v1/segment \
  -H 'Content-Type: application/json' \
  -d '{
    "input_path": "/path/to/project/preprocessed/Raw_Crop/experiment_001_S0",
    "channel": "H2B",
    "output_dir": "/path/to/project",
    "model_type": "cpsam",
    "nuclei_method": "3d_flows",
    "use_gpu": true
  }'
```

`SegmentationRequestModel` exposes a curated subset (`model_type`, `nuclei_method`, `diameter`, `flow_threshold`, `cellprob_threshold`, `min_size`, GPU settings, `tile_grid`, `tile_grid_halo`). `nuclei_method` is `"3d_flows"` (the default, as in the CLI and GUI) or `"2d_stitched"`. The older `use_3d` boolean is deprecated but still accepted: `true` selects `3d_flows` and `false` selects `2d_stitched`. A body that sends both fields with values that disagree is rejected with `422`. `PipelineRequestModel` takes the same `nuclei_method` field, with the same default.

Response (truncated):

```json
{
  "job_id": "5b9d...",
  "job_type": "segmentation",
  "status": "pending",
  "progress": 0.0,
  "created_at": "2026-05-09T12:34:56"
}
```

### Poll job status

```bash
curl -s http://localhost:8000/api/v1/jobs/5b9d...
```

Returns the `JobInfo` with `status` transitioning `pending` → `running` → `completed` (or `failed`). Once complete, `result` contains the operation's output paths and stats.

### Submit a full pipeline job

```bash
curl -s -X POST http://localhost:8000/api/v1/pipeline \
  -H 'Content-Type: application/json' \
  -d '{
    "input_path": "/data/experiment_001.nd2",
    "output_dir": "/path/to/project",
    "channels": ["H2B", "Membrane", "BF"],
    "segmentation_channel": "H2B",
    "nuclei_method": "3d_flows",
    "run_preprocessing": true,
    "run_segmentation": true,
    "run_features": true,
    "run_tracking": true,
    "use_gpu": true
  }'
```

`PipelineRequestModel` takes `nuclei_method`: `"2d_stitched"` or `"3d_flows"`, default `"3d_flows"` (the same default as `/api/v1/segment`, the CLI and the GUI). Unlike `SegmentationRequestModel`, it has no `use_3d` alias: a `use_3d` key in a pipeline body is ignored. Before this change, `PipelineRequestModel` had no way to choose the method, and every REST pipeline job segmented `2d_stitched`. A client that relied on that, and now sends no `nuclei_method`, gets `3d_flows`; send `"nuclei_method": "2d_stitched"` to keep the old behaviour.

### Query features for a run

```bash
curl -s "http://localhost:8000/api/v1/runs/run_2026_05_09_001/features?project_dir=/path/to/project&limit=100"
```

Requires DuckDB (`pip install duckdb`). Returns a JSON object with `columns`, `data`, and `row_count`.

### Cancel a job

```bash
curl -s -X DELETE http://localhost:8000/api/v1/jobs/5b9d...
```

---

## Outputs

Both the API and the service write to the same project directory layout described in [GUI to Headless Batch](gui-to-batch.md#outputs).

---

## Verify it worked

1. **Library**: `result.success is True` and `result.manifest_path` exists.
2. **Service**: poll `GET /api/v1/jobs/{job_id}` until `status == "completed"`; inspect `result.result` for output paths.
3. **Health**: `curl /health` returns 200 with `"status": "healthy"`.

---

## Troubleshooting

**`ImportError: fastapi`**
:   The service deps are optional. Install the `fastapi` extra (`uv pip install --system -e ".[fastapi]"` from a source checkout) or `uv pip install --system fastapi uvicorn`.

**`501 DuckDB not installed`** on the analytics endpoints
:   Install DuckDB: `pip install duckdb`.

**Job stuck in `pending`**
:   Jobs start as FastAPI background tasks and run the stage in the event loop's default thread pool, all inside the one service process. Many submitted jobs compete for that process (and its GPUs). For real concurrency, switch to an external queue (Redis + RQ, Celery, or similar) and replace the in-memory `_jobs` map.

**Cannot reach service across hosts**
:   The default bind is `127.0.0.1:8000`, reachable from this machine only. Start with `--host 0.0.0.0` and set `BFS_API_KEY` (see Authentication above), then confirm the firewall allows the port. CORS is closed unless `BFS_CORS_ORIGINS` is set.

**Different output than the CLI for the same parameters**
:   Confirm you are passing every relevant parameter. The `PipelineRequestModel` in `bfs2/service/app.py` exposes a curated subset; for full GUI parity, use the Python API with `bfs2.adapters.params_to_pipeline_request()` plus a saved CSV (see [Loading parameters from a saved CSV](#loading-parameters-from-a-saved-csv)).

---

## Try it with sample data

> **Note:** Replace the `/data/bfs_sample/sample.nd2` path below with any small ND2/CZI/OME-TIFF/TIFF file you have on hand.

Library — single segmentation call, the simplest end-to-end smoke test. Segmentation reads a folder of TIFFs, so point it at a preprocessed scene folder (or any folder of single-timepoint TIFF stacks), not at the raw ND2:

```python
from pathlib import Path
from bfs2.api import run_segmentation
from bfs2.types.requests import SegmentationRequest

result = run_segmentation(
    SegmentationRequest(
        input_path=Path("/data/bfs_sample/tiffs"),
        output_dir=Path("/tmp/bfs_sample_api"),
        channel="nuclei",
        nuclei_method="2d_stitched",  # the default; "3d_flows" for 3-D flow segmentation
        use_gpu=True,
    )
)
print(result.success, result.manifest_path)
```

Service:

```bash
uvicorn bfs2.service.app:app --port 8000 &
curl -s -X POST http://localhost:8000/api/v1/pipeline \
  -H 'Content-Type: application/json' \
  -d '{"input_path": "/data/bfs_sample/sample.nd2",
       "output_dir": "/tmp/bfs_sample_service",
       "channels": ["nuclei"],
       "run_tracking": false,
       "use_gpu": true}'
```

---

## Next steps

- See the typed request/result definitions in `bfs2/types/requests.py` and `bfs2/types/results.py`.
- For interactive use, see [GUI to Headless Batch](gui-to-batch.md).
- For deployment, see [Deployment](../DEPLOY.md).
