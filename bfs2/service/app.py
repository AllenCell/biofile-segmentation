"""
FastAPI Application for BFS2.

Provides REST API endpoints for all BFS2 pipeline operations.
Uses background tasks for long-running operations.

Usage:
    uvicorn bfs2.service.app:app --host 0.0.0.0 --port 8000

Endpoints:
    POST /api/v1/segment - Start segmentation job
    POST /api/v1/track - Start tracking job
    POST /api/v1/features - Start feature extraction job
    POST /api/v1/pipeline - Run full pipeline

    GET /api/v1/jobs/{job_id} - Get job status
    GET /api/v1/jobs/{job_id}/result - Get job result

    GET /api/v1/runs - List analysis runs
    GET /api/v1/runs/{run_id}/features - Query features
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

# Check for FastAPI
try:
    from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False

__all__ = ["app", "create_app"]


# Job status tracking
class JobStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobInfo(BaseModel):
    """Information about a running or completed job."""

    job_id: str
    job_type: str
    status: JobStatus
    progress: float = 0.0
    message: str = ""
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    result: dict[str, Any] | None = None
    error: str | None = None


# Request models (Pydantic versions of our dataclasses)
class SegmentationRequestModel(BaseModel):
    """API request for segmentation."""

    input_path: str
    output_dir: str | None = None
    channel: str = ""
    model_type: str = "cpsam"
    diameter: float | None = None
    flow_threshold: float = 0.0
    cellprob_threshold: float = 0.0
    min_size: int = 100
    use_gpu: bool = True
    gpu_device: int = 0
    gpu_devices: list[int] | None = None
    gpu_slots_per_device: int = 1
    gpu_auto_tune: bool = True
    use_3d: bool = True


class TrackingRequestModel(BaseModel):
    """API request for tracking."""

    masks_dir: str
    output_dir: str | None = None
    channel: str = ""
    search_radius: float = 50.0
    gap_frames: int = 2
    min_track_length: int = 3
    use_gpu: bool = True
    gpu_device: int = 0
    gpu_devices: list[int] | None = None
    gpu_slots_per_device: int = 1
    gpu_auto_tune: bool = True
    # Mitosis / continuation-merge / min-volume tuning (parity with CSV-driven
    # CLI/GUI runs). Defaults mirror TrackingRequest so unset == default tracking.
    mitosis_cost_threshold: float = 0.7
    daughter_max_distance_factor: float = 2.0
    daughter_volume_ratio_max: float = 3.0
    mitosis_volume_percentile: float = 25.0
    min_track_length_for_mitosis: int = 3
    mitosis_phenotype_validation: bool = False
    merge_continuations: bool = False
    continuation_max_gap: int = 2
    continuation_ratio_lo: float = 0.7
    continuation_ratio_hi: float = 1.4
    continuation_max_dist_um: float = 15.0
    min_volume_um3: float = 0.0


class FeatureRequestModel(BaseModel):
    """API request for feature extraction."""

    masks_dir: str
    raw_dir: str
    output_dir: str | None = None
    channels: list[str] = Field(default_factory=list)
    measurements: list[str] = Field(default_factory=lambda: ["intensity", "shape", "texture"])
    use_gpu: bool = True
    gpu_device: int = 0
    gpu_devices: list[int] | None = None
    gpu_slots_per_device: int = 1
    gpu_auto_tune: bool = True
    output_format: str = "parquet"


class PipelineRequestModel(BaseModel):
    """API request for full pipeline."""

    input_path: str
    output_dir: str | None = None
    channels: list[str] = Field(default_factory=list)
    segmentation_channel: str = ""
    run_preprocessing: bool = True
    run_segmentation: bool = True
    run_tracking: bool = True
    run_features: bool = True
    use_gpu: bool = True


class PreprocessRequestModel(BaseModel):
    """API request for preprocessing.

    Carries the processing_parameters.csv key→value map in ``params``; the job
    handler builds the PreprocessRequest via the same single-source adapter the
    CLI and GUI use, so an API run is reproducible against them.
    """

    input_path: str
    output_dir: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    scenes: list[int] | None = None
    use_gpu: bool = True


class ClassificationRequestModel(BaseModel):
    """API request for classification (params = processing_parameters.csv map)."""

    features_path: str
    output_dir: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    model_path: str | None = None
    annotations_path: str | None = None


class FeatureQueryModel(BaseModel):
    """API request for feature query."""

    sql: str | None = None
    where: str | None = None
    columns: list[str] | None = None
    order_by: str | None = None
    limit: int = 1000


class TagRunModel(BaseModel):
    """Tag(s) to apply or remove from a registered run."""

    tags: list[str]
    replace: bool = False


class RegisterRunModel(BaseModel):
    """Register a feature directory with the global catalog."""

    run_id: str
    features_path: str
    tags: list[str] | None = None
    force: bool = False
    metadata: dict[str, Any] | None = None


class ExportTrainingSetModel(BaseModel):
    """Export pooled features to a single file."""

    output_path: str
    run_ids: list[str] | None = None
    tag: str | None = None
    columns: list[str] | None = None
    union_mode: str = "by_name"
    format: str = "parquet"
    drop_na: bool = False


# In-memory job storage (replace with Redis/DB for production)
_jobs: dict[str, JobInfo] = {}


def _get_job(job_id: str) -> JobInfo:
    """Get job or raise 404."""
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return _jobs[job_id]


def _create_job(job_type: str) -> JobInfo:
    """Create a new job."""
    job_id = str(uuid.uuid4())
    job = JobInfo(
        job_id=job_id,
        job_type=job_type,
        status=JobStatus.PENDING,
        created_at=datetime.now(),
    )
    _jobs[job_id] = job
    return job


async def _run_segmentation_job(job_id: str, request: SegmentationRequestModel):
    """Run segmentation in background."""
    job = _jobs[job_id]
    job.status = JobStatus.RUNNING
    job.started_at = datetime.now()

    try:
        # Import here to avoid circular imports
        from bfs2.api import run_segmentation
        from bfs2.types import SegmentationRequest

        # Convert to our request type
        seg_request = SegmentationRequest(
            input_path=Path(request.input_path),
            output_dir=Path(request.output_dir) if request.output_dir else None,
            channel=request.channel,
            model_type=request.model_type,
            diameter=request.diameter,
            flow_threshold=request.flow_threshold,
            cellprob_threshold=request.cellprob_threshold,
            min_size=request.min_size,
            use_gpu=request.use_gpu,
            gpu_device=request.gpu_device,
            gpu_devices=request.gpu_devices,
            gpu_slots_per_device=request.gpu_slots_per_device,
            gpu_auto_tune=request.gpu_auto_tune,
            use_3d=request.use_3d,
        )

        # Progress callback
        def on_progress(stage: str, current: int, total: int, message: str = ""):
            if total > 0:
                job.progress = current / total
                job.message = f"{stage}: {message}"

        # Run in thread pool
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, lambda: run_segmentation(seg_request, progress_callback=on_progress))

        job.status = JobStatus.COMPLETED
        job.completed_at = datetime.now()
        job.progress = 1.0
        job.result = result.to_dict()

    except Exception as e:
        job.status = JobStatus.FAILED
        job.completed_at = datetime.now()
        job.error = str(e)


async def _run_tracking_job(job_id: str, request: TrackingRequestModel):
    """Run tracking in background."""
    job = _jobs[job_id]
    job.status = JobStatus.RUNNING
    job.started_at = datetime.now()

    try:
        from bfs2.api import run_tracking
        from bfs2.types import TrackingRequest

        track_request = TrackingRequest(
            masks_dir=Path(request.masks_dir),
            output_dir=Path(request.output_dir) if request.output_dir else None,
            channel=request.channel,
            search_radius=request.search_radius,
            gap_frames=request.gap_frames,
            min_track_length=request.min_track_length,
            use_gpu=request.use_gpu,
            gpu_device=request.gpu_device,
            gpu_devices=request.gpu_devices,
            gpu_slots_per_device=request.gpu_slots_per_device,
            gpu_auto_tune=request.gpu_auto_tune,
            # Mitosis / continuation-merge / min-volume — same fields the CSV
            # mapper produces, so an API caller can match CLI/GUI results.
            mitosis_cost_threshold=request.mitosis_cost_threshold,
            daughter_max_distance_factor=request.daughter_max_distance_factor,
            daughter_volume_ratio_max=request.daughter_volume_ratio_max,
            mitosis_volume_percentile=request.mitosis_volume_percentile,
            min_track_length_for_mitosis=request.min_track_length_for_mitosis,
            mitosis_phenotype_validation=request.mitosis_phenotype_validation,
            merge_continuations=request.merge_continuations,
            continuation_max_gap=request.continuation_max_gap,
            continuation_ratio_lo=request.continuation_ratio_lo,
            continuation_ratio_hi=request.continuation_ratio_hi,
            continuation_max_dist_um=request.continuation_max_dist_um,
            min_volume_um3=request.min_volume_um3,
        )

        def on_progress(stage: str, current: int, total: int, message: str = ""):
            if total > 0:
                job.progress = current / total
                job.message = f"{stage}: {message}"

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, lambda: run_tracking(track_request, progress_callback=on_progress))

        job.status = JobStatus.COMPLETED
        job.completed_at = datetime.now()
        job.progress = 1.0
        job.result = result.to_dict()

    except Exception as e:
        job.status = JobStatus.FAILED
        job.completed_at = datetime.now()
        job.error = str(e)


async def _run_features_job(job_id: str, request: FeatureRequestModel):
    """Run feature extraction in background."""
    job = _jobs[job_id]
    job.status = JobStatus.RUNNING
    job.started_at = datetime.now()

    try:
        from bfs2.api import run_features
        from bfs2.types import FeatureRequest

        feat_request = FeatureRequest(
            masks_dir=Path(request.masks_dir),
            raw_dir=Path(request.raw_dir),
            output_dir=Path(request.output_dir) if request.output_dir else None,
            channels=request.channels,
            measurements=request.measurements,
            use_gpu=request.use_gpu,
            gpu_device=request.gpu_device,
            gpu_devices=request.gpu_devices,
            gpu_slots_per_device=request.gpu_slots_per_device,
            gpu_auto_tune=request.gpu_auto_tune,
            output_format=request.output_format,
        )

        def on_progress(stage: str, current: int, total: int, message: str = ""):
            if total > 0:
                job.progress = current / total
                job.message = f"{stage}: {message}"

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, lambda: run_features(feat_request, progress_callback=on_progress))

        job.status = JobStatus.COMPLETED
        job.completed_at = datetime.now()
        job.progress = 1.0
        job.result = result.to_dict()

    except Exception as e:
        job.status = JobStatus.FAILED
        job.completed_at = datetime.now()
        job.error = str(e)


async def _run_pipeline_job(job_id: str, request: PipelineRequestModel):
    """Run full pipeline in background."""
    job = _jobs[job_id]
    job.status = JobStatus.RUNNING
    job.started_at = datetime.now()

    try:
        from bfs2.api import run_pipeline
        from bfs2.types import PipelineRequest

        pipe_request = PipelineRequest(
            input_path=Path(request.input_path),
            output_dir=Path(request.output_dir) if request.output_dir else None,
            channels=request.channels,
            segmentation_channel=request.segmentation_channel,
            run_preprocessing=request.run_preprocessing,
            run_segmentation=request.run_segmentation,
            run_tracking=request.run_tracking,
            run_features=request.run_features,
            use_gpu=request.use_gpu,
        )

        def on_progress(stage: str, current: int, total: int, message: str = ""):
            if total > 0:
                # Scale progress across stages
                stage_weights = {
                    "preprocessing": 0.1,
                    "segmentation": 0.5,
                    "tracking": 0.2,
                    "features": 0.2,
                }
                base = sum(w for s, w in stage_weights.items() if stage_weights.get(stage, 0) > w)
                weight = stage_weights.get(stage, 0.1)
                job.progress = base + (current / total) * weight
                job.message = f"{stage}: {message}"

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, lambda: run_pipeline(pipe_request, progress_callback=on_progress))

        job.status = JobStatus.COMPLETED
        job.completed_at = datetime.now()
        job.progress = 1.0
        job.result = result.to_dict()

    except Exception as e:
        job.status = JobStatus.FAILED
        job.completed_at = datetime.now()
        job.error = str(e)


async def _run_preprocessing_job(job_id: str, request: PreprocessRequestModel):
    """Run preprocessing in background via the single-source CSV adapter."""
    job = _jobs[job_id]
    job.status = JobStatus.RUNNING
    job.started_at = datetime.now()

    try:
        from bfs2.adapters import params_to_preprocess_request
        from bfs2.api import run_preprocessing

        out = Path(request.output_dir).resolve() if request.output_dir else Path(request.input_path).resolve().parent
        pre_request = params_to_preprocess_request(
            request.params,
            Path(request.input_path),
            out,
            project_root=out,
            scenes=request.scenes,
            use_gpu_flag=request.use_gpu,
        )

        def on_progress(stage: str, current: int, total: int, message: str = ""):
            if total > 0:
                job.progress = current / total
                job.message = f"{stage}: {message}"

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, lambda: run_preprocessing(pre_request, progress_callback=on_progress))

        job.status = JobStatus.COMPLETED
        job.completed_at = datetime.now()
        job.progress = 1.0
        job.result = result.to_dict()

    except Exception as e:
        job.status = JobStatus.FAILED
        job.completed_at = datetime.now()
        job.error = str(e)


async def _run_classification_job(job_id: str, request: ClassificationRequestModel):
    """Run classification in background via the single-source CSV adapter."""
    job = _jobs[job_id]
    job.status = JobStatus.RUNNING
    job.started_at = datetime.now()

    try:
        from bfs2.adapters import params_to_classification_request
        from bfs2.api import run_classification

        out = Path(request.output_dir).resolve() if request.output_dir else Path(request.features_path).resolve().parent
        cls_request = params_to_classification_request(
            request.params,
            Path(request.features_path),
            out,
            model_path=Path(request.model_path) if request.model_path else None,
            annotations_path=Path(request.annotations_path) if request.annotations_path else None,
        )

        def on_progress(stage: str, current: int, total: int, message: str = ""):
            if total > 0:
                job.progress = current / total
                job.message = f"{stage}: {message}"

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None, lambda: run_classification(cls_request, progress_callback=on_progress)
        )

        job.status = JobStatus.COMPLETED
        job.completed_at = datetime.now()
        job.progress = 1.0
        job.result = result.to_dict()

    except Exception as e:
        job.status = JobStatus.FAILED
        job.completed_at = datetime.now()
        job.error = str(e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    yield
    # Shutdown - cleanup jobs
    _jobs.clear()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    if not HAS_FASTAPI:
        raise ImportError("FastAPI required for service. Install with: pip install bfs2[fastapi]")

    from bfs2.utils.console_guard import install_console_guards

    install_console_guards()

    app = FastAPI(
        title="BFS2 API",
        description="REST API for BFS2 3D Nuclei Analysis Pipeline",
        version="2.0.0",
        lifespan=lifespan,
    )

    # CORS for development
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Health check
    @app.get("/health")
    async def health():
        """Health check endpoint."""
        return {"status": "healthy", "version": "2.0.0"}

    # Job endpoints
    @app.get("/api/v1/jobs", response_model=list[JobInfo])
    async def list_jobs(
        status: JobStatus | None = None,
        job_type: str | None = None,
    ):
        """List all jobs."""
        jobs = list(_jobs.values())
        if status:
            jobs = [j for j in jobs if j.status == status]
        if job_type:
            jobs = [j for j in jobs if j.job_type == job_type]
        return jobs

    @app.get("/api/v1/jobs/{job_id}", response_model=JobInfo)
    async def get_job(job_id: str):
        """Get job status."""
        return _get_job(job_id)

    @app.delete("/api/v1/jobs/{job_id}")
    async def cancel_job(job_id: str):
        """Cancel a job."""
        job = _get_job(job_id)
        if job.status in (JobStatus.PENDING, JobStatus.RUNNING):
            job.status = JobStatus.CANCELLED
            job.completed_at = datetime.now()
        return {"status": "cancelled", "job_id": job_id}

    # Pipeline endpoints
    @app.post("/api/v1/segment", response_model=JobInfo)
    async def start_segmentation(
        request: SegmentationRequestModel,
        background_tasks: BackgroundTasks,
    ):
        """Start a segmentation job."""
        job = _create_job("segmentation")
        background_tasks.add_task(_run_segmentation_job, job.job_id, request)
        return job

    @app.post("/api/v1/track", response_model=JobInfo)
    async def start_tracking(
        request: TrackingRequestModel,
        background_tasks: BackgroundTasks,
    ):
        """Start a tracking job."""
        job = _create_job("tracking")
        background_tasks.add_task(_run_tracking_job, job.job_id, request)
        return job

    @app.post("/api/v1/preprocess", response_model=JobInfo)
    async def start_preprocess(
        request: PreprocessRequestModel,
        background_tasks: BackgroundTasks,
    ):
        """Start a preprocessing job."""
        job = _create_job("preprocess")
        background_tasks.add_task(_run_preprocessing_job, job.job_id, request)
        return job

    @app.post("/api/v1/features", response_model=JobInfo)
    async def start_features(
        request: FeatureRequestModel,
        background_tasks: BackgroundTasks,
    ):
        """Start a feature extraction job."""
        job = _create_job("features")
        background_tasks.add_task(_run_features_job, job.job_id, request)
        return job

    @app.post("/api/v1/classify", response_model=JobInfo)
    async def start_classify(
        request: ClassificationRequestModel,
        background_tasks: BackgroundTasks,
    ):
        """Start a classification job."""
        job = _create_job("classification")
        background_tasks.add_task(_run_classification_job, job.job_id, request)
        return job

    @app.post("/api/v1/pipeline", response_model=JobInfo)
    async def start_pipeline(
        request: PipelineRequestModel,
        background_tasks: BackgroundTasks,
    ):
        """Start a full pipeline job."""
        job = _create_job("pipeline")
        background_tasks.add_task(_run_pipeline_job, job.job_id, request)
        return job

    # Analytics endpoints
    @app.get("/api/v1/runs")
    async def list_runs(
        project_dir: str = Query(..., description="Project directory"),
    ):
        """List all analysis runs in a project."""
        try:
            from bfs2.analytics import FeatureCatalog

            catalog = FeatureCatalog(project_dir)
            return catalog.get_summary()
        except ImportError:
            raise HTTPException(
                status_code=501, detail="DuckDB not installed. Install with: pip install duckdb"
            ) from None

    @app.get("/api/v1/runs/{run_id}/features")
    async def query_features(
        run_id: str,
        project_dir: str = Query(..., description="Project directory"),
        where: str | None = None,
        columns: str | None = None,
        order_by: str | None = None,
        limit: int = 1000,
    ):
        """Query features for a specific run."""
        try:
            from bfs2.analytics import FeatureCatalog, FeatureQuery

            catalog = FeatureCatalog(project_dir)
            query = FeatureQuery(catalog)

            cols = columns.split(",") if columns else None
            result = query.filter_features(
                run_id=run_id,
                where=where,
                columns=cols,
                order_by=order_by,
                limit=limit,
            )

            df = result.to_dataframe()
            return {
                "columns": list(df.columns),
                "data": df.to_dict(orient="records"),
                "row_count": len(df),
            }

        except ImportError:
            raise HTTPException(
                status_code=501, detail="DuckDB not installed. Install with: pip install duckdb"
            ) from None
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e)) from None

    @app.get("/api/v1/runs/{run_id}/summary")
    async def run_summary(
        run_id: str,
        project_dir: str = Query(..., description="Project directory"),
    ):
        """Get summary statistics for a run."""
        try:
            from bfs2.analytics import FeatureCatalog, FeatureQuery

            catalog = FeatureCatalog(project_dir)
            query = FeatureQuery(catalog)

            return query.summary_statistics(run_id)

        except ImportError:
            raise HTTPException(
                status_code=501, detail="DuckDB not installed. Install with: pip install duckdb"
            ) from None
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e)) from None

    # ------------------------------------------------------------------
    # Global catalog endpoints (cross-project)
    # ------------------------------------------------------------------

    def _open_global(catalog_dir: str | None):
        try:
            from bfs2.analytics.catalog import HAS_DUCKDB, FeatureCatalog
        except ImportError:
            raise HTTPException(
                status_code=501, detail="DuckDB not installed. Install with: pip install duckdb"
            ) from None
        if not HAS_DUCKDB:
            raise HTTPException(status_code=501, detail="DuckDB not installed. Install with: pip install duckdb")
        return FeatureCatalog.from_global(catalog_dir or None)

    @app.get("/api/v1/catalog/runs")
    async def catalog_list_runs(
        tag: str | None = None,
        catalog_dir: str | None = Query(None),
    ):
        """List runs in the global catalog, optionally filtered by tag."""
        catalog = _open_global(catalog_dir)
        return {"runs": [r.to_dict() for r in catalog.list_runs(tag=tag)]}

    @app.get("/api/v1/catalog/runs/{run_id}")
    async def catalog_get_run(run_id: str, catalog_dir: str | None = Query(None)):
        """Return metadata + summary statistics for one run."""
        catalog = _open_global(catalog_dir)
        info = catalog.get_run(run_id)
        if info is None:
            raise HTTPException(status_code=404, detail=f"run_id not found: {run_id}")
        from bfs2.analytics.query import FeatureQuery

        summary: dict[str, Any] = {}
        try:
            summary = FeatureQuery(catalog).summary_statistics(run_id)
        except Exception:
            pass
        return {"info": info.to_dict(), "summary": summary}

    @app.post("/api/v1/catalog/runs")
    async def catalog_register_run(body: RegisterRunModel, catalog_dir: str | None = Query(None)):
        """Register a feature directory with the global catalog."""
        catalog = _open_global(catalog_dir)
        try:
            info = catalog.register_run(
                run_id=body.run_id,
                features_path=body.features_path,
                metadata=body.metadata,
                tags=body.tags,
                force=body.force,
            )
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e)) from None
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
        return info.to_dict()

    @app.post("/api/v1/catalog/runs/{run_id}/tags")
    async def catalog_tag_run(run_id: str, body: TagRunModel, catalog_dir: str | None = Query(None)):
        """Apply tags to a registered run (union by default; replace if requested)."""
        catalog = _open_global(catalog_dir)
        try:
            info = catalog.tag_run(run_id, body.tags, replace=body.replace)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e)) from None
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
        return info.to_dict()

    @app.delete("/api/v1/catalog/runs/{run_id}/tags")
    async def catalog_untag_run(run_id: str, body: TagRunModel, catalog_dir: str | None = Query(None)):
        """Remove tags from a registered run."""
        catalog = _open_global(catalog_dir)
        try:
            info = catalog.untag_run(run_id, body.tags)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e)) from None
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
        return info.to_dict()

    @app.get("/api/v1/catalog/tags")
    async def catalog_list_tags(catalog_dir: str | None = Query(None)):
        """List all tags and their associated run_ids."""
        catalog = _open_global(catalog_dir)
        return catalog.list_tags()

    @app.post("/api/v1/catalog/training-sets/export")
    async def catalog_export_training_set(body: ExportTrainingSetModel, catalog_dir: str | None = Query(None)):
        """Materialize a pooled training set to a single Parquet/CSV file."""
        catalog = _open_global(catalog_dir)
        # Path-traversal guard: only allow writing under the catalog directory
        out = Path(body.output_path).expanduser().resolve()
        catalog_root = catalog.project_dir.resolve()
        try:
            out.relative_to(catalog_root)
        except ValueError:
            raise HTTPException(
                status_code=403,
                detail=f"output_path must be inside the catalog directory: {catalog_root}",
            ) from None

        from bfs2.analytics.query import FeatureQuery

        try:
            result = FeatureQuery(catalog).export_training_set(
                output_path=out,
                run_ids=body.run_ids,
                tag=body.tag,
                columns=body.columns,
                union_mode=body.union_mode,  # type: ignore[arg-type]
                format=body.format,  # type: ignore[arg-type]
                drop_na=body.drop_na,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
        return result.to_dict()

    return app


# Create default app instance
if HAS_FASTAPI:
    app = create_app()
else:
    app = None
