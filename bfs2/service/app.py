"""
FastAPI Application for BFS2.

Provides REST API endpoints for all BFS2 pipeline operations.
Uses background tasks for long-running operations.

Usage:
    bfs service --host 127.0.0.1 --port 8000
    uvicorn bfs2.service.app:app --host 127.0.0.1 --port 8000

Without ``BFS_API_KEY`` set the service answers loopback clients only: a direct
``uvicorn bfs2.service.app:app`` launch never runs ``require_api_key_for_host``,
so the bind address cannot be trusted and the peer address is checked per
request instead. To serve other hosts, set ``BFS_API_KEY`` and send it in the
``X-API-Key`` header.

Endpoints:
    POST /api/v1/segment - Start segmentation job
    POST /api/v1/track - Start tracking job
    POST /api/v1/features - Start feature extraction job
    POST /api/v1/pipeline - Run full pipeline
    POST /api/v1/qc-report - Batch-effect QC report over one or more projects

    GET /api/v1/jobs/{job_id} - Get job status
    GET /api/v1/jobs/{job_id}/result - Get job result

    GET /api/v1/runs - List analysis runs
    GET /api/v1/runs/{run_id}/features - Query features
"""

from __future__ import annotations

import asyncio
import ipaddress
import os
import secrets
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Self

import bfs2
from bfs2.types.requests import TileGrid

# Check for FastAPI
try:
    from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field, model_validator

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False

__all__ = [
    "API_KEY_ENV",
    "app",
    "confine_path",
    "create_app",
    "is_loopback_host",
    "require_api_key_for_host",
    "service_root",
    "validate_params_paths",
    "validate_request_paths",
    "verify_api_key",
]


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
    # Same default as the CLI and GUI (seg_nuclei_method=3d_flows).
    nuclei_method: Literal["2d_stitched", "3d_flows"] = "3d_flows"
    use_3d: bool | None = Field(
        default=None,
        description=(
            "Deprecated: use nuclei_method. true selects 3d_flows, false selects 2d_stitched; "
            "sending both fields with values that disagree is rejected with 422."
        ),
    )
    tile_grid: TileGrid = "anchored"  # seg_tile_grid: Cellpose tile placement for 3-D flows
    tile_grid_halo: bool = False  # seg_tile_grid_halo: anchored over the ROI + halo with real context

    @model_validator(mode="after")
    def _resolve_method(self) -> Self:
        if self.use_3d is None:
            return self
        from_use_3d: Literal["2d_stitched", "3d_flows"] = "3d_flows" if self.use_3d else "2d_stitched"
        if "nuclei_method" in self.model_fields_set and self.nuclei_method != from_use_3d:
            raise ValueError(
                f"use_3d={str(self.use_3d).lower()} selects {from_use_3d!r} but nuclei_method={self.nuclei_method!r}. "
                "Send only nuclei_method; use_3d is deprecated."
            )
        self.nuclei_method = from_use_3d
        return self


class TrackingRequestModel(BaseModel):
    """API request for tracking."""

    masks_dir: str
    output_dir: str | None = None
    channel: str = ""
    # Same defaults as TrackingRequest (and so the registry): "auto" estimates the radius
    # from the masks, and no track is dropped for being short. Any text other than "auto"
    # is rejected at submit instead of failing inside the job.
    search_radius: float | Literal["auto"] = "auto"
    # TrackingRequest validates it; overlap is the only matcher (hungarian/hybrid are older names for it).
    tracking_method: Literal["overlap", "hungarian", "hybrid"] = "overlap"
    gap_frames: int = 2
    min_track_length: int = 1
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
    compact_ids: bool = False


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
    nuclei_method: Literal["2d_stitched", "3d_flows"] = "3d_flows"  # as SegmentationRequestModel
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


class DenoiseProfileRequestModel(BaseModel):
    """API request for the cross-project denoise profile; unset fields come from the project's CSV."""

    project_root: str
    scope: str | None = None
    project_roots: list[str] | None = None
    scenes: str | None = None
    timepoints: str | None = None
    reference: str | None = None
    anchor: str | None = None
    anchor_pct: float | None = None
    write_csv: bool = True


class ClassificationRequestModel(BaseModel):
    """API request for classification (params = processing_parameters.csv map)."""

    features_path: str
    output_dir: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    model_path: str | None = None
    annotations_path: str | None = None


# --- profiling (W6)
class ProfilingRequestModel(BaseModel):
    """API request for profiling (params = the project's prof_* rows; output_dir = the project root)."""

    output_dir: str
    params: dict[str, Any] = Field(default_factory=dict)


class QCReportRequestModel(BaseModel):
    """API request for a batch-effect QC report (params = the qc_* rows; output_dir default <first root>/qc_reports)."""

    project_roots: list[str]
    output_dir: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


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

# Jobs whose cancellation has been requested. A cancelled job must not have its
# status overwritten when the worker eventually finishes.
_cancelled_jobs: set[str] = set()

# Per-job project root, so cancelling one job raises the stop flag only for that
# job's project rather than the shared default that every worker polls.
_job_roots: dict[str, Path] = {}

# --------------------------------------------------------------------------
# Authentication and path confinement
#
# The service is a local scientific tool by default, so binding to loopback
# needs no credential and every existing workflow keeps working. Exposing it on
# any other interface is opt-in and requires an API key, because until now every
# route was reachable unauthenticated and accepted arbitrary filesystem paths.
# --------------------------------------------------------------------------

API_KEY_ENV = "BFS_API_KEY"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def is_loopback_host(host: str) -> bool:
    """Return True when ``host`` names this machine only.

    Used for both the bind address and the peer address of an incoming request,
    so it must recognise every loopback spelling an ASGI server can report:
    ``127.0.0.1``, any other 127.0.0.0/8 address, ``::1``, and the IPv4-mapped
    ``::ffff:127.0.0.1`` a dual-stack socket produces.
    """
    candidate = host.strip().lower()
    if candidate in _LOOPBACK_HOSTS:
        return True
    try:
        address = ipaddress.ip_address(candidate)
    except ValueError:
        return False
    if address.is_loopback:
        return True
    mapped = getattr(address, "ipv4_mapped", None)
    return mapped is not None and mapped.is_loopback


def require_api_key_for_host(host: str) -> None:
    """Refuse to start on a non-loopback interface without an API key.

    Failing at startup is deliberate: silently serving an unauthenticated API on
    0.0.0.0 is exactly the condition being fixed.

    Raises
    ------
    ValueError
        If ``host`` is not loopback and ``BFS_API_KEY`` is unset or blank.
    """
    if is_loopback_host(host):
        return
    if not os.environ.get(API_KEY_ENV, "").strip():
        raise ValueError(
            f"Refusing to bind {host} without authentication. Set {API_KEY_ENV} to a "
            f"secret value to expose the API, or bind 127.0.0.1 for local-only use."
        )


# Paths that stay reachable without a credential: liveness probes and the
# self-documentation FastAPI serves. Everything else is covered by default, so a
# route added later is protected without anyone remembering to annotate it.
_UNAUTHENTICATED_PATHS = frozenset({"/health", "/docs", "/redoc", "/openapi.json"})


def _peer_host(request: Request) -> str:
    """Address the request arrived from, or "" when the server did not report one."""
    client = getattr(request, "client", None)
    return (getattr(client, "host", "") or "").strip()


async def verify_api_key(request: Request, x_api_key: str = Header(default="")) -> None:
    """Authenticate a request: an API key when one is configured, else loopback only.

    ``require_api_key_for_host`` only guards ``bfs service``. The documented
    ``uvicorn bfs2.service.app:app`` launch imports the module-level ``app``
    directly and never reaches it, so with no ``BFS_API_KEY`` set every route was
    reachable from the network. The bind address is therefore not trustworthy
    here; the peer address is checked instead, which holds for every launch path.

    Raises
    ------
    HTTPException
        401 when a key is configured and the header is missing or wrong, or when
        no key is configured and the request came from another host.
    """
    if request.url.path in _UNAUTHENTICATED_PATHS:
        return
    configured = os.environ.get(API_KEY_ENV, "").strip()
    if not configured:
        peer = _peer_host(request)
        if not is_loopback_host(peer):
            raise HTTPException(
                status_code=401,
                detail=(
                    f"This service runs unauthenticated and serves local clients only; "
                    f"the request came from {peer or 'an unknown address'}. Set "
                    f"{API_KEY_ENV} on the server and send it in the 'X-API-Key' header "
                    f"to use the API from another host."
                ),
            )
        return
    # Compare as bytes: compare_digest raises TypeError on a non-ASCII str, which
    # would surface as 500 instead of a clean 401.
    if not secrets.compare_digest(x_api_key.encode("utf-8", "surrogatepass"), configured.encode("utf-8")):
        raise HTTPException(
            status_code=401,
            detail=f"Missing or invalid {API_KEY_ENV} credential ('X-API-Key' header).",
        )


# Schemes the readers fetch directly. A URL is not a filesystem path: resolving
# one turns "s3://bucket/x.nd2" into "/cwd/s3:/bucket/x.nd2" and the reader can
# never see it. This repo already fixed that once for the CLI (see "preserve
# cloud URLs in batch preprocess input"); confinement must not reintroduce it.
_URL_SCHEMES = ("http://", "https://", "s3://", "gs://", "az://", "abfs://", "adl://")


def is_remote_url(value: str | Path) -> bool:
    """Return True when ``value`` names a remote object rather than a local path."""
    return str(value).startswith(_URL_SCHEMES)


def confine_path(candidate: str | Path, root: str | Path, field: str) -> Path:
    """Resolve ``candidate`` and require it to sit inside ``root``.

    Mirrors the guard already used by the training-set export endpoint, so all
    client-supplied paths are confined the same way.

    Raises
    ------
    HTTPException
        403 when the resolved path escapes ``root``.
    """
    if is_remote_url(candidate):
        raise HTTPException(
            status_code=400,
            detail=f"{field} is a remote URL; it cannot be confined to a local root.",
        )
    resolved = Path(candidate).expanduser().resolve()
    root_resolved = Path(root).expanduser().resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError:
        raise HTTPException(
            status_code=403,
            detail=f"{field} must be inside the service root: {root_resolved}",
        ) from None
    return resolved


def service_root() -> Path:
    """Directory that client-supplied paths must stay within.

    Defaults to the working directory the service was started in, which is the
    project directory in every documented launch path.
    """
    return Path(os.environ.get("BFS_SERVICE_ROOT", Path.cwd())).expanduser().resolve()


# Fields on the request models that carry a client-supplied filesystem path.
# Fields the service WRITES to. These are always local and always confined,
# even when the corresponding input is a remote URL.
_WRITABLE_PATH_FIELDS = ("output_dir",)

_PATH_FIELDS = (
    "input_path",
    "output_dir",
    "masks_dir",
    "raw_dir",
    "features_path",
    "model_path",
    "annotations_path",
)


def validate_request_paths(request: BaseModel) -> None:
    """Confine every path field on ``request`` before a job is created.

    Confining inside the background task is too late: the endpoint has already
    returned 200 with a job id, so the client never sees the 403 and only finds
    out by polling. Raising here makes the rejection synchronous.
    """
    for field in _PATH_FIELDS:
        value = getattr(request, field, None)
        if not value:
            continue
        # A remote input is fetched by the readers, not opened from disk, so it
        # is out of scope for local confinement. Outputs are always written
        # locally and are always confined.
        if field in _WRITABLE_PATH_FIELDS or not is_remote_url(value):
            confine_path(value, service_root(), field)


# Keys inside ``params`` that the CSV adapters turn into filesystem paths. They
# reach the same file readers as a top-level field, so they need the same
# confinement; each entry rebuilds the path exactly as the adapter does, because
# an absolute value overrides the anchor directory ("out / '/etc/passwd'" is
# "/etc/passwd") and a "../" value walks out of it.
_PARAM_PATH_BUILDERS: dict[str, Any] = {
    # params_to_preprocess_request: black_reference_path=Path(br_path)
    "br_path": lambda raw, out: Path(raw),
    # params_to_preprocess_request: relative values anchored on the output dir
    "label_free_model_dir": lambda raw, out: Path(raw) if Path(raw).is_absolute() else out / raw,
    # params_to_classification_request: output_dir / "models" | "annotations"
    "cls_model_file": lambda raw, out: out / "models" / raw,
    "cls_annotations_file": lambda raw, out: out / "annotations" / raw,
    # params_to_profiling_request: relative values anchored on the project root (W6)
    "prof_feature_table": lambda raw, out: Path(raw) if Path(raw).is_absolute() else out / raw,
}


def validate_params_paths(params: dict[str, Any], output_dir: Path) -> None:
    """Confine the path-valued entries of a ``params`` map.

    ``validate_request_paths`` only sees the declared model fields, so a path
    smuggled through ``params`` reached the readers unconfined.
    """
    root = service_root()
    for key, build in _PARAM_PATH_BUILDERS.items():
        raw = str(params.get(key) or "").strip()
        if not raw:
            continue
        confine_path(build(raw, Path(output_dir)), root, f"params['{key}']")


def _effective_output_dir(request: BaseModel) -> Path:
    """Directory the job handler will write to, derived the way the handler does.

    Also the job's cancellation scope: a job with no ``output_dir`` used to fall
    back to the shared default stop flag, which every worker polls, so cancelling
    one job stopped unrelated ones and releasing it cleared their cancellation.
    """
    output_dir = getattr(request, "output_dir", None)
    if output_dir:
        return Path(output_dir).expanduser().resolve()
    for field in ("input_path", "features_path"):
        value = getattr(request, field, None)
        if value and not is_remote_url(value):
            return Path(value).expanduser().resolve().parent
    for field in ("masks_dir", "raw_dir"):
        value = getattr(request, field, None)
        if value:
            return Path(value).expanduser().resolve()
    # A remote input with no output_dir has nothing local to anchor on.
    return service_root() / "pipeline_output"


def _get_job(job_id: str) -> JobInfo:
    """Get job or raise 404."""
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return _jobs[job_id]


def _release_cancelled(job_id: str) -> None:
    """Clear a cancelled job's stop flag once its worker has unwound.

    Leaving the flag raised would make the next job stop immediately, and
    leaving the id in the set would grow it for the process lifetime.
    """
    root = _job_roots.pop(job_id, None)
    _cancelled_jobs.discard(job_id)
    try:
        from bfs2.utils.stop_flag import clear_stop

        clear_stop(root)
    except Exception:
        pass


def _create_job(job_type: str, project_root: str | Path) -> JobInfo:
    """Create a new job, recording its project root for scoped cancellation.

    ``project_root`` is required: a job without one cancelled through the shared
    default stop flag, which is not scoped to any job.
    """
    job_id = str(uuid.uuid4())
    _job_roots[job_id] = Path(project_root).expanduser().resolve()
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
            input_path=Path(request.input_path).expanduser().resolve(),
            output_dir=Path(request.output_dir).expanduser().resolve() if request.output_dir else None,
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
            nuclei_method=request.nuclei_method,
            tile_grid=request.tile_grid,
            tile_grid_halo=request.tile_grid_halo,
        )

        # Progress callback
        def on_progress(stage: str, current: int, total: int, message: str = ""):
            if total > 0:
                job.progress = current / total
                job.message = f"{stage}: {message}"

        # Run in thread pool
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, lambda: run_segmentation(seg_request, progress_callback=on_progress))

        if job_id in _cancelled_jobs:
            _release_cancelled(job_id)
            return  # cancelled mid-run: keep CANCELLED, do not report success
        job.status = JobStatus.COMPLETED
        job.completed_at = datetime.now()
        job.progress = 1.0
        job.result = result.to_dict()

    except Exception as e:
        if job_id in _cancelled_jobs:
            _release_cancelled(job_id)
            return  # cancelled mid-run: the abort is not a failure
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
            masks_dir=Path(request.masks_dir).expanduser().resolve(),
            output_dir=Path(request.output_dir).expanduser().resolve() if request.output_dir else None,
            channel=request.channel,
            search_radius=request.search_radius,
            tracking_method=request.tracking_method,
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
            compact_ids=request.compact_ids,
        )

        def on_progress(stage: str, current: int, total: int, message: str = ""):
            if total > 0:
                job.progress = current / total
                job.message = f"{stage}: {message}"

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, lambda: run_tracking(track_request, progress_callback=on_progress))

        if job_id in _cancelled_jobs:
            _release_cancelled(job_id)
            return  # cancelled mid-run: keep CANCELLED, do not report success
        job.status = JobStatus.COMPLETED
        job.completed_at = datetime.now()
        job.progress = 1.0
        job.result = result.to_dict()

    except Exception as e:
        if job_id in _cancelled_jobs:
            _release_cancelled(job_id)
            return  # cancelled mid-run: the abort is not a failure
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
        from bfs2.types import FeatureRequest, as_literal

        feat_request = FeatureRequest(
            masks_dir=Path(request.masks_dir).expanduser().resolve(),
            raw_dir=Path(request.raw_dir).expanduser().resolve(),
            output_dir=Path(request.output_dir).expanduser().resolve() if request.output_dir else None,
            channels=request.channels,
            measurements=request.measurements,
            use_gpu=request.use_gpu,
            gpu_device=request.gpu_device,
            gpu_devices=request.gpu_devices,
            gpu_slots_per_device=request.gpu_slots_per_device,
            gpu_auto_tune=request.gpu_auto_tune,
            output_format=as_literal(
                request.output_format,
                (
                    "parquet",
                    "csv",
                    "hdf5",
                ),
                field="output_format",
            ),
        )

        def on_progress(stage: str, current: int, total: int, message: str = ""):
            if total > 0:
                job.progress = current / total
                job.message = f"{stage}: {message}"

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, lambda: run_features(feat_request, progress_callback=on_progress))

        if job_id in _cancelled_jobs:
            _release_cancelled(job_id)
            return  # cancelled mid-run: keep CANCELLED, do not report success
        job.status = JobStatus.COMPLETED
        job.completed_at = datetime.now()
        job.progress = 1.0
        job.result = result.to_dict()

    except Exception as e:
        if job_id in _cancelled_jobs:
            _release_cancelled(job_id)
            return  # cancelled mid-run: the abort is not a failure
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
        from bfs2.types import (
            FeatureRequest,
            PipelineRequest,
            PreprocessRequest,
            SegmentationRequest,
            TrackingRequest,
        )

        # PipelineRequest takes a stage list plus nested per-stage requests; the
        # seven flat kwargs previously passed here do not exist on it, so every
        # call raised TypeError before reaching the pipeline.
        #
        # A remote input_path must stay a string: resolving it would turn
        # s3://bucket/x.nd2 into a local pseudo-path the reader cannot fetch.
        input_path = (
            request.input_path if is_remote_url(request.input_path) else Path(request.input_path).expanduser().resolve()
        )

        # output_dir cannot be None: BaseRequest.__post_init__ calls
        # .is_absolute() on it. Derive one next to the input when the caller
        # omits it, matching what the other job handlers do — and matching the
        # root the endpoint recorded as this job's cancellation scope.
        output_dir = _effective_output_dir(request)

        stages = [
            name
            for name, enabled in (
                ("preprocess", request.run_preprocessing),
                ("segment", request.run_segmentation),
                ("track", request.run_tracking),
                ("features", request.run_features),
            )
            if enabled
        ]

        # Every enabled stage needs its nested request. Leaving track/features as
        # None while listing them in `stages` made run_pipeline skip them and
        # still report success — a silently incomplete run.
        #
        # The stage paths must match where run_pipeline's stages actually write:
        #   - run_preprocessing writes to output_dir / "preprocessed"
        #   - run_segmentation globs a DIRECTORY of TIFFs, and writes its masks
        #     straight into output_dir (masks_dir = request.output_dir)
        # so segmentation reads the preprocessed directory, and tracking and
        # features read output_dir. Pointing them at output_dir / "masks" failed
        # every run with "Masks directory not found".
        preprocessed_dir = output_dir / "preprocessed"
        seg_input = preprocessed_dir if request.run_preprocessing else input_path
        # Segmentation globs a local DIRECTORY of TIFFs. With preprocessing off,
        # seg_input is the caller's input_path, which may be a remote URL -- and
        # SegmentationRequest.__post_init__ would Path() it, collapsing
        # "https://" to "https:/" and failing later with an unrecognisable path.
        # Reject the combination here, where the cause is still visible.
        if request.run_segmentation and not request.run_preprocessing and is_remote_url(seg_input):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Segmentation needs a local directory of TIFFs, but input_path is remote "
                    f"({seg_input!r}) and preprocessing is disabled. Enable run_preprocessing so "
                    f"the remote source is staged locally first, or pass a local input_path."
                ),
            )
        masks_dir = output_dir
        pipe_request = PipelineRequest(
            input_path=input_path,
            output_dir=output_dir,
            stages=stages,
            preprocess=PreprocessRequest(
                input_path=input_path,
                output_dir=output_dir,
                channels=request.channels,
            )
            if request.run_preprocessing
            else None,
            segmentation=SegmentationRequest(
                input_path=Path(seg_input),  # local by the guard above
                output_dir=output_dir,
                channel=request.segmentation_channel,
                nuclei_method=request.nuclei_method,
                use_gpu=request.use_gpu,
            )
            if request.run_segmentation
            else None,
            tracking=TrackingRequest(
                masks_dir=masks_dir,
                output_dir=output_dir,
                channel=request.segmentation_channel,
                use_gpu=request.use_gpu,
            )
            if request.run_tracking
            else None,
            features=FeatureRequest(
                masks_dir=masks_dir,
                # raw_dir defaults to Path("."), which scans whatever directory
                # the service happens to run from.
                raw_dir=preprocessed_dir,
                output_dir=output_dir,
                channels=request.channels,
                use_gpu=request.use_gpu,
            )
            if request.run_features
            else None,
        )

        def on_progress(stage: str, current: int, total: int, message: str = ""):
            if total > 0:
                # Scale progress across stages. The base must be the sum of the
                # weights of stages strictly BEFORE this one, which needs an
                # explicit order: comparing weights made tracking and features
                # (both 0.2) share a band, and let progress jump then fall back.
                stage_order = ("preprocessing", "segmentation", "tracking", "features")
                stage_weights = {
                    "preprocessing": 0.1,
                    "segmentation": 0.5,
                    "tracking": 0.2,
                    "features": 0.2,
                }
                if stage in stage_order:
                    preceding = stage_order[: stage_order.index(stage)]
                    base = sum(stage_weights[s] for s in preceding)
                    weight = stage_weights[stage]
                else:
                    # An unrecognised stage (run_pipeline emits "pipeline" for
                    # its own bookkeeping) has no band of its own; treating it
                    # as 0.0+0.1 dragged progress backwards mid-run.
                    return
                job.progress = max(job.progress, min(1.0, base + (current / total) * weight))
                job.message = f"{stage}: {message}"

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, lambda: run_pipeline(pipe_request, progress_callback=on_progress))

        if job_id in _cancelled_jobs:
            _release_cancelled(job_id)
            return  # cancelled mid-run: keep CANCELLED, do not report success
        job.status = JobStatus.COMPLETED
        job.completed_at = datetime.now()
        job.progress = 1.0
        job.result = result.to_dict()

    except Exception as e:
        if job_id in _cancelled_jobs:
            _release_cancelled(job_id)
            return  # cancelled mid-run: the abort is not a failure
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

        # A remote input_path must stay a string, exactly as _run_pipeline_job
        # keeps it: resolving s3://bucket/x.nd2 yields "<cwd>/s3:/bucket/x.nd2",
        # which the readers can never fetch. The endpoint already lets a remote
        # input through validate_request_paths, so the worker must not undo that.
        _in = (
            request.input_path if is_remote_url(request.input_path) else Path(request.input_path).expanduser().resolve()
        )
        # Same derivation the endpoint used to scope cancellation, so the stop
        # flag is raised in the directory this worker actually polls.
        out = _effective_output_dir(request)
        pre_request = params_to_preprocess_request(
            request.params,
            _in,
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

        if job_id in _cancelled_jobs:
            _release_cancelled(job_id)
            return  # cancelled mid-run: keep CANCELLED, do not report success
        job.status = JobStatus.COMPLETED
        job.completed_at = datetime.now()
        job.progress = 1.0
        job.result = result.to_dict()

    except Exception as e:
        if job_id in _cancelled_jobs:
            _release_cancelled(job_id)
            return  # cancelled mid-run: the abort is not a failure
        job.status = JobStatus.FAILED
        job.completed_at = datetime.now()
        job.error = str(e)


async def _run_denoise_profile_job(job_id: str, profile_request: Any):
    """Run the cross-project denoise profile in the background (the request is built and confined by the endpoint)."""
    job = _jobs[job_id]
    job.status = JobStatus.RUNNING
    job.started_at = datetime.now()
    try:
        from bfs2.api import run_denoise_profile

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, lambda: run_denoise_profile(profile_request))
        if job_id in _cancelled_jobs:
            _release_cancelled(job_id)
            return  # cancelled mid-run: keep CANCELLED, do not report success
        job.completed_at = datetime.now()
        if result.success:
            job.status = JobStatus.COMPLETED
            job.progress = 1.0
            job.result = result.to_dict()
        else:
            job.status = JobStatus.FAILED
            job.error = result.error_message
    except Exception as e:
        if job_id in _cancelled_jobs:
            _release_cancelled(job_id)
            return
        job.status = JobStatus.FAILED
        job.completed_at = datetime.now()
        job.error = str(e)


# --- profiling (W6)
async def _run_profiling_job(job_id: str, request: ProfilingRequestModel):
    """Run profiling in background via the single-source CSV adapter."""
    job = _jobs[job_id]
    job.status = JobStatus.RUNNING
    job.started_at = datetime.now()

    try:
        from bfs2.adapters import params_to_profiling_request
        from bfs2.api import run_profiling

        prof_request = params_to_profiling_request(
            {k: "" if v is None else str(v) for k, v in request.params.items()}, _effective_output_dir(request)
        )

        def on_progress(stage: str, current: int, total: int, message: str = ""):
            if total > 0:
                job.progress = current / total
                job.message = f"{stage}: {message}"

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, lambda: run_profiling(prof_request, progress_callback=on_progress))

        if job_id in _cancelled_jobs:
            _release_cancelled(job_id)
            return
        if result.success:
            job.status = JobStatus.COMPLETED
            job.progress = 1.0
        else:
            job.status = JobStatus.FAILED
            job.error = result.error_message
        job.completed_at = datetime.now()
        job.result = result.to_dict()

    except Exception as e:
        if job_id in _cancelled_jobs:
            _release_cancelled(job_id)
            return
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

        _feat = Path(request.features_path).expanduser().resolve()
        # Same derivation the endpoint used to scope cancellation and to confine
        # the path-valued params entries.
        out = _effective_output_dir(request)
        cls_request = params_to_classification_request(
            request.params,
            _feat,
            out,
            model_path=Path(request.model_path).expanduser().resolve() if request.model_path else None,
            annotations_path=Path(request.annotations_path).expanduser().resolve()
            if request.annotations_path
            else None,
        )

        def on_progress(stage: str, current: int, total: int, message: str = ""):
            if total > 0:
                job.progress = current / total
                job.message = f"{stage}: {message}"

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None, lambda: run_classification(cls_request, progress_callback=on_progress)
        )

        if job_id in _cancelled_jobs:
            _release_cancelled(job_id)
            return  # cancelled mid-run: keep CANCELLED, do not report success
        job.status = JobStatus.COMPLETED
        job.completed_at = datetime.now()
        job.progress = 1.0
        job.result = result.to_dict()

    except Exception as e:
        if job_id in _cancelled_jobs:
            _release_cancelled(job_id)
            return  # cancelled mid-run: the abort is not a failure
        job.status = JobStatus.FAILED
        job.completed_at = datetime.now()
        job.error = str(e)


async def _run_qc_report_job(job_id: str, qc_request: Any):
    """Run a batch-effect QC report in the background (the request is built and confined by the endpoint)."""
    job = _jobs[job_id]
    if job_id in _cancelled_jobs:
        _release_cancelled(job_id)
        return  # cancelled while PENDING: keep CANCELLED and run nothing
    job.status = JobStatus.RUNNING
    job.started_at = datetime.now()
    try:
        from bfs2.api import run_qc_report

        def on_progress(stage: str, current: int, total: int, message: str = ""):
            if total > 0:
                job.progress = current / total
                job.message = f"{stage}: {message}"

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, lambda: run_qc_report(qc_request, progress_callback=on_progress))
        if job_id in _cancelled_jobs:
            _release_cancelled(job_id)
            return  # cancelled mid-run: keep CANCELLED, do not report success
        if result.success:
            job.status = JobStatus.COMPLETED
            job.progress = 1.0
        else:
            job.status = JobStatus.FAILED
            job.error = result.error_message
        job.completed_at = datetime.now()
        job.result = result.to_dict()
    except Exception as e:
        if job_id in _cancelled_jobs:
            _release_cancelled(job_id)
            return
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
        version=bfs2.__version__,
        lifespan=lifespan,
        # Applied to every route, so a route added later is authenticated without
        # anyone remembering to annotate it. /health and the docs are exempt
        # inside the dependency, and it is a no-op when no key is configured.
        dependencies=[Depends(verify_api_key)],
    )

    # CORS. The previous "*" + allow_credentials pairing is rejected by browsers
    # anyway and advertised an intent this service should not have. Origins are
    # opt-in via BFS_CORS_ORIGINS (comma-separated); with none set, no
    # cross-origin browser client is permitted.
    cors_origins = [o.strip() for o in os.environ.get("BFS_CORS_ORIGINS", "").split(",") if o.strip()]
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Content-Type", "X-API-Key"],
        )

    # Health check
    @app.get("/health")
    async def health():
        """Health check endpoint."""
        return {"status": "healthy", "version": bfs2.__version__}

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
            # Record the request and raise the process-wide stop flag the
            # pipeline stages poll, so the worker actually winds down instead of
            # running to completion and reporting success.
            _cancelled_jobs.add(job_id)
            job.status = JobStatus.CANCELLED
            job.completed_at = datetime.now()
            try:
                from bfs2.utils.stop_flag import request_stop

                # Scope the flag to this job's project root. Raising the shared
                # default would stop unrelated concurrent workers that poll it.
                request_stop(_job_roots.get(job_id))
            except Exception:
                # Cancellation is still recorded even if the flag is unavailable;
                # the completion guards will not overwrite the CANCELLED status.
                pass
            return {"status": JobStatus.CANCELLED, "job_id": job_id}

        # Already finished. Reporting "cancelled" here claimed an action that did
        # not happen, so a caller could not distinguish stopping a running job
        # from a no-op against one that had already completed.
        return {"status": job.status, "job_id": job_id, "detail": "job already finished; nothing to cancel"}

    # Pipeline endpoints
    @app.post("/api/v1/segment", response_model=JobInfo)
    async def start_segmentation(
        request: SegmentationRequestModel,
        background_tasks: BackgroundTasks,
    ):
        """Start a segmentation job."""
        validate_request_paths(request)
        job = _create_job("segmentation", _effective_output_dir(request))
        background_tasks.add_task(_run_segmentation_job, job.job_id, request)
        return job

    @app.post("/api/v1/track", response_model=JobInfo)
    async def start_tracking(
        request: TrackingRequestModel,
        background_tasks: BackgroundTasks,
    ):
        """Start a tracking job."""
        validate_request_paths(request)
        job = _create_job("tracking", _effective_output_dir(request))
        background_tasks.add_task(_run_tracking_job, job.job_id, request)
        return job

    @app.post("/api/v1/preprocess", response_model=JobInfo)
    async def start_preprocess(
        request: PreprocessRequestModel,
        background_tasks: BackgroundTasks,
    ):
        """Start a preprocessing job."""
        validate_request_paths(request)
        output_dir = _effective_output_dir(request)
        validate_params_paths(request.params, output_dir)
        job = _create_job("preprocess", output_dir)
        background_tasks.add_task(_run_preprocessing_job, job.job_id, request)
        return job

    @app.post("/api/v1/denoise/profile", response_model=JobInfo)
    async def start_denoise_profile(request: DenoiseProfileRequestModel, background_tasks: BackgroundTasks):
        """Start a cross-project denoise profile (writes each plate's constant recast to its CSV)."""
        from bfs2.preprocessing.denoise_profile import profile_request_from_params

        validate_request_paths(request)
        confine_path(request.project_root, service_root(), "project_root")
        try:
            profile_request = profile_request_from_params(
                Path(request.project_root),
                scope=request.scope,
                project_roots=[Path(p) for p in request.project_roots] if request.project_roots else None,
                scenes=request.scenes,
                timepoints=request.timepoints,
                reference=request.reference,
                anchor=request.anchor,
                anchor_pct=request.anchor_pct,
                write_csv=request.write_csv,
            )
        except (ValueError, FileNotFoundError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
        # Every plate gets its CSV written, including roots read from the project's CSV.
        profile_request.project_roots = [
            confine_path(root, service_root(), "project_roots") for root in profile_request.project_roots
        ]
        job = _create_job("denoise_profile", request.project_root)
        background_tasks.add_task(_run_denoise_profile_job, job.job_id, profile_request)
        return job

    @app.post("/api/v1/features", response_model=JobInfo)
    async def start_features(
        request: FeatureRequestModel,
        background_tasks: BackgroundTasks,
    ):
        """Start a feature extraction job."""
        validate_request_paths(request)
        job = _create_job("features", _effective_output_dir(request))
        background_tasks.add_task(_run_features_job, job.job_id, request)
        return job

    @app.post("/api/v1/classify", response_model=JobInfo)
    async def start_classify(
        request: ClassificationRequestModel,
        background_tasks: BackgroundTasks,
    ):
        """Start a classification job."""
        validate_request_paths(request)
        output_dir = _effective_output_dir(request)
        validate_params_paths(request.params, output_dir)
        job = _create_job("classification", output_dir)
        background_tasks.add_task(_run_classification_job, job.job_id, request)
        return job

    # --- profiling (W6)
    @app.post("/api/v1/profile", response_model=JobInfo)
    async def start_profile(
        request: ProfilingRequestModel,
        background_tasks: BackgroundTasks,
    ):
        """Start a profiling job (well profiles, batch correction, retrieval metrics)."""
        validate_request_paths(request)
        output_dir = _effective_output_dir(request)
        validate_params_paths(request.params, output_dir)
        job = _create_job("profiling", output_dir)
        background_tasks.add_task(_run_profiling_job, job.job_id, request)
        return job

    @app.post("/api/v1/qc-report", response_model=JobInfo)
    async def start_qc_report(request: QCReportRequestModel, background_tasks: BackgroundTasks):
        """Start a batch-effect QC report over one or more projects (reads them; writes only the report)."""
        from bfs2.adapters.params_adapter import params_to_qc_report_request

        validate_request_paths(request)
        roots = [confine_path(root, service_root(), "project_roots") for root in request.project_roots]
        try:
            qc_request = params_to_qc_report_request(
                {k: "" if v is None else str(v) for k, v in request.params.items()},
                roots,
                Path(request.output_dir).expanduser().resolve() if request.output_dir else None,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
        if qc_request.batch_map is not None:
            confine_path(qc_request.batch_map, service_root(), "params['qc_batch_map']")
        job = _create_job("qc_report", qc_request.output_dir)
        background_tasks.add_task(_run_qc_report_job, job.job_id, qc_request)
        return job

    @app.post("/api/v1/pipeline", response_model=JobInfo)
    async def start_pipeline(
        request: PipelineRequestModel,
        background_tasks: BackgroundTasks,
    ):
        """Start a full pipeline job."""
        validate_request_paths(request)
        job = _create_job("pipeline", _effective_output_dir(request))
        background_tasks.add_task(_run_pipeline_job, job.job_id, request)
        return job

    # Analytics endpoints
    @app.get("/api/v1/runs")
    async def list_runs(
        project_dir: str = Query(..., description="Project directory"),
    ):
        """List all analysis runs in a project."""
        project_root = confine_path(project_dir, service_root(), "project_dir")
        try:
            from bfs2.analytics import FeatureCatalog

            catalog = FeatureCatalog(project_root)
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
        # Outside the try: the blanket `except Exception` below would turn the
        # 403 into a 400 and hide the rejection.
        project_root = confine_path(project_dir, service_root(), "project_dir")
        try:
            from bfs2.analytics import FeatureCatalog, FeatureQuery

            catalog = FeatureCatalog(project_root)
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
        project_root = confine_path(project_dir, service_root(), "project_dir")
        try:
            from bfs2.analytics import FeatureCatalog, FeatureQuery

            catalog = FeatureCatalog(project_root)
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
        # A client-supplied catalog_dir is confined like every other path; it
        # also anchors the export endpoint's write guard, so an unconfined one
        # let a client write anywhere. Omitting it resolves the server-owned
        # global catalog (BFS2_CATALOG_DIR / config / ~/.bfs2/catalog), which is
        # deliberately allowed to sit outside the service root.
        catalog_root = confine_path(catalog_dir, service_root(), "catalog_dir") if catalog_dir else None
        try:
            from bfs2.analytics.catalog import HAS_DUCKDB, FeatureCatalog
        except ImportError:
            raise HTTPException(
                status_code=501, detail="DuckDB not installed. Install with: pip install duckdb"
            ) from None
        if not HAS_DUCKDB:
            raise HTTPException(status_code=501, detail="DuckDB not installed. Install with: pip install duckdb")
        return FeatureCatalog.from_global(catalog_root)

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
        validate_request_paths(body)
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
