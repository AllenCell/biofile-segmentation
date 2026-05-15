# BFS2 Unified Architecture Refactor Plan

> **Version**: 1.0
> **Date**: 2024-12-30
> **Branch**: `refactor/unified-architecture-v1`
> **Worktree**: `/mnt/c/dev/bfs_py3.13/BFS-refactor`

This plan consolidates the original `refactor_plan.md` (architecture overhaul) and `implementation_plan.md` (structured logging) with additional best-practice optimizations identified through codebase analysis.

---

## Executive Summary

### Current State
- **BFS.py**: 13,029 lines monolithic Streamlit app mixing UI + orchestration
- **bfs2/**: 8 well-structured subpackages (~46K LOC) with good patterns
- **Tests**: 25 modules (~8.7K LOC) with markers but coverage gaps
- **Strengths**: GPU-first, lazy imports, dataclass configs, callback progress
- **Weaknesses**: No stable API layer, ad-hoc logging, no provenance, UI/logic coupling

### Target State
- Stable `bfs2.api` public interface with typed request/result models
- Structured logging (JSONL) with performance telemetry
- Thin UI shim delegating to API
- Parquet-default feature storage with DuckDB analytics
- Manifest-based provenance on every run
- Optional FastAPI service layer

---

## Assumptions & Constraints

1. **GPU algorithms are frozen** - `gpu_measurements.py` and `cp_measure_gpu/` validated; do not modify
2. **Core compute is synchronous** - GPU/CPU-bound work remains sync; async only for I/O
3. **Pydantic v2 optional** - Core uses dataclasses; Pydantic at boundaries only
4. **FastAPI optional** - Service layer separate from core library
5. **Target hardware**: Consumer GPUs (RTX 4090/5090), Windows/Linux CUDA
6. **Python**: 3.10+ (targets 3.12/3.13)

---

## Phase Overview

| Phase | Focus | Priority | Effort |
|-------|-------|----------|--------|
| **0** | Structured Logging & Performance Tracking | High | Medium |
| **1** | Public API Layer (Foundation) | Critical | High |
| **2** | UI + CLI Refactor | High | High |
| **3** | Segmentation Pipeline Refactor | Medium | Medium |
| **4** | Tracking Cleanup & Optional OR-Tools | Medium | Medium |
| **5** | GPU/CPU Backend Unification | Medium | Low |
| **6** | Feature Tables + Parquet Default | High | High |
| **7** | Analytics Layer (DuckDB) | Medium | Medium |
| **8** | Provenance Wiring | High | Low |
| **9** | Tests + Documentation | High | Medium |
| **10** | Optional FastAPI Service | Low | Medium |
| **11** | Additional Best Practices | Medium | Ongoing |

---

## Phase 0 - Structured Logging & Performance Tracking

### Rationale
The current `BatchProcessingLogger` outputs CSV which is difficult to query. A unified `structlog` system provides:
- JSON structured logs for machine parsing
- Console-friendly colored output for developers
- Automatic performance telemetry (duration, memory)
- Context propagation without signature pollution

### 0.1 Add Dependencies

**pyproject.toml** additions:
```toml
[project.optional-dependencies]
logging = ["structlog>=24.1.0"]
```

**Acceptance**: `pip install -e .[logging]` enables structured logging.

### 0.2 Core Logging Infrastructure

**Add** `bfs2/utils/logging_setup.py`:
```python
"""Configure structlog for JSONL disk + colored console output."""
import structlog
from pathlib import Path

def configure_logging(
    log_dir: Path,
    level: str = "INFO",
    json_output: bool = True
) -> None:
    """Initialize structured logging."""
    processors = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
    ]

    if json_output:
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer(colors=True))

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )
```

**Add** `bfs2/utils/context.py`:
```python
"""Context variables for request-scoped metadata."""
from contextvars import ContextVar
from typing import Any

_analysis_id: ContextVar[str] = ContextVar("analysis_id", default="")
_run_id: ContextVar[str] = ContextVar("run_id", default="")
_file_path: ContextVar[str] = ContextVar("file_path", default="")

def bind_context(**kwargs: Any) -> None:
    """Bind context variables for structured logging."""
    if "analysis_id" in kwargs:
        _analysis_id.set(kwargs["analysis_id"])
    if "run_id" in kwargs:
        _run_id.set(kwargs["run_id"])
    if "file_path" in kwargs:
        _file_path.set(kwargs["file_path"])
```

### 0.3 Performance Tracker

**Add** `bfs2/utils/performance_tracker.py`:
```python
"""Singleton performance tracker with CSV export."""
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any
import csv
import json

@dataclass
class PerformanceEvent:
    timestamp: str
    operation: str
    duration_s: float
    start_time: str
    end_time: str
    metadata: Dict[str, Any] = field(default_factory=dict)

class PerformanceTracker:
    """Collect and export performance metrics."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.events: List[PerformanceEvent] = []
        return cls._instance

    def record(self, event: PerformanceEvent) -> None:
        self.events.append(event)

    def save_summary(self, output_dir: Path) -> Path:
        """Export to performance_metrics.csv."""
        output_path = output_dir / "performance_metrics.csv"
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "timestamp", "operation", "duration_s",
                "start_time", "end_time", "metadata"
            ])
            writer.writeheader()
            for event in self.events:
                writer.writerow({
                    "timestamp": event.timestamp,
                    "operation": event.operation,
                    "duration_s": event.duration_s,
                    "start_time": event.start_time,
                    "end_time": event.end_time,
                    "metadata": json.dumps(event.metadata),
                })
        return output_path

    def clear(self) -> None:
        self.events.clear()
```

### 0.4 Performance Timer Context Manager

**Add** `bfs2/utils/timer.py`:
```python
"""Performance timer with automatic logging and tracking."""
import time
from contextlib import contextmanager
from datetime import datetime
from typing import Optional, Dict, Any
import structlog

from .performance_tracker import PerformanceTracker, PerformanceEvent

log = structlog.get_logger()

@contextmanager
def performance_timer(
    operation: str,
    metadata: Optional[Dict[str, Any]] = None,
    log_level: str = "info"
):
    """Context manager for timing operations with logging."""
    tracker = PerformanceTracker()
    start = time.perf_counter()
    start_time = datetime.now().isoformat()

    try:
        yield
    finally:
        end = time.perf_counter()
        end_time = datetime.now().isoformat()
        duration = end - start

        # Log the event
        log_fn = getattr(log, log_level)
        log_fn(
            f"{operation} completed",
            operation=operation,
            duration_s=round(duration, 4),
            **(metadata or {})
        )

        # Record for CSV export
        tracker.record(PerformanceEvent(
            timestamp=datetime.now().isoformat(),
            operation=operation,
            duration_s=round(duration, 4),
            start_time=start_time,
            end_time=end_time,
            metadata=metadata or {},
        ))
```

### 0.5 Refactor Existing Utilities

**Modify** `bfs2/utils/debug_utils.py`:
- Deprecate `log_timing`, `log_step`, `log_file_io`
- Add shim functions that delegate to new structlog system
- Emit deprecation warnings

**Modify** `bfs2/segmentation/orchestrator.py`:
- Replace `BatchProcessingLogger` with structlog
- Use `performance_timer` for stage timing

### 0.6 Entrypoint Integration

**Modify** `BFS.py`:
```python
from bfs2.utils.logging_setup import configure_logging
from bfs2.utils.performance_tracker import PerformanceTracker

def main():
    log_dir = Path("project/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(log_dir)

    try:
        # ... existing app logic ...
        pass
    finally:
        tracker = PerformanceTracker()
        tracker.save_summary(log_dir)
```

### 0.7 Tests

**Add** `tests/utils/test_logging.py`:
- Test console output formatting
- Test JSONL contains valid JSON with expected keys
- Test `bind_context` variables appear in logs
- Test `performance_timer` emits duration_s
- Test `performance_metrics.csv` creation

**Acceptance Criteria**:
- [ ] `structlog` configured at startup
- [ ] JSONL logs written to `project/logs/`
- [ ] Console output is colored and readable
- [ ] `performance_metrics.csv` generated after each run
- [ ] Existing code continues to work (deprecation warnings only)

---

## Phase 1 - Public API Layer (Foundation)

### Rationale
Currently UI/CLI call internal modules directly. A stable API layer provides:
- Single import point for all pipeline operations
- Typed request/result contracts
- Decoupling of UI from implementation

### 1.1 Create Dataclass Request/Result Models

**Add** `bfs2/types/__init__.py`:
```python
"""Public type definitions for BFS2 API."""
from .requests import (
    PreprocessRequest,
    SegmentationRequest,
    TrackingRequest,
    FeatureRequest,
    ClassificationRequest,
    PipelineRequest,
)
from .results import (
    PreprocessResult,
    SegmentationResult,
    TrackingResult,
    FeatureResult,
    ClassificationResult,
    PipelineResult,
)

__all__ = [
    "PreprocessRequest", "SegmentationRequest", "TrackingRequest",
    "FeatureRequest", "ClassificationRequest", "PipelineRequest",
    "PreprocessResult", "SegmentationResult", "TrackingResult",
    "FeatureResult", "ClassificationResult", "PipelineResult",
]
```

**Add** `bfs2/types/requests.py`:
```python
"""API request dataclasses."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime
import uuid

def _generate_run_id() -> str:
    return f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

@dataclass
class BaseRequest:
    """Common fields for all requests."""
    analysis_id: str = ""
    run_id: str = field(default_factory=_generate_run_id)
    config_path: Optional[Path] = None
    config_hash: Optional[str] = None
    output_dir: Path = Path("project")

@dataclass
class PreprocessRequest(BaseRequest):
    """Preprocessing pipeline request."""
    input_path: Path = Path()
    channels: List[str] = field(default_factory=list)
    denoise: bool = True
    black_reference: bool = True
    z_attenuation: bool = True

@dataclass
class SegmentationRequest(BaseRequest):
    """Segmentation pipeline request."""
    input_path: Path = Path()
    channel: str = ""
    model_type: str = "cyto3"
    diameter: Optional[float] = None
    flow_threshold: float = 0.4
    cellprob_threshold: float = 0.0
    use_gpu: bool = True

@dataclass
class TrackingRequest(BaseRequest):
    """Tracking pipeline request."""
    masks_dir: Path = Path()
    search_radius: float = 50.0
    gap_frames: int = 2
    min_track_length: int = 3
    use_gpu: bool = True

@dataclass
class FeatureRequest(BaseRequest):
    """Feature extraction request."""
    masks_dir: Path = Path()
    raw_dir: Path = Path()
    channels: List[str] = field(default_factory=list)
    measurements: List[str] = field(default_factory=lambda: [
        "intensity", "shape", "texture"
    ])
    use_gpu: bool = True

@dataclass
class ClassificationRequest(BaseRequest):
    """Classification request."""
    features_path: Path = Path()
    model_path: Optional[Path] = None
    classes: List[str] = field(default_factory=list)

@dataclass
class PipelineRequest(BaseRequest):
    """Full pipeline request."""
    input_path: Path = Path()
    stages: List[str] = field(default_factory=lambda: [
        "preprocess", "segment", "track", "features"
    ])
    preprocess: Optional[PreprocessRequest] = None
    segmentation: Optional[SegmentationRequest] = None
    tracking: Optional[TrackingRequest] = None
    features: Optional[FeatureRequest] = None
```

**Add** `bfs2/types/results.py`:
```python
"""API result dataclasses."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime

@dataclass
class BaseResult:
    """Common fields for all results."""
    analysis_id: str = ""
    run_id: str = ""
    success: bool = True
    error_message: Optional[str] = None
    manifest_path: Optional[Path] = None
    duration_seconds: float = 0.0
    started_at: str = ""
    completed_at: str = ""

@dataclass
class ArtifactManifest:
    """Describes output artifacts."""
    outputs: Dict[str, Path] = field(default_factory=dict)
    checksums: Dict[str, str] = field(default_factory=dict)

@dataclass
class PreprocessResult(BaseResult):
    """Preprocessing result."""
    output_dir: Optional[Path] = None
    channels_processed: List[str] = field(default_factory=list)
    artifacts: Optional[ArtifactManifest] = None

@dataclass
class SegmentationResult(BaseResult):
    """Segmentation result."""
    masks_dir: Optional[Path] = None
    num_objects: int = 0
    num_timepoints: int = 0
    artifacts: Optional[ArtifactManifest] = None
    summary_metrics: Dict[str, Any] = field(default_factory=dict)

@dataclass
class TrackingResult(BaseResult):
    """Tracking result."""
    tracks_path: Optional[Path] = None
    num_tracks: int = 0
    num_frames: int = 0
    artifacts: Optional[ArtifactManifest] = None
    summary_metrics: Dict[str, Any] = field(default_factory=dict)

@dataclass
class FeatureResult(BaseResult):
    """Feature extraction result."""
    features_path: Optional[Path] = None
    num_objects: int = 0
    num_features: int = 0
    artifacts: Optional[ArtifactManifest] = None

@dataclass
class ClassificationResult(BaseResult):
    """Classification result."""
    predictions_path: Optional[Path] = None
    num_classified: int = 0
    class_distribution: Dict[str, int] = field(default_factory=dict)
    artifacts: Optional[ArtifactManifest] = None

@dataclass
class PipelineResult(BaseResult):
    """Full pipeline result."""
    stages_completed: List[str] = field(default_factory=list)
    preprocess: Optional[PreprocessResult] = None
    segmentation: Optional[SegmentationResult] = None
    tracking: Optional[TrackingResult] = None
    features: Optional[FeatureResult] = None
    artifacts: Optional[ArtifactManifest] = None
```

### 1.2 Add Optional Pydantic v2 Models

**Add** `bfs2/types/pydantic_models.py`:
```python
"""Optional Pydantic v2 models for validation at boundaries."""
try:
    from pydantic import BaseModel, Field, ConfigDict
    HAS_PYDANTIC = True
except ImportError:
    HAS_PYDANTIC = False

if HAS_PYDANTIC:
    from pathlib import Path
    from typing import Optional, List
    from .requests import SegmentationRequest as SegmentationRequestDC

    class SegmentationRequestModel(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)

        input_path: Path
        channel: str
        model_type: str = "cyto3"
        diameter: Optional[float] = None
        flow_threshold: float = Field(default=0.4, ge=0.0, le=1.0)
        cellprob_threshold: float = Field(default=0.0, ge=-6.0, le=6.0)
        use_gpu: bool = True

        def to_dataclass(self) -> SegmentationRequestDC:
            return SegmentationRequestDC(**self.model_dump())

        @classmethod
        def from_dataclass(cls, dc: SegmentationRequestDC) -> "SegmentationRequestModel":
            return cls(**dc.__dict__)
```

### 1.3 Implement Stable API Entrypoints

**Add** `bfs2/api.py`:
```python
"""
BFS2 Public API
===============

Stable entrypoints for all pipeline operations.
UI and CLI should import only from this module.

Example:
    from bfs2.api import run_segmentation
    from bfs2.types import SegmentationRequest

    request = SegmentationRequest(
        input_path=Path("data/image.nd2"),
        channel="DAPI",
        use_gpu=True,
    )
    result = run_segmentation(request)
"""
from pathlib import Path
from typing import Optional, Callable
import time
from datetime import datetime

from .types.requests import (
    PreprocessRequest,
    SegmentationRequest,
    TrackingRequest,
    FeatureRequest,
    ClassificationRequest,
    PipelineRequest,
)
from .types.results import (
    PreprocessResult,
    SegmentationResult,
    TrackingResult,
    FeatureResult,
    ClassificationResult,
    PipelineResult,
)
from .utils.timer import performance_timer
from .io.manifest import write_run_manifest

ProgressCallback = Optional[Callable[[str, int, int, str], None]]

def run_preprocessing(
    request: PreprocessRequest,
    progress_callback: ProgressCallback = None,
) -> PreprocessResult:
    """Run preprocessing pipeline."""
    started_at = datetime.now().isoformat()
    start_time = time.perf_counter()

    with performance_timer("preprocessing", {"channels": request.channels}):
        # Import here to avoid circular imports and enable lazy loading
        from .preprocessing import run_preprocessing_pipeline

        try:
            output_dir = run_preprocessing_pipeline(
                input_path=request.input_path,
                output_dir=request.output_dir,
                channels=request.channels,
                denoise=request.denoise,
                black_reference=request.black_reference,
                z_attenuation=request.z_attenuation,
                progress_callback=progress_callback,
            )

            result = PreprocessResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=True,
                output_dir=output_dir,
                channels_processed=request.channels,
                started_at=started_at,
                completed_at=datetime.now().isoformat(),
                duration_seconds=time.perf_counter() - start_time,
            )
        except Exception as e:
            result = PreprocessResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=False,
                error_message=str(e),
                started_at=started_at,
                completed_at=datetime.now().isoformat(),
                duration_seconds=time.perf_counter() - start_time,
            )

    # Write manifest
    manifest_path = write_run_manifest(request, result)
    result.manifest_path = manifest_path

    return result

def run_segmentation(
    request: SegmentationRequest,
    progress_callback: ProgressCallback = None,
) -> SegmentationResult:
    """Run segmentation pipeline."""
    started_at = datetime.now().isoformat()
    start_time = time.perf_counter()

    with performance_timer("segmentation", {"channel": request.channel}):
        from .segmentation.orchestrator import SegmentationOrchestrator

        try:
            orchestrator = SegmentationOrchestrator(
                input_path=request.input_path,
                output_dir=request.output_dir,
                channel=request.channel,
                model_type=request.model_type,
                diameter=request.diameter,
                flow_threshold=request.flow_threshold,
                cellprob_threshold=request.cellprob_threshold,
                use_gpu=request.use_gpu,
            )

            masks_dir, summary = orchestrator.run(progress_callback=progress_callback)

            result = SegmentationResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=True,
                masks_dir=masks_dir,
                num_objects=summary.get("total_objects", 0),
                num_timepoints=summary.get("num_timepoints", 0),
                summary_metrics=summary,
                started_at=started_at,
                completed_at=datetime.now().isoformat(),
                duration_seconds=time.perf_counter() - start_time,
            )
        except Exception as e:
            result = SegmentationResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=False,
                error_message=str(e),
                started_at=started_at,
                completed_at=datetime.now().isoformat(),
                duration_seconds=time.perf_counter() - start_time,
            )

    manifest_path = write_run_manifest(request, result)
    result.manifest_path = manifest_path

    return result

def run_tracking(
    request: TrackingRequest,
    progress_callback: ProgressCallback = None,
) -> TrackingResult:
    """Run tracking pipeline."""
    started_at = datetime.now().isoformat()
    start_time = time.perf_counter()

    with performance_timer("tracking"):
        from .tracking.orchestrator import TrackingOrchestrator

        try:
            orchestrator = TrackingOrchestrator(
                masks_dir=request.masks_dir,
                output_dir=request.output_dir,
                search_radius=request.search_radius,
                gap_frames=request.gap_frames,
                min_track_length=request.min_track_length,
                use_gpu=request.use_gpu,
            )

            tracks_path, summary = orchestrator.run(progress_callback=progress_callback)

            result = TrackingResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=True,
                tracks_path=tracks_path,
                num_tracks=summary.get("num_tracks", 0),
                num_frames=summary.get("num_frames", 0),
                summary_metrics=summary,
                started_at=started_at,
                completed_at=datetime.now().isoformat(),
                duration_seconds=time.perf_counter() - start_time,
            )
        except Exception as e:
            result = TrackingResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=False,
                error_message=str(e),
                started_at=started_at,
                completed_at=datetime.now().isoformat(),
                duration_seconds=time.perf_counter() - start_time,
            )

    manifest_path = write_run_manifest(request, result)
    result.manifest_path = manifest_path

    return result

def run_features(
    request: FeatureRequest,
    progress_callback: ProgressCallback = None,
) -> FeatureResult:
    """Run feature extraction pipeline."""
    started_at = datetime.now().isoformat()
    start_time = time.perf_counter()

    with performance_timer("feature_extraction", {"channels": request.channels}):
        from .features.batch_processor import run_feature_extraction

        try:
            features_path, summary = run_feature_extraction(
                masks_dir=request.masks_dir,
                raw_dir=request.raw_dir,
                output_dir=request.output_dir,
                channels=request.channels,
                measurements=request.measurements,
                use_gpu=request.use_gpu,
                progress_callback=progress_callback,
            )

            result = FeatureResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=True,
                features_path=features_path,
                num_objects=summary.get("num_objects", 0),
                num_features=summary.get("num_features", 0),
                started_at=started_at,
                completed_at=datetime.now().isoformat(),
                duration_seconds=time.perf_counter() - start_time,
            )
        except Exception as e:
            result = FeatureResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=False,
                error_message=str(e),
                started_at=started_at,
                completed_at=datetime.now().isoformat(),
                duration_seconds=time.perf_counter() - start_time,
            )

    manifest_path = write_run_manifest(request, result)
    result.manifest_path = manifest_path

    return result

def run_pipeline(
    request: PipelineRequest,
    progress_callback: ProgressCallback = None,
) -> PipelineResult:
    """Run full analysis pipeline."""
    started_at = datetime.now().isoformat()
    start_time = time.perf_counter()
    stages_completed = []

    result = PipelineResult(
        analysis_id=request.analysis_id,
        run_id=request.run_id,
        started_at=started_at,
    )

    try:
        if "preprocess" in request.stages and request.preprocess:
            request.preprocess.run_id = request.run_id
            result.preprocess = run_preprocessing(request.preprocess, progress_callback)
            if not result.preprocess.success:
                raise RuntimeError(f"Preprocessing failed: {result.preprocess.error_message}")
            stages_completed.append("preprocess")

        if "segment" in request.stages and request.segmentation:
            request.segmentation.run_id = request.run_id
            result.segmentation = run_segmentation(request.segmentation, progress_callback)
            if not result.segmentation.success:
                raise RuntimeError(f"Segmentation failed: {result.segmentation.error_message}")
            stages_completed.append("segment")

        if "track" in request.stages and request.tracking:
            request.tracking.run_id = request.run_id
            result.tracking = run_tracking(request.tracking, progress_callback)
            if not result.tracking.success:
                raise RuntimeError(f"Tracking failed: {result.tracking.error_message}")
            stages_completed.append("track")

        if "features" in request.stages and request.features:
            request.features.run_id = request.run_id
            result.features = run_features(request.features, progress_callback)
            if not result.features.success:
                raise RuntimeError(f"Feature extraction failed: {result.features.error_message}")
            stages_completed.append("features")

        result.success = True
        result.stages_completed = stages_completed

    except Exception as e:
        result.success = False
        result.error_message = str(e)
        result.stages_completed = stages_completed

    result.completed_at = datetime.now().isoformat()
    result.duration_seconds = time.perf_counter() - start_time

    manifest_path = write_run_manifest(request, result)
    result.manifest_path = manifest_path

    return result

# Public API
__all__ = [
    "run_preprocessing",
    "run_segmentation",
    "run_tracking",
    "run_features",
    "run_pipeline",
]
```

### 1.4 Add Run Manifest + Config Hashing

**Add** `bfs2/io/manifest.py`:
```python
"""Run manifest generation and config hashing."""
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Optional
import json
import hashlib
import subprocess
from datetime import datetime

@dataclass
class RunManifest:
    """Manifest for a pipeline run."""
    run_id: str
    analysis_id: str
    started_at: str
    completed_at: str
    duration_seconds: float
    success: bool
    error_message: Optional[str]
    config_hash: Optional[str]
    git_commit: Optional[str]
    git_branch: Optional[str]
    python_version: str
    bfs2_version: str
    gpu_info: Optional[Dict[str, Any]]
    artifacts: Dict[str, str]
    summary_metrics: Dict[str, Any]

def get_git_info() -> Dict[str, Optional[str]]:
    """Get current git commit and branch."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        return {"commit": commit, "branch": branch}
    except Exception:
        return {"commit": None, "branch": None}

def get_gpu_info() -> Optional[Dict[str, Any]]:
    """Get GPU information if available."""
    try:
        import cupy as cp
        device = cp.cuda.Device()
        return {
            "name": device.attributes.get("Name", "Unknown"),
            "compute_capability": device.compute_capability,
            "total_memory_gb": device.mem_info[1] / (1024**3),
        }
    except Exception:
        return None

def hash_config(config_path: Path) -> str:
    """Generate deterministic hash of config file."""
    if not config_path.exists():
        return ""
    content = config_path.read_bytes()
    return hashlib.sha256(content).hexdigest()[:16]

def write_run_manifest(request: Any, result: Any) -> Path:
    """Write manifest.json for a pipeline run."""
    import sys
    from .. import __version__

    git_info = get_git_info()
    gpu_info = get_gpu_info()

    manifest = RunManifest(
        run_id=getattr(request, "run_id", ""),
        analysis_id=getattr(request, "analysis_id", ""),
        started_at=getattr(result, "started_at", ""),
        completed_at=getattr(result, "completed_at", ""),
        duration_seconds=getattr(result, "duration_seconds", 0.0),
        success=getattr(result, "success", False),
        error_message=getattr(result, "error_message", None),
        config_hash=hash_config(getattr(request, "config_path", Path())),
        git_commit=git_info["commit"],
        git_branch=git_info["branch"],
        python_version=sys.version,
        bfs2_version=__version__,
        gpu_info=gpu_info,
        artifacts={},
        summary_metrics=getattr(result, "summary_metrics", {}),
    )

    output_dir = getattr(request, "output_dir", Path("project"))
    manifest_path = output_dir / f"manifest_{request.run_id}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    with open(manifest_path, "w") as f:
        json.dump(asdict(manifest), f, indent=2, default=str)

    return manifest_path
```

### 1.5 Add Config Hash Utility

**Add** `bfs2/utils/config_hash.py`:
```python
"""Deterministic config hashing for reproducibility."""
import hashlib
import json
from pathlib import Path
from typing import Any, Dict
import yaml

def hash_yaml_config(config_path: Path) -> str:
    """Generate deterministic hash of YAML config."""
    if not config_path.exists():
        return ""

    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Sort keys for deterministic serialization
    normalized = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(normalized.encode()).hexdigest()[:16]

def hash_dict_config(config: Dict[str, Any]) -> str:
    """Generate deterministic hash of config dict."""
    normalized = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(normalized.encode()).hexdigest()[:16]
```

**Acceptance Criteria**:
- [ ] All request/result types defined as dataclasses
- [ ] `bfs2.api` provides 5 stable entrypoints
- [ ] Optional Pydantic models can validate and convert
- [ ] Every API call writes `manifest.json`
- [ ] Manifest includes git commit, config hash, GPU info

---

## Phase 2 - UI + CLI Refactor

### 2.1 Create Streamlit UI Package

**Add** directory structure:
```
bfs2/ui/
├── __init__.py
└── streamlit_app/
    ├── __init__.py
    ├── app.py              # Main entrypoint + routing
    ├── state.py            # Central session state schema
    ├── pages/
    │   ├── __init__.py
    │   ├── preprocessing.py
    │   ├── segmentation.py
    │   ├── tracking.py
    │   ├── features.py
    │   ├── classification.py
    │   ├── visualization.py
    │   └── batch.py
    ├── components/
    │   ├── __init__.py
    │   ├── file_picker.py
    │   ├── parameter_editor.py
    │   ├── progress_display.py
    │   └── plots.py
    └── actions/
        ├── __init__.py
        └── pipeline_actions.py  # Button handlers → call bfs2.api
```

### 2.2 Convert BFS.py to Thin Shim

**Target**: Reduce from 13,029 lines to ~200 lines.

**New** `BFS.py`:
```python
#!/usr/bin/env python3
"""
BFS2 Streamlit Application
==========================

Thin shim that launches the modular Streamlit UI.
All logic lives in bfs2.ui.streamlit_app.
"""
from bfs2.ui.streamlit_app.app import main

if __name__ == "__main__":
    main()
```

### 2.3 Move CLI into Package

**Add** `bfs2/cli.py`:
```python
"""BFS2 Command Line Interface."""
import fire
from pathlib import Path
from .api import (
    run_preprocessing,
    run_segmentation,
    run_tracking,
    run_features,
    run_pipeline,
)
from .types import (
    PreprocessRequest,
    SegmentationRequest,
    TrackingRequest,
    FeatureRequest,
    PipelineRequest,
)

class BFS2CLI:
    """BFS2 analysis pipeline CLI."""

    def segment(
        self,
        input_path: str,
        channel: str,
        output_dir: str = "project",
        model: str = "cyto3",
        diameter: float = None,
        gpu: bool = True,
    ):
        """Run segmentation on input file."""
        request = SegmentationRequest(
            input_path=Path(input_path),
            channel=channel,
            output_dir=Path(output_dir),
            model_type=model,
            diameter=diameter,
            use_gpu=gpu,
        )
        result = run_segmentation(request)

        if result.success:
            print(f"Segmentation complete: {result.masks_dir}")
            print(f"Objects: {result.num_objects}, Timepoints: {result.num_timepoints}")
        else:
            print(f"Segmentation failed: {result.error_message}")
            return 1
        return 0

    def track(
        self,
        masks_dir: str,
        output_dir: str = "project",
        search_radius: float = 50.0,
        gap_frames: int = 2,
        gpu: bool = True,
    ):
        """Run tracking on segmentation masks."""
        request = TrackingRequest(
            masks_dir=Path(masks_dir),
            output_dir=Path(output_dir),
            search_radius=search_radius,
            gap_frames=gap_frames,
            use_gpu=gpu,
        )
        result = run_tracking(request)

        if result.success:
            print(f"Tracking complete: {result.tracks_path}")
            print(f"Tracks: {result.num_tracks}")
        else:
            print(f"Tracking failed: {result.error_message}")
            return 1
        return 0

    def features(
        self,
        masks_dir: str,
        raw_dir: str,
        channels: str,  # comma-separated
        output_dir: str = "project",
        gpu: bool = True,
    ):
        """Extract features from masks and raw images."""
        request = FeatureRequest(
            masks_dir=Path(masks_dir),
            raw_dir=Path(raw_dir),
            output_dir=Path(output_dir),
            channels=channels.split(","),
            use_gpu=gpu,
        )
        result = run_features(request)

        if result.success:
            print(f"Features extracted: {result.features_path}")
            print(f"Objects: {result.num_objects}, Features: {result.num_features}")
        else:
            print(f"Feature extraction failed: {result.error_message}")
            return 1
        return 0

def main():
    """CLI entrypoint."""
    fire.Fire(BFS2CLI)

if __name__ == "__main__":
    main()
```

### 2.4 Add Console Entrypoints

**pyproject.toml**:
```toml
[project.scripts]
bfs = "bfs2.cli:main"
bfs-ui = "bfs2.ui.streamlit_app.app:main"
```

**Acceptance Criteria**:
- [ ] `bfs2.ui.streamlit_app` package exists with modular structure
- [ ] `BFS.py` reduced to <200 lines
- [ ] `bfs --help` works
- [ ] `bfs-ui` launches Streamlit app
- [ ] UI startup time improved (no heavy imports until needed)

---

## Phase 3 - Segmentation Pipeline Refactor

### 3.1 Split Orchestrator into Step Functions

**Add** `bfs2/segmentation/pipeline.py`:
```python
"""Segmentation pipeline step functions."""
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import numpy as np

def load_inputs(
    input_path: Path,
    channel: str,
    timepoints: Optional[list] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load raw data for segmentation."""
    ...

def compute_or_load_roi(
    volume: np.ndarray,
    roi_path: Optional[Path] = None,
    auto_detect: bool = True,
) -> Tuple[slice, slice, slice]:
    """Compute or load ROI coordinates."""
    ...

def preprocess_for_segmentation(
    volume: np.ndarray,
    method: str = "percentile_stretch",
    **kwargs,
) -> np.ndarray:
    """Preprocess volume for segmentation."""
    ...

def infer_masks(
    volume: np.ndarray,
    model_type: str = "cyto3",
    diameter: Optional[float] = None,
    flow_threshold: float = 0.4,
    cellprob_threshold: float = 0.0,
    use_gpu: bool = True,
) -> np.ndarray:
    """Run Cellpose inference."""
    ...

def postprocess_masks(
    masks: np.ndarray,
    min_size: int = 100,
    fill_holes: bool = True,
) -> np.ndarray:
    """Postprocess segmentation masks."""
    ...

def merge_correct(
    masks: np.ndarray,
    threshold: float = 0.5,
) -> np.ndarray:
    """Detect and correct merged objects."""
    ...

def save_segmentation_outputs(
    masks: np.ndarray,
    output_dir: Path,
    metadata: Dict[str, Any],
) -> Path:
    """Save masks and metadata."""
    ...
```

### 3.2 Simplify Orchestrator

**Modify** `bfs2/segmentation/orchestrator.py`:
- Import step functions from `pipeline.py`
- Orchestrator becomes composition + validation only
- Each step has deterministic I/O boundaries

**Acceptance Criteria**:
- [ ] `run_segmentation()` is short and readable
- [ ] Each step function is independently testable
- [ ] Step functions have clear input/output contracts

---

## Phase 4 - Tracking Cleanup & Optional OR-Tools

### 4.1 Move Experimental Script

**Move**:
```
bfs2/tracking/track_pre_segmented_masks_gpu_optimized_async_*.py
  → scripts/tracking/track_windowed_optimizer.py
```

### 4.2 Extract Core Tracking Modules

**Ensure clean separation**:
```
bfs2/tracking/
├── __init__.py
├── nucleus_tracker.py      # Core NucleusTracker class
├── orchestrator.py         # Pipeline orchestration
├── gating.py               # Plausibility gates
├── linking.py              # Frame-to-frame linking
├── lineage.py              # Track lineage management
├── gap_closing.py          # Gap closing logic
├── cost_functions.py       # Cost matrix construction
├── iou_matching.py         # IoU-based matching
├── metrics.py              # Tracking quality metrics
├── optimizers/             # Optional optimization backends
│   ├── __init__.py
│   ├── base.py
│   └── ortools_optimizer.py
└── [deprecated/]           # Old scripts to remove
```

### 4.3 Isolate OR-Tools

**Add** `bfs2/tracking/optimizers/ortools_optimizer.py`:
```python
"""OR-Tools optimization backend (optional)."""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ortools.sat.python import cp_model

def _check_ortools():
    try:
        from ortools.sat.python import cp_model
        return True
    except ImportError:
        return False

HAS_ORTOOLS = _check_ortools()

def optimize_tracking(cost_matrix, constraints):
    """Optimize tracking using OR-Tools."""
    if not HAS_ORTOOLS:
        raise ImportError(
            "OR-Tools not installed. Install with: pip install -e .[ortools]"
        )
    from ortools.sat.python import cp_model
    # ... optimization logic
```

**Acceptance Criteria**:
- [ ] `bfs2/tracking/` contains only clean library modules
- [ ] Base install works without OR-Tools
- [ ] `pip install -e .[ortools]` enables optimizer

---

## Phase 5 - GPU/CPU Backend Unification

### 5.1 Add Unified Backend Helpers

**Add** `bfs2/utils/xp.py`:
```python
"""Unified NumPy/CuPy array operations."""
from typing import Union, Literal
import numpy as np

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    cp = None
    HAS_CUPY = False

ArrayLike = Union[np.ndarray, "cp.ndarray"] if HAS_CUPY else np.ndarray
Backend = Literal["numpy", "cupy"]

def get_xp(backend: Backend = "numpy"):
    """Get array module (numpy or cupy)."""
    if backend == "cupy":
        if not HAS_CUPY:
            raise ImportError("CuPy not available")
        return cp
    return np

def asnumpy(arr: ArrayLike) -> np.ndarray:
    """Convert to NumPy array."""
    if HAS_CUPY and isinstance(arr, cp.ndarray):
        return cp.asnumpy(arr)
    return np.asarray(arr)

def ascupy(arr: ArrayLike) -> "cp.ndarray":
    """Convert to CuPy array."""
    if not HAS_CUPY:
        raise ImportError("CuPy not available")
    if isinstance(arr, cp.ndarray):
        return arr
    return cp.asarray(arr)

def to_backend(arr: ArrayLike, backend: Backend) -> ArrayLike:
    """Convert array to specified backend."""
    if backend == "cupy":
        return ascupy(arr)
    return asnumpy(arr)
```

### 5.2 Refactor Hotspots

**Targets** (reduce unnecessary GPU↔CPU transfers):
- Merge detection/resegmentation
- Tracking cost computation
- Z-attenuation correction
- Feature extraction inner loops

**Pattern**:
```python
# Before (many transfers)
for frame in frames:
    gpu_data = cp.asarray(frame)
    result = process(gpu_data)
    cpu_result = cp.asnumpy(result)

# After (batch on GPU)
gpu_batch = cp.asarray(np.stack(frames))
gpu_results = process_batch(gpu_batch)
cpu_results = cp.asnumpy(gpu_results)
```

**Acceptance Criteria**:
- [ ] Centralized GPU/CPU interop in `xp.py`
- [ ] Fewer `cp.asnumpy()` calls in inner loops
- [ ] GPU utilization improved in profiling

---

## Phase 6 - Feature Tables + Parquet Default

### 6.1 Define Canonical Schema

**Add** `bfs2/io/feature_schema.py`:
```python
"""Arrow schemas for feature tables."""
import pyarrow as pa

OBJECT_SCHEMA = pa.schema([
    ("object_id", pa.int64()),
    ("timepoint", pa.int32()),
    ("position", pa.string()),
    ("channel", pa.string()),
    ("track_id", pa.int64()),
    ("centroid_x", pa.float64()),
    ("centroid_y", pa.float64()),
    ("centroid_z", pa.float64()),
    ("area", pa.float64()),
    ("volume", pa.float64()),
    # ... additional columns
])

TRACK_SCHEMA = pa.schema([
    ("track_id", pa.int64()),
    ("start_frame", pa.int32()),
    ("end_frame", pa.int32()),
    ("duration", pa.int32()),
    ("parent_track_id", pa.int64()),
    # ... additional columns
])

KEY_COLUMNS = ["object_id", "timepoint", "position", "channel"]
```

### 6.2 Writer Abstraction

**Add** `bfs2/io/feature_writer.py`:
```python
"""Feature table writers."""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd

class FeatureTableWriter(ABC):
    """Abstract base for feature writers."""

    @abstractmethod
    def write_chunk(self, df: pd.DataFrame, metadata: Dict[str, Any]) -> Path:
        """Write a chunk of features."""
        pass

    @abstractmethod
    def finalize(self) -> Path:
        """Finalize and return output path."""
        pass

class ParquetDatasetWriter(FeatureTableWriter):
    """Write features to partitioned Parquet dataset."""

    def __init__(self, output_dir: Path, partition_cols: list = None):
        self.output_dir = output_dir
        self.partition_cols = partition_cols or ["position", "timepoint"]
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._chunks = []

    def write_chunk(self, df: pd.DataFrame, metadata: Dict[str, Any]) -> Path:
        table = pa.Table.from_pandas(df)
        chunk_path = self.output_dir / f"chunk_{len(self._chunks):04d}.parquet"

        # Atomic write: write to temp then rename
        temp_path = chunk_path.with_suffix(".tmp")
        pq.write_table(table, temp_path)
        temp_path.rename(chunk_path)

        self._chunks.append(chunk_path)
        return chunk_path

    def finalize(self) -> Path:
        # Write manifest
        manifest_path = self.output_dir / "_manifest.json"
        # ... write chunk list and metadata
        return self.output_dir

class CsvChunkWriter(FeatureTableWriter):
    """Write features to CSV (for export only)."""

    def __init__(self, output_path: Path):
        self.output_path = output_path
        self._first_chunk = True

    def write_chunk(self, df: pd.DataFrame, metadata: Dict[str, Any]) -> Path:
        mode = "w" if self._first_chunk else "a"
        header = self._first_chunk
        df.to_csv(self.output_path, mode=mode, header=header, index=False)
        self._first_chunk = False
        return self.output_path

    def finalize(self) -> Path:
        return self.output_path
```

### 6.3 Atomic Write + Manifest

**Behavior**:
- Write to temp file, then atomic rename
- Append manifest entry per chunk
- Crash never leaves partial final files

### 6.4 CSV Export Action

**Add** CLI/UI "Export CSV" command:
```python
def export_to_csv(parquet_dir: Path, output_csv: Path) -> Path:
    """Export Parquet dataset to single CSV."""
    import duckdb

    con = duckdb.connect()
    con.execute(f"""
        COPY (SELECT * FROM read_parquet('{parquet_dir}/*.parquet'))
        TO '{output_csv}' (HEADER, DELIMITER ',')
    """)
    return output_csv
```

**Acceptance Criteria**:
- [ ] Feature pipeline writes Parquet by default
- [ ] No giant DataFrames in memory
- [ ] Atomic writes prevent corruption
- [ ] CSV export matches Parquet content

---

## Phase 7 - Analytics Layer (DuckDB)

### 7.1 Catalog Initializer

**Add** `bfs2/analytics/catalog.py`:
```python
"""DuckDB catalog for cross-run queries."""
import duckdb
from pathlib import Path

def init_catalog(db_path: Path, parquet_root: Path) -> duckdb.DuckDBPyConnection:
    """Initialize DuckDB catalog with views."""
    con = duckdb.connect(str(db_path))

    # Create views for all runs
    con.execute(f"""
        CREATE OR REPLACE VIEW objects_all AS
        SELECT * FROM read_parquet('{parquet_root}/**/objects/*.parquet')
    """)

    con.execute(f"""
        CREATE OR REPLACE VIEW tracks_all AS
        SELECT * FROM read_parquet('{parquet_root}/**/tracks/*.parquet')
    """)

    return con
```

### 7.2 Safe Query API

**Add** `bfs2/analytics/query.py`:
```python
"""Safe query execution with limits."""
import duckdb
from typing import Dict, Any, Optional
import pyarrow as pa

def execute_query(
    con: duckdb.DuckDBPyConnection,
    query: str,
    params: Optional[Dict[str, Any]] = None,
    row_limit: int = 10000,
    timeout_seconds: float = 30.0,
) -> pa.Table:
    """Execute query with safety limits."""
    # Add LIMIT if not present
    if "LIMIT" not in query.upper():
        query = f"{query} LIMIT {row_limit}"

    # Execute with timeout
    result = con.execute(query, params or {})
    return result.fetch_arrow_table()
```

**Acceptance Criteria**:
- [ ] DuckDB catalog spans multiple runs
- [ ] Queries have row limits and timeouts
- [ ] UI can request aggregates safely

---

## Phase 8 - Provenance Wiring

### 8.1 Manifest Integration

**Ensure all API entrypoints**:
- Always write `manifest.json`
- Include: artifact paths, config hash, git commit, GPU info, timing

**Already implemented in Phase 1.4**. This phase is verification.

**Acceptance Criteria**:
- [ ] Every `run_*` function writes manifest
- [ ] Manifests are queryable for reproducibility audits

---

## Phase 9 - Tests + Documentation

### 9.1 New Tests

**Add**:
- `tests/types/test_requests.py` - Request dataclass validation
- `tests/types/test_results.py` - Result dataclass validation
- `tests/api/test_api.py` - API function integration
- `tests/io/test_manifest.py` - Manifest generation
- `tests/io/test_feature_writer.py` - Parquet/CSV writers
- `tests/analytics/test_catalog.py` - DuckDB catalog
- `tests/utils/test_xp.py` - GPU/CPU backend helpers

**Enhance**:
- GPU/CPU equivalence tests (small fixtures)
- Feature table schema drift detection
- Tracking invariant verification

### 9.2 Documentation

**Add**:
- `docs/architecture.md` - High-level architecture overview
- `docs/api_reference.md` - Public API documentation
- `docs/data_model.md` - Feature table schemas
- `docs/reproducibility.md` - Provenance and manifest guide
- `docs/contributing.md` - Development setup and workflow

**Acceptance Criteria**:
- [ ] New tests pass on CPU-only CI
- [ ] Schema drift detected automatically
- [ ] New contributor can understand architecture in minutes

---

## Phase 10 - Optional FastAPI Service

### 10.1 Service Skeleton

**Add** `bfs2/service/app.py`:
```python
"""Optional FastAPI service layer."""
try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False

if HAS_FASTAPI:
    from ..api import run_segmentation
    from ..types.pydantic_models import SegmentationRequestModel

    app = FastAPI(title="BFS2 API", version="2.0.0")

    @app.post("/segment")
    async def segment_endpoint(request: SegmentationRequestModel):
        """Run segmentation via API."""
        dc_request = request.to_dataclass()
        result = run_segmentation(dc_request)

        if not result.success:
            raise HTTPException(status_code=500, detail=result.error_message)

        return {
            "run_id": result.run_id,
            "masks_dir": str(result.masks_dir),
            "num_objects": result.num_objects,
            "manifest_path": str(result.manifest_path),
        }
```

**Notes**:
- Sync execution for GPU compute
- Async only for I/O and request lifecycle
- Add executor abstraction for future Slurm integration

**Acceptance Criteria**:
- [ ] Service runs locally without changing core
- [ ] `pip install -e .[fastapi]` enables service
- [ ] GPU compute remains synchronous

---

## Phase 11 - Additional Best Practices (New Recommendations)

Based on codebase analysis, these additional optimizations are recommended:

### 11.1 Custom Exception Hierarchy

**Add** `bfs2/exceptions.py`:
```python
"""BFS2 custom exceptions."""

class BFS2Error(Exception):
    """Base exception for BFS2."""
    pass

class ConfigurationError(BFS2Error):
    """Invalid configuration."""
    pass

class SegmentationError(BFS2Error):
    """Segmentation pipeline error."""
    pass

class TrackingError(BFS2Error):
    """Tracking pipeline error."""
    pass

class FeatureExtractionError(BFS2Error):
    """Feature extraction error."""
    pass

class GPUError(BFS2Error):
    """GPU-related error."""
    pass

class FileNotFoundError(BFS2Error):
    """Required file not found."""
    pass
```

### 11.2 Progress Callback Protocol

**Add** `bfs2/types/protocols.py`:
```python
"""Type protocols for callbacks and interfaces."""
from typing import Protocol, Optional

class ProgressCallback(Protocol):
    """Standard progress callback signature."""

    def __call__(
        self,
        stage: str,
        current: int,
        total: int,
        message: str = "",
    ) -> None:
        """Report progress."""
        ...

class OutputCallback(Protocol):
    """Standard output/log callback signature."""

    def __call__(self, message: str, level: str = "info") -> None:
        """Report output message."""
        ...
```

### 11.3 Configuration Validation

**Add** `bfs2/config/validation.py`:
```python
"""Configuration validation utilities."""
from pathlib import Path
from typing import List
from dataclasses import fields

def validate_config(config) -> List[str]:
    """Validate configuration and return list of errors."""
    errors = []

    # Check required paths exist
    for field in fields(config):
        value = getattr(config, field.name)
        if isinstance(value, Path) and "input" in field.name:
            if not value.exists():
                errors.append(f"{field.name}: Path does not exist: {value}")

    # Check parameter ranges
    # ... additional validation

    return errors
```

### 11.4 Memory-Aware Batch Sizing

**Add** `bfs2/utils/memory.py`:
```python
"""Memory-aware utilities."""
import psutil
from typing import Optional

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False

def get_available_memory(gpu: bool = False) -> int:
    """Get available memory in bytes."""
    if gpu and HAS_CUPY:
        mempool = cp.get_default_memory_pool()
        return mempool.free_bytes()
    return psutil.virtual_memory().available

def estimate_batch_size(
    item_size_bytes: int,
    available_memory: Optional[int] = None,
    memory_fraction: float = 0.7,
    min_batch: int = 1,
    max_batch: int = 100,
) -> int:
    """Estimate optimal batch size based on available memory."""
    if available_memory is None:
        available_memory = get_available_memory()

    usable = int(available_memory * memory_fraction)
    batch_size = max(min_batch, min(max_batch, usable // item_size_bytes))
    return batch_size
```

### 11.5 Deprecation Utilities

**Add** `bfs2/utils/deprecation.py`:
```python
"""Deprecation warning utilities."""
import warnings
from functools import wraps
from typing import Optional

def deprecated(
    reason: str,
    version: str,
    replacement: Optional[str] = None,
):
    """Mark function as deprecated."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            msg = f"{func.__name__} is deprecated since v{version}: {reason}"
            if replacement:
                msg += f" Use {replacement} instead."
            warnings.warn(msg, DeprecationWarning, stacklevel=2)
            return func(*args, **kwargs)
        return wrapper
    return decorator
```

### 11.6 Type Stub Generation

For better IDE support:
```bash
# Generate stubs for key modules
stubgen bfs2/api.py -o stubs/
stubgen bfs2/types/ -o stubs/
```

---

## Implementation Priority

### Immediate (Week 1-2)
1. **Phase 0**: Structured logging (unblocks debugging)
2. **Phase 1.1-1.3**: Request/result types + API skeleton

### Short-term (Week 3-4)
3. **Phase 1.4**: Manifest utilities
4. **Phase 2.1-2.2**: Begin UI refactor (parallel with API)
5. **Phase 11.1**: Custom exceptions

### Medium-term (Week 5-8)
6. **Phase 2.3-2.4**: CLI refactor + entrypoints
7. **Phase 3**: Segmentation pipeline split
8. **Phase 6**: Parquet feature storage
9. **Phase 8**: Provenance wiring

### Long-term (Week 9+)
10. **Phase 4**: Tracking cleanup
11. **Phase 5**: GPU/CPU unification
12. **Phase 7**: DuckDB analytics
13. **Phase 9**: Tests + docs
14. **Phase 10**: Optional FastAPI

---

## Migration Strategy

### Backward Compatibility
- Keep old functions with deprecation warnings
- Old imports redirect to new locations
- CSV output available via export (not default)

### Testing During Migration
- Run existing tests after each phase
- Add new tests for new functionality
- GPU/CPU equivalence tests for algorithm changes

### Rollback Plan
- Each phase in separate commits
- Feature branches for major changes
- Integration tests gate merges

---

## Success Metrics

| Metric | Current | Target |
|--------|---------|--------|
| BFS.py LOC | 13,029 | <200 |
| API imports from internal modules | Many | 0 (only bfs2.api) |
| Manifest written on every run | No | Yes |
| Structured logs | No | Yes (JSONL) |
| Feature storage format | CSV | Parquet |
| Cross-run queries | Manual | DuckDB catalog |
| Test coverage | ~60% | >80% |
| Startup time | ~5s | <2s |

---

## Appendix: File Changes Summary

### New Files
```
bfs2/
├── api.py                           # Stable API entrypoints
├── exceptions.py                    # Custom exception hierarchy
├── types/
│   ├── __init__.py
│   ├── requests.py                  # Request dataclasses
│   ├── results.py                   # Result dataclasses
│   ├── pydantic_models.py           # Optional Pydantic
│   └── protocols.py                 # Callback protocols
├── io/
│   ├── manifest.py                  # Run manifest
│   ├── feature_schema.py            # Arrow schemas
│   └── feature_writer.py            # Parquet/CSV writers
├── analytics/
│   ├── __init__.py
│   ├── catalog.py                   # DuckDB catalog
│   └── query.py                     # Safe query API
├── utils/
│   ├── logging_setup.py             # structlog config
│   ├── context.py                   # Context variables
│   ├── performance_tracker.py       # Perf metrics
│   ├── timer.py                     # Performance timer
│   ├── xp.py                        # GPU/CPU helpers
│   ├── memory.py                    # Memory utilities
│   ├── config_hash.py               # Config hashing
│   └── deprecation.py               # Deprecation utils
├── ui/
│   └── streamlit_app/               # Modular Streamlit
├── cli.py                           # New CLI
├── service/
│   └── app.py                       # Optional FastAPI
└── config/
    └── validation.py                # Config validation
```

### Modified Files
```
BFS.py                               # Reduce to shim
BFS_cli.py                           # Deprecate after migration
bfs2/segmentation/orchestrator.py    # Use API patterns
bfs2/utils/debug_utils.py            # Deprecate old logging
pyproject.toml                       # Add optional deps + entrypoints
```

### Moved Files
```
bfs2/tracking/track_pre_segmented_*.py → scripts/tracking/
```

---

*This plan should be reviewed and approved before implementation begins.*
