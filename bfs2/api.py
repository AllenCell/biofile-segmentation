"""
BFS2 Public API
===============

This module provides the stable public API for all BFS2 pipeline operations.
UI and CLI should import only from this module and bfs2.types.

All operations:
- Accept typed request dataclasses
- Return typed result dataclasses
- Write run manifests for provenance
- Support progress callbacks
- Handle errors gracefully

Usage:
    from bfs2.api import run_segmentation
    from bfs2.types import SegmentationRequest

    request = SegmentationRequest(
        input_path=Path("data/image.nd2"),
        channel="DAPI",
        use_gpu=True,
    )
    result = run_segmentation(request)

    if result.success:
        print(f"Segmented {result.num_objects} objects")
    else:
        print(f"Failed: {result.error_message}")
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .types.protocols import OutputCallbackType, ProgressCallbackType
from .types.requests import (
    BaseRequest,
    BatchCorrectionRequest,
    ClassificationRequest,
    DenoiseProfileRequest,
    FeatureRequest,
    LabelFreeTrainingRequest,
    PipelineRequest,
    PluginsRequest,
    PreprocessRequest,
    ProfilingRequest,
    QCReportRequest,
    SegmentationRequest,
    TrackingRequest,
    TrainingRequest,
)
from .types.results import (
    ArtifactManifest,
    BatchCorrectionResult,
    ClassificationResult,
    DenoiseProfileResult,
    FeatureResult,
    LabelFreeTrainingResult,
    PipelineResult,
    PluginsResult,
    PreprocessResult,
    ProfilingResult,
    QCReportResult,
    SegmentationResult,
    TrackingResult,
    TrainingResult,
)
from .utils.path_utils import is_url_path

if TYPE_CHECKING:
    import pandas as pd

    from .analytics.batch_qc.report import ExportedReport
    from .analytics.batch_qc.types import BatchQCReport
    from .analytics.multi_store import MultiProjectDataStore

__all__ = [
    "run_preprocessing",
    "run_denoise_profile",
    "run_segmentation",
    "run_training",
    "run_labelfree_training",
    "run_labelfree_selection",
    "run_tracking",
    "run_features",
    "run_classification",
    "run_profiling",
    "run_qc_report",
    "run_batch_correct",
    "run_plugins",
    "run_pipeline",
    "load_params_csv",
]


def _get_logger():
    """Get logger, preferring structlog if available."""
    try:
        from .utils.logging_setup import get_logger

        return get_logger(__name__)
    except ImportError:
        import logging

        return logging.getLogger(__name__)


def _get_config_csv_path(request: BaseRequest) -> str | None:
    """Extract processing_parameters.csv path from a request."""
    # Check config_path directly
    if hasattr(request, "config_path") and request.config_path:
        p = Path(str(request.config_path))
        if p.exists() and p.suffix == ".csv":
            return str(p)

    # Check extra_params for stored path
    extra = getattr(request, "extra_params", None)
    if extra and isinstance(extra, dict):
        csv_path = extra.get("_config_csv_path")
        if csv_path and Path(str(csv_path)).exists():
            return str(csv_path)

    # Try standard location relative to output_dir — walk up to 3 levels
    # (e.g. tracked/{scene}_tracked → tracked → project_root)
    output_dir = getattr(request, "output_dir", None)
    if output_dir:
        d = Path(str(output_dir))
        for _ in range(4):
            candidate = d / "configs" / "processing_parameters.csv"
            if candidate.exists():
                return str(candidate)
            parent = d.parent
            if parent == d:
                break
            d = parent

    return None


def _write_manifest(request: BaseRequest, result: Any) -> Path | None:
    """Write run manifest and return path."""
    try:
        from .io.manifest import write_run_manifest

        return write_run_manifest(request, result)
    except Exception as e:
        log = _get_logger()
        log.warning(f"Failed to write manifest: {e}")
        return None


def _write_processing_log(request: BaseRequest, stage: str) -> Path | None:
    """Write a processing log capturing all request parameters."""
    try:
        from .utils.processing_log import write_processing_log

        return write_processing_log(request, stage, request.output_dir)
    except Exception as e:
        _get_logger().warning(
            "Failed to write processing log: stage=%s output_dir=%s error=%s",
            stage,
            request.output_dir,
            e,
            exc_info=True,
        )
        return None


def _auto_register_features(
    request: Any,
    result: Any,
    manifest_path: Path | None,
) -> Any | None:
    """Best-effort auto-registration of a feature run into the global catalog.

    No-op if duckdb is missing, auto-register is disabled in config, the run
    failed, or no parquet output exists. Failures are logged but never raised.
    """
    log = _get_logger()
    try:
        if not getattr(result, "success", False):
            return None
        if getattr(result, "num_objects", None) == 0:
            # A run that wrote no rows has no table of its own; a table an earlier run left in
            # the features folder must not be registered under this run's id.
            log.debug("Skipping auto-register: this run wrote no feature rows")
            return None

        from .analytics.catalog import HAS_DUCKDB, FeatureCatalog

        if not HAS_DUCKDB:
            log.debug("Skipping auto-register: duckdb not installed")
            return None

        config = None
        csv_path = _get_config_csv_path(request)
        if csv_path:
            try:
                from .config.parameter_manager import ParameterManager

                config = ParameterManager.load_csv(csv_path)
            except Exception as e:
                log.debug("Could not load config for auto-register: %s", e)

        if config is not None:
            analytics_cfg = getattr(config, "analytics", None)
            if analytics_cfg is not None and not getattr(analytics_cfg, "analytics_auto_register", True):
                log.debug("Skipping auto-register: disabled in config")
                return None

        features_path = getattr(result, "features_path", None)
        if features_path is None:
            features_path = Path(request.output_dir) / "features"
        else:
            features_path = Path(features_path)

        if not features_path.exists():
            log.debug("Skipping auto-register: features_path does not exist (%s)", features_path)
            return None

        # Accept either a directory of parquet files or a direct parquet file.
        if features_path.is_file():
            if features_path.suffix.lower() != ".parquet":
                log.debug("Skipping auto-register: not a parquet file (%s)", features_path)
                return None
            # Register the file itself so the run's view is scoped to it; sibling
            # parquet files in features/ belong to other runs.
            register_path = features_path
        else:
            if not any(features_path.glob("*.parquet")):
                log.debug("Skipping auto-register: no parquet output at %s", features_path)
                return None
            register_path = features_path

        metadata: dict[str, Any] = {
            "analysis_id": getattr(request, "analysis_id", None),
            "output_dir": str(request.output_dir),
            "manifest_path": str(manifest_path) if manifest_path else None,
            "channels": list(getattr(request, "channels", []) or []),
            "auto_registered": True,
        }
        if manifest_path is not None:
            try:
                import json

                with open(manifest_path) as f:
                    mf = json.load(f)
                metadata["config_hash"] = mf.get("config", {}).get("config_hash")
                metadata["git_commit"] = mf.get("git", {}).get("commit")
            except Exception:
                pass

        catalog = FeatureCatalog.from_global(config=config)
        return catalog.register_run(
            run_id=request.run_id,
            features_path=register_path,
            metadata=metadata,
        )
    except Exception as e:
        log.warning("auto-register failed: %s", e)
        return None


def _complete_processing_log(log_path: Path | None, duration_seconds: float, result: Any = None) -> None:
    """Append runtime summary to a processing log."""
    try:
        from .utils.processing_log import complete_processing_log

        complete_processing_log(log_path, duration_seconds, result)
    except Exception as e:
        _get_logger().debug(
            "Failed to complete processing log: path=%s duration_seconds=%.3f error=%s",
            log_path,
            duration_seconds,
            e,
            exc_info=True,
        )


def run_preprocessing(
    request: PreprocessRequest,
    progress_callback: ProgressCallbackType = None,
    output_callback: OutputCallbackType = None,
) -> PreprocessResult:
    """
    Run the preprocessing pipeline.

    Preprocessing includes:
    - Cellpose 3 denoising (optional)
    - Black reference subtraction (optional)
    - Z-attenuation correction (optional)

    Args:
        request: PreprocessRequest with all preprocessing parameters
        progress_callback: Optional callback for progress updates
        output_callback: Optional callback for log messages

    Returns:
        PreprocessResult with output paths and metrics
    """
    from .utils.context import context_scope
    from .utils.run_logger import get_run_logger
    from .utils.timer import performance_timer

    log = _get_logger()
    started_at = datetime.now().isoformat()
    start_time = time.perf_counter()

    run_logger = get_run_logger()

    # Only start a new run if not already running (e.g., when called from pipeline)
    is_pipeline_run = run_logger.has_active_run()
    if not is_pipeline_run:
        run_logger.start_run(
            run_id=request.run_id,
            analysis_id=request.analysis_id,
            output_dir=request.output_dir,
            input_file=str(request.input_path),
            config_csv_path=_get_config_csv_path(request),
        )

    with context_scope(
        run_id=request.run_id,
        analysis_id=request.analysis_id,
        stage="preprocessing",
    ):
        log.info(
            f"Starting preprocessing: input={request.input_path}, "
            f"channels={request.channels}, denoise={request.denoise}"
        )
        _processing_log_path = _write_processing_log(request, "preprocessing")

        # Start tracking the preprocessing step
        run_logger.start_step("preprocessing")

        try:
            with performance_timer("preprocessing_total"):
                # Validate inputs with descriptive errors
                # For URLs, we skip the existence check (remote files are validated during read)
                # For local paths, check if file exists
                input_path_str = str(request.input_path)
                if not is_url_path(input_path_str):
                    if not Path(request.input_path).exists():
                        raise FileNotFoundError(
                            f"Input file not found: {request.input_path}\n"
                            f"Please check that the file path is correct and the file exists."
                        )

                output_dir = request.output_dir / "preprocessed"
                output_dir.mkdir(parents=True, exist_ok=True)

                # A file-list run processes the list's selected rows only. The manifest records their
                # scene folders, read before the run since the list can be edited while it runs, so the
                # batch-metadata harvest does not credit this run with the list's other rows.
                selected_scene_keys = None
                if not is_url_path(input_path_str) and input_path_str.lower().endswith(".csv"):
                    import pandas as _pd

                    from .utils.scene_selection import get_selected_scene_keys

                    selected_scene_keys = get_selected_scene_keys(_pd.read_csv(request.input_path))

                channels_processed = []
                artifacts = ArtifactManifest()

                # Import and run the preprocessing pipeline
                from .preprocessing.orchestrator import run_preprocessing_pipeline

                # Adapt callback
                def adapted_progress(stage: str, current: int, total: int, msg: str = ""):
                    if progress_callback:
                        progress_callback("preprocessing", current, total, msg)

                # Run preprocessing using orchestrator
                # Convert scenes list to comma-separated string (e.g., "0,1,2,3")
                scene = None
                if request.scenes and len(request.scenes) > 0:
                    scene = ",".join(str(s) for s in request.scenes)

                preproc_result = run_preprocessing_pipeline(
                    input_path=request.input_path,
                    output_dir=output_dir,
                    channels=request.channels,
                    scene=scene,
                    timepoint_range=request.timepoints,
                    save_raw=request.save_raw,
                    black_reference=request.black_reference,
                    black_reference_mode=request.black_reference_mode,
                    black_reference_offset=request.black_reference_offset,
                    black_reference_path=request.black_reference_path,
                    z_attenuation=request.z_attenuation,
                    z_attenuation_model=request.z_attenuation_method,
                    denoise=request.denoise,
                    denoise_model=request.denoise_model,
                    crop_enabled=request.crop_enabled,
                    crop_percentage=request.crop_percentage,
                    label_free_enabled=request.label_free_enabled,
                    label_free_backend=request.label_free_backend,
                    label_free_model_dir=request.label_free_model_dir,
                    label_free_model_variant=request.label_free_model_variant,
                    progress_callback=adapted_progress,
                    project_root=getattr(request, "project_root", None),
                    extra_params={
                        **(request.extra_params or {}),
                        "gpu_device": getattr(request, "gpu_device", 0) or 0,
                        "gpu_devices": ",".join(
                            str(d)
                            for d in (getattr(request, "gpu_devices", None) or [getattr(request, "gpu_device", 0) or 0])
                        ),
                        "gpu_slots_per_device": getattr(request, "gpu_slots_per_device", None) or 1,
                        "gpu_auto_tune": str(getattr(request, "gpu_auto_tune", True)).lower(),
                    },
                )

                if preproc_result.get("success"):
                    output_dir = preproc_result.get("output_dir", output_dir)
                    channels_processed = preproc_result.get("channels_processed", [])
                else:
                    raise RuntimeError(preproc_result.get("error", "Preprocessing failed"))

                # Mark preprocessing step as completed
                run_logger.complete_step(
                    "preprocessing",
                    metadata={
                        "channels_processed": channels_processed,
                        "stages_run": preproc_result.get("stages_run", []),
                    },
                )

                summary_metrics: dict[str, Any] = {
                    "stages_run": preproc_result.get("stages_run", []),
                }
                if "merged_nuclei_channel_index" in preproc_result:
                    summary_metrics["merged_nuclei_channel_index"] = preproc_result["merged_nuclei_channel_index"]
                    summary_metrics["nuclei_merge_method"] = preproc_result.get("nuclei_merge_method", "sum")
                if selected_scene_keys is not None:
                    summary_metrics["selected_scene_keys"] = sorted(selected_scene_keys)

                result = PreprocessResult(
                    analysis_id=request.analysis_id,
                    run_id=request.run_id,
                    success=True,
                    output_dir=output_dir,
                    channels_processed=channels_processed,
                    artifacts=artifacts,
                    summary_metrics=summary_metrics,
                    started_at=started_at,
                    completed_at=datetime.now().isoformat(),
                    duration_seconds=time.perf_counter() - start_time,
                )

                # Mark run as completed (only if not part of pipeline)
                if not is_pipeline_run:
                    run_logger.complete_run()

        except Exception as e:
            log.error(f"Preprocessing failed: {e}")
            # Mark step and run as failed
            run_logger.fail_step("preprocessing", str(e))
            if not is_pipeline_run:
                run_logger.fail_run(str(e))

            result = PreprocessResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=False,
                error_message=str(e),
                started_at=started_at,
                completed_at=datetime.now().isoformat(),
                duration_seconds=time.perf_counter() - start_time,
            )

    # Complete processing log with runtime data
    _complete_processing_log(_processing_log_path, result.duration_seconds, result)

    # Write manifest
    result.manifest_path = _write_manifest(request, result)

    return result


def run_segmentation(
    request: SegmentationRequest,
    progress_callback: ProgressCallbackType = None,
    output_callback: OutputCallbackType = None,
    gpu_scheduler: Any = None,
    model_cache: Any = None,
) -> SegmentationResult:
    """
    Run the segmentation pipeline.

    Uses Cellpose for 3D nuclei segmentation with optional merge detection.

    Args:
        request: SegmentationRequest with all segmentation parameters
        progress_callback: Optional callback for progress updates
        output_callback: Optional callback for log messages

    Returns:
        SegmentationResult with mask paths and metrics
    """
    from .segmentation import memfix
    from .utils.context import context_scope
    from .utils.run_logger import get_run_logger
    from .utils.timer import performance_timer

    log = _get_logger()
    started_at = datetime.now().isoformat()
    start_time = time.perf_counter()

    run_logger = get_run_logger()

    # Only start a new run if not already running (e.g., when called from pipeline)
    is_pipeline_run = run_logger.has_active_run()
    if not is_pipeline_run:
        run_logger.start_run(
            run_id=request.run_id,
            analysis_id=request.analysis_id,
            output_dir=request.output_dir,
            input_file=str(request.input_path),
            config_csv_path=_get_config_csv_path(request),
        )

    with context_scope(
        run_id=request.run_id,
        analysis_id=request.analysis_id,
        stage="segmentation",
        output_dir=str(request.output_dir),  # where band-streamed Cellpose puts a disk-backed yf (Windows)
    ):
        log.info(
            f"Starting segmentation: input={request.input_path}, "
            f"channel={request.channel}, model_nuc={request.model_nuc}, "
            f"model_cyto={request.model_cyto}, gpu={request.use_gpu}"
        )
        _processing_log_path = _write_processing_log(request, "segmentation")

        # Start tracking the segmentation step
        run_logger.start_step("segmentation")

        try:
            with performance_timer("segmentation_api_call", scene=request.input_path.name):
                # Validate inputs with descriptive errors
                if not request.input_path.exists():
                    available_dirs = []
                    parent = request.input_path.parent
                    if parent.exists():
                        available_dirs = [d.name for d in parent.iterdir() if d.is_dir()]
                    raise FileNotFoundError(
                        f"Input directory not found: {request.input_path}\n"
                        f"Please ensure preprocessing has completed and output exists.\n"
                        f"Available directories: {', '.join(available_dirs) if available_dirs else 'none'}"
                    )

                # When the UI dispatches per-timepoint, nuclei_input_override
                # points at the single file this call should process; the
                # folder glob would over-report by counting every timepoint
                # in the scene folder, masking timepoint-range and
                # skip_if_exists filtering done upstream.
                nuc_override = getattr(request, "nuclei_input_override", None)
                if nuc_override:
                    override_path = Path(nuc_override)
                    if not override_path.exists():
                        raise FileNotFoundError(
                            f"Override nuclei input file not found: {override_path}\n"
                            "Set nuclei_input_override to an existing .tif/.tiff file path."
                        )
                    if override_path.suffix.lower() not in {".tif", ".tiff"}:
                        raise ValueError(
                            f"Invalid override nuclei input file type: {override_path.name}\n"
                            "Use a .tif or .tiff file for nuclei_input_override."
                        )
                    image_files = [override_path]
                    log.info(f"Processing 1 image: {image_files[0].name}")
                else:
                    image_files = sorted(request.input_path.glob("*.tif*"))
                    if not image_files:
                        # List what files are in the directory
                        existing_files = list(request.input_path.iterdir())[:10]
                        raise FileNotFoundError(
                            f"No TIFF images found in: {request.input_path}\n"
                            f"Expected .tif or .tiff files from preprocessing step.\n"
                            f"Directory contains: {[f.name for f in existing_files]}"
                        )
                    log.info(f"Found {len(image_files)} images to process")

                # Create output directory (save directly to output_dir, not in masks/{channel} subfolder)
                # This matches the preprocessed folder structure: {scene}/files
                masks_dir = request.output_dir
                masks_dir.mkdir(parents=True, exist_ok=True)

                artifacts = ArtifactManifest()
                num_objects = 0
                num_timepoints = 0
                objects_per_timepoint: dict[int, int] = {}

                # Import and run the segmentation orchestrator
                # This wraps the existing orchestrator with the new interface
                from .segmentation.orchestrator import (
                    run_segmentation_pipeline as _run_segmentation,
                )

                # Adapt callback to our interface
                def adapted_progress(current: int, total: int, msg: str = ""):
                    if progress_callback:
                        progress_callback("segmentation", current, total, msg)

                try:
                    req_model_type = getattr(request, "model_type", "cpsam")
                    req_model_nuc = getattr(request, "model_nuc", "cpsam")
                    req_model_cyto = getattr(request, "model_cyto", "cpsam")
                    if req_model_nuc == "cpsam" and req_model_type and req_model_type != "cpsam":
                        req_model_nuc = req_model_type

                    # Build params dict for the orchestrator
                    seg_params = {
                        # Structure segmentation (Nellie / MegaSeg / SubCellSeg)
                        "seg_structure_enable": str(getattr(request, "seg_structure_enable", False)).lower(),
                        "seg_structure_model": str(getattr(request, "seg_structure_model", "nellie")).strip().lower(),
                        # MegaSeg (CytoDL semantic structure segmentation)
                        "megaseg_model_path": getattr(request, "megaseg_model_path", "models/megaseg"),
                        "megaseg_threshold": getattr(request, "megaseg_threshold", 0.5),
                        "megaseg_overlap": getattr(request, "megaseg_overlap", 0.25),
                        "megaseg_sw_batch_size": getattr(request, "megaseg_sw_batch_size", 1),
                        "megaseg_roi_size": getattr(request, "megaseg_roi_size", ""),
                        # SubCellSeg (semantic structure segmentation, released weights)
                        "subcellseg_model_path": getattr(request, "subcellseg_model_path", "models/subcellseg"),
                        "subcellseg_threshold": getattr(request, "subcellseg_threshold", 0.5),
                        "subcellseg_overlap": getattr(request, "subcellseg_overlap", 0.3),
                        "subcellseg_sw_batch_size": getattr(request, "subcellseg_sw_batch_size", 4),
                        "seg_structure_channels": getattr(request, "seg_structure_channels", ""),
                        "seg_nellie_track": str(getattr(request, "nellie_track", False)).lower(),
                        "seg_nellie_features": str(getattr(request, "nellie_features", False)).lower(),
                        "seg_nellie_device": getattr(request, "nellie_device", "auto"),
                        "seg_nellie_low_memory": str(getattr(request, "nellie_low_memory", False)).lower(),
                        "seg_nellie_max_chunk_voxels": getattr(request, "nellie_max_chunk_voxels", int(1e6)),
                        "seg_nellie_filter_remove_edges": str(
                            getattr(request, "nellie_filter_remove_edges", False)
                        ).lower(),
                        "seg_nellie_filter_min_radius_um": getattr(request, "nellie_filter_min_radius_um", 0.25),
                        "seg_nellie_filter_max_radius_um": getattr(request, "nellie_filter_max_radius_um", 1.75),
                        "seg_nellie_filter_alpha_sq": getattr(request, "nellie_filter_alpha_sq", 0.5),
                        "seg_nellie_filter_beta_sq": getattr(request, "nellie_filter_beta_sq", 0.5),
                        "seg_nellie_filter_frob_thresh": getattr(request, "nellie_filter_frob_thresh", None),
                        "seg_nellie_filter_frob_thresh_division": getattr(
                            request, "nellie_filter_frob_thresh_division", 4.0
                        ),
                        "seg_nellie_filter_max_threshold_samples": getattr(
                            request, "nellie_filter_max_threshold_samples", int(1e6)
                        ),
                        "seg_nellie_label_threshold": getattr(request, "nellie_label_threshold", None),
                        "seg_nellie_label_otsu_thresh_intensity": str(
                            getattr(request, "nellie_label_otsu_thresh_intensity", False)
                        ).lower(),
                        "seg_nellie_label_chunk_z": getattr(request, "nellie_label_chunk_z", None),
                        "seg_nellie_label_flush_interval": getattr(request, "nellie_label_flush_interval", 1),
                        "seg_nellie_label_min_radius_um": getattr(request, "nellie_label_min_radius_um", 0.25),
                        "seg_nellie_label_threshold_sampling_pixels": getattr(
                            request, "nellie_label_threshold_sampling_pixels", 1_000_000
                        ),
                        "seg_nellie_label_histogram_nbins": getattr(request, "nellie_label_histogram_nbins", 256),
                        "seg_nellie_network_min_radius_um": getattr(request, "nellie_network_min_radius_um", 0.20),
                        "seg_nellie_network_max_radius_um": getattr(request, "nellie_network_max_radius_um", 1.0),
                        "structure_input_override": getattr(request, "structure_input_override", None),
                        # Segmentation targets
                        "seg_run_nuclei": str(getattr(request, "run_nuclei", True)).lower(),
                        "seg_run_cyto": str(getattr(request, "run_cyto", False)).lower(),
                        "seg_model_nuc": req_model_nuc,
                        "seg_model_cyto": req_model_cyto,
                        # Nuclei Cellpose parameters
                        "seg_nuclei_method": getattr(request, "nuclei_method", "2d_stitched"),
                        "seg_nuclei_flow_threshold": getattr(request, "nuclei_flow_threshold", 0.4),
                        "seg_nuclei_cellprob_threshold": getattr(request, "nuclei_cellprob_threshold", 0.0),
                        "seg_nuclei_flow3d_smooth_z": getattr(request, "nuclei_flow3d_smooth_z", 3.0),
                        "seg_nuclei_flow3d_smooth_xy": getattr(request, "nuclei_flow3d_smooth_xy", 0.0),
                        "seg_nuclei_min_size": getattr(request, "nuclei_min_size", 1000),
                        "seg_nuclei_stitch_threshold": getattr(request, "nuclei_stitch_threshold", 0.5),
                        "seg_nuclei_normalize": str(getattr(request, "nuclei_normalize", True)).lower(),
                        "seg_nuclei_niter": getattr(request, "nuclei_niter", 0),
                        # Cell Cellpose parameters
                        "seg_cell_method": getattr(request, "cell_method", "2d_stitched"),
                        "seg_cell_flow_threshold": getattr(request, "cell_flow_threshold", 0.4),
                        "seg_cell_cellprob_threshold": getattr(request, "cell_cellprob_threshold", 0.0),
                        "seg_cell_flow3d_smooth_z": getattr(request, "cell_flow3d_smooth_z", 3.0),
                        "seg_cell_flow3d_smooth_xy": getattr(request, "cell_flow3d_smooth_xy", 0.0),
                        "seg_cell_min_size": getattr(request, "cell_min_size", 2000),
                        "seg_cell_stitch_threshold": getattr(request, "cell_stitch_threshold", 0.5),
                        "seg_cell_normalize": str(getattr(request, "cell_normalize", True)).lower(),
                        "seg_cell_niter": getattr(request, "cell_niter", 0),
                        # Shared Cellpose parameters
                        "seg_diameter": request.diameter or 0,
                        "anisotropy_ratio": getattr(request, "anisotropy", 1.0),
                        # Legacy parameters (for backwards compatibility)
                        "seg_flow_threshold": request.flow_threshold,
                        "seg_cellprob_threshold": request.cellprob_threshold,
                        "seg_stitch_threshold": getattr(request, "stitch_threshold", 0.5),
                        "seg_min_size": request.min_size,
                        "seg_flow3d_smooth": getattr(request, "flow3d_smooth", 2.0),
                        # Processing options
                        "seg_use_gpu": str(request.use_gpu).lower(),
                        "seg_batch_size": getattr(request, "batch_size", 32),
                        "seg_downsample": getattr(request, "downsample", 2),
                        "seg_workers": getattr(request, "num_workers", 4),
                        "seg_gpu_device": getattr(request, "gpu_device", 0) or 0,
                        "seg_gpu_devices": ",".join(
                            str(d)
                            for d in (getattr(request, "gpu_devices", None) or [getattr(request, "gpu_device", 0) or 0])
                        ),
                        "seg_gpu_slots_per_device": getattr(request, "gpu_slots_per_device", None) or 1,
                        "seg_gpu_auto_tune": str(getattr(request, "gpu_auto_tune", True)).lower(),
                        "seg_skip_if_exists": str(getattr(request, "skip_existing", False)).lower(),
                        # ROI Detection
                        "seg_roi_enable": str(getattr(request, "roi_enable", True)).lower(),
                        "seg_roi_threshold_method": getattr(request, "roi_threshold_method", "robust"),
                        "seg_roi_tile_size": getattr(request, "roi_tile_size", 512),
                        "seg_roi_threshold": getattr(request, "roi_threshold", 0.1),
                        "seg_roi_min_size": getattr(request, "roi_min_area", 10000),
                        "seg_roi_padding": getattr(request, "roi_padding", "5,8,8"),
                        "seg_edge_crop": getattr(request, "edge_crop", 50),
                        "seg_multi_roi_enable": str(getattr(request, "multi_roi", False)).lower(),
                        "seg_multi_roi_max_components": getattr(request, "max_rois", 5),
                        # Object filtering
                        "seg_obj_filtering": str(getattr(request, "obj_filtering", False)).lower(),
                        "seg_min_z_slices": getattr(request, "min_z_slices", 4),
                        "seg_min_object_volume": getattr(request, "min_object_volume", 5000),
                        "seg_max_object_volume": getattr(request, "max_object_volume", 1000000),
                        # Merge detection
                        "seg_enable_merged": str(getattr(request, "do_merge_detection", True)).lower(),
                        "seg_merged_volume_threshold": getattr(request, "merged_volume_threshold", 2.0),
                        "seg_merged_z_peak_threshold": getattr(request, "merged_z_peak_threshold", 2),
                        "seg_merged_score_threshold": getattr(request, "merged_score_threshold", 0.4),
                        "seg_merged_smoothing_sigma": getattr(request, "merged_smoothing_sigma", 1.0),
                        "seg_merged_peak_height_ratio": getattr(request, "merged_peak_height_ratio", 0.15),
                        "seg_merged_peak_prominence_ratio": getattr(request, "merged_peak_prominence_ratio", 0.1),
                        "seg_merged_peak_distance": getattr(request, "merged_peak_distance", 4),
                        "seg_merged_padding": getattr(request, "merged_padding", "1,1,1"),
                        "seg_merged_min_overlap_ratio": getattr(request, "merged_min_overlap_ratio", 0.5),
                        "seg_save_merged_analysis": str(getattr(request, "save_merged_analysis", True)).lower(),
                        "seg_save_merged_crops": str(getattr(request, "save_merged_crops", True)).lower(),
                        "seg_reseg_batch_size": getattr(request, "reseg_batch_size", 16),
                        # Mask harmonization
                        "seg_relabel_mode": getattr(request, "relabel_mode", "cell_by_nuclei"),
                        "seg_boundary_mode": getattr(request, "boundary_mode", "none"),
                        "seg_keep_unmatched": str(getattr(request, "keep_unmatched", False)).lower(),
                        "seg_ensure_sequential": str(getattr(request, "ensure_sequential", True)).lower(),
                        # GPU precision
                        "seg_use_bfloat16": str(getattr(request, "use_bfloat16", False)).lower(),
                        # Model compilation
                        "seg_use_tensorrt": str(getattr(request, "use_tensorrt", True)).lower(),
                        "seg_tensorrt_exact": str(getattr(request, "tensorrt_exact", False)).lower(),
                        # Opt-in bounded-memory segmentation (empty = off)
                        "seg_memfix": request.memfix,
                        "seg_band_ram_gb": "" if request.band_ram_gb is None else str(request.band_ram_gb),
                        "seg_band_dir": request.band_dir,
                        "seg_ooc_ram_gb": "" if request.ooc_ram_gb is None else str(request.ooc_ram_gb),
                        "seg_ooc_dir": request.ooc_dir,
                        "seg_tile_grid": request.tile_grid,
                        "seg_tile_grid_halo": str(request.tile_grid_halo).lower(),
                        "seg_generate_performance_report": str(
                            getattr(request, "generate_performance_report", False)
                        ).lower(),
                        # Debug
                        "seg_debug_mode": str(getattr(request, "debug_mode", False)).lower(),
                        "seg_verbose_logging": str(getattr(request, "verbose_logging", True)).lower(),
                        "seg_save_preprocess_crops": str(getattr(request, "save_preprocess_crops", False)).lower(),
                        "seg_save_preprocess_seg_crops": str(
                            getattr(request, "save_preprocess_seg_crops", False)
                        ).lower(),
                        "seg_save_roi_visualization": str(getattr(request, "save_roi_visualization", False)).lower(),
                        "seg_save_roi_binary_mask": str(getattr(request, "save_roi_binary_mask", False)).lower(),
                        # Load from saved masks (skip Cellpose)
                        "seg_load_from_seg_crops": str(getattr(request, "load_from_seg_crops", False)).lower(),
                        # Fragment fixing
                        "seg_fix_fragments_before": str(getattr(request, "fix_fragments_before", False)).lower(),
                        "seg_fix_fragments_after": str(getattr(request, "fix_fragments_after", False)).lower(),
                        "seg_fragment_max_pct": str((getattr(request, "fragment_max_pct", 0.1) or 0.1) * 100),
                        # Nuclei preprocessing parameters for 2D stitched method
                        "seg_stitch_percentile_low": getattr(request, "nuclei_percentile_low", 1.0),
                        "seg_stitch_percentile_high": getattr(request, "nuclei_percentile_high", 90.0),
                        "seg_stitch_norm3d": str(getattr(request, "nuclei_norm3d", True)).lower(),
                        "seg_stitch_invert": str(getattr(request, "nuclei_invert", False)).lower(),
                        "seg_stitch_noise_floor_enable": str(
                            getattr(request, "nuclei_noise_floor_enable", False)
                        ).lower(),
                        # Nuclei preprocessing parameters for 3D flows method
                        "seg_flow_percentile_low": getattr(request, "nuclei_percentile_low", 1.0),
                        "seg_flow_percentile_high": getattr(request, "nuclei_percentile_high", 90.0),
                        "seg_flow_norm3d": str(getattr(request, "nuclei_norm3d", True)).lower(),
                        "seg_flow_invert": str(getattr(request, "nuclei_invert", False)).lower(),
                        "seg_flow_noise_floor_enable": str(
                            getattr(request, "nuclei_noise_floor_enable", False)
                        ).lower(),
                        # Cell preprocessing parameters for 2D stitched method
                        "seg_cell_stitch_percentile_low": getattr(request, "cell_percentile_low", 1.0),
                        "seg_cell_stitch_percentile_high": getattr(request, "cell_percentile_high", 90.0),
                        "seg_cell_stitch_norm3d": str(getattr(request, "cell_norm3d", True)).lower(),
                        "seg_cell_stitch_invert": str(getattr(request, "cell_invert", False)).lower(),
                        "seg_cell_stitch_noise_floor_enable": str(
                            getattr(request, "cell_noise_floor_enable", False)
                        ).lower(),
                        # Cell preprocessing parameters for 3D flows method
                        "seg_cell_flow_percentile_low": getattr(request, "cell_percentile_low", 1.0),
                        "seg_cell_flow_percentile_high": getattr(request, "cell_percentile_high", 90.0),
                        "seg_cell_flow_norm3d": str(getattr(request, "cell_norm3d", True)).lower(),
                        "seg_cell_flow_invert": str(getattr(request, "cell_invert", False)).lower(),
                        "seg_cell_flow_noise_floor_enable": str(
                            getattr(request, "cell_noise_floor_enable", False)
                        ).lower(),
                    }

                    # Merge extra_params (full CSV) under seg_params (request overrides)
                    if getattr(request, "extra_params", None):
                        merged_params = dict(request.extra_params)
                        merged_params.update(seg_params)
                        seg_params = merged_params

                    # Fail fast on static config problems ONCE before the
                    # orchestrator's per-timepoint loop (Issue #241).
                    from .segmentation.orchestrator import (
                        validate_segmentation_config,
                    )

                    validate_segmentation_config(seg_params, request.input_path)
                    assert request.use_3d is not None  # resolved from nuclei_method in __post_init__

                    # The existing run_segmentation_pipeline function
                    seg_result = _run_segmentation(
                        input_path=request.input_path,
                        output_dir=masks_dir,  # Save directly to scene-specific folder
                        channel=request.channel,
                        model_type=request.model_type,
                        diameter=request.diameter,
                        flow_threshold=request.flow_threshold,
                        cellprob_threshold=request.cellprob_threshold,
                        min_size=request.min_size,
                        use_gpu=request.use_gpu,
                        use_3d=request.use_3d,
                        progress_callback=adapted_progress,
                        params=seg_params,
                        nuclei_input_override=getattr(request, "nuclei_input_override", None),
                        cyto_input_override=getattr(request, "cyto_input_override", None),
                        gpu_scheduler=gpu_scheduler,
                        model_cache=model_cache,
                    )

                    # Extract results from orchestrator output
                    if isinstance(seg_result, dict):
                        num_objects = seg_result.get("total_objects", 0)
                        num_timepoints = seg_result.get("num_timepoints", 0)
                        objects_per_timepoint = seg_result.get("objects_per_timepoint", {})

                except ImportError:
                    # Fallback if orchestrator not available
                    log.warning("Segmentation orchestrator not available, using placeholder")
                    if progress_callback:
                        progress_callback("segmentation", 1, 1, "Segmentation complete (placeholder)")

                except Exception as seg_error:
                    raise RuntimeError(f"Segmentation failed: {seg_error}") from seg_error

                # Mark segmentation step as completed
                run_logger.complete_step(
                    "segmentation",
                    metadata={
                        "num_objects": num_objects,
                        "num_timepoints": num_timepoints,
                        "num_files": len(image_files),
                    },
                )

                result = SegmentationResult(
                    analysis_id=request.analysis_id,
                    run_id=request.run_id,
                    success=True,
                    masks_dir=masks_dir,
                    num_objects=num_objects,
                    num_timepoints=num_timepoints,
                    objects_per_timepoint=objects_per_timepoint,
                    artifacts=artifacts,
                    summary_metrics={
                        "model_type": request.model_type,
                        "use_gpu": request.use_gpu,
                        "use_3d": request.use_3d,
                        "num_files": len(image_files),
                        # what was in force, incl. a BFS_SEG_MEMFIX override of request.memfix
                        "seg_memfix": memfix.describe(),
                        "seg_tile_grid": request.tile_grid,
                        "seg_tile_grid_halo": request.tile_grid_halo,
                    },
                    started_at=started_at,
                    completed_at=datetime.now().isoformat(),
                    duration_seconds=time.perf_counter() - start_time,
                )

                # Mark run as completed (only if not part of pipeline)
                if not is_pipeline_run:
                    run_logger.complete_run()

        except Exception as e:
            log.error(f"Segmentation failed: {e}")
            # Mark step and run as failed
            run_logger.fail_step("segmentation", str(e))
            if not is_pipeline_run:
                run_logger.fail_run(str(e))

            result = SegmentationResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=False,
                error_message=str(e),
                started_at=started_at,
                completed_at=datetime.now().isoformat(),
                duration_seconds=time.perf_counter() - start_time,
            )

    # Complete processing log with runtime data
    _complete_processing_log(_processing_log_path, result.duration_seconds, result)

    # Write manifest
    result.manifest_path = _write_manifest(request, result)

    return result


def _warn_if_gpu_unavailable(request: TrainingRequest | LabelFreeTrainingRequest, log: Any) -> None:
    """Warn (don't fail) when GPU training is requested but no CUDA device is visible.

    Cellpose fine-tuning is impractically slow on CPU, so surface a clear heads-up rather
    than letting a multi-hour CPU run start silently.
    """
    if not getattr(request, "use_gpu", True):
        log.warning("Training requested with use_gpu=False; cellpose fine-tuning on CPU is very slow.")
        return
    try:
        # Probe with PyTorch, NOT bfs2.utils.gpu_scheduler: the latter imports CuPy, and a
        # CuPy import in the training process triggers the Windows+Blackwell cuBLAS conflict
        # that breaks Cellpose 4.2.x training (see warmup_cublas_before_cupy). Keep the whole
        # `bfs train` process CuPy-free.
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() <= 0:
            log.warning("use_gpu=True but no GPU is visible; cellpose training will fall back to CPU and be very slow.")
    except Exception as e:  # pragma: no cover - detection is best-effort
        log.debug("GPU availability check skipped: %s", e)


def run_training(
    request: TrainingRequest,
    progress_callback: ProgressCallbackType = None,
    output_callback: OutputCallbackType = None,
) -> TrainingResult:
    """
    Fine-tune a custom Cellpose model from BFS 3D masks.

    Source (image, mask) volumes are pooled across ``request.dataset_dirs``, sliced
    into 2D crops (YX/YZ/XZ planes), and used to fine-tune ``request.base_model`` via
    ``cellpose.train.train_seg``. A held-out split is evaluated with average
    precision. The saved model can be passed back to a SegmentationRequest as a
    custom nuclei/cell model.

    Args:
        request: TrainingRequest with dataset dirs and hyperparameters.
        progress_callback: Optional callback for progress updates.
        output_callback: Optional callback for log messages.

    Returns:
        TrainingResult with the model path, loss curves and evaluation metrics.
    """
    from .training.trainer import warmup_cublas_before_cupy
    from .utils.context import context_scope
    from .utils.run_logger import get_run_logger

    # Initialize PyTorch's cuBLAS handles BEFORE anything imports CuPy (the GPU-probe
    # in _warn_if_gpu_unavailable is the first CuPy importer). On Windows + Blackwell
    # GPUs, importing CuPy after the cpsam model load makes PyTorch's batched
    # cublasSgemm (Cellpose 4.2.x's torchvision augmentation bmm) fail with
    # CUBLAS_STATUS_NOT_INITIALIZED; warming PyTorch's cuBLAS first avoids the clash.
    warmup_cublas_before_cupy(request.gpu_device, request.use_gpu)

    log = _get_logger()
    started_at = datetime.now().isoformat()
    start_time = time.perf_counter()

    run_logger = get_run_logger()
    is_pipeline_run = run_logger.has_active_run()
    if not is_pipeline_run:
        run_logger.start_run(
            run_id=request.run_id,
            analysis_id=request.analysis_id,
            output_dir=request.output_dir,
            input_file=",".join(str(d) for d in request.dataset_dirs),
            config_csv_path=_get_config_csv_path(request),
        )

    with context_scope(run_id=request.run_id, analysis_id=request.analysis_id, stage="training"):
        log.info(
            "Starting training: compartment=%s base_model=%s dataset_dirs=%s",
            request.compartment,
            request.base_model,
            [str(d) for d in request.dataset_dirs],
        )
        _warn_if_gpu_unavailable(request, log)
        _processing_log_path = _write_processing_log(request, "training")
        run_logger.start_step("training")

        try:
            from .training.trainer import finetune, prepare_staging

            output_root = request.output_dir / "training" / request.model_name
            output_root.mkdir(parents=True, exist_ok=True)

            # Resolve voxel_z_um (auto-detect from processing_parameters.csv) BEFORE
            # recording the command so the txt logs the value actually used, not 0.0.
            from .training.reporting import write_training_command
            from .training.trainer import _discover_voxel_z_um

            if not getattr(request, "voxel_z_um", 0.0):
                request.voxel_z_um = _discover_voxel_z_um(request.dataset_dirs)

            # Always record the exact headless command that produced this model so the
            # model and its training recipe stay linked (even for dry runs / failures).
            command_txt = write_training_command(request, output_root / "training_command.txt")

            if progress_callback:
                progress_callback("training", 0, 3, "staging dataset")
            staging = prepare_staging(request, output_root)
            log.info(
                "Staged %d train / %d test slice(s) from %d source volume(s).",
                staging.n_train_slices,
                staging.n_test_slices,
                staging.n_source_volumes,
            )
            if staging.n_train_slices == 0:
                raise RuntimeError(
                    "No training slices were produced. Check that masks contain objects "
                    "and that anisotropy/plane settings are correct."
                )

            if request.dry_run:
                outcome = None
            else:
                if progress_callback:
                    progress_callback("training", 1, 3, "fine-tuning")
                outcome = finetune(request, staging, output_root)

            artifacts = ArtifactManifest()
            artifacts.add_artifact("training_command", command_txt)
            if staging.training_set_csv:
                artifacts.add_artifact("training_set", staging.training_set_csv)
            if outcome is not None:
                from .training.reporting import plot_eval_metrics, write_eval_metrics_csv

                artifacts.add_artifact("model", outcome.model_path)
                if outcome.loss_curve_path:
                    artifacts.add_artifact("loss_curve", outcome.loss_curve_path)
                # Always write the eval-metrics CSV (header-only if empty) so every run
                # leaves a validation record on disk; only plot when there are metrics.
                eval_csv = write_eval_metrics_csv(outcome.eval_metrics, output_root / "eval_metrics.csv")
                artifacts.add_artifact("eval_metrics", eval_csv)
                if outcome.eval_metrics:
                    eval_plot = plot_eval_metrics(outcome.eval_metrics, output_root / "eval_metrics.png")
                    if eval_plot:
                        artifacts.add_artifact("eval_plot", eval_plot)
                if outcome.volumetric_eval_csv:
                    artifacts.add_artifact("volumetric_object_eval", outcome.volumetric_eval_csv)
                for i, plot_path in enumerate(outcome.volumetric_plots):
                    artifacts.add_artifact(f"volumetric_plot_{i}", plot_path)

            if progress_callback:
                progress_callback("training", 3, 3, "done")

            run_logger.complete_step(
                "training",
                metadata={
                    "n_source_volumes": staging.n_source_volumes,
                    "n_train_slices": staging.n_train_slices,
                    "n_test_slices": staging.n_test_slices,
                },
            )

            result = TrainingResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=True,
                model_path=outcome.model_path if outcome else None,
                compartment=request.compartment,
                base_model=request.base_model,
                n_source_volumes=staging.n_source_volumes,
                n_train_samples=staging.n_train_slices,
                n_test_samples=staging.n_test_slices,
                train_losses=outcome.train_losses if outcome else [],
                test_losses=outcome.test_losses if outcome else [],
                loss_curve_path=outcome.loss_curve_path if outcome else None,
                eval_metrics=outcome.eval_metrics if outcome else {},
                artifacts=artifacts,
                summary_metrics={
                    "n_train_volumes": staging.n_train_volumes,
                    "n_test_volumes": staging.n_test_volumes,
                },
                started_at=started_at,
                completed_at=datetime.now().isoformat(),
                duration_seconds=time.perf_counter() - start_time,
            )

            if not is_pipeline_run:
                run_logger.complete_run()

        except Exception as e:
            log.error(f"Training failed: {e}")
            run_logger.fail_step("training", str(e))
            if not is_pipeline_run:
                run_logger.fail_run(str(e))

            result = TrainingResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=False,
                error_message=str(e),
                started_at=started_at,
                completed_at=datetime.now().isoformat(),
                duration_seconds=time.perf_counter() - start_time,
            )

    _complete_processing_log(_processing_log_path, result.duration_seconds, result)
    result.manifest_path = _write_manifest(request, result)
    return result


def _run_labelfree_seg_eval(request, staging, output_root, artifacts, log) -> None:  # pragma: no cover - GPU
    """Run the segmentation-based label-free eval; best-effort (never fails the run).

    Thin adapter over :func:`bfs2.training.labelfree_seg_eval.run_training_seg_eval` (shared
    with the selection sweep so every candidate gets the same held-out validation bundle).
    """
    from .training.labelfree_seg_eval import run_training_seg_eval

    run_training_seg_eval(request, staging, output_root, artifacts=artifacts, log=log)


def run_labelfree_training(
    request: LabelFreeTrainingRequest,
    progress_callback: ProgressCallbackType = None,
    output_callback: OutputCallbackType = None,
) -> LabelFreeTrainingResult:
    """
    Fine-tune a label-free (brightfield -> fluorescence) model from BFS volumes.

    Source ``(input, target)`` volume pairs are pooled across ``request.dataset_dirs``,
    split at the volume level, and used to fine-tune the backbone reconstructed from
    ``request.base_ckpt`` (a released label-free checkpoint, e.g. ``acm_v2`` for cells or
    ``anm`` for nuclei). The architecture, patch size and head are read from the
    checkpoint itself — no hydra ``config.yaml`` required. The trained model is written
    as ``<model_name>_epoch<NNN>.ckpt`` + ``config.yaml`` and drops directly into the label-free
    preprocessing inference path.

    Args:
        request: LabelFreeTrainingRequest with dataset dirs, base checkpoint and hyperparameters.
        progress_callback: Optional callback for progress updates.
        output_callback: Optional callback for log messages.

    Returns:
        LabelFreeTrainingResult with the model directory, loss curves and regression metrics.
    """
    from .utils.context import context_scope
    from .utils.run_logger import get_run_logger

    log = _get_logger()
    started_at = datetime.now().isoformat()
    start_time = time.perf_counter()

    run_logger = get_run_logger()
    is_pipeline_run = run_logger.has_active_run()
    if not is_pipeline_run:
        run_logger.start_run(
            run_id=request.run_id,
            analysis_id=request.analysis_id,
            output_dir=request.output_dir,
            input_file=",".join(str(d) for d in request.dataset_dirs),
            config_csv_path=_get_config_csv_path(request),
        )

    with context_scope(run_id=request.run_id, analysis_id=request.analysis_id, stage="labelfree_training"):
        # Escape CR/LF in user-controlled paths so they can't forge extra log lines.
        _safe_ckpt = str(request.base_ckpt).replace("\r", "\\r").replace("\n", "\\n")
        _safe_dirs = [str(d).replace("\r", "\\r").replace("\n", "\\n") for d in request.dataset_dirs]
        log.info(
            "Starting label-free training: base_model=%s base_ckpt=%s dataset_dirs=%s",
            request.base_model,
            _safe_ckpt,
            _safe_dirs,
        )
        _warn_if_gpu_unavailable(request, log)
        _processing_log_path = _write_processing_log(request, "labelfree_training")
        run_logger.start_step("labelfree_training")

        try:
            from .training.labelfree_trainer import finetune_labelfree, prepare_lf_staging

            output_root = request.output_dir / "training" / request.model_name
            output_root.mkdir(parents=True, exist_ok=True)

            if progress_callback:
                progress_callback("labelfree_training", 0, 3, "staging dataset")
            staging = prepare_lf_staging(request, output_root)
            log.info(
                "Staged %d train / %d test volume(s) from %d source volume(s).",
                len(staging.train_pairs),
                len(staging.test_pairs),
                staging.n_source_volumes,
            )
            if not staging.train_pairs:
                raise RuntimeError(
                    "No training volumes were produced. Check input_suffix/target_suffix and dataset_dirs."
                )

            artifacts = ArtifactManifest()
            if staging.training_set_csv:
                artifacts.add_artifact("training_set", staging.training_set_csv)

            # Write the recipe record (recipe.md + recipe.txt + run.sh) BEFORE training so the
            # run is documented from the start — it survives a long or interrupted fine-tune
            # and is reproducible outside this environment. Built from the request, not the outcome.
            from .training.labelfree_recipe import export_training_recipe

            recipe_path = export_training_recipe(request, output_root, extra={"timestamp": started_at})
            artifacts.add_artifact("recipe", recipe_path)
            recipe_txt = output_root / "recipe.txt"
            if recipe_txt.exists():
                artifacts.add_artifact("recipe_txt", recipe_txt)
            run_script = output_root / "run.sh"
            if run_script.exists():
                artifacts.add_artifact("run_script", run_script)

            if request.dry_run:
                outcome = None
            else:
                if progress_callback:
                    progress_callback("labelfree_training", 1, 3, "fine-tuning")
                outcome = finetune_labelfree(request, staging, output_root)

            if outcome is not None:
                artifacts.add_artifact("model", outcome.model_path)
                if outcome.loss_curve_path:
                    artifacts.add_artifact("loss_curve", outcome.loss_curve_path)
                if outcome.eval_metrics:
                    from .training.labelfree_eval import write_regression_metrics_csv

                    eval_csv = write_regression_metrics_csv(outcome.eval_metrics, output_root / "eval_metrics.csv")
                    artifacts.add_artifact("eval_metrics", eval_csv)
                z_csv = output_root / "z_profile.csv"
                if z_csv.exists():
                    artifacts.add_artifact("z_profile", z_csv)
                z_png = output_root / "z_profile.png"
                if z_png.exists():
                    artifacts.add_artifact("z_profile_plot", z_png)

                # Training run report (stacks/crops/oversampling/plateau/early-stop) + snapshots.
                if outcome.report_md_path:
                    artifacts.add_artifact("training_report", outcome.report_md_path)
                if outcome.report_json_path:
                    artifacts.add_artifact("training_report_json", outcome.report_json_path)
                if outcome.snapshots_dir:
                    artifacts.add_artifact("snapshots", outcome.snapshots_dir)

                # Segmentation-based eval: synthesize nuclei from BF with the trained model,
                # segment with the project's Cellpose model, benchmark vs ground-truth masks.
                _run_labelfree_seg_eval(request, staging, output_root, artifacts, log)

            if progress_callback:
                progress_callback("labelfree_training", 3, 3, "done")

            run_logger.complete_step(
                "labelfree_training",
                metadata={
                    "n_source_volumes": staging.n_source_volumes,
                    "n_train_volumes": len(staging.train_pairs),
                    "n_test_volumes": len(staging.test_pairs),
                },
            )

            result = LabelFreeTrainingResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=True,
                model_path=outcome.model_path if outcome else None,
                base_model=request.base_model,
                base_ckpt=request.base_ckpt,
                n_source_volumes=staging.n_source_volumes,
                n_train_samples=len(staging.train_pairs),
                n_test_samples=len(staging.test_pairs),
                train_losses=outcome.train_losses if outcome else [],
                test_losses=outcome.test_losses if outcome else [],
                loss_curve_path=outcome.loss_curve_path if outcome else None,
                eval_metrics=outcome.eval_metrics if outcome else {},
                artifacts=artifacts,
                started_at=started_at,
                completed_at=datetime.now().isoformat(),
                duration_seconds=time.perf_counter() - start_time,
            )

            if not is_pipeline_run:
                run_logger.complete_run()

        except Exception as e:
            log.error(f"Label-free training failed: {e}")
            run_logger.fail_step("labelfree_training", str(e))
            if not is_pipeline_run:
                run_logger.fail_run(str(e))

            result = LabelFreeTrainingResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=False,
                error_message=str(e),
                started_at=started_at,
                completed_at=datetime.now().isoformat(),
                duration_seconds=time.perf_counter() - start_time,
            )

    _complete_processing_log(_processing_log_path, result.duration_seconds, result)
    result.manifest_path = _write_manifest(request, result)
    return result


def run_labelfree_selection(
    request: LabelFreeTrainingRequest,
    candidates: list[dict],
    gpu_devices: list[int] | None = None,
    criterion: str = "pearson",
):
    """
    Compare label-free base models by fine-tuning each candidate and ranking them.

    The analog of the Cellpose cpsam/cpsam_v2/dino comparison: each candidate
    ``{"name", "base_ckpt", "from_scratch"}`` is fine-tuned with the same recipe on the
    same volume-level split, then ranked by held-out regression quality (default:
    highest Pearson, tie-break SSIM then MSE). Writes ``model_selection.csv`` + a plot
    under ``<output_dir>/training/<model_name>_selection/`` and returns the ranked
    DataFrame.

    Args:
        request: Base training request (shared recipe/data source for every candidate).
        candidates: List of ``{"name", "base_ckpt", "from_scratch"}`` dicts.
        gpu_devices: GPU indices to distribute candidate runs across (round-robin).
        criterion: Primary ranking metric (default ``"pearson"``).

    Returns:
        pandas.DataFrame ranked across candidates (also written to model_selection.csv).
    """
    from .training.labelfree_sweep import run_labelfree_selection as _run_selection
    from .training.labelfree_sweep import write_selection_report
    from .utils.context import context_scope

    log = _get_logger()
    output_root = request.output_dir / "training" / f"{request.model_name}_selection"
    output_root.mkdir(parents=True, exist_ok=True)

    with context_scope(run_id=request.run_id, analysis_id=request.analysis_id, stage="labelfree_selection"):
        log.info("Label-free model selection: %d candidate(s) -> %s", len(candidates), output_root)
        df = _run_selection(request, candidates, output_root, gpu_devices=gpu_devices, criterion=criterion)
        csv_path, plot_path = write_selection_report(df, output_root)
        log.info("Wrote model selection report: %s%s", csv_path, f" (+ {plot_path})" if plot_path else "")
    return df


def _intensity_images_for(request, mask_files) -> dict[str, Path]:
    """Mask path -> intensity volume for the tracker's appearance term ({} = term off).

    Uses ``intensity_image_folder`` when set, else the project's preprocessed folder the
    masks were segmented from. Missing images are not an error: the term is a refinement,
    and without images tracking is exactly what it was.
    """
    from .tracking.file_utils import default_intensity_image_folder, match_intensity_images

    log = _get_logger()
    if float(getattr(request, "appearance_weight", 0.03) or 0.0) <= 0:
        return {}
    explicit = str(getattr(request, "intensity_image_folder", "") or "").strip()
    folder = Path(explicit) if explicit else default_intensity_image_folder(request.masks_dir)
    if folder is None or not folder.is_dir():
        if explicit:
            log.warning("[appearance] intensity_image_folder %r is not a readable directory; term off", explicit)
        else:
            log.info("[appearance] no intensity images found for %s; tracking on masks alone", request.masks_dir)
        return {}
    matches = match_intensity_images(mask_files, folder)
    log.info("[appearance] matched %d of %d masks to intensity images in %s", len(matches), len(mask_files), folder)
    return matches


def _group_tracks_json(tracks_dir, group_result):
    """This group's tracking_data.json, or None. Scoped to the POSITION, never json_paths[0].

    Every plan below is keyed by timepoint and by segmentation LABEL id, both of which
    denote different objects in a different position -- so a plan built from one group
    and applied to another erases or merges whatever labels happen to share those ids.
    """
    from pathlib import Path as _Path

    written_dir = group_result.get("position_output_dir")
    if written_dir:
        candidate = _Path(written_dir) / "tracking_data.json"
    else:
        position = group_result.get("position", "")
        channel = group_result.get("channel", "")
        candidate = _Path(tracks_dir) / f"{position}_{channel}" / "tracking_data.json"
    return candidate if candidate.exists() else None


def _bead_image_folder(request) -> tuple[Path | None, str]:
    from .tracking.file_utils import resolve_bead_image_folder

    return resolve_bead_image_folder(
        str(getattr(request, "bead_image_folder", "") or ""),
        str(getattr(request, "intensity_image_folder", "") or ""),
        request.masks_dir,
    )


def bead_filter_problem(request) -> str | None:
    """What stops the bead filter from running, in words a user can act on; None when it can.

    The switch (``track_bead_filter``) says the sample contains fiducial beads. Two things
    must then be known: the intensity volumes (resolved automatically, see
    ``resolve_bead_image_folder``) and the brightness that marks a bead. The latter stays a
    user value: it is an absolute p99 in the units of the preprocessed volumes, set by the
    camera, the dye and the denoise rescale, and a ratio to the frame median -- the only
    data-derived form tried -- missed 17% of the beads on the AICS61 series.
    """
    if float(getattr(request, "bead_min_intensity", 0.0) or 0.0) <= 0:
        return (
            "track_bead_min_intensity is 0: set the p99 intensity at or above which an object can be "
            "a bead, in the units of the preprocessed volumes (48000 on the AICS61 lattice denoised "
            "volumes, where beads measure 51-56k and interphase nuclei stay below ~37k)"
        )
    folder, problem = _bead_image_folder(request)
    if folder is None:
        return problem
    from .tracking.file_utils import intensity_volumes_in

    if not intensity_volumes_in(folder):
        return f"{folder} holds no intensity volumes (*.tif), in itself or in its scene folders"
    return None


def _bead_targets_for_group(tracks_dir, group_result, group_params, request):
    """Bead detections to erase, from this group's own tracks.

    A bead is a fixed marker: long-lived, nearly stationary, bright and small throughout.
    Duration of a bright+small RUN is NOT sufficient -- annotated anaphase nuclei stayed
    bright and small for up to 6 frames. Needs the intensity volumes, which tracking does
    not otherwise read, so an unreadable folder skips rather than guesses.
    """
    import json as _json

    from .config.voxel_sampling import resolve_voxel_sampling
    from .tracking.bead_filter import (
        BEAD_FIDUCIAL_MAX_DRIFT_UM,
        BEAD_FIDUCIAL_MIN_NUCLEUS_DIST_UM,
        BEAD_KEEP_FIDUCIALS,
        bead_candidate_labels,
        measure_bead_like_candidates,
        plan_bead_removals,
    )
    from .tracking.file_utils import (
        extract_timepoint_from_filename,
        find_mask_files,
        group_files_by_position_and_channel,
        intensity_volumes_in,
    )

    log = _get_logger()
    problem = bead_filter_problem(request)
    if problem:
        log.warning("[bead-filter] %s; skipping", problem)
        return {}
    min_intensity = float(getattr(request, "bead_min_intensity", 0.0) or 0.0)
    folder, source = _bead_image_folder(request)
    if folder is None:  # unreachable: bead_filter_problem said it resolves
        return {}
    log.info("[bead-filter] intensity volumes from %s (%s)", folder, source)
    json_path = _group_tracks_json(tracks_dir, group_result)
    if json_path is None:
        log.warning("[bead-filter] no tracking_data.json for this group; skipping")
        return {}
    try:
        voxel_xy_um, voxel_z_um, _ = resolve_voxel_sampling(group_params)
    except ValueError as exc:
        log.warning("[bead-filter] needs voxel sizes to convert um^3 thresholds: %s", exc)
        return {}

    # This group's OWN masks, grouped exactly as the orchestrator grouped them. find_mask_files
    # recurses across every position folder, and a dict keyed on timepoint alone kept whichever
    # position sorted last -- so on a multi-position run every group was measured on that one
    # position's masks.
    key = (str(group_result.get("position")), str(group_result.get("channel")))
    mask_groups = group_files_by_position_and_channel(
        find_mask_files(Path(request.masks_dir), pattern="*_cp_masks.tif*")
    )
    masks_by_tp = {int(tp): Path(path) for path, tp in mask_groups.get(key, [])}
    image_files = intensity_volumes_in(folder)
    image_groups = group_files_by_position_and_channel(image_files)
    if len(image_groups) > 1:
        if key not in image_groups:
            log.warning(
                "[bead-filter] bead_image_folder holds %d position/channel groups and none is %s; skipping",
                len(image_groups),
                key,
            )
            return {}
        images_by_tp = {int(tp): Path(path) for path, tp in image_groups[key]}
    elif (
        len(image_groups) == 1 and len({pos for pos, _ch in mask_groups}) > 1 and next(iter(image_groups))[0] != key[0]
    ):
        # A multi-position run and a folder holding ONE other position's volumes: applying it
        # to every group would judge this position's labels on another scene's intensities.
        # (A single-position run keeps the fallback: its preprocessed volumes are routinely
        # named after the stage folder, not the mask stem, so the position never matches.)
        log.warning(
            "[bead-filter] bead_image_folder holds only position %r but this run has several positions; skipping %s",
            next(iter(image_groups))[0],
            key,
        )
        return {}
    else:
        # One group in a single-position run, or no parsed group: the folder is this group's.
        images_by_tp = {}
        for path in image_files:
            tp = extract_timepoint_from_filename(path.name)
            if tp is not None:
                images_by_tp[int(tp)] = path
    timepoints = sorted(set(masks_by_tp) & set(images_by_tp))
    if not timepoints:
        log.warning(
            "[bead-filter] no timepoint has both a mask and an intensity volume (%d masks, %d images); skipping",
            len(masks_by_tp),
            len(images_by_tp),
        )
        return {}

    tracks = _json.loads(json_path.read_text())["tracks"]
    voxel_volume_um3 = voxel_xy_um * voxel_xy_um * voxel_z_um
    bead_max_um3 = float(getattr(request, "bead_max_um3", 600.0) or 600.0)
    # Measure only what the plan can use. Every track rule in plan_bead_removals is a
    # necessary condition readable from the tracks, so a label outside these candidates can
    # never be dropped whatever its intensity, and the plan is identical. Reading every
    # volume in full cost 13.7 min of a 72 min run on the AICS61 series for ~6 candidates
    # per frame out of ~150.
    candidates = bead_candidate_labels(
        tracks,  # the SAME tracks plan_bead_removals sees, so both apply identical track rules
        voxel_volume_um3,
        max_volume_um3=bead_max_um3,
        min_track_frames=int(getattr(request, "bead_min_track_frames", 10) or 10),
        max_motion_um=float(getattr(request, "bead_max_motion_um", 2.5) or 2.5),
        voxel_um=voxel_xy_um,
    )
    candidates = {tp: c for tp, c in candidates.items() if tp in masks_by_tp and tp in images_by_tp}
    log.info(
        "[bead-filter] measuring p99 intensity for %d candidate detection(s) over %d frame(s)",
        sum(len(c) for c in candidates.values()),
        len(candidates),
    )
    # Divisions that are a nucleus shedding a bead it had fused with: one child bead-bright,
    # the other dim. Measured here because only this planner reads the intensity volumes;
    # applied after division recovery in pass 2.
    from .tracking.bead_filter import (
        BEAD_SPLIT_WINDOW,
        bead_lineage_candidates,
        division_children,
        plan_bead_hidden_lineage,
        plan_bead_split_divisions,
    )

    by_tp: dict[int, dict[int, tuple[tuple[float, ...], int]]] = {}
    for heads in division_children(tracks, BEAD_SPLIT_WINDOW).values():
        for d in (d for h in heads for d in h):
            tp = int(d["timepoint"])
            if tp in masks_by_tp and tp in images_by_tp:
                by_tp.setdefault(tp, {})[int(d["label_id"])] = (
                    tuple(float(c) for c in d["centroid"][:3]),
                    int(d["area"]),
                )
    # ...and the lineage a bead hid (a handoff, or a division with a bead-fused daughter).
    scale_um = (voxel_z_um, voxel_xy_um, voxel_xy_um)
    for tp, labels in bead_lineage_candidates(tracks, scale_um).items():
        if tp in masks_by_tp and tp in images_by_tp:
            by_tp.setdefault(tp, {}).update(labels)
    # All of it in the same sweep as the bead candidates: one read of each frame.
    # Pass 1 measured every label of the frames it read; a frame counts only when the planner
    # would read the very same mask and image files.
    sources = group_result.get("percentile_sources") or {}
    known = {
        tp: p
        for tp, p in (group_result.get("label_percentiles") or {}).items()
        if tp in sources
        and tp in masks_by_tp
        and tp in images_by_tp
        and all(
            Path(a).resolve() == Path(b).resolve()
            for a, b in zip(sources[tp], (masks_by_tp[tp], images_by_tp[tp]), strict=True)
        )
    }
    if known:
        log.info("[bead-filter] %d of %d frame(s) measured while tracking", len(known), len(timepoints))
    child_p99: dict[tuple[int, int], float | None] = {}
    bead_like = measure_bead_like_candidates(
        candidates,
        lambda tp: masks_by_tp.get(tp),
        lambda tp: images_by_tp.get(tp),
        voxel_volume_um3,
        min_intensity=min_intensity,
        max_volume_um3=bead_max_um3,
        percentile_labels=by_tp,
        percentiles_out=child_p99,
        known_percentiles=known,
    )
    bead_split = plan_bead_split_divisions(
        tracks, child_p99, min_intensity=min_intensity, voxel_volume_um3=voxel_volume_um3, max_volume_um3=bead_max_um3
    )
    group_params["_bead_split_children"] = bead_split
    hidden = plan_bead_hidden_lineage(
        tracks,
        child_p99,
        min_intensity=min_intensity,
        scale_um=scale_um,
        voxel_volume_um3=voxel_volume_um3,
        max_volume_um3=bead_max_um3,
    )
    group_params["_bead_hidden_lineage"] = hidden
    log.info(
        "[bead-filter] %d handoff(s) and %d division(s) hidden by a bead",
        sum(e["kind"] == "handoff" for e in hidden),
        sum(e["kind"] == "division" for e in hidden),
    )
    log.info(
        "[bead-filter] %d division(s) are a bead separating from a nucleus (of %d measured)",
        sum(len(v) for v in bead_split.values()),
        len(division_children(tracks)),
    )

    fiducials: list = []
    fiducial_labels: dict[int, set[int]] = {}
    targets = plan_bead_removals(
        tracks,
        bead_like,
        min_run=int(getattr(request, "bead_min_run", 3) or 3),
        min_track_frames=int(getattr(request, "bead_min_track_frames", 10) or 10),
        max_motion_um=float(getattr(request, "bead_max_motion_um", 2.5) or 2.5),
        voxel_um=voxel_xy_um,
        keep_fiducials=int(getattr(request, "bead_keep_fiducials", BEAD_KEEP_FIDUCIALS) or 0),
        fiducial_max_drift_um=float(
            getattr(request, "bead_fiducial_max_drift_um", BEAD_FIDUCIAL_MAX_DRIFT_UM) or BEAD_FIDUCIAL_MAX_DRIFT_UM
        ),
        fiducial_min_nucleus_dist_um=float(
            getattr(request, "bead_fiducial_min_nucleus_dist_um", BEAD_FIDUCIAL_MIN_NUCLEUS_DIST_UM)
            or BEAD_FIDUCIAL_MIN_NUCLEUS_DIST_UM
        ),
        fiducials_out=fiducials,
        fiducial_labels_out=fiducial_labels,
    )
    # Retention works by LEAVING these detections in the mask, so they are tracked again in
    # the second pass and come back with different track ids -- the first-pass ids above are
    # useless downstream. The segmentation label is the only handle that survives, so the
    # statistics writer excludes fiducials by (timepoint, label id), not by track.
    group_params["_bead_fiducial_labels"] = {int(tp): set(labels) for tp, labels in fiducial_labels.items()}
    group_params["_bead_fiducial_first_pass_track_ids"] = [str(t) for t in fiducials]
    log.info(
        "[bead-filter] %d bead detection(s) over %d timepoint(s); %d fiducial(s) retained for drift correction %s",
        sum(len(v) for v in targets.values()),
        len(targets),
        len(fiducials),
        [str(t) for t in fiducials],
    )
    return targets


def _rejoin_targets_for_group(tracks_dir, group_result, group_params, request):
    """Survivors of a prophase shatter, from this group's own tracks."""
    import json as _json

    import numpy as np

    from .config.voxel_sampling import resolve_voxel_sampling
    from .tracking.fragment_rejoin import plan_fragment_rejoins, plan_split_rejoins

    log = _get_logger()
    json_path = _group_tracks_json(tracks_dir, group_result)
    if json_path is None:
        log.warning("[fragment-rejoin] no tracking_data.json for this group; skipping")
        return {}
    try:
        voxel_xy_um, voxel_z_um, _ = resolve_voxel_sampling(group_params)
    except ValueError as exc:
        log.warning("[fragment-rejoin] needs voxel sizes: %s", exc)
        return {}
    tracks = _json.loads(json_path.read_text())["tracks"]
    targets = plan_fragment_rejoins(tracks)
    # Nuclei the segmentation split for a few frames and that re-formed afterwards. Joined
    # in the mask by the same applier, before the shard rejoin reads the frame.
    unions = plan_split_rejoins(tracks)
    group_params["_rejoin_unions"] = unions
    if unions:
        log.info(
            "[fragment-rejoin] %d split nucleus(es) to re-join over %d timepoint(s)",
            sum(len(g) for g in unions.values()),
            len(unions),
        )
        for tp in unions:
            targets.setdefault(tp, set())
    if not targets:
        return {}

    # The applier needs what the tracker measured in the PREVIOUS frame (a shatter loses
    # volume, a division conserves it) and the population median (what counts as a shard).
    previous_volumes: dict[int, dict[int, float]] = {}
    all_volumes: list[float] = []
    for entries in tracks.values():
        for entry in entries:
            volume = float(entry.get("volume_um3") or 0.0)
            previous_volumes.setdefault(int(entry["timepoint"]), {})[int(entry["label_id"])] = volume
            if volume > 0:
                all_volumes.append(volume)
    group_params["_rejoin_previous_volumes"] = previous_volumes
    group_params["_rejoin_median_volume_um3"] = float(np.median(all_volumes)) if all_volumes else 0.0
    group_params["_voxel_volume_um3"] = voxel_xy_um * voxel_xy_um * voxel_z_um
    log.info(
        "[fragment-rejoin] %d shattered nucleus(es) over %d timepoint(s)",
        sum(len(v) for v in targets.values()),
        len(targets),
    )
    return targets


def _own_median_ratio(request) -> float:
    """The own-median guard's ratio, with an explicit 0 preserved as "disabled".

    ``value or default`` is the wrong fallback for this field twice over. 0.0 is falsy, and 0
    is the documented way to turn the guard off -- in the registry, on the request, on the
    Track page and on the constant itself -- so the ``or`` silently switched it back on and
    the knob could not actually be set. NaN is the worse half: it is truthy, so it reached the
    planner, where ``volume < nan * median`` is always False and the false-split guard would
    have been disabled without a word. A blank CSV cell read back through pandas is exactly
    that NaN. Normalising here rather than in the adapter also covers a request built directly.
    """
    import math

    from .tracking.merge_split import SPLIT_MIN_OWN_MEDIAN_RATIO

    try:
        ratio = float(getattr(request, "merge_split_min_own_median", None))
    except (TypeError, ValueError):
        return SPLIT_MIN_OWN_MEDIAN_RATIO
    if not math.isfinite(ratio) or ratio < 0.0:
        return SPLIT_MIN_OWN_MEDIAN_RATIO
    return ratio


def _split_targets_for_group(tracks_dir, group_result, group_params, request):
    """Merged objects to split, seeded by this group's own previous-frame nuclei."""
    import json as _json

    import numpy as np

    from .config.voxel_sampling import resolve_voxel_sampling
    from .tracking.merge_split import (
        SPLIT_MIN_PIECE_FRACTION,
        SPLIT_NEXT_FRAME_VOLUME_MIN,
        plan_backward_splits,
        plan_merge_splits,
        plan_next_frame_seeds,
    )

    log = _get_logger()
    json_path = _group_tracks_json(tracks_dir, group_result)
    if json_path is None:
        log.warning("[merge-split] no tracking_data.json for this group; skipping")
        return {}
    try:
        voxel_xy_um, voxel_z_um, _ = resolve_voxel_sampling(group_params)
    except ValueError as exc:
        log.warning("[merge-split] needs voxel sizes: %s", exc)
        return {}
    tracks = _json.loads(json_path.read_text())["tracks"]
    targets = plan_merge_splits(
        tracks,
        voxel_um=voxel_xy_um,
        min_history=int(getattr(request, "merge_split_min_history", 5) or 5),
        own_median_ratio=_own_median_ratio(request),
    )
    events = sum(1 for tp in targets for preds in targets[tp].values() if preds)
    backward = (
        plan_backward_splits(tracks, voxel_um=voxel_xy_um) if getattr(request, "merge_split_backward", False) else {}
    )
    if backward:
        group_params["_merge_split_backward_seeds"] = backward
        for tp in backward:
            targets.setdefault(tp, {})  # so the splitter visits the frame
        log.info(
            "[merge-split] %d swollen object(s) planned for a backward split over %d timepoint(s)",
            sum(len(v) for v in backward.values()),
            len(backward),
        )
    if not events and not backward:
        return {}

    # A split must not shave a sliver off a nucleus: every piece has to reach a fraction
    # of the population's median nucleus volume, expressed in voxels for the applier.
    voxel_volume_um3 = voxel_xy_um * voxel_xy_um * voxel_z_um
    volumes = [float(e.get("volume_um3") or 0.0) for entries in tracks.values() for e in entries]
    volumes = [v for v in volumes if v > 0]
    median_volume_um3 = float(np.median(volumes)) if volumes else 0.0
    group_params["_merge_split_min_piece_voxels"] = (
        int(round(SPLIT_MIN_PIECE_FRACTION * median_volume_um3 / voxel_volume_um3)) if voxel_volume_um3 > 0 else 0
    )
    # A seed the plan could not name is recovered from the previous MASK, so it has no track
    # to vouch for it and this size is the only thing standing between a real nucleus and a
    # fragment. Same 0.5 x median the planner uses to tell a nucleus from a piece.
    group_params["_merge_split_min_seed_voxels"] = (
        int(round(0.5 * median_volume_um3 / voxel_volume_um3)) if voxel_volume_um3 > 0 else 0
    )
    group_params["_voxel_volume_um3"] = voxel_volume_um3
    # Name the floor. It was computed here and never logged, so a run left no record of the
    # threshold that decides whether a split is refused -- and an analysis parsing the log
    # for it silently fell back to 0, comparing against a configuration that never ran.
    log.info(
        "[merge-split] %d merged object(s) planned over %d timepoint(s); piece floor %.2f x median %.0f um3 "
        "= %d voxels; mask-recovered seeds must reach %d voxels",
        events,
        len(targets),
        SPLIT_MIN_PIECE_FRACTION,
        median_volume_um3,
        int(group_params["_merge_split_min_piece_voxels"]),
        int(group_params["_merge_split_min_seed_voxels"]),
    )
    if getattr(request, "merge_split_next_frame", False):
        next_seeds = plan_next_frame_seeds(
            tracks,
            targets,
            voxel_um=voxel_xy_um,
            min_history=int(getattr(request, "merge_split_min_history", 5) or 5),
            own_median_ratio=_own_median_ratio(request),
        )
        group_params["_merge_split_next_seeds"] = next_seeds
        log.info(
            "[merge-split] %d planned object(s) may fall back to the next frame's nuclei (merged volume >= %.1fx "
            "their usual volumes)",
            sum(len(v) for v in next_seeds.values()),
            SPLIT_NEXT_FRAME_VOLUME_MIN,
        )
    return targets


def _mitotic_image_folder(request) -> tuple[Path | None, str]:
    """The intensity volumes the mitotic resplit reads: ``(folder, where it came from)``.

    The image the masks were segmented from: ``mitotic_resplit_image_folder``, else the
    appearance term's ``intensity_image_folder``, else the project's preprocessed folder for
    these masks -- the same chain the bead filter resolves.
    """
    from .tracking.file_utils import resolve_bead_image_folder

    return resolve_bead_image_folder(
        str(getattr(request, "mitotic_resplit_image_folder", "") or ""),
        str(getattr(request, "intensity_image_folder", "") or ""),
        request.masks_dir,
        explicit_param="track_mitotic_resplit_image_folder",
    )


def mitotic_resplit_problem(request) -> str | None:
    """What stops the mitotic resplit from running, in words a user can act on; None when it can."""
    if getattr(request, "ooc", False):
        return "track_ooc is on: the mitotic resplit works on whole frames and does not run out of core"
    folder, problem = _mitotic_image_folder(request)
    if folder is None:
        return problem
    from .tracking.file_utils import intensity_volumes_in

    if not intensity_volumes_in(folder):
        return (
            f"{folder} holds no intensity volumes (*.tif), in itself or in its scene folders; set "
            "track_mitotic_resplit_image_folder to the images the masks were segmented from"
        )
    return None


def _mitotic_targets_for_group(tracks_dir, group_result, group_params, request):
    """Mitoses whose chromatin the segmentation handed to a neighbour, from this group's tracks.

    The brightness gate needs each label's p95 signal above the frame background. Pass 1
    records it while each frame is in memory (``label_p95``), on the appearance term's
    image; a frame it did not record -- no image matched there, or a different image than
    the one this gate reads -- is measured here from its mask and image.
    """
    import json as _json

    from .config.voxel_sampling import resolve_voxel_sampling
    from .tracking.file_utils import find_mask_files, group_files_by_position_and_channel, match_intensity_images
    from .tracking.mitotic_resplit import frame_label_p95, plan_mitotic_resplits

    log = _get_logger()
    problem = mitotic_resplit_problem(request)
    if problem:
        log.warning("[mitotic-resplit] %s; skipping", problem)
        return {}
    folder, source = _mitotic_image_folder(request)
    if folder is None:  # unreachable: mitotic_resplit_problem said it resolves
        return {}
    json_path = _group_tracks_json(tracks_dir, group_result)
    if json_path is None:
        log.warning("[mitotic-resplit] no tracking_data.json for this group; skipping")
        return {}
    try:
        voxel_xy_um, voxel_z_um, _ = resolve_voxel_sampling(group_params)
    except ValueError as exc:
        log.warning("[mitotic-resplit] needs voxel sizes: %s", exc)
        return {}
    # This group's OWN masks, grouped as the orchestrator grouped them (see the bead planner).
    key = (str(group_result.get("position")), str(group_result.get("channel")))
    mask_groups = group_files_by_position_and_channel(
        find_mask_files(Path(request.masks_dir), pattern="*_cp_masks.tif*")
    )
    masks_by_tp = {int(tp): Path(path) for path, tp in mask_groups.get(key, [])}
    matched = match_intensity_images(list(masks_by_tp.values()), folder)
    images_by_tp = {tp: matched[str(path)] for tp, path in masks_by_tp.items() if str(path) in matched}
    log.info(
        "[mitotic-resplit] intensity volumes from %s (%s): %d of %d masks matched",
        folder,
        source,
        len(images_by_tp),
        len(masks_by_tp),
    )
    if not images_by_tp:
        log.warning("[mitotic-resplit] no mask matched an intensity volume in %s; skipping", folder)
        return {}

    recorded = group_result.get("label_p95") or {}
    sources = group_result.get("label_p95_sources") or {}
    label_p95: dict[int, dict[int, float]] = {
        tp: p
        for tp, p in recorded.items()
        if tp in images_by_tp and tp in sources and Path(sources[tp]).resolve() == images_by_tp[tp].resolve()
    }
    missing = sorted(set(images_by_tp) - set(label_p95))
    log.info(
        "[mitotic-resplit] label p95 recorded by pass 1 on %d frame(s); measuring %d more",
        len(label_p95),
        len(missing),
    )
    if missing:
        import tifffile

        for tp in missing:
            label_p95[tp] = frame_label_p95(tifffile.imread(masks_by_tp[tp]), tifffile.imread(images_by_tp[tp]))

    tracks = _json.loads(json_path.read_text())["tracks"]
    plan = plan_mitotic_resplits(tracks, label_p95, scale_um=(voxel_z_um, voxel_xy_um, voxel_xy_um))
    group_params["_mitotic_images"] = {tp: str(images_by_tp[tp]) for tp in plan if tp in images_by_tp}
    group_params["_voxel_volume_um3"] = voxel_xy_um * voxel_xy_um * voxel_z_um
    log.info(
        "[mitotic-resplit] %d event frame(s) planned over %d timepoint(s): %d mitos(es) started, %d frame(s) sustained",
        sum(len(v) for v in plan.values()),
        len(plan),
        sum(1 for evs in plan.values() for e in evs if e.timepoint == e.start),
        sum(1 for evs in plan.values() for e in evs if e.timepoint != e.start),
    )
    return plan


CORRECTIVE_PASSES: tuple[tuple[str, str], ...] = (
    ("bead_targets", "bead_filter"),
    ("mitotic_targets", "mitotic_resplit"),
    ("fragment_targets", "fragment_correction"),
    ("rejoin_targets", "fragment_rejoin"),
    ("split_targets", "merge_split"),
)


def corrective_passes_enabled(request) -> bool:
    """Whether any corrective gate will re-track this group in a second pass."""
    return any(getattr(request, flag, False) for _stage, flag in CORRECTIVE_PASSES)


def _apply_corrective_passes(
    result,
    tracks_dir,
    group_params,
    request,
    run_group,
    planners=None,
    *,
    pass_one_wrote_masks=True,
    pass_one_held_back=False,
):
    """Re-track this group once per enabled corrective pass, accumulating targets.

    Scoped to ONE position: every plan is keyed by timepoint and segmentation label id,
    which denote different objects in another position.

    TWO passes, never more: every gate is planned from the FIRST pass's tracks, then all
    of them are applied together in a single re-track. Re-tracking once per gate cost a
    full pass each (measured 95 min for three gates against 11 min of tracking) and, worse,
    was not merely slower -- it changed the answer.

    Each planner reads the group's ``tracking_data.json``, which a re-track OVERWRITES. So
    in a per-gate chain the rejoin was planned against bead-corrected tracks, and
    ``plan_fragment_rejoins`` gates a shard on ``volume >= 0.5 * frame_median[tp]`` -- a
    median that MOVES when another gate adds or removes objects. Measured on the AICS61
    lattice series at T254: the bead filter dropped 6 objects from that frame, the median
    rose 829 -> 844 um3, the gate rose 414 -> 422, and a 420 um3 survivor that qualified
    without the bead filter silently stopped qualifying with it. Planning everything from
    pass 1 holds that median fixed by construction.

    Targets still accumulate into ONE call: the appliers run at the mask-load hook in a
    fixed order (beads, then mitotic resplit, then rejoin, then split), so a single
    re-track applies the whole correction set to the raw masks. A merge-split target on a
    label a mitotic event rewrites at the same timepoint is dropped: it would split an
    object the mitotic resplit has already re-divided.
    """
    if planners is None:
        planners = {
            "bead_targets": _bead_targets_for_group,
            "mitotic_targets": _mitotic_targets_for_group,
            "fragment_targets": _fragment_targets_for_group,
            "rejoin_targets": _rejoin_targets_for_group,
            "split_targets": _split_targets_for_group,
        }
    carried: dict[str, Any] = {}
    for stage, flag in CORRECTIVE_PASSES:
        if not getattr(request, flag, False):
            continue
        try:
            targets = planners[stage](tracks_dir, result, group_params, request)
        except Exception as exc:
            # An optional correction must not fail a group whose pass 1 succeeded: one
            # truncated intensity volume would otherwise discard the whole position.
            _get_logger().warning("[%s] planning failed, gate NOT applied: %s", flag, exc, exc_info=True)
            continue
        if targets:
            carried[stage] = targets
    if carried.get("mitotic_targets") and carried.get("split_targets"):
        from .tracking.mitotic_resplit import drop_targets_touched_by_mitoses

        kept, dropped = drop_targets_touched_by_mitoses(carried["split_targets"], carried["mitotic_targets"])
        _get_logger().info(
            "[mitotic-resplit] dropped %d merge-split target(s) on labels a mitotic event re-divides", dropped
        )
        if kept:
            carried["split_targets"] = kept
        else:
            del carried["split_targets"]
    # Bead-split and hidden-lineage plans and retained fiducials ride in group_params, not in
    # the targets: all are only honoured by pass 2 (pass 1 ran before planning), so all need it.
    if not carried and not any(
        group_params.get(k) for k in ("_bead_split_children", "_bead_hidden_lineage", "_bead_fiducial_labels")
    ):
        # Pass 1 skips the tracked masks whenever a corrective pass is expected, since
        # pass 2 rewrites every one of them. When every plan comes back empty there is no
        # pass 2 to write them, so run it anyway with no targets: same masks, same tracker,
        # the same output a single pass would have produced. Likewise when pass 1 held
        # edits back for the planners: its result lacks them.
        return result if pass_one_wrote_masks and not pass_one_held_back else run_group()
    return run_group(**carried)


def _fragment_targets_for_group(tracks_dir, group_result, group_params, request):
    """Segmentation label ids, per timepoint, that this group's tracks reveal as pieces.

    Reads the tracking_data.json the first pass just wrote for this position. Keyed
    on ``label_id`` (the label in the SEGMENTATION mask the tracker read), never the
    track id -- the second pass re-reads those same segmentation masks, where track
    ids do not exist, so keying on them silently matches nothing.

    Returns an empty dict (a no-op second pass) when the json is missing or the
    voxel sampling is unknown, rather than guessing a volume scale.
    """
    import json as _json

    from .config.voxel_sampling import resolve_voxel_sampling
    from .segmentation.tracker_merge_correction import fragment_targets_from_tracks

    log = _get_logger()
    position = group_result.get("position", "")
    channel = group_result.get("channel", "")
    json_path = _group_tracks_json(tracks_dir, group_result)
    if json_path is None:
        log.warning(f"Fragment correction: no tracking_data.json for {position}_{channel}; skipping")
        return {}

    try:
        voxel_xy_um, voxel_z_um, _ = resolve_voxel_sampling(group_params)
    except ValueError as exc:
        log.warning(f"Fragment correction needs voxel sizes to convert um^3 thresholds: {exc}")
        return {}
    group_params["_voxel_volume_um3"] = voxel_xy_um * voxel_xy_um * voxel_z_um
    group_params["fragment_union_max_um3"] = float(getattr(request, "fragment_union_max_um3", 1600.0))

    tracks = _json.loads(json_path.read_text())["tracks"]
    all_tps = [int(e["timepoint"]) for entries in tracks.values() for e in entries]
    targets = fragment_targets_from_tracks(
        tracks,
        max_frames=int(getattr(request, "fragment_max_frames", 5)),
        max_volume_um3=float(getattr(request, "fragment_max_um3", 600.0)),
        first_timepoint=min(all_tps) if all_tps else None,
        last_timepoint=max(all_tps) if all_tps else None,
    )
    n_detections = sum(len(v) for v in targets.values())
    log.info(
        f"Fragment correction {position}_{channel}: {n_detections} piece detections "
        f"across {len(targets)} timepoints; re-tracking with them merged"
    )
    return targets


def tracking_skip_status(
    masks_dir: str | Path,
    output_dir: str | Path,
    *,
    nuclei_channel_index: int | None = None,
    selected_scene_keys: Collection[str] | None = None,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Which positions skip-if-exists would leave alone in a tracking run: ``(tracked, pending)``.

    Groups the masks the way :func:`run_tracking` does (channel filter, file-list selection,
    channel mode) and checks each position's own output folder, so a caller can tell a run with
    nothing left to do from one with work before it starts. Each entry is a ``(position, channel)`` key.

    When there are no masks at all there is nothing to track from, so the folders under
    ``output_dir`` stand for the positions (those of the selection, when there is one): one that
    holds a ``tracking_data.json`` is tracked, and one that was stopped part-way is pending (the run
    that follows then reports the missing masks, where skipping would pass a half-finished position on).
    A selection that matches none of the masks reports nothing either way: other positions'
    output says nothing about the selected ones, and :func:`run_tracking` reports the mismatch.
    """
    from .tracking.file_utils import (
        TRACKING_IN_PROGRESS_FILE,
        find_mask_files,
        group_files_by_position_and_channel,
        split_tracked_groups,
    )

    masks_dir, output_dir = Path(masks_dir), Path(output_dir)
    file_groups: dict[tuple[str, str], list[tuple[str, int]]] = {}
    if masks_dir.is_dir():
        file_groups = group_files_by_position_and_channel(
            find_mask_files(masks_dir, channel_filter=nuclei_channel_index)
        )
    if not file_groups:
        if not output_dir.is_dir():
            return [], []

        def _in_run(folder: Path) -> bool:
            # <position>, <position>_<channel> when several channels were tracked, or the output
            # folder itself when its name carries the scene (position_output_dir).
            return (
                not selected_scene_keys
                or folder == output_dir
                or any(folder.name == key or folder.name.startswith(f"{key}_C") for key in selected_scene_keys)
            )

        stopped = sorted(f.parent for f in output_dir.rglob(TRACKING_IN_PROGRESS_FILE) if _in_run(f.parent))
        finished = [
            f.parent
            for f in sorted(output_dir.rglob("tracking_data.json"))
            if _in_run(f.parent) and f.parent not in stopped
        ]
        return [(folder.name, "") for folder in finished], [(folder.name, "") for folder in stopped]
    if selected_scene_keys:
        selected = set(selected_scene_keys)
        file_groups = {key: files for key, files in file_groups.items() if key[0] in selected}
    single_channel = len({channel for _, channel in file_groups}) == 1
    tracked, pending = split_tracked_groups(file_groups, output_dir, single_channel)
    return tracked, list(pending)


def run_tracking(
    request: TrackingRequest,
    progress_callback: ProgressCallbackType = None,
    output_callback: OutputCallbackType = None,
) -> TrackingResult:
    """
    Run the tracking pipeline.

    Links segmented objects across timepoints using IoU-based matching.

    Args:
        request: TrackingRequest with all tracking parameters
        progress_callback: Optional callback for progress updates
        output_callback: Optional callback for log messages

    Returns:
        TrackingResult with track paths and metrics
    """
    from .utils.context import context_scope
    from .utils.run_logger import get_run_logger
    from .utils.timer import performance_timer

    log = _get_logger()
    started_at = datetime.now().isoformat()
    start_time = time.perf_counter()

    run_logger = get_run_logger()

    # Only start a new run if not already running (e.g., when called from pipeline)
    is_pipeline_run = run_logger.has_active_run()
    if not is_pipeline_run:
        run_logger.start_run(
            run_id=request.run_id,
            analysis_id=request.analysis_id,
            output_dir=request.output_dir,
            input_file=str(request.masks_dir),
            config_csv_path=_get_config_csv_path(request),
        )

    with context_scope(
        run_id=request.run_id,
        analysis_id=request.analysis_id,
        stage="tracking",
    ):
        log.info(
            f"Starting tracking: masks_dir={request.masks_dir}, "
            f"search_radius={request.search_radius}, gpu={request.use_gpu}"
        )

        # Start tracking the tracking step
        run_logger.start_step("tracking")
        _processing_log_path = None

        try:
            # The bead switch says the sample has fiducial beads; whether the filter can act is
            # decided here, once, before any pass runs and before the processing log records the
            # request. A filter that cannot run is turned off for this run with the reason named --
            # left on, it skipped silently inside every group AND still cost a full second pass.
            if getattr(request, "bead_filter", False):
                bead_problem = bead_filter_problem(request)
                if bead_problem:
                    message = (
                        f"[bead-filter] track_bead_filter is on but cannot run: {bead_problem}. "
                        "Tracking continues without the bead filter."
                    )
                    log.warning(message)
                    if output_callback:
                        output_callback(message)
                    request = dataclasses.replace(request, bead_filter=False)
            # The same for the mitotic resplit: decided before pass 1, or a gate that cannot run (track_ooc,
            # no intensity volumes) still turns pass 1 into a planning pass and costs a second pass that
            # applies nothing.
            if getattr(request, "mitotic_resplit", False):
                mitotic_problem = mitotic_resplit_problem(request)
                if mitotic_problem:
                    message = (
                        f"[mitotic-resplit] track_mitotic_resplit is on but cannot run: {mitotic_problem}. "
                        "Tracking continues without the mitotic resplit."
                    )
                    log.warning(message)
                    if output_callback:
                        output_callback(message)
                    request = dataclasses.replace(request, mitotic_resplit=False)
            _processing_log_path = _write_processing_log(request, "tracking")
            with performance_timer("tracking_total"):
                # Validate inputs with descriptive errors
                if not request.masks_dir.exists():
                    available_dirs = []
                    parent = request.masks_dir.parent
                    if parent.exists():
                        available_dirs = [d.name for d in parent.iterdir() if d.is_dir()]
                    raise FileNotFoundError(
                        f"Masks directory not found: {request.masks_dir}\n"
                        f"Please ensure segmentation has completed and masks exist.\n"
                        f"Available directories: {', '.join(available_dirs) if available_dirs else 'none'}"
                    )

                # Create output directory (directly use output_dir, no nested "tracks" folder)
                tracks_dir = request.output_dir
                tracks_dir.mkdir(parents=True, exist_ok=True)

                artifacts = ArtifactManifest()
                num_tracks = 0
                num_frames = 0
                # A curated lineage is an INPUT the result depends on, so its path and sha256 go in
                # the run's provenance (the manifest's artifacts and summary metrics).
                override_csv = str(getattr(request, "lineage_override_csv", "") or "").strip()
                override_provenance: dict[str, Any] = {}
                if override_csv:
                    from .tracking.lineage_override import file_sha256

                    override_provenance = {"path": override_csv, "sha256": None, "positions": {}}
                    if Path(override_csv).is_file():
                        override_provenance["sha256"] = file_sha256(override_csv)
                        artifacts.add_artifact(
                            "lineage_override_csv", Path(override_csv), checksum=override_provenance["sha256"]
                        )
                    log.info(
                        "[lineage-override] %s (sha256 %s) replaces the tracker's lineage",
                        override_csv,
                        override_provenance["sha256"],
                    )

                # Import and run the tracking orchestrator
                from .tracking.file_utils import (
                    find_mask_files,
                    group_files_by_position_and_channel,
                    mark_tracking_finished,
                    mark_tracking_started,
                    position_output_dir,
                    split_tracked_groups,
                )
                from .tracking.orchestrator import process_position_group

                # Discover mask files (filter by nuclei channel if specified)
                mask_files = find_mask_files(
                    request.masks_dir,
                    channel_filter=request.nuclei_channel_index,
                )
                file_groups = group_files_by_position_and_channel(mask_files)

                if not file_groups:
                    channel_msg = (
                        f" for channel {request.nuclei_channel_index}"
                        if request.nuclei_channel_index is not None
                        else ""
                    )
                    raise ValueError(f"No mask files found in {request.masks_dir}{channel_msg}")

                # Filelist scene selection: drop position groups whose
                # full_position isn't in the selected set.
                selected_scene_keys = getattr(request, "selected_scene_keys", None)
                if selected_scene_keys:
                    selected_set = set(selected_scene_keys)
                    before = len(file_groups)
                    file_groups = {k: v for k, v in file_groups.items() if k[0] in selected_set}
                    dropped = before - len(file_groups)
                    if dropped:
                        log.info(
                            f"Filelist selection: kept {len(file_groups)} of {before} "
                            f"position group(s) ({dropped} not in selected scene set)"
                        )
                    if not file_groups:
                        raise ValueError(
                            "No mask files match the filelist 'selected' scene set "
                            f"({sorted(selected_set)}). Mark at least one row selected, "
                            "or run segmentation for one of the selected scenes first."
                        )

                # Determine if we're in single-channel mode (filtered to one channel)
                # This affects output directory naming (omit _C# suffix when single channel)
                unique_channels = {channel for _, channel in file_groups.keys()}
                single_channel_mode = len(unique_channels) == 1

                # Skip-if-exists is decided per position: one that already has its tracking output
                # is left as it is, and the rest are tracked. Applied after the channel mode, which
                # names the output folders and must not depend on what is skipped.
                skipped_groups: list[tuple[str, str]] = []
                if getattr(request, "skip_existing", False):
                    skipped_groups, file_groups = split_tracked_groups(file_groups, tracks_dir, single_channel_mode)
                    if skipped_groups:
                        skip_message = (
                            f"Skip if exists: {len(skipped_groups)} position(s) already have tracking output "
                            f"and are left as they are; {len(file_groups)} to track."
                        )
                        log.info(skip_message)
                        if output_callback:
                            output_callback(skip_message)

                # Track each position/channel group
                all_results = []
                total_groups = len(file_groups)
                from concurrent.futures import ThreadPoolExecutor, as_completed

                from .utils.gpu_scheduler import (
                    GPUDeviceScheduler,
                    autotune_gpu_slots_per_device,
                    format_gpu_runtime_summary,
                    resolve_gpu_devices,
                )

                use_gpu = bool(request.use_gpu)
                gpu_devices = resolve_gpu_devices(
                    getattr(request, "gpu_devices", None) or getattr(request, "gpu_device", 0),
                    fallback=getattr(request, "gpu_device", 0),
                    use_gpu=use_gpu,
                )
                auto_tune = bool(getattr(request, "gpu_auto_tune", True))
                requested_slots = int(getattr(request, "gpu_slots_per_device", 1) or 1)
                worker_count = max(1, int(getattr(request, "num_workers", 8)))
                if use_gpu and auto_tune and gpu_devices:
                    tuned = [
                        autotune_gpu_slots_per_device(
                            requested_slots=requested_slots,
                            n_workers=worker_count,
                            device=dev,
                        )
                        for dev in gpu_devices
                    ]
                    slots_per_device = max(1, min(tuned)) if tuned else requested_slots
                else:
                    slots_per_device = requested_slots

                scheduler = GPUDeviceScheduler(
                    devices=gpu_devices,
                    slots_per_device=slots_per_device,
                    use_gpu=use_gpu,
                    label="tracking_api",
                )
                log.info(
                    format_gpu_runtime_summary(
                        use_gpu=use_gpu,
                        devices=scheduler.devices,
                        slots_per_device=scheduler.slots_per_device if scheduler.enabled else None,
                        auto_tune=auto_tune,
                    )
                )

                base_params = {
                    # Linking parameters
                    "tracking_method": request.tracking_method,
                    "search_radius": request.search_radius,
                    "gap_frames": request.gap_frames,
                    "min_track_length": request.min_track_length,
                    "physical_units": getattr(request, "physical_units", False),
                    "search_radius_um": getattr(request, "search_radius_um", 25.0),
                    # Output directory options
                    "single_channel": single_channel_mode,  # Omit _C# suffix when True
                    # Anisotropy
                    "anisotropy_enabled": getattr(request, "anisotropy_enabled", True),
                    "anisotropy_ratio": getattr(request, "anisotropy_ratio", 1.0),
                    "auto_anisotropy": getattr(request, "auto_anisotropy", True),
                    # Plausibility gates (used by overlap matcher)
                    "max_jump_factor": getattr(request, "max_jump_factor", 1.5),
                    "max_z_step": getattr(request, "max_z_step", 5.0),
                    "z_scale": getattr(request, "anisotropy_ratio", 1.0),
                    "dist_weight_in_cost": getattr(request, "dist_weight_in_cost", 0.10),
                    "min_overlap_fraction": getattr(request, "min_overlap_fraction", 0.03),
                    # Cost function
                    "cost_function": getattr(request, "cost_function", "iou"),
                    "iou_threshold": request.iou_threshold,
                    # Cost weights
                    "size_weight": request.size_weight,
                    "motion_weight": getattr(request, "motion_weight", 0.0),
                    "appearance_weight": getattr(request, "appearance_weight", 0.03),
                    "link_model": getattr(request, "link_model", "default"),
                    "track_ooc": getattr(request, "ooc", False),
                    "track_ooc_ram_gb": getattr(request, "ooc_ram_gb", 8.0),
                    "intensity_images": (
                        _intensity_images_for(request, [fp for fl in file_groups.values() for fp, _ in fl])
                        if file_groups
                        else {}
                    ),
                    # Division handling
                    "allow_division": request.allow_division,
                    # Mitosis-precision gates (formerly hardcoded orchestrator defaults)
                    "mitosis_cost_threshold": getattr(request, "mitosis_cost_threshold", 0.7),
                    "daughter_max_distance_factor": getattr(request, "daughter_max_distance_factor", 2.0),
                    "daughter_volume_ratio_max": getattr(request, "daughter_volume_ratio_max", 3.0),
                    "mitosis_volume_percentile": getattr(request, "mitosis_volume_percentile", 25.0),
                    "min_track_length_for_mitosis": getattr(request, "min_track_length_for_mitosis", 3),
                    "mitosis_phenotype_validation": getattr(request, "mitosis_phenotype_validation", False),
                    "mitosis_phenotype_predictions": getattr(request, "mitosis_phenotype_predictions", ""),
                    # Post-hoc continuation-relabel merge (orchestrator reads track_* keys)
                    "track_merge_continuations": getattr(request, "merge_continuations", False),
                    "track_continuation_max_gap": getattr(request, "continuation_max_gap", 2),
                    "track_continuation_ratio_lo": getattr(request, "continuation_ratio_lo", 0.7),
                    "track_continuation_ratio_hi": getattr(request, "continuation_ratio_hi", 1.4),
                    "track_continuation_max_dist_um": getattr(request, "continuation_max_dist_um", 15.0),
                    # Post-tracking division recovery (orchestrator reads track_* keys)
                    "track_division_recovery": getattr(request, "division_recovery", False),
                    "track_division_recovery_max_dist_um": getattr(request, "division_recovery_max_dist_um", 11.0),
                    "track_division_recovery_conservation_lo": getattr(
                        request, "division_recovery_conservation_lo", 0.60
                    ),
                    "track_division_recovery_conservation_hi": getattr(
                        request, "division_recovery_conservation_hi", 1.25
                    ),
                    "track_division_recovery_ratio_max": getattr(request, "division_recovery_ratio_max", 1.5),
                    # Mitosis cleanup: drop daughters born while their mother lived first
                    "track_division_birth_order": getattr(request, "division_birth_order", False),
                    "track_sister_refusion_max_frames": getattr(request, "sister_refusion_max_frames", 1),
                    "track_reclaim_stolen_daughters": getattr(request, "reclaim_stolen_daughters", False),
                    "track_reclaim_lag_frames": getattr(request, "reclaim_lag_frames", 0),
                    "track_merge_hidden_max_frames": getattr(request, "merge_hidden_max_frames", 2),
                    "track_merge_hidden_newborn_daughters": getattr(request, "merge_hidden_newborn_daughters", False),
                    # Contiguous track-id renumbering (orchestrator reads track_compact_ids)
                    "track_compact_ids": getattr(request, "compact_ids", False),
                    # Post-filtering
                    # Gap closing (CSV: track_gap_closing / track_max_gap)
                    "gap_closing": getattr(request, "gap_closing", True),
                    "max_gap_length": getattr(request, "max_gap_length", 3),
                    # Track-informed fragment correction (second pass)
                    "fragment_correction": getattr(request, "fragment_correction", False),
                    # Every corrective pass, so the gates can fire from the CLI and the
                    # GUI alike. Both call THIS function, so a key missing here is a
                    # stage that silently never runs in either surface.
                    "track_fragment_rejoin": getattr(request, "fragment_rejoin", False),
                    "track_merge_split": getattr(request, "merge_split", False),
                    "track_merge_split_clean_cut": getattr(request, "merge_split_clean_cut", False),
                    "track_write_corrected_masks": getattr(request, "write_corrected_masks", False),
                    "track_mitotic_resplit": getattr(request, "mitotic_resplit", False),
                    "track_lineage_override_csv": override_csv,
                    "track_merge_split_min_history": getattr(request, "merge_split_min_history", 5),
                    "track_bead_filter": getattr(request, "bead_filter", False),
                    "track_bead_image_folder": getattr(request, "bead_image_folder", ""),
                    "track_bead_min_intensity": getattr(request, "bead_min_intensity", 0.0),
                    "track_bead_max_um3": getattr(request, "bead_max_um3", 600.0),
                    "track_bead_min_run": getattr(request, "bead_min_run", 3),
                    "track_bead_min_track_frames": getattr(request, "bead_min_track_frames", 10),
                    "track_bead_max_motion_um": getattr(request, "bead_max_motion_um", 2.5),
                    "fragment_max_frames": getattr(request, "fragment_max_frames", 5),
                    "fragment_max_um3": getattr(request, "fragment_max_um3", 600.0),
                    "fragment_union_max_um3": getattr(request, "fragment_union_max_um3", 1600.0),
                    "min_volume_um3": getattr(request, "min_volume_um3", 0.0),
                    "max_track_length": getattr(request, "max_track_length", 0),
                    "min_displacement": getattr(request, "min_displacement", 0.0),
                    "max_displacement_filter": getattr(request, "max_displacement_filter", 0.0),
                    "must_start_before": getattr(request, "must_start_before", 0),
                    "must_end_after": getattr(request, "must_end_after", 0),
                    "max_gap_fraction": getattr(request, "max_gap_fraction", 1.0),
                    "remove_edge": getattr(request, "remove_edge", False),
                    "remove_incomplete": getattr(request, "remove_incomplete", False),
                    "remove_division_artifacts": getattr(request, "remove_division_artifacts", False),
                    # Post-processing (global linking + outlier-step splitting)
                    "global_window": getattr(request, "global_window", 6),
                    "split_on_outlier_step": getattr(request, "split_on_outlier_step", True),
                    "outlier_k_sigma": getattr(request, "outlier_k_sigma", 3.0),
                    # Processing options
                    "use_gpu": request.use_gpu,
                    "gpu_device": getattr(request, "gpu_device", 0),
                    "gpu_devices": gpu_devices,
                    "gpu_slots_per_device": slots_per_device,
                    "gpu_auto_tune": auto_tune,
                    "max_workers": getattr(request, "num_workers", 8),
                    "chunk_frames": getattr(request, "chunk_frames", 100),
                    "prefetch": getattr(request, "prefetch", 2),
                    # Output options
                    "output_format": getattr(request, "output_format", "csv"),
                    "save_lineage": getattr(request, "save_lineage", True),
                    "save_tracked_masks": getattr(request, "save_tracked_masks", True),
                    "save_cost_matrix": getattr(request, "save_cost_matrix", False),
                    "export_geff": getattr(request, "export_geff", True),
                    "track_skip_existing": getattr(request, "skip_existing", False),
                    # Physical calibration (for statistics)
                    "voxel_xy_um": getattr(request, "voxel_xy_um", None),
                    "voxel_z_um": getattr(request, "voxel_z_um", None),
                    # Debug mask export
                    "save_merged_masks": getattr(request, "save_merged_masks", False),
                    "save_mitosis_masks": getattr(request, "save_mitosis_masks", False),
                    # Debug logging (M-TRK3): orchestrator reads `debug_mode`
                    "debug_mode": getattr(request, "debug", False),
                    # Phenotype-based track splitting
                    "phenotype_split": getattr(request, "phenotype_split", False),
                    "phenotype_split_predictions": getattr(request, "phenotype_split_predictions", None),
                    "phenotype_split_transitions": getattr(request, "phenotype_split_transitions", ""),
                    "phenotype_split_confidence": getattr(request, "phenotype_split_confidence", 0.5),
                }

                def _run_group(
                    position_key: tuple[str, str], file_list: list[tuple[str, int]], assigned_device: int | None
                ):
                    with scheduler.acquire(assigned_device) as active_device:
                        group_params = dict(base_params)
                        if active_device is not None:
                            group_params["gpu_device"] = int(active_device)
                        # Pass 1 of a corrective run exists only to write tracking_data.json
                        # for the planners. Pass 2 rewrites every *_tracked.tif, so building,
                        # writing and relabeling pass 1's copies was pure cost: ~13 min of a
                        # 72 min run on the AICS61 lattice series.
                        from .tracking.orchestrator import _resolve_mask_flags

                        skip_pass_one_masks = (
                            corrective_passes_enabled(request) and _resolve_mask_flags(group_params)[0]
                        )
                        # Every pass 1 of a corrective run is a planning pass, whatever the
                        # mask flag: ``_planning_pass`` holds back the edits that would hide
                        # from the planners the very events pass 2 corrects (a merge-hidden
                        # rejoin), so that pass 1 is never the final result.
                        planning_pass = corrective_passes_enabled(request)
                        pass_one_params = dict(group_params, _planning_pass=True) if planning_pass else group_params
                        if planning_pass and getattr(request, "bead_filter", False):
                            pass_one_params["_record_label_percentiles"] = True
                        if planning_pass and getattr(request, "mitotic_resplit", False):
                            pass_one_params["_record_label_p95"] = True
                        if skip_pass_one_masks:
                            pass_one_params["save_tracked_masks"] = False
                        result = process_position_group(
                            position_key=position_key,
                            file_list=file_list,
                            output_dir=tracks_dir,
                            params=pass_one_params,
                            progress_callback=None,  # Handle at group level
                            output_callback=output_callback,
                            gpu_device=active_device,
                        )
                        return _apply_corrective_passes(
                            result,
                            tracks_dir,
                            group_params,
                            request,
                            lambda **targets: process_position_group(
                                position_key=position_key,
                                file_list=file_list,
                                output_dir=tracks_dir,
                                params=group_params,
                                progress_callback=None,
                                output_callback=output_callback,
                                gpu_device=active_device,
                                **targets,
                            ),
                            pass_one_wrote_masks=not skip_pass_one_masks,
                            pass_one_held_back=planning_pass,
                        )

                def _run_group_to_completion(
                    position_key: tuple[str, str], file_list: list[tuple[str, int]], assigned_device: int | None
                ):
                    """Track one position under its in-progress marker, removed when it finishes whole.

                    Pass 1 of a corrective run already writes files that look final, so a position
                    stopped before its last pass could not otherwise be told from a finished one, and
                    skip-if-exists would keep the planning pass as the result. A position that raised
                    or that has failed timepoints keeps the marker and is tracked again; so does one
                    whose tracks could not be saved, which also fails the run.
                    """
                    position_dir = position_output_dir(
                        tracks_dir, position_key[0], position_key[1], single_channel_mode
                    )
                    mark_tracking_started(position_dir)
                    group_result = _run_group(position_key, file_list, assigned_device)
                    if group_result.get("tracking_data_error"):
                        # The tracker only warns; a position whose tracks are not on disk has failed.
                        raise RuntimeError(f"its tracks could not be saved: {group_result['tracking_data_error']}")
                    if not group_result.get("failed_timepoints"):
                        mark_tracking_finished(position_dir)
                    return group_result

                completed_groups = 0
                failed_groups: list[str] = []
                if worker_count > 1 and total_groups > 1:
                    with ThreadPoolExecutor(max_workers=worker_count) as executor:
                        futures = {}
                        for position_key, file_list in file_groups.items():
                            assigned_device = scheduler.next_device() if scheduler.enabled else None
                            future = executor.submit(_run_group_to_completion, position_key, file_list, assigned_device)
                            futures[future] = position_key

                        for future in as_completed(futures):
                            position_key = futures[future]
                            try:
                                group_result = future.result()
                            except Exception as group_error:
                                log.error(
                                    f"Tracking group failed for {position_key[0]}/{position_key[1]}: {group_error}"
                                )
                                failed_groups.append(f"{position_key[0]}/{position_key[1]}: {group_error}")
                                completed_groups += 1
                                if progress_callback:
                                    progress_callback(
                                        "tracking",
                                        completed_groups,
                                        total_groups,
                                        f"Failed {position_key[0]}/{position_key[1]}",
                                    )
                                continue
                            all_results.append(group_result)
                            num_tracks += group_result.get("stats", {}).get("total_tracks", 0)
                            num_frames = max(num_frames, len(file_groups[position_key]))
                            completed_groups += 1
                            if progress_callback:
                                progress_callback(
                                    "tracking",
                                    completed_groups,
                                    total_groups,
                                    f"Tracking {position_key[0]}/{position_key[1]}",
                                )
                else:
                    for position_key, file_list in file_groups.items():
                        assigned_device = scheduler.next_device() if scheduler.enabled else None
                        try:
                            group_result = _run_group_to_completion(position_key, file_list, assigned_device)
                        except Exception as group_error:
                            log.error(f"Tracking group failed for {position_key[0]}/{position_key[1]}: {group_error}")
                            failed_groups.append(f"{position_key[0]}/{position_key[1]}: {group_error}")
                            completed_groups += 1
                            if progress_callback:
                                progress_callback(
                                    "tracking",
                                    completed_groups,
                                    total_groups,
                                    f"Failed {position_key[0]}/{position_key[1]}",
                                )
                            continue
                        all_results.append(group_result)
                        num_tracks += group_result.get("stats", {}).get("total_tracks", 0)
                        num_frames = max(num_frames, len(file_list))
                        completed_groups += 1
                        if progress_callback:
                            progress_callback(
                                "tracking",
                                completed_groups,
                                total_groups,
                                f"Tracking {position_key[0]}/{position_key[1]}",
                            )

                if progress_callback and total_groups:
                    progress_callback("tracking", total_groups, total_groups, "Tracking complete")

                if failed_groups:
                    if len(failed_groups) == total_groups:
                        raise RuntimeError("All tracking groups failed:\n" + "\n".join(failed_groups))
                    raise RuntimeError(
                        f"{len(failed_groups)}/{total_groups} tracking groups failed:\n" + "\n".join(failed_groups)
                    )

                if override_csv:
                    for group_result in all_results:
                        position_name = f"{group_result.get('position')}_{group_result.get('channel')}"
                        override_provenance["positions"][position_name] = group_result.get("lineage_override")

                # Find output files
                tracks_path = tracks_dir / "tracks.json"
                tracked_masks_dir = tracks_dir / "tracked_masks"

                # Mark tracking step as completed
                run_logger.complete_step(
                    "tracking",
                    metadata={
                        "num_tracks": num_tracks,
                        "num_frames": num_frames,
                        "groups_processed": len(all_results),
                        **({"groups_skipped": len(skipped_groups)} if skipped_groups else {}),
                    },
                )

                result = TrackingResult(
                    analysis_id=request.analysis_id,
                    run_id=request.run_id,
                    success=True,
                    tracks_path=tracks_path if tracks_path.exists() else None,
                    tracked_masks_dir=tracked_masks_dir if tracked_masks_dir.exists() else None,
                    num_tracks=num_tracks,
                    num_frames=num_frames,
                    artifacts=artifacts,
                    summary_metrics={
                        "search_radius": request.search_radius,
                        "gap_frames": request.gap_frames,
                        "use_gpu": request.use_gpu,
                        "groups_processed": len(all_results),
                        **({"groups_skipped": len(skipped_groups)} if skipped_groups else {}),
                        **({"lineage_override": override_provenance} if override_csv else {}),
                    },
                    started_at=started_at,
                    completed_at=datetime.now().isoformat(),
                    duration_seconds=time.perf_counter() - start_time,
                )

                # Mark run as completed (only if not part of pipeline)
                if not is_pipeline_run:
                    run_logger.complete_run()

        except Exception as e:
            log.error(f"Tracking failed: {e}")
            # Mark step and run as failed
            run_logger.fail_step("tracking", str(e))
            if not is_pipeline_run:
                run_logger.fail_run(str(e))

            result = TrackingResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=False,
                error_message=str(e),
                started_at=started_at,
                completed_at=datetime.now().isoformat(),
                duration_seconds=time.perf_counter() - start_time,
            )

    # Complete processing log with runtime data
    _complete_processing_log(_processing_log_path, result.duration_seconds, result)

    # Write manifest
    result.manifest_path = _write_manifest(request, result)

    return result


def run_features(
    request: FeatureRequest,
    progress_callback: ProgressCallbackType = None,
    output_callback: OutputCallbackType = None,
) -> FeatureResult:
    """
    Run the feature extraction pipeline.

    Extracts morphological and intensity features from segmented objects.

    Args:
        request: FeatureRequest with all feature extraction parameters
        progress_callback: Optional callback for progress updates
        output_callback: Optional callback for log messages

    Returns:
        FeatureResult with feature paths and metrics
    """
    from .utils.context import context_scope
    from .utils.run_logger import get_run_logger
    from .utils.timer import performance_timer

    log = _get_logger()
    started_at = datetime.now().isoformat()
    start_time = time.perf_counter()

    run_logger = get_run_logger()

    # Only start a new run if not already running (e.g., when called from pipeline)
    is_pipeline_run = run_logger.has_active_run()
    if not is_pipeline_run:
        run_logger.start_run(
            run_id=request.run_id,
            analysis_id=request.analysis_id,
            output_dir=request.output_dir,
            input_file=str(request.masks_dir),
            config_csv_path=_get_config_csv_path(request),
        )

    with context_scope(
        run_id=request.run_id,
        analysis_id=request.analysis_id,
        stage="features",
    ):
        log.info(
            f"Starting feature extraction: masks_dir={request.masks_dir}, "
            f"raw_dir={request.raw_dir}, channels={request.channels}, gpu={request.use_gpu}"
        )
        _processing_log_path = _write_processing_log(request, "features")

        # Start tracking the features step
        run_logger.start_step("features")

        try:
            with performance_timer("feature_extraction_total"):
                # Validate inputs with descriptive errors
                if not request.masks_dir.exists():
                    available_dirs = []
                    parent = request.masks_dir.parent
                    if parent.exists():
                        available_dirs = [d.name for d in parent.iterdir() if d.is_dir()]
                    raise FileNotFoundError(
                        f"Masks directory not found: {request.masks_dir}\n"
                        f"Please ensure segmentation has completed and masks exist.\n"
                        f"Available directories: {', '.join(available_dirs) if available_dirs else 'none'}"
                    )
                if not request.raw_dir.exists():
                    raise FileNotFoundError(
                        f"Raw/preprocessed directory not found: {request.raw_dir}\n"
                        f"Please ensure preprocessing has completed and output exists."
                    )

                features_dir = request.output_dir / "features"
                features_dir.mkdir(parents=True, exist_ok=True)

                artifacts = ArtifactManifest()
                num_objects = 0
                num_features = 0
                feature_names = []

                # Import and run the feature extraction pipeline
                from .features.batch_processor import run_feature_extraction_pipeline as _run_features

                # Adapt callback
                def adapted_progress(current: int, total: int, msg: str = ""):
                    if progress_callback:
                        progress_callback("features", current, total, msg)

                # Build params dict for feature extraction
                _cp_zernike_3d_mode = str(getattr(request, "cp_zernike_3d_mode", "projections")).strip().lower()
                if _cp_zernike_3d_mode not in {"projections", "full3d"}:
                    raise ValueError(
                        f"Invalid cp_zernike_3d_mode: {_cp_zernike_3d_mode!r}. Valid values are: projections, full3d."
                    )
                feat_params = {
                    # Compartments and mask patterns
                    "compartments": getattr(request, "compartments", ["nuclei"]),
                    # Structure-mask (megaseg/nellie) per-compartment feature toggles.
                    "feat_struct_volume": str(getattr(request, "struct_volume_per_compartment", True)).lower(),
                    "feat_struct_intensity": str(getattr(request, "struct_intensity_stats", True)).lower(),
                    "feat_struct_instances": str(getattr(request, "struct_instance_counts", True)).lower(),
                    "mask_pattern_nuclei": getattr(request, "mask_pattern_nuclei", "*_tracked.tif"),
                    "mask_pattern_nuclei_seg": getattr(request, "mask_pattern_nuclei_seg", "*_cp_masks.tif"),
                    "mask_pattern_cyto": getattr(request, "mask_pattern_cyto", "*_cyto.tif"),
                    "mask_pattern_cyto_seg": getattr(request, "mask_pattern_cyto_seg", "*_cyto.tif"),
                    # Detailed measurement categories
                    "basic_metrics": getattr(request, "basic_metrics", "voxels,int_mean,int_std"),
                    "position_metrics": getattr(request, "position_metrics", "centroid,bbox"),
                    "percentiles": getattr(request, "percentiles", ""),
                    "shape_basic": getattr(request, "shape_basic", ""),
                    "shape_advanced": getattr(request, "shape_advanced", ""),
                    # CellProfiler measurements
                    "cp_enabled": getattr(request, "cp_enabled", False),
                    # Individual measurement enable flags (from UI checkboxes)
                    "cp_enable_intensity": getattr(request, "cp_enable_intensity", False),
                    "cp_enable_sizeshape": getattr(request, "cp_enable_sizeshape", False),
                    "cp_enable_texture": getattr(request, "cp_enable_texture", False),
                    "cp_enable_granularity": getattr(request, "cp_enable_granularity", False),
                    "cp_enable_neighbors": getattr(request, "cp_enable_neighbors", False),
                    "cp_enable_overlap": getattr(request, "cp_enable_overlap", False),
                    "cp_enable_zernike": getattr(request, "cp_enable_zernike", False),
                    "cp_enable_ferret": getattr(request, "cp_enable_ferret", False),
                    "cp_enable_radial_distribution": getattr(request, "cp_enable_radial_distribution", False),
                    "cp_enable_radial_zernikes": getattr(request, "cp_enable_radial_zernikes", False),
                    # Colocalization enable flags
                    "cp_enable_pearson": getattr(request, "cp_enable_pearson", False),
                    "cp_enable_manders": getattr(request, "cp_enable_manders", False),
                    "cp_enable_costes": getattr(request, "cp_enable_costes", False),
                    "cp_enable_rwc": getattr(request, "cp_enable_rwc", False),
                    "cp_enable_coloc_overlap": getattr(request, "cp_enable_coloc_overlap", False),
                    # Legacy feature list strings
                    "cp_intensity": getattr(request, "cp_intensity", ""),
                    "cp_areashape": getattr(request, "cp_areashape", ""),
                    "cp_texture": getattr(request, "cp_texture", ""),
                    "cp_neighbors": getattr(request, "cp_neighbors", ""),
                    # CellProfiler advanced parameters
                    "cp_use_gpu": getattr(request, "cp_use_gpu", True),
                    "cp_texture_scales": getattr(request, "cp_texture_scale", "3"),
                    "cp_texture_gray_levels": getattr(request, "cp_texture_gray_levels", 256),
                    "cp_granularity_subsample": getattr(request, "cp_granularity_subsample", 0.25),
                    "cp_granularity_element_size": getattr(request, "cp_granularity_element_size", 10),
                    "cp_granularity_spectrum_length": getattr(request, "cp_granularity_spectrum_length", 16),
                    "cp_sizeshape_advanced": getattr(request, "cp_sizeshape_advanced", True),
                    "cp_sizeshape_new_features": getattr(request, "cp_sizeshape_new_features", True),
                    "cp_enable_sizeshape_moments": getattr(request, "cp_enable_sizeshape_moments", False),
                    "cp_zernike_degree": getattr(request, "cp_zernike_degree", 9),
                    "cp_zernike_3d_mode": _cp_zernike_3d_mode,
                    # Radial distribution parameters
                    "cp_radial_scaled": getattr(request, "cp_radial_scaled", True),
                    "cp_radial_bin_count": getattr(request, "cp_radial_bin_count", 4),
                    "cp_radial_max_radius": getattr(request, "cp_radial_max_radius", 100),
                    # Colocalization parameters
                    "cp_coloc_threshold": getattr(request, "cp_coloc_threshold", 15),
                    "cp_granularity_image_sample": getattr(request, "cp_granularity_image_sample", 0.25),
                    # Neighbor configuration
                    "cp_neighbor_distance_method": getattr(
                        request, "cp_neighbor_distance_method", "Adjacent (touching)"
                    ),
                    "cp_neighbor_expand_distance": getattr(request, "cp_neighbor_expand_distance", 5),
                    "cp_neighbor_mask_path": getattr(request, "cp_neighbor_mask_path", ""),
                    "cp_neighbor_mask_pattern": getattr(request, "cp_neighbor_mask_pattern", ""),
                    # Additional measurements
                    "calc_neighbors": getattr(request, "calc_neighbors", False),
                    "n_neighbors": getattr(request, "n_neighbors", 5),
                    "calc_radial": getattr(request, "calc_radial", False),
                    "n_rings": getattr(request, "n_rings", 5),
                    # Channel settings
                    "all_channels": getattr(request, "all_channels", True),
                    "selected_channels": getattr(request, "selected_channels", ""),
                    "selected_channel_indices": getattr(request, "selected_channel_indices", ""),
                    "normalize_channel": getattr(request, "normalize_channel", True),
                    "channel_prefix": getattr(request, "channel_prefix", True),
                    # Timepoint range
                    "all_timepoints": getattr(request, "all_timepoints", True),
                    "start_timepoint": getattr(request, "start_timepoint", 0),
                    "end_timepoint": getattr(request, "end_timepoint", -1),
                    "timepoint_step": getattr(request, "timepoint_step", 1),
                    # Physical calibration
                    "voxel_xy_um": getattr(request, "voxel_xy_um", None),
                    "voxel_z_um": getattr(request, "voxel_z_um", None),
                    "physical_units": getattr(request, "physical_units", True),
                    # GPU basic measurements toggle
                    "feat_gpu_basic_enabled": getattr(request, "gpu_basic_enabled", True),
                    # Processing options
                    "use_gpu": request.use_gpu,
                    "gpu_device": getattr(request, "gpu_device", 0),
                    "gpu_auto_tune": getattr(request, "gpu_auto_tune", True),
                    "gpu_slots_per_device": getattr(request, "gpu_slots_per_device", 2),
                    # batch_processor reads feat_gpu_slots / gpu_slots (NOT gpu_slots_per_device)
                    # for the CP GPU slot count; alias them so the CLI/API request reaches the
                    # same GPU-CP throughput the GUI/config path gets. Without this the CP step
                    # was stuck at the default 1 slot on one device, leaving the other GPU idle.
                    "feat_gpu_slots": getattr(request, "gpu_slots_per_device", None) or 2,
                    "gpu_slots": getattr(request, "gpu_slots_per_device", None) or 2,
                    "gpu_batch_size": getattr(request, "gpu_batch_size", 10000),
                    "clear_cache": getattr(request, "clear_cache", True),
                    "batch_size": getattr(request, "batch_size", 1000),
                    "io_workers": getattr(request, "io_workers", 4),
                    "compute_workers": getattr(request, "compute_workers", 8),
                    "prefetch": getattr(request, "prefetch", 16),
                    # Output options
                    "output_format": getattr(request, "output_format", "parquet"),
                    "csv_compression": getattr(request, "csv_compression", "none"),
                    "split_by_timepoint": getattr(request, "split_by_timepoint", False),
                    "split_by_scene": getattr(request, "split_by_scene", False),
                    "feat_compartment_encoding": getattr(
                        request, "compartment_encoding", "Column prefix (nuclei_Area, cyto_Area)"
                    ),
                    "include_metadata": getattr(request, "include_metadata", True),
                    "feat_skip_if_exists": getattr(request, "skip_existing", False),
                    # Filename options
                    "input_source": getattr(request, "input_source", ""),
                    "add_timestamp": getattr(request, "add_timestamp", False),
                    # Filelist scene selection: orchestrator filters scenes
                    # to this set when non-None.
                    "selected_scene_keys": getattr(request, "selected_scene_keys", None),
                    # Plate metadata join on the finished table
                    "feat_plate_metadata_csv": request.plate_metadata_csv,
                    "feat_plate_annotations": request.plate_annotations,
                    "feat_plate_annotation_columns": request.plate_annotation_columns,
                    # --- embeddings (W5) ---
                    "emb_enabled": request.emb_enabled,
                    "emb_model_dir": request.emb_model_dir,
                    "emb_models": request.emb_models,
                    "emb_level": request.emb_level,
                    "emb_batch_size": request.emb_batch_size,
                    "emb_crop_size": request.emb_crop_size,
                    "emb_channel_order": request.emb_channel_order,
                    # --- end embeddings (W5) ---
                }

                try:
                    feat_result = _run_features(
                        masks_dir=request.masks_dir,
                        raw_dir=request.raw_dir,
                        output_dir=features_dir,
                        channels=request.channels,
                        measurements=request.measurements,
                        use_gpu=request.use_gpu,
                        batch_size=getattr(request, "batch_size", 1000),
                        progress_callback=adapted_progress,
                        params=feat_params,
                    )

                    if isinstance(feat_result, dict):
                        num_objects = feat_result.get("num_objects", 0)
                        num_features = feat_result.get("num_features", 0)
                        feature_names = feat_result.get("feature_names", [])

                except ImportError:
                    log.warning("Feature extraction not available, using placeholder")
                    if progress_callback:
                        progress_callback("features", 1, 1, "Feature extraction complete (placeholder)")

                # Determine output path from batch processor result
                csv_path = None
                if isinstance(feat_result, dict):
                    csv_path = feat_result.get("output_path")

                if csv_path is not None:
                    csv_path = Path(csv_path)
                    stem = csv_path.stem
                    # Convert to requested format
                    if csv_path.suffix.lower() == ".parquet":
                        # The pipeline wrote the Parquet table itself (the content of
                        # read_csv of the final CSV, as the conversion below produced).
                        features_path = csv_path
                    elif request.output_format == "parquet" and csv_path.exists():
                        import pandas as _pd

                        from .io.plate_metadata import metadata_csv_dtypes

                        features_path = csv_path.with_suffix(".parquet")
                        _pd.read_csv(csv_path, dtype=metadata_csv_dtypes(csv_path)).to_parquet(
                            features_path, index=False
                        )
                        csv_path.unlink()
                    elif request.output_format == "hdf5" and csv_path.exists():
                        import pandas as _pd

                        from .io.plate_metadata import metadata_csv_dtypes

                        features_path = csv_path.with_name(f"{stem}.h5")
                        _pd.read_csv(csv_path, dtype=metadata_csv_dtypes(csv_path)).to_hdf(
                            features_path, key="features", mode="w"
                        )
                        csv_path.unlink()
                    else:
                        features_path = csv_path
                elif isinstance(feat_result, dict):
                    # The pipeline ran and reported no table (it measured nothing): a
                    # features.csv an earlier run left here is not this run's output.
                    features_path = features_dir
                else:
                    features_path = features_dir / "features.csv"

                # Record per-scene split files as artifacts
                if isinstance(feat_result, dict) and "per_scene_files" in feat_result:
                    for scene_file in feat_result["per_scene_files"]:
                        sf = Path(scene_file)
                        if sf.exists():
                            artifacts.add_artifact(
                                f"features_scene_{sf.stem}",
                                sf,
                                size_bytes=sf.stat().st_size,
                            )

                # Mark features step as completed
                run_logger.complete_step(
                    "features",
                    metadata={
                        "num_objects": num_objects,
                        "num_features": num_features,
                        "channels": request.channels,
                    },
                )

                result = FeatureResult(
                    analysis_id=request.analysis_id,
                    run_id=request.run_id,
                    success=True,
                    features_path=features_path if features_path.exists() else features_dir,
                    num_objects=num_objects,
                    num_features=num_features,
                    feature_names=feature_names,
                    artifacts=artifacts,
                    summary_metrics={
                        "channels": request.channels,
                        "measurements": request.measurements,
                        "use_gpu": request.use_gpu,
                    },
                    started_at=started_at,
                    completed_at=datetime.now().isoformat(),
                    duration_seconds=time.perf_counter() - start_time,
                )

                # Mark run as completed (only if not part of pipeline)
                if not is_pipeline_run:
                    run_logger.complete_run()

        except Exception as e:
            log.error(f"Feature extraction failed: {e}")
            # Mark step and run as failed
            run_logger.fail_step("features", str(e))
            if not is_pipeline_run:
                run_logger.fail_run(str(e))

            result = FeatureResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=False,
                error_message=str(e),
                started_at=started_at,
                completed_at=datetime.now().isoformat(),
                duration_seconds=time.perf_counter() - start_time,
            )

    # Complete processing log with runtime data
    _complete_processing_log(_processing_log_path, result.duration_seconds, result)

    # Write manifest
    result.manifest_path = _write_manifest(request, result)

    # Opt-in features/batch_metadata.csv. It runs after the manifest: the harvest takes the BFS
    # version and config hash from the manifest of the run that wrote the table, and a plain
    # (unstamped) table otherwise matches the previous plain run's.
    if request.write_batch_metadata and result.success and result.features_path.is_file():
        from .features.batch_processor import BATCH_METADATA_CSV, write_batch_metadata_table

        with context_scope(run_id=request.run_id, analysis_id=request.analysis_id, stage="features"):
            if result.manifest_path is None:
                log.warning(
                    "%s was not written: this run's manifest could not be written, and the harvest would take "
                    "the BFS version and config hash of another run. Rerun the features stage to write it.",
                    BATCH_METADATA_CSV,
                )
            else:
                write_batch_metadata_table(result.features_path)

    # Auto-register the completed feature run with the global analytics catalog
    _auto_register_features(request, result, result.manifest_path)

    return result


# ClassificationRequest.classifier_type is a Literal whose values do not all
# match ClassifierTrainer.AVAILABLE_CLASSIFIERS: "gradient_boost" is registered
# as "gradient_boosting", "logistic" as "logistic_regression", and "ridge" is
# registered as "ridge_gpu" when CuPy is present. Until now the classify stage
# crashed before reaching the trainer, so the mismatch was invisible.
_CLASSIFIER_TYPE_ALIASES: dict[str, tuple[str, ...]] = {
    "gradient_boost": ("gradient_boosting",),
    "logistic": ("logistic_regression",),
    "ridge": ("ridge_gpu", "ridge"),
    "random_forest": ("random_forest",),
    "svm": ("svm",),
}


def _resolve_classifier_type(requested: str) -> str:
    """Map a request's classifier_type onto a registered trainer key.

    Raises
    ------
    ValueError
        If neither the requested name nor any of its aliases is registered.
    """
    from .classification.classifier_trainer import ClassifierTrainer

    available = ClassifierTrainer.list_available_classifiers()
    if requested in available:
        return requested
    for candidate in _CLASSIFIER_TYPE_ALIASES.get(requested, ()):
        if candidate in available:
            return candidate
    raise ValueError(
        f"classifier_type={requested!r} is not available. "
        f"Registered classifiers: {', '.join(sorted(available))}. "
        f"Note that GPU variants are registered under their own names (e.g. 'ridge_gpu')."
    )


def run_classification(
    request: ClassificationRequest,
    progress_callback: ProgressCallbackType = None,
    output_callback: OutputCallbackType = None,
) -> ClassificationResult:
    """
    Run the classification pipeline.

    Classifies cells based on extracted features.

    Args:
        request: ClassificationRequest with all classification parameters
        progress_callback: Optional callback for progress updates
        output_callback: Optional callback for log messages

    Returns:
        ClassificationResult with predictions and metrics
    """
    from .utils.context import context_scope
    from .utils.timer import performance_timer

    log = _get_logger()
    started_at = datetime.now().isoformat()
    start_time = time.perf_counter()

    with context_scope(
        run_id=request.run_id,
        analysis_id=request.analysis_id,
        stage="classification",
    ):
        log.info(
            f"Starting classification: features_path={request.features_path}, "
            f"classifier={request.classifier_type}, gpu={request.use_gpu}"
        )
        _processing_log_path = _write_processing_log(request, "classification")

        try:
            with performance_timer("classification_total"):
                # Validate inputs
                if not request.features_path.exists():
                    raise FileNotFoundError(f"Features not found: {request.features_path}")

                classification_dir = request.output_dir / "classification"
                classification_dir.mkdir(parents=True, exist_ok=True)

                artifacts = ArtifactManifest()
                num_classified = 0
                class_distribution: dict[str, int] = {}

                # Import and run classification
                import numpy as np

                from .classification.batch_classifier import BatchClassifier
                from .classification.feature_loader import StreamingFeatureLoader

                # The features table (CSV, Parquet, or a directory of Parquet) is
                # streamed: read in row blocks for training and prediction alike,
                # with predictions written block by block, so its length is not
                # bounded by memory. The loader parses text columns it detects
                # as numeric, for training and prediction alike.
                # cls_feature_families narrows TRAINING to a union of column families (embeddings
                # alone, say); an existing model selects its own columns by name, so prediction
                # reads the whole table.
                training = not (request.model_path and request.model_path.exists())
                loader = StreamingFeatureLoader(
                    request.features_path, feature_families=request.feature_families if training else None
                )
                predictions_path = request.output_predictions_path or (classification_dir / "predictions.csv")

                # Run classification
                trained_model_path: Path | None = None
                if request.model_path and request.model_path.exists():
                    # Predict using existing model. BatchClassifier's loader is from_model_file
                    # (it wraps ClassifierTrainer.load); there is no .load classmethod, so the
                    # classify stage raised AttributeError for every model-file run.
                    classifier = BatchClassifier.from_model_file(request.model_path)
                    summary = classifier.predict_to_csv(loader, predictions_path)
                    trained_model_path = request.model_path
                else:
                    # Train new model
                    if not request.annotations_path or not request.annotations_path.exists():
                        raise ValueError("Annotations required for training")

                    # BatchClassifier wraps a trained ClassifierTrainer; it takes
                    # (trainer, feature_loader) and has no train()/save() of its
                    # own, so the previous construction raised TypeError on every
                    # training run. Route training through ClassifierTrainer, the
                    # same path the Streamlit page uses (classification.py:1691).
                    from .classification.annotation_manager import CellAnnotationManager
                    from .classification.classifier_trainer import ClassifierTrainer

                    if str(request.annotations_path).lower().endswith(".csv"):
                        ann_manager = CellAnnotationManager.load_csv(request.annotations_path)
                    else:
                        ann_manager = CellAnnotationManager.load(request.annotations_path)

                    X, y, _sample_ids = loader.get_training_data(ann_manager)
                    if len(X) == 0:
                        raise ValueError(
                            f"No samples matched between features ({request.features_path}) and "
                            f"annotations ({request.annotations_path}). Check that the object id, "
                            f"timepoint and scene columns line up between the two files."
                        )

                    # ClassifierTrainer has no use_gpu switch: GPU selection is
                    # expressed through the model type (e.g. "ridge_gpu"). Say so
                    # rather than silently ignoring a request for GPU training,
                    # since use_gpu defaults to True.
                    # Resolve FIRST: aliases can map a plain name onto a GPU
                    # trainer (classifier_type="ridge" -> "ridge_gpu" when CuPy is
                    # present), so testing the requested name announced CPU
                    # training while the run actually used the GPU.
                    resolved_classifier_type = _resolve_classifier_type(request.classifier_type)
                    if request.use_gpu and "gpu" not in resolved_classifier_type.lower():
                        log.info(
                            "use_gpu=True has no effect for classifier_type=%r (resolved to %r); GPU "
                            "classifiers are selected by name (e.g. 'ridge_gpu'). Training on CPU.",
                            request.classifier_type,
                            resolved_classifier_type,
                        )

                    # Fit on the RAW CellAnnotationManager ids (1-based; 0 means
                    # unlabeled), which is what the Streamlit path does.
                    #
                    # This used to remap to contiguous zero-based ids because
                    # BatchClassifier.predict() indexed class_names positionally
                    # with the model output. That is fixed: _build_class_id_to_name
                    # now keys off model.classes_, so raw ids resolve to the right
                    # names. Keeping the remap only split the id space -- the API
                    # emitted predicted_class_id 0,1 while Streamlit emitted 1,2,
                    # and update_tracking_data() persists that field as
                    # phenotype_id, so the two disagreed about what a phenotype is.
                    class_names = loader.get_training_class_names()
                    present_ids = sorted({int(v) for v in y})
                    if len(present_ids) != len(class_names):
                        raise ValueError(
                            f"Training data has {len(present_ids)} class ids {present_ids} but "
                            f"{len(class_names)} class names {class_names}; cannot align labels. "
                            f"Check the annotation file for classes with no matching features."
                        )
                    y_fit = np.asarray([int(v) for v in y], dtype=int)

                    trainer = ClassifierTrainer(model_type=resolved_classifier_type)
                    trainer.fit(
                        X,
                        y_fit,
                        class_names=class_names,
                        feature_names=loader.feature_columns,
                        cv_folds=request.cross_validation_folds,
                        groups=loader.last_training_groups,
                    )

                    classifier = BatchClassifier(trainer=trainer, feature_loader=loader)
                    summary = classifier.predict_to_csv(loader, predictions_path)

                    # Save model
                    trained_model_path = classification_dir / "model.pkl"
                    trainer.save(trained_model_path)
                    artifacts.add_artifact("model", trained_model_path)

                artifacts.add_artifact("predictions", predictions_path)

                num_classified = summary.n_predictions
                # The predicted_class value_counts() of the predictions table.
                # They are numpy scalars; ClassificationResult declares
                # dict[str, int] and to_dict() feeds the manifest, so cast to
                # built-ins before storing.
                class_distribution = {str(name): int(count) for name, count in summary.class_counts.items()}

                if progress_callback:
                    progress_callback("classification", 1, 1, "Classification complete")

                result = ClassificationResult(
                    analysis_id=request.analysis_id,
                    run_id=request.run_id,
                    success=True,
                    predictions_path=predictions_path,
                    model_path=trained_model_path,
                    num_classified=num_classified,
                    class_distribution=class_distribution,
                    artifacts=artifacts,
                    summary_metrics={
                        "classifier_type": request.classifier_type,
                        "use_gpu": request.use_gpu,
                    },
                    started_at=started_at,
                    completed_at=datetime.now().isoformat(),
                    duration_seconds=time.perf_counter() - start_time,
                )

        except Exception as e:
            log.error(f"Classification failed: {e}")
            result = ClassificationResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=False,
                error_message=str(e),
                started_at=started_at,
                completed_at=datetime.now().isoformat(),
                duration_seconds=time.perf_counter() - start_time,
            )

    # Complete processing log with runtime data
    _complete_processing_log(_processing_log_path, result.duration_seconds, result)

    # Write manifest
    result.manifest_path = _write_manifest(request, result)

    return result


# --- profiling (W6)
def run_profiling(
    request: ProfilingRequest,
    progress_callback: ProgressCallbackType = None,
    output_callback: OutputCallbackType = None,
) -> ProfilingResult:
    """
    Run the profiling stage: well profiles, batch correction, retrieval metrics and 2-D maps.

    Reads the project's feature table (``request.feature_table``, default
    ``<output_dir>/features/features.parquet``) and writes every table under
    ``<output_dir>/profiling/`` with a ``profiling_manifest.json``. Failures are returned as
    ``success=False`` with the error message.
    """
    from .profiling.pipeline import run_profiling_pipeline
    from .utils.context import context_scope
    from .utils.timer import performance_timer

    log = _get_logger()
    started_at = datetime.now().isoformat()
    start_time = time.perf_counter()

    with context_scope(run_id=request.run_id, analysis_id=request.analysis_id, stage="profiling"):
        log.info(
            f"Starting profiling: families={list(request.feature_families)}, level={request.aggregation_level}, "
            f"corrections={list(request.corrections)}, tasks={list(request.tasks)}"
        )
        _processing_log_path = _write_processing_log(request, "profiling")
        if progress_callback:
            progress_callback("profiling", 0, 1, "Building well profiles")
        try:
            with performance_timer("profiling_total"):
                result = run_profiling_pipeline(request)
            for row in result.metrics:
                message = f"{row['task']}: " + (
                    f"mAP {row['mAP']:.4f}, accuracy {row['accuracy']:.4f}, {row['n_groups']} groups"
                    if row["status"] == "ok"
                    else row["status"]
                )
                log.info(f"Profiling {message}")
                if output_callback:
                    output_callback(message)
            if progress_callback:
                progress_callback("profiling", 1, 1, f"{result.n_profiles} profiles")
        except Exception as e:
            log.error(f"Profiling failed: {e}")
            result = ProfilingResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=False,
                error_message=str(e),
            )
        result.started_at = started_at
        result.completed_at = datetime.now().isoformat()
        result.duration_seconds = time.perf_counter() - start_time

    _complete_processing_log(_processing_log_path, result.duration_seconds, result)
    result.manifest_path = _write_manifest(request, result)
    return result


# --- end profiling (W6)


# --- batch-effect QC report and batch correction (P3-13)
#: Harvested columns whose combined value is the batch for ``batch_columns=("auto",)``,
#: used only when every row has both and they tell two or more batches apart (decision D11).
_AUTO_BATCH_COLUMNS = ("Metadata_Instrument", "Metadata_AcquisitionDate")
#: Biology columns ``biology_columns=("auto",)`` may protect, in order of preference.
_AUTO_BIOLOGY_COLUMNS = ("Metadata_treatment", "Metadata_compound", "Metadata_condition", "predicted_class")
#: Column holding the batch a ``batch_map`` CSV assigns each project.
_BATCH_MAP_COLUMN = "batch_map"
#: Seconds to wait for one CZI/ND2 header before falling back to the file stem (sources sit on shares).
_HEADER_TIMEOUT_S = 10.0
#: DuckDB threads of the store the report reads through (see ``_open_project_store``).
_STORE_THREADS = 8
_UNSAFE_LABEL = re.compile(r"[^A-Za-z0-9._-]+")


def _error_text(exc: BaseException) -> str:
    """``str(exc)`` without the quotes ``KeyError`` puts around its message."""
    if isinstance(exc, KeyError) and exc.args:
        return str(exc.args[0])
    return str(exc)


def _batch_qc_cache_dir() -> Path:
    """Per-user folder for batch-QC parquet copies and the header cache; never inside a project."""
    from .analytics.feature_cache import USER_CACHE_HOME

    return USER_CACHE_HOME / "batch_qc"


def _readonly_parquet(csv: Path) -> Path:
    """A parquet copy of a features CSV, made without writing into its project.

    A fresh copy the Data Viewer already made is reused; otherwise one is built in
    :func:`_batch_qc_cache_dir`. The report and the correction only read projects,
    which may be read-only shares or belong to someone else.
    """
    from .analytics.feature_cache import cache_status, cached_parquet

    status = cache_status(csv)
    if status.state == "fresh":
        return status.cache_path
    return cached_parquet(csv, cache_root=_batch_qc_cache_dir())


def _open_project_store(roots: Sequence[Path], chain: str, predictions_name: str) -> MultiProjectDataStore:
    """A multi-project store over ``roots`` that writes nothing into any project."""
    from concurrent.futures import ThreadPoolExecutor

    from .analytics.multi_store import MultiProjectDataStore, ResolvedProject, resolve_project
    from .analytics.workspace import project_entries

    class _ReadOnlyProjects(MultiProjectDataStore):
        def _build_view(self) -> None:
            # A wide UNION ALL BY NAME read slows down as DuckDB's thread count grows: the laser
            # set's 1,840-column read took 2.3 s at 4 threads, 2.8 s at 8 and 32 s at 64.
            self._con.execute(f"SET threads = {min(_STORE_THREADS, os.cpu_count() or 1)}")
            super()._build_view()

        # Without a project_root each project's SELECT skips the store's header-less metadata
        # harvest: _with_metadata joins the header harvest instead, and a column the SELECT
        # already had would keep the header-less value.
        def _plan(self, index: int, project: ResolvedProject) -> Any:
            sources = dataclasses.replace(project.sources, project_root="")
            return super()._plan(index, dataclasses.replace(project, sources=sources))

    entries = project_entries(roots, chain=chain or None)
    if predictions_name:
        entries = [dataclasses.replace(entry, predictions_name=predictions_name) for entry in entries]
    # The store resolves projects one after another; convert their CSV tables in parallel first
    # (a cold run on the laser set spent 24 s converting four CSVs in sequence). Capped: each
    # conversion holds a wide table, so one thread per project would load them all at once.
    with ThreadPoolExecutor(max_workers=max(1, min(len(entries), _STORE_THREADS, os.cpu_count() or 1))) as pool:
        list(pool.map(lambda entry: resolve_project(entry, features_resolver=_readonly_parquet), entries))
    return _ReadOnlyProjects(entries, features_resolver=_readonly_parquet)


def _harvested_metadata(store: MultiProjectDataStore, warnings: list[str]) -> pd.DataFrame | None:
    """Each project's per-scene batch metadata (``bfs2.io.batch_metadata``), keyed on dataset_id + scene_id."""
    import pandas as pd

    from .io.batch_metadata import harvest_project_metadata

    scene_ids = store.scene_ids_by_dataset()
    frames = []
    for project in store.projects:
        entry = project.entry
        harvested = harvest_project_metadata(
            entry.root,
            scene_ids.get(entry.dataset_id, []),
            dataset_id=entry.dataset_id,
            features_file=project.features_file,
            header_timeout_s=_HEADER_TIMEOUT_S,
            header_cache=_batch_qc_cache_dir() / "headers.json",
        )
        warnings.extend(f"{entry.dataset_id}: {message}" for message in harvested.warnings)
        frame = harvested.to_frame()
        frame.insert(0, "dataset_id", entry.dataset_id)
        frames.append(frame)
    metadata = pd.concat(frames, ignore_index=True)
    if metadata.empty:
        warnings.append("No scene column in the features tables, so no batch metadata was harvested.")
        return None
    return metadata


def _own_columns(store: MultiProjectDataStore) -> dict[str, set[str]]:
    """``{dataset_id: columns its own rows can hold}``: its table's (canonical names) and the store-written chain.

    A column outside a project's set is NULL on that project's rows of the store's union.
    """
    from .analytics.multi_store import FEATURE_CHAIN_COLUMN

    report = store.schema_report(null_threshold=None)
    return {
        d: {*report.shared, *(c for c, have in report.partial.items() if d in have), FEATURE_CHAIN_COLUMN}
        for d in report.datasets
    }


def _with_metadata(
    frame: pd.DataFrame,
    metadata: pd.DataFrame | None,
    scene_column: str | None,
    own_columns: Mapping[str, Collection[str]],
) -> pd.DataFrame:
    """``frame`` plus the harvested ``Metadata_*`` columns of each row's (dataset_id, raw scene id).

    Joined here rather than through ``MultiProjectDataStore.set_metadata``: reading 1,800 columns
    through the store's metadata JOIN took 39 s on the laser set against 11 s without it. A column
    a project's own features table has (``own_columns``, from the tables' schema) keeps the
    table's values on that project's rows, NULLs included; the harvested values fill it on the
    other projects' rows, which the union left NULL. Those values are the ones ``frame`` holds,
    so it is read with the harvested columns (:func:`_load_frame` with ``metadata``); a defining
    project's rows never take a harvested value, even when ``frame`` lacks the column.
    """
    import pandas as pd

    if metadata is None or scene_column is None:
        return frame
    columns = [c for c in metadata.columns if c.startswith("Metadata_") and not c.startswith("Metadata__")]
    lookup = metadata.drop_duplicates(["dataset_id", "scene_id"]).set_index(["dataset_id", "scene_id"])[columns]
    keys = pd.MultiIndex.from_arrays(
        [frame["dataset_id"].astype("string"), frame[scene_column].astype("string")], names=["dataset_id", "scene_id"]
    )
    joined = lookup.reindex(keys)
    joined.index = frame.index
    dataset = frame["dataset_id"].astype("string")
    filled = {}
    for column in columns:
        defines = [d for d, own in own_columns.items() if column in own]
        harvested = joined[column].mask(dataset.isin(defines).to_numpy(dtype=bool, na_value=False))
        if column not in frame:
            filled[column] = harvested
        elif harvested.notna().any():
            filled[column] = frame[column].where(harvested.isna(), harvested)
    return frame.assign(**filled) if filled else frame


def _scene_column(store: MultiProjectDataStore) -> str | None:
    """The raw scene column the harvester's ``scene_id`` matches (the store's own precedence)."""
    available = set(store.all_columns())
    return next((c for c in ("scene_id", "scene", "position") if c in available), None)


def _feature_columns(store: MultiProjectDataStore, families: Sequence[str]) -> list[str]:
    """The store's numeric feature columns in ``families`` (raises when a family matches nothing)."""
    from .utils.feature_families import select_feature_families

    return select_feature_families(store.numeric_feature_columns(), families)


def _load_frame(
    store: MultiProjectDataStore, columns: Sequence[str | None], metadata: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Every row of the ``columns`` the store has (plus ``dataset_id`` and ``scene_key``); others are skipped.

    With ``metadata`` (:func:`_harvested_metadata`), the harvested ``Metadata_*`` columns the store
    has are read too: a project whose own table defines one keeps that table's values in
    :func:`_with_metadata`, which can only keep the values the frame holds.
    """
    from .analytics.multi_store import load_feature_frame

    available = set(store.all_columns())
    harvested = [
        c
        for c in (metadata.columns if metadata is not None else [])
        if c.startswith("Metadata_") and not c.startswith("Metadata__")
    ]
    return load_feature_frame(store, [c for c in dict.fromkeys([*columns, *harvested]) if c and c in available])


def _batch_sources(batch_columns: Sequence[str]) -> tuple[str, ...]:
    """Columns a batch definition reads: the named ones, or the harvested ones ``auto`` may use."""
    return _AUTO_BATCH_COLUMNS if tuple(batch_columns) == ("auto",) else tuple(batch_columns)


def _combined(frame: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    """``a | b`` per row of ``columns``; missing where any part is missing."""
    values = frame[list(columns)].astype("string")
    return values[columns[0]].str.cat([values[c] for c in columns[1:]], sep=" | ")


def _read_batch_map(path: Path, roots_by_dataset: Mapping[str, Path]) -> dict[str, str]:
    """``{dataset_id: batch}`` from a ``project,batch`` CSV.

    ``project`` is a dataset id, else a path, else a folder name, in that precedence: two
    projects in folders of the same name (ids ``plate`` and ``plate_2``) are told apart by
    their ids. A folder name that names more than one project, or two rows that put one
    project in different batches, are refused rather than resolved silently.
    """
    import pandas as pd

    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    named = {str(c).strip().lower(): c for c in table.columns}
    if "project" not in named or "batch" not in named:
        raise ValueError(
            f"Batch map {path} needs the columns project,batch (one row per project); it has {list(table.columns)}."
        )
    mapping: dict[str, str] = {}
    unmatched: list[str] = []
    for project, batch in zip(table[named["project"]], table[named["batch"]], strict=True):
        project, batch = project.strip(), batch.strip()
        if not project or not batch:
            continue
        if project in roots_by_dataset:
            matched = [project]
        else:
            matched = [d for d, root in roots_by_dataset.items() if Path(project) == root]
            if not matched:
                matched = [d for d, root in roots_by_dataset.items() if root.name == project]
                if not matched:
                    unmatched.append(project)
                if len(matched) > 1:
                    raise ValueError(
                        f"Batch map {path}: project {project!r} is the folder name of {len(matched)} projects "
                        f"({', '.join(f'{d} = {roots_by_dataset[d]}' for d in matched)}). Write the dataset id "
                        f"({' or '.join(matched)}) or the full path in the project column instead."
                    )
        for dataset_id in matched:
            if mapping.setdefault(dataset_id, batch) != batch:
                raise ValueError(
                    f"Batch map {path} puts project {dataset_id} in batch {mapping[dataset_id]!r} and in batch "
                    f"{batch!r} (row {project!r}). Keep one row per project."
                )
    missing = [d for d in roots_by_dataset if d not in mapping]
    if missing:
        named_none = f" Rows naming no project: {unmatched}." if unmatched else ""
        projects = "; ".join(f"{d} = {root}" for d, root in roots_by_dataset.items())
        raise ValueError(
            f"Batch map {path} assigns no batch to {missing}.{named_none} Add a row per project: project = its "
            f"dataset id, path or folder name, batch = the batch it belongs to. The projects are: {projects}."
        )
    return mapping


def _assign_batch(
    frame: pd.DataFrame,
    batch_columns: Sequence[str],
    batch_map: Path | None,
    roots_by_dataset: Mapping[str, Path],
) -> tuple[pd.DataFrame, str, str]:
    """Choose (or build) the batch column. Returns ``(frame, batch_column, how it was chosen)``.

    ``auto`` follows decision D11: the harvested instrument + acquisition date when every row has
    both and they tell two or more batches apart, else one batch per project, and per scene for a
    single project.
    """
    if batch_map is not None:
        mapping = _read_batch_map(batch_map, roots_by_dataset)
        return frame.assign(**{_BATCH_MAP_COLUMN: frame["dataset_id"].map(mapping)}), _BATCH_MAP_COLUMN, batch_map.name
    columns = tuple(batch_columns)
    if columns != ("auto",):
        missing = [c for c in columns if c not in frame.columns]
        if missing:
            available = sorted(c for c in frame.columns if c.startswith("Metadata_") and not c.startswith("Metadata__"))
            raise KeyError(
                f"Batch column(s) {missing} are not in the projects' tables. Use dataset_id (one batch per "
                f"project), scene_key, or one of the metadata columns: {available}."
            )
        if len(columns) == 1:
            return frame, columns[0], "as requested"
        name = "+".join(columns)
        return frame.assign(**{name: _combined(frame, columns)}), name, "the requested columns combined"
    if len(roots_by_dataset) == 1:
        return frame, "scene_key", "one batch per scene (a single project)"
    if all(c in frame.columns for c in _AUTO_BATCH_COLUMNS):
        combined = _combined(frame, _AUTO_BATCH_COLUMNS)
        if combined.notna().all() and combined.nunique() >= 2:
            name = "+".join(_AUTO_BATCH_COLUMNS)
            return frame.assign(**{name: combined}), name, "harvested instrument and acquisition date"
    return (
        frame,
        "dataset_id",
        "one batch per project (no harvested instrument and acquisition date tells the projects apart)",
    )


def _biology_columns(frame: pd.DataFrame, requested: Sequence[str], batch_column: str) -> list[str]:
    """The biology columns to check for confounding.

    ``auto`` keeps the candidates that have a value in every batch: a column labelled in one
    batch only (one project's classifier run) would read as batch confounded with biology.
    """
    if tuple(requested) != ("auto",):
        missing = [c for c in requested if c not in frame.columns]
        if missing:
            raise KeyError(f"Biology column(s) {missing} are not in the projects' tables.")
        return list(requested)
    labels = frame[batch_column]
    chosen = []
    for column in _AUTO_BIOLOGY_COLUMNS:
        if column in frame.columns:
            present = frame[column].notna()
            if present.any() and labels[present].nunique() == labels.nunique():
                chosen.append(column)
    return chosen


def _require_columns(frame: pd.DataFrame, columns: Sequence[str], what: str) -> None:
    missing = [c for c in columns if c and c not in frame.columns]
    if missing:
        raise KeyError(f"{what} {missing} are not in the projects' tables.")


def _project_scoped_scenes(frame: pd.DataFrame, unit_column: str | None) -> pd.DataFrame:
    """``frame`` with ``scene_key`` units as ``<dataset_id>::<scene_key>`` when it holds two or more projects.

    The engine groups units by ``(batch, unit)`` and scene names repeat across projects, so two
    projects in one batch (same scope, same day, or one row of a batch map) would merge their
    ``S0`` into one unit. Other unit columns, and a single project, are returned as given.
    """
    import pandas as pd

    from .analytics.multi_store import encode_scene

    if unit_column != "scene_key" or not {unit_column, "dataset_id"} <= set(frame.columns):
        return frame
    if frame["dataset_id"].nunique() < 2:
        return frame
    scoped = frame.copy(deep=False)
    scoped[unit_column] = [
        None if pd.isna(scene) else encode_scene(str(dataset), str(scene))
        for dataset, scene in zip(frame["dataset_id"], frame[unit_column], strict=True)
    ]
    return scoped


def _run_report_engine(
    frame: pd.DataFrame,
    request: QCReportRequest,
    *,
    features: Sequence[str],
    batch_column: str,
    biology: Sequence[str],
    progress_callback: ProgressCallbackType,
) -> BatchQCReport:
    """``run_batch_qc``, then only the ``candidate_corrections`` the request allows are tried."""
    from .analytics.batch_qc.engine import run_batch_qc
    from .analytics.batch_qc.recommend import correction_candidates, evaluate_corrections, recommend
    from .analytics.batch_qc.types import SeverityRubric

    projects = [str(root) for root in request.project_roots]
    # Units nest in batches, so a per-scene batch has no unit level of its own.
    unit_column = request.unit_column if request.unit_column != batch_column else None
    report = run_batch_qc(
        _project_scoped_scenes(frame, unit_column),
        batch_column=batch_column,
        feature_columns=features,
        unit_column=unit_column,
        bridge_columns=tuple(c for c in (request.bridge_column,) if c and c in frame.columns and c != batch_column),
        biology_columns=biology,
        control=(request.control_column, request.control_label) if request.control_column else None,
        rubric=SeverityRubric(
            eps2=request.eps2_thresholds,
            unit_omega2=request.unit_omega2_thresholds,
            classifier_skill=request.classifier_skill_thresholds,
        ),
        max_cells_per_batch=request.max_cells_per_batch,
        evaluate=False,
        projects=projects,
        # A recommended bfs batch_correct must read the table this report read.
        batch_map=str(request.batch_map.resolve()) if request.batch_map is not None else None,
        feature_families=request.feature_families,
        predictions_name=request.predictions_name,
        seed=request.seed,
        progress_callback=progress_callback,
    )
    if not request.candidate_corrections:
        return report
    started = time.perf_counter()
    candidates = tuple(c for c in correction_candidates(report) if c.method in request.candidate_corrections)
    evaluations = (
        evaluate_corrections(frame, report, candidates, biology_column=report.params.get("evaluation_biology_column"))
        if candidates
        else ()
    )
    # Recorded before recommend(), whose qc_report commands repeat the corrections tried.
    report = dataclasses.replace(
        report,
        params={**report.params, "evaluate": True, "candidate_corrections": list(request.candidate_corrections)},
    )
    return dataclasses.replace(
        report,
        recommendations=recommend(report, evaluations=evaluations, projects=projects),
        timings={**report.timings, "evaluation": time.perf_counter() - started},
    )


def _report_label(request: QCReportRequest) -> str:
    text = request.title or (
        request.project_roots[0].name if len(request.project_roots) == 1 else f"{len(request.project_roots)}_projects"
    )
    return _UNSAFE_LABEL.sub("_", text).strip("._")[:60] or "projects"


def _skipped_sections(request: QCReportRequest) -> dict[str, str]:
    """Requested report parts this build cannot produce, each with what to do instead."""
    skipped = {
        f"embedding:{method}": "The batch-QC report draws PCA views only; open the projects in the Data Viewer "
        f"for a {method} map."
        for method in request.embedding_methods
        if method != "pca"
    }
    if "pdf" in request.formats:
        skipped["pdf"] = "No PDF renderer in this build: open report.html in a browser and Print -> Save as PDF."
    skipped["classifier"] = (
        "Classifier transfer needs annotated cells loaded from two or more batches, which bfs qc_report does not "
        "load yet; run bfs2.classification.cross_validation.batch_effect_report on the annotations."
        if request.run_classifier_gap
        else "Turned off (qc_run_classifier_gap)."
    )
    return skipped


def _qc_result(
    request: QCReportRequest, report: BatchQCReport, exported: ExportedReport, skipped: dict[str, str]
) -> QCReportResult:
    from collections import Counter

    from .analytics.batch_qc.report import CSV_NAMES

    skills = [m for m in report.mixing if m.metric == "classifier_skill" and m.value is not None]
    skill = next((m for m in skills if m.group == report.overall_group), None) or max(
        skills, key=lambda m: m.value or 0.0, default=None
    )
    return QCReportResult(
        analysis_id=request.analysis_id,
        run_id=request.run_id,
        success=True,
        output_dir=exported.directory,
        html_path=exported.files.get("html"),
        json_path=exported.files.get("json"),
        csv_paths={name: exported.files[name] for name in CSV_NAMES if name in exported.files},
        n_batches=len(report.batches),
        n_objects=sum(report.batch_n.values()),
        n_features_scored=len(report.features),
        overall_grade=report.overall_grade,
        overall_group=report.overall_group,
        severity_counts=dict(Counter(group.grade for group in report.groups)),
        batch_classifier_balanced_accuracy=skill.details.get("balanced_accuracy") if skill else None,
        chance_accuracy=1.0 / len(report.batches) if report.batches else None,
        recommendations=[rec.to_dict() for rec in report.recommendations],
        skipped_sections={**skipped, **exported.skipped},
        warnings=list(report.warnings),
        manifest_path=exported.files.get("provenance"),
    )


def _qc_report(
    request: QCReportRequest, progress_callback: ProgressCallbackType, output_callback: OutputCallbackType
) -> QCReportResult:
    from .analytics.batch_qc.corrections import InputFile
    from .analytics.batch_qc.report import export_report

    def progress(step: int, message: str) -> None:
        if progress_callback:
            progress_callback("qc_report", step, 4, message)

    def say(message: str) -> None:
        if output_callback:
            output_callback(message)

    warnings: list[str] = []
    progress(0, f"Opening {len(request.project_roots)} project(s)")
    store = _open_project_store(request.project_roots, request.chain, request.predictions_name)
    try:
        progress(1, "Harvesting batch metadata")
        metadata = _harvested_metadata(store, warnings)
        scene_column = _scene_column(store)
        features = _feature_columns(store, request.feature_families)
        inputs = [
            InputFile.from_path(p.features_file, chain=p.chain, dataset_id=p.entry.dataset_id) for p in store.projects
        ]
        roots = {p.entry.dataset_id: p.entry.root for p in store.projects}
        progress(2, f"Reading {len(features)} feature columns")
        support = [
            scene_column,
            *_batch_sources(request.batch_columns),
            *(_AUTO_BIOLOGY_COLUMNS if tuple(request.biology_columns) == ("auto",) else request.biology_columns),
            request.unit_column,
            request.bridge_column,
            request.control_column,
        ]
        loaded = _load_frame(store, [*support, *features], metadata)
        frame = _with_metadata(loaded, metadata, scene_column, _own_columns(store))
    finally:
        store.close()

    frame, batch_column, how = _assign_batch(frame, request.batch_columns, request.batch_map, roots)
    _require_columns(frame, [request.control_column], "Control column")
    biology = _biology_columns(frame, request.biology_columns, batch_column)
    say(f"{len(frame):,} objects from {len(roots)} project(s); batch = {batch_column} ({how})")
    progress(3, "Measuring batch effects")
    report = _run_report_engine(
        frame,
        request,
        features=features,
        batch_column=batch_column,
        biology=biology,
        progress_callback=progress_callback,
    )
    report = dataclasses.replace(report, warnings=(*warnings, *report.warnings))

    progress(4, "Writing the report")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exported = export_report(
        report,
        request.output_dir / f"qc_report_{_report_label(request)}_{stamp}",
        [f for f in request.formats if f != "pdf"],
        frame=frame,
        inputs=inputs,
        title=request.title or None,
        hash_inputs=request.hash_inputs,
    )
    record = {f.name: getattr(request, f.name) for f in dataclasses.fields(request)}
    (exported.directory / "request.json").write_text(
        json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8", newline="\n"
    )
    say(
        f"Overall: {report.overall_grade}"
        + (f" ({report.overall_group})" if report.overall_group else "")
        + f"; {len(report.recommendations)} recommendation(s)"
    )
    return _qc_result(request, report, exported, _skipped_sections(request))


def run_qc_report(
    request: QCReportRequest,
    progress_callback: ProgressCallbackType = None,
    output_callback: OutputCallbackType = None,
) -> QCReportResult:
    """
    Write a batch-effect QC report over one or more projects (``bfs qc_report``).

    Reads every project's features table (a parquet copy is cached per user, never inside a
    project), joins the harvested per-scene batch metadata, defines the batch
    (``request.batch_columns`` / ``batch_map``, see :func:`_assign_batch`), grades the batch
    effect per feature group with :func:`bfs2.analytics.batch_qc.engine.run_batch_qc`, tries the
    allowed ``candidate_corrections`` on the QC sample, and writes
    ``<output_dir>/qc_report_<label>_<timestamp>/`` (``report.html`` opens offline, plus
    ``report.json``, ``provenance.json``, the CSV tables and ``request.json``). Nothing is written
    into the projects. Failures are returned as ``success=False`` with the error message.
    """
    from .utils.context import context_scope

    log = _get_logger()
    started_at = datetime.now().isoformat()
    start_time = time.perf_counter()
    with context_scope(run_id=request.run_id, analysis_id=request.analysis_id, stage="qc_report"):
        log.info(f"Starting batch-QC report over {len(request.project_roots)} project(s) -> {request.output_dir}")
        try:
            result = _qc_report(request, progress_callback, output_callback)
            log.info(f"Batch-QC report written to {result.output_dir} (overall {result.overall_grade})")
        except Exception as e:
            log.error(f"Batch-QC report failed: {_error_text(e)}")
            result = QCReportResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=False,
                error_message=_error_text(e),
            )
    result.started_at = started_at
    result.completed_at = datetime.now().isoformat()
    result.duration_seconds = time.perf_counter() - start_time
    return result


def _rounded(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _batch_effect_metrics(frame: pd.DataFrame, columns: Sequence[str], batch_column: str, group: str) -> dict[str, Any]:
    """Median eps2 and the mixing metrics of ``columns``, on the seeded per-batch sample the QC report uses."""
    import numpy as np

    from .analytics.batch_qc.metrics import univariate_stats
    from .analytics.batch_qc.mixing import mixing_metrics

    stats, _ = univariate_stats(frame, columns, batch_column)
    eps2 = [s.eps2 for s in stats if s.eps2 is not None]
    metrics: dict[str, Any] = {"eps2_median": float(np.median(eps2)) if eps2 else None, "n_features_scored": len(eps2)}
    metrics.update({m.metric: m.value for m in mixing_metrics(frame, columns, batch_column, group=group)})
    return metrics


def _batch_correct(
    request: BatchCorrectionRequest,
    progress_callback: ProgressCallbackType,
    output_callback: OutputCallbackType,
) -> BatchCorrectionResult:
    from .analytics.batch_qc.corrections import (
        DEFAULT_ID_COLUMNS,
        PROVENANCE_NAME,
        CorrectionProvenance,
        InputFile,
        correct,
        write_corrected_table,
    )
    from .analytics.batch_qc.metrics import feature_groups, select_qc_features

    def progress(step: int, message: str) -> None:
        if progress_callback:
            progress_callback("batch_correct", step, 4, message)

    def say(message: str) -> None:
        if output_callback:
            output_callback(message)

    group = request.group
    warnings: list[str] = []
    progress(0, f"Opening {len(request.project_roots)} project(s)")
    store = _open_project_store(request.project_roots, request.chain, request.predictions_name)
    try:
        metadata = _harvested_metadata(store, warnings)
        scene_column = _scene_column(store)
        features = _feature_columns(store, request.feature_families)
        inputs = tuple(
            InputFile.from_path(p.features_file, chain=p.chain, dataset_id=p.entry.dataset_id) for p in store.projects
        )
        roots = {p.entry.dataset_id: p.entry.root for p in store.projects}
        progress(1, f"Reading {len(features)} feature columns")
        loaded = _load_frame(
            store,
            [
                *DEFAULT_ID_COLUMNS,
                scene_column,
                *_batch_sources(request.batch_columns),
                request.control_column,
                *request.covariates,
                *features,
            ],
            metadata,
        )
        frame = _with_metadata(loaded, metadata, scene_column, _own_columns(store))
    finally:
        store.close()

    frame, batch_column, how = _assign_batch(frame, request.batch_columns, request.batch_map, roots)
    _require_columns(frame, [request.control_column, *request.covariates], "Control or covariate column(s)")
    batched = frame[batch_column].notna().to_numpy(dtype=bool)
    if not batched.any():
        raise ValueError(f"No row has a {batch_column} value; choose a batch column the projects record.")
    if not batched.all():
        # As bfs qc_report: correct() refuses a row without a batch, so the report's command would always fail.
        warnings.append(
            f"{int((~batched).sum())} row(s) without a {batch_column} value were left out of the corrected table, "
            "as bfs qc_report leaves them out."
        )
        frame = frame[batched]
    columns, dropped = select_qc_features(frame, features)
    if dropped:
        warnings.append(f"{len(dropped)} column(s) left uncorrected (identifier, constant or mostly missing).")
    if group:
        groups = feature_groups(columns)
        if group not in groups:
            raise ValueError(f"Feature group {group!r} has no correctable column. Groups present: {sorted(groups)}.")
        columns = groups[group]
    if request.exclude_columns:
        absent = [c for c in request.exclude_columns if c not in columns]
        if absent:
            warnings.append(f"{len(absent)} excluded column(s) were not among the columns to correct: {absent[:5]}.")
        columns = [c for c in columns if c not in request.exclude_columns]
        if not columns:
            raise ValueError(
                f"exclude_columns leaves no column to correct (group {group or 'all'!r}). Exclude fewer columns."
            )
    say(f"{len(frame):,} objects, batch = {batch_column} ({how}); correcting {len(columns)} column(s)")

    progress(2, f"Applying {request.method}")
    control_mask = None
    if request.control_column:
        control_mask = (
            (frame[request.control_column].astype("string") == request.control_label).fillna(False).to_numpy(bool)
        )
    outcome = correct(
        frame,
        columns,
        request.method,
        batch_column,
        control_mask=control_mask,
        covariates=request.covariates,
        reference_batch=request.reference_batch or None,
    )
    if outcome.warnings:
        warnings.append(f"{len(outcome.warnings)} column/batch pair(s) were estimated from few values.")

    progress(3, "Measuring before and after")
    before = _batch_effect_metrics(frame, columns, batch_column, group or "all")
    after = _batch_effect_metrics(outcome.frame, columns, batch_column, group or "all")
    say(f"Median eps2 {_rounded(before['eps2_median'])} -> {_rounded(after['eps2_median'])}")

    progress(4, "Writing the corrected table")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    notes = [f"batch: {batch_column} ({how})"]
    if group:
        notes.append(f"feature group: {group}")
    if request.exclude_columns:
        notes.append(f"left uncorrected: {', '.join(request.exclude_columns)}")
    table = write_corrected_table(
        outcome,
        [c for c in DEFAULT_ID_COLUMNS if c in frame.columns],
        request.output_dir / f"{stamp}_{outcome.method}",
        CorrectionProvenance(
            inputs=inputs,
            batch_columns=tuple(batch_column.split("+")),
            metrics_before=before,
            metrics_after=after,
            notes=(*notes, *warnings),
        ),
    )
    return BatchCorrectionResult(
        analysis_id=request.analysis_id,
        run_id=request.run_id,
        success=True,
        corrected_path=table,
        provenance_path=table.parent / PROVENANCE_NAME,
        method=outcome.method,
        n_rows=len(frame),
        n_features_corrected=len(outcome.columns),
        metrics_before=before,
        metrics_after=after,
        warnings=warnings,
        manifest_path=table.parent / PROVENANCE_NAME,
    )


def run_batch_correct(
    request: BatchCorrectionRequest,
    progress_callback: ProgressCallbackType = None,
    output_callback: OutputCallbackType = None,
) -> BatchCorrectionResult:
    """
    Write a batch-corrected copy of the projects' features (``bfs batch_correct``).

    Reads the projects the way :func:`run_qc_report` does, applies ``request.method`` to the
    numeric feature columns (only those of the QC feature ``request.group``, e.g. ``intensity:C1``,
    when given) and writes ``<output_dir>/<timestamp>_<method>/features_corrected.parquet`` with every
    loaded column and a ``provenance.json`` holding the inputs, the fitted parameters and the
    batch-effect metrics before and after. Rows without a batch value are left out of it, as the
    report leaves them out (a warning and a provenance note give the count). The output may never
    sit in a project's ``features/``. Failures are returned as ``success=False`` with the error message.
    """
    from .utils.context import context_scope

    log = _get_logger()
    started_at = datetime.now().isoformat()
    start_time = time.perf_counter()
    with context_scope(run_id=request.run_id, analysis_id=request.analysis_id, stage="batch_correct"):
        log.info(f"Starting batch correction ({request.method}) of {len(request.project_roots)} project(s)")
        try:
            result = _batch_correct(request, progress_callback, output_callback)
            log.info(f"Batch-corrected table written to {result.corrected_path}")
        except Exception as e:
            log.error(f"Batch correction failed: {_error_text(e)}")
            result = BatchCorrectionResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=False,
                error_message=_error_text(e),
                method=request.method,
            )
    result.started_at = started_at
    result.completed_at = datetime.now().isoformat()
    result.duration_seconds = time.perf_counter() - start_time
    return result


# --- end batch-effect QC report and batch correction (P3-13)


def run_denoise_profile(request: DenoiseProfileRequest) -> DenoiseProfileResult:
    """Profile the request's plates, match each to the reference and persist the constants.

    See :mod:`bfs2.preprocessing.denoise_profile`. Each plate's matched ``const_ch`` recast is
    written into its own processing CSV (unless ``write_csv`` is off); the shared report JSON
    is always written. Failures are returned as ``success=False`` with the error message.
    """
    from .preprocessing.denoise_profile import plate_table, profile_projects

    log = _get_logger()
    started, t0 = datetime.now().isoformat(), time.time()
    common: dict[str, Any] = {"analysis_id": request.analysis_id, "run_id": request.run_id, "started_at": started}
    try:
        report = profile_projects(
            request.project_roots,
            scope=request.scope,
            scenes=request.scenes,
            timepoints=request.timepoints,
            reference=request.reference,
            anchor=request.anchor,
            anchor_pct=request.anchor_pct,
            shared_json=request.shared_json,
            write_csv=request.write_csv,
        )
    except Exception as exc:  # noqa: BLE001 - reported to the caller, not swallowed
        log.error(f"Denoise profile failed: {exc}")
        return DenoiseProfileResult(
            **common,
            success=False,
            error_message=str(exc),
            completed_at=datetime.now().isoformat(),
            duration_seconds=time.time() - t0,
        )
    return DenoiseProfileResult(
        **common,
        success=True,
        json_path=Path(report["json_path"]),
        reference=str(report["reference"]),
        reference_fraction=dict(report["reference_fraction"]),
        plates=plate_table(report),
        warnings=list(report["warnings"]),
        completed_at=datetime.now().isoformat(),
        duration_seconds=time.time() - t0,
    )


def run_plugins(
    request: PluginsRequest,
    progress_callback: ProgressCallbackType = None,
    output_callback: OutputCallbackType = None,
) -> PluginsResult:
    """
    Run the plugins stage.

    Discovers plugins from ``request.project_plugins_dir`` (defaulting to
    ``<output_dir>/plugins``) layered over the built-in plugin directory,
    runs each plugin in ``request.plugin_names``, and writes per-plugin
    ``manifest.json`` files. Outputs land under
    ``<output_dir>/plugin_output/<plugin_id>/`` so the subsequent
    postprocess stage's ``discover_plugin_outputs`` pass can package them
    into OME-Zarr and the project manifest in the same run.

    Args:
        request: PluginsRequest with selected names, per-plugin params, and
            a pre-collected ``input_images`` dict
        progress_callback: Optional callback for progress updates
        output_callback: Optional callback for log messages

    Returns:
        PluginsResult capturing per-plugin success, written manifest paths,
        and an aggregated artifact manifest.
    """
    from .plugins import builtin_plugins_dir, discover_all_plugins
    from .postprocessing.plugin_manifest import write_plugin_manifest
    from .utils.context import context_scope
    from .utils.timer import performance_timer

    log = _get_logger()
    started_at = datetime.now().isoformat()
    start_time = time.perf_counter()

    with context_scope(
        run_id=request.run_id,
        analysis_id=request.analysis_id,
        stage="plugins",
    ):
        log.info(f"Starting plugins: names={request.plugin_names}")
        _processing_log_path = _write_processing_log(request, "plugins")

        plugin_results: dict[str, Any] = {}
        manifests_written: list[Path] = []
        plugins_run: list[str] = []
        plugins_failed: list[str] = []
        artifacts = ArtifactManifest()

        try:
            with performance_timer("plugins_total"):
                project_plugins_dir = request.project_plugins_dir or (request.output_dir / "plugins")
                plugins = discover_all_plugins(project_plugins_dir, builtin_plugins_dir())

                if not plugins:
                    raise RuntimeError(f"No plugins discoverable in {project_plugins_dir} or built-in dir")

                total = len(request.plugin_names)
                for idx, name in enumerate(request.plugin_names):
                    if progress_callback:
                        progress_callback("plugins", idx, total, f"Running plugin {name}")

                    if name not in plugins:
                        msg = f"Plugin '{name}' not found. Available: {list(plugins.keys())}"
                        log.error(msg)
                        plugins_failed.append(name)
                        if request.stop_on_error:
                            raise RuntimeError(msg)
                        continue

                    plugin = plugins[name]
                    widget_params = request.plugin_params.get(plugin.plugin_id, {})

                    validation_error = plugin.validate_inputs(widget_params, request.input_images)
                    if validation_error:
                        log.error(f"Plugin '{name}' validation failed: {validation_error}")
                        plugins_failed.append(name)
                        if request.stop_on_error:
                            raise RuntimeError(validation_error)
                        continue

                    try:
                        plugin_result = plugin.run(widget_params, request.output_dir, request.input_images)
                    except Exception as exc:
                        log.error(f"Plugin '{name}' raised: {exc}")
                        plugins_failed.append(name)
                        if request.stop_on_error:
                            raise
                        continue

                    plugin_results[plugin.plugin_id] = plugin_result

                    if not plugin_result.success:
                        log.error(f"Plugin '{name}' failed: {plugin_result.error_message}")
                        plugins_failed.append(name)
                        if request.stop_on_error:
                            raise RuntimeError(plugin_result.error_message or f"Plugin {name} failed")
                        continue

                    plugins_run.append(name)

                    layout = plugin.output_layout(request.output_dir)
                    try:
                        manifest_path = write_plugin_manifest(layout, plugin, plugin_result, widget_params)
                        if manifest_path is not None:
                            manifests_written.append(manifest_path)
                    except Exception as manifest_exc:
                        log.warning(f"Failed to write plugin manifest for '{name}': {manifest_exc}")

                    for artifact in plugin_result.artifacts:
                        artifact_name = f"{plugin.plugin_id}/{artifact.kind}/{artifact.path.name}"
                        size_bytes = artifact.path.stat().st_size if artifact.path.is_file() else None
                        artifacts.add_artifact(artifact_name, artifact.path, size_bytes=size_bytes)

                if progress_callback:
                    progress_callback("plugins", total, total, "Plugins complete")

                result = PluginsResult(
                    analysis_id=request.analysis_id,
                    run_id=request.run_id,
                    success=len(plugins_failed) == 0,
                    error_message=(
                        f"{len(plugins_failed)} plugin(s) failed: {plugins_failed}" if plugins_failed else None
                    ),
                    plugin_results=plugin_results,
                    manifests_written=manifests_written,
                    plugins_run=plugins_run,
                    plugins_failed=plugins_failed,
                    artifacts=artifacts,
                    summary_metrics={
                        "num_plugins_requested": total,
                        "num_plugins_run": len(plugins_run),
                        "num_plugins_failed": len(plugins_failed),
                    },
                    started_at=started_at,
                    completed_at=datetime.now().isoformat(),
                    duration_seconds=time.perf_counter() - start_time,
                )

        except Exception as e:
            log.error(f"Plugins stage failed: {e}")
            result = PluginsResult(
                analysis_id=request.analysis_id,
                run_id=request.run_id,
                success=False,
                error_message=str(e),
                plugin_results=plugin_results,
                manifests_written=manifests_written,
                plugins_run=plugins_run,
                plugins_failed=plugins_failed,
                artifacts=artifacts,
                started_at=started_at,
                completed_at=datetime.now().isoformat(),
                duration_seconds=time.perf_counter() - start_time,
            )

    _complete_processing_log(_processing_log_path, result.duration_seconds, result)
    result.manifest_path = _write_manifest(request, result)

    return result


def _build_artifact_manifest(outputs: dict) -> dict:
    """Build artifact manifest from outputs dictionary.

    Args:
        outputs: Dictionary of output artifacts

    Returns:
        Manifest dictionary with outputs
    """
    return {"outputs": outputs}


def _build_summary_metrics(success: bool, outputs: dict, errors: list) -> dict:
    """Build summary metrics from pipeline results.

    Args:
        success: Whether the pipeline run was successful
        outputs: Dictionary of output artifacts
        errors: List of error messages

    Returns:
        Metrics dictionary with success status and counts
    """
    return {
        "success": success,
        "output_count": len(outputs),
        "error_count": len(errors),
    }


def run_pipeline(
    request: PipelineRequest,
    progress_callback: ProgressCallbackType = None,
    output_callback: OutputCallbackType = None,
) -> PipelineResult:
    """
    Run the full analysis pipeline.

    Executes multiple stages in sequence (preprocess, segment, track, features).

    Args:
        request: PipelineRequest with all pipeline parameters
        progress_callback: Optional callback for progress updates
        output_callback: Optional callback for log messages

    Returns:
        PipelineResult with all stage results
    """
    from .utils.context import context_scope
    from .utils.run_logger import get_run_logger
    from .utils.timer import performance_timer

    log = _get_logger()
    started_at = datetime.now().isoformat()
    start_time = time.perf_counter()

    # Initialize run logger for timing tracking (pipeline manages the run)
    run_logger = get_run_logger()
    run_logger.start_run(
        run_id=request.run_id,
        analysis_id=request.analysis_id,
        output_dir=request.output_dir,
        input_file=str(request.input_path),
    )

    with context_scope(
        run_id=request.run_id,
        analysis_id=request.analysis_id,
        stage="pipeline",
    ):
        log.info(f"Starting pipeline: input={request.input_path}, stages={request.stages}")
        _processing_log_path = _write_processing_log(request, "pipeline")

        result = PipelineResult(
            analysis_id=request.analysis_id,
            run_id=request.run_id,
            started_at=started_at,
        )

        stages_completed = []
        stages_failed = []

        try:
            with performance_timer("pipeline_total"):
                # Run each stage in order
                # Heterogeneous dispatch: each entry pairs a different
                # run_* function with its own request type, so mypy joins
                # the callables to `object` unless the shape is declared.
                stage_map: dict[str, tuple[Callable[..., Any], Any, str]] = {
                    "preprocess": (run_preprocessing, request.preprocess, "preprocess"),
                    "segment": (run_segmentation, request.segmentation, "segmentation"),
                    "track": (run_tracking, request.tracking, "tracking"),
                    "features": (run_features, request.features, "features"),
                    "classify": (run_classification, request.classification, "classification"),
                    "plugins": (run_plugins, request.plugins, "plugins"),
                }

                for stage_name in request.stages:
                    if stage_name not in stage_map:
                        log.warning(f"Unknown stage: {stage_name}")
                        continue

                    run_fn, stage_request, result_attr = stage_map[stage_name]

                    if stage_request is None:
                        log.info(f"Skipping {stage_name} (no request provided)")
                        continue

                    # Propagate run_id to stage request
                    stage_request.run_id = request.run_id
                    stage_request.analysis_id = request.analysis_id
                    stage_request.output_dir = request.output_dir

                    log.info(f"Running stage: {stage_name}")

                    if progress_callback:
                        stage_idx = request.stages.index(stage_name)
                        progress_callback(
                            "pipeline",
                            stage_idx,
                            len(request.stages),
                            f"Running {stage_name}",
                        )

                    stage_result = run_fn(
                        stage_request,
                        progress_callback=progress_callback,
                        output_callback=output_callback,
                    )

                    # Store stage result
                    setattr(result, result_attr, stage_result)

                    if stage_result.success:
                        stages_completed.append(stage_name)
                    else:
                        stages_failed.append(stage_name)
                        if request.stop_on_error:
                            raise RuntimeError(f"Stage {stage_name} failed: {stage_result.error_message}")

                result.stages_completed = stages_completed
                result.stages_failed = stages_failed
                result.success = len(stages_failed) == 0

                if progress_callback:
                    progress_callback("pipeline", len(request.stages), len(request.stages), "Pipeline complete")

                # Mark the overall run as completed or failed
                if result.success:
                    run_logger.complete_run()
                else:
                    run_logger.fail_run(f"Pipeline completed with {len(stages_failed)} failed stages")

        except Exception as e:
            log.error(f"Pipeline failed: {e}")
            result.success = False
            result.error_message = str(e)
            result.stages_completed = stages_completed
            result.stages_failed = stages_failed
            # Mark run as failed
            run_logger.fail_run(str(e))

        result.completed_at = datetime.now().isoformat()
        result.duration_seconds = time.perf_counter() - start_time

    # Complete processing log with runtime data
    _complete_processing_log(_processing_log_path, result.duration_seconds, result)

    # Write manifest
    result.manifest_path = _write_manifest(request, result)

    return result


def load_params_csv(csv_path: str | Path) -> dict:
    """Load parameters from CSV file.

    Args:
        csv_path: Path to CSV parameter file

    Returns:
        Dictionary of parameter key-value pairs
    """
    from .config.params_io import load_params_csv as _load_params

    return _load_params(Path(csv_path))
