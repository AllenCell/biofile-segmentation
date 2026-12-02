"""
BFS2 Type Definitions.

This package provides typed request/result dataclasses for the public API,
along with optional Pydantic models for validation at service boundaries.

Usage:
    from bfs2.types import SegmentationRequest, SegmentationResult

    request = SegmentationRequest(
        input_path=Path("data/image.nd2"),
        channel="DAPI",
    )
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

# Lazy imports
_LAZY_IMPORTS = {
    # Requests
    "BaseRequest": (".requests", "BaseRequest"),
    # Narrows a CSV/CLI string to a request field's Literal, with validation.
    "as_literal": (".requests", "as_literal"),
    "BOUNDARY_MODES": (".requests", "BOUNDARY_MODES"),
    "PreprocessRequest": (".requests", "PreprocessRequest"),
    "SegmentationRequest": (".requests", "SegmentationRequest"),
    "TrainingRequest": (".requests", "TrainingRequest"),
    "LabelFreeTrainingRequest": (".requests", "LabelFreeTrainingRequest"),
    "TrackingRequest": (".requests", "TrackingRequest"),
    "FeatureRequest": (".requests", "FeatureRequest"),
    "ClassificationRequest": (".requests", "ClassificationRequest"),
    "ProfilingRequest": (".requests", "ProfilingRequest"),
    "VisualizationExportRequest": (".requests", "VisualizationExportRequest"),
    "MaxProjectionExportRequest": (".requests", "MaxProjectionExportRequest"),
    "ZStackMovieExportRequest": (".requests", "ZStackMovieExportRequest"),
    "TrackOverlayExportRequest": (".requests", "TrackOverlayExportRequest"),
    "FeatureHeatmapExportRequest": (".requests", "FeatureHeatmapExportRequest"),
    "MontageExportRequest": (".requests", "MontageExportRequest"),
    "TimepointSeriesExportRequest": (".requests", "TimepointSeriesExportRequest"),
    "PipelineRequest": (".requests", "PipelineRequest"),
    # Results
    "BaseResult": (".results", "BaseResult"),
    "PreprocessResult": (".results", "PreprocessResult"),
    "SegmentationResult": (".results", "SegmentationResult"),
    "TrainingResult": (".results", "TrainingResult"),
    "LabelFreeTrainingResult": (".results", "LabelFreeTrainingResult"),
    "TrackingResult": (".results", "TrackingResult"),
    "FeatureResult": (".results", "FeatureResult"),
    "ClassificationResult": (".results", "ClassificationResult"),
    "ProfilingResult": (".results", "ProfilingResult"),
    "DiagnosticReportResult": (".results", "DiagnosticReportResult"),
    "VisualizationExportResult": (".results", "VisualizationExportResult"),
    "PipelineResult": (".results", "PipelineResult"),
    "ArtifactManifest": (".results", "ArtifactManifest"),
    # Data Viewer contracts
    "EmbeddingRequest": (".requests", "EmbeddingRequest"),
    "QCReportRequest": (".requests", "QCReportRequest"),
    "BatchCorrectionRequest": (".requests", "BatchCorrectionRequest"),
    "EmbeddingResult": (".results", "EmbeddingResult"),
    "QCReportResult": (".results", "QCReportResult"),
    "BatchCorrectionResult": (".results", "BatchCorrectionResult"),
    # Protocols
    "ProgressCallback": (".protocols", "ProgressCallback"),
    "OutputCallback": (".protocols", "OutputCallback"),
    "ProgressCallbackType": (".protocols", "ProgressCallbackType"),
    "OutputCallbackType": (".protocols", "OutputCallbackType"),
}

if TYPE_CHECKING:
    from .protocols import (
        OutputCallback,
        OutputCallbackType,
        ProgressCallback,
        ProgressCallbackType,
    )
    from .requests import (
        BaseRequest,
        BatchCorrectionRequest,
        ClassificationRequest,
        EmbeddingRequest,
        FeatureHeatmapExportRequest,
        FeatureRequest,
        LabelFreeTrainingRequest,
        MaxProjectionExportRequest,
        MontageExportRequest,
        PipelineRequest,
        PreprocessRequest,
        ProfilingRequest,
        QCReportRequest,
        SegmentationRequest,
        TimepointSeriesExportRequest,
        TrackingRequest,
        TrackOverlayExportRequest,
        TrainingRequest,
        VisualizationExportRequest,
        ZStackMovieExportRequest,
    )
    from .results import (
        ArtifactManifest,
        BaseResult,
        BatchCorrectionResult,
        ClassificationResult,
        DiagnosticReportResult,
        EmbeddingResult,
        FeatureResult,
        LabelFreeTrainingResult,
        PipelineResult,
        PreprocessResult,
        ProfilingResult,
        QCReportResult,
        SegmentationResult,
        TrackingResult,
        TrainingResult,
        VisualizationExportResult,
    )


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        module_path, attr_name = _LAZY_IMPORTS[name]
        module = importlib.import_module(module_path, __package__)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(_LAZY_IMPORTS.keys())


__all__ = list(_LAZY_IMPORTS.keys())
