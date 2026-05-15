"""
BFS2 Custom Exception Hierarchy.

This module defines a structured exception hierarchy for all BFS2 errors,
enabling precise error handling and informative error messages.

Usage:
    from bfs2.exceptions import BFS2Error, SegmentationError, ConfigurationError

    try:
        run_segmentation(request)
    except SegmentationError as e:
        print(f"Segmentation failed: {e}")
    except BFS2Error as e:
        print(f"BFS2 error: {e}")
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "BFS2Error",
    "ConfigurationError",
    "ValidationError",
    "FileNotFoundError",
    "PreprocessingError",
    "SegmentationError",
    "TrackingError",
    "FeatureExtractionError",
    "ClassificationError",
    "GPUError",
    "MemoryError",
    "PipelineError",
    "DependencyError",
]


class BFS2Error(Exception):
    """
    Base exception for all BFS2 errors.

    Attributes:
        message: Human-readable error message
        stage: Pipeline stage where error occurred
        details: Additional context as key-value pairs
    """

    def __init__(
        self,
        message: str,
        stage: str | None = None,
        details: dict[str, Any] | None = None,
    ):
        self.message = message
        self.stage = stage
        self.details = details or {}
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        """Format the error message with context."""
        msg = self.message
        if self.stage:
            msg = f"[{self.stage}] {msg}"
        if self.details:
            detail_str = ", ".join(f"{k}={v}" for k, v in self.details.items())
            msg = f"{msg} ({detail_str})"
        return msg

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "stage": self.stage,
            "details": self.details,
        }


class ConfigurationError(BFS2Error):
    """
    Invalid configuration or parameters.

    Raised when:
    - Required configuration values are missing
    - Configuration values are out of valid range
    - Configuration file cannot be parsed
    """

    def __init__(
        self,
        message: str,
        parameter: str | None = None,
        value: Any = None,
        **kwargs,
    ):
        details = kwargs.pop("details", {})
        if parameter:
            details["parameter"] = parameter
        if value is not None:
            details["value"] = str(value)
        super().__init__(message, stage="configuration", details=details, **kwargs)


class ValidationError(BFS2Error):
    """
    Input validation failed.

    Raised when:
    - Input data doesn't match expected format
    - Required fields are missing
    - Data constraints are violated
    """

    def __init__(
        self,
        message: str,
        field: str | None = None,
        constraint: str | None = None,
        **kwargs,
    ):
        details = kwargs.pop("details", {})
        if field:
            details["field"] = field
        if constraint:
            details["constraint"] = constraint
        super().__init__(message, stage="validation", details=details, **kwargs)


class FileNotFoundError(BFS2Error):
    """
    Required file or directory not found.

    Raised when:
    - Input file doesn't exist
    - Output directory doesn't exist and can't be created
    - Required intermediate file is missing
    """

    def __init__(
        self,
        message: str,
        path: str | None = None,
        **kwargs,
    ):
        details = kwargs.pop("details", {})
        if path:
            details["path"] = str(path)
        super().__init__(message, details=details, **kwargs)


class PreprocessingError(BFS2Error):
    """
    Error during preprocessing stage.

    Raised when:
    - Denoising fails
    - Black reference subtraction fails
    - Z-attenuation correction fails
    - Image format is unsupported
    """

    def __init__(self, message: str, **kwargs):
        super().__init__(message, stage="preprocessing", **kwargs)


class SegmentationError(BFS2Error):
    """
    Error during segmentation stage.

    Raised when:
    - Cellpose model fails to load
    - Segmentation produces no objects
    - Memory allocation fails
    - GPU inference fails
    """

    def __init__(
        self,
        message: str,
        timepoint: int | None = None,
        **kwargs,
    ):
        details = kwargs.pop("details", {})
        if timepoint is not None:
            details["timepoint"] = timepoint
        super().__init__(message, stage="segmentation", details=details, **kwargs)


class TrackingError(BFS2Error):
    """
    Error during tracking stage.

    Raised when:
    - No valid tracks can be created
    - Cost matrix computation fails
    - OR-Tools optimization fails
    - Track validation fails
    """

    def __init__(
        self,
        message: str,
        frame: int | None = None,
        **kwargs,
    ):
        details = kwargs.pop("details", {})
        if frame is not None:
            details["frame"] = frame
        super().__init__(message, stage="tracking", details=details, **kwargs)


class FeatureExtractionError(BFS2Error):
    """
    Error during feature extraction stage.

    Raised when:
    - Feature computation fails
    - Output writing fails
    - Memory limits exceeded
    """

    def __init__(
        self,
        message: str,
        measurement: str | None = None,
        **kwargs,
    ):
        details = kwargs.pop("details", {})
        if measurement:
            details["measurement"] = measurement
        super().__init__(message, stage="features", details=details, **kwargs)


class ClassificationError(BFS2Error):
    """
    Error during classification stage.

    Raised when:
    - Model training fails
    - Prediction fails
    - Invalid class labels
    """

    def __init__(
        self,
        message: str,
        classifier: str | None = None,
        **kwargs,
    ):
        details = kwargs.pop("details", {})
        if classifier:
            details["classifier"] = classifier
        super().__init__(message, stage="classification", details=details, **kwargs)


class GPUError(BFS2Error):
    """
    GPU-related error.

    Raised when:
    - No GPU available when required
    - GPU memory allocation fails
    - CUDA error occurs
    - GPU synchronization fails
    """

    def __init__(
        self,
        message: str,
        device: int | None = None,
        cuda_error: str | None = None,
        **kwargs,
    ):
        details = kwargs.pop("details", {})
        if device is not None:
            details["device"] = device
        if cuda_error:
            details["cuda_error"] = cuda_error
        super().__init__(message, stage="gpu", details=details, **kwargs)


class MemoryError(BFS2Error):
    """
    Memory-related error.

    Raised when:
    - System memory allocation fails
    - GPU memory allocation fails
    - Batch size too large for available memory
    """

    def __init__(
        self,
        message: str,
        required_mb: float | None = None,
        available_mb: float | None = None,
        **kwargs,
    ):
        details = kwargs.pop("details", {})
        if required_mb is not None:
            details["required_mb"] = required_mb
        if available_mb is not None:
            details["available_mb"] = available_mb
        super().__init__(message, stage="memory", details=details, **kwargs)


class PipelineError(BFS2Error):
    """
    Pipeline orchestration error.

    Raised when:
    - Stage dependency not met
    - Pipeline configuration invalid
    - Stage cannot be resumed
    """

    def __init__(
        self,
        message: str,
        failed_stage: str | None = None,
        completed_stages: list | None = None,
        **kwargs,
    ):
        details = kwargs.pop("details", {})
        if failed_stage:
            details["failed_stage"] = failed_stage
        if completed_stages:
            details["completed_stages"] = completed_stages
        super().__init__(message, stage="pipeline", details=details, **kwargs)


class DependencyError(BFS2Error):
    """
    Missing optional dependency.

    Raised when:
    - Optional package not installed
    - Package version incompatible
    """

    def __init__(
        self,
        message: str,
        package: str | None = None,
        install_hint: str | None = None,
        **kwargs,
    ):
        details = kwargs.pop("details", {})
        if package:
            details["package"] = package
        if install_hint:
            details["install_hint"] = install_hint
        super().__init__(message, stage="dependency", details=details, **kwargs)
