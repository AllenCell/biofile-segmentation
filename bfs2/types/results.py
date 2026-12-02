"""
API Result Dataclasses for BFS2.

These dataclasses define the output contracts for all pipeline operations.
They capture success/failure status, output paths, metrics, and artifacts.

Design Principles:
- Always include success boolean and error_message
- Include timing information (started_at, completed_at, duration_seconds)
- Include manifest_path for provenance
- Include summary_metrics for quick inspection
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # annotation-only: importing them here would pull scipy/pandas into every result import
    import pandas as pd

__all__ = [
    "BaseResult",
    "ArtifactManifest",
    "PreprocessResult",
    "SegmentationResult",
    "TrainingResult",
    "LabelFreeTrainingResult",
    "TrackingResult",
    "FeatureResult",
    "ClassificationResult",
    "DiagnosticReportResult",
    "PluginsResult",
    "DenoiseProfileResult",
    "NullModelResult",
    "VisualizationExportResult",
    "PipelineResult",
]


@dataclass
class ArtifactManifest:
    """
    Describes output artifacts from a pipeline stage.

    Attributes:
        outputs: Map of artifact name to path
        checksums: Map of artifact name to checksum (SHA256)
        sizes_bytes: Map of artifact name to size in bytes
    """

    outputs: dict[str, Path] = field(default_factory=dict)
    checksums: dict[str, str] = field(default_factory=dict)
    sizes_bytes: dict[str, int] = field(default_factory=dict)

    def add_artifact(
        self,
        name: str,
        path: Path,
        checksum: str | None = None,
        size_bytes: int | None = None,
    ) -> None:
        """Add an artifact to the manifest."""
        self.outputs[name] = path
        if checksum:
            self.checksums[name] = checksum
        if size_bytes:
            self.sizes_bytes[name] = size_bytes

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "outputs": {k: str(v) for k, v in self.outputs.items()},
            "checksums": self.checksums,
            "sizes_bytes": self.sizes_bytes,
        }


@dataclass
class BaseResult:
    """
    Common fields for all API results.

    Attributes:
        analysis_id: Analysis identifier (from request)
        run_id: Run identifier (from request)
        success: Whether the operation succeeded
        error_message: Error message if failed
        manifest_path: Path to run manifest JSON
        started_at: ISO timestamp when started
        completed_at: ISO timestamp when completed
        duration_seconds: Total duration in seconds
    """

    analysis_id: str = ""
    run_id: str = ""
    success: bool = True
    error_message: str | None = None
    manifest_path: Path | None = None
    started_at: str = ""
    completed_at: str = ""
    duration_seconds: float = 0.0

    def is_success(self) -> bool:
        """Check if the operation was successful."""
        return self.success and self.error_message is None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "analysis_id": self.analysis_id,
            "run_id": self.run_id,
            "success": self.success,
            "error_message": self.error_message,
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "duration_seconds": round(self.duration_seconds, 4),
        }


@dataclass
class PreprocessResult(BaseResult):
    """
    Result from preprocessing pipeline.

    Attributes:
        output_dir: Directory containing preprocessed outputs
        channels_processed: List of channels that were processed
        timepoints_processed: Number of timepoints processed
        artifacts: Output artifact manifest
        summary_metrics: Summary statistics
    """

    output_dir: Path | None = None
    channels_processed: list[str] = field(default_factory=list)
    timepoints_processed: int = 0
    artifacts: ArtifactManifest | None = None
    summary_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        result.update(
            {
                "output_dir": str(self.output_dir) if self.output_dir else None,
                "channels_processed": self.channels_processed,
                "timepoints_processed": self.timepoints_processed,
                "artifacts": self.artifacts.to_dict() if self.artifacts else None,
                "summary_metrics": self.summary_metrics,
            }
        )
        return result


@dataclass
class SegmentationResult(BaseResult):
    """
    Result from segmentation pipeline.

    Attributes:
        masks_dir: Directory containing segmentation masks
        num_objects: Total number of objects segmented
        num_timepoints: Number of timepoints processed
        objects_per_timepoint: Objects count per timepoint
        artifacts: Output artifact manifest
        summary_metrics: Summary statistics (mean/std objects, sizes, etc.)
    """

    masks_dir: Path | None = None
    num_objects: int = 0
    num_timepoints: int = 0
    objects_per_timepoint: dict[int, int] = field(default_factory=dict)
    artifacts: ArtifactManifest | None = None
    summary_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        result.update(
            {
                "masks_dir": str(self.masks_dir) if self.masks_dir else None,
                "num_objects": self.num_objects,
                "num_timepoints": self.num_timepoints,
                "objects_per_timepoint": self.objects_per_timepoint,
                "artifacts": self.artifacts.to_dict() if self.artifacts else None,
                "summary_metrics": self.summary_metrics,
            }
        )
        return result


@dataclass
class TrainingResult(BaseResult):
    """
    Result from fine-tuning a custom Cellpose model.

    Attributes:
        model_path: Path to the saved fine-tuned model weights
        compartment: Which compartment the model was trained for ("nuclei"/"cell")
        base_model: Base model the fine-tune started from
        n_source_volumes: Number of 3D source (image, mask) pairs collected
        n_train_samples: Number of 2D training slices
        n_test_samples: Number of 2D held-out evaluation slices
        train_losses: Per-epoch training loss
        test_losses: Per-epoch held-out loss
        loss_curve_path: Path to the saved loss-curve PNG (if rendered)
        eval_metrics: Average precision per eval mode and IoU threshold
            (e.g. {"slice": {"0.5": 0.83}, "volume": {"0.5": 0.79}})
        artifacts: Output artifact manifest
        summary_metrics: Summary statistics
    """

    model_path: Path | None = None
    compartment: str = ""
    base_model: str = ""
    n_source_volumes: int = 0
    n_train_samples: int = 0
    n_test_samples: int = 0
    train_losses: list[float] = field(default_factory=list)
    test_losses: list[float] = field(default_factory=list)
    loss_curve_path: Path | None = None
    eval_metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: ArtifactManifest | None = None
    summary_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        result.update(
            {
                "model_path": str(self.model_path) if self.model_path else None,
                "compartment": self.compartment,
                "base_model": self.base_model,
                "n_source_volumes": self.n_source_volumes,
                "n_train_samples": self.n_train_samples,
                "n_test_samples": self.n_test_samples,
                "train_losses": self.train_losses,
                "test_losses": self.test_losses,
                "loss_curve_path": str(self.loss_curve_path) if self.loss_curve_path else None,
                "eval_metrics": self.eval_metrics,
                "artifacts": self.artifacts.to_dict() if self.artifacts else None,
                "summary_metrics": self.summary_metrics,
            }
        )
        return result


@dataclass
class LabelFreeTrainingResult(BaseResult):
    """
    Result from fine-tuning a label-free (brightfield -> fluorescence) model.

    Attributes:
        model_path: Path to the trained model directory (<model_name>_epoch<NNN>.ckpt + config.yaml),
            drop-in for the label-free preprocessing inference path.
        base_model: Registry architecture key the fine-tune started from.
        base_ckpt: Released checkpoint that supplied the starting weights.
        n_source_volumes: Number of 3D (input, target) pairs collected.
        n_train_samples: Number of training source volumes.
        n_test_samples: Number of held-out evaluation volumes.
        train_losses: Per-epoch training loss.
        test_losses: Per-epoch held-out loss.
        loss_curve_path: Path to the saved loss-curve PNG (if rendered).
        eval_metrics: Held-out regression metrics, e.g. {"volume": {"psnr": ...,
            "pearson": ..., "mse": ...}}.
        artifacts: Output artifact manifest.
        summary_metrics: Summary statistics.
    """

    model_path: Path | None = None
    base_model: str = ""
    base_ckpt: Path | None = None
    n_source_volumes: int = 0
    n_train_samples: int = 0
    n_test_samples: int = 0
    train_losses: list[float] = field(default_factory=list)
    test_losses: list[float] = field(default_factory=list)
    loss_curve_path: Path | None = None
    eval_metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: ArtifactManifest | None = None
    summary_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        result.update(
            {
                "model_path": str(self.model_path) if self.model_path else None,
                "base_model": self.base_model,
                "base_ckpt": str(self.base_ckpt) if self.base_ckpt else None,
                "n_source_volumes": self.n_source_volumes,
                "n_train_samples": self.n_train_samples,
                "n_test_samples": self.n_test_samples,
                "train_losses": self.train_losses,
                "test_losses": self.test_losses,
                "loss_curve_path": str(self.loss_curve_path) if self.loss_curve_path else None,
                "eval_metrics": self.eval_metrics,
                "artifacts": self.artifacts.to_dict() if self.artifacts else None,
                "summary_metrics": self.summary_metrics,
            }
        )
        return result


@dataclass
class TrackingResult(BaseResult):
    """
    Result from tracking pipeline.

    Attributes:
        tracks_path: Path to tracking output (JSON or Parquet)
        tracked_masks_dir: Directory with tracked mask labels
        num_tracks: Total number of tracks
        num_frames: Number of frames tracked
        track_lengths: Distribution of track lengths
        artifacts: Output artifact manifest
        summary_metrics: Summary statistics
    """

    tracks_path: Path | None = None
    tracked_masks_dir: Path | None = None
    num_tracks: int = 0
    num_frames: int = 0
    track_lengths: dict[str, int] = field(default_factory=dict)  # e.g., {"mean": 10, "median": 8}
    artifacts: ArtifactManifest | None = None
    summary_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        result.update(
            {
                "tracks_path": str(self.tracks_path) if self.tracks_path else None,
                "tracked_masks_dir": str(self.tracked_masks_dir) if self.tracked_masks_dir else None,
                "num_tracks": self.num_tracks,
                "num_frames": self.num_frames,
                "track_lengths": self.track_lengths,
                "artifacts": self.artifacts.to_dict() if self.artifacts else None,
                "summary_metrics": self.summary_metrics,
            }
        )
        return result


@dataclass
class FeatureResult(BaseResult):
    """
    Result from feature extraction pipeline.

    Attributes:
        features_path: Path to features (Parquet dataset or CSV)
        num_objects: Total number of objects with features
        num_features: Number of features extracted per object
        feature_names: List of feature column names
        artifacts: Output artifact manifest
        summary_metrics: Summary statistics
    """

    features_path: Path | None = None
    num_objects: int = 0
    num_features: int = 0
    num_timepoints: int = 0
    feature_names: list[str] = field(default_factory=list)
    artifacts: ArtifactManifest | None = None
    summary_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        result.update(
            {
                "features_path": str(self.features_path) if self.features_path else None,
                "num_objects": self.num_objects,
                "num_features": self.num_features,
                "num_timepoints": self.num_timepoints,
                "feature_names": self.feature_names[:20] if len(self.feature_names) > 20 else self.feature_names,
                "artifacts": self.artifacts.to_dict() if self.artifacts else None,
                "summary_metrics": self.summary_metrics,
            }
        )
        return result


@dataclass
class ClassificationResult(BaseResult):
    """
    Result from classification pipeline.

    Attributes:
        predictions_path: Path to predictions output
        model_path: Path to saved model
        num_classified: Number of objects classified
        class_distribution: Count per class
        accuracy: Model accuracy (if test set available)
        artifacts: Output artifact manifest
        summary_metrics: Summary statistics (precision, recall, F1, etc.)
    """

    predictions_path: Path | None = None
    model_path: Path | None = None
    num_classified: int = 0
    class_distribution: dict[str, int] = field(default_factory=dict)
    accuracy: float | None = None
    confusion_matrix: list[list[int]] | None = None
    artifacts: ArtifactManifest | None = None
    summary_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        result.update(
            {
                "predictions_path": str(self.predictions_path) if self.predictions_path else None,
                "model_path": str(self.model_path) if self.model_path else None,
                "num_classified": self.num_classified,
                "class_distribution": self.class_distribution,
                "accuracy": self.accuracy,
                "artifacts": self.artifacts.to_dict() if self.artifacts else None,
                "summary_metrics": self.summary_metrics,
            }
        )
        return result


@dataclass
class ProfilingResult(BaseResult):
    """
    Result from the profiling stage.

    Attributes:
        output_dir: ``<output_dir>/profiling``
        profiles_path: Corrected profiles (Parquet)
        metrics_path: One row per retrieval task (CSV)
        n_input_rows / n_profiles / n_features: Rows read, profiles built, features kept
        corrections_run: Correction steps that ran, in order
        metrics: The summary rows of ``metrics_path``
    """

    output_dir: Path | None = None
    profiles_path: Path | None = None
    metrics_path: Path | None = None
    n_input_rows: int = 0
    n_profiles: int = 0
    n_features: int = 0
    corrections_run: tuple[str, ...] = ()
    metrics: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        result.update(
            {
                "output_dir": str(self.output_dir) if self.output_dir else None,
                "profiles_path": str(self.profiles_path) if self.profiles_path else None,
                "metrics_path": str(self.metrics_path) if self.metrics_path else None,
                "n_input_rows": self.n_input_rows,
                "n_profiles": self.n_profiles,
                "n_features": self.n_features,
                "corrections_run": list(self.corrections_run),
                "metrics": self.metrics,
            }
        )
        return result


@dataclass
class DiagnosticReportResult(BaseResult):
    """
    Result from ``bfs2.classification.diagnostics.generate_diagnostic_report``.

    Optional plots stay ``None`` when the diagnostics object lacks the inputs
    for them, or when rendering them failed.

    Attributes:
        output_dir: Directory the report was written to
        confusion_matrix_path: Confusion matrix PNG (always written)
        summary_path: Text summary of the diagnostics (always written)
        feature_importance_path: Feature importance PNG, or None
        class_distribution_path: Class distribution PNG, or None
        roc_curves_path: ROC curve PNG, or None
    """

    output_dir: Path | None = None
    confusion_matrix_path: Path | None = None
    summary_path: Path | None = None
    feature_importance_path: Path | None = None
    class_distribution_path: Path | None = None
    roc_curves_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        result.update(
            {
                "output_dir": str(self.output_dir) if self.output_dir else None,
                "confusion_matrix_path": str(self.confusion_matrix_path) if self.confusion_matrix_path else None,
                "summary_path": str(self.summary_path) if self.summary_path else None,
                "feature_importance_path": str(self.feature_importance_path) if self.feature_importance_path else None,
                "class_distribution_path": str(self.class_distribution_path) if self.class_distribution_path else None,
                "roc_curves_path": str(self.roc_curves_path) if self.roc_curves_path else None,
            }
        )
        return result


@dataclass
class DenoiseProfileResult(BaseResult):
    """Result of the cross-project denoise profile.

    Attributes:
        json_path: The shared report (every plate's statistics, reference, samples, code version).
        reference: The reference plate root, or ``median``.
        reference_fraction: Per channel, where the reference anchor lands in the recast range.
        plates: One row per (plate, channel): statistics, matched recast and flags.
        warnings: Outliers, clipping plates and a low-headroom reference.
    """

    json_path: Path | None = None
    reference: str = ""
    reference_fraction: dict[str, float] = field(default_factory=dict)
    plates: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        result = super().to_dict()
        result.update(
            {
                "json_path": str(self.json_path) if self.json_path else None,
                "reference": self.reference,
                "reference_fraction": dict(self.reference_fraction),
                "plates": list(self.plates),
                "warnings": list(self.warnings),
            }
        )
        return result


@dataclass
class PluginsResult(BaseResult):
    """
    Result from the plugins stage.

    Attributes:
        plugin_results: Per-plugin ``PluginResult`` keyed by the plugin slug
            (the canonical ``plugin_id``). Stored as ``dict[str, Any]`` so this
            module avoids importing ``bfs2.plugins.base`` (cyclic risk).
        manifests_written: Per-plugin ``manifest.json`` paths written under
            ``<output_dir>/plugin_output/<plugin_id>/``.
        plugins_run: Plugin slugs that were actually invoked
        plugins_failed: Plugin slugs that failed validation or raised
        artifacts: Combined artifact manifest across all plugins
        summary_metrics: Summary statistics
    """

    plugin_results: dict[str, Any] = field(default_factory=dict)
    manifests_written: list[Path] = field(default_factory=list)
    plugins_run: list[str] = field(default_factory=list)
    plugins_failed: list[str] = field(default_factory=list)
    artifacts: ArtifactManifest | None = None
    summary_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        result.update(
            {
                "plugins_run": self.plugins_run,
                "plugins_failed": self.plugins_failed,
                "manifests_written": [str(p) for p in self.manifests_written],
                "artifacts": self.artifacts.to_dict() if self.artifacts else None,
                "summary_metrics": self.summary_metrics,
            }
        )
        return result


@dataclass
class VisualizationExportResult(BaseResult):
    """
    Result from a Visualize-page export.

    Attributes:
        export_type: The Export Type label that was run
        output_dir: Directory the export wrote into
        output_files: Files created or changed by this run. Empty means the
            exporter produced nothing, which is a failure however quietly the
            exporter returned -- several return early when they find no input.
    """

    export_type: str = ""
    output_dir: Path | None = None
    output_files: list[Path] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        result.update(
            {
                "export_type": self.export_type,
                "output_dir": str(self.output_dir) if self.output_dir else None,
                "output_files": [str(p) for p in self.output_files],
            }
        )
        return result


@dataclass
class NullModelResult(BaseResult):
    """
    Result from the ABP-on-sphere migration null model.

    Attributes:
        trajectory_path: ``arrays/trajectory_zyx.npy`` -- the (T, N, 3) tensor.
        tracks_csv_path: ``tables/tracks.csv`` -- long-form track table.
        tracks_json_path: Tracking-JSON re-emission consumable by the
            fluidization plugin's auto-discovery (or None).
        simularium_path: ``metadata/*.simularium`` viewer file (None if the
            optional simulariumio dependency is absent or export disabled).
        n_particles: Number of simulated particles.
        radius_um: Spheroid radius used.
        centre_zyx: Sphere centre in micrometers.
        n_timepoints: Number of recorded frames T.
        fit_from_tracks: Whether radius/centre/count were fit from a tracking JSON.
        artifacts: Artifact manifest.
        summary_metrics: Quick fluidization summary of the null (MSD alpha, etc.).
    """

    trajectory_path: Path | None = None
    tracks_csv_path: Path | None = None
    tracks_json_path: Path | None = None
    simularium_path: Path | None = None
    n_particles: int = 0
    radius_um: float = 0.0
    centre_zyx: tuple[float, float, float] | None = None
    n_timepoints: int = 0
    fit_from_tracks: bool = False
    artifacts: ArtifactManifest | None = None
    summary_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        result.update(
            {
                "trajectory_path": str(self.trajectory_path) if self.trajectory_path else None,
                "tracks_csv_path": str(self.tracks_csv_path) if self.tracks_csv_path else None,
                "tracks_json_path": str(self.tracks_json_path) if self.tracks_json_path else None,
                "simularium_path": str(self.simularium_path) if self.simularium_path else None,
                "n_particles": self.n_particles,
                "radius_um": self.radius_um,
                "centre_zyx": list(self.centre_zyx) if self.centre_zyx is not None else None,
                "n_timepoints": self.n_timepoints,
                "fit_from_tracks": self.fit_from_tracks,
                "artifacts": self.artifacts.to_dict() if self.artifacts else None,
                "summary_metrics": self.summary_metrics,
            }
        )
        return result


@dataclass
class PipelineResult(BaseResult):
    """
    Result from full pipeline execution.

    Attributes:
        stages_completed: List of stages that completed successfully
        stages_failed: List of stages that failed
        preprocess: Preprocessing result (if run)
        segmentation: Segmentation result (if run)
        tracking: Tracking result (if run)
        features: Feature extraction result (if run)
        classification: Classification result (if run)
        plugins: Plugins stage result (if run)
        artifacts: Combined artifact manifest
    """

    stages_completed: list[str] = field(default_factory=list)
    stages_failed: list[str] = field(default_factory=list)

    # Stage results
    preprocess: PreprocessResult | None = None
    segmentation: SegmentationResult | None = None
    tracking: TrackingResult | None = None
    features: FeatureResult | None = None
    classification: ClassificationResult | None = None
    plugins: PluginsResult | None = None

    # Combined artifacts
    artifacts: ArtifactManifest | None = None

    def get_stage_result(self, stage: str) -> BaseResult | None:
        """Get the result for a specific stage."""
        stage_map = {
            "preprocess": self.preprocess,
            "segment": self.segmentation,
            "track": self.tracking,
            "features": self.features,
            "classify": self.classification,
            "plugins": self.plugins,
        }
        return stage_map.get(stage)

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        result.update(
            {
                "stages_completed": self.stages_completed,
                "stages_failed": self.stages_failed,
                "preprocess": self.preprocess.to_dict() if self.preprocess else None,
                "segmentation": self.segmentation.to_dict() if self.segmentation else None,
                "tracking": self.tracking.to_dict() if self.tracking else None,
                "features": self.features.to_dict() if self.features else None,
                "classification": self.classification.to_dict() if self.classification else None,
                "plugins": self.plugins.to_dict() if self.plugins else None,
                "artifacts": self.artifacts.to_dict() if self.artifacts else None,
            }
        )
        return result


@dataclass
class DoseResponseResult(BaseResult):
    """
    Result of a dose-response analysis (:func:`bfs2.analytics.dose_response.run_dose_response`).

    Attributes:
        output_dir: ``<output_dir>/dose_response`` when outputs were written
        wells_path / fits_path: ``wells.csv`` (the points fitted, per group) and ``fits.csv``
            (``curve_fits.fits_to_frame``), or None when not written
        fits: One ``bfs2.analytics.curve_fits.CurveFit`` per group x model (typed ``Any``:
            bfs2.types may not import bfs2.analytics, tach.toml)
        wells: The fitted points: one row per well (or site) and group, vehicle wells repeated in
            every group they anchor, with ``dose``, ``role``, ``value``, ``response`` and ``excluded``.
            Left out of :meth:`to_dict` (it can hold thousands of rows); ``wells_path`` has it.
        n_wells: Distinct wells (or sites) that reached the fit
        n_groups: Groups fitted (one set of curves each)
        dose_unit: Unit of ``dose`` (None for bare numbers)
        flags: Flag codes of the best fit of each group, plus ``confounded_with_batch``
        warnings: Wells or objects that were left out, and why
    """

    output_dir: Path | None = None
    wells_path: Path | None = None
    fits_path: Path | None = None
    fits: list[Any] = field(default_factory=list)
    wells: pd.DataFrame | None = None
    n_wells: int = 0
    n_groups: int = 0
    dose_unit: str | None = None
    flags: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        result.update(
            {
                "output_dir": str(self.output_dir) if self.output_dir else None,
                "wells_path": str(self.wells_path) if self.wells_path else None,
                "fits_path": str(self.fits_path) if self.fits_path else None,
                "fits": [f.to_dict() for f in self.fits],
                "n_wells": self.n_wells,
                "n_groups": self.n_groups,
                "dose_unit": self.dose_unit,
                "flags": list(self.flags),
                "warnings": list(self.warnings),
            }
        )
        return result


# =============================================================================
# Data Viewer contracts: embeddings, QC report, batch correction
# =============================================================================


@dataclass
class EmbeddingResult(BaseResult):
    """
    Result of an embedding (``EmbeddingRequest``).

    Attributes:
        coords_path: ``coords.parquet``: scene_key, timepoint, object_id, track_id, x, y, sample_rank
        n_embedded: Points in the map
        n_total: Objects (or tracks, or sites) available before sampling
        sampled: True when the map holds a sample of ``n_total``
        features_used: Feature columns the map was computed from, in order
        dropped: Columns removed, by reason (missing values, constant, correlated, position, ...)
        rows_dropped: Objects removed for missing values
        explained_variance_ratio: Per PCA component (also the pre-PCA scree for nonlinear methods)
        cache_key: Key of the cache entry under ``<output_dir>/<key16>/``
        cache_hit: True when the map was read from the cache instead of computed
        timings: Seconds per stage (loading, preparing, PCA, layout, writing)
    """

    coords_path: Path | None = None
    n_embedded: int = 0
    n_total: int = 0
    sampled: bool = False
    features_used: list[str] = field(default_factory=list)
    dropped: dict[str, list[str]] = field(default_factory=dict)
    rows_dropped: int = 0
    explained_variance_ratio: list[float] = field(default_factory=list)
    cache_key: str = ""
    cache_hit: bool = False
    timings: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        result.update(
            {
                "coords_path": str(self.coords_path) if self.coords_path else None,
                "n_embedded": self.n_embedded,
                "n_total": self.n_total,
                "sampled": self.sampled,
                "features_used": list(self.features_used),
                "dropped": {reason: list(columns) for reason, columns in self.dropped.items()},
                "rows_dropped": self.rows_dropped,
                "explained_variance_ratio": list(self.explained_variance_ratio),
                "cache_key": self.cache_key,
                "cache_hit": self.cache_hit,
                "timings": dict(self.timings),
            }
        )
        return result


@dataclass
class QCReportResult(BaseResult):
    """
    Result of a batch-effect QC report (``QCReportRequest``).

    Attributes:
        output_dir: ``<output_dir>/qc_report_<label>_<timestamp>/``
        html_path / json_path / pdf_path: The written report files (None when not requested or skipped)
        csv_paths: CSV tables by name (feature severity, completeness, per-well summary, ...)
        n_batches / n_objects / n_features_scored: What the report covered
        overall_grade: Worst grade of an acquisition-relevant feature group (``none``, ``mild``,
            ``moderate``, ``severe``, or ``n/a`` when nothing could be graded)
        overall_group: The feature group that set ``overall_grade``
        severity_counts: Feature groups per grade
        batch_classifier_balanced_accuracy / chance_accuracy: How often a classifier tells which
            batch a cell came from, against chance (1 / number of batches)
        recommendations: Each recommendation's ``to_dict()``, most important first
        skipped_sections: Report section -> why it was skipped (missing package, no annotations, ...)
        warnings: Everything the reader should know that is not a grade
    """

    output_dir: Path | None = None
    html_path: Path | None = None
    json_path: Path | None = None
    pdf_path: Path | None = None
    csv_paths: dict[str, Path] = field(default_factory=dict)
    n_batches: int = 0
    n_objects: int = 0
    n_features_scored: int = 0
    overall_grade: str = "n/a"
    overall_group: str | None = None
    severity_counts: dict[str, int] = field(default_factory=dict)
    batch_classifier_balanced_accuracy: float | None = None
    chance_accuracy: float | None = None
    recommendations: list[dict[str, Any]] = field(default_factory=list)
    skipped_sections: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        result.update(
            {
                "output_dir": str(self.output_dir) if self.output_dir else None,
                "html_path": str(self.html_path) if self.html_path else None,
                "json_path": str(self.json_path) if self.json_path else None,
                "pdf_path": str(self.pdf_path) if self.pdf_path else None,
                "csv_paths": {name: str(path) for name, path in self.csv_paths.items()},
                "n_batches": self.n_batches,
                "n_objects": self.n_objects,
                "n_features_scored": self.n_features_scored,
                "overall_grade": self.overall_grade,
                "overall_group": self.overall_group,
                "severity_counts": dict(self.severity_counts),
                "batch_classifier_balanced_accuracy": self.batch_classifier_balanced_accuracy,
                "chance_accuracy": self.chance_accuracy,
                "recommendations": list(self.recommendations),
                "skipped_sections": dict(self.skipped_sections),
                "warnings": list(self.warnings),
            }
        )
        return result


@dataclass
class BatchCorrectionResult(BaseResult):
    """
    Result of a batch correction (``BatchCorrectionRequest``).

    Attributes:
        corrected_path: ``features_corrected.parquet`` in the run's own folder
        provenance_path: ``provenance.json`` beside it (inputs, method, parameters, per-batch
            statistics, metrics before and after, BFS version)
        method: The correction that ran
        n_rows: Rows written
        n_features_corrected: Feature columns the correction changed
        metrics_before / metrics_after: Batch-effect metrics on the same sample before and after
        warnings: Batches left uncorrected (too few rows) and anything else the reader should know
    """

    corrected_path: Path | None = None
    provenance_path: Path | None = None
    method: str = ""
    n_rows: int = 0
    n_features_corrected: int = 0
    metrics_before: dict[str, Any] = field(default_factory=dict)
    metrics_after: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        result.update(
            {
                "corrected_path": str(self.corrected_path) if self.corrected_path else None,
                "provenance_path": str(self.provenance_path) if self.provenance_path else None,
                "method": self.method,
                "n_rows": self.n_rows,
                "n_features_corrected": self.n_features_corrected,
                "metrics_before": dict(self.metrics_before),
                "metrics_after": dict(self.metrics_after),
                "warnings": list(self.warnings),
            }
        )
        return result


__all__ += [
    "EmbeddingResult",
    "QCReportResult",
    "BatchCorrectionResult",
]
