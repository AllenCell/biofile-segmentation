"""
Pipeline Action Handlers for BFS2 Streamlit App.

These functions bridge the Streamlit UI to the bfs2.api module.
They:
- Read parameters from session state
- Construct typed request objects
- Call API functions
- Handle progress updates
- Return results

Usage:
    from bfs2.ui.streamlit_app.actions import run_segmentation_stage

    result = run_segmentation_stage()
    if result.success:
        st.success("Segmentation complete!")
"""

from __future__ import annotations

from pathlib import Path

from bfs2.api import (
    run_classification,
    run_features,
    run_preprocessing,
    run_segmentation,
    run_tracking,
)
from bfs2.types import (
    ClassificationRequest,
    ClassificationResult,
    FeatureRequest,
    FeatureResult,
    PreprocessRequest,
    PreprocessResult,
    SegmentationRequest,
    SegmentationResult,
    TrackingRequest,
    TrackingResult,
)

from ..state import add_log_message, get_state, set_state, update_progress

__all__ = [
    "run_preprocessing_stage",
    "run_segmentation_stage",
    "run_tracking_stage",
    "run_features_stage",
    "run_classification_stage",
]


def _parse_gpu_ids(value: str | int | list[int] | None) -> list[int]:
    """Parse comma-separated GPU IDs into a unique ordered list."""
    if value is None:
        return []
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, str):
        items = [x.strip() for x in value.split(",") if x.strip()]
    else:
        items = [str(x).strip() for x in value if str(x).strip()]

    out: list[int] = []
    seen: set[int] = set()
    for item in items:
        try:
            gpu_id = int(item)
        except Exception:
            continue
        if gpu_id < 0 or gpu_id in seen:
            continue
        seen.add(gpu_id)
        out.append(gpu_id)
    return out


def _primary_gpu(value: str | int | list[int] | None) -> int:
    ids = _parse_gpu_ids(value)
    return ids[0] if ids else 0


def _as_bool(value: str | bool | None, default: bool = True) -> bool:
    """Parse truthy strings/bools safely."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes", "on")


def _create_progress_callback():
    """Create a progress callback that updates Streamlit state."""
    def callback(stage: str, current: int, total: int, message: str = ""):
        if total > 0:
            progress = current / total
            update_progress(progress, f"{stage}: {message}")
            add_log_message(f"[{stage}] {current}/{total} - {message}")
    return callback


def run_preprocessing_stage() -> PreprocessResult:
    """
    Run preprocessing with parameters from session state.

    Returns:
        PreprocessResult with output paths and metrics
    """
    set_state("is_processing", True)
    set_state("current_stage", "preprocessing")

    try:
        request = PreprocessRequest(
            input_path=Path(get_state("input_path")),
            output_dir=Path(get_state("output_dir", "project")),
            channels=get_state("selected_channels", []),
            denoise=get_state("denoise_enabled", True),
            denoise_model=get_state("denoise_model", "denoise_cyto3"),
            black_reference=get_state("black_reference_enabled", True),
            black_reference_path=get_state("black_reference_path"),
            z_attenuation=get_state("z_attenuation_enabled", True),
            gpu_device=_primary_gpu(get_state("gpu_devices", get_state("gpu_device", 0))),
            gpu_devices=_parse_gpu_ids(get_state("gpu_devices", get_state("gpu_device", "0"))),
            gpu_slots_per_device=int(get_state("gpu_slots_per_device", 1)),
            gpu_auto_tune=_as_bool(get_state("gpu_auto_tune", True), default=True),
        )

        result = run_preprocessing(
            request,
            progress_callback=_create_progress_callback(),
        )

        set_state("preprocess_result", result.to_dict())

        return result

    finally:
        set_state("is_processing", False)
        update_progress(0.0, "")


def run_segmentation_stage() -> SegmentationResult:
    """
    Run segmentation with parameters from session state.

    Returns:
        SegmentationResult with mask paths and metrics
    """
    set_state("is_processing", True)
    set_state("current_stage", "segmentation")

    try:
        input_path = get_state("input_path")
        if not input_path:
            raise ValueError("No input file selected")

        request = SegmentationRequest(
            input_path=Path(input_path),
            output_dir=Path(get_state("output_dir", "project")),
            channel=get_state("seg_channel", ""),
            model_type=get_state("seg_model_type", "cyto3"),
            diameter=get_state("seg_diameter"),
            flow_threshold=get_state("seg_flow_threshold", 0.4),
            cellprob_threshold=get_state("seg_cellprob_threshold", 0.0),
            min_size=get_state("seg_min_size", 100),
            use_gpu=get_state("seg_use_gpu", True),
            use_3d=get_state("seg_use_3d", True),
            gpu_device=_primary_gpu(get_state("seg_gpu_devices", get_state("seg_gpu_device", 0))),
            gpu_devices=_parse_gpu_ids(get_state("seg_gpu_devices", get_state("seg_gpu_device", "0"))),
            gpu_slots_per_device=int(get_state("seg_gpu_slots_per_device", 1)),
            gpu_auto_tune=_as_bool(get_state("seg_gpu_auto_tune", True), default=True),
            use_tensorrt=_as_bool(get_state("seg_use_tensorrt", False), default=False),
            compile_model=_as_bool(get_state("seg_compile_model", False), default=False),
            generate_performance_report=_as_bool(
                get_state("seg_generate_performance_report", False), default=False
            ),
        )

        result = run_segmentation(
            request,
            progress_callback=_create_progress_callback(),
        )

        set_state("segmentation_result", result.to_dict())
        set_state("current_run_id", result.run_id)

        return result

    finally:
        set_state("is_processing", False)
        update_progress(0.0, "")


def run_tracking_stage() -> TrackingResult:
    """
    Run tracking with parameters from session state.

    Returns:
        TrackingResult with track paths and metrics
    """
    set_state("is_processing", True)
    set_state("current_stage", "tracking")

    try:
        # Get masks directory from segmentation result or state
        from bfs2.utils.folder_naming import get_track_folder_name

        seg_result = get_state("segmentation_result")
        if seg_result and seg_result.get("masks_dir"):
            masks_dir = Path(seg_result["masks_dir"])
        else:
            masks_dir = Path(get_state("output_dir", "project")) / "segmented" / "masks"

        # Build tracking output folder (tracked/{masks_folder}_tracked)
        project_root = Path(get_state("output_dir", "project"))
        masks_folder_name = masks_dir.name
        track_folder = get_track_folder_name(masks_folder_name)
        track_output_dir = project_root / "tracked" / track_folder

        request = TrackingRequest(
            masks_dir=masks_dir,
            output_dir=track_output_dir,
            channel=get_state("seg_channel", ""),
            search_radius=get_state("track_search_radius", 50.0),
            gap_frames=get_state("track_gap_frames", 2),
            min_track_length=get_state("track_min_length", 3),
            use_gpu=get_state("track_use_gpu", True),
            gpu_device=_primary_gpu(get_state("track_gpu_devices", get_state("track_gpu_device", 0))),
            gpu_devices=_parse_gpu_ids(get_state("track_gpu_devices", get_state("track_gpu_device", "0"))),
            gpu_slots_per_device=int(get_state("track_gpu_slots_per_device", 1)),
            gpu_auto_tune=_as_bool(get_state("track_gpu_auto_tune", True), default=True),
        )

        result = run_tracking(
            request,
            progress_callback=_create_progress_callback(),
        )

        set_state("tracking_result", result.to_dict())

        return result

    finally:
        set_state("is_processing", False)
        update_progress(0.0, "")


def run_features_stage() -> FeatureResult:
    """
    Run feature extraction with parameters from session state.

    Returns:
        FeatureResult with feature paths and metrics
    """
    set_state("is_processing", True)
    set_state("current_stage", "features")

    try:
        # Get directories from previous results or state
        seg_result = get_state("segmentation_result")
        masks_dir = Path(seg_result["masks_dir"]) if seg_result else Path(get_state("output_dir")) / "masks"

        raw_dir = Path(get_state("output_dir", "project")) / "raw"
        if not raw_dir.exists():
            raw_dir = Path(get_state("input_path")).parent

        request = FeatureRequest(
            masks_dir=masks_dir,
            raw_dir=raw_dir,
            output_dir=Path(get_state("output_dir", "project")),
            channels=get_state("feat_channels", []) or get_state("selected_channels", []),
            measurements=get_state("feat_measurements", ["intensity", "shape", "texture"]),
            use_gpu=get_state("feat_use_gpu", True),
            gpu_device=_primary_gpu(get_state("feat_gpu_device", 0)),
            gpu_devices=_parse_gpu_ids(get_state("feat_gpu_device", "0")),
            gpu_slots_per_device=int(get_state("feat_gpu_slots", 1)),
            gpu_auto_tune=_as_bool(get_state("feat_gpu_auto_tune", True), default=True),
            output_format=get_state("feat_output_format", "parquet"),
        )

        result = run_features(
            request,
            progress_callback=_create_progress_callback(),
        )

        set_state("features_result", result.to_dict())

        return result

    finally:
        set_state("is_processing", False)
        update_progress(0.0, "")


def run_classification_stage() -> ClassificationResult:
    """
    Run classification with parameters from session state.

    Returns:
        ClassificationResult with predictions and metrics
    """
    set_state("is_processing", True)
    set_state("current_stage", "classification")

    try:
        # Get features path from previous result or state
        feat_result = get_state("features_result")
        features_path = Path(feat_result["features_path"]) if feat_result else None

        if not features_path:
            raise ValueError("No features available for classification")

        request = ClassificationRequest(
            features_path=features_path,
            output_dir=Path(get_state("output_dir", "project")),
            model_path=get_state("classification_model_path"),
            annotations_path=get_state("annotations_path"),
            classifier_type=get_state("classifier_type", "random_forest"),
            use_gpu=get_state("classification_use_gpu", True),
        )

        result = run_classification(
            request,
            progress_callback=_create_progress_callback(),
        )

        set_state("classification_result", result.to_dict())

        return result

    finally:
        set_state("is_processing", False)
        update_progress(0.0, "")
