"""
Parameter adapter for converting legacy CSV parameters to typed requests.

This module bridges the gap between:
- Legacy BFS.py CSV-based parameter dictionaries
- New bfs2.types typed request dataclasses

This enables gradual migration while maintaining full backward compatibility.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from bfs2.types import (
    ClassificationRequest,
    FeatureRequest,
    PipelineRequest,
    PreprocessRequest,
    SegmentationRequest,
    TrackingRequest,
)


def _get_param(params: dict[str, str], name: str, default: Any) -> Any:
    """Get parameter with type conversion (mirrors legacy get_param)."""
    if name not in params:
        return default
    val = params[name]
    try:
        if isinstance(default, bool):
            return str(val).lower() in ("true", "1", "yes")
        if isinstance(default, int):
            return int(val)
        if isinstance(default, float):
            return float(val)
        return val
    except Exception:
        return default


def params_to_preprocess_request(
    params: dict[str, str],
    input_path: Path,
    output_dir: Path,
) -> PreprocessRequest:
    """Convert legacy parameters to PreprocessRequest.

    Parameters
    ----------
    params : dict
        Legacy CSV-based parameter dictionary
    input_path : Path
        Input file path
    output_dir : Path
        Output directory

    Returns
    -------
    PreprocessRequest
        Typed preprocessing request
    """
    # Parse channels from comma-separated string
    channels_str = _get_param(params, "channels_to_process", "")
    channels = [c.strip() for c in channels_str.split(",") if c.strip()]

    # Parse scene if provided (supports comma-separated list like "0,1,2")
    scene_str = _get_param(params, "scene", None)
    if scene_str:
        scenes = [int(s.strip()) for s in str(scene_str).split(",") if s.strip()]
    else:
        scenes = None

    return PreprocessRequest(
        input_path=input_path,
        output_dir=output_dir,
        channels=channels if channels else [],
        scenes=scenes,
        # Black reference
        black_reference=_get_param(params, "blackref_enabled", False),
        black_reference_mode=_get_param(params, "blackref_mode", "image"),
        black_reference_offset=int(_get_param(params, "blackref_pixel_offset", 100)),
        # Z-attenuation
        z_attenuation=_get_param(params, "zatt_enabled", False),
        z_attenuation_method=_get_param(params, "zatt_z_model", "exp"),
        # Denoise
        denoise=_get_param(params, "denoise_enabled", False),
        denoise_model=_get_param(params, "denoise_model", "denoise_cyto3"),
        # Cropping
        crop_enabled=_get_param(params, "crop_enabled", False),
        crop_percentage=int(_get_param(params, "crop_percentage", 100)),
        crop_roi_channel=int(_get_param(params, "crop_roi_channel", 0)),
        crop_use_gpu=_get_param(params, "crop_use_gpu", True),
    )


def params_to_segmentation_request(
    params: dict[str, str],
    input_path: Path,
    output_dir: Path,
    channel: str,
) -> SegmentationRequest:
    """Convert legacy parameters to SegmentationRequest.

    Parameters
    ----------
    params : dict
        Legacy CSV-based parameter dictionary
    input_path : Path
        Input file path (raw or preprocessed)
    output_dir : Path
        Output directory
    channel : str
        Channel name for segmentation

    Returns
    -------
    SegmentationRequest
        Typed segmentation request
    """
    # Parse diameter (0 = auto)
    diameter = _get_param(params, "cellpose_diameter", 0.0)

    # Determine seg_method based on use_3d flag
    use_3d = _get_param(params, "cellpose_3d", False)
    seg_method = "3d_flows" if use_3d else "2d_stitched"

    return SegmentationRequest(
        input_path=input_path,
        channel=channel,
        output_dir=output_dir,
        model_type=_get_param(params, "cellpose_model", "cyto3"),
        diameter=diameter if diameter > 0 else None,
        flow_threshold=_get_param(params, "cellpose_flow_threshold", 0.4),
        cellprob_threshold=_get_param(params, "cellpose_cellprob_threshold", 0.0),
        min_size=_get_param(params, "cellpose_min_size", 100),
        use_gpu=_get_param(params, "cellpose_use_gpu", True),
        seg_method=seg_method,
        stitch_threshold=_get_param(params, "cellpose_stitch_threshold", 0.5),
        anisotropy=_get_param(params, "cellpose_anisotropy", 3.077),
        tile_overlap=_get_param(params, "cellpose_tile_overlap", 0.1),
    )


def params_to_tracking_request(
    params: dict[str, str],
    masks_dir: Path,
    output_dir: Path,
    channel: str = "",
) -> TrackingRequest:
    """Convert legacy parameters to TrackingRequest.

    Parameters
    ----------
    params : dict
        Legacy CSV-based parameter dictionary
    masks_dir : Path
        Directory containing segmentation masks
    output_dir : Path
        Output directory
    channel : str
        Channel name (optional)

    Returns
    -------
    TrackingRequest
        Typed tracking request
    """
    return TrackingRequest(
        masks_dir=masks_dir,
        output_dir=output_dir,
        channel=channel or None,
        # Linking parameters
        search_radius=_get_param(params, "track_search_radius", 50.0),
        gap_frames=_get_param(params, "track_gap_frames", 2),
        min_track_length=_get_param(params, "track_min_length", 3),
        # Cost weights
        distance_weight=_get_param(params, "track_distance_weight", 1.0),
        size_weight=_get_param(params, "track_size_weight", 0.5),
        intensity_weight=_get_param(params, "track_intensity_weight", 0.2),
        # Division handling
        allow_division=_get_param(params, "track_allow_division", True),
        division_penalty=_get_param(params, "track_division_penalty", 10.0),
        min_division_interval=_get_param(params, "track_min_division_separation", 5),
        # Merge handling
        allow_merge=_get_param(params, "track_allow_merge", False),
        merge_penalty=_get_param(params, "track_merge_penalty", 20.0),
        # GPU
        use_gpu=_get_param(params, "track_use_gpu", True),
    )


def params_to_feature_request(
    params: dict[str, str],
    masks_dir: Path,
    raw_dir: Path,
    output_dir: Path,
    channels: list[str],
) -> FeatureRequest:
    """Convert legacy parameters to FeatureRequest.

    Parameters
    ----------
    params : dict
        Legacy CSV-based parameter dictionary
    masks_dir : Path
        Directory containing segmentation masks
    raw_dir : Path
        Directory containing raw/preprocessed images
    output_dir : Path
        Output directory
    channels : list[str]
        List of channel names to extract features from

    Returns
    -------
    FeatureRequest
        Typed feature request
    """
    # Parse measurements list
    measurements_str = _get_param(params, "feature_measurements", "intensity,shape,texture")
    measurements = [m.strip() for m in measurements_str.split(",") if m.strip()]

    return FeatureRequest(
        masks_dir=masks_dir,
        raw_dir=raw_dir,
        channels=channels,
        output_dir=output_dir,
        measurements=measurements,
        use_gpu=_get_param(params, "feature_use_gpu", True),
        output_format=_get_param(params, "feature_output_format", "parquet"),
        # Percentile settings
        percentiles=_get_param(params, "feature_percentiles", "p25,p50,p75"),
        # Neighbor settings
        calc_neighbors=_get_param(params, "feature_calc_neighbors", False),
        n_neighbors=_get_param(params, "feature_n_neighbors", 5),
    )


def params_to_classification_request(
    params: dict[str, str],
    features_path: Path,
    output_dir: Path,
    model_path: Path | None = None,
    annotations_path: Path | None = None,
) -> ClassificationRequest:
    """Convert legacy parameters to ClassificationRequest.

    Parameters
    ----------
    params : dict
        Legacy CSV-based parameter dictionary
    features_path : Path
        Path to features file
    output_dir : Path
        Output directory
    model_path : Path, optional
        Path to trained model (for prediction)
    annotations_path : Path, optional
        Path to annotations (for training)

    Returns
    -------
    ClassificationRequest
        Typed classification request
    """
    return ClassificationRequest(
        features_path=features_path,
        output_dir=output_dir,
        model_path=model_path,
        annotations_path=annotations_path,
        classifier_type=_get_param(params, "classify_type", "random_forest"),
        use_gpu=_get_param(params, "classify_use_gpu", True),
    )


def params_to_pipeline_request(
    params: dict[str, str],
    input_path: Path,
    output_dir: Path,
) -> PipelineRequest:
    """Convert legacy parameters to PipelineRequest.

    Parameters
    ----------
    params : dict
        Legacy CSV-based parameter dictionary
    input_path : Path
        Input file path
    output_dir : Path
        Output directory

    Returns
    -------
    PipelineRequest
        Typed pipeline request
    """
    # Determine stages to run
    stages = []
    if _get_param(params, "pipeline_run_preprocess", True):
        stages.append("preprocess")
    if _get_param(params, "pipeline_run_segment", True):
        stages.append("segment")
    if _get_param(params, "pipeline_run_features", True):
        stages.append("features")
    if _get_param(params, "pipeline_run_classify", False):
        stages.append("classify")
    if _get_param(params, "pipeline_run_track", True):
        stages.append("track")
    if _get_param(params, "pipeline_run_postprocess", False):
        stages.append("postprocess")

    # Get channel info
    nuclei_idx = _get_param(params, "nuclei_channel_index", 0)
    channel_count = _get_param(params, "channel_count", 0)

    # Try to get channel name
    channel = _get_param(params, f"ch{nuclei_idx}_name", "")
    if not channel:
        channel = f"C{nuclei_idx}"

    # Get all channels for feature extraction
    channels = []
    for i in range(channel_count):
        ch_name = _get_param(params, f"ch{i}_name", f"C{i}")
        channels.append(ch_name)

    # Build sub-requests
    # Paths follow the standard folder structure:
    # - output_dir/preprocessed: preprocessed images (raw_dir for features)
    # - output_dir/masks: segmentation masks (masks_dir for tracking/features)
    # - output_dir/features: extracted features
    # - output_dir/tracks: tracking results
    preprocessed_dir = output_dir / "preprocessed"
    masks_dir = output_dir / "masks"

    preprocess_req = params_to_preprocess_request(params, input_path, output_dir)

    # Segmentation reads from preprocessed output, writes masks to masks_dir
    segment_req = params_to_segmentation_request(
        params, preprocessed_dir, masks_dir, channel
    )

    # Tracking reads masks from masks_dir
    track_req = params_to_tracking_request(
        params,
        masks_dir=masks_dir,
        output_dir=output_dir,
        channel=channel,
    )

    # Features use masks from masks_dir and preprocessed images from preprocessed_dir
    feature_req = params_to_feature_request(
        params,
        masks_dir=masks_dir,
        raw_dir=preprocessed_dir,
        output_dir=output_dir,
        channels=channels or [channel],
    )

    return PipelineRequest(
        input_path=input_path,
        output_dir=output_dir,
        stages=stages,
        preprocess=preprocess_req if "preprocess" in stages else None,
        segmentation=segment_req if "segment" in stages else None,
        tracking=track_req if "track" in stages else None,
        features=feature_req if "features" in stages else None,
    )


def result_to_legacy_output(result: Any) -> dict[str, Any]:
    """Convert typed result to legacy output dictionary.

    Parameters
    ----------
    result : BaseResult
        Typed result object from new API

    Returns
    -------
    dict
        Legacy-compatible output dictionary
    """
    output = {
        "success": result.success,
        "run_id": result.run_id,
        "duration_seconds": result.duration_seconds,
        "error_message": result.error_message,
    }

    # Add stage-specific outputs
    if hasattr(result, "masks_dir") and result.masks_dir:
        output["masks_dir"] = str(result.masks_dir)
    if hasattr(result, "num_objects"):
        output["num_objects"] = result.num_objects
    if hasattr(result, "num_tracks"):
        output["num_tracks"] = result.num_tracks
    if hasattr(result, "features_path") and result.features_path:
        output["features_path"] = str(result.features_path)
    if hasattr(result, "manifest_path") and result.manifest_path:
        output["manifest_path"] = str(result.manifest_path)

    # Add summary metrics
    if hasattr(result, "summary_metrics") and result.summary_metrics:
        output["metrics"] = result.summary_metrics

    return output
