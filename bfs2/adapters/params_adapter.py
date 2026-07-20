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


def _resolve_segmentation_anisotropy(params: dict[str, str]) -> float:
    """Resolve Cellpose anisotropy from params, with fallbacks for legacy keys.

    Order of resolution:
      1. ``cellpose_anisotropy`` if set (explicit segmentation-side override).
      2. Centralized voxel-sampling resolver (params CSV /
         ``anisotropy_ratio`` / ``voxel_*_um``).
      3. :class:`ValueError` with actionable text — no silent default.
    """
    explicit = params.get("cellpose_anisotropy")
    if explicit not in (None, "", "None"):
        try:
            value = float(explicit)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"cellpose_anisotropy={explicit!r} is not a valid float.") from exc
        if value > 0.0:
            return value

    from bfs2.config.voxel_sampling import resolve_anisotropy_ratio

    return resolve_anisotropy_ratio(params)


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


def _parse_int_list(value: Any) -> list[int]:
    """Parse comma-separated integer list (or iterable) into unique ordered ints."""
    if value is None:
        return []
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, str):
        items = [x.strip() for x in value.split(",") if x.strip()]
    else:
        try:
            items = [str(x).strip() for x in value if str(x).strip()]
        except Exception:
            items = []

    out: list[int] = []
    seen: set[int] = set()
    for item in items:
        try:
            val = int(item)
        except Exception:
            continue
        if val < 0 or val in seen:
            continue
        seen.add(val)
        out.append(val)
    return out


def _resolve_search_radius_param(value: Any) -> float | str:
    """Resolve ``track_search_radius`` preserving the canonical ``"auto"`` sentinel.

    M-TRK2: ``track_search_radius`` accepts either the lowercase string sentinel
    ``"auto"`` (the orchestrator estimates the radius from the masks) or a numeric
    pixel value. A plain ``_get_param(..., 50.0)`` read silently coerced ``"auto"``
    (and any blank legacy value) to the ``50.0`` default because ``float("auto")``
    raised. Pass the sentinel through unchanged so the orchestrator's
    ``_resolve_search_radius`` can auto-compute; coerce everything else to ``float``.
    """
    if value is None:
        return "auto"
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "" or stripped.lower() == "auto":
            return "auto"
        try:
            return float(stripped)
        except ValueError:
            return "auto"
    try:
        return float(value)
    except (TypeError, ValueError):
        return "auto"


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

    # ``gpu_devices`` accepts the ``"auto"`` sentinel (default) meaning "all detected
    # GPUs"; resolve_gpu_devices expands it and drops invalid IDs. A raw int-list parse
    # silently collapsed ``"auto"`` to ``[0]``, so multi-GPU preprocessing ran on one device.
    # A blank/empty value must fall through to ``"auto"`` too, else resolve_gpu_devices
    # sees "" (not the sentinel) and collapses to the single fallback device.
    from bfs2.utils.gpu_scheduler import resolve_gpu_devices  # noqa: PLC0415

    gpu_devices = resolve_gpu_devices(
        params.get("gpu_devices") or params.get("gpu_device") or "auto",
        fallback=int(_get_param(params, "gpu_device", 0)),
        use_gpu=True,
    )
    gpu_device = gpu_devices[0] if gpu_devices else 0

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
        # Multi-GPU scheduling
        gpu_device=gpu_device,
        gpu_devices=gpu_devices,
        gpu_slots_per_device=int(_get_param(params, "gpu_slots_per_device", 1)),
        gpu_auto_tune=_get_param(params, "gpu_auto_tune", True),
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

    seg_gpu_device = int(_get_param(params, "seg_gpu_device", 0))
    seg_gpu_devices = _parse_int_list(_get_param(params, "seg_gpu_devices", ""))
    if not seg_gpu_devices:
        seg_gpu_devices = [seg_gpu_device]

    return SegmentationRequest(
        input_path=input_path,
        channel=channel,
        output_dir=output_dir,
        model_type=_get_param(params, "cellpose_model", "cpsam"),
        diameter=diameter if diameter > 0 else None,
        flow_threshold=_get_param(params, "cellpose_flow_threshold", 0.4),
        cellprob_threshold=_get_param(params, "cellpose_cellprob_threshold", 0.0),
        min_size=_get_param(params, "cellpose_min_size", 100),
        use_gpu=_get_param(params, "cellpose_use_gpu", True),
        nuclei_method=seg_method,
        cell_method=seg_method,
        seg_method=seg_method,
        stitch_threshold=_get_param(params, "cellpose_stitch_threshold", 0.5),
        # No silent default for anisotropy — wrong values silently corrupt Cellpose
        # 3D segmentation. resolve_anisotropy_ratio raises with an actionable error
        # when sampling is undefined.
        anisotropy=_resolve_segmentation_anisotropy(params),
        tile_overlap=_get_param(params, "cellpose_tile_overlap", 0.1),
        # Multi-GPU scheduling
        gpu_device=seg_gpu_device,
        gpu_devices=seg_gpu_devices,
        gpu_slots_per_device=int(_get_param(params, "seg_gpu_slots_per_device", 1)),
        gpu_auto_tune=_get_param(params, "seg_gpu_auto_tune", True),
        # Model compilation / TRT
        use_tensorrt=_get_param(params, "seg_use_tensorrt", False),
        compile_model=_get_param(params, "seg_compile_model", False),
        use_bfloat16=_get_param(params, "seg_use_bfloat16", False),
        generate_performance_report=_get_param(params, "seg_generate_performance_report", False),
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
    track_gpu_device = int(_get_param(params, "track_gpu_device", 0))
    track_gpu_devices = _parse_int_list(_get_param(params, "track_gpu_devices", ""))
    if not track_gpu_devices:
        track_gpu_devices = [track_gpu_device]

    return TrackingRequest(
        masks_dir=masks_dir,
        output_dir=output_dir,
        channel=channel or None,
        # Linking parameters. M-TRK2: preserve the "auto" sentinel (string) vs a
        # numeric pixel value; a float-defaulted read would coerce "auto" to 50.0.
        search_radius=_resolve_search_radius_param(_get_param(params, "track_search_radius", "auto")),
        gap_frames=_get_param(params, "track_gap_frames", 2),
        min_track_length=_get_param(params, "track_min_length", 1),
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
        # Post-filtering (Post-Filtering tab). cli.py forwards these 10 keys into
        # the TrackingRequest already; the adapter path (params_to_pipeline_request)
        # previously dropped every filter except min_track_length, so a pipeline
        # built via the adapter silently ignored the user's filter settings.
        max_track_length=_get_param(params, "track_max_length", 0),
        min_displacement=_get_param(params, "track_min_displacement", 0.0),
        max_displacement_filter=_get_param(params, "track_max_displacement", 0.0),
        must_start_before=_get_param(params, "track_start_before", 0),
        must_end_after=_get_param(params, "track_end_after", 0),
        max_gap_fraction=_get_param(params, "track_max_gap_frac", 1.0),
        remove_edge=_get_param(params, "track_remove_edge", False),
        remove_incomplete=_get_param(params, "track_remove_incomplete", False),
        remove_division_artifacts=_get_param(params, "track_remove_div_artifacts", False),
        # Post-processing (global linking + outlier-step splitting). Registry
        # defaults: 6 / True / 3.0 — kept in sync with the orchestrator reads.
        global_window=int(_get_param(params, "track_global_window", 6)),
        split_on_outlier_step=bool(_get_param(params, "track_split_on_outlier_step", True)),
        outlier_k_sigma=float(_get_param(params, "track_outlier_k_sigma", 3.0)),
        # GPU
        use_gpu=_get_param(params, "track_use_gpu", True),
        gpu_device=track_gpu_device,
        gpu_devices=track_gpu_devices,
        gpu_slots_per_device=int(_get_param(params, "track_gpu_slots_per_device", 1)),
        gpu_auto_tune=_get_param(params, "track_gpu_auto_tune", True),
        # Debug logging (M-TRK3): UI persists `track_debug`; forwarded to the
        # orchestrator's debug_mode read via api.run_tracking base_params.
        debug=bool(_get_param(params, "track_debug", False)),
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

    feat_gpu_devices = _parse_int_list(_get_param(params, "feat_gpu_device", "0"))
    feat_gpu_device = feat_gpu_devices[0] if feat_gpu_devices else 0

    return FeatureRequest(
        masks_dir=masks_dir,
        raw_dir=raw_dir,
        channels=channels,
        output_dir=output_dir,
        measurements=measurements,
        use_gpu=_get_param(params, "feature_use_gpu", True),
        gpu_device=feat_gpu_device,
        gpu_devices=feat_gpu_devices,
        gpu_slots_per_device=int(_get_param(params, "feat_gpu_slots", 1)),
        gpu_auto_tune=_get_param(params, "feat_gpu_auto_tune", True),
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
    # Read model path from params if not provided
    if model_path is None:
        cls_model_file = _get_param(params, "cls_model_file", "")
        if cls_model_file:
            model_path = output_dir / "models" / cls_model_file

    # Read annotations path from params if not provided
    if annotations_path is None:
        cls_annotations_file = _get_param(params, "cls_annotations_file", "")
        if cls_annotations_file:
            annotations_path = output_dir / "annotations" / cls_annotations_file

    # cls_model_type is the new param name from the classification page;
    # classify_type is the legacy name
    classifier_type = _get_param(params, "cls_model_type", _get_param(params, "classify_type", "random_forest"))

    return ClassificationRequest(
        features_path=features_path,
        output_dir=output_dir,
        model_path=model_path,
        annotations_path=annotations_path,
        classifier_type=classifier_type,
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
    if _get_param(params, "pipeline_run_plugins", False):
        stages.append("plugins")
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
    preprocess_req = params_to_preprocess_request(params, input_path, output_dir)
    segment_req = params_to_segmentation_request(params, input_path, output_dir, channel)

    # Tracking expects masks in output_dir/masks/{channel}
    track_req = params_to_tracking_request(
        params,
        masks_dir=output_dir / "masks" / channel,
        output_dir=output_dir,
        channel=channel,
    )

    # Features use masks and raw directories
    feature_req = params_to_feature_request(
        params,
        masks_dir=output_dir / "masks",
        raw_dir=output_dir / "raw",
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
