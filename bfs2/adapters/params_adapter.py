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
    as_literal,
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


# Tracking-tuning params that must stay identical across every entry point
# (bfs batch, GUI track page, GUI pipeline stage, REST API). Centralized here so
# the CSV -> TrackingRequest mapping for the mitosis / continuation-merge /
# min-volume families cannot drift between headless and GUI runs. Each entry is
# (TrackingRequest attr, CSV key, default) with defaults mirroring the dataclass.
_TRACKING_TUNING_PARAMS: tuple[tuple[str, str, Any], ...] = (
    ("mitosis_cost_threshold", "track_mitosis_cost_threshold", 0.7),
    ("daughter_max_distance_factor", "track_daughter_max_distance_factor", 2.0),
    ("daughter_volume_ratio_max", "track_daughter_volume_ratio_max", 3.0),
    ("mitosis_volume_percentile", "track_mitosis_volume_percentile", 25.0),
    ("min_track_length_for_mitosis", "track_min_track_length_for_mitosis", 3),
    ("mitosis_phenotype_validation", "track_mitosis_phenotype_validation", False),
    ("merge_continuations", "track_merge_continuations", False),
    ("continuation_max_gap", "track_continuation_max_gap", 2),
    ("continuation_ratio_lo", "track_continuation_ratio_lo", 0.7),
    ("continuation_ratio_hi", "track_continuation_ratio_hi", 1.4),
    ("continuation_max_dist_um", "track_continuation_max_dist_um", 15.0),
    ("min_volume_um3", "track_min_volume_um3", 0.0),
)


def tracking_tuning_params_from_csv(params: dict[str, Any]) -> dict[str, Any]:
    """Map the drift-prone tracking-tuning CSV keys onto TrackingRequest kwargs.

    Single source of truth for the mitosis / continuation-merge / min-volume
    families so ``bfs batch``, the GUI track page, the GUI pipeline stage and the
    REST API build identical requests from the same processing_parameters.csv —
    the parity guarantee (headless == GUI). A missing or blank cell falls back to
    the dataclass default.
    """
    out: dict[str, Any] = {}
    for attr, key, default in _TRACKING_TUNING_PARAMS:
        raw = params.get(key)
        if raw is None or (isinstance(raw, str) and raw.strip() == ""):
            out[attr] = default
            continue
        try:
            if isinstance(default, bool):
                out[attr] = str(raw).strip().lower() in ("true", "1", "yes")
            elif isinstance(default, int):
                out[attr] = int(float(str(raw).strip()))
            elif isinstance(default, float):
                out[attr] = float(str(raw).strip())
            else:
                out[attr] = raw
        except (TypeError, ValueError):
            out[attr] = default
    return out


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
    # A remote URL stays a str all the way to PreprocessRequest.input_path
    # (typed ``Path | str``); wrapping it in Path() collapses "s3://" to "s3:/".
    # Both the CLI (_coerce_input_path) and the REST worker already pass one.
    input_path: Path | str,
    output_dir: Path,
    *,
    project_root: Path | None = None,
    scenes: list[int] | None = None,
    use_gpu_flag: bool = True,
) -> PreprocessRequest:
    """Convert the processing-parameter CSV to a PreprocessRequest.

    Single source of truth for preprocessing: ``bfs batch`` and the GUI
    ``run_preprocessing_action`` both build their PreprocessRequest here, so
    headless and GUI runs are identical for the same CSV. Defaults match the GUI
    (silent defaults, no require_param abort). ``black_reference_path`` is read
    from the CSV key ``br_path`` (the GUI persists it there via the Load Data
    page) rather than session state. ``scenes`` may be passed explicitly by the
    caller (per-row/dataframe selection); otherwise it is parsed from the CSV.
    """
    # Parse channels from comma-separated string
    channels_str = _get_param(params, "channels_to_process", "")
    channels = [c.strip() for c in channels_str.split(",") if c.strip()]

    # Scenes: caller-supplied selection wins; else parse the CSV "scene" key.
    # The "all" sentinel (and blank) means all scenes -> None, matching CLI/GUI;
    # only integer tokens are parsed (int("all") would otherwise crash).
    if scenes is None:
        scene_str = str(_get_param(params, "scene", "") or "").strip()
        if scene_str and scene_str.lower() != "all":
            scenes = [int(s.strip()) for s in scene_str.split(",") if s.strip().lstrip("-").isdigit()]
            scenes = scenes or None

    # ``gpu_devices`` accepts the ``"auto"`` sentinel (default) meaning "all detected
    # GPUs"; resolve_gpu_devices expands it and drops invalid IDs. A raw int-list parse
    # silently collapsed ``"auto"`` to ``[0]``, so multi-GPU preprocessing ran on one device.
    # A blank/empty value must fall through to ``"auto"`` too, else resolve_gpu_devices
    # sees "" (not the sentinel) and collapses to the single fallback device.
    from bfs2.utils.gpu_scheduler import resolve_gpu_devices  # noqa: PLC0415

    gpu_devices = resolve_gpu_devices(
        params.get("gpu_devices") or params.get("gpu_device") or "auto",
        fallback=int(_get_param(params, "gpu_device", 0)),
        use_gpu=bool(use_gpu_flag),
    )
    gpu_device = gpu_devices[0] if gpu_devices else 0

    br_path_raw = _get_param(params, "br_path", "")
    # Resolve a relative label-free model dir against the output/project dir, as
    # the CLI's _resolve_path did — otherwise `bfs batch` from a different CWD
    # can't find the default "models/labelfree" and hard-fails at load time.
    lf_model_dir = _get_param(params, "label_free_model_dir", "models/labelfree")
    if lf_model_dir and not Path(lf_model_dir).is_absolute():
        candidate = output_dir / lf_model_dir
        if not candidate.is_dir():
            cwd_candidate = Path.cwd() / lf_model_dir
            if cwd_candidate.is_dir():
                candidate = cwd_candidate
        lf_model_dir = str(candidate)
    return PreprocessRequest(
        input_path=input_path,
        output_dir=output_dir,
        project_root=project_root,
        channels=channels if channels else [],
        scenes=scenes,
        save_raw=_get_param(params, "save_raw", False),
        # Black reference
        black_reference=_get_param(params, "blackref_enabled", False),
        black_reference_mode=_get_param(params, "blackref_mode", "offset"),
        black_reference_offset=int(_get_param(params, "blackref_pixel_offset", 100)),
        black_reference_path=Path(br_path_raw) if br_path_raw else None,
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
        crop_use_gpu=bool(use_gpu_flag) and _get_param(params, "crop_use_gpu", True),
        # Multi-GPU scheduling
        gpu_device=gpu_device,
        gpu_devices=gpu_devices,
        gpu_slots_per_device=int(_get_param(params, "gpu_slots_per_device", 1)),
        gpu_auto_tune=_get_param(params, "gpu_auto_tune", True),
        # Label-free (mirrors build_label_free_request_kwargs)
        label_free_enabled=_get_param(params, "label_free_enabled", False),
        label_free_backend=_get_param(params, "label_free_backend", "pytorch"),
        label_free_model_dir=lf_model_dir,
        label_free_model_variant=_get_param(params, "lf_model_variant", ""),
        # Full CSV for channel metadata (channel_count, ch*_name) + downstream reads
        extra_params=params,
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
        nuclei_method=as_literal(
            seg_method,
            (
                "2d_stitched",
                "3d_flows",
            ),
            field="nuclei_method",
        ),
        cell_method=as_literal(
            seg_method,
            (
                "2d_stitched",
                "3d_flows",
            ),
            field="cell_method",
        ),
        seg_method=as_literal(
            seg_method,
            (
                "2d_stitched",
                "3d_flows",
                "both",
            ),
            field="seg_method",
        ),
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
        size_weight=_get_param(params, "track_size_weight", 0.5),
        # Division handling
        allow_division=_get_param(params, "track_allow_division", True),
        min_division_interval=_get_param(params, "track_min_division_separation", 5),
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


def _opt_float(params: dict[str, Any], key: str) -> float | None:
    """Read an optional float CSV cell; blank/missing/garbage -> None."""
    raw = params.get(key)
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def params_to_feature_request(
    params: dict[str, str],
    masks_dir: Path,
    raw_dir: Path,
    output_dir: Path,
    channels: list[str],
    *,
    use_gpu_flag: bool = True,
    compartments: list | None = None,
    input_source: str | None = None,
    selected_scene_keys: list[str] | None = None,
) -> FeatureRequest:
    """Convert the processing-parameter CSV to a FeatureRequest.

    Single source of truth for feature parameters: ``bfs batch`` and the GUI
    ``run_features_action`` both build their FeatureRequest here, so headless and
    GUI runs are identical for the same CSV. Defaults are the GUI/dataclass
    canonical values (silent defaults, no require_param abort). ``measurements``
    is built the GUI way (concatenating the feat_* metric groups) rather than the
    legacy ``feature_measurements`` key. ``use_gpu_flag`` is ANDed with the CSV
    ``feature_use_gpu`` so the CLI ``--gpu`` flag still gates GPU use.
    """
    # measurements = GUI concatenation of the feat_* metric groups (canonical)
    measurements: list[str] = []
    for key, default in (
        ("feat_basic_metrics", "voxels,int_mean,int_std"),
        ("feat_position_metrics", "centroid,bbox"),
        ("feat_shape_basic", ""),
        ("feat_shape_advanced", ""),
    ):
        val = _get_param(params, key, default)
        if val:
            measurements.extend(m.strip() for m in str(val).split(",") if m.strip())

    feat_gpu_devices = _parse_int_list(_get_param(params, "feat_gpu_device", "0"))
    feat_gpu_device = feat_gpu_devices[0] if feat_gpu_devices else 0

    return FeatureRequest(
        masks_dir=masks_dir,
        raw_dir=raw_dir,
        channels=channels,
        output_dir=output_dir,
        # Structure-mask (megaseg/nellie) per-compartment metrics
        struct_volume_per_compartment=_get_param(params, "feat_struct_volume", True),
        struct_intensity_stats=_get_param(params, "feat_struct_intensity", True),
        struct_instance_counts=_get_param(params, "feat_struct_instances", True),
        measurements=measurements,
        basic_metrics=_get_param(params, "feat_basic_metrics", "voxels,int_mean,int_std"),
        position_metrics=_get_param(params, "feat_position_metrics", "centroid,bbox"),
        percentiles=_get_param(params, "feat_percentiles", ""),
        shape_basic=_get_param(params, "feat_shape_basic", ""),
        shape_advanced=_get_param(params, "feat_shape_advanced", ""),
        # CellProfiler master + per-suite toggles
        cp_enabled=_get_param(params, "feat_cp_enabled", False),
        cp_use_gpu=_get_param(params, "cp_use_gpu", True),
        cp_enable_intensity=_get_param(params, "cp_enable_intensity", False),
        cp_enable_sizeshape=_get_param(params, "cp_enable_sizeshape", False),
        cp_enable_texture=_get_param(params, "cp_enable_texture", False),
        cp_enable_granularity=_get_param(params, "cp_enable_granularity", False),
        cp_enable_neighbors=_get_param(params, "cp_enable_neighbors", False),
        cp_enable_overlap=_get_param(params, "cp_enable_overlap", False),
        cp_enable_zernike=_get_param(params, "cp_enable_zernike", False),
        cp_enable_ferret=_get_param(params, "cp_enable_ferret", False),
        cp_enable_radial_distribution=_get_param(params, "cp_enable_radial_distribution", False),
        cp_enable_radial_zernikes=_get_param(params, "cp_enable_radial_zernikes", False),
        cp_enable_pearson=_get_param(params, "cp_enable_pearson", False),
        cp_enable_manders=_get_param(params, "cp_enable_manders", False),
        cp_enable_costes=_get_param(params, "cp_enable_costes", False),
        cp_enable_rwc=_get_param(params, "cp_enable_rwc", False),
        # CellProfiler legacy measurement-selection strings (GUI-canonical defaults)
        cp_intensity=_get_param(params, "feat_cp_intensity", ""),
        cp_areashape=_get_param(params, "feat_cp_areashape", ""),
        cp_texture=_get_param(params, "feat_cp_texture", ""),
        cp_neighbors=_get_param(params, "feat_cp_neighbors", ""),
        cp_texture_scale=str(_get_param(params, "cp_texture_scales", "3")),
        cp_texture_gray_levels=_get_param(params, "cp_texture_gray_levels", 256),
        cp_granularity_subsample=_get_param(params, "cp_granularity_subsample", 0.25),
        cp_granularity_image_sample=_get_param(params, "cp_granularity_image_sample", 0.25),
        cp_granularity_element_size=_get_param(params, "cp_granularity_element_size", 10),
        cp_granularity_spectrum_length=_get_param(params, "cp_granularity_spectrum_length", 16),
        cp_sizeshape_advanced=_get_param(params, "cp_sizeshape_advanced", True),
        cp_sizeshape_new_features=_get_param(params, "cp_sizeshape_new_features", True),
        cp_enable_sizeshape_moments=_get_param(params, "cp_enable_sizeshape_moments", False),
        cp_zernike_degree=_get_param(params, "cp_zernike_degree", 9),
        cp_zernike_3d_mode=_get_param(params, "cp_zernike_3d_mode", "projections"),
        cp_radial_scaled=_get_param(params, "cp_radial_scaled", True),
        cp_radial_bin_count=_get_param(params, "cp_radial_bin_count", 4),
        cp_radial_max_radius=_get_param(params, "cp_radial_max_radius", 100),
        cp_coloc_threshold=_get_param(params, "cp_coloc_threshold", 15),
        cp_neighbor_distance_method=_get_param(params, "cp_neighbor_distance_method", "Adjacent (touching)"),
        cp_neighbor_expand_distance=_get_param(params, "cp_neighbor_expand_distance", 5),
        cp_neighbor_mask_path=_get_param(params, "cp_neighbor_mask_path", ""),
        cp_neighbor_mask_pattern=_get_param(params, "cp_neighbor_mask_pattern", ""),
        # GPU basic-measurement extras
        calc_neighbors=_get_param(params, "feat_neighbors", False),
        n_neighbors=_get_param(params, "feat_n_neighbors", 5),
        calc_radial=_get_param(params, "feat_radial", False),
        n_rings=_get_param(params, "feat_n_rings", 5),
        # Channel selection
        all_channels=_get_param(params, "feat_all_channels", True),
        selected_channels=_get_param(params, "feat_selected_channels", ""),
        selected_channel_indices=_get_param(params, "feat_selected_channel_indices", ""),
        normalize_channel=_get_param(params, "feat_normalize_channel", True),
        channel_prefix=_get_param(params, "feat_channel_prefix", True),
        # Timepoint selection
        all_timepoints=_get_param(params, "feat_all_timepoints", True),
        start_timepoint=_get_param(params, "feat_start_tp", 0),
        end_timepoint=_get_param(params, "feat_end_tp", -1),
        timepoint_step=_get_param(params, "feat_tp_step", 1),
        # Physical calibration
        voxel_xy_um=_opt_float(params, "voxel_xy_um"),
        voxel_z_um=_opt_float(params, "voxel_z_um"),
        physical_units=_get_param(params, "feat_physical_units", True),
        gpu_basic_enabled=_get_param(params, "feat_gpu_basic_enabled", True),
        # Processing / GPU
        use_gpu=bool(use_gpu_flag) and _get_param(params, "feature_use_gpu", True),
        gpu_device=feat_gpu_device,
        gpu_devices=feat_gpu_devices,
        gpu_slots_per_device=int(_get_param(params, "feat_gpu_slots", 2)),
        gpu_auto_tune=_get_param(params, "feat_gpu_auto_tune", True),
        gpu_batch_size=_get_param(params, "feat_gpu_batch", 10000),
        clear_cache=_get_param(params, "feat_clear_cache", True),
        batch_size=_get_param(params, "feat_chunk_size", 4),
        io_workers=_get_param(params, "feat_io_workers", 4),
        compute_workers=_get_param(params, "feat_compute_workers", 8),
        chunk_size=_get_param(params, "feat_chunk_size", 4),
        prefetch=_get_param(params, "feat_prefetch", 16),
        memory_limit_gb=_get_param(params, "feat_memory_limit", 32),
        # Output
        output_format=_get_param(params, "feature_output_format", "parquet"),
        csv_compression=_get_param(params, "feat_csv_compression", "none"),
        split_by_timepoint=_get_param(params, "feat_split_tp", False),
        split_by_scene=_get_param(params, "feat_split_scene", False),
        include_metadata=_get_param(params, "feat_include_meta", True),
        skip_existing=_get_param(params, "feat_skip_if_exists", _get_param(params, "feat_skip_existing", False)),
        # input_source: per-job override (GUI multi-source) wins; else CSV. Drives
        # the output filename + column suffix, so it must be per-job.
        input_source=input_source if input_source is not None else _get_param(params, "feat_input_source", ""),
        add_timestamp=_get_param(params, "feat_output_add_timestamp", True),
        # Multi-compartment extraction + encoding (GUI runtime-derived compartments;
        # compartment_encoding from the CSV widget). Default to nuclei-only.
        compartments=compartments if compartments is not None else ["nuclei"],
        compartment_encoding=_get_param(params, "feat_compartment_encoding", "Column prefix (nuclei_Area, cyto_Area)"),
        selected_scene_keys=selected_scene_keys,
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
