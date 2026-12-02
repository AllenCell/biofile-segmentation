"""
Parameter adapter for converting legacy CSV parameters to typed requests.

This module bridges the gap between:
- Legacy BFS.py CSV-based parameter dictionaries
- New bfs2.types typed request dataclasses

This enables gradual migration while maintaining full backward compatibility.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

from bfs2.config.params_io import get_param
from bfs2.segmentation.band_run3d import tile_grid_halo_of, tile_grid_of
from bfs2.segmentation.memfix import parse_ram_gb
from bfs2.types import (
    ClassificationRequest,
    FeatureRequest,
    PipelineRequest,
    PreprocessRequest,
    ProfilingRequest,
    QCReportRequest,
    SegmentationRequest,
    TrackingRequest,
    as_literal,
)
from bfs2.types.requests import BOUNDARY_MODES, DENOISE_MODELS, QC_HASH_INPUTS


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


def _get_int_param(params: dict[str, str], name: str, default: int) -> int:
    """Read an integer CSV cell, accepting a float-formatted value and an explicit 0.

    Two silent failures this exists to prevent, both of which produced a run using
    a number the CSV never asked for:

    - ``_get_param`` coerces to the DEFAULT's type, so an int default evaluates
      ``int("6.0")`` -> ValueError -> the ``except`` returns the default. Excel,
      pandas and ``json.dump`` all render an integer column as ``6.0``.
    - The older ``int(_get_param(...) or N)`` idiom rewrote an explicit ``0`` back
      to ``N`` -- and 0 is how several of these gates are deliberately disabled.

    Mirrors ``tracking_tuning_params_from_csv``'s ``int(float(...))`` so the headless
    and GUI request builders cannot disagree about what one cell means.
    """
    raw = params.get(name)
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return default
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value):
        return default
    return int(value)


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
    ("division_recovery", "track_division_recovery", False),
    ("division_recovery_max_dist_um", "track_division_recovery_max_dist_um", 11.0),
    ("division_recovery_conservation_lo", "track_division_recovery_conservation_lo", 0.60),
    ("division_recovery_conservation_hi", "track_division_recovery_conservation_hi", 1.25),
    ("division_recovery_ratio_max", "track_division_recovery_ratio_max", 1.5),
    ("division_birth_order", "track_division_birth_order", False),
    ("sister_refusion_max_frames", "track_sister_refusion_max_frames", 1),
    ("reclaim_stolen_daughters", "track_reclaim_stolen_daughters", False),
    ("reclaim_lag_frames", "track_reclaim_lag_frames", 0),
    ("merge_hidden_max_frames", "track_merge_hidden_max_frames", 2),
    ("merge_hidden_newborn_daughters", "track_merge_hidden_newborn_daughters", False),
    ("compact_ids", "track_compact_ids", False),
    # Corrective second passes. These were mapped in params_to_tracking_request (the
    # `bfs batch` path) but NOT in the GUI track page, which builds its request inline
    # and spreads only this mapper -- so every corrective checkbox on that page was
    # discarded and a GUI run always had all four gates OFF while the identical CSV run
    # headless had them ON. The dataclass says it outright: "a field missing here is
    # silently unreachable from both the CLI and the GUI".
    ("fragment_correction", "track_fragment_correction", False),
    ("fragment_max_frames", "track_fragment_max_frames", 5),
    ("fragment_max_um3", "track_fragment_max_um3", 600.0),
    ("fragment_union_max_um3", "track_fragment_union_max_um3", 1600.0),
    ("fragment_rejoin", "track_fragment_rejoin", False),
    ("merge_split", "track_merge_split", False),
    ("merge_split_min_history", "track_merge_split_min_history", 5),
    ("merge_split_min_own_median", "track_merge_split_min_own_median", 1.4),
    ("merge_split_next_frame", "track_merge_split_next_frame", False),
    ("merge_split_backward", "track_merge_split_backward", False),
    ("merge_split_clean_cut", "track_merge_split_clean_cut", False),
    ("write_corrected_masks", "track_write_corrected_masks", False),
    ("mitotic_resplit", "track_mitotic_resplit", False),
    ("mitotic_resplit_image_folder", "track_mitotic_resplit_image_folder", ""),
    ("lineage_override_csv", "track_lineage_override_csv", ""),
    ("appearance_weight", "track_appearance_weight", 0.03),
    ("link_model", "track_link_model", "default"),
    ("ooc", "track_ooc", False),
    ("ooc_ram_gb", "track_ooc_ram_gb", 8.0),
    ("intensity_image_folder", "track_intensity_image_folder", ""),
    ("bead_filter", "track_bead_filter", False),
    ("bead_image_folder", "track_bead_image_folder", ""),
    ("bead_min_intensity", "track_bead_min_intensity", 0.0),
    ("bead_max_um3", "track_bead_max_um3", 600.0),
    ("bead_min_run", "track_bead_min_run", 3),
    ("bead_min_track_frames", "track_bead_min_track_frames", 10),
    ("bead_max_motion_um", "track_bead_max_motion_um", 2.5),
    ("bead_keep_fiducials", "track_bead_keep_fiducials", 5),
    ("bead_fiducial_max_drift_um", "track_bead_fiducial_max_drift_um", 3.0),
    ("bead_fiducial_min_nucleus_dist_um", "track_bead_fiducial_min_nucleus_dist_um", 10.0),
)


def tracking_tuning_params_from_csv(params: dict[str, Any]) -> dict[str, Any]:
    """Map the drift-prone tracking-tuning CSV keys onto TrackingRequest kwargs.

    Single source of truth for the mitosis / continuation-merge / min-volume and
    corrective-pass families so ``bfs batch``, the GUI track page, the GUI pipeline
    stage and the REST API build identical requests from the same
    processing_parameters.csv — the parity guarantee (headless == GUI). A missing or
    blank cell falls back to the dataclass default.

    ``params_to_tracking_request`` still maps the corrective family explicitly rather
    than spreading this mapper: its coercions are not identical (``int(... or 0)``,
    ``str(... or "")``) and that path is the one that currently works. The two are
    pinned together by a test instead, so they cannot drift apart again silently.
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


#: The steps a preprocessing run applies to the images, by the CSV setting that turns each on: the
#: flags params_to_preprocess_request reads (``align_enabled`` reaches the orchestrator through
#: extra_params), plus the dual nuclei merge the orchestrator runs last, after every other stage.
#: With none on, preprocessing only stages the raw images for segmentation.
PREPROCESSING_STEPS: dict[str, str] = {
    "crop_enabled": "3D crop",
    "blackref_enabled": "black reference",
    "zatt_enabled": "Z-attenuation",
    "denoise_enabled": "denoise",
    "align_enabled": "channel alignment",
    "label_free_enabled": "label-free prediction",
    "nuclei_merge_enabled": "dual nuclei merge",
}


def preprocessing_steps_enabled(params: dict[str, Any]) -> list[str]:
    """The preprocessing steps ``params`` turns on, in run order (empty: preprocessing processes nothing)."""
    return [label for key, label in PREPROCESSING_STEPS.items() if _get_param(params, key, False)]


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
        # Validated here so a typo names the CSV row instead of silently running another model; a
        # blank cell is the registered default.
        denoise_model=as_literal(
            str(_get_param(params, "denoise_model", "") or "").strip() or "denoise_cyto3",
            DENOISE_MODELS,
            field="denoise_model",
        ),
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
        label_free_backend=_get_param(params, "label_free_backend", "tensorrt"),
        label_free_model_dir=lf_model_dir,
        label_free_model_variant=_get_param(params, "lf_model_variant", ""),
        # Full CSV for channel metadata (channel_count, ch*_name) + downstream reads
        extra_params=params,
    )


# Registered segmentation CSV keys whose value reaches the orchestrator only through a
# SegmentationRequest field: api.run_segmentation rebuilds each of these keys from the
# request and lays them OVER the CSV, so a key missing here runs at the dataclass
# default whatever the CSV says (seg_model_nuc=cpdino ran cpsam). Each entry is
# (SegmentationRequest attr, CSV key); values are coerced to the field default's type.
# Keys with their own handling below (method, anisotropy, GPUs, memfix/band/ooc, tile
# grid, the method-prefixed preprocessing keys, seg_fragment_max_pct) are not listed.
_SEGMENTATION_CSV_PARAMS: tuple[tuple[str, str], ...] = (
    ("seg_structure_enable", "seg_structure_enable"),
    ("megaseg_model_path", "megaseg_model_path"),
    ("megaseg_threshold", "megaseg_threshold"),
    ("megaseg_overlap", "megaseg_overlap"),
    ("megaseg_sw_batch_size", "megaseg_sw_batch_size"),
    ("megaseg_roi_size", "megaseg_roi_size"),
    ("subcellseg_model_path", "subcellseg_model_path"),
    ("subcellseg_threshold", "subcellseg_threshold"),
    ("subcellseg_overlap", "subcellseg_overlap"),
    ("subcellseg_sw_batch_size", "subcellseg_sw_batch_size"),
    ("seg_structure_channels", "seg_structure_channels"),
    ("nellie_track", "seg_nellie_track"),
    ("nellie_features", "seg_nellie_features"),
    ("nellie_low_memory", "seg_nellie_low_memory"),
    ("nellie_max_chunk_voxels", "seg_nellie_max_chunk_voxels"),
    ("nellie_filter_remove_edges", "seg_nellie_filter_remove_edges"),
    ("nellie_filter_min_radius_um", "seg_nellie_filter_min_radius_um"),
    ("nellie_filter_max_radius_um", "seg_nellie_filter_max_radius_um"),
    ("nellie_filter_alpha_sq", "seg_nellie_filter_alpha_sq"),
    ("nellie_filter_beta_sq", "seg_nellie_filter_beta_sq"),
    ("nellie_filter_frob_thresh_division", "seg_nellie_filter_frob_thresh_division"),
    ("nellie_filter_max_threshold_samples", "seg_nellie_filter_max_threshold_samples"),
    ("nellie_label_otsu_thresh_intensity", "seg_nellie_label_otsu_thresh_intensity"),
    ("nellie_label_flush_interval", "seg_nellie_label_flush_interval"),
    ("nellie_label_min_radius_um", "seg_nellie_label_min_radius_um"),
    ("nellie_label_threshold_sampling_pixels", "seg_nellie_label_threshold_sampling_pixels"),
    ("nellie_label_histogram_nbins", "seg_nellie_label_histogram_nbins"),
    ("nellie_network_min_radius_um", "seg_nellie_network_min_radius_um"),
    ("nellie_network_max_radius_um", "seg_nellie_network_max_radius_um"),
    ("run_nuclei", "seg_run_nuclei"),
    ("run_cyto", "seg_run_cyto"),
    ("model_nuc", "seg_model_nuc"),
    ("model_cyto", "seg_model_cyto"),
    ("nuclei_flow_threshold", "seg_nuclei_flow_threshold"),
    ("nuclei_cellprob_threshold", "seg_nuclei_cellprob_threshold"),
    ("nuclei_flow3d_smooth_z", "seg_nuclei_flow3d_smooth_z"),
    ("nuclei_flow3d_smooth_xy", "seg_nuclei_flow3d_smooth_xy"),
    ("nuclei_min_size", "seg_nuclei_min_size"),
    ("nuclei_stitch_threshold", "seg_nuclei_stitch_threshold"),
    ("nuclei_normalize", "seg_nuclei_normalize"),
    ("nuclei_niter", "seg_nuclei_niter"),
    ("cell_flow_threshold", "seg_cell_flow_threshold"),
    ("cell_cellprob_threshold", "seg_cell_cellprob_threshold"),
    ("cell_flow3d_smooth_z", "seg_cell_flow3d_smooth_z"),
    ("cell_flow3d_smooth_xy", "seg_cell_flow3d_smooth_xy"),
    ("cell_min_size", "seg_cell_min_size"),
    ("cell_stitch_threshold", "seg_cell_stitch_threshold"),
    ("cell_normalize", "seg_cell_normalize"),
    ("cell_niter", "seg_cell_niter"),
    ("flow3d_smooth", "seg_flow3d_smooth"),
    ("use_gpu", "seg_use_gpu"),
    ("batch_size", "seg_batch_size"),
    ("downsample", "seg_downsample"),
    ("skip_existing", "seg_skip_if_exists"),
    ("roi_enable", "seg_roi_enable"),
    ("roi_threshold_method", "seg_roi_threshold_method"),
    ("roi_min_area", "seg_roi_min_size"),
    ("roi_padding", "seg_roi_padding"),
    ("multi_roi", "seg_multi_roi_enable"),
    ("max_rois", "seg_multi_roi_max_components"),
    ("obj_filtering", "seg_obj_filtering"),
    ("min_z_slices", "seg_min_z_slices"),
    ("min_object_volume", "seg_min_object_volume"),
    ("do_merge_detection", "seg_enable_merged"),
    ("merged_volume_threshold", "seg_merged_volume_threshold"),
    ("merged_z_peak_threshold", "seg_merged_z_peak_threshold"),
    ("merged_score_threshold", "seg_merged_score_threshold"),
    ("merged_smoothing_sigma", "seg_merged_smoothing_sigma"),
    ("merged_peak_height_ratio", "seg_merged_peak_height_ratio"),
    ("merged_peak_prominence_ratio", "seg_merged_peak_prominence_ratio"),
    ("merged_peak_distance", "seg_merged_peak_distance"),
    ("merged_padding", "seg_merged_padding"),
    ("merged_min_overlap_ratio", "seg_merged_min_overlap_ratio"),
    ("save_merged_analysis", "seg_save_merged_analysis"),
    ("save_merged_crops", "seg_save_merged_crops"),
    ("reseg_batch_size", "seg_reseg_batch_size"),
    ("keep_unmatched", "seg_keep_unmatched"),
    ("ensure_sequential", "seg_ensure_sequential"),
    ("debug_mode", "seg_debug_mode"),
    ("verbose_logging", "seg_verbose_logging"),
    ("save_preprocess_crops", "seg_save_preprocess_crops"),
    ("save_preprocess_seg_crops", "seg_save_preprocess_seg_crops"),
    ("save_roi_visualization", "seg_save_roi_visualization"),
    ("save_roi_binary_mask", "seg_save_roi_binary_mask"),
    ("load_from_seg_crops", "seg_load_from_seg_crops"),
    ("fix_fragments_before", "seg_fix_fragments_before"),
    ("fix_fragments_after", "seg_fix_fragments_after"),
)

# Fields whose default is None, so the type cannot be read off the default.
_SEGMENTATION_OPTIONAL_FLOATS = (
    ("nellie_filter_frob_thresh", "seg_nellie_filter_frob_thresh"),
    ("nellie_label_threshold", "seg_nellie_label_threshold"),
)
_SEGMENTATION_OPTIONAL_INTS = (("nellie_label_chunk_z", "seg_nellie_label_chunk_z"),)

# Literal-typed fields: an unrecognised CSV string raises instead of running a default.
_SEGMENTATION_LITERALS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("seg_structure_model", "seg_structure_model", ("nellie", "megaseg", "subcellseg")),
    ("nellie_device", "seg_nellie_device", ("auto", "cpu", "gpu")),
    ("relabel_mode", "seg_relabel_mode", ("cell_by_nuclei", "nuclei_by_cell", "nuclei_by_cell_expand", "none")),
    ("boundary_mode", "seg_boundary_mode", BOUNDARY_MODES),
)

# Per-compartment preprocessing: one request field, read from the key prefix of the
# compartment's method (seg_flow_ / seg_stitch_ / seg_cell_flow_ / seg_cell_stitch_).
_SEGMENTATION_PREPROC_SUFFIXES = (
    ("percentile_low", "percentile_low"),
    ("percentile_high", "percentile_high"),
    ("norm3d", "norm3d"),
    ("invert", "invert"),
    ("noise_floor_enable", "noise_floor_enable"),
)


def segmentation_params_from_csv(params: dict[str, Any]) -> dict[str, Any]:
    """Map the registered segmentation CSV keys onto SegmentationRequest kwargs.

    Only keys present with a non-blank value are emitted, so a blank cell keeps the
    dataclass default. ``test_segmentation_request_carries_every_registered_csv_value``
    pins this against ``api.run_segmentation``, which rebuilds the orchestrator's
    params from these fields.
    """
    from bfs2.segmentation.orchestrator import select_compartment_preproc_prefix

    defaults = {f.name: f.default for f in dataclasses.fields(SegmentationRequest)}

    def _cell(key: str) -> str | None:
        raw = params.get(key)
        if raw is None or (isinstance(raw, str) and raw.strip() == ""):
            return None
        return str(raw).strip()

    out: dict[str, Any] = {}

    def _coerced(attr: str, key: str, default: Any) -> None:
        cell = _cell(key)
        if cell is None:
            return
        if isinstance(default, bool):
            out[attr] = cell.lower() in ("true", "1", "yes")
        elif isinstance(default, int):
            out[attr] = int(float(cell))
        elif isinstance(default, float):
            out[attr] = float(cell)
        else:
            out[attr] = cell

    for attr, key in _SEGMENTATION_CSV_PARAMS:
        _coerced(attr, key, defaults[attr])
    for attr, key in _SEGMENTATION_OPTIONAL_FLOATS:
        _coerced(attr, key, 0.0)
    for attr, key in _SEGMENTATION_OPTIONAL_INTS:
        _coerced(attr, key, 0)
    for attr, key, allowed in _SEGMENTATION_LITERALS:
        cell = _cell(key)
        if cell is not None:
            out[attr] = as_literal(cell, allowed, field=attr)
    for compartment, field_prefix in (("nuclei", "nuclei_"), ("cell", "cell_")):
        _method, key_prefix = select_compartment_preproc_prefix(params, compartment)
        for attr_suffix, key_suffix in _SEGMENTATION_PREPROC_SUFFIXES:
            attr = f"{field_prefix}{attr_suffix}"
            _coerced(attr, f"{key_prefix}{key_suffix}", defaults[attr])
    pct = _cell("seg_fragment_max_pct")
    if pct is not None:
        out["fragment_max_pct"] = float(pct) / 100.0
    return out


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

    # The canonical key is ``seg_nuclei_method``; ``cellpose_3d`` is a legacy
    # boolean. Deriving the method from the boolean alone ignored a migrated
    # project CSV that says ``seg_nuclei_method=3d_flows``, so the headless path
    # silently ran 2D+stitching while the CSV, the UI and the log line all said
    # 3D flows -- the same defect class as the deleted ``seg_method`` duplicate.
    seg_method = str(_get_param(params, "seg_nuclei_method", "") or "").strip().lower()
    if seg_method not in ("2d_stitched", "3d_flows"):
        seg_method = "3d_flows" if _get_param(params, "cellpose_3d", False) else "2d_stitched"

    # The cell compartment has its own method key; reusing the nuclei method ignored it.
    cell_method = str(_get_param(params, "seg_cell_method", "") or "").strip().lower() or seg_method

    seg_gpu_device = int(_get_param(params, "seg_gpu_device", 0))
    # "auto" (the registry default) means every detected GPU, not device 0.
    requested_gpus = params.get("seg_gpu_devices") or params.get("seg_gpu_device") or "auto"
    if str(requested_gpus).strip().lower() == "auto":
        from bfs2.utils.gpu_scheduler import resolve_gpu_devices  # noqa: PLC0415

        seg_gpu_devices = resolve_gpu_devices("auto")
    else:
        seg_gpu_devices = _parse_int_list(_get_param(params, "seg_gpu_devices", ""))
    if not seg_gpu_devices:
        seg_gpu_devices = [seg_gpu_device]

    request = SegmentationRequest(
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
            cell_method,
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
        use_tensorrt=_get_param(params, "seg_use_tensorrt", True),
        tensorrt_exact=_get_param(params, "seg_tensorrt_exact", False),
        use_bfloat16=_get_param(params, "seg_use_bfloat16", False),
        generate_performance_report=_get_param(params, "seg_generate_performance_report", False),
        memfix=str(params.get("seg_memfix") or ""),
        band_ram_gb=parse_ram_gb(params.get("seg_band_ram_gb")),
        band_dir=str(params.get("seg_band_dir") or ""),
        ooc_ram_gb=parse_ram_gb(params.get("seg_ooc_ram_gb"), "seg_ooc_ram_gb"),
        ooc_dir=str(params.get("seg_ooc_dir") or ""),
        tile_grid=tile_grid_of(params),
        tile_grid_halo=tile_grid_halo_of(params),
    )
    # Then every registered seg_* key the CSV sets: api.run_segmentation rebuilds the
    # orchestrator's params from these request fields, so a registered key left out
    # here runs at the field's dataclass default. The full CSV goes along as `bfs batch`
    # passes it: keys no request field carries (the fragment merge, voxel sizes, ...)
    # reach the orchestrator only that way.
    return dataclasses.replace(request, extra_params=dict(params), **segmentation_params_from_csv(params))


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
    from bfs2.config.voxel_sampling import resolve_track_z_scale
    from bfs2.types.requests import TRACKING_METHODS, as_literal
    from bfs2.utils.tiff_writer import mask_plane_count

    # Read defaults off the dataclass FIELDS, not an instance: TrackingRequest
    # validates in __post_init__ (a relative output_dir without project_root
    # raises), so instantiating one just to read defaults can fail for reasons
    # that have nothing to do with the caller's parameters.
    # dict[str, Any]: `Field.default` is typed `Any | _MISSING_TYPE`, and every
    # key read here has a real default, so narrowing at the dict keeps each use
    # site from having to cast.
    _TD: dict[str, Any] = {f.name: f.default for f in dataclasses.fields(TrackingRequest)}

    # Mirrors cli.py's tracking block so the adapter path and the CLI cannot
    # disagree about what a project CSV means.
    use_physical_units = bool(_get_param(params, "track_physical_units", False))
    # _opt_float, not _get_param: the latter preserves the CSV STRING, and both
    # voxel fields are declared `float | None` on TrackingRequest. A str leaking
    # through satisfies no consumer that does arithmetic on it, and it is what let
    # the truthy "0" reach the um->voxel division below.
    voxel_xy_um = _opt_float(params, "voxel_xy_um")
    voxel_z_um = _opt_float(params, "voxel_z_um")
    if use_physical_units:
        # Validate as a POSITIVE FINITE number, not just truthiness: "0" is a
        # truthy string, so a `not voxel_xy_um` guard passed it straight into the
        # um->voxel division (ZeroDivisionError), a non-numeric value surfaced as
        # a bare "could not convert string to float", and a negative value sailed
        # through to a NEGATIVE search radius that links nothing and reports
        # nothing. All three are the same question: is the sampling usable?
        voxel_xy_value = voxel_xy_um if voxel_xy_um is not None else float("nan")
        if not math.isfinite(voxel_xy_value) or voxel_xy_value <= 0:
            raise ValueError(
                f"track_physical_units is enabled, but voxel_xy_um is {voxel_xy_um!r} — it must be a "
                f"positive number of micrometres for the um->voxel conversion. Set voxel_xy_um on the "
                f"Load Data page, or disable track_physical_units to use the pixel-domain "
                f"track_search_radius."
            )
        voxel_xy_um = voxel_xy_value
        # Pixel-domain defaults are NOT reusable here: dividing a pixel count by
        # voxel_xy_um would silently inflate the gate by ~7x at 0.145 um voxels.
        max_gap_distance = float(_get_param(params, "track_max_gap_dist_um", 50.0)) / float(voxel_xy_um)
    else:
        max_gap_distance = float(_get_param(params, "track_max_gap_dist", 100.0))
    # resolve_track_z_scale raises when no voxel sampling is defined. cli.py never
    # hits that (a project CSV always carries voxel sizes), but the adapter is also
    # called with minimal param dicts, where the pre-existing behaviour was simply
    # to leave anisotropy at the dataclass default. Keep that for the pixel domain:
    # an unknown Z scale is not a reason to refuse to build a request.
    #
    # It IS a reason in physical-units mode. z_scale multiplies the centroid Z
    # separation in the matcher, so the dataclass default of 1.0 asserts the data
    # is isotropic -- a measurement, not a default. A caller that asked for
    # micrometre gating on an anisotropic stack got silently wrong Z distances,
    # and nothing downstream could tell that 1.0 apart from a real isotropic
    # dataset. Same class of defect as the fabricated 1.0 min acquisition interval.
    try:
        track_z_scale = resolve_track_z_scale(params, n_planes=mask_plane_count(masks_dir))
    except ValueError as exc:
        if use_physical_units:
            raise ValueError(
                "track_physical_units is enabled, but the Z anisotropy is unknown: neither voxel_z_um "
                "nor an explicit positive anisotropy_ratio is set. The tracker scales centroid Z "
                "distances by that ratio, so defaulting it to 1.0 would silently declare the stack "
                "isotropic. Set voxel_z_um on the Load Data page, or set anisotropy_ratio explicitly "
                "(1.0 if the data really is isotropic)."
            ) from exc
        track_z_scale = _TD["anisotropy_ratio"]
    # Same precedence as the GUI's _get_tracking_mask_channel_index and bfs batch:
    # segment writes label-free masks at the virtual nuclei channel.
    nuclei_channel_index = _get_param(params, "track_mask_channel_index", None)
    if nuclei_channel_index in (None, "") and "labelfree" in Path(masks_dir).name.lower():
        nuclei_channel_index = _get_param(params, "lf_nuclei_channel_index", None)
    if nuclei_channel_index in (None, ""):
        nuclei_channel_index = _get_param(params, "nuclei_channel_index", None)
    # A CSV round-trip through Excel/pandas writes "1.0"; int("1.0") raises.
    nuclei_channel_index = (
        int(float(str(nuclei_channel_index).strip()))
        if nuclei_channel_index is not None and str(nuclei_channel_index).strip()
        else None
    )

    track_gpu_device = int(_get_param(params, "track_gpu_device", 0))
    # The registry default for both keys is "auto" (all detected GPUs). Parsed as an
    # int list it came back empty and collapsed to device 0, so tracking used one GPU.
    requested_gpus = params.get("track_gpu_devices") or params.get("track_gpu_device") or "auto"
    if str(requested_gpus).strip().lower() == "auto":
        from bfs2.utils.gpu_scheduler import resolve_gpu_devices  # noqa: PLC0415

        track_gpu_devices = resolve_gpu_devices("auto")
    else:
        track_gpu_devices = _parse_int_list(_get_param(params, "track_gpu_devices", ""))
    if not track_gpu_devices:
        track_gpu_devices = [track_gpu_device]

    return TrackingRequest(
        masks_dir=masks_dir,
        output_dir=output_dir,
        channel=channel or None,
        # Linking parameters. M-TRK2: preserve the "auto" sentinel (string) vs a
        # numeric pixel value; a float-defaulted read would coerce "auto" to 50.0.
        # With physical units on, the µm radius must be CONVERTED here, exactly as
        # cli.py does. `search_radius` is what the orchestrator actually reads
        # (it logs "Search radius: N pixels"); leaving the "auto" sentinel in
        # place would resolve it from mask size statistics and silently discard
        # the user's µm setting — the very bug this block exists to prevent.
        search_radius=(
            float(_get_param(params, "track_search_radius_um", 25.0)) / float(voxel_xy_um)
            if use_physical_units
            else _resolve_search_radius_param(_get_param(params, "track_search_radius", "auto"))
        ),
        gap_frames=_get_int_param(params, "track_gap_frames", 2),
        min_track_length=_get_int_param(params, "track_min_length", 1),
        tracking_method=as_literal(
            str(_get_param(params, "track_method", _TD["tracking_method"]) or _TD["tracking_method"]).strip().lower(),
            TRACKING_METHODS,
            field="track_method",
        ),
        # Linking geometry. `track_search_radius_um` is honoured only when
        # `track_physical_units` is on — matching cli.py, where the µm value is
        # converted to voxels by dividing by voxel_xy_um and the pixel-domain
        # `track_search_radius` is used otherwise. Setting the µm value alone has
        # no effect, which is what made a validated 80 µm preset silently run at
        # the ~25 µm size-based auto estimate.
        physical_units=use_physical_units,
        search_radius_um=(float(_get_param(params, "track_search_radius_um", 25.0)) if use_physical_units else None),
        max_gap_distance=max_gap_distance,
        max_displacement=max_gap_distance,
        # A missing row falls back to the DATACLASS default, which equals the registry
        # (test_tracking_defaults_parity). These literals used to be the lattice values
        # (1.8 / 10 / 0.05 / 0.5 / 0.03), so a caller passing no CSV silently tracked with
        # half of the lattice profile; the profile now lives only in TRACKING_PROFILES.
        max_jump_factor=_get_param(params, "track_max_jump_factor", _TD["max_jump_factor"]),
        max_z_step=_get_param(params, "track_max_z_step", _TD["max_z_step"]),
        min_overlap_fraction=_get_param(params, "track_min_overlap_fraction", _TD["min_overlap_fraction"]),
        # Cost weights. Dropping these made every tuned profile (e.g. the
        # validated `lattice` preset) collapse to defaults on the adapter path,
        # with nothing in the log to say so.
        size_weight=_get_param(params, "track_size_weight", _TD["size_weight"]),
        dist_weight_in_cost=_get_param(params, "track_dist_weight_in_cost", _TD["dist_weight_in_cost"]),
        motion_weight=_get_param(params, "track_motion_weight", 0.0),
        # Anisotropy / voxel sampling
        anisotropy_enabled=_get_param(params, "track_anisotropy", True),
        anisotropy_ratio=track_z_scale,
        z_scale=track_z_scale,
        auto_anisotropy=True,
        voxel_xy_um=voxel_xy_um,
        voxel_z_um=voxel_z_um,
        nuclei_channel_index=nuclei_channel_index,
        # Division handling
        allow_division=_get_param(params, "track_allow_division", True),
        min_division_interval=_get_int_param(params, "track_min_division_separation", 5),
        # Mitosis / continuation-merge / min-volume families. The GUI track page
        # supplies these by spreading ``tracking_tuning_params_from_csv`` and the REST
        # API maps them explicitly, but THIS builder -- the one `bfs batch` uses --
        # mapped none of them, so twelve registered CSV keys reached a GUI run and were
        # silently discarded headless. A CSV ``track_merge_continuations=TRUE`` simply
        # did nothing under `bfs batch`, with nothing in the log to say so; same for
        # every mitosis gate and the min-volume noise filter.
        #
        # Integer cells go through ``_get_int_param``, which accepts a float-formatted
        # value and an explicit 0; see its docstring for the two silent failures that
        # motivates. ``test_both_request_builders_agree_on_every_tuning_param`` pins
        # every field here to the shared mapper so the two cannot drift again.
        mitosis_cost_threshold=float(_get_param(params, "track_mitosis_cost_threshold", 0.7)),
        daughter_max_distance_factor=float(_get_param(params, "track_daughter_max_distance_factor", 2.0)),
        daughter_volume_ratio_max=float(_get_param(params, "track_daughter_volume_ratio_max", 3.0)),
        mitosis_volume_percentile=float(_get_param(params, "track_mitosis_volume_percentile", 25.0)),
        min_track_length_for_mitosis=_get_int_param(params, "track_min_track_length_for_mitosis", 3),
        mitosis_phenotype_validation=_get_param(params, "track_mitosis_phenotype_validation", False),
        merge_continuations=_get_param(params, "track_merge_continuations", False),
        continuation_max_gap=_get_int_param(params, "track_continuation_max_gap", 2),
        continuation_ratio_lo=float(_get_param(params, "track_continuation_ratio_lo", 0.7)),
        continuation_ratio_hi=float(_get_param(params, "track_continuation_ratio_hi", 1.4)),
        continuation_max_dist_um=float(_get_param(params, "track_continuation_max_dist_um", 15.0)),
        min_volume_um3=float(_get_param(params, "track_min_volume_um3", 0.0)),
        division_recovery=_get_param(params, "track_division_recovery", False),
        division_recovery_max_dist_um=float(_get_param(params, "track_division_recovery_max_dist_um", 11.0)),
        division_recovery_conservation_lo=float(_get_param(params, "track_division_recovery_conservation_lo", 0.60)),
        division_recovery_conservation_hi=float(_get_param(params, "track_division_recovery_conservation_hi", 1.25)),
        division_recovery_ratio_max=float(_get_param(params, "track_division_recovery_ratio_max", 1.5)),
        division_birth_order=_get_param(params, "track_division_birth_order", False),
        sister_refusion_max_frames=_get_int_param(params, "track_sister_refusion_max_frames", 1),
        reclaim_stolen_daughters=_get_param(params, "track_reclaim_stolen_daughters", False),
        reclaim_lag_frames=_get_int_param(params, "track_reclaim_lag_frames", 0),
        merge_hidden_max_frames=_get_int_param(params, "track_merge_hidden_max_frames", 2),
        merge_hidden_newborn_daughters=_get_param(params, "track_merge_hidden_newborn_daughters", False),
        compact_ids=_get_param(params, "track_compact_ids", False),
        # Post-filtering (Post-Filtering tab). cli.py forwards these 10 keys into
        # the TrackingRequest already; the adapter path (params_to_pipeline_request)
        # previously dropped every filter except min_track_length, so a pipeline
        # built via the adapter silently ignored the user's filter settings.
        max_track_length=_get_int_param(params, "track_max_length", 0),
        min_displacement=_get_param(params, "track_min_displacement", 0.0),
        max_displacement_filter=_get_param(params, "track_max_displacement", 0.0),
        must_start_before=_get_int_param(params, "track_start_before", 0),
        must_end_after=_get_int_param(params, "track_end_after", 0),
        max_gap_fraction=_get_param(params, "track_max_gap_frac", 1.0),
        remove_edge=_get_param(params, "track_remove_edge", False),
        remove_incomplete=_get_param(params, "track_remove_incomplete", False),
        remove_division_artifacts=_get_param(params, "track_remove_div_artifacts", False),
        # Post-processing (global linking + outlier-step splitting). Registry
        # defaults: 6 / True / 3.0 — kept in sync with the orchestrator reads.
        global_window=_get_int_param(params, "track_global_window", 6),
        split_on_outlier_step=bool(_get_param(params, "track_split_on_outlier_step", True)),
        outlier_k_sigma=float(_get_param(params, "track_outlier_k_sigma", 3.0)),
        # Execution / I-O knobs. cli.py forwards these too; leaving them out made
        # an adapter-built pipeline ignore the user's worker counts and output
        # format and silently write a different artifact set than `bfs batch`.
        num_workers=_get_int_param(params, "track_workers", _TD["num_workers"]),
        chunk_frames=_get_int_param(params, "track_chunk_frames", _TD["chunk_frames"]),
        prefetch=_get_int_param(params, "track_prefetch", _TD["prefetch"]),
        save_lineage=_get_param(params, "track_save_lineage", _TD["save_lineage"]),
        save_tracked_masks=_get_param(params, "track_save_tracked_masks", _TD["save_tracked_masks"]),
        save_merged_masks=_get_param(params, "track_save_merged_masks", _TD["save_merged_masks"]),
        save_mitosis_masks=_get_param(params, "track_save_mitosis_masks", _TD["save_mitosis_masks"]),
        save_cost_matrix=_get_param(params, "track_save_costs", _TD["save_cost_matrix"]),
        export_geff=_get_param(params, "track_export_geff", _TD["export_geff"]),
        output_format=as_literal(
            str(_get_param(params, "track_output_format", _TD["output_format"]) or _TD["output_format"]),
            ("parquet", "csv", "hdf5"),
            field="output_format",
        ),
        # Phenotype-driven track splitting. All CSV-derived; the CLI additionally
        # resolves the predictions path against the current run's classify output,
        # which the adapter cannot see, so the explicit CSV value is used here.
        phenotype_split=_get_param(params, "phenotype_split", False),
        phenotype_split_predictions=str(_get_param(params, "phenotype_split_predictions", "") or ""),
        phenotype_split_transitions=str(_get_param(params, "phenotype_split_transitions", "") or ""),
        phenotype_split_confidence=float(_get_param(params, "phenotype_split_confidence", 0.5) or 0.5),
        # The registered key for THIS stage is `track_skip_existing`; reading the
        # segmentation key here made the Track page's toggle inert and let a
        # `seg_skip_if_exists=True` project silently skip tracking too.
        gap_closing=_get_param(params, "track_gap_closing", True),
        max_gap_length=_get_int_param(params, "track_max_gap", 3),
        # Track-informed fragment correction (second pass)
        fragment_correction=_get_param(params, "track_fragment_correction", False),
        fragment_max_frames=_get_int_param(params, "track_fragment_max_frames", 5),
        fragment_max_um3=float(_get_param(params, "track_fragment_max_um3", 600.0)),
        fragment_union_max_um3=float(_get_param(params, "track_fragment_union_max_um3", 1600.0)),
        # Corrective second passes (bead filter, prophase rejoin, merge split)
        fragment_rejoin=_get_param(params, "track_fragment_rejoin", False),
        merge_split=_get_param(params, "track_merge_split", False),
        merge_split_min_history=_get_int_param(params, "track_merge_split_min_history", 5),
        # No ``or`` here: _get_param already returns the default for a blank or unparseable
        # cell, so the only value ``or`` ever rewrote was an explicit 0 -- which is how the
        # guard is meant to be disabled. Non-finite values are normalised at the consumer,
        # which also covers a TrackingRequest built directly.
        merge_split_min_own_median=float(_get_param(params, "track_merge_split_min_own_median", 1.4)),
        merge_split_next_frame=_get_param(params, "track_merge_split_next_frame", False),
        merge_split_backward=_get_param(params, "track_merge_split_backward", False),
        merge_split_clean_cut=_get_param(params, "track_merge_split_clean_cut", False),
        write_corrected_masks=_get_param(params, "track_write_corrected_masks", False),
        mitotic_resplit=_get_param(params, "track_mitotic_resplit", False),
        mitotic_resplit_image_folder=str(_get_param(params, "track_mitotic_resplit_image_folder", "") or ""),
        lineage_override_csv=str(_get_param(params, "track_lineage_override_csv", "") or ""),
        appearance_weight=float(_get_param(params, "track_appearance_weight", 0.03)),
        link_model=str(_get_param(params, "track_link_model", "default") or "default"),
        ooc=_get_param(params, "track_ooc", False),
        ooc_ram_gb=float(_get_param(params, "track_ooc_ram_gb", 8.0)),
        intensity_image_folder=str(_get_param(params, "track_intensity_image_folder", "") or ""),
        bead_filter=_get_param(params, "track_bead_filter", False),
        bead_image_folder=str(_get_param(params, "track_bead_image_folder", "") or ""),
        bead_min_intensity=float(_get_param(params, "track_bead_min_intensity", 0.0) or 0.0),
        bead_max_um3=float(_get_param(params, "track_bead_max_um3", 600.0)),
        bead_min_run=_get_int_param(params, "track_bead_min_run", 3),
        bead_min_track_frames=_get_int_param(params, "track_bead_min_track_frames", 10),
        bead_max_motion_um=float(_get_param(params, "track_bead_max_motion_um", 2.5)),
        bead_keep_fiducials=_get_int_param(params, "track_bead_keep_fiducials", 5),
        bead_fiducial_max_drift_um=float(_get_param(params, "track_bead_fiducial_max_drift_um", 3.0)),
        bead_fiducial_min_nucleus_dist_um=float(_get_param(params, "track_bead_fiducial_min_nucleus_dist_um", 10.0)),
        skip_existing=_get_param(params, "track_skip_existing", False),
        # GPU
        use_gpu=_get_param(params, "track_use_gpu", True),
        gpu_device=track_gpu_device,
        gpu_devices=track_gpu_devices,
        gpu_slots_per_device=_get_int_param(params, "track_gpu_slots_per_device", 1),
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


def default_feature_compartments(params: dict[str, Any], masks_dir: Path, output_dir: Path) -> list[dict[str, str]]:
    """The compartments measured when no mask set is configured (``feat_mask_sets`` blank).

    Nuclei only, as on the Features page, which preselects one mask set: cells are
    measured once a cell mask set is selected too (the guides' "select both mask sets
    in Features"). The pattern names the ``_C<n>_`` in the nuclei mask's filename: the
    channel segmentation read nuclei from, except in dual nuclei mode, which segments the
    merged channel but names the masks after ``nuclei_channel_index``
    (``segmentation.channel_utils.nuclei_mask_stem``). It matches the nuclei mask and
    not the cell mask segmentation writes beside it. The bare ``*_cp_masks*.tif`` this
    default used to resolve to matched both. Without a nuclei channel the bare pattern
    is kept, and a folder holding both masks is refused (``locate_mask_file``).
    """
    from bfs2.config.preflight import MissingParamError, nuclei_segmentation_channel

    try:
        nuclei_idx, route = nuclei_segmentation_channel(params, params.get("seg_nuclei_input_source"))
        if route == "merged":
            nuclei_idx = get_param(params, "nuclei_channel_index", nuclei_idx)
        pattern = f"*_C{nuclei_idx}_*_cp_masks*.tif"
    except MissingParamError:
        pattern = "*_cp_masks*.tif"
    try:
        masks_rel = masks_dir.resolve().relative_to(output_dir.resolve()).as_posix()
    except (ValueError, OSError):
        masks_rel = masks_dir.name
    return [{"dir": masks_rel, "pattern": pattern, "label": "nuclei"}]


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
        cp_enable_coloc_overlap=_get_param(params, "cp_enable_coloc_overlap", False),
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
        compartments=compartments
        if compartments is not None
        else default_feature_compartments(params, masks_dir, output_dir),
        compartment_encoding=_get_param(params, "feat_compartment_encoding", "Column prefix (nuclei_Area, cyto_Area)"),
        selected_scene_keys=selected_scene_keys,
        plate_metadata_csv=_get_param(params, "feat_plate_metadata_csv", ""),
        plate_annotations=_get_param(params, "feat_plate_annotations", ""),
        plate_annotation_columns=_get_param(params, "feat_plate_annotation_columns", ""),
        write_batch_metadata=_get_param(params, "feat_write_batch_metadata", False),
        # --- embeddings (W5) ---
        emb_enabled=_get_param(params, "emb_enabled", False),
        emb_model_dir=_get_param(params, "emb_model_dir", "models/embeddings"),
        emb_models=_get_param(params, "emb_models", ""),
        emb_level=as_literal(
            str(_get_param(params, "emb_level", "fov")).strip().lower(), ("fov", "object"), field="emb_level"
        ),
        emb_batch_size=_get_int_param(params, "emb_batch_size", 64),
        emb_crop_size=_get_int_param(params, "emb_crop_size", 0),
        emb_channel_order=_get_param(params, "emb_channel_order", ""),
        # --- end embeddings (W5) ---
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
        feature_families=str(_get_param(params, "cls_feature_families", "") or ""),
    )


# --- profiling (W6)
def _profiling_list(params: dict[str, str], name: str, default: str) -> tuple[str, ...]:
    """A comma-separated CSV cell as a tuple; a blank cell or ``none`` is empty, an absent one ``default``."""
    raw = params.get(name)
    text = default if raw is None else str(raw)
    parts = tuple(part.strip() for part in text.split(",") if part.strip())
    return () if parts == ("none",) else parts


def _profiling_number(params: dict[str, str], name: str, default: float) -> float:
    """A numeric CSV cell; blank or absent reads ``default``, anything unparsable raises."""
    raw = params.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(str(raw).strip())
    except ValueError:
        raise ValueError(
            f"{name}={raw!r} is not a number. Set it in the project's processing_parameters.csv."
        ) from None


def params_to_profiling_request(params: dict[str, str], output_dir: Path) -> ProfilingRequest:
    """Convert CSV parameters to a ProfilingRequest (every ``prof_*`` key; defaults mirror the dataclass).

    Column names (batch, control, annotation) and the feature families must be non-empty, so a blank
    cell reads the default; the step and task lists treat a blank cell as "none".
    """

    def text(name: str, default: str) -> str:
        return str(params.get(name) or "").strip() or default

    feature_table = str(params.get("prof_feature_table") or "").strip()
    table_path = Path(feature_table) if feature_table else None
    if table_path is not None and not table_path.is_absolute():
        table_path = output_dir / table_path
    return ProfilingRequest(
        output_dir=output_dir,
        feature_table=table_path,
        feature_families=_profiling_list(params, "prof_feature_families", "all") or ("all",),
        aggregation_level=as_literal(
            text("prof_aggregation_level", "well"), ("site", "well"), field="prof_aggregation_level"
        ),
        aggregation_statistic=as_literal(
            text("prof_aggregation_statistic", "median"), ("median", "mean"), field="prof_aggregation_statistic"
        ),
        corrections=_profiling_list(params, "prof_corrections", "mad"),
        feature_selection=_get_param(params, "prof_feature_selection", True),
        batch_column=text("prof_batch_column", "Metadata_Batch"),
        control_column=text("prof_control_column", "Metadata_control_type"),
        control_label=text("prof_control_label", "negcon"),
        perturbation_columns=_profiling_list(params, "prof_perturbation_column", "Metadata_broad_sample")
        or ("Metadata_broad_sample",),
        annotation_column=text("prof_annotation_column", "Metadata_paper_target"),
        tasks=_profiling_list(params, "prof_tasks", "PNSB,PNSBW,NSCB"),
        null_size=int(_profiling_number(params, "prof_null_size", 100_000)),
        fdr_threshold=_profiling_number(params, "prof_fdr_threshold", 0.05),
        map_thresholds=tuple(float(t) for t in _profiling_list(params, "prof_map_thresholds", "0.25,0.5,0.75,0.95")),
        engine=as_literal(text("prof_engine", "dense"), ("dense", "copairs"), field="prof_engine"),
        embedding_methods=_profiling_list(params, "prof_embedding_methods", "umap,tsne"),
        seed=int(_profiling_number(params, "prof_seed", 0)),
    )


# --- end profiling (W6)


# --- batch-effect QC report (bfs qc_report)
def _qc_whole_number(params: dict[str, str], name: str, default: int) -> int:
    """A whole-number CSV cell; ``3000.0`` (a spreadsheet's integer) passes, ``3000.5`` raises naming the param."""
    value = _profiling_number(params, name, default)
    if not float(value).is_integer():
        raise ValueError(f"{name}={params.get(name)!r} must be a whole number. Set it in processing_parameters.csv.")
    return int(value)


def _qc_cutoffs(params: dict[str, str], name: str, default: str) -> tuple[float, float, float]:
    """Three comma-separated severity cut-offs (mild, moderate, severe); anything else raises naming the param."""
    raw = str(params.get(name) or "").strip() or default
    try:
        values = [float(part) for part in raw.split(",") if part.strip()]
    except ValueError:
        values = []
    if len(values) != 3:
        raise ValueError(
            f"{name}={raw!r} must be three comma-separated numbers (mild, moderate, severe), e.g. {default}."
        )
    return (values[0], values[1], values[2])


def params_to_qc_report_request(
    params: dict[str, str], project_roots: list[Path], output_dir: Path | None = None
) -> QCReportRequest:
    """Convert CSV parameters to a QCReportRequest (every ``qc_*`` key; defaults mirror the dataclass).

    Column names, the batch definition, feature families and formats must be non-empty, so a blank
    cell reads the default. The biology, embedding and correction lists treat a blank cell (or
    ``none``) as "none". A relative ``qc_batch_map`` is read from the first project. Without
    ``output_dir`` the report goes to ``<first project>/qc_reports``.
    """

    def text(name: str, default: str) -> str:
        return str(params.get(name) or "").strip() or default

    batch_map = text("qc_batch_map", "")
    batch_map_path = Path(batch_map) if batch_map else None
    if batch_map_path is not None and not batch_map_path.is_absolute() and project_roots:
        batch_map_path = Path(project_roots[0]) / batch_map_path
    extra: dict[str, Any] = {} if output_dir is None else {"output_dir": output_dir}
    return QCReportRequest(
        project_roots=list(project_roots),
        chain=text("qc_chain", ""),
        predictions_name=text("qc_predictions_name", ""),
        batch_columns=_profiling_list(params, "qc_batch_columns", "auto") or ("auto",),
        batch_map=batch_map_path,
        biology_columns=_profiling_list(params, "qc_biology_columns", "auto"),
        control_column=text("qc_control_column", ""),
        control_label=text("qc_control_label", ""),
        unit_column=text("qc_unit_column", "scene_key"),
        bridge_column=text("qc_bridge_column", "Metadata_Well"),
        feature_families=_profiling_list(params, "qc_feature_families", "all") or ("all",),
        max_cells_per_batch=_qc_whole_number(params, "qc_max_cells_per_batch", 3000),
        eps2_thresholds=_qc_cutoffs(params, "qc_eps2_thresholds", "0.01,0.06,0.14"),
        unit_omega2_thresholds=_qc_cutoffs(params, "qc_unit_omega2_thresholds", "0.1,0.25,0.5"),
        classifier_skill_thresholds=_qc_cutoffs(params, "qc_classifier_skill_thresholds", "0.1,0.3,0.6"),
        embedding_methods=_profiling_list(params, "qc_embedding_methods", "pca"),
        candidate_corrections=_profiling_list(
            params, "qc_candidate_corrections", "robust_z,ratio_median,quantile,combat"
        ),
        run_classifier_gap=get_param(params, "qc_run_classifier_gap", True),
        hash_inputs=as_literal(text("qc_hash_inputs", "fast"), QC_HASH_INPUTS, field="qc_hash_inputs"),
        formats=_profiling_list(params, "qc_report_formats", "html,json,csv") or ("html", "json", "csv"),
        seed=_qc_whole_number(params, "qc_seed", 0),
        title=text("qc_title", ""),
        **extra,
    )


# --- end batch-effect QC report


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
