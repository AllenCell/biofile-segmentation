"""
Preprocessing Page for BFS2 Streamlit UI.

Handles black reference, z-attenuation, and denoising settings.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import streamlit as st

from bfs2.adapters import params_to_preprocess_request
from bfs2.adapters.params_adapter import preprocessing_steps_enabled
from bfs2.config.param_resolution import label_free_channel_indices
from bfs2.preprocessing.channel_alignment import generate_channel_alignment, resolve_alignment_channels
from bfs2.preprocessing.label_free_temporal import resolve_lf_temporal_context
from bfs2.preprocessing.label_free_tta import LF_TTA_MODES
from bfs2.preprocessing.label_free_z_resample import params_with_rows_voxel_z_um, resolve_lf_z_resample_factor
from bfs2.utils.folder_naming import (
    get_input_source_display_name,
    get_preproc_folder_name,
    get_step_input_options,
    resolve_preprocessing_paths,
)
from bfs2.utils.path_utils import is_url_path

from ..assistant_panel import pressed_by_assistant
from ..background_jobs import JobState
from ..params import (
    DEFAULT_PARAMS,
    batch_update_params,
    get_cached_params_csv_path,
    get_param,
    get_params,
    set_param,
)
from ..stage_jobs import active_job, attach_to_job, render_job_panel, start_or_attach, stop_active_job
from ..state import add_completed_stage, get_state, restore_completed_stages_from_disk, set_state
from ..state_manager import sm
from ..ui_kit import advanced_expander, media_frame, media_size, page_header, run_bar, section, subsection

# Display value mappings for radio buttons (param values -> display text)
BLACKREF_MODE_DISPLAY = {"offset": "Fixed Pixel Offset", "image": "Image Subtraction"}
DENOISE_METHOD_DISPLAY = {
    "dynamic": "Dynamic Rescaling",
    "constant": "Constant Rescaling",
    "selfcal": "Constant (self-calibrated)",
}

_PARAM_DEFAULTS = {entry["Parameter"]: entry["Value"] for entry in DEFAULT_PARAMS}


def _figure_theme() -> str | None:
    """The page theme ("light" or "dark") for the histogram builders, or None when Streamlit cannot say."""
    theme_type = getattr(getattr(st.context, "theme", None), "type", None)
    return theme_type if theme_type in ("light", "dark") else None


@st.cache_resource(ttl=30)
def _cached_detect_gpus():
    """Cached NVML GPU probe (U16).

    ``detect_gpus()`` queries NVML on every call; running it in the page body
    re-probed the GPUs on every rerun. Caching the result (30s TTL) keeps the
    probe out of the hot rerun path while still refreshing periodically.
    """
    try:
        from bfs2.utils.gpu_scheduler import detect_gpus

        return detect_gpus()
    except Exception:  # noqa: BLE001
        return []


def _float_stats_params(params: dict, row: Mapping | None) -> dict | None:
    """Params for Generate Float Stats with the selected row's z spacing, or ``None`` after showing why not.

    An invalid ``lf_model_voxel_z_um`` or ``lf_temporal_context`` (or a row layout it cannot use) raises
    ``ValueError``; shown here with ``st.error`` so the page keeps rendering instead of dying on the
    button press.
    """
    try:
        scene_params = params_with_rows_voxel_z_um(params, [row] if row is not None else [])
        resolve_lf_z_resample_factor(scene_params)
        resolve_lf_temporal_context(scene_params)
    except ValueError as e:
        st.error(f"Cannot generate float stats: {e}")
        return None
    return scene_params


def _stats_timepoints(params: dict, row: Mapping | None) -> tuple[int, tuple[int, int] | None]:
    """The first timepoint and 1-based ``tp_range`` window Generate Float Stats reads for the selected row.

    A row's ``tp_start``/``tp_end`` replace the project ``tp_range`` in its run (``row_tp_range``), so the
    stats take the row's range too: with temporal context the window's edge timepoints repeat their own
    frame, and a wider window would give them neighbours the run never sees. ``(0, None)`` without a range.
    """
    from bfs2.preprocessing.orchestrator import row_tp_range

    tp_range = (row_tp_range(row) if row is not None else None) or str(get_param(params, "tp_range", "")).strip()
    try:
        first_tp = int(tp_range.split("-")[0])
    except ValueError:
        return 0, None
    if not first_tp:
        return 0, None
    try:
        return first_tp, (first_tp, int(tp_range.split("-")[-1]))
    except ValueError:
        return first_tp, None  # an unparseable end: clamp to the file's own timepoints


def build_label_free_request_kwargs(params: dict) -> dict:
    """Map params to the label-free PreprocessRequest fields (Issue #234).

    Previously the request omitted ``label_free_model_dir``, so a user-configured
    CSV path was silently dropped and the request default ``models/labelfree`` was
    always used. Centralizing the mapping keeps the model dir wired through.
    """
    return {
        "label_free_enabled": get_param(params, "label_free_enabled", False),
        "label_free_backend": get_param(params, "label_free_backend", "tensorrt"),
        "label_free_model_dir": get_param(params, "label_free_model_dir", "models/labelfree"),
        "label_free_model_variant": get_param(params, "lf_model_variant", ""),
    }


_PREPROCESSING_PARAM_WIDGET_KEYS = [
    "save_raw",
    "raw_skip_if_exists",
    "debug_mode_preproc",
    "blackref_enabled",
    "blackref_skip_if_exists",
    "blackref_mode",
    "blackref_pixel_offset",
    "blackref_save_projections",
    "zatt_enabled",
    "zatt_skip_if_exists",
    "zatt_regenerate_plots_only",
    "zatt_input_source",
    "zatt_z_model",
    "zatt_z_fit_auto",
    "zatt_z_boost_min_auto",
    "zatt_target_percentile",
    "zatt_time_model",
    "zatt_time_window",
    "zatt_max_gain",
    "zatt_debris_mask",
    "zatt_debris_area_max_um2",
    "zatt_debris_bright_k",
    "zatt_debris_clamp_fit_end",
    "zatt_apply_gain",
    "zatt_boost_only_z",
    "zatt_boost_only_t",
    "zatt_time_fit_auto",
    "zatt_nuclei_zrange_auto",
    "zatt_nuclei_hi_frac",
    "zatt_nuclei_z_lo",
    "zatt_nuclei_z_hi",
    "dataset_modality",
    "zatt_lattice_n_t_bins",
    "zatt_z_chunk",
    "zatt_xy_stride",
    "zatt_prepass_fast",
    "zatt_save_plots",
    "zatt_save_z_fits",
    "zatt_save_fits",
    "zatt_use_gpu",
    "denoise_enabled",
    "align_enabled",
    "align_transform_kind",
    "align_ref_camera_channels",
    "align_ref_channel",
    "denoise_skip_if_exists",
    "denoise_model",
    "denoise_method",
    "denoise_input_source",
    "denoise_input_path",
    "denoise_norm",
    "denoise_p_low",
    "denoise_p_high",
    "denoise_eval_mode",
    "denoise_use_gpu",
    "denoise_compression",
    "denoise_save_queue_depth",
    "denoise_max_inflight",
    "denoise_force_device_sharding",
    "denoise_cudnn_benchmark",
    "denoise_use_bfloat16",
    "denoise_compile_model",
    "denoise_use_tensorrt",
    "denoise_gpu_tiler",
    "denoise_trt_cache_dir",
    "cp3_env_type",
    "cp3_env_name",
    "cp3_env_path",
    "cp3_python",
    "const_ch0_raw_max",
    "const_ch0_out_min",
    "const_ch0_out_max",
    "const_ch1_raw_max",
    "const_ch1_out_min",
    "const_ch1_out_max",
    "const_ch2_raw_max",
    "const_ch2_out_min",
    "const_ch2_out_max",
    "const_ch3_raw_max",
    "const_ch3_out_min",
    "const_ch3_out_max",
    "intensity_sample_count",
    "label_free_enabled",
    "lf_model_variant",
    "label_free_backend",
    "lf_model_voxel_z_um",
    "lf_temporal_context",
    "lf_tta",
    "lf_roi_size",
    "lf_sw_batch_size",
    "lf_overlap",
    "lf_models_to_run",
    "lf_rescale_mode",
    "lf_ch0_out_min",
    "lf_ch0_out_max",
    "lf_ch1_out_min",
    "lf_ch1_out_max",
    "io_workers",
    "cpu_workers",
    "gpu_workers",
    "gpu_devices",
    "gpu_device",
    "gpu_slots_per_device",
    "gpu_auto_tune",
    "parallel_scenes",
]


def _typed_param_default(param_name: str):
    raw_default = _PARAM_DEFAULTS.get(param_name, "")
    if isinstance(raw_default, str):
        lowered = raw_default.lower()
        if lowered in {"true", "false"}:
            return lowered == "true"
        if re.fullmatch(r"-?\d+", raw_default):
            return int(raw_default)
        if re.fullmatch(r"-?(?:\d+\.\d*|\d*\.\d+)", raw_default):
            return float(raw_default)
    return raw_default


def _preprocessing_params_signature(params: dict[str, str]) -> tuple:
    csv_path = get_cached_params_csv_path()
    relevant_keys = sorted(
        set(
            _PREPROCESSING_PARAM_WIDGET_KEYS
            + [
                "blackref_channels",
                "denoise_channels",
                "zatt_channels",
                "gpu_devices",
                "gpu_device",
                "channel_count",
                "project_root",
            ]
            + [f"ch{i}_name" for i in range(8)]
        )
    )
    return (
        str(csv_path),
        tuple((key, str(params.get(key, ""))) for key in relevant_keys),
    )


def _sync_channel_checkbox_state(
    *,
    prefix: str,
    params_key: str,
    params: dict,
    project_root: Path,
    default_when_empty: str,
) -> None:
    channel_count = int(get_param(params, "channel_count", 0))
    if channel_count <= 0:
        return

    current_value = str(get_param(params, params_key, default_when_empty))
    select_all = current_value.lower() == "all"
    selected_indices: set[int] = set()
    if not select_all and current_value:
        try:
            selected_indices = {int(x.strip()) for x in current_value.split(",") if x.strip()}
        except ValueError:
            selected_indices = set()

    proj_hash = hash(str(project_root)) % 100000
    sync_key = f"{prefix}_channels_synced_{proj_hash}"
    for i in range(channel_count):
        st.session_state[f"{prefix}_ch_{proj_hash}_{i}"] = select_all or i in selected_indices
    st.session_state[sync_key] = current_value


def _sync_preprocessing_widget_state_from_params(params: dict) -> None:
    project_root = Path(get_state("project_root", "project"))
    sync_signature = _preprocessing_params_signature(params)
    if st.session_state.get("_preprocessing_widget_sync_signature") == sync_signature:
        return

    # Params that contain comma-separated lists must use string defaults
    # to prevent get_param from trying int("0,1") and losing the value.
    _comma_list_keys = {"gpu_devices", "gpu_device", "seg_roi_padding", "seg_merged_padding"}
    for key in _PREPROCESSING_PARAM_WIDGET_KEYS:
        default = _PARAM_DEFAULTS.get(key, "") if key in _comma_list_keys else _typed_param_default(key)
        st.session_state[key] = get_param(params, key, default)

    # Rehydrate custom float-rescaling widget aliases used by the histogram UI.
    # These widgets do not use the canonical param name as their Streamlit key,
    # so they must be explicitly seeded from the saved params snapshot.
    for ch in range(4):
        st.session_state[f"denoise_const_ch{ch}_out_min"] = float(get_param(params, f"const_ch{ch}_out_min", 0.0))
        st.session_state[f"denoise_const_ch{ch}_out_max"] = float(get_param(params, f"const_ch{ch}_out_max", 1.0))

    for ch in range(2):
        st.session_state[f"lf_lf_ch{ch}_out_min"] = float(get_param(params, f"lf_ch{ch}_out_min", 0.0))
        st.session_state[f"lf_lf_ch{ch}_out_max"] = float(get_param(params, f"lf_ch{ch}_out_max", 1.0))

    _sync_channel_checkbox_state(
        prefix="blackref",
        params_key="blackref_channels",
        params=params,
        project_root=project_root,
        default_when_empty="all",
    )
    _sync_channel_checkbox_state(
        prefix="zatt",
        params_key="zatt_channels",
        params=params,
        project_root=project_root,
        default_when_empty="all",
    )
    _sync_channel_checkbox_state(
        prefix="denoise",
        params_key="denoise_channels",
        params=params,
        project_root=project_root,
        default_when_empty="0",
    )

    gpus = _cached_detect_gpus()
    if gpus:
        gpu_labels = [f"GPU {gid}: {name} ({mem // (1024**3)} GB)" for gid, name, mem in gpus]
        # Default to ALL detected GPUs when no preference saved (matches segment/track).
        all_gpu_ids_str = ",".join(str(gid) for gid, _, _ in gpus)
        saved_ids_str = str(get_param(params, "gpu_devices", get_param(params, "gpu_device", all_gpu_ids_str)))
        saved_ids = {int(x.strip()) for x in saved_ids_str.split(",") if x.strip().isdigit()}
        st.session_state["gpu_devices_select"] = [
            label for label in gpu_labels if int(label.split(":")[0].split()[-1]) in saved_ids
        ]
        if not st.session_state["gpu_devices_select"]:
            st.session_state["gpu_devices_select"] = list(gpu_labels)

    st.session_state["_preprocessing_widget_sync_signature"] = sync_signature


def _lf_model_dir_fingerprint(model_dir_str: str) -> str:
    """Quick fingerprint of model directory contents for cache invalidation."""
    model_dir = Path(model_dir_str)
    if not model_dir.exists():
        return "missing"
    # Count subdirs and check for key files — changes when models are added/removed
    parts = []
    for d in sorted(model_dir.iterdir()):
        if d.is_dir():
            subfiles = sorted(f.name for f in d.rglob("config.yaml"))
            parts.append(f"{d.name}:{len(subfiles)}")
    return "|".join(parts) or "empty"


@st.cache_data(show_spinner=False)
def _cached_discover_lf_variants(model_dir_str: str, fingerprint: str) -> list[str]:
    from bfs2.preprocessing.label_free_prediction import discover_model_variants

    return discover_model_variants(Path(model_dir_str))


@st.cache_resource(show_spinner=False)
def _cached_discover_lf_models(model_dir_str: str, variant: str, fingerprint: str) -> dict:
    from bfs2.preprocessing.label_free_prediction import discover_models

    return discover_models(Path(model_dir_str), variant=variant)


def _resolve_local_raw_tif(
    preprocessed_dir: Path,
    crop_suffix: str,
    raw_stem: str,
    scene: int,
    bf_channel: int,
    timepoint: int,
) -> Path | None:
    """Locate the extracted brightfield Raw TIF for a (scene, channel, timepoint).

    Mirrors the orchestrator's Raw-folder resolution (``Raw{suffix}`` → ``Raw_Crop``
    → ``Raw``) and globs for the channel/timepoint TIF, tolerating ``.tif``,
    ``.tiff`` and ``.ome.tif`` extensions. Returns ``None`` when no local Raw tif
    exists so the caller can fall back to reading the source file.
    """
    scene_folder = f"{raw_stem}_S{scene}"
    # A literal dot right after the zero-padded timepoint anchors the extension,
    # so we match ``.tif`` / ``.tiff`` / ``.ome.tif`` but never a longer
    # timepoint like ``T00010``. Results are filtered to tif extensions.
    ct_token = f"_C{bf_channel}_T{timepoint:04d}."

    def _first_tif(directory: Path, pattern: str) -> Path | None:
        hits = sorted(h for h in directory.glob(pattern) if h.name.lower().endswith((".tif", ".tiff")))
        return hits[0] if hits else None

    raw_dir_candidates = [
        preprocessed_dir / f"Raw{crop_suffix}",
        preprocessed_dir / "Raw_Crop",
        preprocessed_dir / "Raw",
    ]
    for raw_dir in raw_dir_candidates:
        scene_dir = raw_dir / scene_folder
        if scene_dir.exists():
            hit = _first_tif(scene_dir, f"*{ct_token}*")
            if hit:
                return hit
        if raw_dir.exists():
            hit = _first_tif(raw_dir, f"*_S{scene}{ct_token}*")
            if hit:
                return hit
    return None


def _parse_gpu_ids(value: str | int | None) -> list[int]:
    """Parse GPU IDs from comma-separated text."""
    if value is None:
        return []
    if isinstance(value, int):
        return [int(value)]
    out: list[int] = []
    seen: set[int] = set()
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        try:
            gpu_id = int(part)
        except ValueError:
            continue
        if gpu_id < 0 or gpu_id in seen:
            continue
        seen.add(gpu_id)
        out.append(gpu_id)
    return out


def _primary_gpu(value: str | int | None) -> int:
    """Return primary GPU ID from list/int input."""
    ids = _parse_gpu_ids(value)
    return ids[0] if ids else 0


def _render_path_display(project_root: Path, params: dict, step: str) -> dict:
    """
    Render input/output path display for a preprocessing step.

    Returns the resolved paths dict with guaranteed input_path and output_path values.
    """
    paths = resolve_preprocessing_paths(project_root, params, step)

    # Ensure input_path and output_path are always populated (use fallback if None)
    if not paths.get("input_path"):
        paths["input_path"] = project_root / "preprocessed" / paths["input_folder"]
    if not paths.get("output_path"):
        paths["output_path"] = project_root / "preprocessed" / paths["output_folder"]

    # Display full paths for clarity
    input_status = "[OK]" if paths["input_exists"] else "[X]"
    output_status = "[OK]" if paths["output_exists"] else "[-]"

    col1, col2 = st.columns(2)
    with col1:
        st.caption(f"Input: `{paths['input_path']}` {input_status}")
    with col2:
        st.caption(f"Output: `{paths['output_path']}` {output_status}")

    return paths


def _apply_param_and_sync(param_name: str, value: int | float | str):
    """Apply parameter value and sync to session_state widget key."""
    set_param(param_name, str(value))
    # Also update session_state so widget reflects new value on rerun
    if param_name in st.session_state:
        st.session_state[param_name] = value


def _get_selected_denoise_channels(params: dict, project_root: Path) -> list[int]:
    """Return the currently selected denoise channels, preferring live checkbox state."""
    from bfs2.preprocessing.intensity_analysis import parse_channel_list

    channel_count = int(get_param(params, "channel_count", 0))
    if channel_count <= 0:
        return [0]

    proj_hash = hash(str(project_root)) % 100000
    selected_from_widgets: list[int] = []
    saw_widget_state = False
    for i in range(channel_count):
        checkbox_key = f"denoise_ch_{proj_hash}_{i}"
        if checkbox_key in st.session_state:
            saw_widget_state = True
            if st.session_state[checkbox_key]:
                selected_from_widgets.append(i)

    if saw_widget_state:
        return selected_from_widgets or [0]

    denoise_channels_str = get_param(params, "denoise_channels", "0")
    parsed = parse_channel_list(denoise_channels_str)
    return parsed or [0]


def _recast_uses_tile_levels(params: dict) -> bool:
    """Opt-in toggle for tile-norm recast endpoints (CSV strings are truthy)."""
    return str(get_param(params, "denoise_recast_use_tile_levels", "False")).strip().lower() in ("true", "1", "yes")


def _gui_contrast_roles(params: dict) -> dict[str, int]:
    """Nuclei/cyto ``roles`` for the optimize-contrast recast, resolved from the page's
    ``nuclei_channel_index`` / ``cyto_channel_index`` params. Shared by the per-plate and
    per-position GUI paths so both feed the canonical ``denoise_contrast`` helpers the same roles."""
    roles: dict[str, int] = {}
    for param_name, role in (("nuclei_channel_index", "nuclei"), ("cyto_channel_index", "cyto")):
        try:
            idx = int(get_param(params, param_name, -1))
        except (TypeError, ValueError):
            continue
        if idx >= 0:
            roles[role] = idx
    return roles


def gui_optimize_contrast_edits(project_dir: Path, params: dict) -> dict[str, str]:
    """Per-plate "optimize contrast" const_ch edits for the GUI, matching the headless bat run.

    Resolves the nuclei/cyto roles from the page's ``nuclei_channel_index`` / ``cyto_channel_index``
    params and delegates to the canonical ``bfs2.preprocessing.denoise_contrast`` implementation, so
    the GUI lands the IDENTICAL per-plate ``const_ch{ch}`` recast (median across ALL denoise
    ``float_stats_ch{N}.json`` scene sidecars) as ``7_batch_norm.bat`` / ``bfs2/tools/batch_norm.py``.

    Pure (no Streamlit widgets) so it is unit-testable against the shared headless function. Returns
    ``{}`` when no fluorescent channel has a usable denoise float_stats sidecar yet.
    """
    from bfs2.preprocessing.denoise_contrast import DEFAULT_HEADROOM, compute_optimize_contrast_edits

    roles = _gui_contrast_roles(params)
    return compute_optimize_contrast_edits(
        Path(project_dir),
        roles,
        headroom=DEFAULT_HEADROOM,
        use_tile_levels=_recast_uses_tile_levels(params),
    )


def gui_write_per_position_contrast(
    project_dir: Path, filelist_path: Path, params: dict, params_csv: Path
) -> tuple[dict[int, dict[str, str]], list[int]]:
    """Per-POSITION "optimize contrast" for the GUI: writes each position's own recast as PER-ROW
    filelist columns (same ``const_ch{ch}_out_min/out_max/raw_max`` key names) and CLEARS those keys
    in ``params_csv``, via the shared ``denoise_contrast.write_per_position_contrast`` — so the value
    lives in exactly one place. Constant Rescaling is preserved (held constant across a position's
    timepoints; varies only between positions).

    Pure (no Streamlit widgets) so it is unit-testable against the shared writer. Returns
    ``(written_row_map, fl_channels)`` — the ``{row_index: edits}`` written and the FL channel list
    (so the caller can drop the now-stale plate-level ``const_ch`` keys from the in-memory params).
    """
    from bfs2.preprocessing.denoise_contrast import DEFAULT_HEADROOM, fl_channels, write_per_position_contrast

    roles = _gui_contrast_roles(params)
    written = write_per_position_contrast(
        Path(project_dir),
        Path(filelist_path),
        roles,
        headroom=DEFAULT_HEADROOM,
        params_csv=Path(params_csv),
        use_tile_levels=_recast_uses_tile_levels(params),
    )
    return written, sorted(fl_channels(roles))


def render_float_output_rescaling(
    ch: int,
    ch_name: str,
    param_prefix: str,
    state_prefix: str,
    output_stats: dict | None,
    output_scene_name: str,
    params: dict,
    project_root: Path,
    size_key: str | None = None,
):
    """Render float output histogram + recommendation buttons + number inputs for one channel.

    Shared between denoise constant rescaling and label-free constant rescaling.

    Parameters
    ----------
    ch : int
        Channel index (0-based within the prefix's namespace).
    ch_name : str
        Display name for the channel.
    param_prefix : str
        Parameter prefix for out_min/out_max keys, e.g. "const_ch" or "lf_ch".
    state_prefix : str
        Session-state prefix for widget key isolation, e.g. "denoise" or "lf".
    output_stats : dict | None
        Float stats dict (from float_stats.json or compute_float_stats).
    output_scene_name : str
        Scene name string for header display.
    params : dict
        Processing parameters dict.
    project_root : Path
        Project root for saving plots.
    size_key : str, optional
        ``media_size`` control shared with other histograms; when omitted the histogram frame
        renders its own size control.
    """
    output_header = f"**Output Float Stats** - {output_scene_name}" if output_scene_name else "**Output Float Stats**"
    st.markdown(output_header)

    has_stats = bool(output_stats and "error" not in output_stats)
    if output_stats and "error" in output_stats:
        st.warning(f"Error: {output_stats['error']}")
    elif not has_stats:
        st.info("Generate or load float stats to see histogram and recommendations.")

    if has_stats:
        # Stats summary
        st.caption(
            f"Min: {output_stats.get('min', 0):.4f} | Max: {output_stats.get('max', 1):.4f} | "
            f"P99: {output_stats.get('p99', 0):.4f} | Mode: {output_stats.get('mode', 0):.4f}"
        )

        # Histogram
        if output_stats.get("histogram") and output_stats["histogram"].get("counts"):
            try:
                import matplotlib.pyplot as plt

                from bfs2.preprocessing.intensity_analysis import create_float_histogram_figure

                current_out_min = float(get_param(params, f"{param_prefix}{ch}_out_min", 0.0))
                current_out_max = float(get_param(params, f"{param_prefix}{ch}_out_max", 1.0))

                fig, pixel_stats = create_float_histogram_figure(
                    output_stats, current_out_min, current_out_max, f"{ch_name} Float Output", theme=_figure_theme()
                )
                with media_frame(f"{state_prefix}_float_ch{ch}", "S", size_key=size_key):
                    st.pyplot(fig)

                # Pixel distribution stats
                if pixel_stats and pixel_stats.get("total", 0) > 0:
                    below_pct = pixel_stats.get("below_min_pct", 0)
                    in_range_pct = pixel_stats.get("in_range_pct", 0)
                    above_pct = pixel_stats.get("above_max_pct", 0)
                    st.caption(
                        f"[LOW] Below out_min (->0): {pixel_stats['below_min']:,} ({below_pct:.1f}%) | "
                        f"[OK] In range (stretched): {pixel_stats['in_range']:,} ({in_range_pct:.1f}%) | "
                        f"[HIGH] Above out_max (->65535): {pixel_stats['above_max']:,} ({above_pct:.1f}%)"
                    )

                # Save button
                if st.button(
                    "Save", key=f"save_{state_prefix}_outplot_ch{ch}", help="Save plot to preprocessed folder"
                ) or pressed_by_assistant(f"save_{state_prefix}_outplot_ch{ch}"):
                    save_fig, _ = create_float_histogram_figure(
                        output_stats, current_out_min, current_out_max, f"{ch_name} Float Output"
                    )
                    plots_dir = project_root / "preprocessed" / f"{state_prefix}_intensity_plots"
                    plots_dir.mkdir(parents=True, exist_ok=True)
                    scene_prefix = output_scene_name.replace("_", "-") if output_scene_name else "scene"
                    filename = f"{scene_prefix}_ch{ch}_output_float.png"
                    save_fig.savefig(plots_dir / filename, dpi=150, bbox_inches="tight")
                    plt.close(save_fig)
                    st.success(f"Saved: {filename}")

                plt.close(fig)
            except Exception as e:
                st.warning(f"Could not render histogram: {e}")

        # Recommendation buttons
        from bfs2.preprocessing.intensity_analysis import get_float_histogram_mode

        mode_val = get_float_histogram_mode(output_stats)
        p99_val = output_stats.get("p99")
        max_val = output_stats.get("max")
        tile_low_val = output_stats.get("tile_low")
        tile_high_val = output_stats.get("tile_high")

        st.markdown("**Apply to Output Range (float):**")

        out_btn1, out_btn2 = st.columns(2)
        with out_btn1:
            st.caption("Out Min (float)")
            if mode_val is not None:
                if st.button(
                    f"Mode: {mode_val:.4f}", key=f"apply_{state_prefix}_outmin_mode_ch{ch}"
                ) or pressed_by_assistant(f"apply_{state_prefix}_outmin_mode_ch{ch}"):
                    _apply_param_and_sync(f"{param_prefix}{ch}_out_min", mode_val)
                    st.rerun()
            if tile_low_val is not None:
                if st.button(
                    f"Tile floor: {tile_low_val:.4f}",
                    key=f"apply_{state_prefix}_outmin_tile_ch{ch}",
                    help="Median per-tile P1 - the typical local background floor (tile-norm calc)",
                ) or pressed_by_assistant(f"apply_{state_prefix}_outmin_tile_ch{ch}"):
                    _apply_param_and_sync(f"{param_prefix}{ch}_out_min", tile_low_val)
                    st.rerun()
        with out_btn2:
            st.caption("Out Max (float)")
            if p99_val is not None:
                if st.button(
                    f"P99: {p99_val:.4f}", key=f"apply_{state_prefix}_outmax_p99_ch{ch}"
                ) or pressed_by_assistant(f"apply_{state_prefix}_outmax_p99_ch{ch}"):
                    _apply_param_and_sync(f"{param_prefix}{ch}_out_max", p99_val)
                    st.rerun()
            if max_val is not None:
                if st.button(
                    f"Max: {max_val:.4f}", key=f"apply_{state_prefix}_outmax_max_ch{ch}"
                ) or pressed_by_assistant(f"apply_{state_prefix}_outmax_max_ch{ch}"):
                    _apply_param_and_sync(f"{param_prefix}{ch}_out_max", max_val)
                    st.rerun()
            if tile_high_val is not None:
                if st.button(
                    f"Tile P99: {tile_high_val:.4f}",
                    key=f"apply_{state_prefix}_outmax_tile_ch{ch}",
                    help="Max per-tile P99 - the brightest tile's ceiling (tile-norm calc)",
                ) or pressed_by_assistant(f"apply_{state_prefix}_outmax_tile_ch{ch}"):
                    _apply_param_and_sync(f"{param_prefix}{ch}_out_max", tile_high_val)
                    st.rerun()

    # Number inputs for manual control
    st.markdown("**Manual Output Range (float):**")
    sm.number_input(
        "Out Min (float)",
        f"{state_prefix}_{param_prefix}{ch}_out_min",
        default=0.0,
        min_value=-10000.0,
        max_value=10000.0,
        step=0.001,
        format="%.4f",
        param_name=f"{param_prefix}{ch}_out_min",
        help="Float threshold: values below this become 0 (use Mode for background). Can be negative for label-free outputs.",
    )

    sm.number_input(
        "Out Max (float)",
        f"{state_prefix}_{param_prefix}{ch}_out_max",
        default=1.0,
        min_value=-10000.0,
        max_value=10000.0,
        step=0.01,
        format="%.4f",
        param_name=f"{param_prefix}{ch}_out_max",
        help="Float threshold: this value maps to 65535. Values above are clipped.",
    )


def render_constant_rescaling_ui(params: dict, paths: dict, channels_to_denoise: list[int] | None = None):
    """
    Render per-channel constant rescaling parameters with intensity analysis.

    Args:
        params: Processing parameters dict
        paths: Resolved paths dict from resolve_preprocessing_paths (passed from parent
               to ensure consistency with displayed paths)

    Provides:
    - Input intensity analysis to determine raw_max
    - Output intensity analysis to determine out_min/out_max
    - Side-by-side histograms for input and output
    - Per-channel raw_max, out_min, out_max settings
    """

    st.markdown("---")
    subsection("Constant Rescaling Parameters")
    st.caption(
        "Analyze intensities to determine optimal rescaling values. Input analysis helps set raw_max; output analysis helps set out_min/out_max."
    )

    # ---- One-click optimize (matches headless 7_batch_norm.bat / process_and_train.py) ----
    # Unlike the manual buttons below (single scene, hand-picked percentiles), this reads the denoise
    # float_stats sidecars and lands the identical const_ch recast as the headless run, via the
    # shared bfs2.preprocessing.denoise_contrast implementation. The scope radio mirrors the headless
    # --optimize-contrast-scope: "plate" medians across scenes -> ONE recast in the params CSV;
    # "position" computes each position's own recast -> PER-ROW filelist columns + cleared CSV keys.
    st.markdown("**Auto-Stretch (matches headless batch-norm):**")
    contrast_scope = st.radio(
        "Optimize-contrast scope",
        options=["plate", "position"],
        format_func=lambda s: (
            "Per-plate (one recast for all positions -> params CSV)"
            if s == "plate"
            else "Per-position (per-row filelist; constant within each position)"
        ),
        key="optimize_contrast_scope",
        horizontal=True,
        help=(
            "plate: median across ALL scene sidecars -> one const_ch set in processing_parameters.csv "
            "(matches 7_batch_norm.bat). position: each position's own recast written as per-row "
            "filelist columns (const_ch{N}_out_min/out_max/raw_max) with the CSV keys cleared, so a "
            "value lives in one place; Constant Rescaling stays held constant across a position's "
            "timepoints and varies only between positions."
        ),
    )
    st.caption(
        "One click: reads denoise float_stats sidecars and applies the same const_ch "
        "raw_max/out_min/out_max as the headless run (per-plate median, or per-position from each "
        "scene's own sidecar). Run denoise first."
    )
    if st.button(
        "Optimize contrast (from float-stats)",
        key="optimize_contrast_per_plate_btn",
        help=(
            "Compute const_ch raw_max/out_min/out_max from float_stats_ch{N}.json, matching "
            "bfs2/tools/batch_norm.py / process_and_train.py. Run denoise first."
        ),
    ) or pressed_by_assistant("optimize_contrast_per_plate_btn"):
        if contrast_scope == "position":
            project_dir = Path(get_state("project_root", "project"))
            filelist_path = get_param(params, "file_list_csv", "") or get_state("csv_filepath")
            if not filelist_path or not Path(filelist_path).exists():
                st.warning(
                    "Per-position optimize-contrast needs a file-list CSV (Load Data -> CSV of paths). "
                    "None found; switch to per-plate or load a file list first."
                )
            else:
                written, channels = gui_write_per_position_contrast(
                    project_dir, Path(filelist_path), params, get_cached_params_csv_path()
                )
                if not written:
                    st.warning(
                        "No denoise float_stats sidecars found for these positions. Run denoise first "
                        "so float_stats_ch{N}.json sidecars exist, then retry."
                    )
                else:
                    # The writer cleared the plate const_ch keys in the CSV; drop them from the
                    # in-memory params too so a later "Save Parameters" can't re-add them (the value
                    # now lives ONLY in the per-row filelist columns).
                    for ch in channels:
                        for suf in ("raw_max", "out_min", "out_max"):
                            params.pop(f"const_ch{ch}_{suf}", None)
                    _apply_param_and_sync("denoise_method", "constant")
                    st.success(
                        f"Wrote per-position contrast to {len(written)} position(s) in the file list "
                        f"and cleared the plate const_ch keys ({len(channels)} channel(s))."
                    )
                    st.rerun()
        else:
            edits = gui_optimize_contrast_edits(Path(get_state("project_root", "project")), params)
            if not edits:
                st.warning(
                    "No denoise float_stats sidecars found for this plate. Run denoise first so "
                    "float_stats_ch{N}.json sidecars exist, then retry."
                )
            else:
                for edit_key, edit_val in edits.items():
                    if edit_key == "denoise_method":
                        # The GUI radio uses the short option value ("constant"); the canonical CSV
                        # value "Constant Rescaling" would not match the radio and revert to dynamic.
                        _apply_param_and_sync("denoise_method", "constant")
                    else:
                        _apply_param_and_sync(edit_key, edit_val)
                n_ch = len([k for k in edits if k.endswith("_raw_max")])
                # st.toast survives the st.rerun() below; a plain st.success() would vanish on the rerun.
                st.toast(
                    f"Applied per-plate optimized contrast to {n_ch} channel(s) (matches headless batch-norm).",
                    icon=":material/check_circle:",
                )
                st.rerun()

    # Get channels to denoise from the caller when available.
    channel_count = int(get_param(params, "channel_count", 0))
    if channels_to_denoise is None:
        channels_to_denoise = _get_selected_denoise_channels(
            params, project_root=Path(get_state("project_root", "project"))
        )
    if not channels_to_denoise:
        st.info("Select at least one channel to configure constant rescaling.")
        return

    # Get channel names for display
    channel_names = {}
    for i in range(max(channel_count, max(channels_to_denoise) + 1 if channels_to_denoise else 1)):
        ch_name = get_param(params, f"ch{i}_name", f"Channel {i}")
        channel_names[i] = ch_name

    # Use paths passed from parent (ensures consistency with displayed paths)
    project_root = Path(get_state("project_root", "project"))
    input_dir = paths["input_path"]
    output_dir = paths["output_path"]

    # Get available scenes from input or output directory (check existence)
    from bfs2.preprocessing.intensity_analysis import get_scene_directories

    all_scene_dirs = []
    if input_dir and Path(input_dir).exists():
        all_scene_dirs = get_scene_directories(input_dir)
    elif output_dir and Path(output_dir).exists():
        all_scene_dirs = get_scene_directories(output_dir)

    # Filter to only show scenes that are selected in the file list
    # This avoids showing stale scene folders from previous runs
    dataset_df = get_state("dataset_paths")
    selected_scene_indices = None
    if dataset_df is not None and len(dataset_df) > 0:
        if "selected" in dataset_df.columns and "scene_index" in dataset_df.columns:
            selected_rows = dataset_df[dataset_df["selected"].fillna(False).astype(bool)]
            if len(selected_rows) > 0:
                selected_scene_indices = set(selected_rows["scene_index"].unique().tolist())

    # Filter scene directories to only those matching selected scenes
    if selected_scene_indices is not None and all_scene_dirs:
        import re

        available_scenes = []
        for scene_dir in all_scene_dirs:
            # Extract scene index from folder name (e.g., "filename_S1" -> 1)
            match = re.search(r"_S(\d+)$", scene_dir.name)
            if match:
                scene_idx = int(match.group(1))
                if scene_idx in selected_scene_indices:
                    available_scenes.append(scene_dir)
        # Fall back to all scenes if filtering results in empty list
        if not available_scenes:
            available_scenes = all_scene_dirs
    else:
        available_scenes = all_scene_dirs

    # ---- Analysis Controls ----
    subsection("Intensity Analysis")

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1, 1, 1])
    with ctrl_col1:
        sm.number_input(
            "Timepoints to sample",
            "intensity_sample_count",
            default=5,
            min_value=1,
            max_value=20,
        )
        sample_count = sm.get("intensity_sample_count")
    with ctrl_col2:
        # Scene selector - use scene names directly as options to avoid format_func caching issues
        if available_scenes:
            scene_names = [s.name for s in available_scenes]
            # Use dynamic key based on input path to force re-render when path changes
            path_hash = hash(str(input_dir)) % 100000
            selected_scene_name = st.selectbox(
                "Scene to analyze",
                options=scene_names,
                key=f"intensity_scene_{path_hash}",
                help="Select which scene to analyze for intensity statistics",
            )
            selected_scene_idx = scene_names.index(selected_scene_name) if selected_scene_name in scene_names else 0
        else:
            selected_scene_idx = 0
            st.caption("No scenes found")
    with ctrl_col3:
        st.write("")  # Spacer for alignment

    # Analysis buttons side by side (full paths already shown above via _render_path_display)
    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        input_disabled = not paths["input_exists"] or not available_scenes
        analyze_input_btn = st.button(
            "Analyze Inputs", key="analyze_input_btn", disabled=input_disabled
        ) or pressed_by_assistant("analyze_input_btn", disabled=input_disabled)
    with btn_col2:
        analyze_output_btn = st.button(
            "Analyze Outputs", key="analyze_output_btn", disabled=(not paths["output_exists"])
        ) or pressed_by_assistant("analyze_output_btn", disabled=not paths["output_exists"])

    # Handle input analysis
    # Use available_scenes (already filtered to selected scenes) for consistency with dropdown
    if analyze_input_btn and input_dir:
        from bfs2.preprocessing.intensity_analysis import analyze_all_channels

        if available_scenes and selected_scene_idx < len(available_scenes):
            scene_dir = available_scenes[selected_scene_idx]
            with st.spinner(f"Analyzing input intensities from {scene_dir.name}..."):
                results = analyze_all_channels(scene_dir, channels_to_denoise, sample_count)
                set_state("input_intensity_results", results)
                set_state("input_intensity_scene", scene_dir.name)
        else:
            st.error(f"No scene directories found in {input_dir}")

    # Handle output analysis - read float_stats.json from denoise output
    # Use filtered scene list for consistency
    if analyze_output_btn and output_dir:
        import json

        from bfs2.preprocessing.intensity_analysis import get_scene_directories

        # Get output scene dirs and filter to selected scenes
        output_scene_dirs = get_scene_directories(output_dir)
        if selected_scene_indices is not None and output_scene_dirs:
            import re

            filtered_output_scenes = []
            for scene_dir in output_scene_dirs:
                match = re.search(r"_S(\d+)$", scene_dir.name)
                if match:
                    scene_idx = int(match.group(1))
                    if scene_idx in selected_scene_indices:
                        filtered_output_scenes.append(scene_dir)
            if filtered_output_scenes:
                output_scene_dirs = filtered_output_scenes

        if output_scene_dirs:
            # Use same scene index if valid, otherwise first scene
            scene_idx = selected_scene_idx if selected_scene_idx < len(output_scene_dirs) else 0
            scene_dir = output_scene_dirs[scene_idx]

            # Look for float_stats.json and per-channel files (saved by denoise runner)
            # In parallel mode, each channel saves its own file, so we need to merge them
            float_stats_file = scene_dir / "float_stats.json"
            results = {}

            with st.spinner(f"Loading float statistics from {scene_dir.name}..."):
                # First load main float_stats.json if it exists
                if float_stats_file.exists():
                    try:
                        with open(float_stats_file) as f:
                            float_stats = json.load(f)
                        # Convert string keys to int (JSON stores dict keys as strings)
                        results = {int(k): v for k, v in float_stats.items()}
                    except (OSError, json.JSONDecodeError) as e:
                        st.warning(f"Could not read float_stats.json: {e}")

                # Also check for per-channel files (float_stats_ch0.json, float_stats_ch1.json, etc.)
                # These are saved in parallel mode and may contain more up-to-date data
                for ch in channels_to_denoise:
                    ch_stats_file = scene_dir / f"float_stats_ch{ch}.json"
                    if ch_stats_file.exists():
                        try:
                            with open(ch_stats_file) as f:
                                ch_stats = json.load(f)
                            # Per-channel files have format {ch: {...stats...}}
                            for k, v in ch_stats.items():
                                results[int(k)] = v
                        except (OSError, json.JSONDecodeError):
                            pass  # Skip corrupted files

            if results:
                set_state("output_intensity_results", results)
                set_state("output_intensity_scene", scene_dir.name)
                set_state("output_is_float_stats", True)  # Flag for UI
            else:
                # Fallback to uint16 analysis if no float stats available
                from bfs2.preprocessing.intensity_analysis import analyze_all_channels

                with st.spinner(f"Analyzing output intensities from {scene_dir.name}..."):
                    results = analyze_all_channels(scene_dir, channels_to_denoise, sample_count)
                    set_state("output_intensity_results", results)
                    set_state("output_intensity_scene", scene_dir.name)
                    set_state("output_is_float_stats", False)
                st.warning("float_stats.json not found - showing uint16 analysis. Re-run denoise to get float stats.")
        else:
            st.error(f"No scene directories found in {output_dir}")

    # Get stored results
    input_results = get_state("input_intensity_results")
    output_results = get_state("output_intensity_results")
    input_scene_name = get_state("input_intensity_scene", "")
    output_scene_name = get_state("output_intensity_scene", "")

    # ---- Display Results Per Channel ----
    if any(
        (input_results and input_results.get(ch)) or (output_results and output_results.get(ch))
        for ch in channels_to_denoise
    ):
        media_size("denoise_hist", "S")
    for ch in channels_to_denoise:
        ch_name = channel_names.get(ch, f"Channel {ch}")
        input_stats = input_results.get(ch) if input_results else None
        output_stats = output_results.get(ch) if output_results else None

        # Only show section if we have results for this channel
        if not input_stats and not output_stats:
            continue

        st.markdown("---")
        subsection(f"{ch_name} (Ch{ch})")

        # Side-by-side layout for input and output
        plot_col1, plot_col2 = st.columns(2)

        # ---- Input Analysis (left column) ----
        with plot_col1:
            input_header = (
                f"**Input (for raw_max)** - {input_scene_name}" if input_scene_name else "**Input (for raw_max)**"
            )
            st.markdown(input_header)
            if input_stats and "error" not in input_stats:
                # Stats table
                if input_stats.get("overall"):
                    overall = input_stats["overall"]
                    st.caption(
                        f"Min: {overall['min']:,} | Max: {overall['max']:,} | "
                        f"P99: {overall['p99_max']:,} | P99.9: {overall['p99.9_max']:,}"
                    )

                # Histogram
                if input_stats.get("histogram") and input_stats["histogram"].get("counts"):
                    try:
                        import matplotlib.pyplot as plt

                        from bfs2.preprocessing.intensity_analysis import create_intensity_histogram_figure

                        current_raw_max = int(get_param(params, f"const_ch{ch}_raw_max", 2000))
                        fig = create_intensity_histogram_figure(
                            input_stats, current_raw_max, f"{ch_name} Input", theme=_figure_theme()
                        )
                        with media_frame(f"denoise_input_ch{ch}", "S", size_key="denoise_hist"):
                            st.pyplot(fig)

                        # Save button for input plot
                        if st.button(
                            "Save", key=f"save_input_plot_ch{ch}", help="Save plot to preprocessed folder"
                        ) or pressed_by_assistant(f"save_input_plot_ch{ch}"):
                            # Recreate figure for saving (since pyplot closes it)
                            save_fig = create_intensity_histogram_figure(
                                input_stats, current_raw_max, f"{ch_name} Input"
                            )
                            plots_dir = project_root / "preprocessed" / "constant_denoise_intensity_plots"
                            plots_dir.mkdir(parents=True, exist_ok=True)
                            scene_prefix = input_scene_name.replace("_", "-") if input_scene_name else "scene"
                            filename = f"{scene_prefix}_ch{ch}_input.png"
                            save_fig.savefig(plots_dir / filename, dpi=150, bbox_inches="tight")
                            plt.close(save_fig)
                            st.success(f"Saved: {filename}")

                        plt.close(fig)
                    except Exception as e:
                        st.warning(f"Could not render histogram: {e}")

                # Recommendation buttons for raw_max
                if input_stats.get("recommendations"):
                    recs = input_stats["recommendations"]
                    st.markdown("**Apply to Raw Max:**")
                    btn_r1, btn_r2, btn_r3, btn_r4 = st.columns(4)
                    with btn_r1:
                        if st.button(
                            f"P99×2\n{recs['raw_max_p99_2x']:,}", key=f"apply_input_p99_ch{ch}"
                        ) or pressed_by_assistant(f"apply_input_p99_ch{ch}"):
                            _apply_param_and_sync(f"const_ch{ch}_raw_max", recs["raw_max_p99_2x"])
                            st.rerun()
                    with btn_r2:
                        if st.button(
                            f"P99.9×2\n{recs['raw_max_p999_2x']:,}", key=f"apply_input_p999_ch{ch}"
                        ) or pressed_by_assistant(f"apply_input_p999_ch{ch}"):
                            _apply_param_and_sync(f"const_ch{ch}_raw_max", recs["raw_max_p999_2x"])
                            st.rerun()
                    with btn_r3:
                        if st.button(
                            f"Max\n{recs['raw_max_max']:,}", key=f"apply_input_max_ch{ch}"
                        ) or pressed_by_assistant(f"apply_input_max_ch{ch}"):
                            _apply_param_and_sync(f"const_ch{ch}_raw_max", recs["raw_max_max"])
                            st.rerun()
                    with btn_r4:
                        if recs.get("raw_max_tile_2x") is not None and (
                            st.button(
                                f"Tile P99\u00d72\n{recs['raw_max_tile_2x']:,}",
                                key=f"apply_input_tile_ch{ch}",
                                help="Brightest tile's P99 with 2x headroom (tile-norm calc)",
                            )
                            or pressed_by_assistant(f"apply_input_tile_ch{ch}")
                        ):
                            _apply_param_and_sync(f"const_ch{ch}_raw_max", recs["raw_max_tile_2x"])
                            st.rerun()
            elif input_stats and "error" in input_stats:
                st.warning(f"Error: {input_stats['error']}")
            else:
                st.info("Click 'Analyze Inputs' to get recommendations")

        # ---- Output Analysis (right column) ----
        with plot_col2:
            is_float_stats = get_state("output_is_float_stats", False)

            if is_float_stats:
                # Delegate to shared float output rescaling renderer
                render_float_output_rescaling(
                    ch=ch,
                    ch_name=ch_name,
                    param_prefix="const_ch",
                    state_prefix="denoise",
                    output_stats=output_stats,
                    output_scene_name=output_scene_name,
                    params=params,
                    project_root=project_root,
                    size_key="denoise_hist",
                )
            elif output_stats and "error" not in output_stats:
                # Legacy uint16 stats path
                output_header = f"**Output Stats** - {output_scene_name}" if output_scene_name else "**Output Stats**"
                st.markdown(output_header)

                if output_stats.get("overall"):
                    overall = output_stats["overall"]
                    st.caption(
                        f"Min: {overall['min']:,} | Max: {overall['max']:,} | "
                        f"P99: {overall['p99_max']:,} | P99.9: {overall['p99.9_max']:,}"
                    )

                if output_stats.get("histogram") and output_stats["histogram"].get("counts"):
                    try:
                        import matplotlib.pyplot as plt

                        current_out_min = float(get_param(params, f"const_ch{ch}_out_min", 0.0))
                        current_out_max = float(get_param(params, f"const_ch{ch}_out_max", 1.0))

                        from bfs2.preprocessing.intensity_analysis import create_output_histogram_figure

                        fig, pixel_stats = create_output_histogram_figure(
                            output_stats, current_out_min, current_out_max, f"{ch_name} Output", theme=_figure_theme()
                        )
                        with media_frame(f"denoise_output_ch{ch}", "S", size_key="denoise_hist"):
                            st.pyplot(fig)

                        if pixel_stats and pixel_stats.get("total", 0) > 0:
                            below_pct = pixel_stats.get("below_min_pct", 0)
                            in_range_pct = pixel_stats.get("in_range_pct", 0)
                            above_pct = pixel_stats.get("above_max_pct", 0)
                            st.caption(
                                f"[LOW] Below out_min (->0): {pixel_stats['below_min']:,} ({below_pct:.1f}%) | "
                                f"[OK] In range (stretched): {pixel_stats['in_range']:,} ({in_range_pct:.1f}%) | "
                                f"[HIGH] Above out_max (->65535): {pixel_stats['above_max']:,} ({above_pct:.1f}%)"
                            )

                        if st.button(
                            "Save", key=f"save_output_plot_ch{ch}", help="Save plot to preprocessed folder"
                        ) or pressed_by_assistant(f"save_output_plot_ch{ch}"):
                            from bfs2.preprocessing.intensity_analysis import create_output_histogram_figure

                            save_fig, _ = create_output_histogram_figure(
                                output_stats, current_out_min, current_out_max, f"{ch_name} Output"
                            )
                            plots_dir = project_root / "preprocessed" / "constant_denoise_intensity_plots"
                            plots_dir.mkdir(parents=True, exist_ok=True)
                            scene_prefix = output_scene_name.replace("_", "-") if output_scene_name else "scene"
                            filename = f"{scene_prefix}_ch{ch}_output.png"
                            save_fig.savefig(plots_dir / filename, dpi=150, bbox_inches="tight")
                            plt.close(save_fig)
                            st.success(f"Saved: {filename}")

                        plt.close(fig)
                    except Exception as e:
                        st.warning(f"Could not render histogram: {e}")

                if output_stats.get("overall"):
                    from bfs2.preprocessing.intensity_analysis import get_histogram_mode

                    overall = output_stats["overall"]
                    mode_val = get_histogram_mode(output_stats)

                    st.markdown("**Apply to Output Range:**")

                    out_btn1, out_btn2 = st.columns(2)
                    with out_btn1:
                        st.caption("Out Min")
                        if mode_val is not None:
                            if st.button(
                                f"Mode: {mode_val:,}", key=f"apply_outmin_mode_ch{ch}"
                            ) or pressed_by_assistant(f"apply_outmin_mode_ch{ch}"):
                                _apply_param_and_sync(f"const_ch{ch}_out_min", mode_val)
                                st.rerun()
                        if st.button(
                            f"Min: {overall['min']:,}", key=f"apply_outmin_min_ch{ch}"
                        ) or pressed_by_assistant(f"apply_outmin_min_ch{ch}"):
                            _apply_param_and_sync(f"const_ch{ch}_out_min", overall["min"])
                            st.rerun()
                        if st.button("0", key=f"apply_outmin_0_ch{ch}") or pressed_by_assistant(
                            f"apply_outmin_0_ch{ch}"
                        ):
                            _apply_param_and_sync(f"const_ch{ch}_out_min", 0)
                            st.rerun()

                    with out_btn2:
                        st.caption("Out Max")
                        if st.button(
                            f"Max: {overall['max']:,}", key=f"apply_outmax_max_ch{ch}"
                        ) or pressed_by_assistant(f"apply_outmax_max_ch{ch}"):
                            _apply_param_and_sync(f"const_ch{ch}_out_max", overall["max"])
                            st.rerun()
                        if st.button(
                            f"P99.9: {overall['p99.9_max']:,}", key=f"apply_outmax_p999_ch{ch}"
                        ) or pressed_by_assistant(f"apply_outmax_p999_ch{ch}"):
                            _apply_param_and_sync(f"const_ch{ch}_out_max", overall["p99.9_max"])
                            st.rerun()
            elif output_stats and "error" in output_stats:
                st.warning(f"Error: {output_stats['error']}")
            else:
                st.info("Run denoise, then click 'Analyze Outputs'")

    # ---- Per-Channel Parameter Inputs ----
    st.markdown("---")
    subsection("Per-Channel Rescaling Settings")

    for ch in channels_to_denoise:
        ch_name = channel_names.get(ch, f"Channel {ch}")

        with st.expander(f"{ch_name} (Ch{ch}) Settings", expanded=True):
            col1, col2, col3 = st.columns(3)

            with col1:
                sm.number_input(
                    "Raw Max",
                    f"const_ch{ch}_raw_max",
                    default=2000,
                    min_value=1,
                    max_value=100000,
                    help="Input scaling: image / raw_max → [0, 1]",
                )

            with col2:
                # Allow larger range since denoised floats can exceed 1.0 significantly
                sm.number_input(
                    "Out Min (float)",
                    f"const_ch{ch}_out_min",
                    default=0.0,
                    min_value=0.0,
                    max_value=10000.0,
                    step=0.001,
                    format="%.4f",
                    help="Float threshold: denoised values below this become 0 (use Mode for background)",
                )

            with col3:
                # Allow larger range since denoised floats can exceed 1.0 significantly
                sm.number_input(
                    "Out Max (float)",
                    f"const_ch{ch}_out_max",
                    default=1.0,
                    min_value=0.0,
                    max_value=10000.0,
                    step=0.01,
                    format="%.4f",
                    help="Float threshold: this value maps to 65535. Values above are clipped.",
                )


def render_preprocessing_page():
    """Render the Preprocessing page."""
    page_header("Preprocess", "Black reference, z-attenuation, denoising and label-free prediction.")

    params = get_params()
    _sync_preprocessing_widget_state_from_params(params)

    # Dual nuclei mode banner
    try:
        _primary_nuc = int(get_param(params, "nuclei_channel_index", 0))
        _secondary_nuc = int(get_param(params, "nuclei_channel_index_secondary", -1))
    except (TypeError, ValueError):
        _primary_nuc, _secondary_nuc = 0, -1
    if _secondary_nuc >= 0 and _secondary_nuc != _primary_nuc:
        _merge_method = get_param(params, "nuclei_merge_method", "sum")
        _merge_enabled = str(get_param(params, "nuclei_merge_enabled", False)).strip().lower() in (
            "true",
            "1",
            "yes",
        )
        if _merge_enabled:
            st.info(
                f"**Dual nuclei mode active.** Channels C{_primary_nuc} and C{_secondary_nuc} "
                f"will be processed through every enabled stage (black reference, "
                f"z-attenuation, denoise) and then merged ({_merge_method}) into a "
                f"synthetic nuclei channel for segmentation and tracking. Both channels "
                f"are auto-included in each stage's channel list."
            )
        else:
            st.warning(
                f"Secondary nuclei channel C{_secondary_nuc} is set, but "
                f"`nuclei_merge_enabled` is off. The second channel will be "
                f"preprocessed but not merged. Enable merging in Load Data or set "
                f"`nuclei_merge_enabled=True`."
            )

    # Check if data is loaded
    raw_path = get_param(params, "raw", "")

    # Also check if there's an existing project with data
    project_root = Path(get_state("project_root", "project"))

    # Check for existing preprocessed data even if raw_path is not set
    preprocessed_dir = project_root / "preprocessed"
    has_preprocessed = preprocessed_dir.exists() and any(preprocessed_dir.rglob("*.tif"))

    _data_loaded = bool(raw_path or has_preprocessed)

    if not _data_loaded:
        st.info(
            "No data loaded yet — you can still configure preprocessing settings below. "
            "Load data in the **Load Data** tab before running."
        )

        # Provide button to scan for existing data
        if st.button("Scan Project for Existing Data", key="scan_project_preproc") or pressed_by_assistant(
            "scan_project_preproc"
        ):
            # Show what we're scanning
            st.info(f"Scanning: {project_root}")
            restored = restore_completed_stages_from_disk(project_root)
            if restored:
                st.success(f"Found completed stages: {', '.join(restored)}")
            else:
                st.warning(f"No existing data found in {project_root}")
                # Show what directories exist
                if project_root.exists():
                    subdirs = [d.name for d in project_root.iterdir() if d.is_dir()]
                    if subdirs:
                        st.info(f"Subdirectories found: {', '.join(subdirs)}")
                    else:
                        st.info("No subdirectories found in project root")
                else:
                    st.error(f"Project root does not exist: {project_root}")
            st.rerun()
    elif not raw_path and has_preprocessed:
        # We have preprocessed data but no raw path - that's OK, show existing data info
        st.info("Found existing preprocessed data. You can skip preprocessing or re-run with new settings.")
        add_completed_stage("load_data")
        add_completed_stage("preprocessing")
        # Show what preprocessed folders exist instead of "Not set"
        preproc_folders = [d.name for d in preprocessed_dir.iterdir() if d.is_dir()]
        if preproc_folders:
            st.info(f"Preprocessed data: {', '.join(preproc_folders[:3])}{'...' if len(preproc_folders) > 3 else ''}")
    else:
        st.info(f"Input: {Path(raw_path).name}")

    sm.checkbox(
        "Save Raw TIFFs",
        "save_raw",
        default=False,
        help="Extract and save raw TIFFs before preprocessing",
    )

    with advanced_expander():
        sm.checkbox(
            "Skip if exists",
            "raw_skip_if_exists",
            default=True,
            help="Skip raw extraction if output already exists",
        )
        sm.checkbox(
            "Debug Mode",
            "debug_mode_preproc",
            default=False,
            help="Enable verbose console logging",
        )

    # Create tabs for each preprocessing stage
    # Keyed, so the Claude assistant can open the tab of a button it presses.
    tabs = st.tabs(
        ["Black Reference", "Z-Attenuation", "Denoise", "Label-Free Prediction", "Performance"],
        key="preprocessing_tab",
        on_change="rerun",
    )

    # ==================== BLACK REFERENCE ====================
    with tabs[0]:
        render_black_reference_tab(params)

    # ==================== Z-ATTENUATION ====================
    with tabs[1]:
        render_z_attenuation_tab(params)

    # ==================== DENOISE ====================
    with tabs[2]:
        render_denoise_tab(params)

    # ==================== LABEL-FREE PREDICTION ====================
    with tabs[3]:
        render_label_free_tab(params)

    # ==================== PERFORMANCE ====================
    with tabs[4]:
        render_performance_tab(params)

    # ==================== RUN BUTTON ====================
    st.divider()
    render_run_section(params)

    # Update signature AFTER all widgets have rendered and updated params,
    # so the next rerun sees a matching signature and skips the full resync.
    # Without this, every widget change causes a signature mismatch on the
    # next rerun, triggering _sync_preprocessing_widget_state_from_params to
    # overwrite all widget states from params — which can reset checkboxes.
    st.session_state["_preprocessing_widget_sync_signature"] = _preprocessing_params_signature(params)


def render_black_reference_tab(params: dict):
    """Render Black Reference correction settings."""
    section("Black Reference Correction")

    col1, col2 = st.columns([2, 1])
    with col1:
        sm.checkbox(
            "Enable Black Reference Correction",
            "blackref_enabled",
            default=False,
            help="Subtract camera dark current / black level",
        )

    with col2:
        sm.checkbox(
            "Skip if exists",
            "blackref_skip_if_exists",
            default=True,
            help="Skip if output already exists",
        )

    if not sm.get("blackref_enabled"):
        return

    # Display input/output paths
    project_root = Path(get_state("project_root", "project"))
    _render_path_display(project_root, params, "black_reference")

    sm.radio(
        "Correction Mode",
        "blackref_mode",
        options=list(BLACKREF_MODE_DISPLAY.keys()),
        default="offset",
        format_func=lambda x: BLACKREF_MODE_DISPLAY.get(x, x),
        horizontal=True,
        help="Offset: subtract fixed value. Image: subtract reference image.",
    )

    # Channel selection for black reference correction
    channel_count = int(get_param(params, "channel_count", 0))
    if channel_count > 0:
        st.markdown("**Channels to Correct:**")
        st.caption("Select channels to apply black reference correction")
        selected_channels = []
        # Get current selection
        current_br_channels = get_param(params, "blackref_channels", "all")
        br_select_all = current_br_channels.lower() == "all"
        current_br_indices = []
        if not br_select_all and current_br_channels:
            try:
                current_br_indices = [int(x.strip()) for x in current_br_channels.split(",") if x.strip()]
            except ValueError:
                current_br_indices = list(range(channel_count))  # Default to all

        # Use dynamic key based on project root to force re-render when project changes
        proj_hash = hash(str(project_root)) % 100000

        # Initialize checkbox state from CSV only on first render
        for i in range(channel_count):
            checkbox_key = f"blackref_ch_{proj_hash}_{i}"
            if checkbox_key not in st.session_state:
                st.session_state[checkbox_key] = br_select_all or i in current_br_indices

        cols = st.columns(min(channel_count, 4))
        for i in range(channel_count):
            ch_name = get_param(params, f"ch{i}_name", f"Channel {i}")
            with cols[i % len(cols)]:
                if st.checkbox(ch_name, key=f"blackref_ch_{proj_hash}_{i}"):
                    selected_channels.append(str(i))

        # Update param
        if len(selected_channels) == channel_count:
            new_channels = "all"
        else:
            new_channels = ",".join(selected_channels) if selected_channels else "all"
        if new_channels != current_br_channels:
            set_param("blackref_channels", new_channels)
    else:
        st.info("Load data first to see channel names for selection")

    if sm.get("blackref_mode") == "offset":
        sm.number_input(
            "Pixel Offset Value",
            "blackref_pixel_offset",
            default=100,
            min_value=0,
            max_value=10000,
            help="Fixed value to subtract from all pixels",
        )
    else:
        # BR path is now set per-file in Load Data page (br_path column in dataset_df)
        st.info("Set Black Reference path in Load Data page")

        sm.checkbox(
            "Save BR Projections (QC)",
            "blackref_save_projections",
            default=False,
            help="Save median-projected BR images for quality control",
        )


def render_z_attenuation_tab(params: dict):
    """Render Z-Attenuation & Photobleaching settings."""
    section("Z-Attenuation & Photobleaching Correction")

    col1, col2 = st.columns([2, 1])
    with col1:
        sm.checkbox(
            "Enable Z-Attenuation Correction",
            "zatt_enabled",
            default=False,
            help="Correct for intensity decay with depth and over time",
        )

    with col2:
        sm.checkbox(
            "Skip if exists",
            "zatt_skip_if_exists",
            default=True,
        )

        sm.checkbox(
            "Regenerate plots only",
            "zatt_regenerate_plots_only",
            default=False,
            help="Skip all processing and regenerate PDF from saved diagnostic data. "
            "Requires a prior run with plots enabled. Nearly instant.",
        )

    if not sm.get("zatt_enabled"):
        return

    # Display input/output paths
    project_root = Path(get_state("project_root", "project"))
    _render_path_display(project_root, params, "z_attenuation")

    # Input source selection for z-attenuation
    # Use centralized input options from folder_naming
    st.markdown("**Input Source:**")
    zatt_input_options = get_step_input_options("z_attenuation")
    current_zatt_input = get_param(params, "zatt_input_source", "auto")
    if current_zatt_input not in zatt_input_options:
        current_zatt_input = "auto"

    sm.selectbox(
        "Input Source",
        "zatt_input_source",
        options=zatt_input_options,
        default="auto",
        format_func=get_input_source_display_name,
        help="Auto: uses output from previous stage. Select a specific folder to override.",
    )

    # Channel selection - allow user to exclude brightfield from z-attenuation
    channel_count = int(get_param(params, "channel_count", 0))
    if channel_count > 0:
        st.markdown("**Channels to Correct:**")
        st.caption("Exclude brightfield channels that don't need z-attenuation correction")
        selected_channels = []
        # Get current selection
        current_zatt_channels = get_param(params, "zatt_channels", "all")
        zatt_select_all = current_zatt_channels.lower() == "all"
        current_zatt_indices = []
        if not zatt_select_all and current_zatt_channels:
            try:
                current_zatt_indices = [int(x.strip()) for x in current_zatt_channels.split(",") if x.strip()]
            except ValueError:
                current_zatt_indices = list(range(channel_count))  # Default to all

        # Use dynamic key based on project root to force re-render when project changes
        proj_hash = hash(str(project_root)) % 100000

        # Initialize checkbox state from CSV only on first render
        for i in range(channel_count):
            checkbox_key = f"zatt_ch_{proj_hash}_{i}"
            if checkbox_key not in st.session_state:
                st.session_state[checkbox_key] = zatt_select_all or i in current_zatt_indices

        cols = st.columns(min(channel_count, 4))
        for i in range(channel_count):
            ch_name = get_param(params, f"ch{i}_name", f"Channel {i}")
            with cols[i % len(cols)]:
                if st.checkbox(ch_name, key=f"zatt_ch_{proj_hash}_{i}"):
                    selected_channels.append(str(i))

        # Update param
        if len(selected_channels) == channel_count:
            new_channels = "all"
        else:
            new_channels = ",".join(selected_channels) if selected_channels else "all"
        if new_channels != current_zatt_channels:
            set_param("zatt_channels", new_channels)
    else:
        st.info("Load data first to see channel names for selection")

    # Dataset modality — gates lattice-lightsheet oblique-axis correction
    sm.selectbox(
        "Dataset Modality",
        "dataset_modality",
        options=["auto", "epifluorescence", "lattice_lightsheet"],
        default="auto",
        help=(
            "auto (default): detects lattice lightsheet from voxel isotropy — a deskewed "
            "LLS volume is near-isotropic (voxel_z/voxel_xy <= 1.5) where a confocal/epi "
            "stack is ~3x anisotropic. Warns in the log rather than falling back silently "
            "when the voxel sizes are unset. "
            "epifluorescence: standard z-axis attenuation correction. "
            "lattice_lightsheet: auto-estimates the oblique illumination beam axis "
            "from bright-nuclei centroids and fits/applies the gain along that tilted "
            "axis instead of the z-axis. Use only for deskewed LLS data."
        ),
    )

    # Z Model settings
    subsection("Z-Axis Correction")
    zcol1, zcol2 = st.columns(2)

    with zcol1:
        sm.selectbox(
            "Z Model",
            "zatt_z_model",
            options=["exp", "ma", "none"],
            default="exp",
            help="exp: exponential decay, ma: moving average, none: skip",
        )

        sm.selectbox(
            "Z Fit Auto",
            "zatt_z_fit_auto",
            options=["max_hi", "max_stat", "none"],
            default="max_hi",
            help="Automatic Z fit detection method",
        )

    with zcol2:
        # Handle legacy "True"/"False" values from old configs
        z_boost_options = ["none", "max_hi", "max_stat", "fit_start"]
        current_z_boost = get_param(params, "zatt_z_boost_min_auto", "fit_start")
        # Convert legacy boolean strings to new format
        if str(current_z_boost).lower() in ("true", "1", "yes"):
            current_z_boost = "fit_start"
            set_param("zatt_z_boost_min_auto", current_z_boost)
        elif str(current_z_boost).lower() in ("false", "0", "no"):
            current_z_boost = "none"
            set_param("zatt_z_boost_min_auto", current_z_boost)

        sm.selectbox(
            "Z Boost Min Auto",
            "zatt_z_boost_min_auto",
            options=z_boost_options,
            default="fit_start",
            help="Auto-detect boost start: fit_start (recommended), max_hi, max_stat, none",
        )

        sm.number_input(
            "Target Percentile",
            "zatt_target_percentile",
            default=60.0,
            min_value=1.0,
            max_value=99.0,
            step=1.0,
            help="Target percentile for normalization",
        )

    # Time Model settings
    with st.expander("Time-Axis Correction (Photobleaching)"):
        tcol1, tcol2 = st.columns(2)
        with tcol1:
            sm.selectbox(
                "Time Model",
                "zatt_time_model",
                options=["auto", "exp", "ma", "none"],
                default="auto",
                help="auto: detect best, exp: exponential, ma: moving average",
            )

            sm.number_input(
                "Time Window",
                "zatt_time_window",
                default=5,
                min_value=3,
                max_value=21,
            )

            sm.selectbox(
                "Time Fit Window",
                "zatt_time_fit_auto",
                options=["max", "none"],
                default="max",
                help=(
                    "max: fit the exp on the decay tail starting at the smoothed peak — "
                    "use when the run starts flat / ramps up before decaying. "
                    "none: fit the full series (legacy behaviour)."
                ),
            )

        with tcol2:
            sm.number_input(
                "Max Gain",
                "zatt_max_gain",
                default=10.0,
                min_value=1.0,
                max_value=50.0,
                step=0.5,
            )

    # Debris masking — the knob that keeps beads / apoptotic bodies out of the fit.
    # These params existed but were CSV-only, so a dataset whose bright debris is
    # larger than the default could not be corrected from the app at all.
    with st.expander("Debris Masking (beads, apoptotic bodies, mitotic figures)"):
        st.caption(
            "Bright compact objects inflate a slice's p99.5 and tilt the z-attenuation "
            "exp fit. They are excluded from the fit signal by area."
        )
        dbg_col1, dbg_col2 = st.columns(2)
        with dbg_col1:
            sm.checkbox(
                "Enable Debris Mask",
                "zatt_debris_mask",
                default=True,
                help=(
                    "Mask compact bright objects from the per-slice signal the exp fit is "
                    "built on. Nuclei-specific — membrane channels have no such outliers."
                ),
            )
            sm.number_input(
                "Debris-mask max object area (um^2)",
                "zatt_debris_area_max_um2",
                default=20.0,
                min_value=0.0,
                max_value=500.0,
                step=1.0,
                help=(
                    "Magnification-adaptive: converted to pixels via Voxel XY, so the same "
                    "setting works across objectives. Bright components at or below this "
                    "area are debris and are excluded; larger ones are interphase nuclei "
                    "and are kept. Raise it if calibration beads or bead clusters are still "
                    "biasing the fit. Matches the denoise self-calibration knob. 20 um^2 is "
                    "951 px at 0.145 um voxels; the legacy pixel default of 60 px was only "
                    "1.26 um^2 there — far too small to catch beads."
                ),
            )
        with dbg_col2:
            sm.number_input(
                "Debris bright-threshold k",
                "zatt_debris_bright_k",
                default=2.0,
                min_value=0.5,
                max_value=10.0,
                step=0.1,
                help=(
                    "Bright-pixel threshold = bg + k*(p90 - bg). Lower to catch dimmer "
                    "debris (risks masking interphase nuclei); raise to catch only the "
                    "brightest."
                ),
            )
            sm.checkbox(
                "Clamp fit end to masked signal",
                "zatt_debris_clamp_fit_end",
                default=True,
                help=(
                    "Stop the fit at the deepest slice that still has non-debris signal. "
                    "A trusted crop extent or a manual nuclei range otherwise bypasses the "
                    "object-extent detector, and if the crop's object counter counted beads "
                    "the fit extrapolates a large gain onto bead-and-noise planes. It cuts "
                    "only where the debris-masked signal falls below zatt_debris_clamp_frac "
                    "of its peak, so on a strongly attenuated stack it can also trim the "
                    "dimmest deep nuclei; untick to keep the full trusted extent."
                ),
            )

    # Advanced Z-Attenuation Settings
    with st.expander("Advanced Settings"):
        adv_col1, adv_col2 = st.columns(2)
        with adv_col1:
            sm.checkbox(
                "Apply Gain Correction",
                "zatt_apply_gain",
                default=True,
            )

            sm.checkbox(
                "Boost Only Z",
                "zatt_boost_only_z",
                default=True,
                help="Only boost (never attenuate) along Z",
            )

            sm.selectbox(
                "Boost Only Time",
                "zatt_boost_only_t",
                options=["auto", "True", "False"],
                default="auto",
                help=(
                    "auto: True for falling stats (photobleach), False for rising/mixed "
                    "(so a non-bleaching dataset still gets attenuation correction). "
                    "True: only boost (legacy). False: allow attenuation too."
                ),
            )

        with adv_col2:
            sm.number_input(
                "Z Chunk Size",
                "zatt_z_chunk",
                default=32,
                min_value=8,
                max_value=128,
                help="Z chunking for memory efficiency",
            )

            sm.number_input(
                "XY Stride",
                "zatt_xy_stride",
                default=16,
                min_value=1,
                max_value=32,
                help="XY subsampling for prepass",
            )

            sm.checkbox(
                "Fast Prepass",
                "zatt_prepass_fast",
                default=True,
                help="Use spatial subsampling in prepass",
            )

    # Nuclei z-range + LLS oblique-axis controls
    with st.expander("Nuclei Z-Range / Lattice Oblique Axis"):
        nr_col1, nr_col2 = st.columns(2)
        with nr_col1:
            sm.checkbox(
                "Auto-detect Nuclei Z-Range",
                "zatt_nuclei_zrange_auto",
                default=True,
                help=(
                    "Restrict the z exp fit to the contiguous bright-signal range "
                    "(detected from per-z 99.5th percentile). Prevents dim background "
                    "slabs above/below the nuclei from dragging the slope to zero — "
                    "fixes the 'flat top' fit on LLS-like data."
                ),
            )
            sm.number_input(
                "Nuclei Hi Fraction",
                "zatt_nuclei_hi_frac",
                default=0.5,
                min_value=0.05,
                max_value=0.95,
                step=0.05,
                help="Threshold = hi_min + hi_frac × (hi_max - hi_min)",
            )
        with nr_col2:
            sm.text_input(
                "Manual z_lo (blank = auto)",
                "zatt_nuclei_z_lo",
                default="",
                help="Override auto detection. Leave blank for auto.",
            )
            sm.text_input(
                "Manual z_hi (blank = auto)",
                "zatt_nuclei_z_hi",
                default="",
                help="Override auto detection. Leave blank for auto.",
            )

        st.markdown("---")
        st.markdown(
            "**Lattice Lightsheet** — only used when `Dataset Modality = lattice_lightsheet` above. "
            "The oblique beam axis is auto-estimated from bright-nuclei centroids; the angle and slopes "
            "are written to the QC PDF with the XZ/YZ MIPs of the first volume for visual validation."
        )
        sm.number_input(
            "Along-Beam Bins",
            "zatt_lattice_n_t_bins",
            default=64,
            min_value=16,
            max_value=256,
            help="Number of bins along the oblique axis for the intensity profile.",
        )

    # Diagnostics
    with st.expander("Diagnostics & Output"):
        dcol1, dcol2 = st.columns(2)
        with dcol1:
            sm.checkbox(
                "Save Diagnostic Plots",
                "zatt_save_plots",
                default=True,
            )

            sm.checkbox(
                "Save Z Fit Data",
                "zatt_save_z_fits",
                default=True,
            )

        with dcol2:
            sm.checkbox(
                "Save Time Fit Data",
                "zatt_save_fits",
                default=True,
            )

            sm.checkbox(
                "Use GPU",
                "zatt_use_gpu",
                default=True,
            )


#: Bead transform models the alignment stage can fit and apply. ``affine`` (the default) corrects
#: rotation/scale/shear and is rebased per scene by that scene's crop origin when applied to cropped
#: stacks; ``translation`` is rigid only and crop-invariant.
ALIGN_TRANSFORM_KINDS = ("affine", "translation")


def dataset_channel_names(params: dict) -> list[str]:
    """Channel names for this dataset, in acquisition order, from the ``ch{i}_name`` params.

    Those params are written verbatim from the image metadata (``meta["channels"]``), so this is
    whatever the microscope reports — no naming convention is assumed anywhere downstream.
    Mirrors ``_channel_name_to_index_map`` in the preprocessing orchestrator.
    """
    indexed: list[tuple[int, str]] = []
    for key, val in params.items():
        m = re.fullmatch(r"ch(\d+)_name", str(key))
        if m and str(val).strip():
            indexed.append((int(m.group(1)), str(val).strip()))
    indexed.sort()
    return [name for _, name in indexed]


def _resolve_bead_path(project_root: Path, params: dict) -> str:
    """Resolve the bead calibration image path for the current project (fail loud).

    Prefers the ``bead_path`` filelist param, else reads the per-barcode
    ``<barcode>.beads_source.json`` sidecar under ``project_root`` (mirroring
    ``scripts/align_channels._beads_path``). Raises ``ValueError`` if neither resolves.
    """
    bead_path = str(get_param(params, "bead_path", "") or "").strip()
    if bead_path:
        return bead_path

    import json
    import sys

    src = project_root / f"{project_root.name}.beads_source.json"
    if not src.exists():
        for cand in (
            project_root / "beads_source.json",
            project_root.parent / f"{project_root.name}.beads_source.json",
        ):
            if cand.exists():
                src = cand
                break
    if not src.exists():
        raise ValueError(
            f"No bead stack path found: set the 'bead_path' filelist column or add "
            f"{project_root.name}.beads_source.json under {project_root}."
        )
    data = json.loads(src.read_text())
    for key in ("windows" if sys.platform.startswith("win") else "linux", "linux", "windows", "s3", "vast_path_raw"):
        if data.get(key):
            return str(data[key])
    raise ValueError(f"Bead source sidecar {src} has no usable path key (windows/linux/s3/vast_path_raw).")


def run_generate_alignment(project_root: Path, params: dict) -> dict:
    """Resolve inputs from ``params`` and generate ``configs/channel_alignment.json`` (pure, no Streamlit).

    Resolves the bead stack path (``bead_path`` param or ``<barcode>.beads_source.json``), the moving
    channel names from the ``ch{i}_name`` params (written verbatim from the image metadata, so no
    naming convention is assumed), splits them into reference-camera vs moving via
    :func:`resolve_alignment_channels` (honouring ``align_ref_channel`` /
    ``align_ref_camera_channels``), reads the transform kind and the voxel spacing from the
    canonical ``voxel_z_um``/``voxel_xy_um`` params, then calls :func:`generate_channel_alignment`.
    Fails loud (``ValueError``) when the bead path or the channel partition can't be resolved;
    returns the ``generate_channel_alignment`` summary dict.
    """
    project_root = Path(project_root)
    bead_path = _resolve_bead_path(project_root, params)

    channel_names = dataset_channel_names(params)
    ref_channel, ref_camera, moving_channels = resolve_alignment_channels(
        channel_names,
        ref_channel=str(get_param(params, "align_ref_channel", "") or ""),
        ref_camera_channels=str(get_param(params, "align_ref_camera_channels", "") or ""),
    )

    transform_kind = str(get_param(params, "align_transform_kind", "affine")).strip().lower()
    if transform_kind not in ALIGN_TRANSFORM_KINDS:
        raise ValueError(f"align_transform_kind must be one of {list(ALIGN_TRANSFORM_KINDS)}, got {transform_kind!r}.")
    voxel_z = float(get_param(params, "voxel_z_um", 1.0))
    voxel_xy = float(get_param(params, "voxel_xy_um", 1.0))
    out_json_path = project_root / "configs" / "channel_alignment.json"

    return generate_channel_alignment(
        bead_path,
        out_json_path,
        moving_channels=moving_channels,
        channel_names=channel_names,
        transform_kind=transform_kind,
        voxel_um=(voxel_z, voxel_xy, voxel_xy),
        ref_channel=ref_channel,
        ref_camera_channels=ref_camera,
    )


def profile_session_updates(result: dict, project_root: Path) -> dict[str, str]:
    """The CSV rows a finished profile wrote for this project, to mirror into the session params.

    The worker writes every plate's processing CSV; without this the page's params dict keeps the
    old ``const_ch`` values and the next GUI save would write them back over the matched ones.
    """
    import json

    from bfs2.preprocessing.denoise_profile import plate_csv_updates

    if not result.get("success") or not result.get("json_path"):
        return {}
    report = {**json.loads(Path(result["json_path"]).read_text(encoding="utf-8")), "json_path": result["json_path"]}
    key = str(Path(project_root).resolve())
    return plate_csv_updates(report, key) if key in report.get("plates", {}) else {}


def _render_denoise_profile_summary(job: JobState) -> None:
    r = job.result
    if job.status != "completed" or not r.get("success"):
        st.error(f"Denoise profile failed: {r.get('error_message') or r.get('error')}")
        return
    st.success(f"Profiled {len({row['plate'] for row in r['plates']})} plate(s); report: {r['json_path']}")
    for warning in r.get("warnings", []):
        st.warning(warning)
    st.dataframe(r["plates"], use_container_width=True, hide_index=True)


def render_denoise_profile_ui(project_root: Path) -> None:
    """Cross-project normalisation: profile plates and write each one's matched const_ch recast."""
    with st.expander("Cross-project normalisation (profile plates)"):
        st.caption(
            "Denoise a sample of each plate, measure its background and a bright-foreground anchor, and "
            "write constants into every plate's processing CSV that map both onto the reference plate's. "
            "Run denoising in Constant mode (or Dynamic with the constant baseline) to use them."
        )
        pcol1, pcol2 = st.columns(2)
        with pcol1:
            sm.selectbox(
                "Scope",
                "denoise_profile_scope",
                options=["filelist", "scenes", "projects"],
                default="filelist",
                help="filelist: every scene row; scenes: the listed scenes; projects: one plate per project root",
            )
            if sm.get("denoise_profile_scope") == "scenes":
                sm.text_input("Scenes (e.g. 0-3,7)", "denoise_profile_scenes", default="")
            if sm.get("denoise_profile_scope") == "projects":
                sm.text_input("Project roots (separated by ;)", "denoise_profile_project_roots", default="")
            sm.text_input(
                "Timepoints",
                "denoise_profile_timepoints",
                default="first",
                help="first, or N to spread N timepoints across the time-lapse",
            )
        with pcol2:
            sm.text_input(
                "Reference plate",
                "denoise_profile_reference",
                default="",
                help="A project root, 'median' for the median of plates, or empty for the first plate",
            )
            sm.selectbox("Anchor", "denoise_profile_anchor", options=["percentile", "control"], default="percentile")
            if sm.get("denoise_profile_anchor") == "control":
                sm.text_input("Control scenes", "denoise_profile_control_scenes", default="")
            sm.number_input(
                "Anchor percentile of foreground",
                "denoise_profile_anchor_pct",
                default=99.0,
                min_value=50.0,
                max_value=100.0,
            )

        clicked = st.button("Profile now", key="denoise_profile_run") or pressed_by_assistant("denoise_profile_run")

    # Outside the expander: the job panel draws its own expander, and Streamlit refuses nesting.
    if clicked:
        from bfs2.api import run_denoise_profile
        from bfs2.preprocessing.denoise_profile import profile_request_from_params

        request = profile_request_from_params(project_root, get_params())

        def _profile_worker(job: JobState) -> dict:
            """On the background thread: no Streamlit calls in here."""
            job.update(current="Profiling plates...")
            return run_denoise_profile(request).to_dict()

        def _on_complete(job: JobState) -> None:
            updates = profile_session_updates(job.result, project_root)
            if updates:
                batch_update_params(updates, save=True)

        start_or_attach(
            "denoise_profile",
            project_root,
            _profile_worker,
            on_complete=_on_complete,
            render_summary=_render_denoise_profile_summary,
            label="denoise profile",
        )
    else:
        render_job_panel("denoise_profile", project_root, label="denoise profile", stoppable=False)


def render_denoise_tab(params: dict):
    """Render Cellpose 3 Denoising settings."""
    section("Cellpose 3 Denoising")

    col1, col2 = st.columns([2, 1])
    with col1:
        sm.checkbox(
            "Enable Denoising",
            "denoise_enabled",
            default=False,
            help="Use Cellpose 3 neural network denoising",
        )

    with col2:
        sm.checkbox(
            "Skip if exists",
            "denoise_skip_if_exists",
            default=True,
        )

    sm.checkbox(
        "Apply bead channel alignment after denoise",
        "align_enabled",
        default=False,
        help=(
            "Warp every channel on the non-reference camera onto the reference camera's frame, "
            "using the per-barcode transforms in configs/channel_alignment.json (post-denoise "
            "stage). Reference-camera channels are never warped."
        ),
    )

    if sm.get("align_enabled"):
        channel_names = dataset_channel_names(params)
        sm.selectbox(
            "Transform model",
            "align_transform_kind",
            options=list(ALIGN_TRANSFORM_KINDS),
            default="affine",
            help=(
                "affine (default): full 3D transform, also correcting rotation/scale/shear. On "
                "per-scene cropped stacks its matrix is rebased by each scene's crop origin. "
                "translation: rigid camera offset only."
            ),
        )
        sm.multiselect(
            "Reference-camera channels (never warped)",
            "align_ref_camera_channels",
            options=channel_names,
            help=(
                "Channels sharing one camera are already co-registered, so they are never warped. "
                "Leave empty to auto-detect from the channel names."
            ),
        )
        # Restrict the fit reference to the reference-camera channels — a reference on the other
        # camera would be warped onto itself. Empty selection means auto-detect, so offer them all.
        ref_options = sm.get("align_ref_camera_channels") or channel_names
        sm.selectbox(
            "Reference channel (bead fit target)",
            "align_ref_channel",
            # "" is the stored value for auto-detect (matching the param default), shown as "(auto)"
            # so the CSV never carries a UI-only sentinel string.
            options=["", *ref_options],
            default="",
            format_func=lambda v: "(auto)" if not v else str(v),
            help=(
                "The fixed volume every other channel is registered against. Must be a "
                "FLUORESCENCE channel on the reference camera — beads are bright point sources "
                "there, whereas in brightfield they are rings the fit would chase."
            ),
        )
        try:
            ref, camera, moving = resolve_alignment_channels(
                channel_names,
                ref_channel=str(sm.get("align_ref_channel") or ""),
                ref_camera_channels=sm.get("align_ref_camera_channels") or "",
            )
        except ValueError as exc:
            st.warning(f"Channel roles unresolved: {exc}")
        else:
            st.caption(f"Reference camera: {camera} (fit against **{ref}**) — will transform: {moving}")

        if st.button(
            "Generate alignment matrix from bead stack",
            key="generate_alignment_btn",
            help=(
                "Register each non-reference-camera channel of the bead calibration stack onto the "
                "reference and write configs/channel_alignment.json for this project."
            ),
        ) or pressed_by_assistant("generate_alignment_btn"):
            project_root = Path(get_state("project_root", "project"))
            with st.spinner("Generating channel alignment from bead stack..."):
                try:
                    summary = run_generate_alignment(project_root, params)
                except Exception as exc:  # noqa: BLE001 - fail loud in the UI
                    st.error(f"Failed to generate alignment matrix: {exc}")
                else:
                    st.success(
                        f"Aligned channels {summary['channels']} "
                        f"(ref {summary['ref_channel']}) -> {summary['out_path']}"
                    )

    if not sm.get("denoise_enabled"):
        # A profile job started before denoising was switched off still shows, so it can be acknowledged.
        render_job_panel(
            "denoise_profile", Path(get_state("project_root", "project")), label="denoise profile", stoppable=False
        )
        return

    # Display input/output paths
    project_root = Path(get_state("project_root", "project"))
    paths = _render_path_display(project_root, params, "denoise")

    # Model and method
    mcol1, mcol2 = st.columns(2)

    with mcol1:
        from bfs2.types.requests import DENOISE_MODELS

        sm.selectbox(
            "Denoise Model",
            "denoise_model",
            options=list(DENOISE_MODELS),
            default="denoise_cyto3",
        )

    with mcol2:
        from bfs2.config.params_io import canonical_denoise_method

        # A label written by an older project or the batch-norm tools would miss every option and
        # fall back to the default, which Run then saves over the project's real method.
        stored_method = st.session_state.get("denoise_method")
        if stored_method is not None and canonical_denoise_method(stored_method) != stored_method:
            st.session_state["denoise_method"] = canonical_denoise_method(stored_method)
        sm.radio(
            "Rescaling Method",
            "denoise_method",
            options=list(DENOISE_METHOD_DISPLAY.keys()),
            default="selfcal",
            format_func=lambda x: DENOISE_METHOD_DISPLAY.get(x, x),
            horizontal=True,
            help=(
                "Self-calibrated (default): each position's recast is computed in one pass and held "
                "constant across its timepoints. Dynamic: auto-adjust per image. Constant: fixed scaling "
                "(set by Optimize contrast)."
            ),
        )

    # Input source selection - use centralized options from folder_naming
    st.markdown("**Input Source:**")
    input_source_options = get_step_input_options("denoise")
    current_input_source = get_param(params, "denoise_input_source", "auto")
    if current_input_source not in input_source_options:
        current_input_source = "auto"

    input_col1, input_col2 = st.columns([1, 2])
    with input_col1:
        sm.selectbox(
            "Input Source",
            "denoise_input_source",
            options=input_source_options,
            default="auto",
            format_func=get_input_source_display_name,
            help="Select the specific folder to use as input for denoising",
        )

    with input_col2:
        if sm.get("denoise_input_source") == "custom":
            sm.text_input(
                "Custom Input Path",
                "denoise_input_path",
                default="",
                help="Path to input directory for denoising",
            )

    # Channel selection
    channel_count = int(get_param(params, "channel_count", 0))
    if channel_count > 0:
        st.markdown("**Channels to Denoise:**")
        selected_channels = []
        # Get current selection
        current_dn_channels = get_param(params, "denoise_channels", "0")
        dn_select_all = current_dn_channels.lower() == "all"
        current_dn_indices = []
        if not dn_select_all and current_dn_channels:
            try:
                current_dn_indices = [int(x.strip()) for x in current_dn_channels.split(",") if x.strip()]
            except ValueError:
                current_dn_indices = [0]  # Default to first channel

        # Use dynamic key based on project root to force re-render when project changes
        proj_hash = hash(str(project_root)) % 100000
        sync_key = f"denoise_channels_synced_{proj_hash}"

        # Initialize or re-sync checkbox state when the saved channel selection changes
        desired_checkbox_state = {i: (dn_select_all or i in current_dn_indices) for i in range(channel_count)}
        if st.session_state.get(sync_key) != current_dn_channels:
            for i in range(channel_count):
                st.session_state[f"denoise_ch_{proj_hash}_{i}"] = desired_checkbox_state[i]
            st.session_state[sync_key] = current_dn_channels

        # Initialize checkbox state from CSV only on first render
        for i in range(channel_count):
            checkbox_key = f"denoise_ch_{proj_hash}_{i}"
            if checkbox_key not in st.session_state:
                st.session_state[checkbox_key] = desired_checkbox_state[i]

        cols = st.columns(min(channel_count, 4))
        for i in range(channel_count):
            ch_name = get_param(params, f"ch{i}_name", f"Channel {i}")
            with cols[i % len(cols)]:
                if st.checkbox(ch_name, key=f"denoise_ch_{proj_hash}_{i}"):
                    selected_channels.append(str(i))

        # Update param
        if len(selected_channels) == channel_count:
            new_channels = "all"
        else:
            new_channels = ",".join(selected_channels) if selected_channels else "0"
        if new_channels != current_dn_channels:
            set_param("denoise_channels", new_channels)
        st.session_state[sync_key] = new_channels
    else:
        selected_channels = []
        st.info("Load data first to see channel names")

    # Show Constant Rescaling parameters when constant method is selected
    if sm.get("denoise_method") == "constant":
        render_constant_rescaling_ui(params, paths, channels_to_denoise=[int(ch) for ch in selected_channels])
    elif sm.get("denoise_method") == "selfcal":
        st.info(
            "**Constant (self-calibrated)** — one denoise pass. The recast (raw_max, out_min, out_max) "
            "is computed from each position's own denoised float and held constant across its timepoints, "
            "so no manual const_ch is needed. out_max excludes compact bright apoptotic/mitotic objects "
            "(interphase-masked) so they don't dim the nuclei. ~2x faster than the two-pass optimize-contrast."
        )
        # These write the SAME processing_parameters.csv keys that headless `bfs batch` reads
        # (bfs2.preprocessing.denoise_parallel), so GUI and headless produce identical recasts.
        with st.expander("Self-Calibrated recast settings"):
            scol1, scol2 = st.columns(2)
            with scol1:
                sm.number_input(
                    "Black point k  (out_min = mode + k × background-noise σ)",
                    "selfcal_black_k",
                    default=3.0,
                    min_value=0.0,
                    max_value=10.0,
                    step=0.5,  # float: allow half-steps like 2.5 / 3.5
                )
                sm.number_input(
                    "out_max headroom  (P99.99 × (1+headroom))",
                    "selfcal_headroom",
                    default=0.20,
                    min_value=0.0,
                    max_value=1.0,
                )
            with scol2:
                sm.number_input(
                    "Debris-mask brightness k  (mask = mode + k×(p90−mode))",
                    "selfcal_bright_k",
                    default=3.0,
                    min_value=0.0,
                    max_value=10.0,
                )
                sm.number_input(
                    "Debris-mask max object area (µm², magnification-adaptive)",
                    "selfcal_area_max_um2",
                    default=20.0,
                    min_value=0.0,
                    max_value=500.0,
                )

    render_denoise_profile_ui(Path(get_state("project_root", "project")))

    # Advanced settings - show different options based on rescaling method
    # Dynamic mode: Normalization, P Low/High, Eval Mode, GPU
    # Constant mode: Eval Mode, GPU only (rescaling is handled in Constant Rescaling section)
    if sm.get("denoise_method") == "dynamic":
        with st.expander("Advanced Denoise Settings (Dynamic Mode)"):
            st.caption("These settings control how each timepoint is normalized before denoising.")
            acol1, acol2 = st.columns(2)

            with acol1:
                norm_options = ["none", "minmax", "percentile"]
                sm.selectbox(
                    "Normalization",
                    "denoise_norm",
                    options=norm_options,
                    default="percentile",
                )

                if sm.get("denoise_norm") == "percentile":
                    sm.number_input(
                        "P Low",
                        "denoise_p_low",
                        default=1.0,
                        min_value=0.0,
                        max_value=50.0,
                    )
                    sm.number_input(
                        "P High",
                        "denoise_p_high",
                        default=99.0,
                        min_value=50.0,
                        max_value=100.0,
                    )

            with acol2:
                eval_options = ["3d", "slice"]
                sm.selectbox(
                    "Evaluation Mode",
                    "denoise_eval_mode",
                    options=eval_options,
                    default="3d",
                    help="3d: full volume (recommended), slice: 2D slice-by-slice",
                )

                sm.checkbox(
                    "Use GPU",
                    "denoise_use_gpu",
                    default=True,
                )

            st.caption(
                "Baseline: start each scene from its self-calibrated (or the saved constant) recast and "
                "follow intensity drift with a bounded, smoothed per-timepoint adjustment. "
                "'none' keeps the per-timepoint normalization above."
            )
            bcol1, bcol2, bcol3 = st.columns(3)
            with bcol1:
                sm.selectbox(
                    "Dynamic baseline",
                    "denoise_dynamic_baseline",
                    options=["none", "selfcal", "constant"],
                    default="none",
                )
            with bcol2:
                sm.number_input(
                    "Max adjustment (±fraction)",
                    "denoise_dynamic_max_adjust",
                    default=0.10,
                    min_value=0.0,
                    max_value=1.0,
                )
            with bcol3:
                sm.number_input(
                    "Smoothing (EMA weight of the new timepoint)",
                    "denoise_dynamic_smoothing",
                    default=0.3,
                    min_value=0.0,
                    max_value=1.0,
                )
    else:
        # Constant mode - only show eval mode and GPU options
        with st.expander("Denoise Execution Settings"):
            acol1, acol2 = st.columns(2)

            with acol1:
                eval_options = ["3d", "slice"]
                sm.selectbox(
                    "Evaluation Mode",
                    "denoise_eval_mode",
                    options=eval_options,
                    default="3d",
                    help="3d: full volume (recommended), slice: 2D slice-by-slice",
                )

            with acol2:
                sm.checkbox(
                    "Use GPU",
                    "denoise_use_gpu",
                    default=True,
                )

    # Denoise performance / dispatch knobs
    with st.expander("Denoise Performance"):
        st.markdown(
            "Tune the denoise save pipeline and GPU inference. Defaults are safe; "
            "flip the perf flags when validating a Blackwell or slow-share setup."
        )
        pcol1, pcol2 = st.columns(2)
        with pcol1:
            sm.selectbox(
                "TIFF Compression",
                "denoise_compression",
                options=["zstd", "zlib", "none"],
                default="zstd",
                help=(
                    "TIFF compression for denoise outputs. 'none' is fastest on slow shares; "
                    "'zlib' is a middle ground; 'zstd' is the default."
                ),
            )
            sm.number_input(
                "Save Queue Depth",
                "denoise_save_queue_depth",
                default=0,
                min_value=0,
                max_value=128,
                step=1,
                help="Pending TIFF write queue depth. 0 = auto (file_workers * 2). Raise on slow shares to keep the GPU fed.",
            )
            sm.number_input(
                "Max In-flight Tasks",
                "denoise_max_inflight",
                default=0,
                min_value=0,
                max_value=128,
                step=1,
                help=(
                    "In-flight denoise tasks = GPU slots + prefetch buffer. Threads beyond the "
                    "GPU slots pre-read/rescale upcoming timepoints so a volume is ready when a "
                    "slot frees (keeps the GPU from idling on imread). 0 = auto (gpu_slots + 4). "
                    "Raise on fast storage + ample RAM to deepen prefetch; each task holds a full "
                    "Z-stack in RAM. Split across GPUs when per-GPU sharding is on."
                ),
            )
            sm.checkbox(
                "Per-GPU Subprocess Sharding",
                "denoise_force_device_sharding",
                default=True,
                help=(
                    "ON: one subprocess per GPU (timepoints sharded by stride). "
                    "OFF: one subprocess with both GPUs loaded and a fair slot queue — "
                    "workaround for the per-GPU-subprocess stall where one GPU stays idle."
                ),
            )
        with pcol2:
            sm.checkbox(
                "Enable cuDNN Benchmark",
                "denoise_cudnn_benchmark",
                default=True,
                help=(
                    "Enable cuDNN autotune. Pays a one-time ~50s warmup on Blackwell first inference; "
                    "each subsequent call is materially faster. Disable on short runs where warmup dominates."
                ),
            )
            sm.checkbox(
                "Use TensorRT (ONNX→.plan)",
                "denoise_use_tensorrt",
                default=True,
                help=(
                    "Build an ONNX→TensorRT engine for the denoise net and cache it as a .plan "
                    "(built once ~2 min, loaded instantly thereafter). Takes priority over "
                    "torch.compile and needs no Triton, so it is the accelerator that works on "
                    "Windows. Requires 'tensorrt' installed in the Cellpose 3 environment."
                ),
            )
            sm.checkbox(
                "Use BFloat16 Inference",
                "denoise_use_bfloat16",
                default=False,
                disabled=bool(sm.get("denoise_use_tensorrt")),
                help=(
                    "Run GPU inference under torch.autocast(bfloat16) — does not cast model weights; "
                    "Cellpose 3's fp32 input path is preserved. ~2x throughput on Blackwell. "
                    "Validate output quality against fp32 baseline before flipping default. "
                    "Ignored when TensorRT is enabled (bf16 + TensorRT crashes the denoise runner)."
                ),
            )
            sm.checkbox(
                "Compile Model (torch.compile)",
                "denoise_compile_model",
                default=False,
                help=(
                    "Wrap the denoise net with torch.compile(mode='max-autotune'). "
                    "Pays ~30-60s warmup per slot, then faster steady-state inference. "
                    "Requires Triton — not available on Windows; prefer TensorRT there."
                ),
            )
            sm.checkbox(
                "GPU Tiling (keep Cellpose tiles on the device)",
                "denoise_gpu_tiler",
                default=False,
                help=(
                    "Cellpose tiles every plane into 224x224 patches and re-averages them in NumPy "
                    "on the CPU. That work holds the GIL, so extra GPU slots barely help (measured "
                    "1.4x from 4 slots on one device). This runs the same tiles, taper mask and "
                    "averaging on the GPU instead. Output matches Cellpose to float32 rounding, but "
                    "it is not bit-identical — do not switch it on partway through a timelapse."
                ),
            )
            sm.text_input(
                "TensorRT Cache Directory (optional)",
                "denoise_trt_cache_dir",
                default="",
                help=(
                    "Override where TensorRT .plan engines are cached. Leave blank to use the "
                    "default ($BFS2_TRT_CACHE_DIR/denoise when that environment variable is set, "
                    "else the Cellpose model dir, <cellpose_models>/<model>_trt), so the "
                    "engine is built once and reused across datasets and runs. The Cellpose "
                    "model dir honors the CELLPOSE_LOCAL_MODELS_PATH environment variable."
                ),
            )

    # CP3 Environment Settings
    with st.expander("Cellpose 3 Environment"):
        st.markdown("Configure how to run Cellpose 3 for denoising.")

        # Environment type selection
        env_type_options = ["conda", "uv", "venv", "direct"]
        sm.selectbox(
            "Environment Type",
            "cp3_env_type",
            options=env_type_options,
            default="venv",
            help="conda: use conda environment, uv: use uv-managed venv, venv: standard venv, direct: explicit Python path",
        )

        env_type = sm.get("cp3_env_type")
        if env_type == "conda":
            sm.text_input(
                "Conda Environment Name",
                "cp3_env_name",
                default="bfs2-cp3",
                help="Name of conda environment with Cellpose 3",
            )

        elif env_type in ["uv", "venv"]:
            # Auto-detect .venv-cp3 while the field is empty
            _current = st.session_state.get("cp3_env_path", "")
            if not _current:
                import logging as _logging

                _log = _logging.getLogger(__name__)
                _pkg_root = Path(__file__).resolve().parents[4]
                _candidates = [
                    _pkg_root / ".venv-cp3",  # pages/->streamlit_app/->ui/->bfs2/->BFS/
                    _pkg_root.parent / ".venv-cp3",  # one level above package root
                    Path.cwd() / ".venv-cp3",  # current working directory
                ]
                _log.info("[CP3 auto-detect] Package root: %s", _pkg_root)
                _log.info("[CP3 auto-detect] CWD: %s", Path.cwd())
                _found = False
                for _candidate in _candidates:
                    _exists = _candidate.is_dir()
                    _log.info("[CP3 auto-detect] Checking %s -> %s", _candidate, "FOUND" if _exists else "not found")
                    if _exists and not _found:
                        st.session_state["cp3_env_path"] = str(_candidate)
                        set_param("cp3_env_path", str(_candidate))
                        _log.info("[CP3 auto-detect] Set cp3_env_path = %s", _candidate)
                        _found = True
                if not _found:
                    _log.warning("[CP3 auto-detect] .venv-cp3 not found in any candidate location")
            sm.text_input(
                f"{'uv' if env_type == 'uv' else 'Venv'} Environment Path",
                "cp3_env_path",
                default="",
                help=f"Path to {env_type} virtual environment directory",
            )

        else:  # direct
            sm.text_input(
                "Python Executable Path",
                "cp3_python",
                default="",
                help="Full path to Python executable with Cellpose 3",
            )


def render_label_free_tab(params: dict):
    """Render Label-Free Prediction settings."""
    section("Label-Free Prediction")
    st.caption("Generate synthetic fluorescence channels from brightfield using CytoDL-trained models.")

    def _on_label_free_enabled_change():
        """Auto-populate virtual channel indices when enabling label-free."""
        new_val = st.session_state["label_free_enabled"]
        set_param("label_free_enabled", str(new_val).lower(), save=True)
        if new_val:
            _lf_nuclei, _lf_cell = label_free_channel_indices(int(get_param(get_params(), "channel_count", 1)))
            if _lf_nuclei > 0:
                set_param("lf_nuclei_channel_index", str(_lf_nuclei), save=True)
                set_param("lf_cell_channel_index", str(_lf_cell), save=True)

    sm.checkbox(
        "Enable Label-Free Prediction",
        "label_free_enabled",
        default=False,
        help="Generate synthetic fluorescence channels (nuclei + cell membrane) from raw brightfield images.",
        on_change=_on_label_free_enabled_change,
    )

    if not sm.get("label_free_enabled"):
        return

    # Model discovery lives in the predictor module, which needs PyTorch: an install without it
    # gets a message here instead of an exception that takes down the whole Preprocessing page.
    try:
        import bfs2.preprocessing.label_free_prediction  # noqa: F401
    except ImportError as exc:
        st.warning(
            f"Label-free prediction is not available in this install ({exc}). It needs PyTorch: "
            "install BFS2 with the `gpu` extra (or use a full installer build) to run it."
        )
        return

    model_dir_raw = get_param(params, "label_free_model_dir", "models/labelfree")
    # Fix stale session state that may reference old "label_free" path (renamed to "labelfree")
    if "label_free" in str(model_dir_raw) and "labelfree" not in str(model_dir_raw):
        model_dir_raw = str(model_dir_raw).replace("label_free", "labelfree")
        set_param("label_free_model_dir", model_dir_raw, save=True)
    model_dir = Path(model_dir_raw)
    # Resolve relative paths — Streamlit CWD may differ from the BFS repo root
    if not model_dir.is_absolute() and not model_dir.exists():
        # Try relative to BFS package directory (where the code lives)
        _bfs_root = Path(__file__).resolve().parents[4]  # pages/ → streamlit_app/ → ui/ → bfs2/ → BFS/
        candidate = _bfs_root / model_dir
        if candidate.exists():
            model_dir = candidate
        else:
            # Try relative to project root
            project_root = Path(get_state("project_root", "project"))
            candidate = project_root / model_dir
            if candidate.exists():
                model_dir = candidate
            else:
                # Try repo root (parent of project dir)
                candidate = project_root.parent / model_dir
                if candidate.exists():
                    model_dir = candidate

    # Check for model variants (e.g., ZSD_20x_air, Nikon_40x_WI)
    _fp = _lf_model_dir_fingerprint(str(model_dir.resolve()))
    variants = _cached_discover_lf_variants(str(model_dir.resolve()), _fp)
    selected_variant = get_param(params, "lf_model_variant", "")

    if variants:

        def _on_lf_variant_change():
            """Store resolved paths when variant changes."""
            new_variant = st.session_state["lf_model_variant"]
            set_param("lf_model_variant", new_variant, save=True)
            _variant_path = model_dir / new_variant
            set_param("lf_model_variant_path", str(_variant_path.resolve()), save=True)
            for _model_name in ("nuclei", "cell"):
                _model_dir = _variant_path / _model_name
                _ckpt_path = ""
                if _model_dir.exists():
                    _ckpts = sorted(_model_dir.glob("*.ckpt"))
                    if _ckpts:
                        _ckpt_path = str(_ckpts[-1].resolve())
                set_param(f"lf_{_model_name}_ckpt_path", _ckpt_path, save=True)

        sm.selectbox(
            "Model Variant",
            "lf_model_variant",
            options=variants,
            default=selected_variant if selected_variant in variants else variants[0],
            help="Select the microscope/objective variant for label-free models.",
            on_change=_on_lf_variant_change,
        )
        selected_variant = sm.get("lf_model_variant")
    else:
        st.caption(
            f"No model variants found in `{model_dir.resolve()}` "
            f"(exists={model_dir.exists()}, looked for subdirs with nuclei/cell model folders)"
        )

    available = _cached_discover_lf_models(str(model_dir.resolve()), selected_variant, _fp)

    if not available:
        st.warning(
            f"No models found in `{model_dir}`. "
            f"Place `config.yaml` + `model.ckpt` in "
            f"`{model_dir}/nuclei/` and `{model_dir}/cell/`."
        )
        return

    st.success(f"Found models: {', '.join(available.keys())}")

    # Let the user choose which compartments to run inference for.
    LF_MODELS_DISPLAY = {"both": "Both (nuclei + cell)", "nuclei": "Nuclei only", "cell": "Cell only"}
    lf_run_options = ["both"] if ("nuclei" in available and "cell" in available) else []
    lf_run_options += [name for name in ("nuclei", "cell") if name in available]
    _lf_run_cur = get_param(params, "lf_models_to_run", "both")
    sm.radio(
        "Run inference for",
        "lf_models_to_run",
        options=lf_run_options,
        default=_lf_run_cur if _lf_run_cur in lf_run_options else lf_run_options[0],
        format_func=lambda x: LF_MODELS_DISPLAY[x],
        horizontal=True,
        help="Choose which synthetic channels to generate. Selecting one skips the other model entirely.",
    )

    # Populate checkpoint paths for provenance tracking
    for _model_name, _lf_config in available.items():
        if _model_name in ("nuclei", "cell") and hasattr(_lf_config, "ckpt_path"):
            _ckpt_str = str(_lf_config.ckpt_path.resolve()) if _lf_config.ckpt_path else ""
            set_param(f"lf_{_model_name}_ckpt_path", _ckpt_str, save=False)

    # Show TRT cache status per model
    for name in available:
        model_subdir = model_dir / name
        trt_metas = list(model_subdir.glob("trt_engines_*/*_meta.json"))
        if trt_metas:
            st.info(f"  {name}: TRT engine cached (fast inference)")
        else:
            st.info(f"  {name}: Will compile TRT on first run (~2-5 min)")

    sm.radio(
        "Inference backend",
        "label_free_backend",
        options=["pytorch", "tensorrt"],
        default="tensorrt",
        format_func=lambda x: "PyTorch" if x == "pytorch" else "TensorRT",
        horizontal=True,
        help="TensorRT compiles an optimized engine on first run (cached for reuse) and uses it only "
        "after it matches PyTorch in a verification pass; otherwise, and without a CUDA GPU, "
        "inference runs on PyTorch.",
    )

    sm.text_input(
        "Model z spacing (µm)",
        "lf_model_voxel_z_um",
        default="",
        help="The z spacing the label-free model was trained at (e.g. 0.5). When it differs from "
        "voxel_z_um, the brightfield stack is resampled along z to this spacing before prediction and "
        "the prediction is resampled back to the stack's own planes. Empty = predict at the stack's "
        "own z spacing.",
    )

    sm.number_input(
        "Temporal context (frames each side)",
        "lf_temporal_context",
        default=0,
        min_value=0,
        max_value=5,
        step=1,
        help="Brightfield frames the model takes on each side of a timepoint: k = 1 predicts from "
        "t-1, t and t+1 of the same scene, the edge frame repeated at the first and last timepoint. "
        "Must equal the checkpoint's (bfs train_labelfree --temporal-context); a mismatch is refused. "
        "0 = the frame alone.",
    )

    sm.radio(
        "Test-time augmentation",
        "lf_tta",
        options=list(LF_TTA_MODES),
        default="none",
        format_func=lambda x: "Off" if x == "none" else "8 in-plane flips and rotations",
        horizontal=True,
        help="Predict under the 8 flips and 90-degree rotations of the Y/X plane (z is never flipped), map each "
        "prediction back and average them. Takes 8x the prediction time. Off = one prediction.",
    )

    # ---- Performance Tuning ----
    with st.expander("Performance Tuning", expanded=False):
        st.caption(
            "Patch size and batch size control GPU memory usage and throughput. "
            "Larger patches = fewer inference calls but more VRAM. "
            "Changing patch size requires deleting cached TRT engines (trt_engines_* folders)."
        )

        perf_col1, perf_col2, perf_col3 = st.columns(3)
        with perf_col1:
            sm.text_input(
                "Patch size (Z,Y,X)",
                "lf_roi_size",
                default="",
                help="e.g., 32,256,256 or 16,512,512. Empty = use model config default. "
                "Larger patches reduce overhead but use more VRAM.",
            )

        with perf_col2:
            sm.number_input(
                "Sliding window batch size",
                "lf_sw_batch_size",
                default=4,
                min_value=1,
                max_value=32,
                help="Number of patches per GPU inference call. Higher = faster (especially TRT) but more VRAM.",
            )

        with perf_col3:
            sm.number_input(
                "Overlap ratio",
                "lf_overlap",
                default=0.25,
                min_value=0.0,
                max_value=0.5,
                step=0.025,
                format="%.3f",
                help="Sliding window overlap (0.0-0.5). Higher = better stitching at patch boundaries, slower.",
            )

    # ---- Rescaling Mode ----
    st.markdown("---")
    LF_RESCALE_DISPLAY = {"dynamic": "Dynamic (percentile)", "constant": "Constant (user-set thresholds)"}
    sm.radio(
        "Rescaling mode",
        "lf_rescale_mode",
        options=list(LF_RESCALE_DISPLAY.keys()),
        default="dynamic",
        format_func=lambda x: LF_RESCALE_DISPLAY[x],
        horizontal=True,
        help="Dynamic: auto percentile clipping (0.1%-99.9%). Constant: you set out_min/out_max per model.",
    )

    if sm.get("lf_rescale_mode") != "constant":
        return

    # ---- Constant Rescaling UI ----
    subsection("Label-Free Constant Rescaling")
    st.caption("Analyze float model output to set out_min/out_max thresholds for each model (nuclei, cell).")

    project_root = Path(get_state("project_root", "project"))

    LF_MODELS = {0: "nuclei", 1: "cell"}

    # Determine raw file path and available scenes from dataset_paths (same as crop step)
    raw_path = get_param(params, "raw", "")
    dataset_df = get_state("dataset_paths")
    scene_options: list[int] = []
    resolved_paths_by_scene: dict[int, str] = {}
    rows_by_scene: dict[int, Mapping] = {}
    if dataset_df is not None and len(dataset_df) > 0:
        if "selected" in dataset_df.columns and "scene_index" in dataset_df.columns:
            selected_rows = dataset_df[dataset_df["selected"].fillna(False).astype(bool)]
            if len(selected_rows) > 0:
                scene_options = sorted(selected_rows["scene_index"].unique().tolist())
                if "path" in selected_rows.columns:
                    import pandas as _pd_guard

                    for _, row in selected_rows.iterrows():
                        path_val = row["path"]
                        # Skip NaN / blank paths so the CSV/raw fallback can
                        # run for these scenes instead of stringifying "nan".
                        if not _pd_guard.notna(path_val):
                            continue
                        path_str = str(path_val).strip()
                        if not path_str:
                            continue
                        try:
                            resolved_paths_by_scene[int(row["scene_index"])] = path_str
                            rows_by_scene[int(row["scene_index"])] = row
                        except (ValueError, TypeError):
                            continue
    if raw_path.lower().endswith(".csv") and not resolved_paths_by_scene:
        try:
            import pandas as _pd

            _csv_df = _pd.read_csv(raw_path)
            if "File Path" in _csv_df.columns:
                _csv_df = _csv_df.rename(columns={"File Path": "path"})
            if "path" in _csv_df.columns and len(_csv_df) > 0:
                raw_path = str(_csv_df["path"].iloc[0])
        except Exception:
            pass
    if not scene_options:
        scene_options = [0]

    # Look for existing stats in LabelFree output (for Load button).
    # Mirror the orchestrator, which writes to LabelFree{crop_suffix}; fall back
    # to the plain folder so older non-crop output still loads.
    from bfs2.preprocessing.crop import get_crop_suffix
    from bfs2.preprocessing.intensity_analysis import get_scene_directories

    _lf_out_suffix = get_crop_suffix(params)
    lf_output_base = project_root / "preprocessed" / f"LabelFree{_lf_out_suffix}"
    if _lf_out_suffix and not lf_output_base.exists():
        _lf_plain = project_root / "preprocessed" / "LabelFree"
        if _lf_plain.exists():
            lf_output_base = _lf_plain
    lf_scene_dirs = get_scene_directories(lf_output_base) if lf_output_base.exists() else []

    ctrl1, ctrl2 = st.columns(2)
    with ctrl1:
        selected_scene = st.selectbox(
            "Scene",
            options=scene_options,
            format_func=lambda s: f"Scene S{s}",
            key="lf_intensity_scene_select",
        )
    with ctrl2:
        has_lf_output = bool(lf_scene_dirs)
        load_btn = st.button(
            "Load Existing Stats",
            key="lf_load_stats_btn",
            disabled=not has_lf_output,
            help="Load lf_float_stats.json from LabelFree output folder",
        ) or pressed_by_assistant("lf_load_stats_btn", disabled=not has_lf_output)
        generate_btn = st.button(
            "Generate Float Stats",
            key="lf_generate_stats_btn",
            disabled=not raw_path,
            help="Load BF from raw file, run LF prediction (1 timepoint) to compute float stats",
        ) or pressed_by_assistant("lf_generate_stats_btn", disabled=not raw_path)

    # Handle load existing stats
    if load_btn and lf_scene_dirs:
        import json

        # Find scene dir matching selected scene
        import re

        target = None
        for sd in lf_scene_dirs:
            m = re.search(r"_S(\d+)$", sd.name)
            if m and int(m.group(1)) == selected_scene:
                target = sd
                break
        if target is None:
            target = lf_scene_dirs[0]

        stats_file = target / "lf_float_stats.json"
        if stats_file.exists():
            try:
                with open(stats_file) as f:
                    lf_stats = json.load(f)
                set_state("lf_float_stats", {int(k): v for k, v in lf_stats.items()})
                set_state("lf_float_stats_scene", f"S{selected_scene}")
                st.success(f"Loaded stats from {stats_file.name}")
            except (OSError, json.JSONDecodeError) as e:
                st.error(f"Could not read {stats_file}: {e}")
        else:
            st.warning(f"No lf_float_stats.json found in {target}. Generate stats first.")

    # Handle generate stats — load BF from raw file (reuses crop's cached reader)
    bf_ch: int | None = None
    if generate_btn and raw_path:
        from bfs2.preprocessing.orchestrator import _require_lf_bf_channel

        try:
            # Defaulting to channel 0 would compute the stats on the wrong channel.
            bf_ch = _require_lf_bf_channel(params)
        except ValueError as e:
            st.error(str(e))
    if generate_btn and raw_path and bf_ch is not None:
        import json

        from bfs2.preprocessing.crop import get_crop_suffix
        from bfs2.preprocessing.intensity_analysis import compute_float_stats
        from bfs2.preprocessing.label_free_prediction import (
            LabelFreePredictor,
            parse_lf_tuning_params,
            select_models_to_run,
        )
        from bfs2.preprocessing.label_free_temporal import read_brightfield_input, temporal_context_paths
        from bfs2.preprocessing.orchestrator import _lf_source_timepoints
        from bfs2.ui.streamlit_app.pages.load_data import get_cached_zstack_for_crop, load_lf_preview_input

        model_dir = Path(get_param(params, "label_free_model_dir", "models/labelfree"))
        if not model_dir.is_absolute() and not model_dir.exists():
            _bfs_root = Path(__file__).resolve().parents[4]
            candidate = _bfs_root / model_dir
            if candidate.exists():
                model_dir = candidate
            else:
                candidate = project_root / model_dir
                if candidate.exists():
                    model_dir = candidate

        variant = get_param(params, "lf_model_variant", "")
        _fp2 = _lf_model_dir_fingerprint(str(model_dir.resolve()))
        lf_available = _cached_discover_lf_models(str(model_dir.resolve()), variant, _fp2)
        # Respect the compartment selection so stats are only computed for models
        # that will actually run (drives the constant-rescaling thresholds).
        lf_selection = get_param(params, "lf_models_to_run", "both")
        lf_available = select_models_to_run(lf_available, lf_selection)

        if not lf_available:
            st.error("No label-free models found")
        elif (lf_params := _float_stats_params(params, rows_by_scene.get(selected_scene))) is not None:
            bf_load_path = resolved_paths_by_scene.get(selected_scene, raw_path)
            first_tp, tp_window = _stats_timepoints(params, rows_by_scene.get(selected_scene))
            raw_stem = Path(bf_load_path).stem
            # Mirror the orchestrator's Raw-folder resolution (Raw{suffix} →
            # Raw_Crop → Raw) and glob for the brightfield TIF, so cropped
            # projects and .ome.tif outputs resolve instead of silently falling
            # back to a network re-read of the source file.
            local_raw_tif = _resolve_local_raw_tif(
                project_root / "preprocessed",
                get_crop_suffix(params),
                raw_stem,
                selected_scene,
                bf_ch,
                first_tp,
            )
            # Patch size, batch, overlap and temporal context must match the preprocessing run: the
            # model normalizes per patch, so stats from a different patch size (or from other
            # input frames) describe a different output distribution than the one being rescaled.
            # lf_params carries the selected row's TIFF-layout z spacing, as the run uses.
            lf_tuning = parse_lf_tuning_params(lf_params)
            with st.spinner(f"Loading BF (C{bf_ch}, T{first_tp}, S{selected_scene}) and running prediction..."):
                bf_vol = None
                if local_raw_tif is not None:
                    try:
                        import tifffile

                        context = (
                            temporal_context_paths(
                                [local_raw_tif],
                                lf_tuning.temporal_context,
                                window=tp_window,
                                source_timepoints=_lf_source_timepoints(bf_load_path, lf_params),
                            )
                            if lf_tuning.temporal_context
                            else {}
                        )
                        bf_vol = read_brightfield_input(local_raw_tif, context, tifffile.imread)
                        st.caption(f"Loaded BF from local Raw: {local_raw_tif.name}")
                    except Exception as _e:
                        st.warning(f"Local Raw read failed ({_e}); falling back to source file")
                        bf_vol = None
                if bf_vol is None:
                    # get_cached_zstack_for_crop indexes timepoints 0-based, but
                    # first_tp is the 1-based tp_range start.
                    bf_vol = load_lf_preview_input(
                        bf_load_path,
                        max(first_tp - 1, 0),
                        bf_ch,
                        selected_scene,
                        lf_tuning.temporal_context,
                        get_cached_zstack_for_crop,
                        window=None if tp_window is None else (tp_window[0] - 1, tp_window[1] - 1),
                    )
                if bf_vol is None:
                    st.error(
                        f"Failed to load brightfield (C{bf_ch}, T{first_tp}, S{selected_scene}) from {bf_load_path}"
                    )
                else:
                    lf_backend = get_param(params, "label_free_backend", "tensorrt")
                    all_stats: dict[int, dict] = {}

                    # Reuse predictor cache (same pattern as _run_lf_prediction_cached in load_data).
                    # Key by selection and tuning so switching nuclei/cell/both or the patch
                    # settings does not reuse a stale predictor.
                    _pred_cache_key = f"_lf_predictors_{model_dir}_{variant}_{lf_backend}_{lf_selection}_{lf_tuning}"
                    predictors = get_state(_pred_cache_key)
                    if predictors is None:
                        import torch

                        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
                        gpu_devices = list(range(n_gpus)) if n_gpus > 0 else []
                        predictors = {}
                        for i, (name, cfg) in enumerate(lf_available.items()):
                            device = f"cuda:{gpu_devices[i % len(gpu_devices)]}" if gpu_devices else "cpu"
                            predictors[name] = LabelFreePredictor(
                                config_path=cfg.config_path,
                                ckpt_path=cfg.ckpt_path,
                                device=device,
                                backend=lf_backend,
                                roi_size_override=lf_tuning.roi_size_override,
                                overlap=lf_tuning.overlap,
                                sw_batch_size=lf_tuning.sw_batch_size,
                                z_resample_factor=lf_tuning.z_resample_factor,
                                temporal_context=lf_tuning.temporal_context,
                                tta=lf_tuning.tta,
                            )
                        set_state(_pred_cache_key, predictors)
                    else:
                        # Drop any cached predictor for a model not in the current selection.
                        predictors = {n: p for n, p in predictors.items() if n in lf_available}

                    from concurrent.futures import ThreadPoolExecutor, as_completed

                    def _predict_and_stats(model_name: str, model_idx: int):
                        predictor = predictors[model_name]
                        float_vol = predictor.predict(bf_vol, return_float=True)
                        stats = compute_float_stats(float_vol)
                        stats["channel"] = model_idx
                        return model_idx, stats

                    models_to_run = [
                        (n, i) for n, i in [("nuclei", 0), ("cell", 1)] if n in lf_available and n in predictors
                    ]
                    with ThreadPoolExecutor(max_workers=len(models_to_run)) as executor:
                        futures = {executor.submit(_predict_and_stats, n, i): n for n, i in models_to_run}
                        for future in as_completed(futures):
                            model_name = futures[future]
                            try:
                                model_idx, stats = future.result()
                                all_stats[model_idx] = stats
                            except Exception as e:
                                st.warning(f"Failed to generate stats for {model_name}: {e}")

                    if all_stats:
                        set_state("lf_float_stats", all_stats)
                        set_state("lf_float_stats_scene", f"S{selected_scene}")

                        # Save to LabelFree output dir if it exists
                        lf_save_dir = lf_output_base
                        for sd in lf_scene_dirs:
                            import re

                            m = re.search(r"_S(\d+)$", sd.name)
                            if m and int(m.group(1)) == selected_scene:
                                lf_save_dir = sd
                                break

                        if lf_save_dir.exists():
                            stats_path = lf_save_dir / "lf_float_stats.json"
                            try:
                                with open(stats_path, "w") as f:
                                    json.dump({str(k): v for k, v in all_stats.items()}, f, indent=2)
                                st.success(f"Saved: {stats_path}")
                            except OSError as e:
                                st.warning(f"Stats generated but could not save to disk: {e}")
                        else:
                            st.success(
                                "Float stats generated (LabelFree output folder not yet created, stats in memory only)"
                            )

    # Display per-model rescaling UI
    lf_stats = get_state("lf_float_stats")
    lf_stats_scene = get_state("lf_float_stats_scene", "")

    if lf_stats:
        media_size("lf_hist", "S")
    for model_idx, model_name in LF_MODELS.items():
        subsection(f"{model_name.title()} Model (ch{model_idx})")
        model_stats = lf_stats.get(model_idx) if lf_stats else None
        model_col, _ = st.columns(2)
        with model_col:
            render_float_output_rescaling(
                ch=model_idx,
                ch_name=f"LF {model_name.title()}",
                param_prefix="lf_ch",
                state_prefix="lf",
                output_stats=model_stats,
                output_scene_name=lf_stats_scene,
                params=params,
                project_root=project_root,
                size_key="lf_hist",
            )


def render_performance_tab(params: dict):
    """Render performance/parallelism settings."""
    section("Performance Settings")

    subsection("Thread Pools")
    st.caption("Configure parallel workers for different operation types.")

    # I/O Workers - for downloads, file reading/writing
    # Optimal for ND2: 4 workers. For fast NVMe (7GB/s), can go higher.
    sm.slider(
        "I/O Workers",
        "io_workers",
        default=4,
        min_value=1,
        max_value=64,
        help="Parallel workers for file I/O. Controls concurrent extraction jobs AND threads per ND2 read. "
        "Memory scales with this value (each job holds a Z-stack in RAM). Start low: 4-8.",
    )

    # CPU Workers - for CPU-bound operations (black ref, z-attenuation)
    # For high-core CPUs (13900K=32 threads, Threadripper=64+), allow up to 64 workers
    sm.slider(
        "CPU Workers",
        "cpu_workers",
        default=8,
        min_value=1,
        max_value=64,
        help="Parallel threads for CPU-bound operations (black reference, z-attenuation). Recommended: 1.5x your thread count.",
    )

    # GPU Workers - for GPU-bound operations (denoising)
    sm.slider(
        "GPU Workers",
        "gpu_workers",
        default=2,
        min_value=1,
        max_value=32,
        help="Thread pool size for denoise subprocess. More threads = better GPU utilization via I/O pipelining.",
    )

    subsection("Multi-GPU Scheduler")
    st.caption("Used by GPU preprocessing stages (z-attenuation and denoise).")

    gpus = _cached_detect_gpus()
    if gpus:
        gpu_labels = [f"GPU {gid}: {name} ({mem // (1024**3)} GB)" for gid, name, mem in gpus]
        gpu_id_by_label = {label: gid for label, (gid, _, _) in zip(gpu_labels, gpus, strict=False)}

        all_gpu_ids_str = ",".join(str(gid) for gid, _, _ in gpus)
        saved_ids_str = str(get_param(params, "gpu_devices", get_param(params, "gpu_device", all_gpu_ids_str)))
        saved_ids = {int(x.strip()) for x in saved_ids_str.split(",") if x.strip().isdigit()}
        default_labels = [lbl for lbl, gid in gpu_id_by_label.items() if gid in saved_ids]
        if not default_labels:
            default_labels = list(gpu_labels)  # Select all GPUs by default

        # Delete key before create to avoid key/default conflict
        _preproc_gpu_sel = default_labels
        if "gpu_devices_select" in st.session_state:
            _ss_val = st.session_state["gpu_devices_select"]
            if isinstance(_ss_val, list):
                _valid = [v for v in _ss_val if v in gpu_labels]
                if _valid:
                    _preproc_gpu_sel = _valid
            try:
                del st.session_state["gpu_devices_select"]
            except Exception:
                pass

        def _on_preproc_gpu_change():
            _sel = st.session_state.get("gpu_devices_select", [])
            _ids = sorted(gpu_id_by_label[lbl] for lbl in _sel) if _sel else [gpus[0][0]]
            _new_str = ",".join(str(i) for i in _ids)
            _saved = str(get_param(get_params(), "gpu_devices", ""))
            if _new_str != _saved:
                set_param("gpu_devices", _new_str, save=True)
            if _ids[0] != int(get_param(get_params(), "gpu_device", 0)):
                set_param("gpu_device", _ids[0], save=True)

        st.multiselect(
            "GPU Devices",
            options=gpu_labels,
            default=_preproc_gpu_sel,
            key="gpu_devices_select",
            on_change=_on_preproc_gpu_change,
            help="Select one or more GPUs for preprocessing (z-attenuation, denoise).",
        )
    else:
        st.info("No GPU detected. GPU preprocessing stages will use CPU.")

    sm.number_input(
        "GPU Slots Per Device",
        "gpu_slots_per_device",
        default=1,
        min_value=1,
        max_value=16,
        help="Maximum in-flight GPU tasks per selected device.",
    )

    sm.checkbox(
        "Auto-Tune GPU Slots",
        "gpu_auto_tune",
        default=True,
        help="Automatically cap slots per device using available VRAM.",
    )

    st.markdown("---")
    subsection("Stage Parallelism")
    st.caption("Control how many files/scenes are processed concurrently at each pipeline stage.")

    # Parallel Scenes - how many scenes processed concurrently per stage
    sm.slider(
        "Parallel Scenes",
        "parallel_scenes",
        default=4,
        min_value=1,
        max_value=16,
        help="Number of scenes to process in parallel at each stage. Higher = more memory usage. Network sources: keep at 2-4. Local NVMe: can go higher (8-16).",
    )


def render_run_section(params: dict):
    """Render the run button and status."""
    enabled_stages = []
    if get_param(params, "blackref_enabled", False):
        enabled_stages.append("Black Reference")
    if get_param(params, "zatt_enabled", False):
        enabled_stages.append("Z-Attenuation")
    if get_param(params, "denoise_enabled", False):
        enabled_stages.append("Denoise")
    if get_param(params, "label_free_enabled", False):
        enabled_stages.append("Label-Free Prediction")

    if enabled_stages:
        # Show the processing chain
        if len(enabled_stages) > 1:
            chain = " -> ".join(enabled_stages)
            st.info(f"Processing chain: Raw -> {chain}")
        else:
            st.info(f"Enabled: {enabled_stages[0]}")

    # Check if we need to select input source (when no raw path but preprocessed exists)
    raw_path = get_param(params, "raw", "")
    project_root = Path(get_state("project_root", "project"))
    preprocessed_dir = project_root / "preprocessed"
    has_preprocessed = preprocessed_dir.exists() and any(preprocessed_dir.rglob("*.tif"))

    # Guard: don't show run controls if there's no data at all
    if not raw_path and not has_preprocessed:
        st.warning("No data available to process. Load data first or scan for existing data above.")
        return

    if not raw_path and preprocessed_dir.exists():
        # Find existing preprocessed folders
        preproc_folders = sorted([d.name for d in preprocessed_dir.iterdir() if d.is_dir()])
        if preproc_folders:
            subsection("Continue from Existing Data")
            st.caption("Select starting point - enabled stages will chain automatically from here")

            input_source = st.selectbox(
                "Select preprocessed folder as input",
                options=preproc_folders,
                key="preproc_input_source_select",
                help="Choose which preprocessed folder to use as starting point. Enabled stages will run in sequence from this input.",
            )
            # Store full path in a separate state key (not the widget key)
            if input_source:
                set_state("preproc_input_path", str(preprocessed_dir / input_source))
                # Show what will happen
                if enabled_stages:
                    chain = " -> ".join(enabled_stages)
                    st.caption(f"Will run: {input_source} -> {chain}")

    # Save and run buttons
    render_job_panel("preprocessing", project_root, label="preprocessing")

    save_clicked, run_clicked, stop_clicked = run_bar(
        "run_preproc_btn",
        run_label="Save & Run Preprocessing",
        save_key="save_params_preproc",
        save_label="Save Parameters",
        stop_key="stop_preproc",
        stop_label="Stop Processing",
        run_disabled=not enabled_stages,
    )
    if not enabled_stages:
        st.warning("No preprocessing stages enabled")

    if save_clicked:
        from ..params import batch_update_params
        from ..widget_collectors import collect_preprocess_widgets

        widget_values = collect_preprocess_widgets()
        batch_update_params(widget_values, save=True, backup=True)
        st.success("Parameters saved to CSV")

    if run_clicked:
        from bfs2.utils.stop_flag import clear_stop

        from ..params import batch_update_params
        from ..widget_collectors import collect_preprocess_widgets

        if active_job("preprocessing", project_root) is not None:
            st.warning("Preprocessing is already running for this project; its progress is shown above.")
        else:
            widget_values = collect_preprocess_widgets()
            batch_update_params(widget_values, save=True, backup=True)
            clear_stop(project_root)  # Clear any stale stop flag
            run_preprocessing_action(params)

    if stop_clicked:
        from bfs2.utils.stop_flag import request_stop

        request_stop(project_root)
        stop_active_job("preprocessing", project_root)
        st.warning("Stop requested - processing will stop after current task completes")


def run_preprocessing_action(params: dict):
    """Run preprocessing with current parameters."""
    from bfs2.api import run_preprocessing

    from ..params import batch_update_params, reload_params_from_csv
    from ..stage_context import apply_force_rerun
    from ..widget_collectors import collect_preprocess_widgets

    # A job started by an earlier script run (one that a reload or a second
    # click tore down) is still the run in progress: attach to it rather than
    # start a second one over the same inputs.
    active = active_job("preprocessing", Path(get_state("project_root", "project")))
    if active is not None:
        st.warning("Preprocessing is already running for this project; attaching to it.")
        attach_to_job(
            active, st.progress(active.progress(), text=active.current or "Running..."), label="preprocessing"
        )
        return

    # Step 1: Collect all widget values from session_state and save to CSV atomically
    widget_values = collect_preprocess_widgets()
    batch_update_params(widget_values, save=True, backup=True)

    # Step 2: Reload params from CSV to get the freshly saved values
    params = reload_params_from_csv()
    # Force Rerun All (Pipeline page) overrides the raw/blackref/zatt/denoise
    # skip-if-exists flags for this run only — the saved ones are untouched.
    params = apply_force_rerun(params)

    raw_path = get_param(params, "raw", "")

    # If no raw path, check for selected preprocessed input source
    if not raw_path:
        input_source = get_state("preproc_input_path", "")
        if input_source and Path(input_source).exists():
            raw_path = input_source
            st.info(f"Using existing preprocessed data as input: {Path(input_source).name}")
        else:
            st.error(
                "No input path specified. Please select an existing preprocessed folder or load raw data in Load Data tab."
            )
            return

    project_root_raw = get_state("project_root")
    if not project_root_raw:
        st.error("Project root is not set. Select a project root in Load Data before running preprocessing.")
        return
    project_root = Path(project_root_raw)

    # Get stage settings from UI
    blackref_enabled = get_param(params, "blackref_enabled", False)
    blackref_mode = get_param(params, "blackref_mode", "offset") if blackref_enabled else "none"
    zatt_enabled = get_param(params, "zatt_enabled", False)
    denoise_enabled = get_param(params, "denoise_enabled", False)
    crop_enabled = get_param(params, "crop_enabled", False)

    # Get denoise input source - this controls which folder denoise reads from
    get_param(params, "denoise_input_source", "auto")

    # Check input_mode - only use CSV file list when in CSV mode
    # This ensures Single Path mode uses the raw path directly with dataset_paths
    input_mode = get_param(params, "input_mode", "Single Path")
    csv_path = None
    use_csv_input = False
    single_path_scenes = None  # Scene list from dataset_paths for Single Path mode

    if input_mode == "CSV File of Paths":
        # In CSV mode, use file_list CSV with per-scene rows
        csv_path = get_param(params, "file_list_csv", "") or get_state("csv_filepath")
        if csv_path:
            # Flush the live checkbox selection to the file-list CSV before the
            # orchestrator reads it. Preprocessing delegates scene filtering to
            # the on-disk CSV's `selected` column, so an unsaved selection change
            # would otherwise be ignored and every scene would be processed.
            from bfs2.utils.scene_selection import persist_selection_to_csv

            dataset_df = get_state("dataset_paths")
            selectable = (
                dataset_df is not None
                and len(dataset_df) > 0
                and "selected" in dataset_df.columns
                and "path" in dataset_df.columns
            )
            # Only a real write failure (OSError) returns False here, since the
            # table is known-selectable; abort so we never run a stale selection.
            if selectable and not persist_selection_to_csv(dataset_df, csv_path):
                st.error(
                    f"Could not write the scene selection to {csv_path}. "
                    "Check file permissions and free disk space, then run again "
                    "(aborting to avoid processing a stale scene selection)."
                )
                return
        if csv_path and Path(csv_path).exists():
            import pandas as pd

            try:
                df = pd.read_csv(csv_path)
                # Use CSV as input if it has multiple rows (per-scene entries) or scene column
                if len(df) > 1 or "scene_index" in df.columns:
                    use_csv_input = True
                    st.info(f"Processing {len(df)} scene(s) from file_list: {Path(csv_path).name}")
            except Exception as e:
                st.warning(f"Could not read file_list CSV: {e}")
    else:
        # In Single Path mode, get scene selection from dataset_paths dataframe
        # This is more reliable than depending on CSV files which may be stale
        dataset_df = get_state("dataset_paths")
        if dataset_df is not None and len(dataset_df) > 0:
            # Get selected scenes from the dataframe
            if "selected" in dataset_df.columns and "scene_index" in dataset_df.columns:
                selected_rows = dataset_df[dataset_df["selected"].fillna(False).astype(bool)]
                if len(selected_rows) > 0:
                    single_path_scenes = sorted(selected_rows["scene_index"].unique().tolist())
                    st.info(f"Processing {len(single_path_scenes)} scene(s) from data table")
            # For crop coordinates, use the csv_filepath if available
            csv_path = get_state("csv_filepath")

    # Pass file_list CSV path for crop coordinates lookup
    if crop_enabled and csv_path:
        params["file_list_csv"] = csv_path

    output_folder = get_preproc_folder_name(
        blackref_mode=blackref_mode,
        z_attenuation=zatt_enabled,
        denoise=denoise_enabled,
        crop=crop_enabled,
    )
    # Output dir should be project_root - the orchestrator creates /preprocessed/ subdirs.
    # Resolve to absolute so downstream skip-if-exists checks don't fall back to CWD.
    project_root = project_root.resolve()
    output_dir = project_root

    # Parse scene selection - convert "all" or "0,1,2" to list of ints
    scenes_param = get_param(params, "scene", "all")
    scenes_list = None
    if scenes_param and scenes_param != "all":
        try:
            scenes_list = [int(s.strip()) for s in str(scenes_param).split(",") if s.strip()]
        except ValueError:
            scenes_list = None  # Fall back to all scenes

    # Determine input path:
    # - If file_list CSV has per-scene rows, use CSV so orchestrator iterates each row
    # - Otherwise use raw path directly
    if use_csv_input:
        input_path = Path(csv_path)
    else:
        input_path = raw_path if is_url_path(raw_path) else Path(raw_path)

    # Determine which scenes to process:
    # - CSV mode: scenes specified per-row in CSV, so pass None
    # - Single Path mode: prefer scenes from dataset_paths, fall back to params
    if use_csv_input:
        request_scenes = None  # CSV has per-row scene info
    elif single_path_scenes is not None:
        request_scenes = single_path_scenes  # From dataset_paths dataframe
    else:
        request_scenes = scenes_list  # From params (legacy fallback)

    try:
        # black_reference_path now flows from the CSV key "br_path" via the
        # adapter (the Load Data page persists it there), matching bfs batch.
        request = params_to_preprocess_request(
            params, input_path, output_dir, project_root=project_root, scenes=request_scenes
        )
    except Exception as e:  # noqa: BLE001 - a bad request is reported, not raised into Streamlit
        st.error(f"Preprocessing error: {e}")
        return

    label_free_enabled = bool(get_param(params, "label_free_enabled", False))
    steps_enabled = preprocessing_steps_enabled(params)
    channel_count = int(get_param(params, "channel_count", 1))
    primary_nuc_idx = int(get_param(params, "nuclei_channel_index", 0))
    # The orchestrator writes label-free output to preprocessed/LabelFree{crop_suffix};
    # the plain folder is the fallback for older non-crop output.
    from bfs2.preprocessing.crop import get_crop_suffix

    lf_output_base = project_root / "preprocessed" / f"LabelFree{get_crop_suffix(params)}"
    lf_output_plain = project_root / "preprocessed" / "LabelFree"

    def _preprocess_worker(job: JobState) -> dict:
        """On the background thread: no Streamlit calls in here."""

        def _progress(stage: str, current: int, total: int, message: str = "") -> None:
            job.update(completed=current, total=total, current=f"{stage}: {message}" if message else stage)

        job.update(current="Running preprocessing...")
        result = run_preprocessing(request, progress_callback=_progress)
        out: dict = {
            "success": result.success,
            "error": result.error_message,
            "result": result.to_dict(),
            "summary_metrics": dict(result.summary_metrics or {}),
            "output_dir": str(output_dir),
            "output_folder": output_folder,
            "lf_nuclei_channel_index": None,
            "lf_cell_channel_index": None,
            # What this run was set to do; none means it only staged the raw images (Claude reads this).
            "steps_enabled": steps_enabled,
        }
        # Label-free virtual channel indices, read off the LabelFree output here
        # (disk only) so the page-side hook has nothing to discover.
        if result.success and label_free_enabled:
            lf_dir = lf_output_base if lf_output_base.exists() else lf_output_plain
            if lf_dir.exists():
                lf_file_names = {f.name for f in lf_dir.rglob("*.tif")}
                if any(f"_C{channel_count}_" in n for n in lf_file_names):
                    out["lf_nuclei_channel_index"] = channel_count
                if any(f"_C{channel_count + 1}_" in n for n in lf_file_names):
                    out["lf_cell_channel_index"] = channel_count + 1
        return out

    def _on_complete(job: JobState) -> None:
        _preprocessing_on_complete(job, primary_nuc_idx=primary_nuc_idx)

    start_or_attach(
        "preprocessing",
        project_root,
        _preprocess_worker,
        on_complete=_on_complete,
        render_summary=_render_preprocessing_summary,
        label="preprocessing",
    )


def _preprocessing_on_complete(job: JobState, *, primary_nuc_idx: int) -> None:
    """Session-state side effects of a finished run (page thread only).

    Every routing param the downstream stages read is persisted before the
    stage is marked complete: a marker written first would let a torn-down
    script run leave segmentation pointed at a stale channel with the pipeline
    believing preprocessing succeeded.
    """
    r = job.result
    if job.status != "completed" or not r.get("success"):
        job.stage_failed = job.status == "completed"  # a stopped run did not fail
        return
    set_state("preprocess_result", r["result"])
    # Store the preprocessing folder name for downstream steps
    set_param("preproc_output_folder", r["output_folder"])
    set_state("preproc_output_folder", r["output_folder"])

    # Dual nuclei merge: register the synthetic merged channel so the segment
    # page routes to it. `channel_count` is deliberately NOT bumped — it counts
    # the real acquired channels, and label-free derives its own virtual
    # indices from it (channel_count, channel_count + 1), which would drift if
    # it grew here.
    merged_idx = r.get("summary_metrics", {}).get("merged_nuclei_channel_index")
    if merged_idx is not None:
        merged_idx = int(merged_idx)
        method = r.get("summary_metrics", {}).get("nuclei_merge_method", "sum")
        from ..params import batch_update_params

        batch_update_params(
            {
                f"ch{merged_idx}_name": "nuclei_merged",
                f"ch{merged_idx}_description": f"Merged nuclei channel (method={method})",
                "merged_nuclei_channel_index": str(merged_idx),
            },
            save=True,
            backup=False,
        )
        r["merge_notice"] = (
            f"Dual nuclei merge complete: merged channel is C{merged_idx} "
            f"(nuclei_merged, method={method}). Segmentation will run one pass "
            f"on it and write the masks as C{primary_nuc_idx}, so tracking, "
            f"features and classification keep using the per-channel originals."
        )

    if r.get("lf_nuclei_channel_index") is not None:
        set_param("lf_nuclei_channel_index", str(r["lf_nuclei_channel_index"]), save=True)
    if r.get("lf_cell_channel_index") is not None:
        set_param("lf_cell_channel_index", str(r["lf_cell_channel_index"]), save=True)

    add_completed_stage("preprocessing")


def _render_preprocessing_summary(job: JobState) -> None:
    r = job.result
    if job.status == "completed" and r.get("success"):
        st.success(f"Preprocessing complete! Output: {r.get('output_dir')}")
        if r.get("merge_notice"):
            st.info(r["merge_notice"])
    elif job.status == "stopped":
        st.warning("Preprocessing stopped by request")
    else:
        st.error(f"Preprocessing failed: {r.get('error')}")
