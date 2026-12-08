"""
Segmentation Page for BFS2 Streamlit UI.

Handles Cellpose segmentation parameters and execution with full
ROI detection, object filtering, merged nuclei detection, and custom model support.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from bfs2.config.param_resolution import label_free_channel_indices
from bfs2.config.params_io import resolve_merged_nuclei_channel_index
from bfs2.segmentation import network_progress
from bfs2.segmentation.channel_utils import segmented_masks_present
from bfs2.segmentation.network_progress import NetworkProgress
from bfs2.types.requests import TILE_GRIDS
from bfs2.utils.folder_naming import (
    AUTO_INPUT_SOURCE,
    PREPROC_DISPLAY_NAMES,
    PREPROC_SOURCE_FOLDERS,
    get_seg_folder_name,
    is_label_free_source,
    resolve_seg_input_source,
)
from bfs2.utils.scene_selection import get_selected_scene_keys
from bfs2.utils.stop_flag import is_stop_requested

from ..assistant_panel import pressed_by_assistant
from ..background_jobs import JobState
from ..model_discovery import (
    add_builtin_model_options,
    ensure_option_for_value,
    list_cellpose_models,
    list_cellpose_variant_options,
)
from ..params import get_param, get_params, set_param
from ..perf_helpers import dir_mtime_token, directory_has_tifs
from ..stage_jobs import active_job, attach_to_job, render_job_panel, start_or_attach, stop_active_job
from ..state import (
    add_completed_stage,
    get_state,
    note_stage_skipped,
    restore_completed_stages_from_disk,
    set_state,
)
from ..state_manager import sm
from ..ui_kit import advanced_expander, page_header, run_bar, section, subsection

logger = logging.getLogger(__name__)

#: Background-job stage of the standalone Run Structure Segmentation button.
STRUCTURE_JOB = "structure_segmentation"


@st.cache_data(ttl=30, show_spinner=False)
def _cached_directory_has_tifs(directory: str, mtime_token: int) -> bool:
    """Cached recursive TIFF presence check (U15).

    ``any(preprocessed_dir.rglob("*.tif"))`` ran on every render; this caches
    the predicate (30s TTL) keyed on the directory and a cheap mtime token.
    """
    return directory_has_tifs(directory)


def _is_label_free_source(value: object) -> bool:
    """Return True when ``value`` names the Label-Free input source.

    Thin wrapper over :func:`bfs2.utils.folder_naming.is_label_free_source` so
    the GUI and CLI share one normalization rule (Issue #245): lowercase and
    strip all non-alphanumeric characters, then compare against ``"labelfree"``.
    This matches every reasonable variant (``"Label-Free"``, ``"Label Free"``,
    ``"labelfree"``, ``"Label_Free"``, ``"LABEL-FREE"``) so a persisted value
    never quietly demotes to fluorescent-channel routing.
    """
    return is_label_free_source(value)


def _parse_gpu_ids(value: str | int | None) -> list[int]:
    """Parse comma-separated GPU IDs."""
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
    """Return primary GPU from parsed list."""
    ids = _parse_gpu_ids(value)
    return ids[0] if ids else 0


def _resolve_optional_positive_float_param(params: dict, *keys: str) -> tuple[float | None, str | None]:
    """Return the first positive float from the provided parameter keys."""
    for key in keys:
        raw_value = get_param(params, key, None)
        if raw_value in (None, ""):
            continue
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value, key
    return None, None


def _resolve_optional_float_param(params: dict, *keys: str) -> tuple[float | None, str | None]:
    """Return the first finite float from the provided parameter keys."""
    for key in keys:
        raw_value = get_param(params, key, None)
        if raw_value in (None, ""):
            continue
        try:
            return float(raw_value), key
        except (TypeError, ValueError):
            continue
    return None, None


def _resolve_optional_int_param(params: dict, *keys: str) -> tuple[int | None, str | None]:
    """Return the first integer from the provided parameter keys."""
    for key in keys:
        raw_value = get_param(params, key, None)
        if raw_value in (None, ""):
            continue
        try:
            return int(raw_value), key
        except (TypeError, ValueError):
            continue
    return None, None


def _resolve_bool_param(params: dict, *keys: str, default: bool = False) -> tuple[bool, str | None]:
    """Return the first parseable boolean from the provided parameter keys."""
    truthy = {"1", "true", "yes", "on"}
    falsy = {"0", "false", "no", "off"}
    for key in keys:
        raw_value = get_param(params, key, None)
        if raw_value in (None, ""):
            continue
        if isinstance(raw_value, bool):
            return raw_value, key
        text = str(raw_value).strip().lower()
        if text in truthy:
            return True, key
        if text in falsy:
            return False, key
    return default, None


def _resolve_choice_param(
    params: dict,
    *keys: str,
    default: str,
    allowed: set[str],
) -> tuple[str, str | None]:
    """Return the first allowed string choice from the provided parameter keys."""
    for key in keys:
        raw_value = get_param(params, key, None)
        if raw_value in (None, ""):
            continue
        value = str(raw_value).strip().lower()
        if value in allowed:
            return value, key
    return default, None


def _save_param_if_changed(params: dict, name: str, value: object) -> None:
    """Persist widget-backed params only when the value changes."""
    normalized = str(value).lower() if isinstance(value, bool) else str(value)
    current = get_param(params, name, "")
    current_text = str(current)
    current_normalized = current_text.lower() if current_text.lower() in {"true", "false"} else current_text
    if current_normalized != normalized:
        set_param(name, normalized, save=True)


def _scene_timepoint_window(dataset_df: pd.DataFrame | None, scene_name: str, params: dict) -> tuple[int, int] | None:
    """The staged timepoint window ``bfs batch`` would segment ``scene_name`` with.

    bfs batch segments each file-list row with that row's ``tp_start``/``tp_end`` and scene
    over the project params (``staged_segmentation_window``). The row here is the one whose
    scene folder is ``scene_name``; a row with no scene owns every ``{stem}_S*`` folder of its
    file, as in bfs batch. A flat input ("main") or a one-row list uses its first row; a scene
    no row owns gets the project window, never an unrelated row's.
    """
    from bfs2.cli import _batch_scene_selection
    from bfs2.segmentation.orchestrator import staged_segmentation_window
    from bfs2.utils.path_utils import scene_stem

    def _project_window() -> tuple[int, int] | None:
        return staged_segmentation_window(str(get_param(params, "raw", "") or ""), params)

    if dataset_df is None or len(dataset_df) == 0 or "path" not in dataset_df.columns:
        return _project_window()

    def _owns_scene(row) -> bool:
        stem = scene_stem(str(row["path"]))
        scene = _batch_scene_selection(row)
        if scene is None:
            return scene_name.startswith(f"{stem}_S")
        try:
            return scene_name == f"{stem}_S{int(float(str(scene)))}"
        except ValueError:
            return False

    matches = [row for _, row in dataset_df.iterrows() if _owns_scene(row)]
    if matches:
        row = matches[0]
    elif scene_name == "main" or len(dataset_df) == 1:
        row = dataset_df.iloc[0]
    else:
        return _project_window()
    row_params = dict(params)
    for col in ("tp_start", "tp_end"):
        value = row.get(col)
        if value is not None and bool(pd.notna(value)) and str(value).strip():
            row_params[col] = str(value)
    scene = _batch_scene_selection(row)
    if scene is not None:
        row_params["scene"] = scene
    return staged_segmentation_window(str(row["path"]), row_params)


def _resolve_nellie_runtime_params(params: dict) -> dict:
    """Resolve Nellie runtime params from persisted CSV values."""
    voxel_xy_um, voxel_xy_source = _resolve_optional_positive_float_param(
        params,
        "voxel_xy_um",
        "pixel_size_xy",
        "voxel_size_xy_um",
        "voxel_size_x_um",
        "pixel_xy",
    )
    voxel_z_um, voxel_z_source = _resolve_optional_positive_float_param(
        params,
        "voxel_z_um",
        "pixel_size_z",
        "voxel_size_z_um",
        "voxel_size_z",
        "pixel_z",
    )
    device, device_source = _resolve_choice_param(
        params,
        "seg_nellie_device",
        default="auto",
        allowed={"auto", "cpu", "gpu", "cuda"},
    )
    low_memory, low_memory_source = _resolve_bool_param(params, "seg_nellie_low_memory", default=False)
    max_chunk_voxels, max_chunk_voxels_source = _resolve_optional_int_param(params, "seg_nellie_max_chunk_voxels")
    filter_remove_edges, filter_remove_edges_source = _resolve_bool_param(
        params, "seg_nellie_filter_remove_edges", default=False
    )
    filter_min_radius_um, _ = _resolve_optional_float_param(params, "seg_nellie_filter_min_radius_um")
    filter_max_radius_um, _ = _resolve_optional_float_param(params, "seg_nellie_filter_max_radius_um")
    filter_alpha_sq, _ = _resolve_optional_float_param(params, "seg_nellie_filter_alpha_sq")
    filter_beta_sq, _ = _resolve_optional_float_param(params, "seg_nellie_filter_beta_sq")
    filter_frob_thresh, _ = _resolve_optional_float_param(params, "seg_nellie_filter_frob_thresh")
    filter_frob_thresh_division, _ = _resolve_optional_float_param(params, "seg_nellie_filter_frob_thresh_division")
    filter_max_threshold_samples, _ = _resolve_optional_int_param(params, "seg_nellie_filter_max_threshold_samples")
    label_threshold, _ = _resolve_optional_float_param(params, "seg_nellie_label_threshold")
    label_otsu_thresh_intensity, _ = _resolve_bool_param(
        params, "seg_nellie_label_otsu_thresh_intensity", default=False
    )
    label_chunk_z, _ = _resolve_optional_int_param(params, "seg_nellie_label_chunk_z")
    label_flush_interval, _ = _resolve_optional_int_param(params, "seg_nellie_label_flush_interval")
    label_min_radius_um, _ = _resolve_optional_float_param(params, "seg_nellie_label_min_radius_um")
    label_threshold_sampling_pixels, _ = _resolve_optional_int_param(
        params, "seg_nellie_label_threshold_sampling_pixels"
    )
    label_histogram_nbins, _ = _resolve_optional_int_param(params, "seg_nellie_label_histogram_nbins")
    network_min_radius_um, _ = _resolve_optional_float_param(params, "seg_nellie_network_min_radius_um")
    network_max_radius_um, _ = _resolve_optional_float_param(params, "seg_nellie_network_max_radius_um")

    return {
        "voxel_xy_um": voxel_xy_um,
        "voxel_xy_source": voxel_xy_source,
        "voxel_z_um": voxel_z_um,
        "voxel_z_source": voxel_z_source,
        "device": device,
        "device_source": device_source,
        "low_memory": low_memory,
        "low_memory_source": low_memory_source,
        "max_chunk_voxels": max_chunk_voxels or int(1e6),
        "max_chunk_voxels_source": max_chunk_voxels_source,
        "filter_remove_edges": filter_remove_edges,
        "filter_remove_edges_source": filter_remove_edges_source,
        "filter_min_radius_um": filter_min_radius_um or 0.25,
        "filter_max_radius_um": filter_max_radius_um or 1.75,
        "filter_alpha_sq": filter_alpha_sq or 0.5,
        "filter_beta_sq": filter_beta_sq or 0.5,
        "filter_frob_thresh": filter_frob_thresh,
        # 0 turns Nellie's Frobenius threshold off: only a missing value takes the default.
        "filter_frob_thresh_division": 4.0 if filter_frob_thresh_division is None else filter_frob_thresh_division,
        "filter_max_threshold_samples": filter_max_threshold_samples or int(1e6),
        "label_threshold": label_threshold,
        "label_otsu_thresh_intensity": label_otsu_thresh_intensity,
        "label_chunk_z": label_chunk_z,
        "label_flush_interval": label_flush_interval or 1,
        "label_min_radius_um": label_min_radius_um or 0.25,
        "label_threshold_sampling_pixels": label_threshold_sampling_pixels or 1_000_000,
        "label_histogram_nbins": label_histogram_nbins or 256,
        "network_min_radius_um": network_min_radius_um or 0.20,
        "network_max_radius_um": network_max_radius_um or 1.0,
    }


def render_segment_page():
    """Render the Segmentation page."""
    page_header("Segment", "Segment nuclei and cells with Cellpose, then merge, filter and harmonize the masks.")

    params = get_params()

    # Check prerequisites - try multiple ways to find input data
    raw_path = get_param(params, "raw", "")

    # If raw_path is empty, check if there are preprocessed files in the project
    project_root = Path(get_state("project_root", "project"))
    preprocessed_dir = project_root / "preprocessed"
    has_preprocessed = _cached_directory_has_tifs(str(preprocessed_dir), dir_mtime_token(preprocessed_dir))

    _data_loaded = bool(raw_path or has_preprocessed)

    if not _data_loaded:
        st.info(
            "No data loaded yet — you can still configure segmentation settings below. "
            "Load data in the **Load Data** tab before running."
        )

        # Provide button to restore state from disk
        if st.button("Scan Project for Existing Data", key="scan_project_seg") or pressed_by_assistant(
            "scan_project_seg"
        ):
            restore_completed_stages_from_disk(project_root)
            st.rerun()

    # If we have preprocessed data but no raw path, show info about using existing data
    if not raw_path and has_preprocessed:
        st.info("Detected existing preprocessed data. You can proceed with segmentation.")
        raw_path = str(preprocessed_dir)

    if raw_path:
        st.info(f"Input: {Path(raw_path).name}")

    with advanced_expander():
        col_top1, col_top2 = st.columns(2)
        with col_top1:
            sm.checkbox(
                "Debug Mode",
                "seg_debug_mode",
                default=False,
                help="Enable verbose debug output",
            )
        with col_top2:
            sm.checkbox(
                "Skip if Exists",
                "seg_skip_if_exists",
                default=False,
                help="Skip processing files that already have segmentation output",
            )

    # Create tabs for organized settings
    tabs = st.tabs(
        [
            "Input & Model",
            "ROI Detection",
            "Preprocessing",
            "Merged Detection",
            "Filtering",
            "Structure Segmentation",
            "Performance",
        ],
        # Keyed, so the Claude assistant can open the tab of a button it presses.
        key="segment_tab",
        on_change="rerun",
    )

    # ==================== INPUT & MODEL ====================
    with tabs[0]:
        render_input_model_settings(params)

    # ==================== ROI DETECTION ====================
    with tabs[1]:
        render_roi_settings(params)

    # ==================== PREPROCESSING ====================
    with tabs[2]:
        render_preprocessing_settings(params)

    # ==================== MERGED DETECTION ====================
    with tabs[3]:
        render_merged_settings(params)

    # ==================== FILTERING ====================
    with tabs[4]:
        render_filtering_settings(params)

    # ==================== STRUCTURE SEGMENTATION ====================
    with tabs[5]:
        render_structure_segmentation_settings(params)

    # ==================== PERFORMANCE ====================
    with tabs[6]:
        render_performance_settings(params)

    # ==================== RUN BUTTON ====================
    st.divider()

    render_job_panel("segmentation", project_root, label="segmentation")

    save_clicked, run_clicked, stop_clicked = run_bar(
        "run_seg",
        run_label="Save & Run Segmentation",
        save_key="save_params_seg",
        save_label="Save Parameters",
        stop_key="stop_seg",
        stop_label="Stop Processing",
    )

    if save_clicked:
        from ..params import batch_update_params
        from ..widget_collectors import collect_segment_widgets

        widget_values = collect_segment_widgets()
        batch_update_params(widget_values, save=True, backup=True)
        st.success("Parameters saved")

    if run_clicked:
        from bfs2.utils.stop_flag import clear_stop

        from ..params import batch_update_params
        from ..widget_collectors import collect_segment_widgets

        if active_job("segmentation", project_root) is not None:
            st.warning("Segmentation is already running for this project; its progress is shown above.")
        elif active_job(STRUCTURE_JOB, project_root) is not None:
            st.warning("Structure segmentation is running for this project; run segmentation when it finishes.")
        else:
            widget_values = collect_segment_widgets()
            batch_update_params(widget_values, save=True, backup=True)
            clear_stop(project_root)  # Clear any stale stop flag
            run_segmentation_action(params)

    if stop_clicked:
        from bfs2.utils.stop_flag import request_stop

        request_stop(project_root)
        stop_active_job("segmentation", project_root)
        stop_active_job(STRUCTURE_JOB, project_root)
        st.warning("Stop requested - processing will stop after current task completes")


def render_input_model_settings(params: dict):
    """Render input selection and model settings."""
    section("Input Selection")

    # Input source options
    input_sources = [
        "Raw (no preprocessing)",
        "Raw Denoised",
        "Raw + Attenuation Corrected",
        "Raw + Attenuation + Denoised",
        "Fixed Offset Corrected",
        "Fixed Offset Corrected Denoised",
        "Fixed Offset + Attenuation Corrected",
        "Fixed Offset + Attenuation + Denoised",
        "Black Ref Subtracted",
        "Black Ref Subtracted Denoised",
        "Black Ref + Attenuation Corrected",
        "Black Ref + Attenuation + Denoised",
    ]

    # Add Label-Free as input source if label-free channels exist in params
    # OR if LabelFree folders exist on disk (auto-detect from preprocessing output)
    _lf_nuclei_available = get_param(params, "lf_nuclei_channel_index", None)
    _lf_cell_available = get_param(params, "lf_cell_channel_index", None)
    project_root = Path(get_state("project_root", "project"))
    _preprocessed_dir = project_root / "preprocessed"
    _lf_folders_exist = (
        ((_preprocessed_dir / "LabelFree").exists() or (_preprocessed_dir / "LabelFree_Crop").exists())
        if _preprocessed_dir.exists()
        else False
    )
    if _lf_nuclei_available or _lf_cell_available or _lf_folders_exist:
        input_sources.append("Label-Free")
        # Auto-populate channel indices whenever either is missing
        # Indices are deterministic: nuclei = channel_count, cell = channel_count + 1
        if _lf_folders_exist and (not _lf_nuclei_available or not _lf_cell_available):
            _lf_nuclei, _lf_cell = label_free_channel_indices(int(get_param(params, "channel_count", 1)))
            if not _lf_nuclei_available:
                set_param("lf_nuclei_channel_index", str(_lf_nuclei), save=True)
                _lf_nuclei_available = str(_lf_nuclei)
            if not _lf_cell_available:
                set_param("lf_cell_channel_index", str(_lf_cell), save=True)
                _lf_cell_available = str(_lf_cell)

    # "auto" (the registered default) follows the preprocessing this project has enabled.
    input_sources.insert(0, AUTO_INPUT_SOURCE)

    def _source_label(key: str):
        def _label(value: str) -> str:
            if value != AUTO_INPUT_SOURCE:
                return value
            return f"Auto: {resolve_seg_input_source({**params, key: AUTO_INPUT_SOURCE}, key)}"

        return _label

    # Check if cell segmentation is enabled to show separate input sources
    run_cyto_current = get_param(params, "seg_run_cyto", False)

    if run_cyto_current:
        # Separate input sources for nuclei and cell segmentation
        st.caption(
            "Nuclei and cell segmentation can use different input sources (e.g., denoised for fluorescent nuclei, non-denoised for brightfield)"
        )
        input_cols = st.columns(2)

        with input_cols[0]:
            sm.selectbox(
                "Nuclei Input Source",
                "seg_nuclei_input_source",
                options=input_sources,
                default=AUTO_INPUT_SOURCE,
                format_func=_source_label("seg_nuclei_input_source"),
                help="Preprocessed images for nuclei segmentation (typically denoised for fluorescent channels). "
                "Auto follows the preprocessing enabled for this project.",
            )

        with input_cols[1]:
            sm.selectbox(
                "Cell Input Source",
                "seg_cell_input_source",
                options=input_sources,
                default=AUTO_INPUT_SOURCE,
                format_func=_source_label("seg_cell_input_source"),
                help="Preprocessed images for cell segmentation (brightfield typically doesn't need denoising). "
                "Auto follows the preprocessing enabled for this project, without denoising.",
            )

    else:
        # Single input source when only running nuclei segmentation
        sm.selectbox(
            "Segmentation Input Source",
            "seg_nuclei_input_source",
            options=input_sources,
            default=AUTO_INPUT_SOURCE,
            format_func=_source_label("seg_nuclei_input_source"),
            help="Select which preprocessed images to use for segmentation. Auto follows the preprocessing "
            "enabled for this project.",
        )

    # Auto-detect crop from Load Data settings
    crop_enabled = get_param(params, "crop_enabled", "false").lower() == "true"
    if crop_enabled:
        st.info("Cropping enabled in Load Data - will automatically use *_Crop folders")
    else:
        # Allow manual override if cropping wasn't enabled but user wants to use existing crops
        sm.checkbox(
            "Use Cropped Volumes (if available)",
            "seg_use_cropped",
            default=False,
            help="Use *_Crop folders instead of full FOV",
        )

    st.divider()

    # Segmentation modes at top
    section("Segmentation Modes")
    mode_cols = st.columns(4)

    with mode_cols[0]:
        sm.checkbox("Run nuclei segmentation", "seg_run_nuclei", default=True)

    with mode_cols[1]:
        sm.checkbox("Run cell segmentation", "seg_run_cyto", default=False)

    with mode_cols[2]:
        sm.checkbox(
            "Filter cells by nuclei",
            "seg_filter_cyto_by_nuclei",
            default=False,
            help="Remove cells without overlapping nuclei",
        )

    with mode_cols[3]:
        sm.checkbox(
            "Object Filtering",
            "seg_obj_filtering",
            default=False,
            help="Filter by size and z-span",
        )

    st.divider()

    # Get current run states from session state (already rendered above)
    run_cyto_current = sm.get("seg_run_cyto")
    run_nuclei_current = sm.get("seg_run_nuclei")

    # Cellpose model variant (shared across nuclei + cell selectors).
    _cellpose_model_dir = get_param(params, "cellpose_model_dir", "models/segmentation_models")
    if run_nuclei_current or run_cyto_current:
        _variant_options = list_cellpose_variant_options(_cellpose_model_dir)
        _variant_values = [value for _, value in _variant_options]
        _current_variant = str(get_param(params, "cellpose_variant", "") or "")
        if _current_variant not in _variant_values:
            _current_variant = ""
            _save_param_if_changed(params, "cellpose_variant", _current_variant)
        if len(_variant_options) > 1:
            _variant_labels = {value: label for label, value in _variant_options}
            sm.selectbox(
                "Cellpose Model Variant",
                "cellpose_variant",
                options=_variant_values,
                default=_current_variant,
                format_func=lambda v: _variant_labels.get(v, v),
                help="Training run / microscope preset. Flat layout = `models/segmentation_models/{nuclei,cell}/` (no variant subfolder).",
            )
    _cellpose_variant = str(get_param(params, "cellpose_variant", "") or "")

    # Nuclei and Cell settings in columns
    if run_nuclei_current and run_cyto_current:
        col_nuc, col_cell = st.columns(2)
    elif run_nuclei_current:
        col_nuc = st.container()
        col_cell = None
    else:
        col_nuc = None
        col_cell = st.container()

    # ==================== NUCLEI SETTINGS ====================
    if run_nuclei_current and col_nuc is not None:
        with col_nuc:
            section("Nuclei Segmentation")

            _discovered_nuc = list_cellpose_models("nuclei", _cellpose_model_dir, variant=_cellpose_variant)
            _nuc_options = ensure_option_for_value(
                add_builtin_model_options(_discovered_nuc),
                str(get_param(params, "seg_model_nuc", "") or ""),
            )
            _nuc_labels = {value: label for label, value in _nuc_options}
            sm.selectbox(
                "Nuclei Model",
                "seg_model_nuc",
                options=[value for _, value in _nuc_options],
                default="",
                format_func=lambda v: _nuc_labels.get(v, v),
                help="Pick a bundled model from the installer's models folder, or keep built-in.",
            )
            if len(_discovered_nuc) <= 1:
                _nuc_expected = (
                    f"{_cellpose_model_dir}/{_cellpose_variant}/nuclei"
                    if _cellpose_variant
                    else f"{_cellpose_model_dir}/nuclei"
                )
                st.caption(
                    f"No bundled nuclei models found under `{_nuc_expected}`. "
                    "See docs/docker-beaker.md for the expected layout."
                )

            seg_methods = ["2d_stitched", "3d_flows"]
            sm.selectbox(
                "Nuclei Segmentation Method",
                "seg_nuclei_method",
                options=seg_methods,
                default="3d_flows",
                help="2D stitched: segment each Z slice then stitch. 3D flows: native 3D segmentation.",
            )

            subsection("Nuclei Cellpose Parameters")

            sm.number_input(
                "Nuclei Flow Threshold",
                "seg_nuclei_flow_threshold",
                default=0.0,
                min_value=0.0,
                max_value=5.0,
                step=0.1,
                format="%.2f",
                help="Flow error threshold for nuclei mask creation",
            )

            sm.number_input(
                "Nuclei Cell Probability Threshold",
                "seg_nuclei_cellprob_threshold",
                default=0.0,
                min_value=-6.0,
                max_value=6.0,
                step=0.1,
                format="%.2f",
            )

            # Anisotropic flow smoothing: separate Z and XY sigmas to fix ring artifacts
            nuc_smooth_col1, nuc_smooth_col2 = st.columns(2)
            with nuc_smooth_col1:
                sm.number_input(
                    "Nuclei Flow 3D Smooth Z",
                    "seg_nuclei_flow3d_smooth_z",
                    default=3.0,
                    min_value=0.0,
                    max_value=20.0,
                    step=0.5,
                    format="%.1f",
                    help="Z-axis flow smoothing sigma (fixes ring artifacts in 3D flows)",
                )
            with nuc_smooth_col2:
                sm.number_input(
                    "Nuclei Flow 3D Smooth XY",
                    "seg_nuclei_flow3d_smooth_xy",
                    default=0.0,
                    min_value=0.0,
                    max_value=10.0,
                    step=0.5,
                    format="%.1f",
                    help="XY-axis flow smoothing sigma",
                )

            sm.number_input(
                "Nuclei Min Size (voxels)",
                "seg_nuclei_min_size",
                default=1000,
                min_value=0,
                step=100,
            )

            sm.number_input(
                "Nuclei Stitch Threshold",
                "seg_nuclei_stitch_threshold",
                default=0.5,
                min_value=0.0,
                max_value=1.0,
                step=0.1,
                format="%.2f",
                help="IoU threshold for stitching 2D slices into 3D objects (2D method only)",
            )

            sm.number_input(
                "Nuclei niter",
                "seg_nuclei_niter",
                default=0,
                min_value=0,
                max_value=2000,
                step=50,
                help="Number of iterations for flow dynamics. 0 = auto (scaled by diameter). Higher values can improve quality but increase runtime.",
            )

            sm.checkbox(
                "Nuclei Cellpose Normalize",
                "seg_nuclei_normalize",
                default=False,
                help="Let Cellpose normalize input. Disable if already preprocessed to [0,1]. Disabling may improve performance.",
            )

            # Channel info — show LF virtual channel when Label-Free input is selected
            _nuc_source = st.session_state.get(
                "seg_nuclei_input_source",
                get_param(params, "seg_nuclei_input_source", ""),
            )
            if _is_label_free_source(_nuc_source):
                _lf_nuc_idx = get_param(params, "lf_nuclei_channel_index", None)
                if _lf_nuc_idx is not None:
                    st.text_input("Nuclei Channel", value=f"Label-Free nuclei (idx: {_lf_nuc_idx})", disabled=True)
                else:
                    st.warning("Label-Free nuclei channel index not set — run preprocessing first")
            else:
                # Dual nuclei mode: segmentation runs one pass on the synthetic
                # merged channel written by preprocessing, not on the primary.
                _merged_nuc_idx = resolve_merged_nuclei_channel_index(params)
                nuclei_ch_idx_raw = (
                    _merged_nuc_idx if _merged_nuc_idx is not None else get_param(params, "nuclei_channel_index", None)
                )
                if nuclei_ch_idx_raw is not None and nuclei_ch_idx_raw != "":
                    nuclei_ch_idx = int(nuclei_ch_idx_raw)
                    nuclei_ch_name = get_param(params, f"ch{nuclei_ch_idx}_name", f"C{nuclei_ch_idx}")
                    st.text_input("Nuclei FL Channel", value=f"{nuclei_ch_name} (idx: {nuclei_ch_idx})", disabled=True)
                else:
                    st.warning("Nuclei FL channel not configured - run Load Data first")

                if _merged_nuc_idx is not None:
                    st.caption(
                        f"Dual nuclei mode: synthetic merge of "
                        f"C{get_param(params, 'nuclei_channel_index', 0)} + "
                        f"C{get_param(params, 'nuclei_channel_index_secondary', -1)} "
                        f"({get_param(params, 'nuclei_merge_method', 'sum')}) — "
                        f"run Preprocessing first so this channel exists."
                    )

    # ==================== CELL SETTINGS ====================
    if run_cyto_current and col_cell is not None:
        with col_cell:
            section("Cell Segmentation")

            _discovered_cell = list_cellpose_models("cell", _cellpose_model_dir, variant=_cellpose_variant)
            _cell_options = ensure_option_for_value(
                add_builtin_model_options(_discovered_cell),
                str(get_param(params, "seg_model_cyto", "") or ""),
            )
            _cell_labels = {value: label for label, value in _cell_options}
            sm.selectbox(
                "Cell Model",
                "seg_model_cyto",
                options=[value for _, value in _cell_options],
                default="",
                format_func=lambda v: _cell_labels.get(v, v),
                help="Pick a bundled model from the installer's models folder, or keep built-in.",
            )
            if len(_discovered_cell) <= 1:
                _cell_expected = (
                    f"{_cellpose_model_dir}/{_cellpose_variant}/cell"
                    if _cellpose_variant
                    else f"{_cellpose_model_dir}/cell"
                )
                st.caption(
                    f"No bundled cell models found under `{_cell_expected}`. "
                    "See docs/docker-beaker.md for the expected layout."
                )

            seg_methods = ["2d_stitched", "3d_flows"]
            sm.selectbox(
                "Cell Segmentation Method",
                "seg_cell_method",
                options=seg_methods,
                default="3d_flows",
                help="2D stitched: segment each Z slice then stitch. 3D flows: native 3D segmentation.",
            )

            subsection("Cell Cellpose Parameters")

            sm.number_input(
                "Cell Flow Threshold",
                "seg_cell_flow_threshold",
                default=0.0,
                min_value=0.0,
                max_value=5.0,
                step=0.1,
                format="%.2f",
                help="Flow error threshold for cell mask creation",
            )

            sm.number_input(
                "Cell Probability Threshold",
                "seg_cell_cellprob_threshold",
                default=0.0,
                min_value=-6.0,
                max_value=6.0,
                step=0.1,
                format="%.2f",
            )

            # Anisotropic flow smoothing: separate Z and XY sigmas to fix ring artifacts
            cell_smooth_col1, cell_smooth_col2 = st.columns(2)
            with cell_smooth_col1:
                sm.number_input(
                    "Cell Flow 3D Smooth Z",
                    "seg_cell_flow3d_smooth_z",
                    default=3.0,
                    min_value=0.0,
                    max_value=20.0,
                    step=0.5,
                    format="%.1f",
                    help="Z-axis flow smoothing sigma (fixes ring artifacts in 3D flows)",
                )
            with cell_smooth_col2:
                sm.number_input(
                    "Cell Flow 3D Smooth XY",
                    "seg_cell_flow3d_smooth_xy",
                    default=0.0,
                    min_value=0.0,
                    max_value=10.0,
                    step=0.5,
                    format="%.1f",
                    help="XY-axis flow smoothing sigma",
                )

            sm.number_input(
                "Cell Min Size (voxels)",
                "seg_cell_min_size",
                default=2000,
                min_value=0,
                step=100,
            )

            sm.number_input(
                "Cell Stitch Threshold",
                "seg_cell_stitch_threshold",
                default=0.5,
                min_value=0.0,
                max_value=1.0,
                step=0.1,
                format="%.2f",
                help="IoU threshold for stitching 2D slices into 3D objects (2D method only)",
            )

            sm.number_input(
                "Cell niter",
                "seg_cell_niter",
                default=0,
                min_value=0,
                max_value=2000,
                step=50,
                help="Number of iterations for flow dynamics. 0 = auto (scaled by diameter). Higher values can improve quality but increase runtime.",
            )

            sm.checkbox(
                "Cell Cellpose Normalize",
                "seg_cell_normalize",
                default=False,
                help="Let Cellpose normalize input. Disable if already preprocessed to [0,1]. Disabling may improve performance.",
            )

            # Channel info — show LF virtual channel when Label-Free input is selected
            _cell_source = st.session_state.get(
                "seg_cell_input_source",
                get_param(params, "seg_cell_input_source", ""),
            )
            if _is_label_free_source(_cell_source):
                _lf_cell_idx = get_param(params, "lf_cell_channel_index", None)
                if _lf_cell_idx is not None:
                    st.text_input("Cell Channel", value=f"Label-Free cell (idx: {_lf_cell_idx})", disabled=True)
                else:
                    st.warning("Label-Free cell channel index not set — run preprocessing first")
            else:
                cyto_ch_idx_raw = get_param(params, "cyto_channel_index", None)
                if cyto_ch_idx_raw is not None and cyto_ch_idx_raw != "":
                    cyto_ch_idx = int(cyto_ch_idx_raw)
                    cyto_ch_name = get_param(params, f"ch{cyto_ch_idx}_name", f"C{cyto_ch_idx}")
                    st.text_input("Cytoplasm FL Channel", value=f"{cyto_ch_name} (idx: {cyto_ch_idx})", disabled=True)
                else:
                    st.warning("Cytoplasm FL channel not configured - run Load Data first")

    st.divider()

    # ==================== MASK HARMONIZATION (when both enabled) ====================
    if run_cyto_current and run_nuclei_current:
        section("Nuclei/Cell Mask Harmonization")

        # Load from saved masks option - for iterating on harmonization without re-running Cellpose
        sm.checkbox(
            "Load from Saved Masks (Skip Cellpose)",
            "seg_load_from_seg_crops",
            default=False,
            help=(
                "Skip Cellpose segmentation and load masks from PreprocessCrops folder. "
                "Use this to iterate on harmonization/fragment fixing parameters without re-running segmentation. "
                "Requires 'Save Preprocessed Segmentation Crops' (in Performance tab) to have been enabled on a previous run."
            ),
        )

        if sm.get("seg_load_from_seg_crops"):
            st.info(
                "**Harmonization Iteration Mode**: Cellpose will be skipped. "
                "Masks will be loaded from PreprocessCrops folder and harmonization/fragment fixing will be applied."
            )

        harm_cols = st.columns(2)

        with harm_cols[0]:
            relabel_options = {
                "cell_by_nuclei": "Relabel cells by nuclei (default)",
                "nuclei_by_cell": "Relabel nuclei by cell (merge fragments)",
                "nuclei_by_cell_expand": "Merge nuclei + expand cells",
                "none": "No relabeling",
            }
            sm.selectbox(
                "Object ID Alignment",
                "seg_relabel_mode",
                options=list(relabel_options.keys()),
                format_func=lambda x: relabel_options[x],
                default="cell_by_nuclei",
                help=(
                    "**cell_by_nuclei**: Cell masks get the object_id of their overlapping nucleus. "
                    "**nuclei_by_cell**: Nuclei fragments within a cell are merged (clips nuclei to cell bounds). "
                    "**nuclei_by_cell_expand**: Like nuclei_by_cell but expands cells to fully contain nuclei. "
                    "Useful for prophase/metaphase where nuclei have intensity gaps."
                ),
            )

        with harm_cols[1]:
            boundary_options = {
                "none": "No boundary adjustment",
                "shave": "Shave nuclei to cell bounds",
                "reassign": "Reassign to neighbors",
                "expand_cells": "Expand cells to contain nuclei",
            }
            sm.selectbox(
                "Nuclei Boundary Handling",
                "seg_boundary_mode",
                options=list(boundary_options.keys()),
                format_func=lambda x: boundary_options[x],
                default="none",
                help=(
                    "**shave**: Remove nuclei voxels that extend outside their cell mask. "
                    "**reassign**: Transfer protruding nuclei voxels to neighboring cell's nucleus. "
                    "**expand_cells**: Grow each matched cell over the rest of its nucleus, taking those voxels "
                    "from background or a neighboring cell; nuclei are unchanged and unmatched nuclei get no cell. "
                    "Useful when nuclei segmentation extends beyond cell boundaries."
                ),
            )

        # Additional harmonization options
        harm_cols2 = st.columns(2)
        with harm_cols2[0]:
            sm.checkbox(
                "Keep Unmatched Cells",
                "seg_keep_unmatched",
                default=False,
                help=(
                    "Keep cells that don't overlap with any nucleus. "
                    "They will be assigned new sequential IDs after the matched cells. "
                    "If unchecked, cells without nuclei overlap are discarded."
                ),
            )

        with harm_cols2[1]:
            sm.checkbox(
                "Ensure Sequential Labels",
                "seg_ensure_sequential",
                default=True,
                help=(
                    "Relabel all objects to have sequential IDs (1, 2, 3, ...). "
                    "Required for CellProfiler compatibility. "
                    "Ensures no gaps in object numbering after filtering."
                ),
            )

        # Fragment fixing options
        subsection("Disconnected Fragment Fixing")
        st.caption(
            "Fix 2D fragments caused by Cellpose flow artifacts. Fragments are reassigned "
            "to Z-connected neighbors (priority) or perimeter neighbors (fallback)."
        )

        frag_cols = st.columns(3)
        with frag_cols[0]:
            sm.checkbox(
                "Fix before harmonization",
                "seg_fix_fragments_before",
                default=False,
                help=(
                    "Fix disconnected fragments BEFORE harmonization. "
                    "Corrects Cellpose flow artifacts that bleed across nucleus boundaries."
                ),
            )

        with frag_cols[1]:
            sm.checkbox(
                "Fix after harmonization",
                "seg_fix_fragments_after",
                default=False,
                help=(
                    "Fix disconnected fragments AFTER harmonization. "
                    "Cleans up any new fragments created by harmonization."
                ),
            )

        with frag_cols[2]:
            sm.slider(
                "Fragment max %",
                "seg_fragment_max_pct",
                default=10,
                min_value=1,
                max_value=50,
                step=1,
                help=(
                    "Maximum fragment size as percentage of label's total volume. "
                    "Fragments larger than this are kept with original label. "
                    "Default: 10%"
                ),
            )

        st.divider()

    # Nuclei fragment merging runs on nuclei masks with or without cytoplasm,
    # so it lives outside the dual-mode harmonization block.
    if run_nuclei_current:
        section("Nuclei Flow-Bleed Fix")
        sm.checkbox(
            "Give flow-bleed voxels back to their nucleus (plane by plane)",
            "seg_fix_plane_bleed",
            default=False,
            help=(
                "Cellpose's 3-D flows can label a sliver or crescent of one nucleus as its neighbour, in z-planes "
                "where that neighbour is barely present. Each such plane piece goes back to the nucleus it "
                "mostly touches when it is small for its own label or a concave crescent pressed into a convex "
                "neighbour. Unlike the fragment fixing above, it also moves a piece that is its label's only "
                "piece in that plane, and it runs whether or not cells are segmented. Runs on the GPU when "
                "available."
            ),
        )
        sm.checkbox(
            "Mitotic mask correction for strongly anisotropic data",
            "seg_mitotic_correction",
            default=False,
            help=(
                "For coarse z sampling (e.g. 2 um planes at 0.26 um pixels), where Cellpose cuts mitotic nuclei "
                "into pieces and fuses nuclei stacked in z: joins a mitotic figure's pieces, gives flow-bleed "
                "pieces back (includes the fix above), joins a nucleus cut into pieces, splits stacked nuclei and "
                "re-cuts boundaries along each nucleus's curve. Fitted on a mouse organoid; leave it off for data "
                "that segments cleanly. CPU, a few seconds per frame."
            ),
        )
        if sm.get("seg_mitotic_correction"):
            sm.text_input(
                "Membrane folder for mitotic correction (optional)",
                "seg_mitotic_correction_membrane_dir",
                default="",
                help=(
                    "Folder of membrane-channel volumes (e.g. denoised CAAX), named like the nuclei input with the "
                    "nuclei channel token replaced by the cell channel's (_C0_ -> _C1_). With it, seams move onto "
                    "the membrane and labels holding two cells are split. A relative folder is read from the nuclei "
                    "input's own folder: '.' uses this run's denoised membrane channel when both channels are "
                    "denoised. Blank runs the other steps only."
                ),
            )
        section("Nuclei Fragment Merging")
        merge_cols = st.columns(3)
        with merge_cols[0]:
            sm.checkbox(
                "Merge over-segmented fragments",
                "seg_merge_fragments",
                default=False,
                help=(
                    "Rejoin SEPARATE labels that are pieces of one nucleus, before the mask is "
                    "written. Different from the two checkboxes above, which repair "
                    "plane-disconnected voxels inside a single label. Targets mitotic nuclei cut "
                    "into pieces: a crosswise-sliced anaphase/telophase figure is caught by a "
                    "shape-agnostic cross-contact rule, because merging two halves of a dumbbell "
                    "makes it LESS spherical, not more."
                ),
            )

        with merge_cols[1]:
            sm.number_input(
                "Drop objects below (um^3)",
                "seg_merge_min_volume_um3",
                default=0.0,
                min_value=0.0,
                step=10.0,
                help=(
                    "Applies only when merging is on. 0 keeps everything. Set it to the smallest "
                    "real nucleus for your biology - for H2B the smallest mitotic nuclei are "
                    "~150-200 um^3, so 150 clears apoptotic debris and beads that would otherwise "
                    "become short spurious tracks. Converted to voxels from the resolved voxel "
                    "size, so the value carries across datasets."
                ),
            )

        with merge_cols[2]:
            sm.number_input(
                "Merge pairs summing below (um^3)",
                "seg_merge_union_max_um3",
                default=0.0,
                min_value=0.0,
                step=50.0,
                help=(
                    "Rule D. 0 = off. Two touching labels whose COMBINED volume is under this are "
                    "merged: pieces that together are too small to be two nuclei must be one nucleus, "
                    "whatever shape they make. Set it below twice your smallest interphase nucleus - "
                    "for H2B (interphase 600-1400 um^3), 1000 was measured to separate real pairs "
                    "from fragments cleanly. This is the rule that catches anaphase/telophase halves, "
                    "which the shape-based rule rejects because a dumbbell is less spherical than "
                    "either lobe."
                ),
            )

        st.divider()

    # ==================== SHARED SETTINGS ====================
    section("Shared Settings")

    shared_cols = st.columns(3)

    with shared_cols[0]:
        # Anisotropy ratio from load data metadata (read-only display)
        anisotropy_from_meta = float(get_param(params, "anisotropy_ratio", 3.077))
        st.number_input(
            "Anisotropy Ratio (Z/XY)",
            value=anisotropy_from_meta,
            min_value=0.0,
            step=0.1,
            format="%.3f",
            key="seg_anisotropy_display",
            disabled=True,
            help="Z/XY voxel size ratio - auto-populated from Load Data metadata",
        )

        # Override checkbox and explicit value input
        sm.checkbox(
            "Override anisotropy",
            "seg_anisotropy_override",
            default=False,
            help="Check to manually set anisotropy ratio (use 1.0 to disable Z-upsampling)",
        )

        if sm.get("seg_anisotropy_override"):
            sm.number_input(
                "Explicit Anisotropy Value",
                "seg_anisotropy_override_value",
                default=1.0,
                min_value=0.1,
                max_value=20.0,
                step=0.1,
                format="%.3f",
                help="Set to 1.0 to disable Z-upsampling (may reduce ring artifacts)",
            )

        sm.number_input(
            "Downsample Factor",
            "seg_downsample",
            default=2,
            min_value=1,
        )

    with shared_cols[1]:
        sm.number_input(
            "Parallel Workers",
            "seg_batch_workers",
            default=1,
            min_value=1,
            max_value=16,
            help="Number of timepoints/files to process in parallel",
        )

        sm.number_input(
            "Batch Size",
            "seg_batch_size",
            default=32,
            min_value=1,
            max_value=256,
            step=8,
            help=(
                "Number of 2D tiles processed simultaneously on GPU. "
                "Higher = faster but more VRAM. For 48GB GPUs try 64-128."
            ),
        )

    with shared_cols[2]:
        _crop_already_applied = get_param(params, "crop_enabled", False)
        sm.checkbox(
            "ROI Detection",
            "seg_roi_enable",
            default=True,
            help="Disable if preprocessing crop already handled bounding-box detection",
        )
        if _crop_already_applied and sm.get("seg_roi_enable"):
            st.caption(
                "Note: preprocessing crop is enabled — consider disabling ROI detection to avoid double-cropping"
            )

        sm.checkbox("GPU ROI Detection", "seg_gpu_roi", default=True)

        sm.checkbox(
            "Merged Nuclei Detection",
            "seg_enable_merged",
            default=False,
        )


def render_roi_settings(params: dict):
    """Render ROI detection settings."""
    section("ROI Detection Configuration")

    roi_cols = st.columns(4)

    with roi_cols[0]:
        # Build channel list including label-free virtual channels
        _roi_ch_map: dict[int, str] = {}  # index → display name
        _n_real = int(get_param(params, "channel_count", "2") or 2)
        for i in range(_n_real):
            name = str(get_param(params, f"ch{i}_name", "") or "").strip()
            _roi_ch_map[i] = f"C{i}: {name}" if name else f"C{i}"

        # Add label-free virtual channels if enabled
        _lf_enabled = str(get_param(params, "label_free_enabled", "false")).lower() == "true"
        if _lf_enabled:
            _lf_nuc_idx = get_param(params, "lf_nuclei_channel_index", None)
            _lf_cell_idx = get_param(params, "lf_cell_channel_index", None)
            _bf_name = str(get_param(params, "ch0_name", "BF") or "BF")
            if _lf_nuc_idx is not None:
                _lf_nuc_i = int(_lf_nuc_idx)
                _roi_ch_map[_lf_nuc_i] = f"C{_lf_nuc_i}: {_bf_name}_nuclei (label-free)"
            if _lf_cell_idx is not None:
                _lf_cell_i = int(_lf_cell_idx)
                _roi_ch_map[_lf_cell_i] = f"C{_lf_cell_i}: {_bf_name}_cell (label-free)"

        _roi_ch_indices = sorted(_roi_ch_map.keys())
        _roi_ch_options = [_roi_ch_map[i] for i in _roi_ch_indices]
        # Add max projection as last option (excludes brightfield)
        _roi_ch_options.append("Max Projection (fluorescent channels, excludes BF)")

        # Resolve current selection from CSV
        _csv_roi_source = str(get_param(params, "seg_roi_source", "channel"))
        _csv_roi_ch_idx = int(get_param(params, "seg_roi_source_channel_index", "0") or 0)
        if _csv_roi_source == "max":
            _current_roi_idx = len(_roi_ch_options) - 1  # last = max projection
        elif _csv_roi_ch_idx in _roi_ch_indices:
            _current_roi_idx = _roi_ch_indices.index(_csv_roi_ch_idx)
        else:
            _current_roi_idx = 0

        roi_source_sel = st.selectbox(
            "ROI Detection Channel",
            options=_roi_ch_options,
            index=_current_roi_idx,
            help="Channel used for 3D bounding box detection. Label-free channels are available when label-free prediction is enabled.",
        )

        # Persist selection back to CSV params
        if roi_source_sel.startswith("Max Projection"):
            if _csv_roi_source != "max":
                set_param("seg_roi_source", "max", save=True)
        else:
            _sel_pos = _roi_ch_options.index(roi_source_sel)
            _new_ch_idx = _roi_ch_indices[_sel_pos]
            if _csv_roi_source != "channel":
                set_param("seg_roi_source", "channel", save=True)
            if _new_ch_idx != _csv_roi_ch_idx:
                set_param("seg_roi_source_channel_index", _new_ch_idx, save=True)

        sm.number_input(
            "ROI Min Size",
            "seg_roi_min_size",
            default=5000,
            min_value=1,
        )

        sm.number_input(
            "ROI Percentile Value",
            "seg_roi_percentile_value",
            default=95.0,
            min_value=0.0,
            max_value=100.0,
        )

    with roi_cols[1]:
        threshold_methods = ["robust", "otsu", "percentile", "manual"]
        sm.selectbox(
            "ROI Threshold Method",
            "seg_roi_threshold_method",
            options=threshold_methods,
            default="robust",
            help="'robust' recommended for sparse foreground",
        )

        sm.text_input(
            "ROI Manual Threshold",
            "seg_roi_manual_threshold",
            default="",
            help="Required by 'manual': voxels above this intensity (segmentation input units) count as tissue",
        )

        sm.text_input(
            "ROI Padding (z,y,x)",
            "seg_roi_padding",
            default="5,8,8",
        )

    with roi_cols[2]:
        sm.number_input(
            "Top Z Include Margin",
            "seg_roi_top_z_include_margin",
            default=2,
            min_value=0,
        )

        sm.number_input(
            "ROI Timeout (s)",
            "seg_roi_timeout",
            default=0,
            min_value=0,
            help="Time budget for ROI detection, checked before each expensive stage; 0 = no limit",
        )

        sm.checkbox(
            "Skip ROI If Slow",
            "seg_skip_roi_if_slow",
            default=True,
            help="Past the timeout, segment the whole volume instead of finishing ROI detection (off: only warn)",
        )

        sm.checkbox(
            "Grow the ROI through dim edge tissue",
            "seg_roi_extend_dim_edges",
            default=True,
            help=(
                "Extends the box through dim but real tissue at the specimen's edges. Turn off to get the box ROI "
                "detection gave before this was added, e.g. to reproduce an earlier run."
            ),
        )

        sm.checkbox(
            "Save ROI Visualization",
            "seg_save_roi_visualization",
            default=True,
        )

        sm.checkbox(
            "Save ROI Binary Mask",
            "seg_save_roi_binary_mask",
            default=True,
        )

    with roi_cols[3]:
        sm.number_input(
            "ROI Viz Every N",
            "seg_roi_viz_every_n",
            default=1,
            min_value=1,
        )

    # Multi-ROI Configuration
    with st.expander("Multi-ROI (Multi-Colony) Configuration"):
        st.caption("Multi-Colony Detection")
        multi_cols = st.columns(3)

        with multi_cols[0]:
            sm.checkbox("Enable Multi-ROI", "seg_multi_roi_enable", default=True)

        with multi_cols[1]:
            sm.number_input(
                "Max Components",
                "seg_multi_roi_max_components",
                default=6,
                min_value=1,
            )

        with multi_cols[2]:
            sm.number_input(
                "Open Radius",
                "seg_multi_roi_open_radius",
                default=1,
                min_value=0,
            )


def render_preprocessing_settings(params: dict):
    """Render preprocessing/contrast stretch settings for segmentation."""

    # Get current segmentation methods to show relevant preprocessing
    run_nuclei = get_param(params, "seg_run_nuclei", True)
    run_cell = get_param(params, "seg_run_cyto", False)
    nuc_method = get_param(params, "seg_nuclei_method", "3d_flows")
    cell_method = get_param(params, "seg_cell_method", "3d_flows")

    st.info(
        "Preprocessing settings are organized by compartment. "
        "Each compartment uses settings based on its segmentation method."
    )

    # ==================== NUCLEI PREPROCESSING ====================
    if run_nuclei:
        method_label = "2D Stitched" if nuc_method == "2d_stitched" else "3D Flows"
        with st.expander(f"Nuclei Preprocessing ({method_label})", expanded=True):
            st.caption(f"Contrast stretch for nuclei segmentation using {method_label} method")
            _render_compartment_preprocessing(params, "nuclei", nuc_method)

    # ==================== CELL PREPROCESSING ====================
    if run_cell:
        method_label = "2D Stitched" if cell_method == "2d_stitched" else "3D Flows"
        with st.expander(f"Cell Preprocessing ({method_label})", expanded=run_cell):
            st.caption(f"Contrast stretch for cell segmentation using {method_label} method")
            _render_compartment_preprocessing(params, "cell", cell_method)


def _render_compartment_preprocessing(params: dict, compartment: str, method: str):
    """Render preprocessing settings for a specific compartment and method.

    Parameters
    ----------
    params : dict
        Parameters dictionary
    compartment : str
        Either "nuclei" or "cell"
    method : str
        Either "2d_stitched" or "3d_flows"
    """
    # Prefix for parameter names must match orchestrator expectations:
    # - Nuclei + 2d_stitched: seg_stitch_
    # - Nuclei + 3d_flows: seg_flow_
    # - Cell + 2d_stitched: seg_cell_stitch_
    # - Cell + 3d_flows: seg_cell_flow_
    method_suffix = "stitch" if method == "2d_stitched" else "flow"
    if compartment == "nuclei":
        prefix = f"seg_{method_suffix}_"
    else:
        prefix = f"seg_{compartment}_{method_suffix}_"

    # Widget key prefix (must be unique per compartment+method combination)
    widget_prefix = f"seg_{compartment}_{method_suffix}_"

    sm.radio(
        "Contrast Stretch Method",
        f"{widget_prefix}stretch_method",
        options=["Percentile Stretch", "Min/Max Stretch"],
        default="Percentile Stretch",
        horizontal=True,
        param_name=f"{prefix}stretch_method",
    )

    # enable_percentile_stretch is the MASTER preprocess switch in the
    # orchestrator: it must be on for BOTH stretch methods, or selecting
    # Min/Max silently disables preprocessing entirely.
    set_param(f"{prefix}enable_percentile_stretch", "true", save=False)

    cols = st.columns(3)

    with cols[0]:
        if sm.get(f"{widget_prefix}stretch_method") == "Percentile Stretch":
            sm.number_input(
                "Percentile Low",
                f"{widget_prefix}percentile_low",
                default=1.0,
                min_value=0.0,
                max_value=100.0,
                param_name=f"{prefix}percentile_low",
            )

            sm.number_input(
                "Percentile High",
                f"{widget_prefix}percentile_high",
                default=99.0,
                min_value=0.0,
                max_value=100.0,
                param_name=f"{prefix}percentile_high",
            )

            sm.checkbox(
                "Auto Noise Floor",
                f"{widget_prefix}noise_floor_enable",
                default=False,
                param_name=f"{prefix}noise_floor_enable",
            )
        else:
            sm.checkbox(
                "Use Automatic Min/Max",
                f"{widget_prefix}minmax_auto",
                default=True,
                param_name=f"{prefix}minmax_auto",
            )

            if not sm.get(f"{widget_prefix}minmax_auto"):
                sm.number_input(
                    "Fixed Min",
                    f"{widget_prefix}minmax_min",
                    default=0,
                    param_name=f"{prefix}minmax_min",
                )

                sm.number_input(
                    "Fixed Max",
                    f"{widget_prefix}minmax_max",
                    default=65535,
                    param_name=f"{prefix}minmax_max",
                )

    with cols[1]:
        sm.checkbox("Norm 3D", f"{widget_prefix}norm3d", default=True, param_name=f"{prefix}norm3d")

        sm.checkbox("Invert", f"{widget_prefix}invert", default=False, param_name=f"{prefix}invert")

        sm.number_input(
            "Smooth Radius",
            f"{widget_prefix}smooth_radius",
            default=0,
            min_value=0,
            param_name=f"{prefix}smooth_radius",
        )

    with cols[2]:
        sm.number_input(
            "Sharpen Radius",
            f"{widget_prefix}sharpen_radius",
            default=0,
            min_value=0,
            param_name=f"{prefix}sharpen_radius",
        )

        sm.number_input(
            "Tile Norm Blocksize",
            f"{widget_prefix}tile_norm_blocksize",
            default=0,
            min_value=0,
            param_name=f"{prefix}tile_norm_blocksize",
            help="Local per-tile normalization (Percentile Stretch only — Min/Max holds one constant level pair, which tile normalization would undo)",
        )

        sm.number_input(
            "Tile Norm Smooth 3D",
            f"{widget_prefix}tile_norm_smooth3d",
            default=0,
            min_value=0,
            param_name=f"{prefix}tile_norm_smooth3d",
            help="Smoothing for tile normalization (Percentile Stretch only)",
        )


def render_merged_settings(params: dict):
    """Render merged nuclei detection settings."""

    section("Merged Nuclei Detection")
    st.caption("Detection and Re-segmentation of Merged Nuclei")

    merge_cols = st.columns(3)

    with merge_cols[0]:
        sm.number_input(
            "Volume Threshold",
            "seg_merged_volume_threshold",
            default=2.0,
            min_value=0.1,
        )

        sm.number_input(
            "Z Peak Threshold",
            "seg_merged_z_peak_threshold",
            default=2,
            min_value=1,
        )

        sm.number_input(
            "Score Threshold",
            "seg_merged_score_threshold",
            default=0.4,
            min_value=0.0,
            max_value=1.0,
        )

        sm.number_input(
            "Smoothing Sigma",
            "seg_merged_smoothing_sigma",
            default=1.0,
            min_value=0.0,
        )

    with merge_cols[1]:
        sm.number_input(
            "Peak Height Ratio",
            "seg_merged_peak_height_ratio",
            default=0.15,
            min_value=0.0,
            max_value=1.0,
        )

        sm.number_input(
            "Peak Prominence Ratio",
            "seg_merged_peak_prominence_ratio",
            default=0.1,
            min_value=0.0,
            max_value=1.0,
        )

        sm.number_input(
            "Peak Distance",
            "seg_merged_peak_distance",
            default=4,
            min_value=1,
        )

        sm.text_input(
            "Merged Padding (z,y,x)",
            "seg_merged_padding",
            default="1,1,1",
        )

    with merge_cols[2]:
        sm.number_input(
            "Min Overlap Ratio",
            "seg_merged_min_overlap_ratio",
            default=0.5,
            min_value=0.0,
            max_value=1.0,
        )

        sm.checkbox(
            "Save Merged Analysis",
            "seg_save_merged_analysis",
            default=True,
        )

        sm.checkbox(
            "Save Merged Crops",
            "seg_save_merged_crops",
            default=True,
        )

        sm.number_input(
            "Reseg Batch Size",
            "seg_reseg_batch_size",
            default=16,
            min_value=1,
        )

    # Crop Preprocessing
    with st.expander("Merged Nuclei Crop Preprocessing"):
        crop_cols = st.columns(3)

        with crop_cols[0]:
            sm.checkbox("Enable Crop Preprocessing", "seg_enable_crop_preprocessing", default=True)
            sm.checkbox("Crop Normalize", "seg_crop_normalize", default=True)
            sm.checkbox("Crop Norm 3D", "seg_crop_norm3d", default=True)

        with crop_cols[1]:
            sm.checkbox("Crop Invert", "seg_crop_invert", default=False)
            sm.number_input(
                "Crop Percentile Low",
                "seg_crop_percentile_low",
                default=1.0,
                min_value=0.0,
                max_value=100.0,
            )
            sm.number_input(
                "Crop Percentile High",
                "seg_crop_percentile_high",
                default=90.0,
                min_value=0.0,
                max_value=100.0,
            )

        with crop_cols[2]:
            sm.number_input(
                "Crop Sharpen Radius",
                "seg_crop_sharpen_radius",
                default=0,
                min_value=0,
            )
            sm.number_input(
                "Crop Smooth Radius",
                "seg_crop_smooth_radius",
                default=0,
                min_value=0,
            )
            sm.number_input(
                "Crop Tile Norm Blocksize",
                "seg_crop_tile_norm_blocksize",
                default=0,
                min_value=0,
            )


def render_filtering_settings(params: dict):
    """Render object filtering settings."""
    section("Post-Segmentation Object Filtering")

    filter_cols = st.columns(4)

    with filter_cols[0]:
        sm.number_input(
            "Min Z Slices",
            "seg_min_z_slices",
            default=4,
            min_value=1,
        )

    with filter_cols[1]:
        sm.number_input(
            "Min Object Volume",
            "seg_min_object_volume",
            default=5000,
            min_value=1,
        )


def render_performance_settings(params: dict):
    """Render performance and I/O settings."""
    section("Performance and I/O Settings")

    # GPU setting for Cellpose model (main GPU toggle)
    sm.checkbox(
        "Use GPU for Segmentation",
        "seg_use_gpu",
        default=True,
        help="Enable GPU acceleration for Cellpose model. Requires CUDA-compatible GPU.",
    )

    if sm.get("seg_use_gpu"):
        from bfs2.utils.gpu_scheduler import detect_gpus

        gpus = detect_gpus()
        if gpus:
            gpu_labels = [f"GPU {gid}: {name} ({mem // (1024**3)} GB)" for gid, name, mem in gpus]
            gpu_id_by_label = {label: gid for label, (gid, _, _) in zip(gpu_labels, gpus, strict=False)}

            # Restore saved selection — default to ALL detected GPUs if no preference saved
            all_gpu_ids_str = ",".join(str(gid) for gid, _, _ in gpus)
            saved_ids_str = str(
                get_param(params, "seg_gpu_devices", get_param(params, "seg_gpu_device", all_gpu_ids_str))
            )
            saved_ids = {int(x.strip()) for x in saved_ids_str.split(",") if x.strip().isdigit()}
            default_labels = [lbl for lbl, gid in gpu_id_by_label.items() if gid in saved_ids]
            if not default_labels:
                default_labels = list(gpu_labels)  # Select all GPUs by default

            # Delete key before create to avoid key/default conflict
            _seg_gpu_sel = default_labels
            if "seg_gpu_devices_select" in st.session_state:
                _ss_val = st.session_state["seg_gpu_devices_select"]
                if isinstance(_ss_val, list):
                    _valid = [v for v in _ss_val if v in gpu_labels]
                    if _valid:
                        _seg_gpu_sel = _valid
                try:
                    del st.session_state["seg_gpu_devices_select"]
                except Exception:
                    pass

            def _on_seg_gpu_change():
                _sel = st.session_state.get("seg_gpu_devices_select", [])
                _ids = sorted(gpu_id_by_label[lbl] for lbl in _sel) if _sel else [gpus[0][0]]
                _new_str = ",".join(str(i) for i in _ids)
                _saved = str(get_param(get_params(), "seg_gpu_devices", ""))
                if _new_str != _saved:
                    set_param("seg_gpu_devices", _new_str, save=True)
                if _ids[0] != int(get_param(get_params(), "seg_gpu_device", 0)):
                    set_param("seg_gpu_device", _ids[0], save=True)

            st.multiselect(
                "GPU Devices",
                options=gpu_labels,
                default=_seg_gpu_sel,
                key="seg_gpu_devices_select",
                on_change=_on_seg_gpu_change,
                help="Select one or more GPUs for segmentation",
            )
        else:
            st.info("No GPU detected. Segmentation will use CPU.")

        sm.number_input(
            "GPU Slots Per Device",
            "seg_gpu_slots_per_device",
            default=1,
            min_value=1,
            max_value=16,
            help="Max in-flight segmentation jobs per GPU.",
        )

        sm.checkbox(
            "Auto-Tune GPU Slots",
            "seg_gpu_auto_tune",
            default=True,
            help="Automatically cap slots per GPU based on available VRAM.",
        )

        sm.checkbox(
            "Use BFloat16 Model Weights",
            "seg_use_bfloat16",
            default=False,
            help=(
                "Run the PyTorch Cellpose network in bfloat16 when TensorRT is not used: about 2x faster "
                "and half the weight VRAM, but its masks differ from fp32 and TensorRT ones on dim "
                "stacks. Default OFF so PyTorch and TensorRT runs give the same masks. "
                "TensorRT engines are always built from the fp32 checkpoint."
            ),
        )

        sm.checkbox(
            "Use TensorRT Optimization",
            "seg_use_tensorrt",
            default=True,
            help=(
                "Build a TensorRT engine for ~1.7-2.2x faster Cellpose inference. "
                "First run exports ONNX and builds engine (~2 min), "
                "cached as .plan file for instant loading on subsequent runs. "
                "On by default; without tensorrt or a CUDA GPU the run uses plain PyTorch."
            ),
        )

        sm.checkbox(
            "TensorRT Exact Mode (match PyTorch on raw stacks)",
            "seg_tensorrt_exact",
            default=False,
            help=(
                "Only with TensorRT on, and only for the dino models (cpdino, cpdino-vitb). "
                "Off (fast, default): an fp16 engine. On dim raw (not denoised) stacks DINOv3's very large "
                "activations exceed fp16's precision, which can shift borderline nuclei (1-2 per scene in "
                "tests), so object counts can differ from PyTorch. "
                "On: an exact engine (fp32 with fp16 attention) whose object counts match PyTorch fp32, at "
                "about +69% segmentation time for cpdino and +23% for cpdino-vitb. "
                "Denoised stacks match PyTorch either way; cpsam engines match at full speed regardless."
            ),
        )

        sm.selectbox(
            "Cellpose Tile Grid (3D flows)",
            "seg_tile_grid",
            options=list(TILE_GRIDS),
            default="anchored",
            help=(
                "'anchored' (default) is translation-equivariant; 'cellpose' reproduces the masks of earlier BFS "
                "releases. 'cellpose' segments the ROI crop on its own, so where the crop is cut changes the result "
                "and the same nucleus can segment slightly differently from one timepoint to the next. 'anchored' "
                "tiles the crop on a fixed lattice at absolute coordinates, with whole-volume statistics and "
                "pixel-unit flow following, so content that moves with its crop gets "
                "the same masks, at about the same cost. Anchored changes the masks compared with 'cellpose'."
            ),
        )

        halo_allowed = drop_halo_unless_anchored(st.session_state, set_param)
        sm.checkbox(
            "Anchored: crop-independent halo",
            "seg_tile_grid_halo",
            default=False,
            disabled=not halo_allowed,
            help=(
                "Anchored only. Segments the ROI grown by a 64-voxel halo, every lattice tile reading real image "
                "context from the whole volume, so the masks inside the ROI do not depend on where the ROI is cut. "
                "Costs about 3x the network time."
            ),
        )

        sm.checkbox(
            "Generate Performance Report",
            "seg_generate_performance_report",
            default=False,
            help=(
                "Save per-step timing CSV after segmentation completes. "
                "Use to compare runtimes across models, TRT vs PyTorch, "
                "and different tuning settings."
            ),
        )

    # Debug Configuration
    with st.expander("Debug Configuration"):
        sm.checkbox("Verbose Logging", "seg_verbose_logging", default=True)

        st.caption("Debug Output")

        sm.checkbox(
            "Save Preprocessed Crops",
            "seg_save_preprocess_crops",
            default=False,
            help="Save preprocessed image crops for debugging",
        )

        sm.checkbox(
            "Save Preprocessed Segmentation Crops",
            "seg_save_preprocess_seg_crops",
            default=False,
            help="Save segmentation masks at preprocessed crop resolution",
        )


def render_structure_segmentation_settings(params: dict):
    """Render structure (organelle) segmentation settings: Nellie, MegaSeg or SubCellSeg."""
    section("Structure Segmentation")
    st.caption(
        "Organelle-level segmentation with Nellie, MegaSeg or SubCellSeg (runs alongside Cellpose nuclei/cell "
        "segmentation)"
    )
    # The standalone run's job, drawn here beside its button: a page-level panel would render after
    # this tab and repeat the summary the button's own run has just drawn.
    render_job_panel(STRUCTURE_JOB, Path(get_state("project_root", "project")), label="structure segmentation")

    sm.checkbox(
        "Enable Structure Segmentation",
        "seg_structure_enable",
        default=False,
        help="Run structure segmentation (Nellie, MegaSeg or SubCellSeg) in addition to Cellpose nuclei/cell "
        "segmentation.",
    )

    if not sm.get("seg_structure_enable"):
        return

    sm.selectbox(
        "Structure Segmentation Model",
        "seg_structure_model",
        options=["nellie", "megaseg", "subcellseg"],
        default="nellie",
        help=(
            "nellie: Frangi multi-scale organelle/branch segmentation (instance labels, optional tracking). "
            "megaseg: CytoDL semantic structure segmentation from your own MegaSeg checkpoint. "
            "subcellseg: SubCellSeg, the improved successor of MegaSeg — one model trained on 13 tagged "
            "structures; its released weights download on first use. Both semantic engines save a binary "
            "mask per channel, which the features step measures within each cell and nucleus."
        ),
    )

    # Input source selection
    input_sources = [
        "Raw (no preprocessing)",
        "Raw Denoised",
        "Raw + Attenuation Corrected",
        "Raw + Attenuation + Denoised",
        "Fixed Offset Corrected",
        "Fixed Offset Corrected Denoised",
        "Fixed Offset + Attenuation Corrected",
        "Fixed Offset + Attenuation + Denoised",
        "Black Ref Subtracted",
        "Black Ref Subtracted Denoised",
        "Black Ref + Attenuation Corrected",
        "Black Ref + Attenuation + Denoised",
    ]

    sm.selectbox(
        "Structure Segmentation Input Source",
        "seg_structure_input_source",
        options=input_sources,
        default="Raw (no preprocessing)",
        help="Select which preprocessed images to use for structure segmentation",
    )

    from bfs2.segmentation.structure_segmentation import channel_name_maps, parse_structure_channels

    idx_to_name, _ = channel_name_maps(params)
    channel_options = sorted(idx_to_name) or [0]
    for c in channel_options:
        idx_to_name.setdefault(c, f"C{c}")

    # Multiselect displays channel NAMES. Disambiguate any duplicate names with a
    # "(C<idx>)" suffix so each option is unique and resolvable back to an index.
    _seen: dict[str, int] = {}
    name_by_idx: dict[int, str] = {}
    for c in channel_options:
        nm = idx_to_name[c]
        if nm in _seen:
            nm = f"{nm} (C{c})"
        _seen[idx_to_name[c]] = c
        name_by_idx[c] = nm
    name_options = [name_by_idx[c] for c in channel_options]

    current_channels = [c for c in parse_structure_channels(params) if c in channel_options]
    if not current_channels:
        current_channels = [channel_options[0]]
    current_names = [name_by_idx[c] for c in current_channels]

    sm.multiselect(
        "Structure Channels",
        "seg_structure_channels",
        options=name_options,
        default=current_names,
        help="Select one or more FL channels by name — one structure mask is produced per channel.",
    )

    sm.selectbox(
        "Remove Debris Outside",
        "seg_structure_debris_filter",
        options=["cell", "nuclei", "none"],
        default="cell",
        help="Drop structure objects that touch no cell (or nucleus) before the masks are saved, so they never "
        "reach tracking or features: outside every compartment they are almost always debris. Objects partly "
        "inside are kept. Use nuclei for datasets without a cell segmentation, none to keep everything. Uses "
        "the Cellpose masks already in the project; with no masks, or masks from several segmentation runs, "
        "it is skipped with a warning.",
    )

    # ---- SubCellSeg / MegaSeg settings (semantic engines) ----
    structure_model = sm.get("seg_structure_model") or "nellie"
    if structure_model == "subcellseg":
        with st.expander("SubCellSeg Settings", expanded=True):
            sm.text_input(
                "SubCellSeg Weights",
                "subcellseg_model_path",
                default="models/subcellseg",
                help="A folder or a weights file. A folder holding one weights file uses it; one holding none gets "
                "the released weights (subcellseg_v1.pt, ~65 MB) downloaded on first use. To use a model fine-tuned with `subcellseg finetune`, point this at "
                "its checkpoints/best.ckpt (or at the finetune output folder).",
            )
            sm.number_input(
                "Structure Probability Threshold",
                "subcellseg_threshold",
                default=0.5,
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                format="%.2f",
                help="A voxel is structure when its probability is at least this. 0.5 gives the masks behind the "
                "paper's results; lower it to grow faint structures, raise it to shrink them.",
            )
            sm.number_input(
                "Minimum Object Volume (um3)",
                "subcellseg_min_volume_um3",
                default=0.0,
                min_value=0.0,
                step=0.05,
                format="%.3f",
                help="Remove connected structure objects smaller than this before the mask is saved. 0 keeps "
                "everything, as `subcellseg predict` does; small real objects such as nuclear pores are only a "
                "few voxels.",
            )
            sm.number_input(
                "Sliding Window Overlap",
                "subcellseg_overlap",
                default=0.3,
                min_value=0.0,
                max_value=0.75,
                step=0.05,
                format="%.2f",
                help="Overlap between 32x128x128 inference patches. 0.3 is the paper's setting.",
            )
            sm.number_input(
                "Sliding Window Batch Size",
                "subcellseg_sw_batch_size",
                default=4,
                min_value=1,
                max_value=32,
                step=1,
                help="Patches per forward pass. Lower it if the GPU runs out of memory.",
            )
    if structure_model == "megaseg":
        with st.expander("MegaSeg Settings", expanded=True):
            sm.text_input(
                "MegaSeg Model Path",
                "megaseg_model_path",
                default="models/megaseg",
                help="Directory containing the MegaSeg CytoDL checkpoint (last.ckpt) or a direct .ckpt path.",
            )
            sm.number_input(
                "Structure Probability Threshold",
                "megaseg_threshold",
                default=0.5,
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                format="%.2f",
                help="Sigmoid probability cutoff for the binary structure mask. MegaSeg's probabilities sit near 0 "
                "and 1, so this barely changes the mask (Tom20: 0.3-0.6 moved total volume under 7%); tune the "
                "minimum object volume below instead.",
            )
            sm.number_input(
                "Minimum Object Volume (um3)",
                "megaseg_min_volume_um3",
                default=0.1,
                min_value=0.0,
                step=0.05,
                format="%.3f",
                help="Remove connected structure objects smaller than this before the mask is saved (0 keeps "
                "every speck). The threshold above barely changes MegaSeg's output; this floor removes the 1-25 "
                "voxel specks. See docs/nellie_structure_tuning.md.",
            )
            sm.selectbox(
                "MegaSeg Device",
                "seg_nellie_device",
                options=["auto", "cpu", "gpu"],
                default="auto",
                help="Execution device for MegaSeg inference (shares the structure-segmentation device setting).",
            )
            sm.number_input(
                "Sliding Window Overlap",
                "megaseg_overlap",
                default=0.25,
                min_value=0.0,
                max_value=0.5,
                step=0.05,
                format="%.2f",
                help="Overlap ratio between inference tiles (higher = smoother but slower).",
            )
            sm.number_input(
                "Sliding Window Batch Size",
                "megaseg_sw_batch_size",
                default=1,
                min_value=1,
                max_value=16,
                step=1,
                help="Number of tiles processed per forward pass.",
            )
            sm.text_input(
                "ROI Size Override (Z,Y,X)",
                "megaseg_roi_size",
                default="",
                help="Optional patch size override, e.g. '32,128,128'. Blank uses the checkpoint value.",
            )
    if structure_model in ("megaseg", "subcellseg"):
        st.info(
            "Structure masks are saved to `segmented/<input folder>_<engine>/<scene>/` "
            f"(e.g. `BROffsetCorrected_AttenuationCorrected_Denoised_Crop_{structure_model}`), named after the "
            "FL channel they were segmented from. The features step measures them within each "
            "cell and nucleus, and writes one row per structure object to a separate table."
        )
        if st.button("Run Structure Segmentation", key="run_structure_seg", type="primary") or pressed_by_assistant(
            "run_structure_seg"
        ):
            from bfs2.utils.stop_flag import clear_stop

            from ..params import batch_update_params
            from ..widget_collectors import collect_segment_widgets

            _project_root = Path(get_state("project_root", "project"))
            widget_values = collect_segment_widgets()
            batch_update_params(widget_values, save=True, backup=True)
            clear_stop(_project_root)
            run_structure_segmentation_action(params)
        return

    st.info(
        "Nellie runs multi-scale Frangi filtering, adaptive labelling, and skeletonization. "
        "Organelle instance labels go to `segmented/<input>_nellie_organelle/`, branch skeleton "
        "labels to `segmented/<input>_nellie_branch/`; the features step measures both."
    )
    sm.checkbox(
        "Track organelles over time",
        "seg_nellie_track",
        default=False,
        help=(
            "Links each scene's organelles and branches from timepoint to timepoint by voxel overlap. "
            "A track is an organelle lineage: a piece that splits off keeps its parent's id, a merge keeps "
            "the larger one's. Objects that overlap nothing link by nearest centroid, also across short "
            "dropouts. Writes tracked/<masks>_tracked/<scene>_C<ch>/ like nuclei tracking: *_tracked.tif, "
            "object_id_to_track_id.csv (joins tracks to the structure feature tables) and track_events.csv "
            "(predecessor, events, speed/acceleration/directionality in µm/min). About 0.6 s per timepoint."
        ),
    )
    if sm.get("seg_nellie_track"):
        try:
            _frame_min = float(get_param(params, "frame_interval_min", "") or 0)
        except (TypeError, ValueError):
            _frame_min = 0.0
        if _frame_min > 0:
            st.caption(f"Frame interval: {_frame_min * 60:.3g} s ({_frame_min:.4g} min), from Load Data.")
        else:
            st.warning(
                "No frame interval: tracking needs it to turn the speed limit (µm/min) into a distance per "
                "frame and will be skipped. Load the raw file on Load Data (it reads the interval from the "
                "metadata) or enter it there."
            )
        col_vol, col_speed, col_gap, col_overlap = st.columns(4)
        with col_vol:
            sm.number_input(
                "Min tracked volume (µm³)",
                "seg_nellie_track_min_volume_um3",
                default=0.1,
                min_value=0.0,
                step=0.05,
                format="%.3f",
                help="Objects smaller than this are not tracked: per-frame segmentation flickers at that size "
                "and each speck would start its own track.",
            )
        with col_speed:
            sm.number_input(
                "Max speed (µm/min)",
                "seg_nellie_track_max_speed_um_min",
                default=15.0,
                min_value=0.0,
                step=1.0,
                format="%.2f",
                help="Fastest movement allowed when linking an object that overlaps nothing in the previous "
                "frame. Times the frame interval gives the allowed distance per frame (per frames skipped "
                "for a gap). 0 links by overlap only (no gap closing)."
                + (f" Now: {15.0 * _frame_min:.3g} µm per frame at the default." if _frame_min > 0 else ""),
            )
        with col_gap:
            sm.number_input(
                "Max gap (frames)",
                "seg_nellie_track_max_gap",
                default=1,
                min_value=0,
                max_value=5,
                step=1,
                help="How many frames an object may vanish for (per-frame segmentation drops small organelles) "
                "and still keep its track. 0 disables gap closing.",
            )
        with col_overlap:
            sm.number_input(
                "Min overlap fraction",
                "seg_nellie_track_min_overlap_frac",
                default=0.0,
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                format="%.2f",
                help="An overlap links two objects only when it covers at least this fraction of the smaller "
                "one, so a sliver of contact cannot carry a track. 0 = any contact.",
            )
    sm.checkbox(
        "Export Nellie features",
        "seg_nellie_features",
        default=False,
        help=(
            "Runs Nellie's hierarchical feature extraction on every timepoint and saves its organelle, "
            "branch and image tables (branch length, thickness, tortuosity, ...); the features step "
            "collects them into features_nellie_<level>.csv. Adds ~9 s per timepoint."
        ),
    )

    with st.expander("Nellie General & Performance", expanded=False):
        sm.selectbox(
            "Nellie Device",
            "seg_nellie_device",
            options=["auto", "cpu", "gpu"],
            default="auto",
            help="Execution backend for Nellie. Use 'auto' unless you need to force CPU for stability or GPU for debugging backend selection.",
        )

        sm.text_input(
            "Nellie Workers",
            "seg_nellie_workers",
            default="1",
            help="Timepoints segmented at once, each in its own process: a number, or 'auto' (sized from CPU cores "
            "and ~8 GB of RAM per worker). Keep 1 on a GPU: the GPU steps queue, and 8 workers ran no faster than 1 "
            "on Tom20. Raise it when Nellie runs on the CPU.",
        )

        sm.checkbox(
            "Low Memory Mode",
            "seg_nellie_low_memory",
            default=False,
            help="Reduce peak memory usage by preferring chunked or more conservative Nellie execution paths. Usually slower, but safer for large Z-stacks.",
        )

        sm.number_input(
            "Max Chunk Voxels",
            "seg_nellie_max_chunk_voxels",
            default=1_000_000,
            min_value=1_000,
            step=100_000,
            help="Target maximum voxels per chunk for Nellie's low-memory paths. Lower values reduce memory pressure but increase overhead.",
        )

    with st.expander("Nellie Frangi Filter", expanded=False):
        sm.checkbox(
            "Aggressively Remove Bounding-Box Edges",
            "seg_nellie_filter_remove_edges",
            default=False,
            help="Zero out edge responses more aggressively. Useful if the filter is hallucinating structure at crop borders; harmful if real structures touch the image edge.",
        )

        fr_col1, fr_col2 = st.columns(2)
        with fr_col1:
            sm.number_input(
                "Min Radius (um)",
                "seg_nellie_filter_min_radius_um",
                default=0.25,
                min_value=0.01,
                step=0.05,
                format="%.4f",
                help="Smallest structure radius the Frangi filter should enhance. Raise this when tiny speckle/noise is being segmented as organelles.",
            )

            sm.number_input(
                "Alpha Sq",
                "seg_nellie_filter_alpha_sq",
                default=0.5,
                min_value=0.0001,
                step=0.05,
                format="%.4f",
                help="Frangi blobness sensitivity. Lower values can make the filter more selective; higher values can admit more rounded or ambiguous structures.",
            )

            sm.text_input(
                "Frobenius Threshold Override",
                "seg_nellie_filter_frob_thresh",
                default="",
                help="Optional manual Frobenius norm threshold. Leave blank to let Nellie estimate it automatically from the image.",
            )

            sm.number_input(
                "Max Threshold Samples",
                "seg_nellie_filter_max_threshold_samples",
                default=1_000_000,
                min_value=1_000,
                step=100_000,
                help="Maximum samples used when estimating filter thresholds on very large arrays. Lower values are faster but noisier; higher values are more stable but cost more time.",
            )

        with fr_col2:
            sm.number_input(
                "Max Radius (um)",
                "seg_nellie_filter_max_radius_um",
                default=1.75,
                min_value=0.01,
                step=0.05,
                format="%.4f",
                help="Largest structure radius the Frangi filter enhances. The main lever when dim stretches split one "
                "mitochondrion into pieces: larger bridges dim necks but merges touching neighbours and adds halo. "
                "Tom20: 1.0 (Nellie plugin) split 22%, 1.75 (default) 13%, 2.0 12% with more merging. "
                "See docs/nellie_structure_tuning.md.",
            )

            sm.number_input(
                "Beta Sq",
                "seg_nellie_filter_beta_sq",
                default=0.5,
                min_value=0.0001,
                step=0.05,
                format="%.4f",
                help="Frangi plate-likeness sensitivity. Adjust this when the filter is under- or over-emphasizing planar structures relative to tubular ones.",
            )

            sm.number_input(
                "Frobenius Threshold Division",
                "seg_nellie_filter_frob_thresh_division",
                default=4.0,
                min_value=0.0,
                step=0.5,
                format="%.4f",
                help="Divides Nellie's auto-estimated Frobenius threshold. Higher keeps dimmer structure (and "
                "some halo); 0 turns the threshold off. See docs/nellie_structure_tuning.md.",
            )

    with st.expander("Nellie Labelling", expanded=False):
        lab_col1, lab_col2 = st.columns(2)
        with lab_col1:
            sm.text_input(
                "Label Threshold Override",
                "seg_nellie_label_threshold",
                default="",
                help="Despite the name, a raw-INTENSITY pre-mask: voxels below it are zeroed before Nellie picks its "
                "own automatic cutoff on the filtered image. It can only remove voxels, never recover dim structure. "
                "Leave blank unless bright background texture is being segmented.",
            )

            sm.text_input(
                "Label Chunk Z",
                "seg_nellie_label_chunk_z",
                default="",
                help="Optional Z-slab size for chunked labelling. Leave blank to process the whole volume, or set a value to reduce memory usage on large stacks.",
            )

            sm.number_input(
                "Minimum Label Radius (um)",
                "seg_nellie_label_min_radius_um",
                default=0.25,
                min_value=0.01,
                step=0.05,
                format="%.4f",
                help="Removes connected components smaller than a sphere of this radius, but BEFORE Nellie's final "
                "boundary smoothing, which shrinks objects, so specks below it survive (Tom20: lowering 0.25 to "
                "0.15 changed nothing). Increase it to suppress larger speckle.",
            )

            sm.number_input(
                "Minimum Object Volume (um3)",
                "seg_nellie_min_volume_um3",
                default=0.1,
                min_value=0.0,
                step=0.05,
                format="%.3f",
                help="Drop organelle and branch objects smaller than this before the masks are saved (3-D "
                "images only; 0 keeps every speck). This is the working speck filter: Minimum Label Radius runs before Nellie's final "
                "smoothing. Keep it at or above the tracking floor so every saved object can be tracked. Tom20: "
                "0.1 removes 10-13% of organelles, ~0.1% of the volume.",
            )

            sm.number_input(
                "Histogram Bins",
                "seg_nellie_label_histogram_nbins",
                default=256,
                min_value=16,
                step=16,
                help="Number of histogram bins used for threshold estimation. More bins can improve threshold precision but may be noisier on small datasets.",
            )

        with lab_col2:
            sm.checkbox(
                "Use Otsu Intensity Threshold",
                "seg_nellie_label_otsu_thresh_intensity",
                default=False,
                help="Mask the image at an automatic (Otsu) intensity cutoff before Nellie's own threshold. Like the "
                "override above it can only remove voxels: try it when background is segmented, not when "
                "structure is missing.",
            )

            sm.number_input(
                "Flush Interval",
                "seg_nellie_label_flush_interval",
                default=1,
                min_value=1,
                step=1,
                help="How often Nellie flushes label memmaps to disk. Higher values can be faster but increase the amount of dirty in-memory state.",
            )

            sm.number_input(
                "Threshold Sampling Pixels",
                "seg_nellie_label_threshold_sampling_pixels",
                default=1_000_000,
                min_value=1_000,
                step=100_000,
                help="Maximum number of pixels sampled when estimating label thresholds. Lower values are faster; higher values make threshold estimates more stable on heterogeneous volumes.",
            )

    with st.expander("Nellie Networking / Skeleton", expanded=False):
        net_col1, net_col2 = st.columns(2)
        with net_col1:
            sm.number_input(
                "Network Min Radius (um)",
                "seg_nellie_network_min_radius_um",
                default=0.20,
                min_value=0.01,
                step=0.05,
                format="%.4f",
                help="Minimum radius assumed during branch/skeleton analysis. Raise this if branching is too noisy or fragmented.",
            )
        with net_col2:
            sm.number_input(
                "Network Max Radius (um)",
                "seg_nellie_network_max_radius_um",
                default=1.0,
                min_value=0.01,
                step=0.05,
                format="%.4f",
                help="Maximum radius assumed during branch/skeleton analysis. Increase this when thick branches are being split or under-connected.",
            )

    st.caption(
        "Tuning guidance: start with input source/channel, then adjust filter min/max radius to match organelle size. "
        "Use label min radius and threshold controls to suppress false positives, and network radius controls only if branch outputs look over- or under-connected."
    )

    if st.button("Run Structure Segmentation", key="run_structure_seg", type="primary") or pressed_by_assistant(
        "run_structure_seg"
    ):
        from bfs2.utils.stop_flag import clear_stop

        from ..params import batch_update_params
        from ..widget_collectors import collect_segment_widgets

        _project_root = Path(get_state("project_root", "project"))
        widget_values = collect_segment_widgets()
        batch_update_params(widget_values, save=True, backup=True)
        clear_stop(_project_root)
        run_structure_segmentation_action(params)


def run_structure_segmentation_action(params: dict):
    """Run ONLY structure segmentation (Nellie / MegaSeg / SubCellSeg), skipping Cellpose.

    Multi-channel, written to ``segmented/<input folder>_<engine>/<scene>``, and
    (for MegaSeg and SubCellSeg) round-robin across all selected GPUs. The inputs are
    resolved here, on the script thread; the scene loop runs as the project's
    ``structure_segmentation`` background job, so opening another page or reloading
    does not stop it, and the page re-attaches to it on its next render.
    """
    from bfs2.segmentation.structure_segmentation import parse_structure_channels, structure_output_dirs
    from bfs2.utils.gpu_scheduler import resolve_gpu_devices

    params = get_params()
    project_root = Path(get_state("project_root", "project"))
    structure_model = (get_param(params, "seg_structure_model", "nellie") or "nellie").strip().lower()
    channels = parse_structure_channels(params)
    if not channels:
        st.error("No structure channels selected. Choose one or more FL channels in the Structure tab.")
        return

    # Resolve structure input folder name
    structure_source = get_param(params, "seg_structure_input_source", "Raw (no preprocessing)")
    structure_folder = PREPROC_SOURCE_FOLDERS.get(structure_source, "Raw")
    crop_enabled = str(get_param(params, "crop_enabled", "false")).lower() == "true"
    use_cropped = str(get_param(params, "seg_use_cropped", "false")).lower() == "true" or crop_enabled
    folder_name = f"{structure_folder}_Crop" if use_cropped else structure_folder

    # Collect structure input roots (single-file and batch layouts) + project roots.
    input_roots: list[tuple[Path, Path]] = []  # (structure_input_root, project_root)
    single_dir = project_root / "preprocessed" / folder_name
    if not single_dir.exists() and use_cropped:
        single_dir = project_root / "preprocessed" / structure_folder
    if single_dir.exists():
        input_roots.append((single_dir, project_root))
    else:
        for file_dir in sorted(project_root.iterdir()):
            if not file_dir.is_dir() or file_dir.name.startswith((".", "_")):
                continue
            candidate = file_dir / "preprocessed" / folder_name
            if not candidate.exists() and use_cropped:
                candidate = file_dir / "preprocessed" / structure_folder
            if candidate.exists():
                input_roots.append((candidate, file_dir))

    if not input_roots:
        st.error(f"Structure input not found: preprocessed/{folder_name}")
        return

    use_gpu = str(get_param(params, "seg_use_gpu", "true")).lower() == "true"
    gpu_devices = resolve_gpu_devices(
        get_param(params, "seg_gpu_devices", "auto") or "auto", fallback=0, use_gpu=use_gpu
    )
    try:
        slots = int(get_param(params, "seg_gpu_slots_per_device", 1) or 1)
    except (TypeError, ValueError):
        slots = 1
    megaseg_model_path = get_param(params, "megaseg_model_path", "models/megaseg") or "models/megaseg"

    if active_job("segmentation", project_root) is not None:
        st.warning("Segmentation is running for this project; run structure segmentation when it finishes.")
        return

    # Build per-scene work items.
    scenes: list[tuple[Path, list[Path], str]] = []  # (scene_input_dir, output_dirs, label)
    for in_root, proj_root in input_roots:
        scene_dirs = sorted(d for d in in_root.iterdir() if d.is_dir()) or [in_root]
        for scene_dir in scene_dirs:
            scene_name = scene_dir.name if scene_dir != in_root else "default"
            out_dirs = list(structure_output_dirs(scene_dir, structure_model).values())
            scenes.append((scene_dir, out_dirs, f"{proj_root.name}/{scene_name}"))

    # A copy: the run uses the settings of the click, whatever the page changes meanwhile.
    run_params = dict(params)

    def _worker(job: JobState) -> dict:
        return _structure_segmentation_worker(
            job,
            scenes,
            project_root=project_root,
            method=structure_model,
            channels=channels,
            params=run_params,
            gpu_devices=gpu_devices,
            slots=slots,
            use_gpu=use_gpu,
            megaseg_model_path=megaseg_model_path,
        )

    start_or_attach(
        STRUCTURE_JOB,
        project_root,
        _worker,
        on_complete=None,
        render_summary=_render_structure_segmentation_summary,
        label="structure segmentation",
    )


def _structure_segmentation_worker(
    job: JobState,
    scenes: list[tuple[Path, list[Path], str]],
    *,
    project_root: Path,
    method: str,
    channels: list[int],
    params: dict,
    gpu_devices: list[int],
    slots: int,
    use_gpu: bool,
    megaseg_model_path: str,
) -> dict:
    """The structure-segmentation scene loop. Runs on the job thread, so it reports through ``job``, never ``st.*``.

    A stop (the page's Stop Processing button or the project's stop flag) takes effect
    between scenes; a scene that fails is logged and the loop goes on. A run in which
    nothing succeeded raises, so the job ends as failed rather than completed.
    """
    from bfs2.segmentation.structure_segmentation import run_structure_segmentation_batch

    processed = failed = 0
    job.update(total=len(scenes), completed=0, current="Running structure segmentation...")
    for j, (scene_dir, out_dirs, label) in enumerate(scenes):
        if job.stop_requested or is_stop_requested(project_root):
            job.log("warning", f"Stopped before {label} ({j}/{len(scenes)} scenes done)")
            return {"processed": processed, "failed": failed, "stopped": True}
        job.update(current=f"{label}: {method}")
        job.log("info", f"{label}: {method} on channels {channels} -> {', '.join(map(str, out_dirs))}")
        try:
            res = run_structure_segmentation_batch(
                structure_input_dir=scene_dir,
                method=method,
                channels=channels,
                params=params,
                gpu_devices=gpu_devices,
                slots_per_device=slots,
                use_gpu=use_gpu,
                megaseg_model_path=megaseg_model_path,
            )
            processed += res["processed"]
            failed += res["failed"]
        except Exception as e:
            failed += 1
            job.log("warning", f"Failed: {label}: {e}")
        job.update(completed=j + 1, current=f"Scene {j + 1}/{len(scenes)}")
    if failed and not processed:
        # Nothing succeeded: end the job as failed, so the sidebar and the assistant do not report success.
        raise RuntimeError(f"no masks produced; all {failed} item(s) failed (see the messages above and the log)")
    return {"processed": processed, "failed": failed}


def _render_structure_segmentation_summary(job: JobState) -> None:
    processed = job.result.get("processed", 0)
    failed = job.result.get("failed", 0)
    if job.result.get("stopped"):
        st.warning(f"Structure segmentation stopped: {processed} mask(s), {failed} failed")
    elif processed > 0:
        st.success(f"Structure segmentation complete: {processed} mask(s), {failed} failed")
    else:
        st.error("No masks produced for structure segmentation")


def drop_halo_unless_anchored(session_state: Any, set_param_fn: Callable[..., Any]) -> bool:
    """Whether the halo checkbox applies (seg_tile_grid is anchored). If not, clear a ticked halo first: the halo is an
    anchored-only option, so a stale tick left from an anchored run would make every cellpose run refuse to start."""
    allowed = session_state.get("seg_tile_grid") == "anchored"
    if not allowed and str(session_state.get("seg_tile_grid_halo", "")).lower() in ("true", "1"):
        session_state["seg_tile_grid_halo"] = False
        set_param_fn("seg_tile_grid_halo", "False", save=True)
    return allowed


def run_segmentation_action(params: dict):
    """Run segmentation with current parameters."""
    from bfs2.api import run_segmentation
    from bfs2.segmentation.band_run3d import tile_grid_halo_of, tile_grid_of
    from bfs2.segmentation.memfix import parse_ram_gb
    from bfs2.types import SegmentationRequest, as_literal

    from ..params import batch_update_params, reload_params_from_csv
    from ..stage_context import apply_force_rerun
    from ..widget_collectors import collect_segment_widgets, get_widget_param

    # A job started by an earlier script run (one that a reload or a second
    # click tore down) is still the run in progress: attach to it rather than
    # start a second loop over the same scenes on the same GPU.
    active = active_job("segmentation", Path(get_state("project_root", "project")))
    if active is not None:
        st.warning("Segmentation is already running for this project; attaching to it.")
        attach_to_job(active, st.progress(active.progress(), text=active.current or "Running..."), label="segmentation")
        return
    # Here, not only at the Segment page's button: the Pipeline page calls this action too, and a
    # segmentation run with structure segmentation on writes to the standalone structure job's folders.
    if active_job(STRUCTURE_JOB, Path(get_state("project_root", "project"))) is not None:
        st.warning("Structure segmentation is running for this project; run segmentation when it finishes.")
        return

    # Step 1: Collect all widget values from session_state and save to CSV atomically
    # This ensures all current widget values are persisted before building the Request.
    # Called from the Pipeline page the collectors run under widgets_offscreen(), so
    # they read the saved params instead of this page's stale widget mirrors.
    widget_values = collect_segment_widgets()
    batch_update_params(widget_values, save=True, backup=True)

    # Step 2: Re-read the CSV, don't trust the session cache. get_params() returns
    # st.session_state["params"], which can be stale for keys this page never
    # writes: collect_segment_widgets() covers no crop_* key, so a crop_enabled
    # changed elsewhere (Load Data in another session, a headless run, an imported
    # params CSV) is still the old value in the cache — and the input path below
    # picks Raw_Crop vs Raw from it, so a stale read segments the wrong folder.
    # The CSV itself is safe (batch_update_params writes only the keys it was
    # given), so a fresh read is the whole fix. track.py and features.py already
    # do this; this action was the outlier.
    params = reload_params_from_csv()
    # Force Rerun All (Pipeline page) overrides seg_skip_if_exists for this run
    # only — the saved checkbox keeps whatever the user set it to.
    params = apply_force_rerun(params)
    # Snapshot: reload_params_from_csv() hands back the live session dict, and
    # the worker thread reads it through _process_single_file while this page
    # keeps rendering (and set_param-ing) — the job must use launch-time values.
    params = dict(params)

    get_param(params, "raw", "")
    project_root = Path(get_state("project_root", "project"))
    # Preprocessing outputs are in the preprocessed subfolder (e.g., preprocessed/FixedOffsetCorrected/)
    preprocessed_dir = project_root / "preprocessed"

    # Get separate input sources for nuclei and cell segmentation
    run_nuclei = get_param(params, "seg_run_nuclei", True)
    run_cyto = get_param(params, "seg_run_cyto", False)
    nuclei_input_source = resolve_seg_input_source(
        {**params, "seg_nuclei_input_source": get_widget_param(params, "seg_nuclei_input_source", AUTO_INPUT_SOURCE)}
    )
    cell_input_source = resolve_seg_input_source(
        {**params, "seg_cell_input_source": get_widget_param(params, "seg_cell_input_source", AUTO_INPUT_SOURCE)},
        "seg_cell_input_source",
    )

    # Auto-detect crop based on crop_enabled from Load Data
    crop_enabled_val = get_param(params, "crop_enabled", "false")
    crop_enabled = str(crop_enabled_val).lower() == "true"

    # Check seg_use_cropped - handle both boolean and string values
    seg_use_cropped_val = get_widget_param(params, "seg_use_cropped", False)
    if isinstance(seg_use_cropped_val, str):
        seg_use_cropped = seg_use_cropped_val.lower() == "true"
    else:
        seg_use_cropped = bool(seg_use_cropped_val)

    use_cropped = seg_use_cropped or crop_enabled

    st.caption(f"DEBUG: crop_enabled={crop_enabled}, seg_use_cropped={seg_use_cropped}, use_cropped={use_cropped}")

    folder_map = PREPROC_SOURCE_FOLDERS

    nuclei_folder_name = folder_map.get(nuclei_input_source, "Raw_Denoised")
    cell_folder_name = folder_map.get(cell_input_source, "FixedOffsetCorrected")

    # For backwards compatibility, use nuclei source as primary input_source
    folder_name = nuclei_folder_name

    # Debug: show what we're looking for
    st.caption(f"Nuclei input: '{nuclei_input_source}' -> folder: '{nuclei_folder_name}' (crop: {use_cropped})")
    if run_cyto:
        st.caption(f"Cell input: '{cell_input_source}' -> folder: '{cell_folder_name}' (crop: {use_cropped})")

    def find_image_files(directory: Path, recursive: bool = False) -> list:
        """Find image files with various extensions."""
        if not directory.exists():
            return []
        files: list[Path] = []
        # Try multiple patterns for robustness
        for pattern in ["*.tif", "*.tiff", "*.TIF", "*.TIFF"]:
            if recursive:
                files.extend(directory.glob(f"**/{pattern}"))
            else:
                files.extend(directory.glob(pattern))
        return list(set(files))  # Remove duplicates

    def find_scene_folders(directory: Path) -> list:
        """Find scene subfolders that contain TIFF files."""
        if not directory.exists():
            return []
        scene_folders = []
        for subdir in directory.iterdir():
            if subdir.is_dir():
                # Check if this subfolder contains TIFF files
                if find_image_files(subdir):
                    scene_folders.append(subdir)
        return scene_folders

    # Try crop folder first if cropping was enabled
    input_path = None
    scene_folders = []
    tried_paths = []

    def check_folder_for_images(folder_path: Path) -> tuple:
        """Check folder for images - either direct or in scene subfolders.
        Returns (input_path, scene_folders, num_files)"""
        if not folder_path.exists():
            return None, [], 0

        # First check for direct TIFF files
        files = find_image_files(folder_path)
        if files:
            return folder_path, [], len(files)

        # Check for scene subfolders containing TIFFs
        scenes = find_scene_folders(folder_path)
        if scenes:
            # Count total files across all scenes
            total_files = sum(len(find_image_files(s)) for s in scenes)
            return folder_path, scenes, total_files

        return None, [], 0

    def resolve_input_folder(folder_name: str, use_crop: bool) -> tuple:
        """Resolve folder name to input path with scene folders.
        Returns (input_path, scene_folders, actual_folder_name, tried_paths)"""
        resolved_path = None
        resolved_scenes = []
        tried = []

        if use_crop:
            crop_folder = folder_name + "_Crop"
            crop_path = preprocessed_dir / crop_folder
            tried.append(str(crop_path))
            resolved_path, resolved_scenes, num_files = check_folder_for_images(crop_path)
            if resolved_path:
                return resolved_path, resolved_scenes, crop_folder, tried

        # Fall back to non-cropped
        base_path = preprocessed_dir / folder_name
        tried.append(str(base_path))
        resolved_path, resolved_scenes, num_files = check_folder_for_images(base_path)

        if resolved_path is None and preprocessed_dir.exists():
            # Try glob pattern as last resort
            for pattern in [f"{folder_name}_Crop", folder_name, f"*{folder_name}*"]:
                matches = list(preprocessed_dir.glob(pattern))
                for match in matches:
                    if match.is_dir():
                        resolved_path, resolved_scenes, num_files = check_folder_for_images(match)
                        if resolved_path:
                            tried.append(str(match))
                            return resolved_path, resolved_scenes, match.name, tried

        return resolved_path, resolved_scenes, folder_name, tried

    # Resolve nuclei input folder
    input_path, scene_folders, actual_nuclei_folder, tried_paths = resolve_input_folder(nuclei_folder_name, use_cropped)
    if input_path:
        num_files = (
            sum(len(find_image_files(s)) for s in scene_folders) if scene_folders else len(find_image_files(input_path))
        )
        if scene_folders:
            st.info(f"Nuclei input: {actual_nuclei_folder} ({len(scene_folders)} scenes, {num_files} files)")
        else:
            st.info(f"Nuclei input: {actual_nuclei_folder} ({num_files} files)")

    # Resolve cell input folder (separate from nuclei) if running cell segmentation
    cell_input_path = None
    cell_scene_folders = []
    if run_cyto:
        cell_input_path, cell_scene_folders, actual_cell_folder, cell_tried_paths = resolve_input_folder(
            cell_folder_name, use_cropped
        )
        if cell_input_path:
            num_cell_files = (
                sum(len(find_image_files(s)) for s in cell_scene_folders)
                if cell_scene_folders
                else len(find_image_files(cell_input_path))
            )
            if cell_scene_folders:
                st.info(f"Cell input: {actual_cell_folder} ({len(cell_scene_folders)} scenes, {num_cell_files} files)")
            else:
                st.info(f"Cell input: {actual_cell_folder} ({num_cell_files} files)")
        else:
            st.warning(f"Cell input folder not found: {cell_folder_name}")
            st.caption(f"Tried paths: {cell_tried_paths}")

    # Detect Label-Free per compartment (nuclei and/or cell can independently use LF)
    _using_lf_nuclei = _is_label_free_source(nuclei_input_source)
    _using_lf_cell = _is_label_free_source(cell_input_source)
    _using_label_free = _using_lf_nuclei or _using_lf_cell

    # Auto-populate LF channel indices whenever either is missing
    # Indices are deterministic: nuclei = channel_count, cell = channel_count + 1
    if _using_label_free:
        _lf_n_check = get_param(params, "lf_nuclei_channel_index", None)
        _lf_c_check = get_param(params, "lf_cell_channel_index", None)
        if not _lf_n_check or not _lf_c_check:
            _lf_nuclei, _lf_cell = label_free_channel_indices(int(get_param(params, "channel_count", 1)))
            if not _lf_n_check:
                set_param("lf_nuclei_channel_index", str(_lf_nuclei), save=True)
            if not _lf_c_check:
                set_param("lf_cell_channel_index", str(_lf_cell), save=True)
            # Reload params after auto-populating
            params = get_params()

    # Label-free-only mode: compute per-compartment, only skip missing-input
    # error when ALL enabled compartments are using Label-Free (no FL input needed).
    _has_lf_only_nuclei = _using_lf_nuclei and input_path is None and run_nuclei
    _has_lf_only_cell = _using_lf_cell and cell_input_path is None and run_cyto
    # True only when every enabled compartment is LF-only (no FL inputs required)
    _all_enabled_are_lf = (not run_nuclei or _has_lf_only_nuclei) and (not run_cyto or _has_lf_only_cell)
    _has_lf_only = _using_label_free and _all_enabled_are_lf

    if input_path is None and not _has_lf_only:
        import logging as _early_log

        _early_log.getLogger(__name__).error(
            f"No input images found for segmentation. "
            f"folder={folder_name}, tried={tried_paths}, preprocessed_dir={preprocessed_dir}"
        )
        st.error("No input images found for segmentation")
        st.warning(f"Looking for folder: {folder_name} (or {folder_name}_Crop)")
        st.info(f"Searched in: {preprocessed_dir}")
        st.info(f"Tried paths: {tried_paths}")
        if preprocessed_dir.exists():
            available = [d.name for d in preprocessed_dir.iterdir() if d.is_dir()]
            if available:
                st.info(f"Available folders: {', '.join(available)}")

                # Suggest matching input source based on available folders
                reverse_map = PREPROC_DISPLAY_NAMES
                suggestions = []
                for folder in available:
                    # Check for exact match or _Crop suffix match
                    base_folder = folder.replace("_Crop", "")
                    if base_folder in reverse_map:
                        suggestions.append(reverse_map[base_folder])
                if suggestions:
                    st.warning(f"Try selecting one of these input sources: {', '.join(set(suggestions))}")

                # Show what files are in each folder to help debug
                for folder in available:
                    folder_path = preprocessed_dir / folder
                    all_files = list(folder_path.iterdir())[:5]  # First 5 files
                    file_names = [f.name for f in all_files]
                    st.caption(f"  {folder}: {file_names}...")
            else:
                st.warning("No preprocessed folders found. Run preprocessing first.")
        else:
            st.warning(f"Preprocessed directory does not exist: {preprocessed_dir}")
        return

    # Verify images exist - either direct or in scene subfolders
    if input_path is not None:
        if scene_folders:
            # Process each scene folder
            total_files = sum(len(find_image_files(s)) for s in scene_folders)
            st.success(f"Found {len(scene_folders)} scene(s) with {total_files} total image(s) in: {input_path.name}")
            for sf in scene_folders:
                st.caption(f"  Scene: {sf.name} ({len(find_image_files(sf))} files)")
        else:
            image_files = find_image_files(input_path)
            if not image_files:
                st.error(f"No TIFF images found in: {input_path}")
                st.info("Expected .tif or .tiff files from preprocessing step")
                # Show what's actually in the folder
                all_files = list(input_path.iterdir())[:10]
                st.caption(f"Folder contains: {[f.name for f in all_files]}")
                if not _has_lf_only:
                    return
            else:
                st.success(f"Found {len(image_files)} image(s) in: {input_path.name}")
    elif _has_lf_only:
        # Retry resolving LabelFree/ explicitly so the scene loop has real paths.
        # (Covers edge cases where nuclei_folder_name was something other than
        # "LabelFree" but every enabled compartment still resolves to LF.)
        lf_path, lf_scene_folders, _actual_lf, lf_tried = resolve_input_folder("LabelFree", use_cropped)
        if lf_path is None:
            st.error(
                "Label-free only mode selected but no LabelFree/ folder was produced "
                "by preprocessing. Re-run preprocessing with label_free_enabled=True "
                "and verify label-free dependencies are installed "
                '(`uv pip install ".[label-free]"`).'
            )
            st.caption(f"Tried paths: {lf_tried}")
            return
        input_path = lf_path
        scene_folders = lf_scene_folders
        _lf_scene_count = len(lf_scene_folders) if lf_scene_folders else 1
        st.info(
            f"Label-free only mode — processing synthetic channels from {lf_path.name}/ ({_lf_scene_count} path(s))"
        )

    # Determine channel indices — per-compartment LF swapping
    lf_nuclei_idx = get_param(params, "lf_nuclei_channel_index", None)
    lf_cell_idx = get_param(params, "lf_cell_channel_index", None)
    run_cyto = get_param(params, "seg_run_cyto", False)

    # Resolve nuclei channel: use LF virtual index when nuclei source is Label-Free
    if _using_lf_nuclei and lf_nuclei_idx is not None:
        nuclei_idx_raw = lf_nuclei_idx
        has_fluorescent = True
    else:
        # Dual nuclei mode: one segmentation pass on the synthetic merged channel.
        _merged_nuclei_idx = resolve_merged_nuclei_channel_index(params)
        if _merged_nuclei_idx is not None:
            nuclei_idx_raw = _merged_nuclei_idx
            st.info(
                f"Dual nuclei mode — segmenting the merged nuclei channel C{_merged_nuclei_idx} "
                f"(C{get_param(params, 'nuclei_channel_index', 0)} + "
                f"C{get_param(params, 'nuclei_channel_index_secondary', -1)})"
            )
        else:
            nuclei_idx_raw = get_param(params, "nuclei_channel_index", None)
        has_fluorescent = nuclei_idx_raw is not None and nuclei_idx_raw != ""

    # Resolve cell channel: use LF virtual index when cell source is Label-Free
    if _using_lf_cell and lf_cell_idx is not None:
        run_cyto = True
        has_fluorescent = True  # At least one compartment has a valid channel

    if not has_fluorescent:
        st.error("No channels configured for segmentation. Run Load Data or enable label-free.")
        return

    nuclei_idx = int(nuclei_idx_raw) if nuclei_idx_raw is not None and nuclei_idx_raw != "" else 0
    channel = get_param(params, f"ch{nuclei_idx}_name", f"C{nuclei_idx}")

    # Get cyto channel index if running cyto segmentation
    cyto_idx = None
    if run_cyto:
        if _using_lf_cell and lf_cell_idx is not None:
            cyto_idx = int(lf_cell_idx)
        else:
            cyto_idx_raw = get_param(params, "cyto_channel_index", None)
            if cyto_idx_raw is None or cyto_idx_raw == "":
                st.error("Cytoplasm channel index not set. Please run Load Data step first to configure channels.")
                return
            cyto_idx = int(cyto_idx_raw)

    # Get compartment-specific segmentation methods
    _allowed_seg_methods = {"2d_stitched", "3d_flows"}
    nuclei_method = str(get_param(params, "seg_nuclei_method", "3d_flows"))
    if nuclei_method not in _allowed_seg_methods:
        nuclei_method = "3d_flows"
    cell_method = str(get_param(params, "seg_cell_method", "3d_flows"))
    if cell_method not in _allowed_seg_methods:
        cell_method = "3d_flows"

    # Use nuclei method for folder naming (primary method)
    seg_method = nuclei_method

    # Determine the actual preprocessing folder we're using (with or without _Crop)
    actual_preproc_folder = folder_name
    if use_cropped and input_path:
        # Check if we're actually using the crop folder
        if "_Crop" in str(input_path):
            actual_preproc_folder = folder_name + "_Crop"

    # Build segmentation output folder name based on processing chain
    # Output to: project/segmented/{preproc}_{method}/{scene}/
    seg_output_folder = get_seg_folder_name(actual_preproc_folder, seg_method)
    seg_output_dir = project_root / "segmented" / seg_output_folder

    st.caption(f"Output folder: `segmented/{seg_output_folder}`")

    # Check skip existing — per-scene skip is handled later in the scene discovery loop.
    # Only show an info message here; individual scenes are skipped in the discovery loop.
    skip_existing = get_param(params, "seg_skip_if_exists", False)
    if skip_existing and seg_output_dir.exists() and any(seg_output_dir.rglob("*.tif*")):
        st.info("Skip-if-exists enabled — scenes with existing output will be skipped individually.")

    # Each scene's timepoint window is selected per scene below, by the same rule as bfs batch.
    from bfs2.segmentation.orchestrator import extract_timepoint_from_filename, files_in_timepoint_window

    dataset_df = get_state("dataset_paths")

    # Channel pattern for filtering files
    nuclei_channel_pattern = f"_C{nuclei_idx}_"
    cyto_channel_pattern = f"_C{cyto_idx}_" if cyto_idx is not None else None

    # Determine paths to process - either scene folders or the main input path
    if scene_folders:
        paths_to_process = scene_folders
    elif input_path is not None:
        paths_to_process = [input_path]
    else:
        # Should be unreachable: the earlier `input_path is None and not _has_lf_only`
        # and `_has_lf_only` branches both return before getting here. Surface loudly
        # instead of silently producing an empty work list.
        st.error(
            "No input paths resolved for segmentation. Run preprocessing first, or "
            "verify that preprocessed/ contains the expected folder for the selected "
            "input source."
        )
        return

    # Filter scene folders based on dataset_paths selection (if available).
    # Match by scene-folder name ({file_stem}_S{scene_index}) so single-scene
    # files (varied path, same scene_index) and multi-scene files (same path,
    # varied scene_index) both work.
    if scene_folders:
        selected_keys = get_selected_scene_keys(get_state("dataset_paths"))
        if selected_keys is not None:
            filtered_scenes = [sf for sf in scene_folders if sf.name in selected_keys]
            if not filtered_scenes:
                st.error(
                    f"None of the {len(scene_folders)} scene folder(s) match a selected row "
                    f"in the file list. Mark at least one row as selected to proceed."
                )
                return
            if len(filtered_scenes) < len(scene_folders):
                st.info(f"Filtering to {len(filtered_scenes)} selected scene(s) out of {len(scene_folders)} total")
            paths_to_process = filtered_scenes

    # --- Pre-load GPU scheduler and model cache ONCE for all scenes ---
    batch_workers = int(get_param(params, "seg_batch_workers", 1))

    from bfs2.utils.gpu_scheduler import (
        GPUDeviceScheduler,
        autotune_gpu_slots_per_device,
        resolve_gpu_devices,
    )

    use_gpu = bool(get_param(params, "seg_use_gpu", True))
    gpu_devices_resolved = resolve_gpu_devices(
        get_param(params, "seg_gpu_devices", get_param(params, "seg_gpu_device", "auto")),
        fallback=0,
        use_gpu=use_gpu,
    )

    # Auto-scale workers to GPU count when left at default (1). NOT driven by the
    # preprocessing `parallel_scenes` slider -- segmentation has its own performance
    # controls and its workers are GPU-model-bound.
    if batch_workers == 1 and use_gpu and len(gpu_devices_resolved) > 1:
        batch_workers = len(gpu_devices_resolved)
        import logging as _logging

        _logging.getLogger(__name__).info(
            f"Auto-scaled batch_workers to {batch_workers} (matching {len(gpu_devices_resolved)} GPUs)"
        )

    # Two parallelism layers must not both claim the same GPUs: this page pins
    # each worker to a scheduler-assigned device, so the nuclei/cyto compartment
    # split inside run_segmentation may only take a second device when this loop
    # is single-threaded. The rule lives in compartment_split_policy so this
    # path, the headless CLI loop and run_segmentation_batch cannot drift apart.
    from bfs2.segmentation.orchestrator import SPLIT_FLAG, compartment_split_policy

    params[SPLIT_FLAG] = compartment_split_policy(n_workers=batch_workers)

    requested_slots = int(get_param(params, "seg_gpu_slots_per_device", 1))
    auto_tune = bool(get_param(params, "seg_gpu_auto_tune", True))

    slots_per_device = requested_slots
    if use_gpu and auto_tune and gpu_devices_resolved:
        tuned = [
            autotune_gpu_slots_per_device(
                requested_slots=requested_slots,
                n_workers=batch_workers,
                device=dev,
            )
            for dev in gpu_devices_resolved
        ]
        if tuned:
            slots_per_device = max(1, min(tuned))

    shared_scheduler = GPUDeviceScheduler(
        devices=gpu_devices_resolved,
        slots_per_device=slots_per_device,
        use_gpu=use_gpu,
        label="ui_segmentation",
        stop_check=lambda: is_stop_requested(project_root),
    )

    # Read structure segmentation settings
    seg_structure_enable = get_param(params, "seg_structure_enable", False)
    seg_structure_model = (get_param(params, "seg_structure_model", "nellie") or "nellie").strip().lower()
    from bfs2.segmentation.structure_segmentation import parse_structure_channels

    structure_channels = parse_structure_channels(params)
    # Collected during the per-scene loop; structure seg runs as a
    # batch (multi-channel, round-robin GPU) after Cellpose completes.
    # Keyed by the structure input scene dir: two Cellpose outputs (e.g. nuclei and cell
    # scenes) resolving to one structure input must not segment it twice.
    structure_jobs: dict[str, Path] = {}
    nellie_runtime = _resolve_nellie_runtime_params(params)
    try:
        seg_structure_channel_idx = int(get_param(params, "seg_structure_channel_index", 0))
    except (TypeError, ValueError):
        seg_structure_channel_idx = 0
    seg_structure_channel_pattern = f"_C{seg_structure_channel_idx}_"

    # Resolve structure input folder if enabled
    structure_input_path = None
    structure_scene_folders = []
    if seg_structure_enable:
        structure_source = get_param(params, "seg_structure_input_source", "Raw (no preprocessing)")
        structure_folder_name = folder_map.get(structure_source, "Raw")
        structure_input_path, structure_scene_folders, _, _ = resolve_input_folder(structure_folder_name, use_cropped)
        if structure_input_path:
            st.caption(f"Structure input: {structure_folder_name}")
        else:
            st.warning(f"Structure input folder not found: {structure_folder_name}")

    # The Cellpose model pools are loaded by the background job (_segmentation_worker), not here:
    # loading can include a TensorRT engine build of a minute or more per model, and this script
    # run stops the moment the user opens another page, which used to lose the build and leave
    # the job never started. _process_single_file reads model_cache when it runs.
    model_cache = None

    # Compute preprocessing parameter prefixes once (constant across scenes)
    nuc_method_suffix = "stitch" if nuclei_method == "2d_stitched" else "flow"
    nuc_preproc_prefix = f"seg_{nuc_method_suffix}_"
    cell_method_suffix = "stitch" if cell_method == "2d_stitched" else "flow"
    cell_preproc_prefix = f"seg_cell_{cell_method_suffix}_"

    def _process_single_file(
        file_idx: int,
        nuclei_input_file: Path,
        cyto_input_file: Path | None,
        structure_input_file: Path | None,
        proc_path: Path,
        scene_output_dir: Path,
        *,
        override_run_nuclei: bool | None = None,
        override_run_cyto: bool | None = None,
    ):
        """Process a single timepoint file. Returns (file_idx, filename, success, num_objects, error_message)."""
        try:
            _run_nuc = (
                override_run_nuclei if override_run_nuclei is not None else get_param(params, "seg_run_nuclei", True)
            )
            _run_cyt = override_run_cyto if override_run_cyto is not None else run_cyto
            request = SegmentationRequest(
                input_path=proc_path,
                channel=channel,
                output_dir=scene_output_dir,
                # Structure segmentation (Nellie / MegaSeg / SubCellSeg)
                seg_structure_enable=seg_structure_enable and structure_input_file is not None,
                seg_structure_model=as_literal(
                    seg_structure_model,
                    (
                        "nellie",
                        "megaseg",
                        "subcellseg",
                    ),
                    field="seg_structure_model",
                ),
                megaseg_model_path=get_param(params, "megaseg_model_path", "models/megaseg") or "models/megaseg",
                megaseg_threshold=float(get_param(params, "megaseg_threshold", 0.5) or 0.5),
                megaseg_overlap=float(get_param(params, "megaseg_overlap", 0.25) or 0.25),
                megaseg_sw_batch_size=int(get_param(params, "megaseg_sw_batch_size", 1) or 1),
                megaseg_roi_size=str(get_param(params, "megaseg_roi_size", "") or ""),
                subcellseg_model_path=get_param(params, "subcellseg_model_path", "models/subcellseg")
                or "models/subcellseg",
                subcellseg_threshold=float(get_param(params, "subcellseg_threshold", 0.5) or 0.0),
                subcellseg_overlap=float(get_param(params, "subcellseg_overlap", 0.3) or 0.0),
                subcellseg_sw_batch_size=int(float(get_param(params, "subcellseg_sw_batch_size", 4) or 4)),
                nellie_device=nellie_runtime["device"],
                nellie_low_memory=nellie_runtime["low_memory"],
                nellie_max_chunk_voxels=nellie_runtime["max_chunk_voxels"],
                nellie_filter_remove_edges=nellie_runtime["filter_remove_edges"],
                nellie_filter_min_radius_um=nellie_runtime["filter_min_radius_um"],
                nellie_filter_max_radius_um=nellie_runtime["filter_max_radius_um"],
                nellie_filter_alpha_sq=nellie_runtime["filter_alpha_sq"],
                nellie_filter_beta_sq=nellie_runtime["filter_beta_sq"],
                nellie_filter_frob_thresh=nellie_runtime["filter_frob_thresh"],
                nellie_filter_frob_thresh_division=nellie_runtime["filter_frob_thresh_division"],
                nellie_filter_max_threshold_samples=nellie_runtime["filter_max_threshold_samples"],
                nellie_label_threshold=nellie_runtime["label_threshold"],
                nellie_label_otsu_thresh_intensity=nellie_runtime["label_otsu_thresh_intensity"],
                nellie_label_chunk_z=nellie_runtime["label_chunk_z"],
                nellie_label_flush_interval=nellie_runtime["label_flush_interval"],
                nellie_label_min_radius_um=nellie_runtime["label_min_radius_um"],
                nellie_label_threshold_sampling_pixels=nellie_runtime["label_threshold_sampling_pixels"],
                nellie_label_histogram_nbins=nellie_runtime["label_histogram_nbins"],
                nellie_network_min_radius_um=nellie_runtime["network_min_radius_um"],
                nellie_network_max_radius_um=nellie_runtime["network_max_radius_um"],
                # Pass explicit file paths to bypass auto-selection
                nuclei_input_override=nuclei_input_file,
                cyto_input_override=cyto_input_file,
                structure_input_override=structure_input_file,
                # Segmentation targets
                run_nuclei=_run_nuc,
                run_cyto=_run_cyt,
                model_nuc=get_param(params, "seg_model_nuc", ""),
                model_cyto=get_param(params, "seg_model_cyto", ""),
                # Nuclei Cellpose parameters
                nuclei_method=as_literal(
                    nuclei_method,
                    (
                        "2d_stitched",
                        "3d_flows",
                    ),
                    field="nuclei_method",
                ),
                nuclei_flow_threshold=get_param(params, "seg_nuclei_flow_threshold", 0.0),
                nuclei_cellprob_threshold=get_param(params, "seg_nuclei_cellprob_threshold", 0.0),
                nuclei_flow3d_smooth_z=get_param(params, "seg_nuclei_flow3d_smooth_z", 3.0),
                nuclei_flow3d_smooth_xy=get_param(params, "seg_nuclei_flow3d_smooth_xy", 0.0),
                nuclei_min_size=get_param(params, "seg_nuclei_min_size", 1000),
                nuclei_stitch_threshold=get_param(params, "seg_nuclei_stitch_threshold", 0.5),
                # Cell Cellpose parameters
                cell_method=as_literal(
                    cell_method,
                    (
                        "2d_stitched",
                        "3d_flows",
                    ),
                    field="cell_method",
                ),
                cell_flow_threshold=get_param(params, "seg_cell_flow_threshold", 0.0),
                cell_cellprob_threshold=get_param(params, "seg_cell_cellprob_threshold", 0.0),
                cell_flow3d_smooth_z=get_param(params, "seg_cell_flow3d_smooth_z", 3.0),
                cell_flow3d_smooth_xy=get_param(params, "seg_cell_flow3d_smooth_xy", 0.0),
                cell_min_size=get_param(params, "seg_cell_min_size", 2000),
                cell_stitch_threshold=get_param(params, "seg_cell_stitch_threshold", 0.5),
                # Shared parameters - check for anisotropy override
                anisotropy=float(get_param(params, "seg_anisotropy_override_value", 1.0))
                if get_param(params, "seg_anisotropy_override", "false").lower() == "true"
                else float(get_param(params, "anisotropy_ratio", 3.077)),
                # Processing options
                use_gpu=get_param(params, "seg_use_gpu", True),
                gpu_device=_primary_gpu(get_param(params, "seg_gpu_devices", get_param(params, "seg_gpu_device", 0))),
                gpu_devices=_parse_gpu_ids(
                    get_param(params, "seg_gpu_devices", get_param(params, "seg_gpu_device", "auto"))
                ),
                gpu_slots_per_device=int(get_param(params, "seg_gpu_slots_per_device", 1)),
                gpu_auto_tune=get_param(params, "seg_gpu_auto_tune", True),
                batch_size=get_param(params, "seg_batch_size", 32),
                downsample=get_param(params, "seg_downsample", 2),
                # ROI Detection
                roi_enable=get_param(params, "seg_roi_enable", True),
                roi_threshold_method=get_param(params, "seg_roi_threshold_method", "robust"),
                roi_padding=get_param(params, "seg_roi_padding", "1,10,10"),
                # Multi-ROI
                multi_roi=get_param(params, "seg_multi_roi_enable", True),
                max_rois=get_param(params, "seg_multi_roi_max_components", 6),
                # Object filtering
                obj_filtering=get_param(params, "seg_obj_filtering", False),
                min_z_slices=get_param(params, "seg_min_z_slices", 4),
                min_object_volume=get_param(params, "seg_min_object_volume", 5000),
                # Merge detection
                do_merge_detection=get_param(params, "seg_enable_merged", False),
                merged_volume_threshold=get_param(params, "seg_merged_volume_threshold", 2.0),
                merged_z_peak_threshold=get_param(params, "seg_merged_z_peak_threshold", 2),
                merged_score_threshold=get_param(params, "seg_merged_score_threshold", 0.4),
                merged_smoothing_sigma=get_param(params, "seg_merged_smoothing_sigma", 1.0),
                merged_peak_height_ratio=get_param(params, "seg_merged_peak_height_ratio", 0.15),
                merged_peak_prominence_ratio=get_param(params, "seg_merged_peak_prominence_ratio", 0.1),
                merged_peak_distance=get_param(params, "seg_merged_peak_distance", 4),
                merged_padding=get_param(params, "seg_merged_padding", "1,1,1"),
                merged_min_overlap_ratio=get_param(params, "seg_merged_min_overlap_ratio", 0.5),
                save_merged_analysis=get_param(params, "seg_save_merged_analysis", True),
                save_merged_crops=get_param(params, "seg_save_merged_crops", True),
                reseg_batch_size=get_param(params, "seg_reseg_batch_size", 16),
                # Mask harmonization
                relabel_mode=get_param(params, "seg_relabel_mode", "cell_by_nuclei"),
                boundary_mode=get_param(params, "seg_boundary_mode", "none"),
                keep_unmatched=get_param(params, "seg_keep_unmatched", False),
                ensure_sequential=get_param(params, "seg_ensure_sequential", True),
                # Nuclei preprocessing (based on selected method)
                nuclei_percentile_low=get_param(params, f"{nuc_preproc_prefix}percentile_low", 1.0),
                nuclei_percentile_high=get_param(params, f"{nuc_preproc_prefix}percentile_high", 90.0),
                nuclei_norm3d=get_param(params, f"{nuc_preproc_prefix}norm3d", True),
                nuclei_invert=get_param(params, f"{nuc_preproc_prefix}invert", False),
                # Cell preprocessing (based on selected method)
                cell_percentile_low=get_param(params, f"{cell_preproc_prefix}percentile_low", 1.0),
                cell_percentile_high=get_param(params, f"{cell_preproc_prefix}percentile_high", 90.0),
                cell_norm3d=get_param(params, f"{cell_preproc_prefix}norm3d", True),
                cell_invert=get_param(params, f"{cell_preproc_prefix}invert", False),
                # Debug
                debug_mode=get_param(params, "seg_debug_mode", False),
                verbose_logging=get_param(params, "seg_verbose_logging", True),
                save_preprocess_crops=get_param(params, "seg_save_preprocess_crops", False),
                save_preprocess_seg_crops=get_param(params, "seg_save_preprocess_seg_crops", False),
                save_roi_visualization=get_param(params, "seg_save_roi_visualization", False),
                save_roi_binary_mask=get_param(params, "seg_save_roi_binary_mask", False),
                # Load from saved masks (skip Cellpose)
                load_from_seg_crops=get_param(params, "seg_load_from_seg_crops", False),
                # Fragment fixing
                fix_fragments_before=get_param(params, "seg_fix_fragments_before", False),
                fix_fragments_after=get_param(params, "seg_fix_fragments_after", False),
                fragment_max_pct=get_param(params, "seg_fragment_max_pct", 10.0) / 100.0,
                # Model compilation / TRT
                use_tensorrt=get_param(params, "seg_use_tensorrt", True),
                tensorrt_exact=get_param(params, "seg_tensorrt_exact", False),
                generate_performance_report=get_param(params, "seg_generate_performance_report", False),
                memfix=str(params.get("seg_memfix") or ""),
                band_ram_gb=parse_ram_gb(params.get("seg_band_ram_gb")),
                band_dir=str(params.get("seg_band_dir") or ""),
                ooc_ram_gb=parse_ram_gb(params.get("seg_ooc_ram_gb"), "seg_ooc_ram_gb"),
                ooc_dir=str(params.get("seg_ooc_dir") or ""),
                tile_grid=tile_grid_of(params),
                tile_grid_halo=tile_grid_halo_of(params),
                extra_params=params,
            )

            result = run_segmentation(request, gpu_scheduler=shared_scheduler, model_cache=model_cache)

            if result.success:
                return (file_idx, nuclei_input_file.name, True, result.num_objects, None)
            else:
                return (file_idx, nuclei_input_file.name, False, 0, result.error_message)

        except Exception as e:
            return (file_idx, nuclei_input_file.name, False, 0, str(e))

    # --- Phase 1: Discover all work items across all scenes (fast, sequential) ---
    all_work_items = []  # (scene_name, file_idx, nuclei_file, cyto_file, structure_file, proc_path, scene_output_dir)

    import logging as _disc_logging

    _disc_log = _disc_logging.getLogger(__name__)
    # Scenes the discovery pass could not build a work item for; reported with
    # the per-file failures in the run summary.
    discovery_failures: list[tuple[str, str]] = []
    skipped_files = 0  # files left out because their mask exists (skip-if-exists)
    _disc_log.info(
        f"Work item discovery: {len(paths_to_process)} path(s) to process, "
        f"skip_existing={skip_existing}, nuclei_channel_pattern='{nuclei_channel_pattern}'"
    )

    for proc_path in paths_to_process:
        scene_name = proc_path.name if scene_folders else "main"

        # Find the actual TIFF file(s) in this folder
        tiff_files = find_image_files(proc_path)
        if not tiff_files:
            discovery_failures.append((scene_name, "No TIFF files found in folder"))
            st.warning(f"  {scene_name}: No TIFF files found")
            continue

        # Filter files by nuclei channel index pattern
        nuclei_files = [f for f in tiff_files if nuclei_channel_pattern in f.name]
        if not nuclei_files:
            # Fallback: try case-insensitive match
            nuclei_files = [f for f in tiff_files if nuclei_channel_pattern.lower() in f.name.lower()]
        if not nuclei_files:
            st.warning(f"  {scene_name}: No files matching channel pattern '{nuclei_channel_pattern}', using all files")
            nuclei_files = tiff_files

        # Filter cyto channel files if running cyto segmentation
        # Look in CELL INPUT FOLDER (separate from nuclei folder for brightfield)
        cyto_files = []
        if cyto_channel_pattern and run_cyto and cell_input_path:
            # Find matching scene folder in cell input path
            if cell_scene_folders:
                # Find scene with same name in cell input
                cell_scene_path = None
                for csf in cell_scene_folders:
                    if csf.name == scene_name:
                        cell_scene_path = csf
                        break
                if cell_scene_path is None:
                    st.warning(f"  {scene_name}: No matching scene in cell input folder")
                else:
                    cell_tiff_files = find_image_files(cell_scene_path)
                    cyto_files = [f for f in cell_tiff_files if cyto_channel_pattern in f.name]
                    if not cyto_files:
                        cyto_files = [f for f in cell_tiff_files if cyto_channel_pattern.lower() in f.name.lower()]
            else:
                # No scenes - look directly in cell input folder
                cell_tiff_files = find_image_files(cell_input_path)
                cyto_files = [f for f in cell_tiff_files if cyto_channel_pattern in f.name]
                if not cyto_files:
                    cyto_files = [f for f in cell_tiff_files if cyto_channel_pattern.lower() in f.name.lower()]

            if not cyto_files:
                st.warning(
                    f"  {scene_name}: No files matching cyto channel pattern '{cyto_channel_pattern}' in cell input folder"
                )

        # Resolve structure input files if enabled
        structure_files = []
        if seg_structure_enable and structure_input_path:
            if structure_scene_folders:
                struct_scene_path = None
                for ssf in structure_scene_folders:
                    if ssf.name == scene_name:
                        struct_scene_path = ssf
                        break
                if struct_scene_path:
                    structure_files = find_image_files(struct_scene_path)
            else:
                structure_files = find_image_files(structure_input_path)
            if structure_files:
                structure_files = [f for f in structure_files if seg_structure_channel_pattern in f.name] or [
                    f for f in structure_files if seg_structure_channel_pattern.lower() in f.name.lower()
                ]
                if not structure_files:
                    st.warning(
                        f"  {scene_name}: No files matching structure channel pattern "
                        f"'{seg_structure_channel_pattern}' in structure input folder"
                    )

        channel_files = nuclei_files  # For backwards compatibility with rest of code

        seg_window = _scene_timepoint_window(dataset_df, scene_name, params)
        if seg_window is not None:
            channel_files = files_in_timepoint_window(channel_files, seg_window)
            cyto_files = files_in_timepoint_window(cyto_files, seg_window)
            st.caption(f"  {scene_name}: timepoint window staged T{seg_window[0]:04d}-T{seg_window[1]:04d}")

        if not channel_files:
            discovery_failures.append((scene_name, "No files after timepoint filtering"))
            st.warning(f"  {scene_name}: No files match timepoint window {seg_window}")
            continue

        # Sort files for consistent ordering
        channel_files = sorted(channel_files)
        st.caption(f"  {scene_name}: Processing {len(channel_files)} file(s)")

        # Determine scene-specific output directory (matches preprocessed structure)
        if scene_folders:
            scene_output_dir = seg_output_dir / scene_name
        else:
            scene_output_dir = seg_output_dir

        # Collect existing mask output files for per-file skip.
        # Segmentation outputs are named {nuclei_mask_stem(input_stem)}_cp_masks.tif
        # (the stem is the input's, except in dual nuclei mode where the merged
        # channel's mask is written under the primary channel's token), so check
        # for that specific pattern rather than matching raw stems.
        existing_mask_stems: set[str] = set()
        if skip_existing and scene_output_dir.exists():
            existing_mask_stems = {f.stem.removesuffix("_cp_masks") for f in scene_output_dir.glob("*_cp_masks.tif*")}

        scene_output_dir.mkdir(parents=True, exist_ok=True)

        # Record the per-scene structure job; its masks go to segmented/<input folder>_<kind>/<scene>.
        if seg_structure_enable and structure_channels and structure_input_path:
            _struct_scene_dir = None
            if structure_scene_folders:
                for ssf in structure_scene_folders:
                    if ssf.name == scene_name:
                        _struct_scene_dir = ssf
                        break
            else:
                _struct_scene_dir = structure_input_path
            if _struct_scene_dir is not None:
                structure_jobs[str(Path(_struct_scene_dir))] = Path(_struct_scene_dir)

        # Build file pairs and add to flattened work item list
        _skipped_count = 0
        _missing_cell_count = 0  # files with a nuclei mask and no cell mask: segmented again
        for file_idx, nuclei_input_file in enumerate(channel_files):
            cyto_input_file = None
            if run_cyto and cyto_files:
                nuclei_tp = extract_timepoint_from_filename(nuclei_input_file.name)
                if nuclei_tp is not None:
                    for cf in cyto_files:
                        cyto_tp = extract_timepoint_from_filename(cf.name)
                        if cyto_tp == nuclei_tp:
                            cyto_input_file = cf
                            break
                elif len(cyto_files) == len(channel_files):
                    cyto_input_file = cyto_files[file_idx]
                elif len(cyto_files) > 0:
                    cyto_input_file = cyto_files[0]

            # Match structure input file by timepoint (same logic as cyto)
            structure_input_file = None
            if structure_files:
                nuclei_tp = extract_timepoint_from_filename(nuclei_input_file.name)
                if nuclei_tp is not None:
                    for sf in structure_files:
                        if extract_timepoint_from_filename(sf.name) == nuclei_tp:
                            structure_input_file = sf
                            break
                elif len(structure_files) == len(channel_files):
                    structure_input_file = structure_files[file_idx]
                elif len(structure_files) > 0:
                    structure_input_file = structure_files[0]

            # Per-file skip: every mask this file's run writes must already exist -- the nuclei
            # mask when nuclei are segmented, and the cell mask when a cell input is paired with
            # the file. Masks are named via nuclei_mask_stem (dual nuclei mode writes the merged
            # channel's mask under the primary channel's token).
            if existing_mask_stems:
                _nuclei_done, _cell_done = segmented_masks_present(
                    nuclei_input_file, cyto_input_file, existing_mask_stems, params
                )
                if (_nuclei_done or not run_nuclei) and _cell_done:
                    _skipped_count += 1
                    continue
                if _nuclei_done:
                    _missing_cell_count += 1

            all_work_items.append(
                (
                    scene_name,
                    file_idx,
                    nuclei_input_file,
                    cyto_input_file,
                    structure_input_file,
                    proc_path,
                    scene_output_dir,
                )
            )

        skipped_files += _skipped_count
        if _skipped_count > 0:
            _disc_log.info(f"Scene '{scene_name}': skipped {_skipped_count}/{len(channel_files)} files (output exists)")
            st.caption(f"  {scene_name}: Skipped {_skipped_count} file(s) with existing output")
        if _missing_cell_count > 0:
            _disc_log.info(
                f"Scene '{scene_name}': {_missing_cell_count}/{len(channel_files)} files have a nuclei mask "
                "but no cell mask; segmenting them again"
            )
            st.caption(
                f"  {scene_name}: {_missing_cell_count} file(s) have a nuclei mask but no cell mask "
                "and are segmented again (both masks are rewritten)"
            )

    # --- Phase 2: Process all work items (parallel across scenes + GPUs) ---
    _disc_log.info(f"Work item discovery complete: {len(all_work_items)} item(s) from {len(paths_to_process)} path(s)")

    if not all_work_items:
        if not skipped_files or discovery_failures:
            st.error("No segmentation inputs found. Ensure preprocessing has been run and input files exist.")
            return
        # Every file found was skipped because its output exists. Structure segmentation has no
        # skip check of its own and only runs in this job, after the Cellpose files: keep the
        # scenes whose structure masks are not all there, so the job below makes them.
        if seg_structure_enable and structure_channels:
            from bfs2.segmentation.structure_segmentation import structure_masks_missing

            structure_jobs = {
                key: scene_dir
                for key, scene_dir in structure_jobs.items()
                if structure_masks_missing(scene_dir, seg_structure_model, structure_channels)
            }
        else:
            structure_jobs = {}
        if not structure_jobs:
            # Nothing left to do is not a refusal: a pipeline run goes on as it did before, on
            # what the stage's marker says.
            st.info(
                f"All {skipped_files} file(s) were skipped because their output exists. "
                "Nothing to segment (disable 'Skip if exists' to redo them)."
            )
            note_stage_skipped("segmentation")
            return
        st.info(
            f"All {skipped_files} file(s) already have their Cellpose masks and are not segmented again. "
            f"Structure masks ({seg_structure_model}) are missing for {len(structure_jobs)} scene(s); making them."
        )

    # Fail fast on static (scene-independent) misconfiguration ONCE here, before
    # the per-timepoint dispatch — otherwise the same config error is re-raised
    # for every work item (Issue #241).
    from bfs2.segmentation.orchestrator import validate_segmentation_config

    if all_work_items:
        try:
            validate_segmentation_config(params, all_work_items[0][2].parent)
        except ValueError as cfg_err:
            st.error(str(cfg_err))
            return

    # Cap workers to total GPU slots: each worker needs a model from the
    # pool, so more workers than slots just blocks on _borrow_model_from_pool.
    n_gpus = len(gpu_devices_resolved) if use_gpu else 1
    total_gpu_slots = slots_per_device * n_gpus if use_gpu else 1
    n_workers = min(batch_workers, total_gpu_slots) if len(all_work_items) > 1 else 1
    # The split flag was stamped from the requested worker count before the item count was known.
    # With a single work item only one worker runs, so the second GPU is free for the compartment split.
    params[SPLIT_FLAG] = compartment_split_policy(n_workers=n_workers)

    _perf_enabled = str(get_param(params, "seg_generate_performance_report", False)).lower() == "true"
    num_scenes = len(paths_to_process)
    num_files = len(all_work_items)

    def _segmentation_worker(job: JobState) -> dict:
        """The scene loop, on the background thread. No Streamlit calls in here.

        Everything the page used to draw goes through ``job``; whatever the
        page needs after the fact comes back in the result dict. While it runs,
        segmentation milestones from the log, and how far the network passes
        over the volume in hand are, are shown on the job panel.
        """
        phase_mirror = _SegmentationPhaseMirror(job)
        segmentation_logger = logging.getLogger("bfs2.segmentation")
        segmentation_logger.addHandler(phase_mirror)
        network_progress.add_listener(phase_mirror.network_progress)
        try:
            return _segmentation_worker_body(job)
        finally:
            network_progress.remove_listener(phase_mirror.network_progress)
            segmentation_logger.removeHandler(phase_mirror)

    def _segmentation_worker_body(job: JobState) -> dict:
        nonlocal model_cache
        _wlog = logging.getLogger(__name__)
        batch_start_perf = time.perf_counter()
        batch_start_time = datetime.now().isoformat()
        job.update(
            total=num_files,
            completed=0,
            current="Loading segmentation models",
        )
        if all_work_items:  # none when every Cellpose file was skipped and only structure masks are made
            model_cache = _preload_model_cache(params, gpu_devices_resolved, use_gpu, slots_per_device)
        job.update(current="Starting segmentation...")
        job.log(
            "info",
            f"Processing {num_files} file(s) across {num_scenes} scene(s) "
            f"with {n_workers} worker(s) on {n_gpus} GPU(s)",
        )
        processed_files, total_objects, item_failures, stopped = _run_segmentation_work_items(
            job,
            all_work_items,
            _process_single_file,
            n_workers,
            should_stop=lambda: job.stop_requested or is_stop_requested(project_root),
        )
        # Discovery failures are scenes that produced no work item, so they do
        # not count against num_files (which is the number of work items).
        failed_scenes = list(discovery_failures) + item_failures
        files_accounted = processed_files + len(item_failures)
        notes: list[str] = []
        structure_masks = structure_failures = 0
        if stopped:
            job.log("warning", f"Stop requested: halted after {files_accounted}/{num_files} file(s)")
        else:
            job.update(current="Fluorescent segmentation complete")

        # ---- Structure segmentation (Nellie / MegaSeg / SubCellSeg): per-scene batch ----
        if not stopped and seg_structure_enable and structure_channels and structure_jobs:
            from bfs2.segmentation.structure_segmentation import run_structure_segmentation_batch

            _megaseg_model_path = get_param(params, "megaseg_model_path", "models/megaseg") or "models/megaseg"
            job.update(current=f"Structure segmentation ({seg_structure_model}) on channels {structure_channels}...")
            for _sin in structure_jobs.values():
                try:
                    _sres = run_structure_segmentation_batch(
                        structure_input_dir=_sin,
                        method=seg_structure_model,
                        channels=structure_channels,
                        params=params,
                        gpu_devices=gpu_devices_resolved,
                        slots_per_device=slots_per_device,
                        use_gpu=use_gpu,
                        megaseg_model_path=_megaseg_model_path,
                    )
                    _folders = ", ".join(d.parent.name for d in _sres["output_dirs"].values())
                    line = (
                        f"{_sin.name}: {_sres['processed']} structure mask(s), {_sres['failed']} failed -> {_folders}"
                    )
                    job.log("info", line)
                    notes.append(line)
                    structure_masks += _sres["processed"]
                    structure_failures += _sres["failed"]
                except Exception as _serr:  # noqa: BLE001 - one scene's structure seg must not sink the batch
                    line = f"Structure segmentation failed for {_sin}: {_serr}"
                    job.log("warning", line)
                    notes.append(line)
                    structure_failures += 1

        if not all_work_items and not stopped and (structure_failures or not structure_masks):
            # This job had only structure masks to make and did not make them all: it failed (the
            # messages above say why), and the next run finds the scenes that still lack masks.
            # With Cellpose files in the job a structure failure stays a note.
            raise RuntimeError(
                f"structure segmentation made {structure_masks} mask(s) and failed {structure_failures} time(s) "
                "(see the messages above and the log)"
            )

        # Save aggregate performance report after ALL scenes complete
        report_path = None
        if _perf_enabled:
            try:
                from bfs2.utils.performance_tracker import PerformanceEvent, get_tracker

                tracker = get_tracker()
                tracker.record(
                    PerformanceEvent(
                        operation="segmentation_batch_total",
                        duration_s=time.perf_counter() - batch_start_perf,
                        start_time=batch_start_time,
                        end_time=datetime.now().isoformat(),
                        metadata={
                            "num_scenes": num_scenes,
                            "num_files": num_files,
                            "num_succeeded": processed_files,
                            "num_failed": len(failed_scenes),
                            "total_objects": total_objects,
                        },
                    )
                )
                report_path = tracker.save_summary(project_root / "performance_reports")
                _wlog.info(f"Aggregate performance report saved: {report_path}")
                notes.append(f"Performance report: {report_path}")
            except Exception as e:  # noqa: BLE001 - the report is best-effort
                _wlog.warning(f"Failed to save performance report: {e}")

        return {
            "processed_files": processed_files,
            "files_accounted": files_accounted,
            "discovery_failures": discovery_failures,
            "total_objects": total_objects,
            "failed_scenes": failed_scenes,
            "num_scenes": num_scenes,
            "num_files": num_files,
            "seg_output_folder": seg_output_folder,
            "report_path": str(report_path) if report_path else None,
            "notes": notes,
            "structure_masks": structure_masks,
            "stopped": stopped,
        }

    start_or_attach(
        "segmentation",
        project_root,
        _segmentation_worker,
        on_complete=_segmentation_on_complete,
        render_summary=_render_segmentation_summary,
        label="segmentation",
    )


# Segmentation milestones the job panel shows next to the file being processed. A 3D Cellpose
# pass logs nothing for minutes, so with only "Segmenting <file>" on screen a working job looked
# hung. Matched against the start of a log message from bfs2.segmentation.
_SEGMENTATION_PHASES: tuple[tuple[str, str], ...] = (
    ("Pre-loading nuclei model pool", "loading the nuclei model"),
    ("Pre-loading cell model pool", "loading the cell model"),
    ("No cached engine found", "building a TensorRT engine (first run of this model, about a minute)"),
    ("Running nuclei segmentation", "nuclei: Cellpose 3D inference"),
    ("Running cytoplasm segmentation", "cells: Cellpose 3D inference"),
    ("Computing overlap matrix", "matching nuclei to cells"),
)
_PHASE_SEPARATOR = " — "


def network_status_text(runs: Iterable[NetworkProgress]) -> str:
    """One line for the evaluations in flight, nuclei first: each compartment's tiles through the network.

    A compartment whose network passes are all done is building its masks. Several volumes of one
    compartment (parallel timepoints) are added up, so the line stays one statement per compartment.
    """
    by_label: dict[str, list[NetworkProgress]] = {}
    for run in runs:
        by_label.setdefault(run.label, []).append(run)
    parts = []
    for label in sorted(by_label, key=lambda name: (name != "nuclei", name)):
        running = [run for run in by_label[label] if run.done < run.total]
        if not running:
            parts.append(f"{label}: building masks")
            continue
        combined = NetworkProgress(label, sum(run.done for run in running), sum(run.total for run in running))
        volumes = f", {len(running)} volumes" if len(running) > 1 else ""
        parts.append(f"{label}: network {combined.percent}% ({combined.done:,} of {combined.total:,} tiles{volumes})")
    return "; ".join(parts)


class _SegmentationPhaseMirror(logging.Handler):
    """Keeps ``job.current`` on what the segmentation is doing while the job runs.

    Milestones come from the log (:data:`_SEGMENTATION_PHASES`); how far the network passes over a
    volume are comes from :mod:`bfs2.segmentation.network_progress`, about once a second, so the
    panel keeps moving through the minutes one volume takes.
    """

    def __init__(self, job: JobState) -> None:
        super().__init__(logging.INFO)
        self.job = job
        self._runs: dict[object, NetworkProgress] = {}
        self._runs_lock = threading.Lock()  # nuclei and cells report from two threads

    def _shares_the_process(self) -> bool:
        # Neither a log record nor a network pass names a job, and the inference threads they come
        # from are shared, so with two segmentation jobs running (two projects) neither can tell
        # whose it is.
        mirrors = [
            h for h in logging.getLogger("bfs2.segmentation").handlers if isinstance(h, _SegmentationPhaseMirror)
        ]
        return len(mirrors) > 1

    def _show(self, label: str) -> None:
        def amended(current: str) -> str:
            base = (current or "").split(_PHASE_SEPARATOR)[0]
            return f"{base}{_PHASE_SEPARATOR}{label}" if base and label else base or label

        # In one step: a file that finishes on another thread meanwhile changes the text this is built on.
        self.job.amend_current(amended)

    def emit(self, record: logging.LogRecord) -> None:
        if self._shares_the_process():
            return
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 - a malformed record must not break the job
            return
        for prefix, label in _SEGMENTATION_PHASES:
            if message.startswith(prefix):
                self._show(label)
                return

    def network_progress(self, key: object, progress: NetworkProgress | None) -> None:
        """A :mod:`network_progress` listener, called on the inference threads: no Streamlit calls in here."""
        with self._runs_lock:
            if progress is not None:
                self._runs[key] = progress
            elif self._runs.pop(key, None) is None:
                return  # an evaluation that reported no network pass: the milestone on show stays
            # Kept up to date even while another job shares the process (nothing is shown then), so
            # an evaluation that ends meanwhile is not still on the panel once this job is alone again.
            if not self._shares_the_process():
                self._show(network_status_text(self._runs.values()))


def _preload_model_cache(params: dict, devices: list, use_gpu: bool, slots_per_device: int):
    """Load the nuclei and cell Cellpose model pools once for every scene, on the job thread.

    Returns ``(nuclei_pool, cyto_pool)``, or None to let each file load its own model when the
    pre-load fails for a reason other than a missing model dependency. A missing dependency
    raises: Cellpose would otherwise substitute a different model without saying so, so per-call
    loading must not be tried (it would re-trigger the substitution).
    """
    import traceback

    from bfs2.segmentation.orchestrator import ModelDependencyError, preload_segmentation_models

    log = logging.getLogger(__name__)
    try:
        nuclei_pool, cyto_pool = preload_segmentation_models(
            params=params,
            devices=devices,
            use_gpu=use_gpu,
            slots_per_device=slots_per_device,
        )
    except ModelDependencyError as dep_err:
        log.error(str(dep_err))
        raise
    except Exception as pool_err:  # noqa: BLE001 - per-call loading is the fallback
        log.warning(f"Model pool pre-load failed, will load per-call: {pool_err}")
        log.warning(traceback.format_exc())
        return None
    log.info(f"Model cache ready: nuclei_pool keys={list(nuclei_pool.keys())}, cyto_pool keys={list(cyto_pool.keys())}")
    return nuclei_pool, cyto_pool


def _run_segmentation_work_items(
    job: JobState,
    work_items: list[tuple],
    process_fn: Callable[..., tuple],
    n_workers: int,
    *,
    should_stop: Callable[[], bool],
) -> tuple[int, int, list[tuple[str, str]], bool]:
    """Run every work item, reporting through ``job``.

    ``process_fn(file_idx, nuclei_file, cyto_file, structure_file, proc_path,
    scene_output_dir)`` returns ``(file_idx, filename, success, num_objects,
    error_message)``. Returns ``(processed, total_objects, failed, stopped)``.

    Parallel when ``n_workers > 1``; sequential otherwise. ``should_stop`` is
    polled between items -- in the parallel case the pending futures are
    cancelled and the in-flight ones are allowed to finish.
    """
    processed = 0
    total_objects = 0
    failed: list[tuple[str, str]] = []
    stopped = False

    def _record(sn: str, filename: str, success: bool, num_objects: int, error_msg: str) -> None:
        nonlocal processed, total_objects
        if success:
            processed += 1
            total_objects += num_objects
            job.log("info", f"{sn}/{filename}: {num_objects} objects")
        else:
            failed.append((f"{sn}/{filename}", error_msg))
            job.log("warning", f"{sn}/{filename}: Failed - {error_msg}")
        done = processed + len(failed)
        job.update(completed=done, current=f"Processed {done}/{len(work_items)}: {sn}/{filename}")

    if n_workers > 1 and len(work_items) > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {
                executor.submit(process_fn, file_idx, nuc_file, cyto_file, struct_file, pp, sod): (sn, nuc_file)
                for sn, file_idx, nuc_file, cyto_file, struct_file, pp, sod in work_items
            }
            for future in as_completed(futures):
                if not stopped and should_stop():
                    stopped = True
                    for pending in futures:
                        pending.cancel()
                if future.cancelled():
                    continue
                sn, nuc_file = futures[future]
                _, filename, success, num_objects, error_msg = future.result()
                _record(sn, filename, success, num_objects, error_msg)
    else:
        for sn, file_idx, nuc_file, cyto_file, struct_file, pp, sod in work_items:
            if should_stop():
                stopped = True
                break
            job.update(current=f"Segmenting {sn}/{nuc_file.name}")
            _, filename, success, num_objects, error_msg = process_fn(
                file_idx, nuc_file, cyto_file, struct_file, pp, sod
            )
            _record(sn, filename, success, num_objects, error_msg)

    return processed, total_objects, failed, stopped


def _segmentation_on_complete(job: JobState) -> None:
    """Session-state side effects of a finished run (page thread only)."""
    r = job.result
    if job.status == "completed" and (r.get("total_objects", 0) > 0 or not r.get("failed_scenes")):
        seg_output_folder = r.get("seg_output_folder")
        if seg_output_folder:
            # Store the segmentation output folder for downstream steps (tracking, features)
            set_param("seg_output_folder", seg_output_folder)
            set_state("seg_output_folder", seg_output_folder)
        add_completed_stage("segmentation")
    elif job.status == "completed" and not r.get("processed_files"):
        # No file went through. A stopped run did not fail, and a run in which some files went
        # through and found nothing is left to the stage's marker, as before.
        job.stage_failed = True


def _render_segmentation_summary(job: JobState) -> None:
    r = job.result
    failed_scenes = r.get("failed_scenes", [])
    if job.status == "stopped":
        st.warning(
            f"Segmentation stopped by request after {r.get('files_accounted', 0)}/{r.get('num_files', 0)} file(s)"
        )
    discovery_failures = r.get("discovery_failures", [])
    if discovery_failures:
        st.warning(
            f"{len(discovery_failures)} scene(s) had no input to segment: {', '.join(n for n, _ in discovery_failures)}"
        )
    if failed_scenes:
        st.warning(f"Segmentation completed with {len(failed_scenes)} failed scene(s)")
        for scene_name, error in failed_scenes:
            st.caption(f"  Failed: {scene_name} - {error}")
    elif job.status == "completed" and not r.get("num_files") and r.get("structure_masks"):
        st.success(
            f"Structure segmentation complete: {r['structure_masks']} mask(s). "
            "Every Cellpose file was skipped because its masks exist."
        )
    elif job.status == "completed":
        st.success(
            f"Segmentation complete! Found {r.get('total_objects', 0)} total objects "
            f"across {r.get('num_scenes', 0)} scene(s)"
        )
    for line in r.get("notes", []):
        st.caption(line)
