"""
Centralized Session State Management for BFS2 Streamlit App.

This module provides a structured state management system that:
- Initializes default state values
- Provides typed accessors for state
- Manages pipeline state transitions
- Handles file/parameter persistence

Usage:
    from bfs2.ui.streamlit_app.state import init_state, get_state, set_state

    init_state()
    current_stage = get_state("current_stage")
    set_state("input_path", Path("/path/to/file.nd2"))
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import streamlit as st

logger = logging.getLogger(__name__)

__all__ = [
    "init_state",
    "get_state",
    "set_state",
    "reset_state",
    "reset_project_state",
    "PipelineStage",
    "AppState",
    "STAGES",
    "add_completed_stage",
    "is_stage_completed",
    "note_stage_skipped",
    "stage_reports",
    "reset_all_stages",
    "auto_detect_completed_stages",
    "restore_completed_stages_from_disk",
    "init_widget_state_from_params",
    "sync_widget_state_from_params",
    "save_last_project_root",
]

# List of pipeline stages in correct order
STAGES = [
    "load_data",
    "preprocessing",
    "segmentation",
    "features",
    "classification",
    "profiling",
    "tracking",
    "plugins",
    "postprocessing",
]


class PipelineStage(StrEnum):
    """Pipeline execution stages (in correct order)."""

    IDLE = "idle"
    LOAD_DATA = "load_data"
    PREPROCESSING = "preprocessing"
    SEGMENTATION = "segmentation"
    FEATURES = "features"  # After segmentation
    CLASSIFICATION = "classification"  # After features
    PROFILING = "profiling"  # After features (plates)
    TRACKING = "tracking"  # After classification
    POSTPROCESSING = "postprocessing"
    VISUALIZATION = "visualization"
    COMPLETE = "complete"


@dataclass
class AppState:
    """
    Structured application state.

    This defines all state variables used by the application
    with their default values and types.
    """

    # Pipeline state
    current_stage: PipelineStage = PipelineStage.IDLE
    stages_completed: list[str] = field(default_factory=list)
    is_processing: bool = False
    progress: float = 0.0
    progress_message: str = ""

    # Project settings
    project_root: Path = field(default_factory=lambda: Path.cwd() / "project")
    params_csv_path: Path | None = None

    # Input mode — NO default here; value comes exclusively from CSV via
    # sync_widget_state_from_params.  Having a default in AppState caused
    # init_state() to write "Single Path" into session_state before the CSV
    # was loaded, and that stale value won the race against the sync.
    input_path: Path | None = None
    output_dir: Path | None = None
    csv_filepath: str | None = None
    dataset_paths: Any | None = None  # pd.DataFrame
    scanned_directory: str | None = None

    # ND2 reader preference: "auto" (bioio for local, RemoteND2Reader for remote)
    # or "nd2_direct" (use nd2 library directly for all ND2 files - faster)
    nd2_reader_mode: str = "nd2_direct"

    # Selection
    selected_scenes: list[int] = field(default_factory=list)
    selected_timepoints: list[int] = field(default_factory=list)
    selected_channels: list[str] = field(default_factory=list)

    # Metadata
    bio_metadata: dict[str, Any] | None = None
    channel_names: list[str] = field(default_factory=list)

    # Run tracking
    current_run_id: str = ""
    current_analysis_id: str = ""

    # Preprocessing parameters
    denoise_enabled: bool = False
    denoise_model: str = "denoise_cyto3"
    black_reference_enabled: bool = True
    black_reference_path: Path | None = None
    z_attenuation_enabled: bool = True

    # Segmentation parameters
    seg_channel: str = ""
    seg_model_type: str = "cyto3"
    seg_diameter: float | None = None
    seg_flow_threshold: float = 0.4
    seg_cellprob_threshold: float = 0.0
    seg_min_size: int = 100
    seg_use_gpu: bool = True
    seg_use_3d: bool = True

    # Tracking parameters
    track_search_radius: float = 50.0
    track_gap_frames: int = 2
    track_min_length: int = 3
    track_use_gpu: bool = True

    # Feature parameters
    feat_channels: list[str] = field(default_factory=list)
    feat_measurements: list[str] = field(default_factory=lambda: ["intensity", "shape", "texture"])
    feat_use_gpu: bool = True
    feat_output_format: str = "parquet"

    # Results
    preprocess_result: dict[str, Any] | None = None
    segmentation_result: dict[str, Any] | None = None
    tracking_result: dict[str, Any] | None = None
    features_result: dict[str, Any] | None = None
    classification_result: dict[str, Any] | None = None
    plugin_result: dict[str, Any] | None = None

    # UI state
    show_advanced: bool = False
    log_messages: list[str] = field(default_factory=list)


# Default state instance
_DEFAULT_STATE = AppState()


_LAST_PROJECT_FILE = Path(__file__).resolve().parents[3] / ".last_project_root"


def _read_last_project_root() -> str | None:
    """The last-used project root as recorded, whether or not the folder still exists."""
    try:
        if _LAST_PROJECT_FILE.exists():
            return _LAST_PROJECT_FILE.read_text().strip() or None
    except Exception:
        pass
    return None


def _load_last_project_root() -> str | None:
    """Load the last-used project root from persistent file, if that folder still exists."""
    text = _read_last_project_root()
    if text and Path(text).is_dir():
        return text
    return None


def save_last_project_root(project_root: str) -> None:
    """Persist the current project root so it survives app restart."""
    try:
        _LAST_PROJECT_FILE.write_text(str(project_root))
    except Exception:
        pass


def init_state() -> None:
    """
    Initialize session state with defaults.

    Should be called at the start of the Streamlit app.
    Only initializes values that don't already exist.
    """
    # Initialize each field from AppState
    for field_name in AppState.__dataclass_fields__:
        if field_name not in st.session_state:
            default_value = getattr(_DEFAULT_STATE, field_name)
            # Handle mutable defaults
            if isinstance(default_value, (list, dict)):
                default_value = type(default_value)(default_value)
            st.session_state[field_name] = default_value

    # Restore last-used project root on fresh session so the app
    # reloads the correct processing_parameters.csv automatically.
    if not st.session_state.get("_project_root_restored"):
        last_root = _load_last_project_root()
        if last_root:
            st.session_state["project_root"] = last_root
        else:
            # Named but gone (moved, renamed, a drive not mounted): say so rather than open an
            # empty default project the user could mistake for theirs.
            st.session_state["_missing_last_project_root"] = _read_last_project_root()
        st.session_state["_project_root_restored"] = True
    # Text, like every value the sidebar's Project Root box holds: AppState's default is a Path,
    # which the widget sync used to replace with the CSV's string and the text box cannot take.
    if isinstance(st.session_state.get("project_root"), Path):
        st.session_state["project_root"] = str(st.session_state["project_root"])

    # CSV sync paths can leave this as a comma-separated string; normalize it
    # once at app startup so stage helpers always see a list.
    st.session_state["stages_completed"] = _normalize_completed_stages(st.session_state.get("stages_completed", []))


def _normalize_completed_stages(value: Any) -> list[str]:
    """Coerce persisted/loaded stage state into a canonical list[str]."""
    if value is None:
        return []
    if isinstance(value, str):
        return [stage.strip() for stage in value.split(",") if stage.strip()]
    if isinstance(value, (list, tuple, set)):
        normalized: list[str] = []
        seen: set[str] = set()
        for item in value:
            stage = str(item).strip()
            if stage and stage not in seen:
                normalized.append(stage)
                seen.add(stage)
        return normalized
    return []


def get_state(key: str, default: Any = None) -> Any:
    """
    Get a state value.

    Args:
        key: State key
        default: Default value if key not found

    Returns:
        State value or default
    """
    value = st.session_state.get(key, default)
    if key == "stages_completed":
        return _normalize_completed_stages(value)
    return value


def set_state(key: str, value: Any) -> None:
    """
    Set a state value.

    Args:
        key: State key
        value: Value to set
    """
    if key == "stages_completed":
        st.session_state[key] = _normalize_completed_stages(value)
        return
    st.session_state[key] = value


def init_widget_state_from_params(
    key: str,
    params: dict,
    default: Any,
    valid_values: list | None = None,
) -> None:
    """
    Initialize widget state from params if not already set by a widget.

    This function should be called BEFORE creating a widget with the given key.
    It restores saved preferences from params CSV on app restart while respecting
    Streamlit's widget-key ownership model.

    Args:
        key: The session state key (same as widget key)
        params: The params dictionary from get_params()
        default: Default value if not in params or invalid
        valid_values: Optional list of valid values to validate against

    Example:
        # Before creating a radio widget
        init_widget_state_from_params("input_mode", params, "Single Path", ["Single Path", "CSV File of Paths"])
        input_mode = st.radio("Mode", options=["Single Path", "CSV File of Paths"], key="input_mode")
    """
    # Check if this key was set by AppState defaults (init_state) vs by a widget
    # If it matches AppState default and params has a different value, prefer params
    appstate_default = getattr(_DEFAULT_STATE, key, None)
    current_value = st.session_state.get(key)

    # If key was set by init_state (matches AppState default), allow override from params.
    # Use hasattr to distinguish "default is None" from "no default at all".
    has_appstate_default = hasattr(_DEFAULT_STATE, key)
    should_override = key in st.session_state and has_appstate_default and current_value == appstate_default

    # Skip if key exists and wasn't set by init_state defaults
    if key in st.session_state and not should_override:
        return

    # Try to get value from params
    try:
        from .params import get_param

        saved_value = get_param(params, key, None)

        # Validate against allowed values if provided
        if saved_value is not None:
            if valid_values is not None and saved_value not in valid_values:
                saved_value = None

        # Use saved value or default
        if saved_value is not None:
            st.session_state[key] = saved_value
        elif key not in st.session_state:
            st.session_state[key] = default
    except Exception:
        if key not in st.session_state:
            st.session_state[key] = default


def _coerce_default_param_value(raw_default: str) -> Any:
    """Convert DEFAULT_PARAMS string values to typed widget defaults."""
    import re

    if not isinstance(raw_default, str):
        return raw_default
    lowered = raw_default.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if re.fullmatch(r"-?\d+", raw_default):
        return int(raw_default)
    if re.fullmatch(r"-?(?:\d+\.\d*|\d*\.\d+)", raw_default):
        return float(raw_default)
    return raw_default


#: Registry names that are also session keys the app owns. The CSV's copy is a record, not the
#: source: syncing project_root from the CSV made a copied or moved project (whose row names its
#: old folder) or a fresh CSV (an empty row) switch the app to another folder on startup.
#: stages_completed is read from the project's output tree (restore_completed_stages_from_disk):
#: syncing it marked an empty project's stages done when it imported another project's CSV.
_SESSION_OWNED_PARAMS = frozenset({"project_root", "stages_completed"})


def sync_widget_state_from_params(params: dict[str, str]) -> None:
    """Hydrate widget state from params CSV and clear derived widget keys.

    This is the app-wide CSV -> widget sync. It should run before pages render so
    widgets restore from processing_parameters.csv instead of stale session state
    or AppState defaults.
    """
    import re

    from .params import DEFAULT_PARAMS, get_cached_params_csv_path, get_param

    if not st.session_state.get("_params_widget_reload_required", False):
        return

    import logging as _log_mod

    _sync_log = _log_mod.getLogger("bfs2.widget_sync")

    signature = (
        str(get_cached_params_csv_path()),
        tuple((entry["Parameter"], str(params.get(entry["Parameter"], ""))) for entry in DEFAULT_PARAMS),
    )

    derived_widget_patterns = [
        r"^.+_sel$",
        r"^.+_select$",
        r"^.+_selector$",
        r"^.+_multiselect$",
        r"^(blackref|zatt|denoise)_ch_\d+_\d+$",
        r"^(blackref|zatt|denoise)_channels_synced_\d+$",
        r"^feat_ch_\d+$",
        r"^gpu_devices_select$",
        r"^feat_gpu_device_select$",
        r"^seg_gpu_devices_select$",
        r"^post_nvcomp_device_select$",
        r"^post_channel_select_-?\d+$",
        r"^step_.+$",
        r"^nuclei_channel_index_sel$",
        r"^nuclei_channel_index_secondary_sel$",
        r"^cyto_channel_index_sel$",
        r"^bf_channel_index_sel$",
        r"^csv_crop_roi_channel_sel$",
        r"^crop_z_channels$",
        r"^csv_crop_z_channels$",
        r"^crop_scene_select$",
        r"^csv_crop_scene_select$",
        r"^tp_range_input_.+$",
        r"^channels_to_process_input_.+$",
        r"^denoise_const_ch\d+_out_(min|max)$",
        r"^lf_lf_ch\d+_out_(min|max)$",
        r"^intensity_scene_\d+$",
    ]

    for key in list(st.session_state.keys()):
        if any(re.match(pattern, key) for pattern in derived_widget_patterns):
            del st.session_state[key]

    # Clear page-specific sync signatures so page-level widget syncs re-run
    # when params are reloaded (e.g., after cache clear + CSV reload).
    for sig_key in list(st.session_state.keys()):
        if isinstance(sig_key, str) and sig_key.endswith("_widget_sync_signature"):
            del st.session_state[sig_key]

    def _parse_int_list(value: Any) -> list[int]:
        if value is None:
            return []
        text = str(value).strip()
        if text in {"", "None"}:
            return []
        result = []
        for item in text.split(","):
            item = item.strip()
            if not item:
                continue
            try:
                result.append(int(item))
            except ValueError:
                continue
        return result

    multiselect_param_parsers: dict[str, Any] = {
        "feat_basic_metrics": lambda v: [item.strip() for item in str(v).split(",") if item.strip()],
        "feat_position_metrics": lambda v: [item.strip() for item in str(v).split(",") if item.strip()],
        "cls_annotation_image_sources": lambda v: [item.strip() for item in str(v).split(",") if item.strip()],
        "cls_annotation_mask_sources": lambda v: [item.strip() for item in str(v).split(",") if item.strip()],
        # Comma-list multiselects: hydrated as a string, "a,b" would be one option Streamlit cannot find.
        "emb_models": lambda v: [item.strip() for item in str(v).split(",") if item.strip()],
        "cls_feature_families": lambda v: [item.strip() for item in str(v).split(",") if item.strip()],
        "viz_image_sources": lambda v: [item.strip() for item in str(v).split(",") if item.strip()],
        "viz_mask_sources": lambda v: [item.strip() for item in str(v).split(",") if item.strip()],
        "crop_roi_channel": lambda v: [int(v)] if str(v).strip() not in {"", "None"} else [],
        "post_selected_tiff_targets": lambda v: [item.strip() for item in str(v).split("|") if item.strip()],
        "post_layer_name_components": lambda v: [item.strip() for item in str(v).split("|") if item.strip()],
        "post_selected_zarr_dirs": lambda v: [item.strip() for item in str(v).split("|") if item.strip()],
        "post_selected_artifact_items": lambda v: [item.strip() for item in str(v).split("|") if item.strip()],
        # --- profiling (W6): comma lists; "none" is the CLI's spelling of an empty list
        **{
            name: lambda v: [item.strip() for item in str(v).split(",") if item.strip() not in {"", "none"}]
            for name in ("prof_feature_families", "prof_corrections", "prof_tasks", "prof_embedding_methods")
        },
    }

    # Some params intentionally use non-widget sentinel strings in the CSV
    # schema (for example "auto"), but the visible widget is numeric. Those
    # widget keys must be hydrated with a typed fallback instead of the raw
    # sentinel string to avoid Streamlit type errors.
    widget_value_overrides: dict[str, Any] = {
        "track_search_radius": 50.0,
    }

    # Params that contain comma-separated lists (e.g., "0,1") must NOT be
    # coerced to int/float defaults — otherwise get_param tries int("0,1"),
    # fails, and silently returns the default "0", losing the user's value.
    _COMMA_LIST_PARAMS = {
        "gpu_devices",
        "gpu_device",
        "seg_gpu_devices",
        "seg_gpu_device",
        "track_gpu_devices",
        "track_gpu_device",
        "feat_gpu_device",
        "post_nvcomp_devices",
        "seg_roi_padding",
        "seg_merged_padding",
    }

    for entry in DEFAULT_PARAMS:
        name = entry["Parameter"]
        if name in _SESSION_OWNED_PARAMS:
            continue
        # Use the raw string default for comma-list params so get_param
        # returns the CSV value as-is instead of trying type conversion.
        if name in _COMMA_LIST_PARAMS:
            widget_default = entry["Value"]
        else:
            default_value = _coerce_default_param_value(entry["Value"])
            widget_default = widget_value_overrides.get(name, default_value)
        param_value = get_param(params, name, widget_default)
        parser = multiselect_param_parsers.get(name)
        final_value = parser(param_value) if parser is not None else param_value
        _sync_log.debug("SYNC SET: %s = %r", name, final_value)
        st.session_state[name] = final_value

    # Rehydrate custom widget aliases that are not param names directly but are
    # used by pages to render persisted controls.
    crop_roi_selection = st.session_state.get("crop_roi_channel", [])
    crop_z_selection = _parse_int_list(get_param(params, "crop_z_detect_channels", ""))
    st.session_state["csv_crop_roi_channel_sel"] = list(crop_roi_selection)
    st.session_state["crop_z_channels"] = list(crop_z_selection)
    st.session_state["csv_crop_z_channels"] = list(crop_z_selection)
    st.session_state["csv_crop_min_component_pct"] = float(get_param(params, "crop_min_component_pct", 30.0))
    st.session_state["csv_crop_pct"] = int(get_param(params, "crop_percentage", 115))
    st.session_state["csv_crop_xy_only_cb"] = bool(get_param(params, "crop_xy_only", False))
    st.session_state["csv_crop_use_gpu_cb"] = bool(get_param(params, "crop_use_gpu", True))
    st.session_state["csv_crop_remove_zero_padding_cb"] = bool(get_param(params, "crop_remove_zero_padding", False))
    st.session_state["csv_crop_apply_br_cb"] = bool(get_param(params, "crop_apply_br", True))
    st.session_state["csv_crop_use_specific_tp_cb"] = bool(get_param(params, "crop_use_specific_timepoint", False))
    st.session_state["csv_crop_tp"] = int(get_param(params, "crop_timepoint", 0)) + 1
    st.session_state["csv_crop_enabled_cb"] = bool(get_param(params, "crop_enabled", False))

    # Sync pipeline page input_mode alias so the selectbox picks up the CSV value
    input_mode_value = get_param(params, "input_mode", "Single Path")
    st.session_state["pipeline_input_mode"] = input_mode_value

    st.session_state["_widget_params_signature"] = signature
    st.session_state["_params_widget_reload_required"] = False
    _sync_log.info("SYNC COMPLETE: %d parameters hydrated from CSV into session_state", len(DEFAULT_PARAMS))


def reset_state(keys: list[str] | None = None) -> None:
    """
    Reset state to defaults.

    Args:
        keys: Specific keys to reset (None = all)
    """
    if keys is None:
        keys = list(AppState.__dataclass_fields__.keys())

    for key in keys:
        if key in AppState.__dataclass_fields__:
            default_value = getattr(_DEFAULT_STATE, key)
            if isinstance(default_value, (list, dict)):
                default_value = type(default_value)(default_value)
            st.session_state[key] = default_value


def reset_project_state() -> None:
    """
    Reset all project-specific state when project_root changes.

    This clears cached data from the previous project to prevent stale data
    from persisting (e.g., dataset_paths, csv_filepath, inspect results).
    """
    # Keys that hold project-specific data and should be cleared on project change
    project_state_keys = [
        # Data loading state
        "dataset_paths",
        "csv_filepath",
        "scanned_directory",
        "input_path",
        "bio_metadata",
        "csv_selected_path",
        # Selection state
        "selected_scenes",
        "selected_timepoints",
        "selected_channels",
        "channel_names",
        # Pipeline results
        "preprocess_result",
        "segmentation_result",
        "tracking_result",
        "features_result",
        "classification_result",
        "plugin_result",
        "stages_completed",
        # Intensity analysis state
        "input_intensity_results",
        "output_intensity_results",
        "input_intensity_scene",
        "output_intensity_scene",
        "output_is_float_stats",
        # Intensity analysis widget keys
        "intensity_scene_idx",
        "intensity_sample_count",
        # Crop state
        "crop_coords_calculated",
        # Internal flags
        "_stages_restored",
    ]

    for key in project_state_keys:
        if key in st.session_state:
            del st.session_state[key]


def update_progress(progress: float, message: str = "") -> None:
    """
    Update progress state.

    Args:
        progress: Progress value (0-1)
        message: Progress message
    """
    st.session_state["progress"] = progress
    st.session_state["progress_message"] = message


def add_log_message(message: str) -> None:
    """
    Add a log message to state.

    Args:
        message: Log message
    """
    if "log_messages" not in st.session_state:
        st.session_state["log_messages"] = []
    st.session_state["log_messages"].append(message)
    # Keep last 100 messages
    if len(st.session_state["log_messages"]) > 100:
        st.session_state["log_messages"] = st.session_state["log_messages"][-100:]


def get_pipeline_state() -> dict[str, Any]:
    """
    Get current pipeline state for API requests.

    Returns:
        Dictionary with pipeline configuration
    """
    return {
        "input_path": get_state("input_path"),
        "output_dir": get_state("output_dir"),
        "run_id": get_state("current_run_id"),
        "analysis_id": get_state("current_analysis_id"),
        "stages_completed": get_state("stages_completed", []),
    }


def add_completed_stage(stage: str, save_to_csv: bool = True) -> None:
    """
    Mark a stage as completed.

    Args:
        stage: Stage name to mark complete
        save_to_csv: Whether to persist to params CSV
    """
    _count_stage_report(stage)
    completed = _normalize_completed_stages(get_state("stages_completed", []))
    if stage not in completed:
        completed.append(stage)
        set_state("stages_completed", completed)

        # Persist to CSV for session recovery
        if save_to_csv:
            try:
                from .params import set_param

                set_param("stages_completed", ",".join(completed), save=True)
            except Exception as exc:  # noqa: BLE001 — logged, never fatal to the run
                # The in-memory marker above already stands, so the current
                # session proceeds correctly; what is lost is the *persisted*
                # record. That matters: a session reaped before the next write
                # takes the marker with it, and the stage re-runs from scratch on
                # resume -- the exact failure this file's callers try to avoid by
                # marking completion before any st.* call. Recovery falls back to
                # auto_detect_completed_stages(), so this degrades rather than
                # corrupts, but it must not do so silently.
                logger.warning(
                    "Could not persist completed stage %r to the params CSV (%s). The stage is "
                    "marked for this session only; a restart will fall back to detecting "
                    "completion from the output directories.",
                    stage,
                    exc,
                )


#: Session key: how many times each stage's action has answered for its stage (see stage_reports).
_STAGE_REPORTS = "_stage_reports"


def _count_stage_report(stage: str) -> None:
    reports = dict(st.session_state.get(_STAGE_REPORTS, {}))
    reports[stage] = reports.get(stage, 0) + 1
    st.session_state[_STAGE_REPORTS] = reports


def note_stage_skipped(stage: str) -> None:
    """A stage's action found nothing left to do (skip-if-exists) and is about to return.

    It marks nothing: whether the stage is complete is still what its marker says. It tells a
    pipeline run that the action answered for the stage, where an action that turns its inputs
    down returns without a word.
    """
    _count_stage_report(stage)


def stage_reports(stage: str) -> int:
    """How many times ``stage``'s action has answered for it in this session: completed, or nothing left to do.

    ``is_stage_completed`` cannot say what happened in the run at hand: an earlier run, or outputs
    found on disk, may have marked the stage. A count that rises across a run can.
    """
    return int(st.session_state.get(_STAGE_REPORTS, {}).get(stage, 0))


def is_stage_completed(stage: str) -> bool:
    """
    Check if a stage has been completed.

    Args:
        stage: Stage name to check

    Returns:
        True if stage is completed
    """
    completed = get_state("stages_completed", [])
    return stage in completed


def _nuclei_tracking_done(tracked: Path) -> bool:
    """Whether ``tracked/`` holds finished nuclei tracking.

    Tracking writes ``tracked/<masks>_tracked/<position>/tracking_data.json`` (never under
    ``segmented/``, where this used to look, so a reopened project was never marked as tracked).
    Done means some position has its tracks and none was stopped part-way. Structure tracking
    folders are another stage's output and are left out.
    """
    if not tracked.is_dir():
        return False
    from bfs2.segmentation.structure_segmentation import is_structure_tracked_path
    from bfs2.tracking.file_utils import TRACKING_IN_PROGRESS_FILE

    def _nuclei(name: str) -> bool:
        return any(not is_structure_tracked_path(found) for found in tracked.rglob(name))

    return _nuclei("tracking_data.json") and not _nuclei(TRACKING_IN_PROGRESS_FILE)


def auto_detect_completed_stages(project_root: Path | str) -> list[str]:
    """
    Auto-detect completed stages based on output directories.

    Args:
        project_root: Path to project root directory

    Returns:
        List of detected completed stage names
    """
    detected = []
    project = Path(project_root) if isinstance(project_root, str) else project_root

    # Check for preprocessed output
    preprocessed = project / "preprocessed"
    if preprocessed.exists() and any(preprocessed.rglob("*.tif")):
        detected.append("preprocessing")
        detected.append("load_data")  # If preprocessed exists, data was loaded

    # Check for segmentation output
    segmented = project / "segmented"
    if segmented.exists() and any(segmented.rglob("*_cp_masks*.tif")):
        detected.append("segmentation")
        if "load_data" not in detected:
            detected.append("load_data")

    # Check for nuclei tracking output
    if _nuclei_tracking_done(project / "tracked"):
        detected.append("tracking")

    # Check for features output
    features = project / "features"
    if features.exists():
        if any(features.glob("*.parquet")) or any(features.glob("*.csv")):
            detected.append("features")

    # Check for classification output
    classification = project / "classification"
    if classification.exists() and any(classification.glob("*.csv")):
        detected.append("classification")

    return detected


def restore_completed_stages_from_disk(project_root: Path | str | None = None) -> list[str]:
    """
    Restore completed stages from params CSV and/or auto-detect from disk.

    Args:
        project_root: Path to project root (uses session state if None)

    Returns:
        List of completed stages
    """
    # Get project root
    if project_root is None:
        project_root = get_state("project_root", "project")
    project = Path(project_root) if isinstance(project_root, str) else project_root

    # The OUTPUT TREE decides, not the parameters CSV.
    #
    # This used to seed `completed` from the CSV's `stages_completed` and then
    # UNION the disk detection into it. Nothing tied that CSV value to this
    # project, so reusing a parameters CSV against a new output path carried the
    # previous project's completed stages across: a brand-new empty project
    # reported preprocessing/segmentation/tracking as done, and the merged list
    # was written back to the CSV, making the false state permanent.
    #
    # auto_detect_completed_stages covers every stage the pipeline produces
    # (preprocessing, load_data, segmentation, tracking, features,
    # classification), so disk evidence alone is sufficient as well as
    # authoritative. A CSV claim that this project's tree does not corroborate is
    # exactly what must NOT survive.
    detected = auto_detect_completed_stages(project)
    completed = list(detected)

    # Update session state
    set_state("stages_completed", completed)

    # Write back unconditionally. The previous `if detected:` guard meant an empty
    # result left the CSV untouched, so a stale value survived the very run meant
    # to reset it.
    #
    # A failure here must NOT be swallowed. This write is now the mechanism that
    # clears stale state, so losing it silently reinstates the bug this function
    # exists to prevent: the session would show the right stages while the CSV
    # kept the wrong ones and reasserted them on the next load. Not raised,
    # because all five callers are Streamlit render paths in app.py and an
    # exception there takes the page down; surfaced instead, so it cannot pass
    # unnoticed.
    try:
        from .params import get_params, set_param

        # Only when it differs: an identical rewrite on every project open changed the file's
        # date and made the user's settings look freshly edited.
        if str(get_params().get("stages_completed", "")) != ",".join(completed):
            set_param("stages_completed", ",".join(completed), save=True)
    except Exception as exc:
        logger.error(
            "Could not write stages_completed=%r back to the parameters CSV for project %s: %s. "
            "The stage list shown is correct for this run, but the CSV still holds the previous "
            "value and will reassert it on the next load. Fix the CSV's permissions or path, then "
            "reselect the project.",
            ",".join(completed),
            project,
            exc,
        )
        st.error(
            f"Could not save the completed-stage list to the parameters CSV for {project}. "
            f"The stages shown are correct for this run, but the CSV still holds the previous "
            f"value and will reassert it next time this project is opened. "
            f"Check the CSV's location and permissions, then reselect the project. ({exc})"
        )

    return completed


def reset_all_stages() -> None:
    """Reset all stages to incomplete."""
    set_state("stages_completed", [])
    set_state("current_stage", PipelineStage.IDLE)
    set_state("is_processing", False)
    set_state("progress", 0.0)
    set_state("progress_message", "")
    set_state("preprocess_result", None)
    set_state("segmentation_result", None)
    set_state("tracking_result", None)
    set_state("features_result", None)
    set_state("classification_result", None)
    set_state("plugin_result", None)
