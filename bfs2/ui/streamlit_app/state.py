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

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import streamlit as st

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
    "reset_all_stages",
    "auto_detect_completed_stages",
    "restore_completed_stages_from_disk",
    "init_widget_state_from_params",
]

# List of pipeline stages in correct order
STAGES = [
    "load_data",
    "preprocessing",
    "segmentation",
    "features",
    "classification",
    "tracking",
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

    # Input mode
    input_mode: str = "Single Path"  # "Single Path" or "CSV File of Paths"
    input_path: Path | None = None
    output_dir: Path = field(default_factory=lambda: Path("project"))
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
    denoise_enabled: bool = True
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
    feat_measurements: list[str] = field(
        default_factory=lambda: ["intensity", "shape", "texture"]
    )
    feat_use_gpu: bool = True
    feat_output_format: str = "parquet"

    # Results
    preprocess_result: dict[str, Any] | None = None
    segmentation_result: dict[str, Any] | None = None
    tracking_result: dict[str, Any] | None = None
    features_result: dict[str, Any] | None = None
    classification_result: dict[str, Any] | None = None

    # UI state
    show_advanced: bool = False
    log_messages: list[str] = field(default_factory=list)


# Default state instance
_DEFAULT_STATE = AppState()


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


def get_state(key: str, default: Any = None) -> Any:
    """
    Get a state value.

    Args:
        key: State key
        default: Default value if key not found

    Returns:
        State value or default
    """
    return st.session_state.get(key, default)


def set_state(key: str, value: Any) -> None:
    """
    Set a state value.

    Args:
        key: State key
        value: Value to set
    """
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

    # If key was set by init_state (matches AppState default), allow override from params
    should_override = (
        key in st.session_state
        and appstate_default is not None
        and current_value == appstate_default
    )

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
    completed = get_state("stages_completed", [])
    if stage not in completed:
        completed.append(stage)
        set_state("stages_completed", completed)

        # Persist to CSV for session recovery
        if save_to_csv:
            try:
                from .params import set_param
                set_param("stages_completed", ",".join(completed), save=True)
            except Exception:
                pass  # Silently ignore if params not available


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

    # Check for tracked masks
    if segmented.exists() and any(segmented.rglob("*_tracked.tif")):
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

    completed = []

    # First, try to load from params CSV
    try:
        from .params import get_param, get_params
        params = get_params()
        saved_stages = get_param(params, "stages_completed", "")
        if saved_stages:
            completed = [s.strip() for s in saved_stages.split(",") if s.strip()]
    except Exception:
        pass

    # Then, auto-detect from disk and merge
    detected = auto_detect_completed_stages(project)
    for stage in detected:
        if stage not in completed:
            completed.append(stage)

    # Update session state
    set_state("stages_completed", completed)

    # Save back to CSV if we detected new stages
    if detected:
        try:
            from .params import set_param
            set_param("stages_completed", ",".join(completed), save=True)
        except Exception:
            pass

    return completed


def reset_all_stages() -> None:
    """Reset all stages to incomplete."""
    set_state("stages_completed", [])
    set_state("current_stage", PipelineStage.IDLE)
    set_state("preprocess_result", None)
    set_state("segmentation_result", None)
    set_state("tracking_result", None)
    set_state("features_result", None)
    set_state("classification_result", None)
