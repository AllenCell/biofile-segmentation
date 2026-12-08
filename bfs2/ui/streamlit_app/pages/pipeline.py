"""
Pipeline Page for BFS2 Streamlit UI.

Handles batch processing configuration, CSV path selection,
scene selection, and full pipeline execution.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from ..assistant_panel import pressed_by_assistant
from ..background_jobs import JobState, get_job, pipeline_run, record_pipeline_run
from ..params import batch_update_params, get_param, get_params, reload_params_from_csv, set_param
from ..script_control import SCRIPT_CONTROL_EXCEPTIONS as _SCRIPT_CONTROL_EXCEPTIONS
from ..stage_context import apply_force_rerun, widgets_offscreen
from ..stage_context import force_rerun as force_rerun_scope
from ..stage_jobs import (
    active_job,
    apply_completion,
    finish_render,
    render_job_panel,
    start_or_attach,
    stop_active_job,
)
from ..state import (
    STAGES,
    add_completed_stage,
    get_state,
    is_stage_completed,
    reset_all_stages,
    set_state,
    stage_reports,
)
from ..state_manager import sm
from ..ui_kit import page_header, section, subsection

logger = logging.getLogger(__name__)


def _as_bool(value: str | bool | None, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes", "on")


#: The page's tabs. Keyed, so the Claude assistant can open the one holding what it changed or presses.
PIPELINE_TAB_KEY = "pipeline_tab"
PIPELINE_TABS = ("Data Selection", "Pipeline Steps", "Run Pipeline", "Progress")


def pipeline_tab_for(names: set[str]) -> str | None:
    """The tab that shows these settings (the steps win: they decide what a run does), or None.

    Where each setting is drawn comes from this page's own source (``setting_tabs``).
    """
    from ..setting_tabs import setting_tab

    shown = {tab.label for name in names if (tab := setting_tab(name)) is not None and tab.page == "pipeline"}
    for label in ("Pipeline Steps", "Run Pipeline", "Data Selection"):
        if label in shown:
            return label
    return None


def render_pipeline_page():
    """Render the Pipeline page."""
    page_header("Pipeline", subtitle="Choose the input data, pick the steps to run and start the pipeline.")

    render_presets()
    params = get_params()
    project_root = Path(get_state("project_root", "project"))

    if st.session_state.get(PIPELINE_TAB_KEY) not in PIPELINE_TABS:
        st.session_state.pop(PIPELINE_TAB_KEY, None)
    tabs = st.tabs(list(PIPELINE_TABS), key=PIPELINE_TAB_KEY, on_change="rerun")

    # ==================== DATA SELECTION ====================
    with tabs[0]:
        render_data_selection_tab(params, project_root)

    # ==================== PIPELINE STEPS ====================
    with tabs[1]:
        render_steps_tab(params)

    # ==================== RUN PIPELINE ====================
    with tabs[2]:
        render_run_tab(params, project_root)

    # ==================== PROGRESS ====================
    with tabs[3]:
        render_progress_tab(params, project_root)


def render_data_selection_tab(params: dict, project_root: Path):
    """Render data selection and CSV path management tab."""
    section("Input Mode")

    input_modes = ["Single Path", "CSV File of Paths", "Directory Scan"]
    sm.selectbox(
        "Input Mode",
        "_pipeline_input_mode_select",
        options=input_modes,
        default="Single Path",
        param_name="input_mode",
        help="Choose how to specify input data",
    )
    input_mode = sm.get("_pipeline_input_mode_select")

    st.divider()

    if input_mode == "Single Path":
        render_single_path_selection(params)
    elif input_mode == "CSV File of Paths":
        render_csv_path_selection(params, project_root)
    elif input_mode == "Directory Scan":
        render_directory_scan(params, project_root)


def render_single_path_selection(params: dict):
    """Render single path selection."""
    section("Single Input File")

    sm.text_input(
        "Input File Path",
        "pipeline_single_path",
        default="",
        param_name="raw",
        help="Path to ND2, CZI, or TIFF file",
    )
    raw_path = sm.get("pipeline_single_path", "")

    if raw_path and Path(raw_path).exists():
        # Check if the path is a CSV file (likely a file paths list, not an image)
        if raw_path.lower().endswith(".csv"):
            st.warning(
                f"The path '{Path(raw_path).name}' is a CSV file. "
                "Switch to 'CSV File of Paths' mode to process file lists."
            )
            return

        st.success(f"File found: {Path(raw_path).name}")

        # Show quick metadata. Through extract_metadata, not BioImage, so an ND2
        # is read by RemoteND2Reader like every other stage -- a file whose
        # experiment record never finalized used to render "Could not read
        # metadata" here while the pipeline processed it perfectly well.
        try:
            from bfs2.io.metadata_extractor import extract_metadata

            meta = extract_metadata(raw_path)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Scenes", meta.n_scenes)
            with col2:
                st.metric("Timepoints", meta.n_timepoints or 1)
            with col3:
                st.metric("Channels", meta.n_channels or 1)

        except Exception:
            st.info("Could not read metadata")
    elif raw_path:
        st.error("File not found")


def render_csv_path_selection(params: dict, project_root: Path):
    """Render CSV file path selection with scene filtering."""
    section("CSV File of Paths")

    # CSV file upload/path
    sm.text_input(
        "CSV File Path",
        "pipeline_csv_path",
        default="",
        param_name="csv_filepath",
    )
    csv_path = sm.get("pipeline_csv_path", "")

    uploaded_csv = st.file_uploader(
        "Or upload CSV",
        type=["csv"],
        key="pipeline_csv_upload",
    )

    if uploaded_csv is not None:
        try:
            df = pd.read_csv(uploaded_csv)
            set_state("dataset_paths", df)
            # Save to project
            csv_save_path = project_root / "input_paths.csv"
            csv_save_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(csv_save_path, index=False)
            set_param("csv_filepath", str(csv_save_path), save=True)
            st.success(f"Loaded {len(df)} entries from CSV")
        except Exception as e:
            st.error(f"Failed to load CSV: {e}")

    # Load from path
    if csv_path and Path(csv_path).exists():
        if st.button("Load CSV", key="load_csv_paths") or pressed_by_assistant("load_csv_paths"):
            try:
                df = pd.read_csv(csv_path)
                set_state("dataset_paths", df)
                st.success(f"Loaded {len(df)} entries")
            except Exception as e:
                st.error(f"Failed to load: {e}")

    # Display loaded CSV with selection
    dataset_paths = get_state("dataset_paths")
    if dataset_paths is not None and isinstance(dataset_paths, pd.DataFrame) and not dataset_paths.empty:
        st.divider()
        subsection("Scene Selection")

        # Detect column types
        path_col = None
        scene_col = None

        for col in dataset_paths.columns:
            col_lower = col.lower()
            if "path" in col_lower or "file" in col_lower:
                path_col = col
            if "scene" in col_lower or "position" in col_lower or "fov" in col_lower:
                scene_col = col

        if path_col is None:
            path_col = dataset_paths.columns[0]

        st.caption(f"Path column: {path_col}")

        # Selection interface
        col1, col2 = st.columns(2)

        with col1:
            sm.checkbox(
                "Select All",
                "pipeline_select_all",
                default=True,
            )
            select_all = sm.get("pipeline_select_all")

        with col2:
            num_selected = 0
            if not select_all:
                sm.number_input(
                    "Number to Process (0=all)",
                    "pipeline_num_select",
                    default=0,
                    min_value=0,
                    max_value=len(dataset_paths),
                )
                num_selected = sm.get("pipeline_num_select", 0)

        # Filter by scene if column exists
        if scene_col:
            subsection("Filter by Scene")
            unique_scenes = sorted(dataset_paths[scene_col].unique())

            # The saved pipeline_selected_scenes is the selection (empty = all), so a value set
            # elsewhere (the Claude assistant, a loaded CSV) shows here. Delete the key before
            # creating the widget to avoid the key/default conflict.
            _scene_sel = selected_scenes_for(params, unique_scenes)
            st.session_state.pop("pipeline_scenes", None)

            def _on_pipeline_scenes_change():
                _sel = st.session_state.get("pipeline_scenes", [])
                # "All scenes selected" == "no filter": persist "" so a later
                # stale-scene mismatch cannot strand the run on zero files.
                if _sel == unique_scenes:
                    set_param("pipeline_selected_scenes", "", save=True)
                else:
                    set_param("pipeline_selected_scenes", ",".join(map(str, _sel)), save=True)

            scene_selection = st.multiselect(
                "Select Scenes",
                options=unique_scenes,
                default=_scene_sel,
                key="pipeline_scenes",
                on_change=_on_pipeline_scenes_change,
            )

            # Apply scene filter
            filtered_df = dataset_paths[dataset_paths[scene_col].isin(scene_selection)]
        else:
            filtered_df = dataset_paths

        # Show preview
        with st.expander("Preview Dataset", expanded=False):
            if select_all:
                display_df = filtered_df
            elif num_selected > 0:
                display_df = filtered_df.head(num_selected)
            else:
                display_df = filtered_df

            st.dataframe(display_df, width="stretch")
            st.caption(f"Showing {len(display_df)} of {len(dataset_paths)} entries")

        # Save selected subset
        if st.button("Save Selection", key="save_selection") or pressed_by_assistant("save_selection"):
            selection_path = project_root / "selected_paths.csv"
            selection_path.parent.mkdir(parents=True, exist_ok=True)
            if select_all:
                filtered_df.to_csv(selection_path, index=False)
            elif num_selected > 0:
                filtered_df.head(num_selected).to_csv(selection_path, index=False)
            else:
                filtered_df.to_csv(selection_path, index=False)
            st.success(f"Selection saved to: {selection_path}")


def selected_scenes_for(params: dict, unique_scenes: list) -> list:
    """The scenes the saved ``pipeline_selected_scenes`` selects, compared as text; all when none match."""
    raw = str(get_param(params, "pipeline_selected_scenes", "") or "")
    wanted = {s.strip() for s in raw.split(",") if s.strip()}
    chosen = [scene for scene in unique_scenes if str(scene) in wanted]
    return chosen or list(unique_scenes)


def render_directory_scan(params: dict, project_root: Path):
    """Render directory scanning options."""
    section("Directory Scan")

    sm.text_input(
        "Directory to Scan",
        "pipeline_scan_dir",
        default="",
        param_name="scanned_directory",
    )
    scan_dir = sm.get("pipeline_scan_dir", "")

    col1, col2 = st.columns(2)

    with col1:
        sm.text_input(
            "File Pattern",
            "scan_pattern",
            default="*.nd2",
            help="Glob pattern for files (e.g., *.nd2, *.czi, *.lif, *.dv, **/*.tif)",
        )
        file_pattern = sm.get("scan_pattern", "*.nd2")

    with col2:
        sm.checkbox(
            "Recursive Search",
            "scan_recursive",
            default=False,
        )
        recursive = sm.get("scan_recursive")

    if scan_dir and Path(scan_dir).exists():
        if st.button("Scan Directory", key="scan_dir_btn") or pressed_by_assistant("scan_dir_btn"):
            scan_path = Path(scan_dir)
            if recursive:
                pattern = f"**/{file_pattern}"
            else:
                pattern = file_pattern

            files = list(scan_path.glob(pattern))
            if files:
                df = pd.DataFrame(
                    {
                        "path": [str(f) for f in files],
                        "filename": [f.name for f in files],
                        "size_mb": [f.stat().st_size / 1024 / 1024 for f in files],
                    }
                )
                set_state("dataset_paths", df)
                st.success(f"Found {len(files)} files")

                # Save to CSV
                csv_path = project_root / "scanned_paths.csv"
                csv_path.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(csv_path, index=False)
                set_param("csv_filepath", str(csv_path), save=True)
            else:
                st.warning("No files found matching pattern")
    elif scan_dir:
        st.error("Directory not found")


_PRESET_KEY = "pipeline_preset_choice"
_PRESET_FEEDBACK_KEY = "_pipeline_preset_feedback"


def render_presets() -> None:
    """Presets: recipes the user validated that have since run cleanly, applied here without Claude.

    Applying writes the preset's processing settings and ``recipe_id``; the input, channel
    roles, calibration and crop box stay, and the run's OME-Zarr outputs record the recipe.
    """
    from bfs2.recipes import RECIPE_PARAM, MemoryStore, RecipeRefused, recipe_differences

    store = MemoryStore()
    try:
        presets = store.presets()
    except OSError as exc:
        st.caption(f"Presets: the recipe store at {store.root} cannot be read ({exc}).")
        return
    params = get_params()
    current = params.get(RECIPE_PARAM, "")
    label = f"Presets ({len(presets)})" + (f"; settings from {current}" if current else "")
    feedback = st.session_state.pop(_PRESET_FEEDBACK_KEY, None)
    with st.expander(label, expanded=feedback is not None):
        if feedback:
            (st.success if feedback[0] == "success" else st.error)(feedback[1])
        st.caption(
            "Settings saved from successful runs that you validated in the Claude window and that have "
            f"since run cleanly. Applying one sets the processing settings only: set the input, channels and "
            f"calibration for your data. Store: {store.root}"
        )
        if not presets:
            st.info("No presets yet. Validated recipes become presets once they have run cleanly again.")
            return
        by_id = {p["recipe_id"]: p for p in presets}
        if st.session_state.get(_PRESET_KEY) not in by_id:
            st.session_state[_PRESET_KEY] = next(iter(by_id))
        choice = st.selectbox("Preset", list(by_id), key=_PRESET_KEY, format_func=lambda i: f"{i}: {by_id[i]['data']}")
        chosen = by_id[choice]
        stats = chosen["validation"]
        st.caption(f"{stats['n_runs_ok']} run(s) ok, last ok {stats['last_ok']}. {chosen['notes']}")
        if chosen["warning"]:
            st.warning(chosen["warning"])
        try:
            differences = recipe_differences(store.recipe_params(choice), params)
        except (OSError, ValueError) as exc:
            st.error(f"The preset's settings cannot be read: {exc}")
            return
        if differences:
            st.dataframe(
                pd.DataFrame([{"Setting": n, "Now": now, "Preset": value} for n, (value, now) in differences.items()]),
                hide_index=True,
                width="stretch",
            )
        else:
            st.caption("The current settings already match this preset.")
        if st.button("Apply preset", key="pipeline_preset_apply", type="primary") or pressed_by_assistant(
            "pipeline_preset_apply"
        ):
            try:
                updates = {name: value for name, (value, _now) in differences.items()}
                updates[RECIPE_PARAM] = choice
                batch_update_params(updates, save=True, backup=True)
                reload_params_from_csv()
                st.session_state[_PRESET_FEEDBACK_KEY] = (
                    "success",
                    f"Applied {choice}: {len(differences)} setting(s) changed. A backup of the CSV was kept.",
                )
            except (OSError, ValueError, RecipeRefused) as exc:
                st.session_state[_PRESET_FEEDBACK_KEY] = ("error", f"{choice} was not applied: {exc}")
            st.rerun()


def render_steps_tab(params: dict):
    """Render pipeline steps configuration tab."""
    section("Pipeline Steps")
    st.info("Enable/disable processing steps and adjust their order")

    # Define all steps
    steps = [
        ("pipeline_run_preprocess", "Preprocessing", "Black reference, Z-attenuation, denoising"),
        ("pipeline_run_segment", "Segmentation", "Cellpose nuclei/cytoplasm detection"),
        ("pipeline_run_features", "Feature Extraction", "GPU-accelerated measurements"),
        ("pipeline_run_classify", "Classification", "ML-based cell state classification"),
        ("pipeline_run_profiling", "Profiling", "Well profiles and retrieval metrics (plates)"),
        ("pipeline_run_track", "Tracking", "Cell linking across timepoints"),
        ("pipeline_run_plugins", "Plugins", "Run selected plugins (custom analyses)"),
        ("pipeline_run_postprocess", "Postprocessing", "OME-Zarr export, manifests"),
    ]

    for param_name, step_name, description in steps:
        col1, col2 = st.columns([0.05, 0.95], vertical_alignment="center")

        # Default disabled for classify, plugins; enabled for others
        default_disabled = param_name in (
            "pipeline_run_classify",
            "pipeline_run_profiling",
            "pipeline_run_plugins",
        )

        with col1:
            sm.checkbox(
                step_name,
                f"step_{param_name}",
                default=not default_disabled,
                param_name=param_name,
                label_visibility="collapsed",
            )
            enabled = sm.get(f"step_{param_name}")

        with col2:
            if enabled:
                st.markdown(f"**{step_name}**")
                st.caption(description)
            else:
                st.markdown(f"~~{step_name}~~")
                st.caption(f"_{description}_")

        # Show postprocess pointer when postprocessing is enabled
        if param_name == "pipeline_run_postprocess" and enabled:
            st.caption(
                "OME-Zarr conversion, network copy, and manifest generation are configured on the Postprocessing page."
            )

        st.divider()

    # Quick presets
    section("Quick Presets")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("Full Pipeline", width="stretch", key="pipeline_steps_full") or pressed_by_assistant(
            "pipeline_steps_full"
        ):
            for param_name, _, _ in steps:
                set_param(param_name, "true", save=True)
            st.rerun()

    with col2:
        if st.button("Seg + Track Only", width="stretch", key="pipeline_steps_seg_track") or pressed_by_assistant(
            "pipeline_steps_seg_track"
        ):
            set_param("pipeline_run_preprocess", "true", save=True)
            set_param("pipeline_run_segment", "true", save=True)
            set_param("pipeline_run_features", "false", save=True)
            set_param("pipeline_run_classify", "false", save=True)
            set_param("pipeline_run_track", "true", save=True)
            set_param("pipeline_run_postprocess", "false", save=True)
            st.rerun()

    with col3:
        if st.button("Features Only", width="stretch", key="pipeline_steps_features") or pressed_by_assistant(
            "pipeline_steps_features"
        ):
            set_param("pipeline_run_preprocess", "true", save=True)
            set_param("pipeline_run_segment", "true", save=True)
            set_param("pipeline_run_features", "true", save=True)
            set_param("pipeline_run_classify", "false", save=True)
            set_param("pipeline_run_track", "false", save=True)
            set_param("pipeline_run_postprocess", "false", save=True)
            st.rerun()


def render_run_tab(params: dict, project_root: Path):
    """Render pipeline execution tab."""
    section("Run Pipeline")

    # Summary
    subsection("Configuration Summary")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Input:**")
        input_mode = get_param(params, "input_mode", "Single Path")
        st.write(f"Mode: {input_mode}")

        if input_mode == "Single Path":
            raw_path = get_param(params, "raw", "")
            st.write(f"File: {Path(raw_path).name if raw_path else 'Not set'}")
        elif input_mode == "CSV File of Paths":
            dataset_paths = get_state("dataset_paths")
            if dataset_paths is not None and isinstance(dataset_paths, pd.DataFrame):
                st.write(f"Entries: {len(dataset_paths)}")

        st.markdown("**Output:**")
        st.write(f"Project: {project_root}")

    with col2:
        st.markdown("**Enabled Steps:**")
        steps = [
            ("pipeline_run_preprocess", "Preprocess"),
            ("pipeline_run_segment", "Segment"),
            ("pipeline_run_features", "Features"),
            ("pipeline_run_classify", "Classify"),
            ("pipeline_run_profiling", "Profile"),
            ("pipeline_run_track", "Track"),
            ("pipeline_run_plugins", "Plugins"),
            ("pipeline_run_postprocess", "Postprocess"),
        ]
        enabled_steps = [name for param, name in steps if get_param(params, param, True)]
        for step in enabled_steps:
            st.write(f"- {step}")

    st.divider()

    # Run options
    col1, col2 = st.columns(2)

    with col1:
        sm.checkbox(
            "Dry Run (validate only)",
            "pipeline_dry_run",
            default=False,
            help="Check configuration without running",
        )
        dry_run = sm.get("pipeline_dry_run", False)

        sm.selectbox(
            "Continue From",
            "pipeline_continue_from",
            options=["beginning", "last_completed", "preprocessing", "segmentation", "features", "tracking"],
            default="beginning",
            help="Resume from a specific stage",
        )
        continue_from = sm.get("pipeline_continue_from", "beginning")

    with col2:
        sm.checkbox(
            "Force Rerun All",
            "pipeline_force_rerun",
            default=False,
            help=(
                "Ignore existing outputs: overrides every stage's skip-if-exists for "
                "this run only. The per-page checkboxes keep their saved values."
            ),
        )
        force_rerun = sm.get("pipeline_force_rerun", False)
        sm.checkbox(
            "Use GPU",
            "pipeline_use_gpu",
            default=True,
            help="Classify, plugins and postprocess run with GPU enabled; the other stages use their pages' settings.",
        )
        sm.checkbox(
            "Continue on error",
            "pipeline_continue_on_error",
            default=False,
            help="Keep going with the remaining stages and files after a failure.",
        )

    st.divider()

    # Run buttons
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if st.button("Save Parameters", key="save_params_pipeline", width="stretch") or pressed_by_assistant(
            "save_params_pipeline"
        ):
            from ..params import save_params_csv_simple

            save_params_csv_simple()
            st.success("Parameters saved")

    with col2:
        if st.button(
            "Save & Run Pipeline", key="pipeline_run_btn", type="primary", width="stretch"
        ) or pressed_by_assistant("pipeline_run_btn"):
            from ..params import save_params_csv_simple

            save_params_csv_simple()
            if dry_run:
                validate_pipeline(params, project_root)
            else:
                run_full_pipeline(params, project_root, continue_from, force_rerun)

    with col3:
        if st.button("Reset Progress", width="stretch"):
            reset_all_stages()
            st.success("Pipeline progress reset")
            st.rerun()

    with col4:
        if st.button(
            "Stop Pipeline", key="pipeline_stop_btn", width="stretch", type="secondary"
        ) or pressed_by_assistant("pipeline_stop_btn"):
            stop_pipeline(project_root)
            st.warning("Stop requested: the running stage stops after its current item and no later stage starts")

    render_pending_run(params, project_root)


def stop_pipeline(project_root: Path) -> None:
    """Stop a Pipeline-page run, including one whose script run was detached.

    The click itself reruns the page, which detaches a running pipeline (it is remembered as a
    pending run that resumes when its stage finishes). So a stop also drops that pending run and
    asks the in-flight stage job to stop: setting the flag alone let the resumed run carry on.
    """
    from bfs2.utils.stop_flag import request_stop

    set_state("pipeline_stop_requested", True)
    # The classify/plugins/postprocess job checks between files.
    for fallback_stage in _FALLBACK_ONLY_STAGES:
        stop_active_job(_job_stage_name(fallback_stage), project_root)
    pending = _take_pending_run(project_root)
    run = pipeline_run(project_root)
    outcome = None if run is None else run.get("outcome")
    if pending is None and (run is None or (outcome is not None and not str(outcome).startswith("detached"))):
        return  # no pipeline run: a stage started on its own page is not this button's to stop
    # The action stages stop at the flag between items.
    request_stop(project_root)
    in_flight = pending.in_flight if pending is not None else (run or {}).get("current")
    if in_flight:
        stop_active_job(_job_stage_name(in_flight), project_root)
    record_pipeline_run(project_root, outcome="stopped")
    if pending is not None:
        save_run_history(project_root, pending.stages, f"stopped during {pending.in_flight}")
        logger.info("[pipeline] stopped while detached during %s", pending.in_flight)


def render_progress_tab(params: dict, project_root: Path):
    """Render pipeline progress tab."""
    section("Pipeline Progress")

    # Overall progress
    completed = sum(1 for s in STAGES if is_stage_completed(s))
    total = len(STAGES)

    st.progress(completed / total if total > 0 else 0)
    st.caption(f"Completed: {completed} / {total} stages")

    # Per-stage status
    st.divider()
    subsection("Stage Status")

    stage_names = {
        "load_data": "Load Data",
        "preprocessing": "Preprocessing",
        "segmentation": "Segmentation",
        "features": "Features",
        "classification": "Classification",
        "tracking": "Tracking",
        "postprocessing": "Postprocessing",
    }

    for stage in STAGES:
        col1, col2, col3 = st.columns([0.3, 0.5, 0.2], vertical_alignment="center")

        with col1:
            st.write(stage_names.get(stage, stage.title()))

        with col2:
            if is_stage_completed(stage):
                st.success("Completed")
            else:
                st.info("Pending")

        with col3:
            # Check for output files
            stage_outputs = get_stage_outputs(stage, project_root)
            if stage_outputs:
                st.caption(f"{len(stage_outputs)} files")

    # Logs
    st.divider()
    subsection("Recent Logs")

    log_messages = get_state("log_messages", [])
    if log_messages:
        for msg in log_messages[-20:]:
            st.caption(msg)
    else:
        st.caption("No log messages yet")

    # Refresh button
    if st.button("Refresh Status", width="stretch", key="pipeline_refresh_status") or pressed_by_assistant(
        "pipeline_refresh_status"
    ):
        st.rerun()


def get_stage_outputs(stage: str, project_root: Path) -> list:
    """Get list of output files for a stage."""
    outputs = []

    stage_dirs = {
        "preprocessing": ["preprocessed"],
        "segmentation": ["masks"],
        "features": ["features"],
        "tracking": ["tracks"],
        "classification": ["classification"],
        "postprocessing": ["zarr_output", "manifests"],
    }

    for dir_name in stage_dirs.get(stage, []):
        stage_dir = project_root / dir_name
        if stage_dir.exists():
            outputs.extend(list(stage_dir.glob("*")))

    return outputs


def validate_pipeline(params: dict, project_root: Path):
    """Validate pipeline configuration."""
    st.info("Validating pipeline configuration...")

    errors = []
    warnings = []

    # Check input
    input_mode = get_param(params, "input_mode", "Single Path")
    if input_mode == "Single Path":
        raw_path = get_param(params, "raw", "")
        if not raw_path:
            errors.append("No input file specified")
        elif not Path(raw_path).exists():
            errors.append(f"Input file not found: {raw_path}")
    elif input_mode == "CSV File of Paths":
        dataset_paths = get_state("dataset_paths")
        if dataset_paths is None or not isinstance(dataset_paths, pd.DataFrame) or dataset_paths.empty:
            errors.append("No CSV data loaded")

    # Check output directory
    if not project_root.exists():
        warnings.append(f"Project directory will be created: {project_root}")

    # Check enabled steps
    steps_enabled = any(
        [
            get_param(params, "pipeline_run_preprocess", True),
            get_param(params, "pipeline_run_segment", True),
            get_param(params, "pipeline_run_features", True),
            get_param(params, "pipeline_run_track", True),
        ]
    )
    if not steps_enabled:
        errors.append("No processing steps enabled")

    # Report results
    if errors:
        st.error("Validation Failed:")
        for err in errors:
            st.error(f"- {err}")
    else:
        st.success("Validation Passed!")

    if warnings:
        st.warning("Warnings:")
        for warn in warnings:
            st.warning(f"- {warn}")


# (UI stage key, default enabled, CLI stage name) — pipeline execution order
# matches bfs2.cli.BFS2CLI.batch default: preprocess → segment → features → classify → track → plugins → postprocess.
# Plugins run before postprocess so plugin outputs land on disk in time for postprocess to package them
# into OME-Zarr and the project manifest.
PIPELINE_STAGE_MAPPING: list[tuple[str, bool, str]] = [
    ("pipeline_run_preprocess", True, "preprocess"),
    ("pipeline_run_segment", True, "segment"),
    ("pipeline_run_features", True, "features"),
    ("pipeline_run_classify", False, "classify"),
    ("pipeline_run_profiling", False, "profiling"),
    ("pipeline_run_track", True, "track"),
    ("pipeline_run_plugins", False, "plugins"),
    ("pipeline_run_postprocess", False, "postprocess"),
]


def _compute_enabled_stages(params: dict) -> list[str]:
    """Return the list of CLI stage names enabled in params, in pipeline order."""
    enabled: list[str] = []
    for key, default, cli_name in PIPELINE_STAGE_MAPPING:
        if _as_bool(get_param(params, key, default), default=default):
            enabled.append(cli_name)
    return enabled


def _detect_scene_column(dataset_paths: pd.DataFrame) -> str | None:
    """Return the dataset_paths column that holds the scene/position id, if any.

    Mirrors the column detection used in the Data Selection tab, but skips
    path-like columns (e.g. ``scene_path`` contains "scene" yet holds a file
    path, not a scene id).
    """
    for col in dataset_paths.columns:
        col_lower = str(col).lower()
        if "path" in col_lower or "file" in col_lower:
            continue
        if "scene" in col_lower or "position" in col_lower or "fov" in col_lower:
            return col
    return None


def _filter_dataset_paths_by_scene(params: dict, dataset_paths: pd.DataFrame) -> pd.DataFrame:
    """Restrict the file list to the persisted scene selection.

    Reads the canonical ``pipeline_selected_scenes`` key (comma-separated,
    persisted by the Data tab multiselect). An empty/absent value means "all
    scenes" and the frame is returned unchanged. If the file list has no scene
    column, the filter is a no-op.
    """
    raw = str(get_param(params, "pipeline_selected_scenes", "") or "")
    selected = [s.strip() for s in raw.split(",") if s.strip()]
    if not selected:
        return dataset_paths

    scene_col = _detect_scene_column(dataset_paths)
    if scene_col is None:
        return dataset_paths

    # Compare as strings so a numeric scene column matches the CSV-persisted tokens.
    mask = dataset_paths[scene_col].astype(str).isin(set(selected))
    return dataset_paths[mask]


def _build_file_infos(params: dict, dataset_paths: pd.DataFrame | None) -> list[dict]:
    """Build the per-file info list used to drive BFS2CLI._run_batch_pipeline.

    Mirrors bfs2.cli.BFS2CLI.batch()'s file_infos construction so the Run
    Pipeline tab executes through the same code path as headless `bfs batch`.
    """
    input_mode = get_param(params, "input_mode", "Single Path")
    if input_mode == "CSV File of Paths":
        if dataset_paths is None or not isinstance(dataset_paths, pd.DataFrame) or dataset_paths.empty:
            raise ValueError(
                "CSV File of Paths mode is selected but no file list is loaded. Load a file list on the Data tab first."
            )
        path_column = next(
            (col for col in ("scene_path", "path", "file_path", "input_path") if col in dataset_paths.columns),
            None,
        )
        if path_column is None:
            raise ValueError(
                "File list is missing a path column. Expected one of: "
                f"scene_path, path, file_path, input_path. Found: {list(dataset_paths.columns)}"
            )

        # Apply the persisted scene filter so the Run tab only processes the
        # scenes the user selected on the Data tab. Empty selection = all scenes.
        # A stale selection that matches nothing yields an empty frame; fall back
        # to the full dataset_paths so the run does not proceed with zero files.
        filtered = _filter_dataset_paths_by_scene(params, dataset_paths)
        dataset_paths = filtered if not filtered.empty else dataset_paths

        file_list_csv = str(get_param(params, "file_list_csv", "") or get_param(params, "raw", "") or "")
        base_params = dict(params)
        base_params["input_mode"] = "CSV File of Paths"
        base_params["file_list_csv"] = file_list_csv
        if file_list_csv:
            base_params["raw"] = file_list_csv

        file_infos: list[dict] = []
        # Per-row columns that override the global params for this file. Must stay in sync
        # with bfs2.cli.BFS2CLI.batch() and with the per-row branch in
        # bfs2.preprocessing.orchestrator._process_file_row (which reads br_path and the
        # crop_* fields off the file-list row).
        per_row_columns = (
            "tp_start",
            "tp_end",
            "scene",
            "channels",
            "br_path",
            "crop_z_min",
            "crop_z_max",
            "crop_y_min",
            "crop_y_max",
            "crop_x_min",
            "crop_x_max",
            "crop_use_specific_timepoint",
            "crop_timepoint",
        )
        for _, row in dataset_paths.iterrows():
            file_path = str(row[path_column])
            file_params = base_params.copy()
            for col in per_row_columns:
                if col in row.index and bool(pd.notna(row[col])):
                    file_params[col] = str(row[col])
            file_infos.append(
                {
                    "input_path": file_path,
                    "stem": Path(file_path).stem,
                    "params": file_params,
                    "masks_path": None,
                    "features_path": None,
                    "predictions_path": None,
                }
            )
        return file_infos

    raw_path = str(get_param(params, "raw", "") or "")
    if not raw_path:
        raise ValueError("No input file specified (params['raw'] is empty).")
    return [
        {
            "input_path": raw_path,
            "stem": Path(raw_path).stem,
            "params": dict(params),
            "masks_path": None,
            "features_path": None,
            "predictions_path": None,
        }
    ]


# Per-stage runners that exactly mirror the per-step page buttons. Each action
# function already handles the full scope of work (all scenes, CSV iteration,
# model caching, GPU scheduling) in a single call — so the pipeline runner must
# invoke each action once per stage, not once per file. The previous
# implementation looped file_infos × stages and re-entered the segment stage
# per scene, which caused preprocessing to be invoked ~N times (each a cheap
# skip-if-exists after the first) and made segmentation rebuild models and
# rescan CSV params for every scene.
#
# Stages without a dedicated per-step action fn (classify, postprocess) still
# fall back to ``BFS2CLI._run_batch_pipeline`` per file.
def _stage_action_runners() -> dict[str, Callable[[dict], None]]:
    """Lazy-import map: CLI stage name → per-step action function.

    Imported lazily because each page module pulls in heavy dependencies
    (Streamlit widget collectors, napari, cellpose) that are not needed when
    the user only runs a subset of stages.
    """
    from bfs2.ui.streamlit_app.pages.features import run_features_action
    from bfs2.ui.streamlit_app.pages.preprocessing import run_preprocessing_action
    from bfs2.ui.streamlit_app.pages.segment import run_segmentation_action
    from bfs2.ui.streamlit_app.pages.track import run_tracking_action

    return {
        "preprocess": run_preprocessing_action,
        "segment": run_segmentation_action,
        "features": run_features_action,
        "track": run_tracking_action,
    }


# CLI stage name → state stage name used by add_completed_stage / STAGES
_STAGE_STATE_NAMES = {
    "preprocess": "preprocessing",
    "segment": "segmentation",
    "features": "features",
    "classify": "classification",
    "profiling": "profiling",
    "track": "tracking",
    "plugins": "plugins",
    "postprocess": "postprocessing",
}


_FALLBACK_ONLY_STAGES = {"classify", "profiling", "plugins", "postprocess"}


def _stage_job_failed(job: JobState | None) -> bool:
    """The stage's finished job is not one to build on.

    It failed, its completion hook refused the result, or the hook has not been applied yet: another
    script run claimed it and was still inside it when this run stopped waiting, so what it decides
    (the stage marker, ``stage_failed``) and the params it saves are not there to read.
    """
    if job is None or job.is_active:
        return False
    # The event first: read after it, ``stage_failed`` is the hook's final word.
    if not job.completion_applied.is_set():
        return True
    return job.status == "failed" or job.stage_failed


def _job_stage_name(stage: str) -> str:
    """Key the stage's background job is registered under.

    The action stages register under their state name (``segmentation``, ...);
    the CLI-fallback stages run under ``pipeline_<stage>`` so a job started
    from the Postprocessing page on the same project is not mistaken for one
    this page is sequencing.
    """
    if stage in _FALLBACK_ONLY_STAGES:
        return f"pipeline_{stage}"
    return _STAGE_STATE_NAMES[stage]


@dataclass
class PendingPipelineRun:
    """A pipeline run whose script run was torn down while a stage job kept going.

    The stage survives (it runs on a job thread); the sequencing did not. The
    Run tab picks this up on its next render, waits for the job, and resumes
    with the stages after ``in_flight``.
    """

    stages: list[str]
    in_flight: str
    force_rerun: bool
    #: Stages of the same run that ended before ``stages[0]`` (a run resumed once already), and how
    #: many of the stages ended so far failed: what the status line of the resumed run counts from.
    stages_before: int = 0
    failed: int = 0

    def remaining(self) -> list[str]:
        return self.stages[self.stages.index(self.in_flight) + 1 :]


_PENDING_RUNS: dict[str, PendingPipelineRun] = {}
_PENDING_LOCK = threading.Lock()


def pending_run(project_root: Path | str) -> PendingPipelineRun | None:
    with _PENDING_LOCK:
        return _PENDING_RUNS.get(str(project_root))


def _remember_pending_run(project_root: Path | str, run: PendingPipelineRun) -> None:
    with _PENDING_LOCK:
        _PENDING_RUNS[str(project_root)] = run


def _take_pending_run(
    project_root: Path | str, expected: PendingPipelineRun | None = None
) -> PendingPipelineRun | None:
    """Claim the pending run, so exactly one script run resumes it (two tabs may both see the job finish).

    With ``expected``, claim it only while it is still that run: a newer run detached under the same
    project in between stays pending.
    """
    with _PENDING_LOCK:
        if expected is not None and _PENDING_RUNS.get(str(project_root)) is not expected:
            return None
        return _PENDING_RUNS.pop(str(project_root), None)


def settle_detached_run(project_root: Path | str) -> bool:
    """File how a detached run ended once nothing is left for the Pipeline page to do.

    A detached run is resolved by ``render_pending_run``, which needs the Pipeline page drawn in full.
    When the in-flight stage's job has ended and nothing is left to start (it was the run's last
    stage, it did not complete, so the page would not resume the rest either, or its job is gone),
    this records the outcome without a page: the run would
    otherwise refuse every press on another page until someone opened the Pipeline page and it
    finished drawing. It writes no session state, so the assistant's tools call it from their own
    threads. The stage's own completion (its stage marker and summary) is still applied by whichever
    page next shows its job. Returns True when it filed the outcome.
    """
    pending = pending_run(project_root)
    if pending is None:
        return False
    job = get_job(_job_stage_name(pending.in_flight), project_root)
    if job is not None and (job.is_active or (pending.remaining() and job.status == "completed")):
        return False  # still running, or stages remain that only the Pipeline page can start
    # Claim the run inspected above, not a newer one detached under the same project meanwhile.
    if _take_pending_run(project_root, pending) is None:
        return False
    # Not "completed": whether the stage passed its own checks is decided by its page's completion
    # hook, which needs a session. The job's status is what is known here.
    if job is None:
        outcome = f"ended: {pending.in_flight} (its job is no longer registered)"
    elif job.status == "completed":
        outcome = f"ended: {pending.in_flight} finished in the background"
    else:
        outcome = f"failed: {pending.in_flight} ({job.status})"
    status = f"{outcome} after the UI session ended"
    # The outcome first: it is what ends the refusals, and a failed history write must not stop it.
    record_pipeline_run(project_root, outcome=outcome)
    try:
        save_run_history(Path(project_root), pending.stages, status)
    except Exception:  # noqa: BLE001 - the history file is a log; the outcome is already filed
        logger.exception("[pipeline] could not write the run history for the settled run")
    logger.info("[pipeline] detached run settled after %s ended with no page open: %s", pending.in_flight, status)
    return True


def render_pending_run(params: dict, project_root: Path) -> None:
    """Resume a pipeline run whose script run was torn down mid-stage.

    Rendered on every pass over the Run tab. While the detached stage's job is
    still running this shows its live panel (which reruns the page when it
    finishes); once it has finished, the script run that claims the pending
    entry applies the stage's completion and continues the sequence.
    """
    pending = pending_run(project_root)
    if pending is None:
        return
    job_stage = _job_stage_name(pending.in_flight)
    job = get_job(job_stage, project_root)
    if job is None:
        settle_detached_run(project_root)  # files the run as ended: dropping it silently left it in progress
        return
    remaining = pending.remaining()
    if job.is_active:
        follow_up = (
            f"{', '.join(remaining)} start automatically when it finishes, as long as this page stays open."
            if remaining
            else "It was the last stage."
        )
        st.info(
            f"Pipeline run detached: the browser session that started it ended while **{pending.in_flight}** "
            f"was running. The stage continues in the background. {follow_up}"
        )
        render_job_panel(job_stage, project_root, label=pending.in_flight)
        return
    # The stage's completion hook decides what is read below (its marker, job.stage_failed). If
    # another script run is still applying it, come back on the next draw: the run stays pending.
    apply_completion(job)
    if not job.completion_applied.is_set():

        @st.fragment(run_every=2)
        def _until_recorded() -> None:
            # Nothing else redraws this page in this state: without the poll the run would sit
            # pending until someone clicked.
            st.info(f"**{pending.in_flight}** has finished; its results are still being recorded.")
            if job.completion_applied.is_set():
                st.rerun(scope="app")

        _until_recorded()
        return
    if _take_pending_run(project_root, pending) is None:
        return  # another script run claimed it first, or a newer run detached in its place
    st.markdown(f"**{pending.in_flight}** finished in the background: {job.status}")
    finish_render(job)
    state_stage = _STAGE_STATE_NAMES[pending.in_flight]
    if job.status != "completed" or job.stage_failed or not is_stage_completed(state_stage):
        ended = "failed" if job.stage_failed else job.status
        save_run_history(
            project_root, pending.stages, f"failed: {pending.in_flight} ({ended}) after the UI session ended"
        )
        record_pipeline_run(project_root, outcome=f"failed: {pending.in_flight} ({ended})")
        logger.error(
            "[pipeline] detached stage %s ended as %s; the remaining stages (%s) were not run",
            pending.in_flight,
            ended,
            ", ".join(remaining) or "none",
        )
        st.error(
            f"{pending.in_flight} ended as {ended}; the remaining stages were not run. "
            f"Fix the cause and resume with Continue From = {state_stage}."
        )
        return
    if not remaining:
        # A stage that failed before the detach (a run that continues on error) makes this a run
        # with errors, as it would have been had the page stayed open.
        outcome = "partial" if pending.failed else "completed"
        save_run_history(project_root, pending.stages, outcome)
        record_pipeline_run(project_root, outcome=outcome)
        if pending.failed:
            logger.warning(
                "[pipeline] finished with errors after a detached %s: %s", pending.in_flight, ", ".join(pending.stages)
            )
            st.warning("Pipeline finished with errors")
        else:
            logger.info("[pipeline] completed after a detached %s: %s", pending.in_flight, ", ".join(pending.stages))
            st.success("Pipeline completed successfully!")
        return
    logger.info("[pipeline] resuming after detached stage %s with %s", pending.in_flight, ", ".join(remaining))
    st.info(f"Resuming the pipeline with {', '.join(remaining)}")
    run_full_pipeline(
        params,
        project_root,
        "beginning",
        pending.force_rerun,
        resume_stages=remaining,
        stages_before=pending.stages_before + len(pending.stages) - len(remaining),
        failed_before=pending.failed,
    )


def _run_fallback_stage(
    job: JobState,
    *,
    cli: Any,
    stage: str,
    file_infos: list[dict],
    gpu: bool,
    force_rerun: bool,
    continue_on_error: bool,
) -> dict:
    """The classify / plugins / postprocess per-file CLI loop, on the job thread: no Streamlit calls in here.

    Each ``file_info`` is updated in place with the output-path hints the next
    stage reads. ``failed`` names the inputs that raised or reported failure;
    without ``continue_on_error`` the loop ends at the first one.
    """
    failed: list[str] = []
    done = 0
    job.update(total=max(len(file_infos), 1), completed=0, current=f"Starting {stage}...")
    for info in file_infos:
        if job.stop_requested:
            return {"ok": False, "stopped": True, "failed": failed, "done": done}
        job.update(completed=done, current=f"{stage}: {info['stem']}")
        # Unlike the stage actions, the CLI fallback runs on exactly the
        # dict it is handed, so the override is applied to it directly.
        file_params = apply_force_rerun(dict(info["params"]), active=force_rerun)
        try:
            result = cli._run_batch_pipeline(
                input_path=info["input_path"],
                output_dir=str(job.project_root),
                stages=[stage],
                params=file_params,
                gpu=gpu,
                verbose=False,
                masks_path_hint=info.get("masks_path"),
                features_path_hint=info.get("features_path"),
                predictions_path_hint=info.get("predictions_path"),
            )
        except Exception as e:  # noqa: BLE001
            logger.exception("[pipeline] stage %s raised on %s", stage, info["input_path"])
            job.log(
                "error",
                f"{stage} error on {info['stem']} ({info['input_path']}): {e}. See the pipeline log for the "
                f"traceback, correct the input or its parameters, and re-run.",
            )
            failed.append(info["stem"])
            done += 1
            if not continue_on_error:
                break
            continue

        if isinstance(result, dict):
            info["masks_path"] = result.get("masks_path") or info.get("masks_path")
            info["features_path"] = result.get("features_path") or info.get("features_path")
            info["predictions_path"] = result.get("predictions_path") or info.get("predictions_path")
            success = bool(result.get("success", True))
        else:
            success = bool(result)
        done += 1
        if not success:
            logger.error("[pipeline] stage %s failed on %s", stage, info["input_path"])
            job.log(
                "error",
                f"{stage} failed on {info['stem']} ({info['input_path']}). See the pipeline log for details, "
                f"correct the input or its parameters, and re-run.",
            )
            failed.append(info["stem"])
            if not continue_on_error:
                break
    job.update(completed=done)
    return {"ok": not failed, "stopped": False, "failed": failed, "done": done}


def _filter_stages_from_continue(stages: list[str], continue_from: str) -> list[str]:
    """Drop stages preceding ``continue_from``.

    ``continue_from`` uses state-stage names (``preprocessing``, ``segmentation``,
    ``features``, ``tracking``) while the ``stages`` list uses CLI names
    (``preprocess``, ``segment``, ``features``, ``track``). ``beginning`` and
    ``last_completed`` are treated as "no skip" — the caller has already
    decided which stages to include.
    """
    if continue_from in ("beginning", "last_completed", ""):
        return list(stages)
    state_to_cli = {v: k for k, v in _STAGE_STATE_NAMES.items()}
    target_cli = state_to_cli.get(continue_from, continue_from)
    if target_cli not in stages:
        return list(stages)
    start = stages.index(target_cli)
    return stages[start:]


def stage_status_text(stage: str, position: int, total: int, failed: int = 0) -> str:
    """The Pipeline page's status line while ``stage``, the run's ``position``-th of ``total`` stages, runs.

    The stage's place in the run and the number of stages done are separate statements: the line
    used to end "(2/2)" from the moment the last of two stages started, which read as both done.
    ``failed`` of the stages before this one failed (a run that continues on error).
    """
    done = position - 1 - failed
    earlier = "no stage done yet" if done == 0 else f"{done} stage{'' if done == 1 else 's'} done"
    if failed:
        earlier += f", {failed} failed"
    return f"Running {stage}: stage {position} of {total}, {earlier}"


def run_full_pipeline(
    params: dict,
    project_root: Path,
    continue_from: str,
    force_rerun: bool,
    *,
    resume_stages: list[str] | None = None,
    stages_before: int = 0,
    failed_before: int = 0,
):
    """Execute the pipeline via the same code path as the per-step buttons.

    ``resume_stages`` (CLI names) is how ``render_pending_run`` continues a run
    whose script run was torn down: exactly those stages, in that order, after
    ``stages_before`` stages of the same run that ended earlier, ``failed_before``
    of them in failure (both only feed the status line).

    For every stage that has a dedicated per-step action function (preprocess,
    segment, features, track), this calls that action once — matching the exact
    behavior you get by clicking the button on the corresponding page, including
    internal scene iteration, shared GPU schedulers, and model caching.

    For stages that don't have a single-call action (classify, postprocess),
    falls back to ``BFS2CLI._run_batch_pipeline`` per file_info.
    """
    from ..state import add_log_message

    add_log_message(f"Pipeline started at {project_root}")
    if continue_from != "beginning":
        add_log_message(f"Continuing from: {continue_from}")
    if force_rerun and resume_stages is not None:
        # Resuming a detached run: the stages before this point are done and
        # their markers must stay; only the skip-if-exists override carries on.
        logger.info("[pipeline] force rerun carried into the resumed stages; completed-stage markers kept")
    elif force_rerun:
        add_log_message(
            "Force rerun requested: clearing completed-stage markers and overriding "
            "every stage's skip-if-exists for this run (saved settings untouched)"
        )
        logger.info("[pipeline] force rerun: skip-if-exists overridden off for every stage this run")
        reset_all_stages()

    project_root.mkdir(parents=True, exist_ok=True)
    if resume_stages is None:
        from bfs2.utils.stop_flag import clear_stop

        # A Stop Pipeline left the flag set: the stage actions would stop at once.
        clear_stop(project_root)

    progress_bar = st.progress(0)
    status_text = st.empty()

    if resume_stages is not None:
        stages = list(resume_stages)
    else:
        try:
            stages = _compute_enabled_stages(params)
            if not stages:
                status_text.error("No pipeline stages enabled.")
                return
        except ValueError as cfg_err:
            status_text.error(str(cfg_err))
            return

        stages = _filter_stages_from_continue(stages, continue_from)
        if not stages:
            status_text.error(f"No stages to run after continue_from={continue_from!r}.")
            return

    gpu = _as_bool(get_param(params, "pipeline_use_gpu", True), default=True)
    continue_on_error = _as_bool(get_param(params, "pipeline_continue_on_error", False), default=False)
    set_state("pipeline_stop_requested", False)

    # Only resolve per-step action runners when at least one enabled stage
    # actually uses them. The fallback-only stages (classify / postprocess)
    # don't need the preprocess/segment/features/track page imports, which
    # pull in heavy optional deps.
    needs_action_runners = any(stage not in _FALLBACK_ONLY_STAGES for stage in stages)
    action_runners: dict[str, Callable[[dict], None]] = _stage_action_runners() if needs_action_runners else {}

    # Build file_infos only for stages that use the CLI fallback.
    needs_file_infos = any(stage not in action_runners for stage in stages)
    file_infos: list[dict] = []
    if needs_file_infos:
        try:
            file_infos = _build_file_infos(params, get_state("dataset_paths"))
        except ValueError as cfg_err:
            status_text.error(str(cfg_err))
            return

    total_steps = max(1, len(stages) + max(0, len(file_infos) - 1) * sum(1 for s in stages if s not in action_runners))
    step = 0
    failed_stages = failed_before

    # A resumed run that follows a failed stage ends with errors even if every stage left passes.
    overall_success = failed_before == 0
    stopped = False
    outcome_recorded = False
    current_stage: str | None = None

    # Recorded only once preflight passed: the try/finally below is what files how the run ended.
    record_pipeline_run(project_root, stages=list(stages))
    try:
        for stage in stages:
            if get_state("pipeline_stop_requested", False):
                # No status write here: the terminal block below records the
                # "stopped" outcome *before* rendering it. Writing to st.* first
                # gives a reaped session a chance to raise, after which the
                # teardown handler would file the run as "aborted" instead of
                # honouring the stop the user actually asked for.
                stopped = True
                break

            set_state("current_stage", stage)
            record_pipeline_run(project_root, current=stage)
            current_stage = stage
            state_stage = _STAGE_STATE_NAMES.get(stage, stage)
            running = stage_status_text(
                stage, stages_before + stages.index(stage) + 1, stages_before + len(stages), failed_stages
            )

            if stage in action_runners:
                logger.info("[pipeline] stage %s starting (%d/%d)", stage, step + 1, total_steps)
                status_text.text(running)
                # The action re-reads the session params instead of using this
                # dict, so both of the things that make a pipeline run differ from
                # a per-step button travel as run-scoped context instead:
                #  * widgets_offscreen -- the stage's page is not rendering, so its
                #    st.session_state widget mirrors are stale snapshots the
                #    collectors must not read back and re-save (that is how a model
                #    path picked on the Segment tab came back as the previous
                #    workstation's on the next pipeline run).
                #  * force_rerun_scope -- "Force Rerun All" has to override
                #    skip-if-exists flags that live on those other pages.
                stage_params = dict(params)
                # The job this stage's action starts (or attaches to) says how this run of the stage
                # ended. A job left from an earlier run says nothing about this one.
                earlier_job = get_job(_job_stage_name(stage), project_root)
                attaches = earlier_job is not None and earlier_job.is_active
                reports_before = stage_reports(state_stage)
                try:
                    with widgets_offscreen(), force_rerun_scope(force_rerun):
                        action_runners[stage](stage_params)
                except Exception as e:  # noqa: BLE001
                    logger.exception("[pipeline] stage %s raised", stage)
                    save_run_history(project_root, stages, f"failed: {stage}: {e}")
                    overall_success = False
                    failed_stages += 1
                    if not continue_on_error:
                        # Before the visible write, not after: status_text.error can
                        # itself raise a script-control exception if the session is
                        # being torn down, and the teardown handler would then file
                        # an "aborted" record over a run that had already failed.
                        outcome_recorded = True
                    status_text.error(f"{stage} error: {e}")
                    if not continue_on_error:
                        return
                else:
                    # Actions call add_completed_stage themselves on success; if
                    # they failed silently (st.error + early return), the stage
                    # won't be marked complete. We still advance the progress
                    # bar either way so the user gets feedback.
                    #
                    # The marker alone cannot say a re-run failed: a stage an earlier
                    # run completed (or whose outputs were found on disk) is marked
                    # already. What this run did can:
                    #  * a job the action started (or attached to) that failed, or whose
                    #    completion hook refused its result;
                    #  * no job at all, and no word from the action either: it turned
                    #    its inputs down (an st.error and an early return). An action
                    #    with nothing left to do (skip-if-exists) says so before it
                    #    returns (note_stage_skipped), and the marker decides as before.
                    stage_job = get_job(_job_stage_name(stage), project_root)
                    ran_now = stage_job is not earlier_job or attaches
                    failed_job = stage_job if ran_now and _stage_job_failed(stage_job) else None
                    refused = not ran_now and stage_reports(state_stage) == reports_before
                    if failed_job is not None or refused or not is_stage_completed(state_stage):
                        if failed_job is not None:
                            logger.error(
                                "[pipeline] stage %s failed in this run (%s)",
                                stage,
                                "its job failed"
                                if failed_job.status == "failed"
                                else "its job ended with no usable result"
                                if failed_job.stage_failed
                                else "another page was still recording its results",
                            )
                        elif refused:
                            logger.error(
                                "[pipeline] stage %s did not run: its action returned without starting it", stage
                            )
                        else:
                            logger.error("[pipeline] stage %s returned without marking itself complete", stage)
                        save_run_history(project_root, stages, f"failed: {stage}")
                        overall_success = False
                        failed_stages += 1
                        if not continue_on_error:
                            # Recorded before the visible write — see the sibling
                            # handler above.
                            outcome_recorded = True
                        status_text.error(f"{stage} did not complete (see messages above)")
                        if not continue_on_error:
                            return
                    else:
                        logger.info("[pipeline] stage %s complete", stage)
                step += 1
                # The last stage's update is left to the terminal block below, which
                # records the outcome first. Rendering 100% here would put an st.*
                # write — where a reaped session raises — ahead of that record, and
                # a fully completed run would be filed as "aborted".
                if step < total_steps:
                    progress_bar.progress(step / total_steps)
                continue

            # Fallback path for classify / plugins / postprocess: the per-file CLI
            # loop, run as ONE background job (like the action stages) so a lost
            # browser session cannot kill an OME-Zarr conversion half-way.
            from bfs2.cli import BFS2CLI

            logger.info("[pipeline] stage %s starting (%d file(s), fallback path)", stage, len(file_infos))
            status_text.text(running)

            def _fallback_on_complete(job: JobState, _state_stage: str = state_stage) -> None:
                if job.status == "completed" and job.result.get("ok"):
                    add_completed_stage(_state_stage)

            job = start_or_attach(
                _job_stage_name(stage),
                project_root,
                partial(
                    _run_fallback_stage,
                    cli=BFS2CLI(),
                    stage=stage,
                    file_infos=file_infos,
                    gpu=gpu,
                    force_rerun=force_rerun,
                    continue_on_error=continue_on_error,
                ),
                on_complete=_fallback_on_complete,
                render_summary=None,
                label=stage,
            )
            if job is None or job.status == "failed":
                err = job.error if job is not None else "the stage job could not be started"
                logger.error("[pipeline] stage %s failed: %s", stage, err)
                save_run_history(project_root, stages, f"failed: {stage}: {err}")
                overall_success = False
                failed_stages += 1
                if not continue_on_error:
                    # Recorded before the visible write — see the stage handler above.
                    outcome_recorded = True
                status_text.error(f"{stage} error: {err}. See the pipeline log for the traceback.")
                if not continue_on_error:
                    return
                step += len(file_infos)
                continue
            outcome = job.result
            step += max(int(outcome.get("done", 0)), 1)
            if job.status == "stopped" or outcome.get("stopped"):
                # Recorded and rendered by the terminal block below.
                stopped = True
                break
            failed_inputs = outcome.get("failed", [])
            if failed_inputs:
                overall_success = False
                failed_stages += 1
                save_run_history(project_root, stages, f"failed: {stage} on {', '.join(failed_inputs)}")
                if not continue_on_error:
                    # Recorded before the visible write — see the stage handler above.
                    outcome_recorded = True
                status_text.error(
                    f"{stage} failed on {', '.join(failed_inputs)}. See the messages above and the pipeline "
                    f"log, correct the input or its parameters, and re-run."
                )
                if not continue_on_error:
                    return
            else:
                logger.info("[pipeline] stage %s complete", stage)
            if step < total_steps:
                progress_bar.progress(step / total_steps)

        # Record the outcome BEFORE rendering it: a status write is the point at
        # which a reaped Streamlit session raises, and losing the history entry
        # is what made the previous silent abort undiagnosable.
        if stopped:
            save_run_history(project_root, stages, "stopped")
            outcome_recorded = True
            logger.info("[pipeline] stopped by user")
            status_text.warning("Pipeline stopped by user")
        elif overall_success:
            save_run_history(project_root, stages, "completed")
            outcome_recorded = True
            logger.info("[pipeline] completed: %s", ", ".join(stages))
            status_text.success("Pipeline completed successfully!")
        else:
            save_run_history(project_root, stages, "partial")
            outcome_recorded = True
            logger.warning("[pipeline] finished with errors: %s", ", ".join(stages))
            status_text.warning("Pipeline finished with errors")
        progress_bar.progress(1.0)
    except _SCRIPT_CONTROL_EXCEPTIONS as script_control:
        # Streamlit is tearing the script down. This is the only handler that
        # sees it -- the per-stage `except Exception` above cannot, since these
        # derive from BaseException -- and it covers both the action-runner and
        # the classify/postprocess fallback paths. Nothing further can touch
        # st.*, so the remaining stages cannot run; record why, then re-raise so
        # Streamlit completes its own teardown instead of running on against a
        # session it has already reaped.
        aborted_stage = current_stage or get_state("current_stage") or "?"
        # A rerun is a different event from a reaped session: the script is
        # restarting in a live session (a widget elsewhere changed), so blaming a
        # browser disconnect and telling the user to switch to `bfs batch` would
        # be wrong. Both still end the run and both must be recorded.
        is_rerun = type(script_control).__name__ == "RerunException"
        # The stage itself runs on a job thread and survives this. Remember the
        # run so the Run tab resumes the stages after it once the job finishes.
        detached_job = active_job(_job_stage_name(aborted_stage), project_root) if aborted_stage in stages else None
        if detached_job is not None:
            _remember_pending_run(
                project_root,
                PendingPipelineRun(
                    list(stages), aborted_stage, force_rerun, stages_before=stages_before, failed=failed_stages
                ),
            )
            logger.warning(
                "[pipeline] %s keeps running in the background (%d/%d); the remaining stages resume the next "
                "time the Pipeline page's Run tab is rendered",
                aborted_stage,
                detached_job.completed,
                detached_job.total,
            )
        if is_rerun:
            logger.error(
                "[pipeline] interrupted during %s: Streamlit restarted the script (rerun). "
                "Completed stages are recorded — resume with continue_from=%s.",
                aborted_stage,
                aborted_stage,
            )
        elif detached_job is not None:
            # Opening another page stops this script exactly as a dropped connection does. The
            # stage is safe on its job thread, so this is not an abort.
            logger.warning(
                "[pipeline] the Pipeline page stopped drawing during %s (another page was opened, the page "
                "was reloaded, or the browser disconnected); %s keeps running and the remaining stages "
                "resume from the Run tab.",
                aborted_stage,
                aborted_stage,
            )
        else:
            logger.error(
                "[pipeline] aborted during %s: the page stopped drawing (another page was opened, the page "
                "was reloaded, or the browser disconnected). Completed stages are recorded — resume with "
                "continue_from=%s. For unattended runs longer than server.disconnectedSessionTTL, use "
                "`bfs batch` instead of the UI.",
                aborted_stage,
                aborted_stage,
            )
        # Only if the run had no outcome yet. The terminal branches record before
        # rendering, so a session reaped on that last status write has already
        # been filed as completed/stopped/partial — appending "aborted" there
        # would overwrite a true outcome with a false one.
        if not outcome_recorded:
            event = "UI rerun" if is_rerun else "UI session ended"
            reason = (
                f"detached: {event} during {aborted_stage}; the stage continues in the background and the "
                f"pipeline resumes from the Run tab"
                if detached_job is not None
                else f"aborted: {event} during {aborted_stage}"
            )
            try:
                save_run_history(project_root, stages, reason)
            except Exception:  # noqa: BLE001
                # The teardown exception is the one that must propagate; a failed
                # history write here would replace it and lose the abort signal.
                logger.exception("[pipeline] could not persist aborted outcome for stage %s", aborted_stage)
        raise
    except Exception as e:  # noqa: BLE001
        save_run_history(project_root, stages, f"failed: {e}")
        outcome_recorded = True
        logger.exception("[pipeline] failed: %s", e)
        status_text.error(f"Pipeline error: {e}")
    finally:
        set_state("current_stage", None)
        # Whatever ended the run (a return, a failure, a detach), the last status it filed is how it ended.
        run = pipeline_run(project_root)
        if run is not None and run.get("outcome") is None:
            record_pipeline_run(project_root, outcome=run.get("last_status") or "ended")


def save_run_history(project_root: Path, stages: list, status: str):
    """Save processing run to history."""
    import json

    history_file = project_root / ".bfs_history.json"

    if history_file.exists():
        history = json.loads(history_file.read_text())
    else:
        history = []

    history.append(
        {
            "timestamp": datetime.now().isoformat(),
            "stages": stages,
            "status": status,
        }
    )

    history_file.write_text(json.dumps(history, indent=2))
    record_pipeline_run(project_root, last_status=status)
