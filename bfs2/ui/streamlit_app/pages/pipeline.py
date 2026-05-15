"""
Pipeline Page for BFS2 Streamlit UI.

Handles batch processing configuration, CSV path selection,
scene selection, and full pipeline execution.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from ..params import get_param, get_params, set_param
from ..params import save_params_csv_simple as save_params_csv
from ..state import STAGES, add_completed_stage, get_state, is_stage_completed, reset_all_stages, set_state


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
    ids = _parse_gpu_ids(value)
    return ids[0] if ids else 0


def _as_bool(value: str | bool | None, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes", "on")


def render_pipeline_page():
    """Render the Pipeline page."""
    st.subheader("Pipeline Configuration")

    params = get_params()
    project_root = Path(get_state("project_root", "project"))

    # Create tabs
    tabs = st.tabs(["Data Selection", "Pipeline Steps", "Batch Processing", "Run Pipeline", "Progress"])

    # ==================== DATA SELECTION ====================
    with tabs[0]:
        render_data_selection_tab(params, project_root)

    # ==================== PIPELINE STEPS ====================
    with tabs[1]:
        render_steps_tab(params)

    # ==================== BATCH PROCESSING ====================
    with tabs[2]:
        render_batch_tab(params, project_root)

    # ==================== RUN PIPELINE ====================
    with tabs[3]:
        render_run_tab(params, project_root)

    # ==================== PROGRESS ====================
    with tabs[4]:
        render_progress_tab(params, project_root)


def render_data_selection_tab(params: dict, project_root: Path):
    """Render data selection and CSV path management tab."""
    st.markdown("### Input Mode")

    input_modes = ["Single Path", "CSV File of Paths", "Directory Scan"]
    input_mode = st.selectbox(
        "Input Mode",
        options=input_modes,
        index=input_modes.index(get_param(params, "input_mode", "Single Path")),
        key="pipeline_input_mode",
        help="Choose how to specify input data",
    )
    if input_mode != get_param(params, "input_mode", "Single Path"):
        set_param("input_mode", input_mode, save=True)

    st.divider()

    if input_mode == "Single Path":
        render_single_path_selection(params)
    elif input_mode == "CSV File of Paths":
        render_csv_path_selection(params, project_root)
    elif input_mode == "Directory Scan":
        render_directory_scan(params, project_root)


def render_single_path_selection(params: dict):
    """Render single path selection."""
    st.markdown("### Single Input File")

    raw_path = st.text_input(
        "Input File Path",
        value=get_param(params, "raw", ""),
        key="pipeline_single_path",
        help="Path to ND2, CZI, or TIFF file",
    )
    if raw_path != get_param(params, "raw", ""):
        set_param("raw", raw_path, save=True)

    if raw_path and Path(raw_path).exists():
        # Check if the path is a CSV file (likely a file paths list, not an image)
        if raw_path.lower().endswith(".csv"):
            st.warning(
                f"The path '{Path(raw_path).name}' is a CSV file. "
                "Switch to 'CSV File of Paths' mode to process file lists."
            )
            return

        st.success(f"File found: {Path(raw_path).name}")

        # Show quick metadata
        try:
            from bioio import BioImage

            bio = BioImage(raw_path)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Scenes", len(bio.scenes))
            with col2:
                st.metric("Timepoints", bio.dims.T or 1)
            with col3:
                st.metric("Channels", bio.dims.C or 1)

        except Exception:
            st.info("Could not read metadata")
    elif raw_path:
        st.error("File not found")


def render_csv_path_selection(params: dict, project_root: Path):
    """Render CSV file path selection with scene filtering."""
    st.markdown("### CSV File of Paths")

    # CSV file upload/path
    csv_path = st.text_input(
        "CSV File Path",
        value=get_param(params, "csv_filepath", ""),
        key="pipeline_csv_path",
    )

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
        if st.button("Load CSV", key="load_csv_paths"):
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
        st.markdown("### Scene Selection")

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
            select_all = st.checkbox(
                "Select All",
                value=get_param(params, "pipeline_select_all", True),
                key="pipeline_select_all",
            )
            if select_all != get_param(params, "pipeline_select_all", True):
                set_param("pipeline_select_all", str(select_all).lower(), save=True)

        with col2:
            num_selected = 0
            if not select_all:
                num_selected = st.number_input(
                    "Number to Process (0=all)",
                    min_value=0,
                    max_value=len(dataset_paths),
                    value=get_param(params, "pipeline_num_select", 0),
                    key="pipeline_num_select",
                )
                if num_selected != get_param(params, "pipeline_num_select", 0):
                    set_param("pipeline_num_select", num_selected, save=True)

        # Filter by scene if column exists
        if scene_col:
            st.markdown("#### Filter by Scene")
            unique_scenes = sorted(dataset_paths[scene_col].unique())

            scene_selection = st.multiselect(
                "Select Scenes",
                options=unique_scenes,
                default=unique_scenes,
                key="pipeline_scenes",
            )

            if scene_selection != unique_scenes:
                set_param("pipeline_selected_scenes", ",".join(map(str, scene_selection)), save=True)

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
        if st.button("Save Selection", key="save_selection"):
            selection_path = project_root / "selected_paths.csv"
            selection_path.parent.mkdir(parents=True, exist_ok=True)
            if select_all:
                filtered_df.to_csv(selection_path, index=False)
            elif num_selected > 0:
                filtered_df.head(num_selected).to_csv(selection_path, index=False)
            else:
                filtered_df.to_csv(selection_path, index=False)
            st.success(f"Selection saved to: {selection_path}")


def render_directory_scan(params: dict, project_root: Path):
    """Render directory scanning options."""
    st.markdown("### Directory Scan")

    scan_dir = st.text_input(
        "Directory to Scan",
        value=get_param(params, "scanned_directory", ""),
        key="pipeline_scan_dir",
    )

    col1, col2 = st.columns(2)

    with col1:
        file_pattern = st.text_input(
            "File Pattern",
            value=get_param(params, "scan_pattern", "*.nd2"),
            key="scan_pattern",
            help="Glob pattern for files (e.g., *.nd2, *.czi, **/*.tif)",
        )
        if file_pattern != get_param(params, "scan_pattern", "*.nd2"):
            set_param("scan_pattern", file_pattern, save=True)

    with col2:
        recursive = st.checkbox(
            "Recursive Search",
            value=get_param(params, "scan_recursive", False),
            key="scan_recursive",
        )
        if recursive != get_param(params, "scan_recursive", False):
            set_param("scan_recursive", str(recursive).lower(), save=True)

    if scan_dir and Path(scan_dir).exists():
        if st.button("Scan Directory", key="scan_dir_btn"):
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


def render_steps_tab(params: dict):
    """Render pipeline steps configuration tab."""
    st.markdown("### Pipeline Steps")
    st.info("Enable/disable processing steps and adjust their order")

    # Define all steps
    steps = [
        ("pipeline_run_preprocess", "Preprocessing", "Black reference, Z-attenuation, denoising"),
        ("pipeline_run_segment", "Segmentation", "Cellpose nuclei/cytoplasm detection"),
        ("pipeline_run_features", "Feature Extraction", "GPU-accelerated measurements"),
        ("pipeline_run_classify", "Classification", "ML-based cell state classification"),
        ("pipeline_run_track", "Tracking", "Cell linking across timepoints"),
        ("pipeline_run_visualize", "Visualization", "Generate visualization outputs"),
        ("pipeline_run_postprocess", "Postprocessing", "OME-Zarr export, manifests"),
    ]

    for param_name, step_name, description in steps:
        col1, col2 = st.columns([0.15, 0.85])

        # Default disabled for classify, visualize; enabled for others
        default_disabled = param_name in ("pipeline_run_classify", "pipeline_run_visualize")

        with col1:
            enabled = st.checkbox(
                step_name,
                value=get_param(params, param_name, not default_disabled),
                key=f"step_{param_name}",
                label_visibility="collapsed",
            )
            if enabled != get_param(params, param_name, not default_disabled):
                set_param(param_name, str(enabled).lower(), save=True)

        with col2:
            if enabled:
                st.markdown(f"**{step_name}**")
                st.caption(description)
            else:
                st.markdown(f"~~{step_name}~~")
                st.caption(f"_{description}_")

        # Show postprocess sub-options when postprocessing is enabled
        if param_name == "pipeline_run_postprocess" and enabled:
            with st.container():
                pp_col1, pp_col2, pp_col3 = st.columns(3)
                with pp_col1:
                    convert = st.checkbox(
                        "Convert to OME-Zarr",
                        value=get_param(params, "pipeline_postprocess_convert", True),
                        key="pipeline_postprocess_convert",
                    )
                    if convert != get_param(params, "pipeline_postprocess_convert", True):
                        set_param("pipeline_postprocess_convert", str(convert).lower(), save=True)
                with pp_col2:
                    network_copy = st.checkbox(
                        "Network Copy",
                        value=get_param(params, "pipeline_postprocess_network_copy", False),
                        key="pipeline_postprocess_network_copy",
                        help="Copy outputs to network location",
                    )
                    if network_copy != get_param(params, "pipeline_postprocess_network_copy", False):
                        set_param("pipeline_postprocess_network_copy", str(network_copy).lower(), save=True)
                with pp_col3:
                    manifest = st.checkbox(
                        "Generate Manifest",
                        value=get_param(params, "pipeline_postprocess_manifest", True),
                        key="pipeline_postprocess_manifest",
                    )
                    if manifest != get_param(params, "pipeline_postprocess_manifest", True):
                        set_param("pipeline_postprocess_manifest", str(manifest).lower(), save=True)

        st.divider()

    # Quick presets
    st.markdown("### Quick Presets")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("Full Pipeline", use_container_width=True):
            for param_name, _, _ in steps:
                set_param(param_name, "true", save=True)
            st.rerun()

    with col2:
        if st.button("Seg + Track Only", use_container_width=True):
            set_param("pipeline_run_preprocess", "true", save=True)
            set_param("pipeline_run_segment", "true", save=True)
            set_param("pipeline_run_features", "false", save=True)
            set_param("pipeline_run_classify", "false", save=True)
            set_param("pipeline_run_track", "true", save=True)
            set_param("pipeline_run_postprocess", "false", save=True)
            st.rerun()

    with col3:
        if st.button("Features Only", use_container_width=True):
            set_param("pipeline_run_preprocess", "true", save=True)
            set_param("pipeline_run_segment", "true", save=True)
            set_param("pipeline_run_features", "true", save=True)
            set_param("pipeline_run_classify", "false", save=True)
            set_param("pipeline_run_track", "false", save=True)
            set_param("pipeline_run_postprocess", "false", save=True)
            st.rerun()


def render_batch_tab(params: dict, project_root: Path):
    """Render batch processing configuration tab."""
    st.markdown("### Batch Processing Configuration")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Parallelism")

        parallel_mode = st.selectbox(
            "Parallel Mode",
            options=["sequential", "per_scene", "per_timepoint"],
            index=["sequential", "per_scene", "per_timepoint"].index(
                get_param(params, "batch_parallel_mode", "sequential")
            ),
            key="batch_parallel_mode",
            help="How to parallelize across data",
        )
        if parallel_mode != get_param(params, "batch_parallel_mode", "sequential"):
            set_param("batch_parallel_mode", parallel_mode, save=True)

        max_workers = st.number_input(
            "Max Workers",
            min_value=1,
            max_value=64,
            value=get_param(params, "batch_max_workers", 4),
            key="batch_max_workers",
        )
        if max_workers != get_param(params, "batch_max_workers", 4):
            set_param("batch_max_workers", max_workers, save=True)

        gpu_per_worker = st.checkbox(
            "GPU Per Worker",
            value=get_param(params, "batch_gpu_per_worker", False),
            key="batch_gpu_per_worker",
            help="Assign each worker a different GPU",
        )
        if gpu_per_worker != get_param(params, "batch_gpu_per_worker", False):
            set_param("batch_gpu_per_worker", str(gpu_per_worker).lower(), save=True)

    with col2:
        st.markdown("#### Error Handling")

        on_error = st.selectbox(
            "On Error",
            options=["stop", "skip", "retry"],
            index=["stop", "skip", "retry"].index(get_param(params, "batch_on_error", "skip")),
            key="batch_on_error",
        )
        if on_error != get_param(params, "batch_on_error", "skip"):
            set_param("batch_on_error", on_error, save=True)

        if on_error == "retry":
            max_retries = st.number_input(
                "Max Retries",
                min_value=1,
                max_value=10,
                value=get_param(params, "batch_max_retries", 3),
                key="batch_max_retries",
            )
            if max_retries != get_param(params, "batch_max_retries", 3):
                set_param("batch_max_retries", max_retries, save=True)

        save_logs = st.checkbox(
            "Save Per-Item Logs",
            value=get_param(params, "batch_save_logs", True),
            key="batch_save_logs",
        )
        if save_logs != get_param(params, "batch_save_logs", True):
            set_param("batch_save_logs", str(save_logs).lower(), save=True)

    st.divider()
    st.markdown("#### Output Organization")

    col3, col4 = st.columns(2)

    with col3:
        output_structure = st.selectbox(
            "Output Structure",
            options=["flat", "per_file", "per_scene"],
            index=["flat", "per_file", "per_scene"].index(get_param(params, "batch_output_structure", "per_file")),
            key="batch_output_structure",
            help="How to organize output directories",
        )
        if output_structure != get_param(params, "batch_output_structure", "per_file"):
            set_param("batch_output_structure", output_structure, save=True)

    with col4:
        consolidate_features = st.checkbox(
            "Consolidate Features to Single File",
            value=get_param(params, "batch_consolidate_features", True),
            key="batch_consolidate_features",
        )
        if consolidate_features != get_param(params, "batch_consolidate_features", True):
            set_param("batch_consolidate_features", str(consolidate_features).lower(), save=True)


def render_run_tab(params: dict, project_root: Path):
    """Render pipeline execution tab."""
    st.markdown("### Run Pipeline")

    # Summary
    st.markdown("#### Configuration Summary")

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
            ("pipeline_run_track", "Track"),
            ("pipeline_run_postprocess", "Postprocess"),
        ]
        enabled_steps = [name for param, name in steps if get_param(params, param, True)]
        for step in enabled_steps:
            st.write(f"- {step}")

    st.divider()

    # Run options
    col1, col2 = st.columns(2)

    with col1:
        dry_run = st.checkbox(
            "Dry Run (validate only)", value=False, key="pipeline_dry_run", help="Check configuration without running"
        )

        continue_from = st.selectbox(
            "Continue From",
            options=["beginning", "last_completed", "preprocessing", "segmentation", "features", "tracking"],
            index=0,
            key="pipeline_continue_from",
            help="Resume from a specific stage",
        )

    with col2:
        force_rerun = st.checkbox(
            "Force Rerun All", value=False, key="pipeline_force_rerun", help="Ignore existing outputs"
        )

        st.checkbox("Save Checkpoints", value=True, key="pipeline_checkpoints", help="Save state after each stage")

    st.divider()

    # Run buttons
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if st.button("Save Parameters", key="save_params_pipeline", use_container_width=True):
            from ..params import save_params_csv_simple

            save_params_csv_simple()
            st.success("Parameters saved")

    with col2:
        if st.button("Save & Run Pipeline", type="primary", use_container_width=True):
            from ..params import save_params_csv_simple

            save_params_csv_simple()
            if dry_run:
                validate_pipeline(params, project_root)
            else:
                run_full_pipeline(params, project_root, continue_from, force_rerun)

    with col3:
        if st.button("Reset Progress", use_container_width=True):
            reset_all_stages()
            st.success("Pipeline progress reset")
            st.rerun()

    with col4:
        if st.button("Stop Pipeline", use_container_width=True, type="secondary"):
            set_state("pipeline_stop_requested", True)
            st.warning("Stop requested - will stop after current stage")


def render_progress_tab(params: dict, project_root: Path):
    """Render pipeline progress tab."""
    st.markdown("### Pipeline Progress")

    # Overall progress
    completed = sum(1 for s in STAGES if is_stage_completed(s))
    total = len(STAGES)

    st.progress(completed / total if total > 0 else 0)
    st.caption(f"Completed: {completed} / {total} stages")

    # Per-stage status
    st.divider()
    st.markdown("#### Stage Status")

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
        col1, col2, col3 = st.columns([0.4, 0.4, 0.2])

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
    st.markdown("#### Recent Logs")

    log_messages = get_state("log_messages", [])
    if log_messages:
        for msg in log_messages[-20:]:
            st.caption(msg)
    else:
        st.caption("No log messages yet")

    # Refresh button
    if st.button("Refresh Status", use_container_width=True):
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


def run_full_pipeline(params: dict, project_root: Path, continue_from: str, force_rerun: bool):
    """Execute the pipeline."""
    from ..state import add_log_message

    add_log_message(f"Pipeline started at {project_root}")

    # Determine starting point
    if continue_from != "beginning":
        add_log_message(f"Continuing from: {continue_from}")

    # Create project directory
    project_root.mkdir(parents=True, exist_ok=True)

    # Save parameters
    save_params_csv(str(project_root / "processing_parameters.csv"))

    # Build stages list
    stages = []
    if get_param(params, "pipeline_run_preprocess", True):
        stages.append("Preprocess")
    if get_param(params, "pipeline_run_segment", True):
        stages.append("Segment")
    if get_param(params, "pipeline_run_features", True):
        stages.append("Features")
    if get_param(params, "pipeline_run_classify", False):
        stages.append("Classify")
    if get_param(params, "pipeline_run_track", True):
        stages.append("Track")
    if get_param(params, "pipeline_run_postprocess", False):
        stages.append("Postprocess")

    progress_bar = st.progress(0)
    status_text = st.empty()

    try:
        for i, stage in enumerate(stages):
            status_text.text(f"Running {stage}...")
            set_state("current_stage", stage)
            set_state("stage_progress", i / len(stages))

            # Call appropriate API function for each stage
            if stage == "Preprocess":
                from bfs2.api import run_preprocessing
                from bfs2.types import PreprocessRequest

                raw_path = get_param(params, "raw", "")
                request = PreprocessRequest(
                    input_path=Path(raw_path),
                    output_dir=project_root,
                    black_reference=get_param(params, "blackref_enabled", False),
                    z_attenuation=get_param(params, "zatt_enabled", False),
                    denoise=get_param(params, "denoise_enabled", False),
                    denoise_model=get_param(params, "denoise_model", "denoise_cyto3"),
                    gpu_device=_primary_gpu(get_param(params, "gpu_devices", get_param(params, "gpu_device", 0))),
                    gpu_devices=_parse_gpu_ids(get_param(params, "gpu_devices", get_param(params, "gpu_device", "0"))),
                    gpu_slots_per_device=int(get_param(params, "gpu_slots_per_device", 1)),
                    gpu_auto_tune=_as_bool(get_param(params, "gpu_auto_tune", True), default=True),
                )
                result = run_preprocessing(request)

            elif stage == "Segment":
                from bfs2.api import run_segmentation
                from bfs2.types import SegmentationRequest

                raw_path = get_param(params, "raw", "")
                request = SegmentationRequest(
                    input_path=Path(raw_path),
                    channel=get_param(params, f"ch{get_param(params, 'nuclei_channel_index', 0)}_name", "C0"),
                    output_dir=project_root,
                    model_type=get_param(params, "seg_model_nuc", "cyto3"),
                    flow_threshold=get_param(params, "seg_flow_threshold", 0.4),
                    cellprob_threshold=get_param(params, "seg_cellprob_threshold", 0.0),
                    min_size=get_param(params, "seg_min_size", 1000),
                    use_gpu=get_param(params, "pipeline_use_gpu", True),
                    gpu_device=_primary_gpu(get_param(params, "seg_gpu_devices", get_param(params, "seg_gpu_device", 0))),
                    gpu_devices=_parse_gpu_ids(get_param(params, "seg_gpu_devices", get_param(params, "seg_gpu_device", "0"))),
                    gpu_slots_per_device=int(get_param(params, "seg_gpu_slots_per_device", 1)),
                    gpu_auto_tune=_as_bool(get_param(params, "seg_gpu_auto_tune", True), default=True),
                    use_tensorrt=_as_bool(get_param(params, "seg_use_tensorrt", False), default=False),
                    compile_model=_as_bool(get_param(params, "seg_compile_model", False), default=False),
                    generate_performance_report=_as_bool(
                        get_param(params, "seg_generate_performance_report", False), default=False
                    ),
                )
                result = run_segmentation(request)

            elif stage == "Features":
                from bfs2.api import run_features
                from bfs2.types import FeatureRequest

                request = FeatureRequest(
                    masks_dir=project_root / "masks",
                    raw_dir=project_root / "preprocessed",
                    output_dir=project_root,
                    use_gpu=get_param(params, "pipeline_use_gpu", True),
                    gpu_device=_primary_gpu(get_param(params, "feat_gpu_device", 0)),
                    gpu_devices=_parse_gpu_ids(get_param(params, "feat_gpu_device", "0")),
                    gpu_slots_per_device=int(get_param(params, "feat_gpu_slots", 1)),
                    gpu_auto_tune=_as_bool(get_param(params, "feat_gpu_auto_tune", True), default=True),
                )
                result = run_features(request)

            elif stage == "Track":
                from bfs2.api import run_tracking
                from bfs2.types import TrackingRequest
                from bfs2.utils.folder_naming import get_track_folder_name

                # Build tracking output folder (tracked/{masks_folder}_tracked)
                seg_output = get_param(params, "seg_output_folder", "masks")
                track_folder = get_track_folder_name(seg_output)
                track_output_dir = project_root / "tracked" / track_folder

                request = TrackingRequest(
                    masks_dir=project_root / "segmented" / seg_output,
                    output_dir=track_output_dir,
                    search_radius=get_param(params, "track_search_radius", 50.0),
                    gap_frames=get_param(params, "track_gap_frames", 2),
                    min_track_length=get_param(params, "track_min_length", 3),
                    use_gpu=get_param(params, "pipeline_use_gpu", True),
                    gpu_device=_primary_gpu(get_param(params, "track_gpu_devices", get_param(params, "track_gpu_device", 0))),
                    gpu_devices=_parse_gpu_ids(get_param(params, "track_gpu_devices", get_param(params, "track_gpu_device", "0"))),
                    gpu_slots_per_device=int(get_param(params, "track_gpu_slots_per_device", 1)),
                    gpu_auto_tune=_as_bool(get_param(params, "track_gpu_auto_tune", True), default=True),
                )
                result = run_tracking(request)

            elif stage == "Classify":
                from bfs2.api import run_classification
                from bfs2.types import ClassificationRequest

                # Resolve features path from params or default
                cls_features_file = get_param(params, "cls_features_file", "")
                if cls_features_file:
                    # Check features/ then FEATURES/ directories
                    for features_parent in ["features", "FEATURES"]:
                        candidate = project_root / features_parent / cls_features_file
                        if candidate.exists():
                            cls_features_path = candidate
                            break
                    else:
                        cls_features_path = project_root / "features" / cls_features_file
                else:
                    cls_features_path = project_root / "features" / "features.parquet"

                # Resolve model path from params
                cls_model_file = get_param(params, "cls_model_file", "")
                cls_model_path = (project_root / "models" / cls_model_file) if cls_model_file else None

                request = ClassificationRequest(
                    features_path=cls_features_path,
                    output_dir=project_root,
                    model_path=cls_model_path,
                    classifier_type=get_param(
                        params, "cls_model_type", get_param(params, "classify_type", "random_forest")
                    ),
                    use_gpu=get_param(params, "classify_use_gpu", True),
                )
                result = run_classification(request)

            elif stage == "Postprocess":
                # Postprocessing is handled separately
                result = type("Result", (), {"success": True})()

            # Check result
            if hasattr(result, "success") and not result.success:
                error_msg = getattr(result, "error_message", "Unknown error")
                status_text.error(f"{stage} failed: {error_msg}")
                if not get_param(params, "pipeline_continue_on_error", False):
                    break
            else:
                add_completed_stage(stage.lower())

            progress_bar.progress((i + 1) / len(stages))

        # Save to history
        save_run_history(project_root, stages, "completed")

        set_state("current_stage", None)
        status_text.success("Pipeline completed successfully!")

    except Exception as e:
        status_text.error(f"Pipeline error: {e}")
        save_run_history(project_root, stages, f"failed: {e}")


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
