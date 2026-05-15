"""
Segmentation Page for BFS2 Streamlit UI.

Handles Cellpose segmentation parameters and execution with full
ROI detection, object filtering, merged nuclei detection, and custom model support.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import streamlit as st

from bfs2.utils.folder_naming import get_seg_folder_name

from ..params import get_param, reload_params_from_csv, set_param
from ..state import add_completed_stage, get_state, restore_completed_stages_from_disk, set_state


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


def render_segment_page():
    """Render the Segmentation page."""
    st.subheader("Segmentation")

    # Reload params from CSV to ensure we have latest values (e.g., anisotropy from metadata)
    params = reload_params_from_csv()

    # Check prerequisites - try multiple ways to find input data
    raw_path = get_param(params, "raw", "")

    # If raw_path is empty, check if there are preprocessed files in the project
    project_root = Path(get_state("project_root", "project"))
    preprocessed_dir = project_root / "preprocessed"
    has_preprocessed = preprocessed_dir.exists() and any(preprocessed_dir.rglob("*.tif"))

    if not raw_path and not has_preprocessed:
        st.warning("Please load data in the Load Data tab first")
        st.info("Set the project root and enter the path to your microscopy file, then click 'Save & Mark Complete'")

        # Provide button to restore state from disk
        if st.button("Scan Project for Existing Data", key="scan_project_seg"):
            restore_completed_stages_from_disk(project_root)
            st.rerun()
        return

    # If we have preprocessed data but no raw path, show info about using existing data
    if not raw_path and has_preprocessed:
        st.info("Detected existing preprocessed data. You can proceed with segmentation.")
        raw_path = str(preprocessed_dir)

    st.info(f"Input: {Path(raw_path).name}")

    # Debug mode and skip existing at top
    col_top1, col_top2 = st.columns(2)
    with col_top1:
        debug_mode = st.checkbox(
            "Debug Mode",
            value=get_param(params, "seg_debug_mode", False),
            key="seg_debug_mode",
            help="Enable verbose debug output",
        )
        if debug_mode != get_param(params, "seg_debug_mode", False):
            set_param("seg_debug_mode", str(debug_mode).lower(), save=True)
    with col_top2:
        skip_existing = st.checkbox(
            "Skip if Exists",
            value=get_param(params, "seg_skip_if_exists", False),
            key="seg_skip_if_exists",
            help="Skip processing files that already have segmentation output",
        )
        if skip_existing != get_param(params, "seg_skip_if_exists", False):
            set_param("seg_skip_if_exists", str(skip_existing).lower(), save=True)

    # Create tabs for organized settings
    tabs = st.tabs(["Input & Model", "ROI Detection", "Preprocessing", "Merged Detection", "Filtering", "Performance"])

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

    # ==================== PERFORMANCE ====================
    with tabs[5]:
        render_performance_settings(params)

    # ==================== RUN BUTTON ====================
    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("Save Parameters", key="save_params_seg", use_container_width=True):
            from ..params import save_params_csv_simple

            save_params_csv_simple()
            st.success("Parameters saved")

    with col2:
        if st.button("Save & Run Segmentation", type="primary", use_container_width=True):
            from bfs2.utils.stop_flag import clear_stop

            from ..params import save_params_csv_simple

            save_params_csv_simple()
            clear_stop(project_root)  # Clear any stale stop flag
            run_segmentation_action(params)

    with col3:
        if st.button("Stop Processing", key="stop_seg", use_container_width=True):
            from bfs2.utils.stop_flag import request_stop

            request_stop(project_root)
            st.warning("Stop requested - processing will stop after current task completes")


def render_input_model_settings(params: dict):
    """Render input selection and model settings."""
    st.markdown("### Input Selection")

    # Input source options
    input_sources = [
        "Raw (no preprocessing)",
        "Raw Denoised",
        "Fixed Offset Corrected",
        "Fixed Offset Corrected Denoised",
        "Fixed Offset + Attenuation Corrected",
        "Fixed Offset + Attenuation + Denoised",
        "Black Ref Subtracted",
        "Black Ref Subtracted Denoised",
        "Black Ref + Attenuation Corrected",
        "Black Ref + Attenuation + Denoised",
    ]

    # Check if cell segmentation is enabled to show separate input sources
    run_cyto_current = get_param(params, "seg_run_cyto", False)

    if run_cyto_current:
        # Separate input sources for nuclei and cell segmentation
        st.caption(
            "Nuclei and cell segmentation can use different input sources (e.g., denoised for fluorescent nuclei, non-denoised for brightfield)"
        )
        input_cols = st.columns(2)

        with input_cols[0]:
            current_nuclei_source = get_param(
                params, "seg_nuclei_input_source", get_param(params, "seg_input_source", "Raw Denoised")
            )
            if current_nuclei_source not in input_sources:
                current_nuclei_source = "Raw Denoised"

            nuclei_input_source = st.selectbox(
                "Nuclei Input Source",
                options=input_sources,
                index=input_sources.index(current_nuclei_source),
                key="seg_nuclei_input_source",
                help="Preprocessed images for nuclei segmentation (typically denoised for fluorescent channels)",
            )
            if nuclei_input_source != get_param(params, "seg_nuclei_input_source", current_nuclei_source):
                set_param("seg_nuclei_input_source", nuclei_input_source, save=True)

        with input_cols[1]:
            # Default cell source to non-denoised version of nuclei source
            default_cell_source = current_nuclei_source.replace(" Denoised", "").replace(" + Denoised", "")
            if default_cell_source not in input_sources:
                default_cell_source = "Fixed Offset Corrected"
            current_cell_source = get_param(params, "seg_cell_input_source", default_cell_source)
            if current_cell_source not in input_sources:
                current_cell_source = default_cell_source

            cell_input_source = st.selectbox(
                "Cell Input Source",
                options=input_sources,
                index=input_sources.index(current_cell_source),
                key="seg_cell_input_source",
                help="Preprocessed images for cell segmentation (brightfield typically doesn't need denoising)",
            )
            if cell_input_source != get_param(params, "seg_cell_input_source", current_cell_source):
                set_param("seg_cell_input_source", cell_input_source, save=True)

        # Also update legacy seg_input_source to nuclei source for backwards compatibility
        set_param("seg_input_source", nuclei_input_source, save=False)
    else:
        # Single input source when only running nuclei segmentation
        current_source = get_param(params, "seg_input_source", "Raw Denoised")
        if current_source not in input_sources:
            current_source = "Raw Denoised"

        input_source = st.selectbox(
            "Segmentation Input Source",
            options=input_sources,
            index=input_sources.index(current_source),
            key="seg_input_source",
            help="Select which preprocessed images to use for segmentation",
        )
        if input_source != get_param(params, "seg_input_source", "Raw Denoised"):
            set_param("seg_input_source", input_source, save=True)
        # Also set nuclei source for consistency
        set_param("seg_nuclei_input_source", input_source, save=False)

    # Auto-detect crop from Load Data settings
    crop_enabled = get_param(params, "crop_enabled", "false").lower() == "true"
    if crop_enabled:
        st.info("Cropping enabled in Load Data - will automatically use *_Crop folders")
    else:
        # Allow manual override if cropping wasn't enabled but user wants to use existing crops
        use_cropped = st.checkbox(
            "Use Cropped Volumes (if available)",
            value=get_param(params, "seg_use_cropped", False),
            key="seg_use_cropped",
            help="Use *_Crop folders instead of full FOV",
        )
        if use_cropped != get_param(params, "seg_use_cropped", False):
            set_param("seg_use_cropped", str(use_cropped).lower(), save=True)

    st.divider()

    # Segmentation modes at top
    st.markdown("### Segmentation Modes")
    mode_cols = st.columns(4)

    with mode_cols[0]:
        run_nuclei = st.checkbox(
            "Run nuclei segmentation", value=get_param(params, "seg_run_nuclei", True), key="seg_run_nuclei"
        )
        if run_nuclei != get_param(params, "seg_run_nuclei", True):
            set_param("seg_run_nuclei", str(run_nuclei).lower(), save=True)

    with mode_cols[1]:
        run_cyto = st.checkbox(
            "Run cell segmentation", value=get_param(params, "seg_run_cyto", False), key="seg_run_cyto"
        )
        if run_cyto != get_param(params, "seg_run_cyto", False):
            set_param("seg_run_cyto", str(run_cyto).lower(), save=True)
            st.rerun()  # Force rerun to show/hide cell settings

    with mode_cols[2]:
        filter_cyto = st.checkbox(
            "Filter cells by nuclei",
            value=get_param(params, "seg_filter_cyto_by_nuclei", True),
            key="seg_filter_cyto_by_nuclei",
            help="Remove cells without overlapping nuclei",
        )
        if filter_cyto != get_param(params, "seg_filter_cyto_by_nuclei", True):
            set_param("seg_filter_cyto_by_nuclei", str(filter_cyto).lower(), save=True)

    with mode_cols[3]:
        obj_filtering = st.checkbox(
            "Object Filtering",
            value=get_param(params, "seg_obj_filtering", True),
            key="seg_obj_filtering",
            help="Filter by size and z-span",
        )
        if obj_filtering != get_param(params, "seg_obj_filtering", True):
            set_param("seg_obj_filtering", str(obj_filtering).lower(), save=True)

    st.divider()

    # Get current run states
    run_cyto_current = st.session_state.get("seg_run_cyto", get_param(params, "seg_run_cyto", False))
    run_nuclei_current = st.session_state.get("seg_run_nuclei", get_param(params, "seg_run_nuclei", True))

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
            st.markdown("### Nuclei Segmentation")

            seg_model_nuc = st.text_input(
                "Nuclei Model Path",
                value=get_param(params, "seg_model_nuc", ""),
                key="seg_model_nuc",
                help="Path to custom nuclei model or leave empty for default",
            )
            if seg_model_nuc != get_param(params, "seg_model_nuc", ""):
                set_param("seg_model_nuc", seg_model_nuc, save=True)

            seg_methods = ["2d_stitched", "3d_flows"]
            nuc_method = st.selectbox(
                "Nuclei Segmentation Method",
                options=seg_methods,
                index=seg_methods.index(get_param(params, "seg_nuclei_method", "2d_stitched")),
                key="seg_nuclei_method",
                help="2D stitched: segment each Z slice then stitch. 3D flows: native 3D segmentation.",
            )
            if nuc_method != get_param(params, "seg_nuclei_method", "2d_stitched"):
                set_param("seg_nuclei_method", nuc_method, save=True)

            st.markdown("#### Nuclei Cellpose Parameters")

            nuc_flow_threshold = st.number_input(
                "Nuclei Flow Threshold",
                value=float(get_param(params, "seg_nuclei_flow_threshold", 0.4)),
                min_value=0.0,
                max_value=5.0,
                step=0.1,
                format="%.2f",
                key="seg_nuclei_flow_threshold",
                help="Flow error threshold for nuclei mask creation",
            )
            if nuc_flow_threshold != get_param(params, "seg_nuclei_flow_threshold", 0.4):
                set_param("seg_nuclei_flow_threshold", nuc_flow_threshold, save=True)

            nuc_cellprob = st.number_input(
                "Nuclei Cell Probability Threshold",
                value=float(get_param(params, "seg_nuclei_cellprob_threshold", 0.0)),
                min_value=-6.0,
                max_value=6.0,
                step=0.1,
                format="%.2f",
                key="seg_nuclei_cellprob_threshold",
            )
            if nuc_cellprob != get_param(params, "seg_nuclei_cellprob_threshold", 0.0):
                set_param("seg_nuclei_cellprob_threshold", nuc_cellprob, save=True)

            # Anisotropic flow smoothing: separate Z and XY sigmas to fix ring artifacts
            nuc_smooth_col1, nuc_smooth_col2 = st.columns(2)
            with nuc_smooth_col1:
                nuc_flow3d_smooth_z = st.number_input(
                    "Nuclei Flow 3D Smooth Z",
                    value=float(get_param(params, "seg_nuclei_flow3d_smooth_z", 3.0)),
                    min_value=0.0,
                    max_value=20.0,
                    step=0.5,
                    format="%.1f",
                    key="seg_nuclei_flow3d_smooth_z",
                    help="Z-axis flow smoothing sigma (fixes ring artifacts in 3D flows)",
                )
                if nuc_flow3d_smooth_z != get_param(params, "seg_nuclei_flow3d_smooth_z", 3.0):
                    set_param("seg_nuclei_flow3d_smooth_z", nuc_flow3d_smooth_z, save=True)
            with nuc_smooth_col2:
                nuc_flow3d_smooth_xy = st.number_input(
                    "Nuclei Flow 3D Smooth XY",
                    value=float(get_param(params, "seg_nuclei_flow3d_smooth_xy", 0.0)),
                    min_value=0.0,
                    max_value=10.0,
                    step=0.5,
                    format="%.1f",
                    key="seg_nuclei_flow3d_smooth_xy",
                    help="XY-axis flow smoothing sigma",
                )
                if nuc_flow3d_smooth_xy != get_param(params, "seg_nuclei_flow3d_smooth_xy", 0.0):
                    set_param("seg_nuclei_flow3d_smooth_xy", nuc_flow3d_smooth_xy, save=True)

            nuc_min_size = st.number_input(
                "Nuclei Min Size (voxels)",
                value=int(get_param(params, "seg_nuclei_min_size", 1000)),
                min_value=0,
                step=100,
                key="seg_nuclei_min_size",
            )
            if nuc_min_size != get_param(params, "seg_nuclei_min_size", 1000):
                set_param("seg_nuclei_min_size", nuc_min_size, save=True)

            nuc_stitch_threshold = st.number_input(
                "Nuclei Stitch Threshold",
                value=float(get_param(params, "seg_nuclei_stitch_threshold", 0.5)),
                min_value=0.0,
                max_value=1.0,
                step=0.1,
                format="%.2f",
                key="seg_nuclei_stitch_threshold",
                help="IoU threshold for stitching 2D slices into 3D objects (2D method only)",
            )
            if nuc_stitch_threshold != get_param(params, "seg_nuclei_stitch_threshold", 0.5):
                set_param("seg_nuclei_stitch_threshold", nuc_stitch_threshold, save=True)

            nuc_niter = st.number_input(
                "Nuclei niter",
                value=int(get_param(params, "seg_nuclei_niter", 0)),
                min_value=0,
                max_value=2000,
                step=50,
                key="seg_nuclei_niter",
                help="Number of iterations for flow dynamics. 0 = auto (scaled by diameter). Higher values can improve quality but increase runtime.",
            )
            if nuc_niter != get_param(params, "seg_nuclei_niter", 0):
                set_param("seg_nuclei_niter", nuc_niter, save=True)

            nuc_normalize = st.checkbox(
                "Nuclei Cellpose Normalize",
                value=get_param(params, "seg_nuclei_normalize", True),
                key="seg_nuclei_normalize",
                help="Let Cellpose normalize input. Disable if already preprocessed to [0,1]. Disabling may improve performance.",
            )
            if nuc_normalize != get_param(params, "seg_nuclei_normalize", True):
                set_param("seg_nuclei_normalize", str(nuc_normalize).lower(), save=True)

            # Channel info from Load Data (read-only)
            nuclei_ch_idx_raw = get_param(params, "nuclei_channel_index", None)
            if nuclei_ch_idx_raw is not None and nuclei_ch_idx_raw != "":
                nuclei_ch_idx = int(nuclei_ch_idx_raw)
                nuclei_ch_name = get_param(params, f"ch{nuclei_ch_idx}_name", f"C{nuclei_ch_idx}")
                st.text_input("Nuclei Channel", value=f"{nuclei_ch_name} (idx: {nuclei_ch_idx})", disabled=True)
            else:
                st.warning("Nuclei channel not configured - run Load Data first")

    # ==================== CELL SETTINGS ====================
    if run_cyto_current and col_cell is not None:
        with col_cell:
            st.markdown("### Cell Segmentation")

            seg_model_cyto = st.text_input(
                "Cell Model Path",
                value=get_param(params, "seg_model_cyto", ""),
                key="seg_model_cyto",
                help="Path to custom cell/cyto model or leave empty for default",
            )
            if seg_model_cyto != get_param(params, "seg_model_cyto", ""):
                set_param("seg_model_cyto", seg_model_cyto, save=True)

            seg_methods = ["2d_stitched", "3d_flows"]
            cell_method = st.selectbox(
                "Cell Segmentation Method",
                options=seg_methods,
                index=seg_methods.index(get_param(params, "seg_cell_method", "2d_stitched")),
                key="seg_cell_method",
                help="2D stitched: segment each Z slice then stitch. 3D flows: native 3D segmentation.",
            )
            if cell_method != get_param(params, "seg_cell_method", "2d_stitched"):
                set_param("seg_cell_method", cell_method, save=True)

            st.markdown("#### Cell Cellpose Parameters")

            cell_flow_threshold = st.number_input(
                "Cell Flow Threshold",
                value=float(get_param(params, "seg_cell_flow_threshold", 0.4)),
                min_value=0.0,
                max_value=5.0,
                step=0.1,
                format="%.2f",
                key="seg_cell_flow_threshold",
                help="Flow error threshold for cell mask creation",
            )
            if cell_flow_threshold != get_param(params, "seg_cell_flow_threshold", 0.4):
                set_param("seg_cell_flow_threshold", cell_flow_threshold, save=True)

            cell_cellprob = st.number_input(
                "Cell Probability Threshold",
                value=float(get_param(params, "seg_cell_cellprob_threshold", 0.0)),
                min_value=-6.0,
                max_value=6.0,
                step=0.1,
                format="%.2f",
                key="seg_cell_cellprob_threshold",
            )
            if cell_cellprob != get_param(params, "seg_cell_cellprob_threshold", 0.0):
                set_param("seg_cell_cellprob_threshold", cell_cellprob, save=True)

            # Anisotropic flow smoothing: separate Z and XY sigmas to fix ring artifacts
            cell_smooth_col1, cell_smooth_col2 = st.columns(2)
            with cell_smooth_col1:
                cell_flow3d_smooth_z = st.number_input(
                    "Cell Flow 3D Smooth Z",
                    value=float(get_param(params, "seg_cell_flow3d_smooth_z", 3.0)),
                    min_value=0.0,
                    max_value=20.0,
                    step=0.5,
                    format="%.1f",
                    key="seg_cell_flow3d_smooth_z",
                    help="Z-axis flow smoothing sigma (fixes ring artifacts in 3D flows)",
                )
                if cell_flow3d_smooth_z != get_param(params, "seg_cell_flow3d_smooth_z", 3.0):
                    set_param("seg_cell_flow3d_smooth_z", cell_flow3d_smooth_z, save=True)
            with cell_smooth_col2:
                cell_flow3d_smooth_xy = st.number_input(
                    "Cell Flow 3D Smooth XY",
                    value=float(get_param(params, "seg_cell_flow3d_smooth_xy", 0.0)),
                    min_value=0.0,
                    max_value=10.0,
                    step=0.5,
                    format="%.1f",
                    key="seg_cell_flow3d_smooth_xy",
                    help="XY-axis flow smoothing sigma",
                )
                if cell_flow3d_smooth_xy != get_param(params, "seg_cell_flow3d_smooth_xy", 0.0):
                    set_param("seg_cell_flow3d_smooth_xy", cell_flow3d_smooth_xy, save=True)

            cell_min_size = st.number_input(
                "Cell Min Size (voxels)",
                value=int(get_param(params, "seg_cell_min_size", 2000)),
                min_value=0,
                step=100,
                key="seg_cell_min_size",
            )
            if cell_min_size != get_param(params, "seg_cell_min_size", 2000):
                set_param("seg_cell_min_size", cell_min_size, save=True)

            cell_stitch_threshold = st.number_input(
                "Cell Stitch Threshold",
                value=float(get_param(params, "seg_cell_stitch_threshold", 0.5)),
                min_value=0.0,
                max_value=1.0,
                step=0.1,
                format="%.2f",
                key="seg_cell_stitch_threshold",
                help="IoU threshold for stitching 2D slices into 3D objects (2D method only)",
            )
            if cell_stitch_threshold != get_param(params, "seg_cell_stitch_threshold", 0.5):
                set_param("seg_cell_stitch_threshold", cell_stitch_threshold, save=True)

            cell_niter = st.number_input(
                "Cell niter",
                value=int(get_param(params, "seg_cell_niter", 0)),
                min_value=0,
                max_value=2000,
                step=50,
                key="seg_cell_niter",
                help="Number of iterations for flow dynamics. 0 = auto (scaled by diameter). Higher values can improve quality but increase runtime.",
            )
            if cell_niter != get_param(params, "seg_cell_niter", 0):
                set_param("seg_cell_niter", cell_niter, save=True)

            cell_normalize = st.checkbox(
                "Cell Cellpose Normalize",
                value=get_param(params, "seg_cell_normalize", True),
                key="seg_cell_normalize",
                help="Let Cellpose normalize input. Disable if already preprocessed to [0,1]. Disabling may improve performance.",
            )
            if cell_normalize != get_param(params, "seg_cell_normalize", True):
                set_param("seg_cell_normalize", str(cell_normalize).lower(), save=True)

            # Channel info from Load Data (read-only)
            cyto_ch_idx_raw = get_param(params, "cyto_channel_index", None)
            if cyto_ch_idx_raw is not None and cyto_ch_idx_raw != "":
                cyto_ch_idx = int(cyto_ch_idx_raw)
                cyto_ch_name = get_param(params, f"ch{cyto_ch_idx}_name", f"C{cyto_ch_idx}")
                st.text_input("Cell Channel", value=f"{cyto_ch_name} (idx: {cyto_ch_idx})", disabled=True)
            else:
                st.warning("Cell channel not configured - run Load Data first")

    st.divider()

    # ==================== MASK HARMONIZATION (when both enabled) ====================
    if run_cyto_current and run_nuclei_current:
        st.markdown("### Nuclei/Cell Mask Harmonization")

        # Load from saved masks option - for iterating on harmonization without re-running Cellpose
        load_from_seg_crops = st.checkbox(
            "⚡ Load from Saved Masks (Skip Cellpose)",
            value=get_param(params, "seg_load_from_seg_crops", False),
            key="seg_load_from_seg_crops",
            help=(
                "Skip Cellpose segmentation and load masks from PreprocessCrops folder. "
                "Use this to iterate on harmonization/fragment fixing parameters without re-running segmentation. "
                "Requires 'Save Preprocessed Segmentation Crops' (in Performance tab) to have been enabled on a previous run."
            ),
        )
        if load_from_seg_crops != get_param(params, "seg_load_from_seg_crops", False):
            set_param("seg_load_from_seg_crops", str(load_from_seg_crops).lower(), save=True)

        if load_from_seg_crops:
            st.info(
                "🔄 **Harmonization Iteration Mode**: Cellpose will be skipped. "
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
            current_relabel = get_param(params, "seg_relabel_mode", "cell_by_nuclei")
            relabel_mode = st.selectbox(
                "Object ID Alignment",
                options=list(relabel_options.keys()),
                format_func=lambda x: relabel_options[x],
                index=list(relabel_options.keys()).index(current_relabel),
                key="seg_relabel_mode",
                help=(
                    "**cell_by_nuclei**: Cell masks get the object_id of their overlapping nucleus. "
                    "**nuclei_by_cell**: Nuclei fragments within a cell are merged (clips nuclei to cell bounds). "
                    "**nuclei_by_cell_expand**: Like nuclei_by_cell but expands cells to fully contain nuclei. "
                    "Useful for prophase/metaphase where nuclei have intensity gaps."
                ),
            )
            if relabel_mode != current_relabel:
                set_param("seg_relabel_mode", relabel_mode, save=True)

        with harm_cols[1]:
            boundary_options = {
                "none": "No boundary adjustment",
                "shave": "Shave nuclei to cell bounds",
                "reassign": "Reassign to neighbors",
            }
            current_boundary = get_param(params, "seg_boundary_mode", "none")
            boundary_mode = st.selectbox(
                "Nuclei Boundary Handling",
                options=list(boundary_options.keys()),
                format_func=lambda x: boundary_options[x],
                index=list(boundary_options.keys()).index(current_boundary),
                key="seg_boundary_mode",
                help=(
                    "**shave**: Remove nuclei voxels that extend outside their cell mask. "
                    "**reassign**: Transfer protruding nuclei voxels to neighboring cell's nucleus. "
                    "Useful when nuclei segmentation extends beyond cell boundaries."
                ),
            )
            if boundary_mode != current_boundary:
                set_param("seg_boundary_mode", boundary_mode, save=True)

        # Additional harmonization options
        harm_cols2 = st.columns(2)
        with harm_cols2[0]:
            keep_unmatched = st.checkbox(
                "Keep Unmatched Cells",
                value=get_param(params, "seg_keep_unmatched", False),
                key="seg_keep_unmatched",
                help=(
                    "Keep cells that don't overlap with any nucleus. "
                    "They will be assigned new sequential IDs after the matched cells. "
                    "If unchecked, cells without nuclei overlap are discarded."
                ),
            )
            if keep_unmatched != get_param(params, "seg_keep_unmatched", False):
                set_param("seg_keep_unmatched", str(keep_unmatched).lower(), save=True)

        with harm_cols2[1]:
            ensure_sequential = st.checkbox(
                "Ensure Sequential Labels",
                value=get_param(params, "seg_ensure_sequential", True),
                key="seg_ensure_sequential",
                help=(
                    "Relabel all objects to have sequential IDs (1, 2, 3, ...). "
                    "Required for CellProfiler compatibility. "
                    "Ensures no gaps in object numbering after filtering."
                ),
            )
            if ensure_sequential != get_param(params, "seg_ensure_sequential", True):
                set_param("seg_ensure_sequential", str(ensure_sequential).lower(), save=True)

        # Fragment fixing options
        st.markdown("#### Disconnected Fragment Fixing")
        st.caption(
            "Fix 2D fragments caused by Cellpose flow artifacts. Fragments are reassigned "
            "to Z-connected neighbors (priority) or perimeter neighbors (fallback)."
        )

        frag_cols = st.columns(3)
        with frag_cols[0]:
            fix_fragments_before = st.checkbox(
                "Fix before harmonization",
                value=get_param(params, "seg_fix_fragments_before", False),
                key="seg_fix_fragments_before",
                help=(
                    "Fix disconnected fragments BEFORE harmonization. "
                    "Corrects Cellpose flow artifacts that bleed across nucleus boundaries."
                ),
            )
            if fix_fragments_before != get_param(params, "seg_fix_fragments_before", False):
                set_param("seg_fix_fragments_before", str(fix_fragments_before).lower(), save=True)

        with frag_cols[1]:
            fix_fragments_after = st.checkbox(
                "Fix after harmonization",
                value=get_param(params, "seg_fix_fragments_after", False),
                key="seg_fix_fragments_after",
                help=(
                    "Fix disconnected fragments AFTER harmonization. "
                    "Cleans up any new fragments created by harmonization."
                ),
            )
            if fix_fragments_after != get_param(params, "seg_fix_fragments_after", False):
                set_param("seg_fix_fragments_after", str(fix_fragments_after).lower(), save=True)

        with frag_cols[2]:
            fragment_max_pct = st.slider(
                "Fragment max %",
                min_value=1,
                max_value=50,
                value=int(get_param(params, "seg_fragment_max_pct", 10)),
                step=1,
                key="seg_fragment_max_pct",
                help=(
                    "Maximum fragment size as percentage of label's total volume. "
                    "Fragments larger than this are kept with original label. "
                    "Default: 10%"
                ),
            )
            if fragment_max_pct != int(get_param(params, "seg_fragment_max_pct", 10)):
                set_param("seg_fragment_max_pct", str(fragment_max_pct), save=True)

        st.divider()

    # ==================== SHARED SETTINGS ====================
    st.markdown("### Shared Settings")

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
        anisotropy_override = st.checkbox(
            "Override anisotropy",
            value=get_param(params, "seg_anisotropy_override", "false").lower() == "true",
            key="seg_anisotropy_override",
            help="Check to manually set anisotropy ratio (use 1.0 to disable Z-upsampling)",
        )
        # Only save override checkbox state if it changed
        current_override = get_param(params, "seg_anisotropy_override", "false").lower() == "true"
        if anisotropy_override != current_override:
            set_param("seg_anisotropy_override", str(anisotropy_override).lower(), save=True)

        if anisotropy_override:
            anisotropy_override_value = st.number_input(
                "Explicit Anisotropy Value",
                value=float(get_param(params, "seg_anisotropy_override_value", 1.0)),
                min_value=0.1,
                max_value=20.0,
                step=0.1,
                format="%.3f",
                key="seg_anisotropy_override_value",
                help="Set to 1.0 to disable Z-upsampling (may reduce ring artifacts)",
            )
            # Only save override value if it changed
            current_value = float(get_param(params, "seg_anisotropy_override_value", 1.0))
            if anisotropy_override_value != current_value:
                set_param("seg_anisotropy_override_value", str(anisotropy_override_value), save=True)

        downsample = st.number_input(
            "Downsample Factor", value=int(get_param(params, "seg_downsample", 2)), min_value=1, key="seg_downsample"
        )
        if downsample != get_param(params, "seg_downsample", 2):
            set_param("seg_downsample", downsample, save=True)

    with shared_cols[1]:
        batch_workers = st.number_input(
            "Parallel Workers",
            value=int(get_param(params, "seg_batch_workers", 1)),
            min_value=1,
            max_value=16,
            key="seg_batch_workers",
            help="Number of timepoints/files to process in parallel",
        )
        if batch_workers != get_param(params, "seg_batch_workers", 1):
            set_param("seg_batch_workers", batch_workers, save=True)

        batch_size = st.number_input(
            "Batch Size",
            value=int(get_param(params, "seg_batch_size", 32)),
            min_value=1,
            max_value=256,
            step=8,
            key="seg_batch_size",
            help=(
                "Number of 2D tiles processed simultaneously on GPU. "
                "Higher = faster but more VRAM. For 48GB GPUs try 64-128."
            ),
        )
        if batch_size != get_param(params, "seg_batch_size", 32):
            set_param("seg_batch_size", batch_size, save=True)

    with shared_cols[2]:
        roi_enable = st.checkbox("ROI Detection", value=get_param(params, "seg_roi_enable", True), key="seg_roi_enable")
        if roi_enable != get_param(params, "seg_roi_enable", True):
            set_param("seg_roi_enable", str(roi_enable).lower(), save=True)

        gpu_roi = st.checkbox("GPU ROI Detection", value=get_param(params, "seg_gpu_roi", True), key="seg_gpu_roi")
        if gpu_roi != get_param(params, "seg_gpu_roi", True):
            set_param("seg_gpu_roi", str(gpu_roi).lower(), save=True)

        enable_merged = st.checkbox(
            "Merged Nuclei Detection", value=get_param(params, "seg_enable_merged", False), key="seg_enable_merged"
        )
        if enable_merged != get_param(params, "seg_enable_merged", False):
            set_param("seg_enable_merged", str(enable_merged).lower(), save=True)


def render_roi_settings(params: dict):
    """Render ROI detection settings."""
    st.markdown("### ROI Detection Configuration")

    roi_cols = st.columns(4)

    with roi_cols[0]:
        timeout = st.number_input(
            "ROI Timeout (s)", value=int(get_param(params, "seg_roi_timeout", 15)), min_value=1, key="seg_roi_timeout"
        )
        if timeout != get_param(params, "seg_roi_timeout", 15):
            set_param("seg_roi_timeout", timeout, save=True)

        min_size = st.number_input(
            "ROI Min Size", value=int(get_param(params, "seg_roi_min_size", 5000)), min_value=1, key="seg_roi_min_size"
        )
        if min_size != get_param(params, "seg_roi_min_size", 5000):
            set_param("seg_roi_min_size", min_size, save=True)

        percentile_val = st.number_input(
            "ROI Percentile Value",
            value=float(get_param(params, "seg_roi_percentile_value", 95.0)),
            min_value=0.0,
            max_value=100.0,
            key="seg_roi_percentile_value",
        )
        if percentile_val != get_param(params, "seg_roi_percentile_value", 95.0):
            set_param("seg_roi_percentile_value", percentile_val, save=True)

    with roi_cols[1]:
        threshold_methods = ["robust", "otsu", "percentile", "manual"]
        threshold_method = st.selectbox(
            "ROI Threshold Method",
            options=threshold_methods,
            index=threshold_methods.index(get_param(params, "seg_roi_threshold_method", "robust")),
            key="seg_roi_threshold_method",
            help="'robust' recommended for sparse foreground",
        )
        if threshold_method != get_param(params, "seg_roi_threshold_method", "robust"):
            set_param("seg_roi_threshold_method", threshold_method, save=True)

        padding = st.text_input(
            "ROI Padding (z,y,x)", value=get_param(params, "seg_roi_padding", "5,8,8"), key="seg_roi_padding"
        )
        if padding != get_param(params, "seg_roi_padding", "5,8,8"):
            set_param("seg_roi_padding", padding, save=True)

    with roi_cols[2]:
        top_z_margin = st.number_input(
            "Top Z Include Margin",
            value=int(get_param(params, "seg_roi_top_z_include_margin", 2)),
            min_value=0,
            key="seg_roi_top_z_include_margin",
        )
        if top_z_margin != get_param(params, "seg_roi_top_z_include_margin", 2):
            set_param("seg_roi_top_z_include_margin", top_z_margin, save=True)

        save_viz = st.checkbox(
            "Save ROI Visualization",
            value=get_param(params, "seg_save_roi_visualization", True),
            key="seg_save_roi_visualization",
        )
        if save_viz != get_param(params, "seg_save_roi_visualization", True):
            set_param("seg_save_roi_visualization", str(save_viz).lower(), save=True)

        save_mask = st.checkbox(
            "Save ROI Binary Mask",
            value=get_param(params, "seg_save_roi_binary_mask", True),
            key="seg_save_roi_binary_mask",
        )
        if save_mask != get_param(params, "seg_save_roi_binary_mask", True):
            set_param("seg_save_roi_binary_mask", str(save_mask).lower(), save=True)

    with roi_cols[3]:
        viz_every_n = st.number_input(
            "ROI Viz Every N",
            value=int(get_param(params, "seg_roi_viz_every_n", 1)),
            min_value=1,
            key="seg_roi_viz_every_n",
        )
        if viz_every_n != get_param(params, "seg_roi_viz_every_n", 1):
            set_param("seg_roi_viz_every_n", viz_every_n, save=True)

        skip_slow = st.checkbox(
            "Skip ROI If Slow", value=get_param(params, "seg_skip_roi_if_slow", False), key="seg_skip_roi_if_slow"
        )
        if skip_slow != get_param(params, "seg_skip_roi_if_slow", False):
            set_param("seg_skip_roi_if_slow", str(skip_slow).lower(), save=True)

    # Multi-ROI Configuration
    with st.expander("Multi-ROI (Multi-Colony) Configuration"):
        st.markdown("**Multi-Colony Detection**")
        multi_cols = st.columns(4)

        with multi_cols[0]:
            multi_enable = st.checkbox(
                "Enable Multi-ROI", value=get_param(params, "seg_multi_roi_enable", True), key="seg_multi_roi_enable"
            )
            if multi_enable != get_param(params, "seg_multi_roi_enable", True):
                set_param("seg_multi_roi_enable", str(multi_enable).lower(), save=True)

        with multi_cols[1]:
            max_comp = st.number_input(
                "Max Components",
                value=int(get_param(params, "seg_multi_roi_max_components", 6)),
                min_value=1,
                key="seg_multi_roi_max_components",
            )
            if max_comp != get_param(params, "seg_multi_roi_max_components", 6):
                set_param("seg_multi_roi_max_components", max_comp, save=True)

        with multi_cols[2]:
            min_gap = st.number_input(
                "Min Gap Voxels",
                value=int(get_param(params, "seg_multi_roi_min_gap_vox", 0)),
                min_value=0,
                key="seg_multi_roi_min_gap_vox",
            )
            if min_gap != get_param(params, "seg_multi_roi_min_gap_vox", 0):
                set_param("seg_multi_roi_min_gap_vox", min_gap, save=True)

        with multi_cols[3]:
            open_radius = st.number_input(
                "Open Radius",
                value=int(get_param(params, "seg_multi_roi_open_radius", 1)),
                min_value=0,
                key="seg_multi_roi_open_radius",
            )
            if open_radius != get_param(params, "seg_multi_roi_open_radius", 1):
                set_param("seg_multi_roi_open_radius", open_radius, save=True)

    # ROI Temporal Smoothing
    with st.expander("ROI Temporal Smoothing"):
        temp_cols = st.columns(2)

        with temp_cols[0]:
            temporal_smooth = st.checkbox(
                "ROI Temporal Smoothing",
                value=get_param(params, "seg_roi_temporal_smoothing", True),
                key="seg_roi_temporal_smoothing",
            )
            if temporal_smooth != get_param(params, "seg_roi_temporal_smoothing", True):
                set_param("seg_roi_temporal_smoothing", str(temporal_smooth).lower(), save=True)

        with temp_cols[1]:
            smooth_window = st.number_input(
                "Smoothing Window",
                value=int(get_param(params, "seg_roi_smoothing_window", 5)),
                min_value=1,
                key="seg_roi_smoothing_window",
            )
            if smooth_window != get_param(params, "seg_roi_smoothing_window", 5):
                set_param("seg_roi_smoothing_window", smooth_window, save=True)


def render_preprocessing_settings(params: dict):
    """Render preprocessing/contrast stretch settings for segmentation."""

    # Get current segmentation methods to show relevant preprocessing
    run_nuclei = get_param(params, "seg_run_nuclei", True)
    run_cell = get_param(params, "seg_run_cyto", False)
    nuc_method = get_param(params, "seg_nuclei_method", "2d_stitched")
    cell_method = get_param(params, "seg_cell_method", "2d_stitched")

    st.info(
        "Preprocessing settings are organized by compartment. "
        "Each compartment uses settings based on its segmentation method."
    )

    # ==================== NUCLEI PREPROCESSING ====================
    if run_nuclei:
        method_label = "2D Stitched" if nuc_method == "2d_stitched" else "3D Flows"
        with st.expander(f"Nuclei Preprocessing ({method_label})", expanded=True):
            st.markdown(f"**Contrast stretch for nuclei segmentation using {method_label} method**")
            _render_compartment_preprocessing(params, "nuclei", nuc_method)

    # ==================== CELL PREPROCESSING ====================
    if run_cell:
        method_label = "2D Stitched" if cell_method == "2d_stitched" else "3D Flows"
        with st.expander(f"Cell Preprocessing ({method_label})", expanded=run_cell):
            st.markdown(f"**Contrast stretch for cell segmentation using {method_label} method**")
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

    stretch_method = st.radio(
        "Contrast Stretch Method",
        options=["Percentile Stretch", "Min/Max Stretch"],
        index=0 if get_param(params, f"{prefix}stretch_method", "Percentile Stretch") == "Percentile Stretch" else 1,
        key=f"{widget_prefix}stretch_method",
        horizontal=True,
    )
    if stretch_method != get_param(params, f"{prefix}stretch_method", "Percentile Stretch"):
        set_param(f"{prefix}stretch_method", stretch_method, save=True)

    # Enable preprocessing based on stretch method selection
    # (removed redundant "Enable Percentile Stretch" checkbox)
    enable_preprocess = stretch_method == "Percentile Stretch"
    set_param(f"{prefix}enable_percentile_stretch", str(enable_preprocess).lower(), save=False)

    cols = st.columns(3)

    with cols[0]:
        if stretch_method == "Percentile Stretch":
            pct_low = st.number_input(
                "Percentile Low",
                value=float(get_param(params, f"{prefix}percentile_low", 1.0)),
                min_value=0.0,
                max_value=100.0,
                key=f"{widget_prefix}percentile_low",
            )
            if pct_low != get_param(params, f"{prefix}percentile_low", 1.0):
                set_param(f"{prefix}percentile_low", pct_low, save=True)

            pct_high = st.number_input(
                "Percentile High",
                value=float(get_param(params, f"{prefix}percentile_high", 99.0)),
                min_value=0.0,
                max_value=100.0,
                key=f"{widget_prefix}percentile_high",
            )
            if pct_high != get_param(params, f"{prefix}percentile_high", 99.0):
                set_param(f"{prefix}percentile_high", pct_high, save=True)

            noise_floor = st.checkbox(
                "Auto Noise Floor",
                value=get_param(params, f"{prefix}noise_floor_enable", False),
                key=f"{widget_prefix}noise_floor_enable",
            )
            if noise_floor != get_param(params, f"{prefix}noise_floor_enable", False):
                set_param(f"{prefix}noise_floor_enable", str(noise_floor).lower(), save=True)
        else:
            minmax_auto = st.checkbox(
                "Use Automatic Min/Max",
                value=get_param(params, f"{prefix}minmax_auto", True),
                key=f"{widget_prefix}minmax_auto",
            )
            if minmax_auto != get_param(params, f"{prefix}minmax_auto", True):
                set_param(f"{prefix}minmax_auto", str(minmax_auto).lower(), save=True)

            if not minmax_auto:
                minval = st.number_input(
                    "Fixed Min",
                    value=int(get_param(params, f"{prefix}minmax_min", 0)),
                    key=f"{widget_prefix}minmax_min",
                )
                if minval != get_param(params, f"{prefix}minmax_min", 0):
                    set_param(f"{prefix}minmax_min", minval, save=True)

                maxval = st.number_input(
                    "Fixed Max",
                    value=int(get_param(params, f"{prefix}minmax_max", 65535)),
                    key=f"{widget_prefix}minmax_max",
                )
                if maxval != get_param(params, f"{prefix}minmax_max", 65535):
                    set_param(f"{prefix}minmax_max", maxval, save=True)

    with cols[1]:
        norm3d = st.checkbox("Norm 3D", value=get_param(params, f"{prefix}norm3d", True), key=f"{widget_prefix}norm3d")
        if norm3d != get_param(params, f"{prefix}norm3d", True):
            set_param(f"{prefix}norm3d", str(norm3d).lower(), save=True)

        invert = st.checkbox("Invert", value=get_param(params, f"{prefix}invert", False), key=f"{widget_prefix}invert")
        if invert != get_param(params, f"{prefix}invert", False):
            set_param(f"{prefix}invert", str(invert).lower(), save=True)

        smooth = st.number_input(
            "Smooth Radius",
            value=int(get_param(params, f"{prefix}smooth_radius", 0)),
            min_value=0,
            key=f"{widget_prefix}smooth_radius",
        )
        if smooth != get_param(params, f"{prefix}smooth_radius", 0):
            set_param(f"{prefix}smooth_radius", smooth, save=True)

    with cols[2]:
        sharpen = st.number_input(
            "Sharpen Radius",
            value=int(get_param(params, f"{prefix}sharpen_radius", 0)),
            min_value=0,
            key=f"{widget_prefix}sharpen_radius",
        )
        if sharpen != get_param(params, f"{prefix}sharpen_radius", 0):
            set_param(f"{prefix}sharpen_radius", sharpen, save=True)

        tile_block = st.number_input(
            "Tile Norm Blocksize",
            value=int(get_param(params, f"{prefix}tile_norm_blocksize", 0)),
            min_value=0,
            key=f"{widget_prefix}tile_norm_blocksize",
        )
        if tile_block != get_param(params, f"{prefix}tile_norm_blocksize", 0):
            set_param(f"{prefix}tile_norm_blocksize", tile_block, save=True)

        tile_smooth = st.number_input(
            "Tile Norm Smooth 3D",
            value=int(get_param(params, f"{prefix}tile_norm_smooth3d", 0)),
            min_value=0,
            key=f"{widget_prefix}tile_norm_smooth3d",
        )
        if tile_smooth != get_param(params, f"{prefix}tile_norm_smooth3d", 0):
            set_param(f"{prefix}tile_norm_smooth3d", tile_smooth, save=True)


def render_merged_settings(params: dict):
    """Render merged nuclei detection settings."""

    st.markdown("### Merged Nuclei Detection")
    st.caption("Detection and Re-segmentation of Merged Nuclei")

    merge_cols = st.columns(3)

    with merge_cols[0]:
        vol_thresh = st.number_input(
            "Volume Threshold",
            value=float(get_param(params, "seg_merged_volume_threshold", 2.0)),
            min_value=0.1,
            key="seg_merged_volume_threshold",
        )
        if vol_thresh != get_param(params, "seg_merged_volume_threshold", 2.0):
            set_param("seg_merged_volume_threshold", vol_thresh, save=True)

        z_peak = st.number_input(
            "Z Peak Threshold",
            value=int(get_param(params, "seg_merged_z_peak_threshold", 2)),
            min_value=1,
            key="seg_merged_z_peak_threshold",
        )
        if z_peak != get_param(params, "seg_merged_z_peak_threshold", 2):
            set_param("seg_merged_z_peak_threshold", z_peak, save=True)

        score_thresh = st.number_input(
            "Score Threshold",
            value=float(get_param(params, "seg_merged_score_threshold", 0.4)),
            min_value=0.0,
            max_value=1.0,
            key="seg_merged_score_threshold",
        )
        if score_thresh != get_param(params, "seg_merged_score_threshold", 0.4):
            set_param("seg_merged_score_threshold", score_thresh, save=True)

        smooth_sigma = st.number_input(
            "Smoothing Sigma",
            value=float(get_param(params, "seg_merged_smoothing_sigma", 1.0)),
            min_value=0.0,
            key="seg_merged_smoothing_sigma",
        )
        if smooth_sigma != get_param(params, "seg_merged_smoothing_sigma", 1.0):
            set_param("seg_merged_smoothing_sigma", smooth_sigma, save=True)

    with merge_cols[1]:
        peak_height = st.number_input(
            "Peak Height Ratio",
            value=float(get_param(params, "seg_merged_peak_height_ratio", 0.15)),
            min_value=0.0,
            max_value=1.0,
            key="seg_merged_peak_height_ratio",
        )
        if peak_height != get_param(params, "seg_merged_peak_height_ratio", 0.15):
            set_param("seg_merged_peak_height_ratio", peak_height, save=True)

        peak_prom = st.number_input(
            "Peak Prominence Ratio",
            value=float(get_param(params, "seg_merged_peak_prominence_ratio", 0.1)),
            min_value=0.0,
            max_value=1.0,
            key="seg_merged_peak_prominence_ratio",
        )
        if peak_prom != get_param(params, "seg_merged_peak_prominence_ratio", 0.1):
            set_param("seg_merged_peak_prominence_ratio", peak_prom, save=True)

        peak_dist = st.number_input(
            "Peak Distance",
            value=int(get_param(params, "seg_merged_peak_distance", 4)),
            min_value=1,
            key="seg_merged_peak_distance",
        )
        if peak_dist != get_param(params, "seg_merged_peak_distance", 4):
            set_param("seg_merged_peak_distance", peak_dist, save=True)

        merged_padding = st.text_input(
            "Merged Padding (z,y,x)", value=get_param(params, "seg_merged_padding", "1,1,1"), key="seg_merged_padding"
        )
        if merged_padding != get_param(params, "seg_merged_padding", "1,1,1"):
            set_param("seg_merged_padding", merged_padding, save=True)

    with merge_cols[2]:
        min_overlap = st.number_input(
            "Min Overlap Ratio",
            value=float(get_param(params, "seg_merged_min_overlap_ratio", 0.5)),
            min_value=0.0,
            max_value=1.0,
            key="seg_merged_min_overlap_ratio",
        )
        if min_overlap != get_param(params, "seg_merged_min_overlap_ratio", 0.5):
            set_param("seg_merged_min_overlap_ratio", min_overlap, save=True)

        save_analysis = st.checkbox(
            "Save Merged Analysis",
            value=get_param(params, "seg_save_merged_analysis", True),
            key="seg_save_merged_analysis",
        )
        if save_analysis != get_param(params, "seg_save_merged_analysis", True):
            set_param("seg_save_merged_analysis", str(save_analysis).lower(), save=True)

        save_crops = st.checkbox(
            "Save Merged Crops", value=get_param(params, "seg_save_merged_crops", True), key="seg_save_merged_crops"
        )
        if save_crops != get_param(params, "seg_save_merged_crops", True):
            set_param("seg_save_merged_crops", str(save_crops).lower(), save=True)

        reseg_batch = st.number_input(
            "Reseg Batch Size",
            value=int(get_param(params, "seg_reseg_batch_size", 16)),
            min_value=1,
            key="seg_reseg_batch_size",
        )
        if reseg_batch != get_param(params, "seg_reseg_batch_size", 16):
            set_param("seg_reseg_batch_size", reseg_batch, save=True)

    # Crop Preprocessing
    with st.expander("Merged Nuclei Crop Preprocessing"):
        crop_cols = st.columns(3)

        with crop_cols[0]:
            st.checkbox(
                "Enable Crop Preprocessing",
                value=get_param(params, "seg_enable_crop_preprocessing", True),
                key="seg_enable_crop_preprocessing",
            )
            st.checkbox("Crop Normalize", value=get_param(params, "seg_crop_normalize", True), key="seg_crop_normalize")
            st.checkbox("Crop Norm 3D", value=get_param(params, "seg_crop_norm3d", True), key="seg_crop_norm3d")

        with crop_cols[1]:
            st.checkbox("Crop Invert", value=get_param(params, "seg_crop_invert", False), key="seg_crop_invert")
            st.number_input(
                "Crop Percentile Low",
                value=float(get_param(params, "seg_crop_percentile_low", 1.0)),
                min_value=0.0,
                max_value=100.0,
                key="seg_crop_percentile_low",
            )
            st.number_input(
                "Crop Percentile High",
                value=float(get_param(params, "seg_crop_percentile_high", 90.0)),
                min_value=0.0,
                max_value=100.0,
                key="seg_crop_percentile_high",
            )

        with crop_cols[2]:
            st.number_input(
                "Crop Sharpen Radius",
                value=int(get_param(params, "seg_crop_sharpen_radius", 0)),
                min_value=0,
                key="seg_crop_sharpen_radius",
            )
            st.number_input(
                "Crop Smooth Radius",
                value=int(get_param(params, "seg_crop_smooth_radius", 0)),
                min_value=0,
                key="seg_crop_smooth_radius",
            )
            st.number_input(
                "Crop Tile Norm Blocksize",
                value=int(get_param(params, "seg_crop_tile_norm_blocksize", 0)),
                min_value=0,
                key="seg_crop_tile_norm_blocksize",
            )


def render_filtering_settings(params: dict):
    """Render object filtering settings."""
    st.markdown("### Post-Segmentation Object Filtering")

    filter_cols = st.columns(4)

    with filter_cols[0]:
        min_z = st.number_input(
            "Min Z Slices", value=int(get_param(params, "seg_min_z_slices", 4)), min_value=1, key="seg_min_z_slices"
        )
        if min_z != get_param(params, "seg_min_z_slices", 4):
            set_param("seg_min_z_slices", min_z, save=True)

    with filter_cols[1]:
        min_vol = st.number_input(
            "Min Object Volume",
            value=int(get_param(params, "seg_min_object_volume", 5000)),
            min_value=1,
            key="seg_min_object_volume",
        )
        if min_vol != get_param(params, "seg_min_object_volume", 5000):
            set_param("seg_min_object_volume", min_vol, save=True)

    with filter_cols[2]:
        gpu_filter = st.checkbox(
            "Use GPU Filtering", value=get_param(params, "seg_use_gpu_filtering", True), key="seg_use_gpu_filtering"
        )
        if gpu_filter != get_param(params, "seg_use_gpu_filtering", True):
            set_param("seg_use_gpu_filtering", str(gpu_filter).lower(), save=True)


def render_performance_settings(params: dict):
    """Render performance and I/O settings."""
    st.markdown("### Performance and I/O Settings")

    # GPU setting for Cellpose model (main GPU toggle)
    use_gpu = st.checkbox(
        "Use GPU for Segmentation",
        value=get_param(params, "seg_use_gpu", True),
        key="seg_use_gpu",
        help="Enable GPU acceleration for Cellpose model. Requires CUDA-compatible GPU.",
    )
    if use_gpu != get_param(params, "seg_use_gpu", True):
        set_param("seg_use_gpu", str(use_gpu).lower(), save=True)

    if use_gpu:
        from bfs2.utils.gpu_scheduler import detect_gpus

        gpus = detect_gpus()
        if gpus:
            gpu_labels = [f"GPU {gid}: {name} ({mem // (1024**3)} GB)" for gid, name, mem in gpus]
            gpu_id_by_label = {label: gid for label, (gid, _, _) in zip(gpu_labels, gpus)}

            # Restore saved selection
            saved_ids_str = str(get_param(params, "seg_gpu_devices", get_param(params, "seg_gpu_device", "0")))
            saved_ids = {int(x.strip()) for x in saved_ids_str.split(",") if x.strip().isdigit()}
            default_labels = [lbl for lbl, gid in gpu_id_by_label.items() if gid in saved_ids]
            if not default_labels:
                default_labels = [gpu_labels[0]]

            selected = st.multiselect(
                "GPU Devices",
                options=gpu_labels,
                default=default_labels,
                key="seg_gpu_devices_select",
                help="Select one or more GPUs for segmentation",
            )
            selected_ids = sorted(gpu_id_by_label[lbl] for lbl in selected) if selected else [gpus[0][0]]
            gpu_devices_str = ",".join(str(i) for i in selected_ids)
            if gpu_devices_str != saved_ids_str:
                set_param("seg_gpu_devices", gpu_devices_str, save=True)

            primary_device = selected_ids[0]
            if primary_device != int(get_param(params, "seg_gpu_device", 0)):
                set_param("seg_gpu_device", primary_device, save=True)
        else:
            st.info("No GPU detected. Segmentation will use CPU.")

        gpu_slots = st.number_input(
            "GPU Slots Per Device",
            min_value=1,
            max_value=16,
            value=int(get_param(params, "seg_gpu_slots_per_device", 1)),
            key="seg_gpu_slots_per_device",
            help="Max in-flight segmentation jobs per GPU.",
        )
        if gpu_slots != int(get_param(params, "seg_gpu_slots_per_device", 1)):
            set_param("seg_gpu_slots_per_device", gpu_slots, save=True)

        gpu_auto_tune = st.checkbox(
            "Auto-Tune GPU Slots",
            value=get_param(params, "seg_gpu_auto_tune", True),
            key="seg_gpu_auto_tune",
            help="Automatically cap slots per GPU based on available VRAM.",
        )
        if gpu_auto_tune != get_param(params, "seg_gpu_auto_tune", True):
            set_param("seg_gpu_auto_tune", str(gpu_auto_tune).lower(), save=True)

        use_bfloat16 = st.checkbox(
            "Use BFloat16 Model Weights",
            value=get_param(params, "seg_use_bfloat16", True),
            key="seg_use_bfloat16",
            help=(
                "Use bfloat16 precision for Cellpose model weights. "
                "Default ON — matches Cellpose 4 default (~5x higher TFLOPS than fp32 on Blackwell). "
                "Also reduces VRAM usage by ~50%."
            ),
        )
        if use_bfloat16 != get_param(params, "seg_use_bfloat16", True):
            set_param("seg_use_bfloat16", str(use_bfloat16).lower(), save=True)

        use_tensorrt = st.checkbox(
            "Use TensorRT Optimization",
            value=get_param(params, "seg_use_tensorrt", False),
            key="seg_use_tensorrt",
            help=(
                "Build a TensorRT engine for ~1.7-2.2x faster Cellpose inference. "
                "First run exports ONNX and builds engine (~2 min), "
                "cached as .plan file for instant loading on subsequent runs. "
                "Requires: pip install tensorrt"
            ),
        )
        if use_tensorrt != get_param(params, "seg_use_tensorrt", False):
            set_param("seg_use_tensorrt", str(use_tensorrt).lower(), save=True)

        compile_model = st.checkbox(
            "Compile Model (torch.compile)",
            value=get_param(params, "seg_compile_model", False),
            key="seg_compile_model",
            help=(
                "Use torch.compile with max-autotune for ~1.5x faster inference. "
                "No extra dependencies required. Compilation occurs on first inference. "
                "Ignored if TensorRT is enabled (TensorRT takes priority)."
            ),
        )
        if compile_model != get_param(params, "seg_compile_model", False):
            set_param("seg_compile_model", str(compile_model).lower(), save=True)

        generate_perf_report = st.checkbox(
            "Generate Performance Report",
            value=get_param(params, "seg_generate_performance_report", False),
            key="seg_generate_performance_report",
            help=(
                "Save per-step timing CSV after segmentation completes. "
                "Use to compare runtimes across models, TRT vs PyTorch, "
                "and different tuning settings."
            ),
        )
        if generate_perf_report != get_param(params, "seg_generate_performance_report", False):
            set_param("seg_generate_performance_report", str(generate_perf_report).lower(), save=True)

    perf_cols = st.columns(3)

    with perf_cols[0]:
        resize_methods = ["nearest", "bilinear", "bicubic"]
        resize = st.selectbox(
            "Resize Method",
            options=resize_methods,
            index=resize_methods.index(get_param(params, "seg_resize_method", "nearest")),
            key="seg_resize_method",
        )
        if resize != get_param(params, "seg_resize_method", "nearest"):
            set_param("seg_resize_method", resize, save=True)

        save_slices = st.checkbox(
            "Save Individual Slices",
            value=get_param(params, "seg_save_individual_slices", False),
            key="seg_save_individual_slices",
        )
        if save_slices != get_param(params, "seg_save_individual_slices", False):
            set_param("seg_save_individual_slices", str(save_slices).lower(), save=True)

    with perf_cols[1]:
        save_3d = st.checkbox(
            "Save 3D Masks", value=get_param(params, "seg_save_3d_masks", True), key="seg_save_3d_masks"
        )
        if save_3d != get_param(params, "seg_save_3d_masks", True):
            set_param("seg_save_3d_masks", str(save_3d).lower(), save=True)

        async_write = st.checkbox(
            "Async Write", value=get_param(params, "seg_write_async", True), key="seg_write_async"
        )
        if async_write != get_param(params, "seg_write_async", True):
            set_param("seg_write_async", str(async_write).lower(), save=True)

    with perf_cols[2]:
        io_workers = st.number_input(
            "I/O Max Workers",
            value=int(get_param(params, "seg_io_max_workers", 2)),
            min_value=1,
            key="seg_io_max_workers",
        )
        if io_workers != get_param(params, "seg_io_max_workers", 2):
            set_param("seg_io_max_workers", io_workers, save=True)

    # Debug Configuration
    with st.expander("Debug Configuration"):
        verbose = st.checkbox(
            "Verbose Logging", value=get_param(params, "seg_verbose_logging", True), key="seg_verbose_logging"
        )
        if verbose != get_param(params, "seg_verbose_logging", True):
            set_param("seg_verbose_logging", str(verbose).lower(), save=True)

        st.markdown("**Debug Output**")

        save_preproc_crops = st.checkbox(
            "Save Preprocessed Crops",
            value=get_param(params, "seg_save_preprocess_crops", False),
            key="seg_save_preprocess_crops",
            help="Save preprocessed image crops for debugging",
        )
        if save_preproc_crops != get_param(params, "seg_save_preprocess_crops", False):
            set_param("seg_save_preprocess_crops", str(save_preproc_crops).lower(), save=True)

        save_seg_crops = st.checkbox(
            "Save Preprocessed Segmentation Crops",
            value=get_param(params, "seg_save_preprocess_seg_crops", False),
            key="seg_save_preprocess_seg_crops",
            help="Save segmentation masks at preprocessed crop resolution",
        )
        if save_seg_crops != get_param(params, "seg_save_preprocess_seg_crops", False):
            set_param("seg_save_preprocess_seg_crops", str(save_seg_crops).lower(), save=True)


def run_segmentation_action(params: dict):
    """Run segmentation with current parameters."""
    from bfs2.api import run_segmentation
    from bfs2.types import SegmentationRequest

    from ..params import batch_update_params
    from ..widget_collectors import collect_segment_widgets

    # Step 1: Collect all widget values from session_state and save to CSV atomically
    # This ensures all current widget values are persisted before building the Request
    widget_values = collect_segment_widgets()
    batch_update_params(widget_values, save=True)

    # Step 2: Reload params from CSV to get the freshly saved values
    params = reload_params_from_csv()

    get_param(params, "raw", "")
    project_root = Path(get_state("project_root", "project"))
    # Preprocessing outputs are in the preprocessed subfolder (e.g., preprocessed/FixedOffsetCorrected/)
    preprocessed_dir = project_root / "preprocessed"

    # Get separate input sources for nuclei and cell segmentation
    run_cyto = get_param(params, "seg_run_cyto", False)
    nuclei_input_source = st.session_state.get(
        "seg_nuclei_input_source",
        get_param(params, "seg_nuclei_input_source", get_param(params, "seg_input_source", "Raw Denoised")),
    )
    cell_input_source = st.session_state.get(
        "seg_cell_input_source", get_param(params, "seg_cell_input_source", "Fixed Offset Corrected")
    )

    # Auto-detect crop based on crop_enabled from Load Data
    crop_enabled_val = get_param(params, "crop_enabled", "false")
    crop_enabled = str(crop_enabled_val).lower() == "true"

    # Check seg_use_cropped - handle both boolean and string values
    seg_use_cropped_val = st.session_state.get("seg_use_cropped", get_param(params, "seg_use_cropped", False))
    if isinstance(seg_use_cropped_val, str):
        seg_use_cropped = seg_use_cropped_val.lower() == "true"
    else:
        seg_use_cropped = bool(seg_use_cropped_val)

    use_cropped = seg_use_cropped or crop_enabled

    st.caption(f"DEBUG: crop_enabled={crop_enabled}, seg_use_cropped={seg_use_cropped}, use_cropped={use_cropped}")

    # Map source names to folder patterns
    folder_map = {
        "Raw (no preprocessing)": "Raw",
        "Raw Denoised": "Raw_Denoised",
        "Fixed Offset Corrected": "FixedOffsetCorrected",
        "Fixed Offset Corrected Denoised": "FixedOffsetCorrected_Denoised",
        "Fixed Offset + Attenuation Corrected": "FixedOffsetCorrected_AttenuationCorrected",
        "Fixed Offset + Attenuation + Denoised": "FixedOffsetCorrected_AttenuationCorrected_Denoised",
        "Black Ref Subtracted": "BROffsetCorrected",
        "Black Ref Subtracted Denoised": "BROffsetCorrected_Denoised",
        "Black Ref + Attenuation Corrected": "BROffsetCorrected_AttenuationCorrected",
        "Black Ref + Attenuation + Denoised": "BROffsetCorrected_AttenuationCorrected_Denoised",
    }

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
        files = []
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

    if input_path is None:
        st.error("No input images found for segmentation")
        st.warning(f"Looking for folder: {folder_name} (or {folder_name}_Crop)")
        st.info(f"Searched in: {preprocessed_dir}")
        st.info(f"Tried paths: {tried_paths}")
        if preprocessed_dir.exists():
            available = [d.name for d in preprocessed_dir.iterdir() if d.is_dir()]
            if available:
                st.info(f"Available folders: {', '.join(available)}")

                # Suggest matching input source based on available folders
                reverse_map = {v: k for k, v in folder_map.items()}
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
            return
        st.success(f"Found {len(image_files)} image(s) in: {input_path.name}")

    # Determine channel from Load Data settings
    # Get nuclei channel index from params - REQUIRED, set in Load Data step
    nuclei_idx_raw = get_param(params, "nuclei_channel_index", None)
    if nuclei_idx_raw is None or nuclei_idx_raw == "":
        st.error("Nuclei channel index not set. Please run Load Data step first to configure channels.")
        return
    nuclei_idx = int(nuclei_idx_raw)
    channel = get_param(params, f"ch{nuclei_idx}_name", f"C{nuclei_idx}")

    # Get cyto channel index if running cyto segmentation
    run_cyto = get_param(params, "seg_run_cyto", False)
    cyto_idx = None
    if run_cyto:
        cyto_idx_raw = get_param(params, "cyto_channel_index", None)
        if cyto_idx_raw is None or cyto_idx_raw == "":
            st.error("Cytoplasm channel index not set. Please run Load Data step first to configure channels.")
            return
        cyto_idx = int(cyto_idx_raw)

    # Get compartment-specific segmentation methods
    nuclei_method = get_param(params, "seg_nuclei_method", "2d_stitched")
    cell_method = get_param(params, "seg_cell_method", "2d_stitched")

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

    # Parse timepoint range from parameters
    from bfs2.preprocessing.denoise import parse_timepoint_range
    from bfs2.segmentation.orchestrator import extract_timepoint_from_filename

    tp_range_str = get_param(params, "tp_range", "")
    tp_range = parse_timepoint_range(tp_range_str)
    tp_start, tp_end = tp_range if tp_range else (None, None)

    if tp_range:
        st.info(f"Timepoint range: {tp_start} to {tp_end}")

    # Channel pattern for filtering files
    nuclei_channel_pattern = f"_C{nuclei_idx}_"
    cyto_channel_pattern = f"_C{cyto_idx}_" if cyto_idx is not None else None

    # Determine paths to process - either scene folders or the main input path
    paths_to_process = scene_folders if scene_folders else [input_path]

    # Filter scene folders based on dataset_paths selection (if available)
    if scene_folders:
        dataset_df = get_state("dataset_paths")
        if dataset_df is not None and "scene" in dataset_df.columns and "selected" in dataset_df.columns:
            # Get selected scene indices
            selected_rows = dataset_df[dataset_df["selected"]]
            if len(selected_rows) > 0 and "scene" in selected_rows.columns:
                selected_scene_indices = set()
                for _, row in selected_rows.iterrows():
                    scene_val = row.get("scene")
                    if scene_val is not None and not (isinstance(scene_val, float) and pd.isna(scene_val)):
                        try:
                            selected_scene_indices.add(int(scene_val))
                        except (ValueError, TypeError):
                            pass

                if selected_scene_indices:
                    # Filter scene_folders to only include selected scenes
                    # Scene folders have format: filename_S0, filename_S1, etc.
                    filtered_scenes = []
                    for sf in scene_folders:
                        match = re.search(r"_[Ss](\d+)$", sf.name)
                        if match:
                            scene_num = int(match.group(1))
                            if scene_num in selected_scene_indices:
                                filtered_scenes.append(sf)
                        else:
                            # If no scene pattern found, include it
                            filtered_scenes.append(sf)

                    if filtered_scenes and len(filtered_scenes) < len(scene_folders):
                        st.info(
                            f"Filtering to {len(filtered_scenes)} selected scene(s) out of {len(scene_folders)} total"
                        )
                        paths_to_process = filtered_scenes
                    elif not filtered_scenes:
                        st.warning("No scene folders match the selected scenes in the file list")

    total_objects = 0
    failed_scenes = []
    processed_files = 0

    # --- Pre-load GPU scheduler and model cache ONCE for all scenes ---
    batch_workers = int(get_param(params, "seg_batch_workers", 1))

    from bfs2.utils.gpu_scheduler import (
        GPUDeviceScheduler,
        autotune_gpu_slots_per_device,
        resolve_gpu_devices,
    )

    use_gpu = bool(get_param(params, "seg_use_gpu", True))
    gpu_devices_resolved = resolve_gpu_devices(
        get_param(params, "seg_gpu_devices", get_param(params, "seg_gpu_device", "0")),
        fallback=0,
        use_gpu=use_gpu,
    )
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

    from bfs2.utils.stop_flag import is_stop_requested

    shared_scheduler = GPUDeviceScheduler(
        devices=gpu_devices_resolved,
        slots_per_device=slots_per_device,
        use_gpu=use_gpu,
        label="ui_segmentation",
        stop_check=lambda: is_stop_requested(project_root),
    )

    # Always pre-load models so they're reused across all scenes
    from bfs2.segmentation.orchestrator import preload_segmentation_models

    model_cache = None
    try:
        nuclei_pool, cyto_pool = preload_segmentation_models(
            params=params,
            devices=gpu_devices_resolved,
            use_gpu=use_gpu,
            slots_per_device=slots_per_device,
        )
        model_cache = (nuclei_pool, cyto_pool)
        import logging as _logging

        _log = _logging.getLogger(__name__)
        _log.info(
            f"Model cache ready: nuclei_pool keys={list(nuclei_pool.keys())}, "
            f"cyto_pool keys={list(cyto_pool.keys())}"
        )
    except Exception as pool_err:
        import logging

        logging.getLogger(__name__).warning(f"Model pool pre-load failed, will load per-call: {pool_err}")
        import traceback

        logging.getLogger(__name__).warning(traceback.format_exc())

    progress_bar = st.progress(0, text="Starting segmentation...")

    # Compute preprocessing parameter prefixes once (constant across scenes)
    nuc_method_suffix = "stitch" if nuclei_method == "2d_stitched" else "flow"
    nuc_preproc_prefix = f"seg_{nuc_method_suffix}_"
    cell_method_suffix = "stitch" if cell_method == "2d_stitched" else "flow"
    cell_preproc_prefix = f"seg_cell_{cell_method_suffix}_"

    def _process_single_file(
        file_idx: int,
        nuclei_input_file: Path,
        cyto_input_file: Path | None,
        proc_path: Path,
        scene_output_dir: Path,
    ):
        """Process a single timepoint file. Returns (file_idx, filename, success, num_objects, error_message)."""
        try:
            request = SegmentationRequest(
                input_path=proc_path,
                channel=channel,
                output_dir=scene_output_dir,
                # Pass explicit file paths to bypass auto-selection
                nuclei_input_override=nuclei_input_file,
                cyto_input_override=cyto_input_file,
                # Segmentation targets
                run_nuclei=get_param(params, "seg_run_nuclei", True),
                run_cyto=run_cyto,
                model_nuc=get_param(params, "seg_model_nuc", ""),
                model_cyto=get_param(params, "seg_model_cyto", ""),
                # Nuclei Cellpose parameters
                nuclei_method=nuclei_method,
                nuclei_flow_threshold=get_param(params, "seg_nuclei_flow_threshold", 0.4),
                nuclei_cellprob_threshold=get_param(params, "seg_nuclei_cellprob_threshold", 0.0),
                nuclei_flow3d_smooth_z=get_param(params, "seg_nuclei_flow3d_smooth_z", 3.0),
                nuclei_flow3d_smooth_xy=get_param(params, "seg_nuclei_flow3d_smooth_xy", 0.0),
                nuclei_min_size=get_param(params, "seg_nuclei_min_size", 1000),
                nuclei_stitch_threshold=get_param(params, "seg_nuclei_stitch_threshold", 0.5),
                # Cell Cellpose parameters
                cell_method=cell_method,
                cell_flow_threshold=get_param(params, "seg_cell_flow_threshold", 0.4),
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
                gpu_device=_primary_gpu(
                    get_param(params, "seg_gpu_devices", get_param(params, "seg_gpu_device", 0))
                ),
                gpu_devices=_parse_gpu_ids(
                    get_param(params, "seg_gpu_devices", get_param(params, "seg_gpu_device", "0"))
                ),
                gpu_slots_per_device=int(get_param(params, "seg_gpu_slots_per_device", 1)),
                gpu_auto_tune=get_param(params, "seg_gpu_auto_tune", True),
                batch_size=get_param(params, "seg_batch_size", 32),
                downsample=get_param(params, "seg_downsample", 2),
                # ROI Detection
                roi_enable=get_param(params, "seg_roi_enable", True),
                roi_timeout=get_param(params, "seg_roi_timeout", 15),
                roi_threshold_method=get_param(params, "seg_roi_threshold_method", "robust"),
                roi_padding=get_param(params, "seg_roi_padding", "1,10,10"),
                # Multi-ROI
                multi_roi=get_param(params, "seg_multi_roi_enable", True),
                max_rois=get_param(params, "seg_multi_roi_max_components", 6),
                # Object filtering
                obj_filtering=get_param(params, "seg_obj_filtering", True),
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
                use_tensorrt=get_param(params, "seg_use_tensorrt", False),
                compile_model=get_param(params, "seg_compile_model", False),
                generate_performance_report=get_param(params, "seg_generate_performance_report", False),
            )

            result = run_segmentation(request, gpu_scheduler=shared_scheduler, model_cache=model_cache)

            if result.success:
                return (file_idx, nuclei_input_file.name, True, result.num_objects, None)
            else:
                return (file_idx, nuclei_input_file.name, False, 0, result.error_message)

        except Exception as e:
            return (file_idx, nuclei_input_file.name, False, 0, str(e))

    # --- Phase 1: Discover all work items across all scenes (fast, sequential) ---
    all_work_items = []  # (scene_name, file_idx, nuclei_file, cyto_file, proc_path, scene_output_dir)

    for proc_path in paths_to_process:
        scene_name = proc_path.name if scene_folders else "main"

        # Find the actual TIFF file(s) in this folder
        tiff_files = find_image_files(proc_path)
        if not tiff_files:
            failed_scenes.append((scene_name, "No TIFF files found in folder"))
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

        channel_files = nuclei_files  # For backwards compatibility with rest of code

        # Filter by timepoint range if specified
        if tp_start is not None or tp_end is not None:
            filtered_files = []
            for f in channel_files:
                tp = extract_timepoint_from_filename(f.name)
                if tp is None:
                    # Include files without timepoint pattern
                    filtered_files.append(f)
                    continue
                if tp_start is not None and tp < tp_start:
                    continue
                if tp_end is not None and tp > tp_end:
                    continue
                filtered_files.append(f)
            channel_files = filtered_files

        if not channel_files:
            failed_scenes.append((scene_name, "No files after timepoint filtering"))
            st.warning(f"  {scene_name}: No files match timepoint range {tp_start}-{tp_end}")
            continue

        # Sort files for consistent ordering
        channel_files = sorted(channel_files)
        st.caption(f"  {scene_name}: Processing {len(channel_files)} file(s)")

        # Determine scene-specific output directory (matches preprocessed structure)
        if scene_folders:
            scene_output_dir = seg_output_dir / scene_name
        else:
            scene_output_dir = seg_output_dir

        # Per-scene skip if output already exists
        if skip_existing and scene_output_dir.exists() and any(scene_output_dir.glob("*.tif*")):
            st.caption(f"  {scene_name}: Output exists, skipping")
            continue

        scene_output_dir.mkdir(parents=True, exist_ok=True)

        # Build file pairs and add to flattened work item list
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
            all_work_items.append(
                (scene_name, file_idx, nuclei_input_file, cyto_input_file, proc_path, scene_output_dir)
            )

    # --- Phase 2: Process all work items (parallel across scenes + GPUs) ---
    # Use 3× GPU count as workers: while one worker runs Cellpose on a GPU,
    # two more can do CPU preprocessing / postprocessing in parallel.
    # The model pool inside run_segmentation() serializes actual GPU access.
    n_gpus = len(gpu_devices_resolved) if use_gpu else 1
    n_workers = max(batch_workers, 3 * n_gpus) if len(all_work_items) > 1 else 1

    # Track batch-level timing
    _perf_enabled = str(get_param(params, "seg_generate_performance_report", False)).lower() == "true"
    if _perf_enabled:
        import time as _time
        from datetime import datetime as _dt

        _batch_start_perf = _time.perf_counter()
        _batch_start_time = _dt.now().isoformat()

    if n_workers > 1 and len(all_work_items) > 1:
        st.info(
            f"Processing {len(all_work_items)} file(s) across {len(paths_to_process)} scene(s) "
            f"with {n_workers} parallel workers on {n_gpus} GPU(s)..."
        )

        completed_count = 0
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {
                executor.submit(
                    _process_single_file, file_idx, nuc_file, cyto_file, pp, sod
                ): (sn, nuc_file)
                for sn, file_idx, nuc_file, cyto_file, pp, sod in all_work_items
            }

            for future in as_completed(futures):
                sn, nuc_file = futures[future]
                file_idx_out, filename, success, num_objects, error_msg = future.result()
                completed_count += 1

                progress_bar.progress(
                    completed_count / len(all_work_items),
                    text=f"Processed {completed_count}/{len(all_work_items)}: {sn}/{filename}",
                )

                if success:
                    processed_files += 1
                    total_objects += num_objects
                    st.caption(f"    {sn}/{filename}: {num_objects} objects")
                else:
                    failed_scenes.append((f"{sn}/{filename}", error_msg))
                    st.warning(f"    {sn}/{filename}: Failed - {error_msg}")
    else:
        # Sequential processing
        for i, (sn, file_idx, nuc_file, cyto_file, pp, sod) in enumerate(all_work_items):
            progress_bar.progress(
                i / max(len(all_work_items), 1),
                text=f"Processing {sn}: file {file_idx + 1}",
            )

            with st.spinner(f"Segmenting {nuc_file.name}..."):
                _, filename, success, num_objects, error_msg = _process_single_file(
                    file_idx, nuc_file, cyto_file, pp, sod
                )

                if success:
                    processed_files += 1
                    total_objects += num_objects
                    st.caption(f"    {sn}/{filename}: {num_objects} objects")
                else:
                    failed_scenes.append((f"{sn}/{filename}", error_msg))
                    st.warning(f"    {sn}/{filename}: Failed - {error_msg}")
                    if get_param(params, "seg_debug_mode", False):
                        st.caption(f"      Error: {error_msg}")

    progress_bar.progress(1.0, text="Segmentation complete")

    # Summary
    if failed_scenes:
        st.warning(f"Segmentation completed with {len(failed_scenes)} failed scene(s)")
        for scene_name, error in failed_scenes:
            st.caption(f"  Failed: {scene_name} - {error}")
    else:
        st.success(
            f"Segmentation complete! Found {total_objects} total objects across {len(paths_to_process)} scene(s)"
        )

    # Save aggregate performance report after ALL scenes complete
    if str(get_param(params, "seg_generate_performance_report", False)).lower() == "true":
        try:
            import logging as _logging

            from bfs2.utils.performance_tracker import PerformanceEvent, get_tracker

            tracker = get_tracker()

            # Record batch total timing
            if _perf_enabled:
                _batch_duration = _time.perf_counter() - _batch_start_perf
                tracker.record(
                    PerformanceEvent(
                        operation="segmentation_batch_total",
                        duration_s=_batch_duration,
                        start_time=_batch_start_time,
                        end_time=_dt.now().isoformat(),
                        metadata={
                            "num_scenes": len(paths_to_process),
                            "num_files": len(all_work_items),
                            "total_objects": total_objects,
                        },
                    )
                )

            report_dir = seg_output_dir / "performance_reports"
            report_path = tracker.save_summary(report_dir)
            _logging.getLogger(__name__).info(f"Aggregate performance report saved: {report_path}")
            st.caption(f"Performance report: {report_path}")
        except Exception as e:
            import logging as _logging

            _logging.getLogger(__name__).warning(f"Failed to save performance report: {e}")

    if total_objects > 0 or not failed_scenes:
        # Store the segmentation output folder for downstream steps (tracking, features)
        set_param("seg_output_folder", seg_output_folder)
        set_state("seg_output_folder", seg_output_folder)
        add_completed_stage("segmentation")
