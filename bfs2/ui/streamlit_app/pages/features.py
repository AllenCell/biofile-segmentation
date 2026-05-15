"""
Features Page for BFS2 Streamlit UI.

Handles GPU-accelerated feature extraction with CellProfiler measurements,
parallelism controls, and comprehensive measurement options.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from bfs2.utils.gpu_scheduler import detect_gpus as _detect_gpus

from ..params import get_param, get_params, set_param
from ..state import add_completed_stage, get_state, is_stage_completed, restore_completed_stages_from_disk, set_state


def _parse_primary_gpu(gpu_device_param: str | int) -> int:
    """Extract the first GPU device ID from a comma-separated string or int."""
    s = str(gpu_device_param).strip()
    for part in s.split(","):
        part = part.strip()
        if part.isdigit():
            return int(part)
    return 0


def _parse_gpu_devices(gpu_device_param: str | int) -> list[int]:
    """Extract GPU device IDs from comma-separated string or int."""
    if isinstance(gpu_device_param, int):
        return [int(gpu_device_param)]
    ids: list[int] = []
    seen: set[int] = set()
    for part in str(gpu_device_param).split(","):
        part = part.strip()
        if not part or not part.isdigit():
            continue
        gpu_id = int(part)
        if gpu_id in seen:
            continue
        seen.add(gpu_id)
        ids.append(gpu_id)
    return ids or [0]


# ==================== DIRECTORY SCANNING ====================


def scan_preprocessing_directories(project_root: Path) -> list[tuple[str, str]]:
    """
    Scan project_root/preprocessed/ for existing preprocessing output directories.

    Returns list of (human_readable_name, relative_path) tuples.
    Only includes directories that actually exist and have content.

    Structure: preprocessed/{preprocessing_type}/{scene_folders}/
    """
    preproc_dirs = []

    # Check preprocessed folder
    preprocessed_root = project_root / "preprocessed"
    if not preprocessed_root.exists():
        return preproc_dirs

    # Define display name mappings
    display_names = {
        "Raw": "Raw (no preprocessing)",
        "Raw_Denoised": "Raw Denoised",
        "Raw_Crop": "Raw (Cropped)",
        "Raw_Denoised_Crop": "Raw Denoised (Cropped)",
        "FixedOffsetCorrected": "Fixed Offset Corrected",
        "FixedOffsetCorrected_Denoised": "Fixed Offset Corrected Denoised",
        "FixedOffsetCorrected_Crop": "Fixed Offset Corrected (Cropped)",
        "FixedOffsetCorrected_Denoised_Crop": "Fixed Offset Corrected Denoised (Cropped)",
        "FixedOffsetCorrected_AttenuationCorrected": "Fixed Offset + Attenuation",
        "FixedOffsetCorrected_AttenuationCorrected_Denoised": "Fixed Offset + Attenuation + Denoised",
        "FixedOffsetCorrected_AttenuationCorrected_Crop": "Fixed Offset + Attenuation (Cropped)",
        "BROffsetCorrected": "Black Ref Subtracted",
        "BROffsetCorrected_Denoised": "Black Ref Subtracted Denoised",
        "BROffsetCorrected_Crop": "Black Ref Subtracted (Cropped)",
        "BROffsetCorrected_AttenuationCorrected": "Black Ref + Attenuation",
        "BROffsetCorrected_AttenuationCorrected_Crop": "Black Ref + Attenuation (Cropped)",
    }

    # Scan preprocessed folder for subdirectories
    for subdir in preprocessed_root.iterdir():
        if not subdir.is_dir():
            continue

        dir_name = subdir.name

        # Check if it has actual content (TIFF files, possibly in scene subfolders)
        has_content = any(subdir.rglob("*.tif")) or any(subdir.rglob("*.tiff"))
        if has_content:
            rel_path = f"preprocessed/{dir_name}"
            display = display_names.get(dir_name, dir_name)
            preproc_dirs.append((display, rel_path))

    # Sort: non-cropped first, then cropped; alphabetically within each group
    def sort_key(item):
        display, path = item
        is_cropped = "Crop" in path or "Cropped" in display
        return (is_cropped, display)

    preproc_dirs.sort(key=sort_key)

    return preproc_dirs


def scan_segmentation_outputs(project_root: Path) -> list[tuple[str, str, str]]:
    """
    Scan project_root/segmented/ and project_root/tracked/ for segmentation and tracking output directories.

    Returns list of (display_name, masks_path, mask_pattern) tuples.
    Detects both segmentation masks and tracked masks.

    Structure:
    - segmented/{preprocessing_type}_{method}/{scene}/*.tif
    - tracked/{preprocessing_type}_{method}_tracked/{scene}/*.tif

    Mask naming convention:
    - Nuclei: *_C{nuclei_channel}_*_cp_masks.tif (e.g., *_C0_*_cp_masks.tif)
    - Cell: *_C{cyto_channel}_*_cp_masks.tif (e.g., *_C1_*_cp_masks.tif)
    """
    import re

    seg_outputs = []

    # Get channel indices from params to distinguish nuclei vs cell masks
    params = get_params()
    nuclei_channel = get_param(params, "nuclei_channel_index", "")
    cyto_channel = get_param(params, "cyto_channel_index", "")

    # Check tracked folder first (tracked outputs)
    tracked_root = project_root / "tracked"
    if tracked_root.exists():
        for subdir in tracked_root.iterdir():
            if not subdir.is_dir():
                continue

            dir_name = subdir.name

            # Check for tracked masks (*_tracked directories)
            if dir_name.endswith("_tracked"):
                # Check for tracked .tif files (may be in scene subfolders)
                tracked_files = list(subdir.rglob("*_tracked.tif"))
                if tracked_files:
                    base_name = dir_name.replace("_tracked", "")
                    preproc_type = base_name.replace("_2d_stitched", "").replace("_3d", "").replace("_flows", "")
                    is_cropped = "_Crop" in preproc_type
                    display_suffix = " (Cropped)" if is_cropped else ""
                    seg_outputs.append((f"Nuclei Tracked{display_suffix}", f"tracked/{dir_name}", "*_tracked.tif"))

                # Check for cell/cyto masks
                cyto_files = list(subdir.rglob("*_cyto*.tif"))
                if cyto_files:
                    is_cropped = "_Crop" in dir_name
                    display_suffix = " (Cropped)" if is_cropped else ""
                    seg_outputs.append((f"Cytoplasm{display_suffix}", f"tracked/{dir_name}", "*_cyto*.tif"))

                cell_files = list(subdir.rglob("*_cell*.tif"))
                if cell_files:
                    is_cropped = "_Crop" in dir_name
                    display_suffix = " (Cropped)" if is_cropped else ""
                    seg_outputs.append((f"Whole Cell{display_suffix}", f"tracked/{dir_name}", "*_cell*.tif"))

    # Check segmented folder
    segmented_root = project_root / "segmented"
    if not segmented_root.exists():
        return seg_outputs

    # Scan segmented folder for output directories
    for subdir in segmented_root.iterdir():
        if not subdir.is_dir():
            continue

        dir_name = subdir.name

        # Scan directly in subdir (no more masks/ subfolder - masks are in scene subfolders)
        # Structure: segmented/{preproc}_{method}/{scene}/*.tif

        # Check for segmentation output directories (2d_stitched, 3d, 3d_flows)
        if "_2d_stitched" in dir_name or "_3d" in dir_name:
            # Check for segmentation masks (may be in scene subfolders)
            mask_files = list(subdir.rglob("*_cp_masks*.tif"))
            if mask_files:
                preproc_type = dir_name.replace("_2d_stitched", "").replace("_3d_flows", "").replace("_3d", "")
                is_cropped = "_Crop" in preproc_type
                seg_method = "2D Stitched" if "_2d_stitched" in dir_name else "3D"
                display_suffix = " (Cropped)" if is_cropped else ""

                # Clean up preproc type for display to differentiate sources
                preproc_clean = preproc_type.replace("_Crop", "").strip("_").replace("_", " ")
                if not preproc_clean:
                    preproc_clean = "Raw"

                # Group masks by channel index to distinguish nuclei vs cell
                # Look for patterns like _C0_, _C1_, etc. in filenames
                channel_masks = {}
                for mask_file in mask_files:
                    match = re.search(r"_C(\d+)_", mask_file.name)
                    if match:
                        ch_idx = match.group(1)
                        if ch_idx not in channel_masks:
                            channel_masks[ch_idx] = []
                        channel_masks[ch_idx].append(mask_file)

                # Add nuclei masks (matching nuclei_channel_index or default to C0)
                nuclei_ch = str(nuclei_channel) if nuclei_channel != "" else "0"
                if nuclei_ch in channel_masks:
                    seg_outputs.append(
                        (
                            f"Nuclei Segmentation - {seg_method}{display_suffix} [{preproc_clean}]",
                            f"segmented/{dir_name}",
                            f"*_C{nuclei_ch}_*_cp_masks*.tif",
                        )
                    )

                # Add cell/cyto masks (matching cyto_channel_index)
                cyto_ch = str(cyto_channel) if cyto_channel != "" else None
                if cyto_ch and cyto_ch in channel_masks:
                    seg_outputs.append(
                        (
                            f"Cell Segmentation - {seg_method}{display_suffix} [{preproc_clean}]",
                            f"segmented/{dir_name}",
                            f"*_C{cyto_ch}_*_cp_masks*.tif",
                        )
                    )

                # If no channel indices set but multiple channels found, show all
                if nuclei_channel == "" and cyto_channel == "":
                    for ch_idx in sorted(channel_masks.keys()):
                        if ch_idx == "0":
                            continue  # Already added as nuclei
                        ch_name = get_param(params, f"ch{ch_idx}_name", f"Channel {ch_idx}")
                        seg_outputs.append(
                            (
                                f"{ch_name} Masks - {seg_method}{display_suffix} [{preproc_clean}]",
                                f"segmented/{dir_name}",
                                f"*_C{ch_idx}_*_cp_masks*.tif",
                            )
                        )

    # Sort: non-cropped first, then cropped; tracked before segmentation
    def sort_key(item):
        display, path, pattern = item
        is_cropped = "Crop" in path or "Cropped" in display
        is_tracked = "Tracked" in display
        is_nuclei = "Nuclei" in display
        return (not is_tracked, not is_nuclei, is_cropped, display)

    seg_outputs.sort(key=sort_key)

    return seg_outputs


def render_features_page():
    """Render the Features page."""
    st.subheader("Feature Extraction")

    params = get_params()
    project_root = Path(get_state("project_root", "project"))

    # Check prerequisites - check both session state and disk
    seg_complete = is_stage_completed("segmentation")

    # Also check if segmentation output exists on disk
    segmented_dir = project_root / "segmented"
    has_segmentation = segmented_dir.exists() and any(segmented_dir.rglob("*_cp_masks*.tif"))

    if not seg_complete and not has_segmentation:
        st.warning("Please run segmentation first (Segment tab)")
        st.info("Feature extraction requires segmentation masks.")

        # Provide button to scan for existing data
        if st.button("Scan Project for Existing Data", key="scan_project_feat"):
            restore_completed_stages_from_disk(project_root)
            st.rerun()
        return

    # If we have segmentation on disk but stage not marked complete, mark it
    if has_segmentation and not seg_complete:
        add_completed_stage("segmentation", save_to_csv=True)
        st.info("Detected existing segmentation masks.")

    st.success("Segmentation complete - ready for feature extraction")

    # Create tabs for organized settings
    tabs = st.tabs(["Measurements", "Channels", "Timepoint Range", "Output Settings", "Performance"])

    # ==================== MEASUREMENTS ====================
    with tabs[0]:
        render_measurements_tab(params)

    # ==================== CHANNELS ====================
    with tabs[1]:
        render_channels_tab(params)

    # ==================== TIMEPOINT RANGE ====================
    with tabs[2]:
        render_timepoint_tab(params)

    # ==================== OUTPUT SETTINGS ====================
    with tabs[3]:
        render_output_tab(params)

    # ==================== PERFORMANCE ====================
    with tabs[4]:
        render_performance_tab(params)

    # ==================== RUN BUTTON ====================
    st.divider()

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        if st.button("Save Parameters", key="save_params_feat", use_container_width=True):
            from ..params import save_params_csv_simple

            save_params_csv_simple()
            st.success("Parameters saved")

    with col2:
        if st.button("Save & Run Features", type="primary", use_container_width=True):
            from bfs2.utils.stop_flag import clear_stop

            from ..params import save_params_csv_simple

            save_params_csv_simple()
            # Clear any stale stop flag before starting
            clear_stop(project_root)
            run_features_action(params)

    with col3:
        if st.button("Stop Processing", key="stop_feat", use_container_width=True):
            from bfs2.utils.stop_flag import request_stop

            request_stop(project_root)
            st.warning("Stop requested - processing will stop after current task completes")

    with col4:
        skip_existing = st.checkbox(
            "Skip if exists",
            value=get_param(params, "feat_skip_existing", False),
            key="feat_skip_existing",
            help="Skip if feature output already exists",
        )
        if skip_existing != get_param(params, "feat_skip_existing", False):
            set_param("feat_skip_existing", str(skip_existing).lower(), save=True)

    with col5:
        debug_mode = st.checkbox(
            "Debug Mode",
            value=get_param(params, "feat_debug", False),
            key="feat_debug",
            help="Save intermediate outputs for debugging",
        )
        if debug_mode != get_param(params, "feat_debug", False):
            set_param("feat_debug", str(debug_mode).lower(), save=True)


def _parse_multiselect_default(stored_value: str, valid_options: list[str], fallback: str) -> list[str]:
    """Parse stored multiselect value and filter to valid options only.

    Handles both comma-separated strings and accidentally stringified lists.
    Returns filtered list containing only values that exist in valid_options.
    """
    if not stored_value:
        stored_value = fallback

    # Handle stringified list format like "['voxels', 'int_mean']"
    if stored_value.startswith("[") and stored_value.endswith("]"):
        # Try to parse as Python list literal
        import ast

        try:
            parsed = ast.literal_eval(stored_value)
            if isinstance(parsed, list):
                stored_value = ",".join(str(v) for v in parsed)
        except (ValueError, SyntaxError):
            # Failed to parse, use fallback
            stored_value = fallback

    # Split by comma and strip whitespace
    values = [v.strip().strip("'\"") for v in stored_value.split(",") if v.strip()]

    # Filter to only valid options
    valid_values = [v for v in values if v in valid_options]

    # If nothing valid, use fallback
    if not valid_values:
        valid_values = [v.strip() for v in fallback.split(",") if v.strip() in valid_options]

    return valid_values


def render_measurements_tab(params: dict):
    """Render measurement selection tab."""
    st.markdown("### GPU Basic Measurements (Fast)")
    st.caption("Fast per-object statistics computed directly on GPU using CuPy bincount operations")

    gpu_basic_enabled = st.checkbox(
        "Enable GPU Basic Measurements",
        value=get_param(params, "feat_gpu_basic_enabled", True),
        key="feat_gpu_basic_enabled",
        help="Fast intensity statistics and position metrics computed via CuPy",
    )
    if gpu_basic_enabled != get_param(params, "feat_gpu_basic_enabled", True):
        set_param("feat_gpu_basic_enabled", str(gpu_basic_enabled).lower(), save=True)

    if gpu_basic_enabled:
        col1, col2 = st.columns(2)

        with col1:
            # Basic GPU measurements - only intensity stats
            basic_options = ["voxels", "int_mean", "int_std", "int_min", "int_max", "int_sum"]
            basic_default = _parse_multiselect_default(
                get_param(params, "feat_basic_metrics", ""), basic_options, "voxels,int_mean,int_std"
            )
            basic_metrics = st.multiselect(
                "Intensity Statistics",
                options=basic_options,
                default=basic_default,
                key="feat_basic_metrics",
                help="Fast intensity statistics: voxel count, mean/std/min/max/sum intensity",
            )
            if ",".join(basic_metrics) != get_param(params, "feat_basic_metrics", "voxels,int_mean,int_std"):
                set_param("feat_basic_metrics", ",".join(basic_metrics), save=True)

        with col2:
            # Position metrics
            position_options = ["centroid", "bbox"]
            position_default = _parse_multiselect_default(
                get_param(params, "feat_position_metrics", ""), position_options, "centroid,bbox"
            )
            position_metrics = st.multiselect(
                "Position Metrics",
                options=position_options,
                default=position_default,
                key="feat_position_metrics",
                help="centroid: intensity-weighted center (Z,Y,X). bbox: bounding box min/max coordinates",
            )
            if ",".join(position_metrics) != get_param(params, "feat_position_metrics", "centroid,bbox"):
                set_param("feat_position_metrics", ",".join(position_metrics), save=True)

    st.divider()
    st.markdown("### CellProfiler Measurements")
    st.caption(
        "CellProfiler-compatible measurements using cp_measure package. "
        "All shape, texture, and advanced intensity metrics require this."
    )

    cp_enabled = st.checkbox(
        "Enable CellProfiler Measurements",
        value=get_param(params, "feat_cp_enabled", False),
        key="feat_cp_enabled",
        help="Required for shape metrics, texture, granularity, and advanced intensity features",
    )
    if cp_enabled != get_param(params, "feat_cp_enabled", False):
        set_param("feat_cp_enabled", str(cp_enabled).lower(), save=True)

    if cp_enabled:
        # GPU acceleration option
        col_gpu1, col_gpu2 = st.columns(2)
        with col_gpu1:
            cp_use_gpu = st.checkbox(
                "Use GPU Acceleration (CuPy)",
                value=get_param(params, "cp_use_gpu", True),
                key="cp_use_gpu",
                help="Use GPU-accelerated cp_measure functions. Disable if GPU memory issues occur.",
            )
            if cp_use_gpu != get_param(params, "cp_use_gpu", True):
                set_param("cp_use_gpu", str(cp_use_gpu).lower(), save=True)

        # ================== INTENSITY MEASUREMENTS ==================
        st.markdown("#### Intensity Measurements")

        col_i1, col_i2 = st.columns(2)

        with col_i1:
            cp_enable_intensity = st.checkbox(
                "Intensity Statistics",
                value=get_param(params, "cp_enable_intensity", True),
                key="cp_enable_intensity",
                help="Mean, StdDev, Integrated, Min, Max, Edge intensity + Quartiles (25%, 50%, 75%)",
            )
            set_param("cp_enable_intensity", str(cp_enable_intensity).lower(), save=True)

        with col_i2:
            cp_enable_radial = st.checkbox(
                "Radial Distribution",
                value=get_param(params, "cp_enable_radial_distribution", False),
                key="cp_enable_radial_distribution",
                help="Intensity distribution in concentric rings from center to edge",
            )
            set_param("cp_enable_radial_distribution", str(cp_enable_radial).lower(), save=True)

        # ================== SIZE & SHAPE MEASUREMENTS ==================
        st.markdown("#### Size & Shape Measurements")

        col_s1, col_s2, col_s3, col_s4 = st.columns(4)

        with col_s1:
            cp_enable_sizeshape = st.checkbox(
                "Size & Shape",
                value=get_param(params, "cp_enable_sizeshape", True),
                key="cp_enable_sizeshape",
                help="Area, Perimeter, Eccentricity, Solidity, Extent, FormFactor, Compactness, Euler#, Axes",
            )
            set_param("cp_enable_sizeshape", str(cp_enable_sizeshape).lower(), save=True)

        with col_s2:
            cp_enable_zernike = st.checkbox(
                "Zernike Moments",
                value=get_param(params, "cp_enable_zernike", False),
                key="cp_enable_zernike",
                help="Zernike polynomial shape descriptors (rotation-invariant shape features)",
            )
            set_param("cp_enable_zernike", str(cp_enable_zernike).lower(), save=True)

        with col_s3:
            cp_enable_ferret = st.checkbox(
                "Feret Diameter",
                value=get_param(params, "cp_enable_ferret", False),
                key="cp_enable_ferret",
                help="Min/Max caliper diameter via convex hull",
            )
            set_param("cp_enable_ferret", str(cp_enable_ferret).lower(), save=True)

        with col_s4:
            cp_enable_radial_zernike = st.checkbox(
                "Radial Zernikes",
                value=get_param(params, "cp_enable_radial_zernikes", False),
                key="cp_enable_radial_zernikes",
                help="Zernike descriptors of intensity distribution pattern",
            )
            set_param("cp_enable_radial_zernikes", str(cp_enable_radial_zernike).lower(), save=True)

        # ================== TEXTURE MEASUREMENTS ==================
        st.markdown("#### Texture Measurements")

        col_t1, col_t2 = st.columns(2)

        with col_t1:
            cp_enable_texture = st.checkbox(
                "Haralick Texture (GLCM)",
                value=get_param(params, "cp_enable_texture", False),
                key="cp_enable_texture",
                help="Gray Level Co-occurrence Matrix features: ASM, Contrast, Correlation, Entropy, etc. SLOW.",
            )
            set_param("cp_enable_texture", str(cp_enable_texture).lower(), save=True)

        with col_t2:
            cp_enable_granularity = st.checkbox(
                "Granularity Spectrum",
                value=get_param(params, "cp_enable_granularity", False),
                key="cp_enable_granularity",
                help="Morphological opening spectrum - measures texture size distribution",
            )
            set_param("cp_enable_granularity", str(cp_enable_granularity).lower(), save=True)

        # ================== NEIGHBOR MEASUREMENTS ==================
        st.markdown("#### Neighbor & Spatial Measurements")
        st.caption("Measures relationships between objects based on touching/proximity")

        col_n1, col_n2 = st.columns(2)

        with col_n1:
            cp_enable_neighbors = st.checkbox(
                "Neighbors (Touching)",
                value=get_param(params, "cp_enable_neighbors", False),
                key="cp_enable_neighbors",
                help="Number of touching neighbors, percent touching, distances to 1st/2nd closest",
            )
            set_param("cp_enable_neighbors", str(cp_enable_neighbors).lower(), save=True)

        with col_n2:
            cp_enable_overlap = st.checkbox(
                "Object Overlap",
                value=get_param(params, "cp_enable_overlap", False),
                key="cp_enable_overlap",
                help="Overlap metrics between two mask sets (e.g., nuclei vs cytoplasm)",
            )
            set_param("cp_enable_overlap", str(cp_enable_overlap).lower(), save=True)

        # Neighbor configuration - only show when neighbors enabled
        if cp_enable_neighbors or cp_enable_overlap:
            st.markdown("##### Neighbor/Overlap Configuration")
            neighbor_col1, neighbor_col2 = st.columns(2)

            with neighbor_col1:
                # Get available mask options from scan
                project_root = Path(get_state("project_root", "project"))
                available_seg_outputs = scan_segmentation_outputs(project_root)
                mask_options = ["Same as primary"] + [display for display, _, _ in available_seg_outputs]

                saved_neighbor_mask = get_param(params, "cp_neighbor_mask", "Same as primary")
                try:
                    neighbor_mask_index = mask_options.index(saved_neighbor_mask)
                except ValueError:
                    neighbor_mask_index = 0

                neighbor_mask = st.selectbox(
                    "Neighbor Detection Mask",
                    options=mask_options,
                    index=neighbor_mask_index,
                    key="cp_neighbor_mask",
                    help="Which mask determines if objects are 'neighbors'. "
                    "Use cell/cytoplasm masks to detect neighbors by cell touching, "
                    "or 'Same as primary' to use nuclei masks.",
                )
                set_param("cp_neighbor_mask", neighbor_mask, save=True)
                # Store the resolved path and pattern for the selected mask
                if neighbor_mask != "Same as primary":
                    for display, seg_path, seg_pattern in available_seg_outputs:
                        if display == neighbor_mask:
                            set_param("cp_neighbor_mask_path", seg_path, save=True)
                            set_param("cp_neighbor_mask_pattern", seg_pattern, save=True)
                            break
                else:
                    set_param("cp_neighbor_mask_path", "", save=True)
                    set_param("cp_neighbor_mask_pattern", "", save=True)

            with neighbor_col2:
                distance_options = ["Adjacent (touching)", "Expand by pixels", "Within distance"]
                saved_distance_method = get_param(params, "cp_neighbor_distance_method", "Adjacent (touching)")
                try:
                    distance_method_index = distance_options.index(saved_distance_method)
                except ValueError:
                    distance_method_index = 0

                neighbor_distance = st.selectbox(
                    "Neighbor Distance Method",
                    options=distance_options,
                    index=distance_method_index,
                    key="cp_neighbor_distance_method",
                    help="How to determine neighbors: touching, expanded masks, or centroid distance",
                )
                set_param("cp_neighbor_distance_method", neighbor_distance, save=True)

                if "Expand" in neighbor_distance or "Within" in neighbor_distance:
                    expand_distance = st.number_input(
                        "Distance (pixels)",
                        min_value=1,
                        max_value=50,
                        value=get_param(params, "cp_neighbor_expand_distance", 5),
                        key="cp_neighbor_expand_distance",
                        help="Pixels to expand masks or max centroid distance",
                    )
                    set_param("cp_neighbor_expand_distance", expand_distance, save=True)

        # ================== COLOCALIZATION ==================
        st.markdown("#### Colocalization (requires 2+ channels)")
        st.caption("Measures correlation between intensity patterns in different channels")

        col_c1, col_c2, col_c3, col_c4 = st.columns(4)

        with col_c1:
            cp_enable_pearson = st.checkbox(
                "Pearson",
                value=get_param(params, "cp_enable_pearson", False),
                key="cp_enable_pearson",
                help="Pearson correlation coefficient between channels",
            )
            set_param("cp_enable_pearson", str(cp_enable_pearson).lower(), save=True)

        with col_c2:
            cp_enable_manders = st.checkbox(
                "Manders M1/M2",
                value=get_param(params, "cp_enable_manders", False),
                key="cp_enable_manders",
                help="Manders colocalization coefficients - fraction of signal overlap",
            )
            set_param("cp_enable_manders", str(cp_enable_manders).lower(), save=True)

        with col_c3:
            cp_enable_costes = st.checkbox(
                "Costes",
                value=get_param(params, "cp_enable_costes", False),
                key="cp_enable_costes",
                help="Costes automatic threshold correlation",
            )
            set_param("cp_enable_costes", str(cp_enable_costes).lower(), save=True)

        with col_c4:
            cp_enable_rwc = st.checkbox(
                "RWC",
                value=get_param(params, "cp_enable_rwc", False),
                key="cp_enable_rwc",
                help="Rank Weighted Colocalization - intensity-weighted overlap",
            )
            set_param("cp_enable_rwc", str(cp_enable_rwc).lower(), save=True)

        # ================== ADVANCED PARAMETERS ==================
        with st.expander("Advanced CP Parameters", expanded=False):
            # Texture parameters
            if cp_enable_texture:
                st.markdown("**Texture Parameters**")
                tex_col1, tex_col2 = st.columns(2)

                with tex_col1:
                    cp_texture_scales = st.text_input(
                        "Texture Scales (comma-separated)",
                        value=get_param(params, "cp_texture_scales", "3"),
                        key="cp_texture_scales",
                        help="Distance scales for co-occurrence matrix (e.g., '2,3,4,5')",
                    )
                    if cp_texture_scales != get_param(params, "cp_texture_scales", "3"):
                        set_param("cp_texture_scales", cp_texture_scales, save=True)

                with tex_col2:
                    cp_texture_gray_levels = st.number_input(
                        "Gray Levels",
                        value=get_param(params, "cp_texture_gray_levels", 256),
                        min_value=2,
                        max_value=256,
                        key="cp_texture_gray_levels",
                        help="Number of gray levels for texture quantization",
                    )
                    if cp_texture_gray_levels != get_param(params, "cp_texture_gray_levels", 256):
                        set_param("cp_texture_gray_levels", cp_texture_gray_levels, save=True)

            # Granularity parameters
            if cp_enable_granularity:
                st.markdown("**Granularity Parameters**")
                gran_col1, gran_col2 = st.columns(2)

                with gran_col1:
                    cp_granularity_subsample = st.slider(
                        "Subsampling Factor",
                        value=get_param(params, "cp_granularity_subsample", 0.25),
                        min_value=0.1,
                        max_value=1.0,
                        step=0.05,
                        key="cp_granularity_subsample",
                        help="Subsampling for granularity calculation",
                    )
                    if cp_granularity_subsample != get_param(params, "cp_granularity_subsample", 0.25):
                        set_param("cp_granularity_subsample", cp_granularity_subsample, save=True)

                    cp_granularity_element_size = st.number_input(
                        "Element Size",
                        value=get_param(params, "cp_granularity_element_size", 10),
                        min_value=1,
                        max_value=50,
                        key="cp_granularity_element_size",
                        help="Structuring element radius",
                    )
                    if cp_granularity_element_size != get_param(params, "cp_granularity_element_size", 10):
                        set_param("cp_granularity_element_size", cp_granularity_element_size, save=True)

                with gran_col2:
                    cp_granularity_spectrum_length = st.number_input(
                        "Spectrum Length",
                        value=get_param(params, "cp_granularity_spectrum_length", 16),
                        min_value=1,
                        max_value=64,
                        key="cp_granularity_spectrum_length",
                        help="Number of granularity bins",
                    )
                    if cp_granularity_spectrum_length != get_param(params, "cp_granularity_spectrum_length", 16):
                        set_param("cp_granularity_spectrum_length", cp_granularity_spectrum_length, save=True)

            # Zernike parameters
            if cp_enable_zernike or cp_enable_radial_zernike:
                st.markdown("**Zernike Parameters**")
                cp_zernike_degree = st.number_input(
                    "Zernike Degree",
                    value=get_param(params, "cp_zernike_degree", 9),
                    min_value=1,
                    max_value=20,
                    key="cp_zernike_degree",
                    help="Maximum Zernike polynomial degree",
                )
                if cp_zernike_degree != get_param(params, "cp_zernike_degree", 9):
                    set_param("cp_zernike_degree", cp_zernike_degree, save=True)

            # Radial distribution parameters
            if cp_enable_radial:
                st.markdown("**Radial Distribution Parameters**")
                rad_col1, rad_col2 = st.columns(2)

                with rad_col1:
                    cp_radial_bins = st.number_input(
                        "Number of Radial Bins",
                        value=get_param(params, "cp_radial_bin_count", 4),
                        min_value=2,
                        max_value=20,
                        key="cp_radial_bin_count",
                        help="Number of concentric rings from center to edge",
                    )
                    if cp_radial_bins != get_param(params, "cp_radial_bin_count", 4):
                        set_param("cp_radial_bin_count", cp_radial_bins, save=True)

                with rad_col2:
                    cp_radial_scaled = st.checkbox(
                        "Scale to Object Size",
                        value=get_param(params, "cp_radial_scaled", True),
                        key="cp_radial_scaled",
                        help="Scale bins to each object's size",
                    )
                    if cp_radial_scaled != get_param(params, "cp_radial_scaled", True):
                        set_param("cp_radial_scaled", str(cp_radial_scaled).lower(), save=True)

            # Size/shape parameters
            st.markdown("**Size/Shape Parameters**")
            shape_col1, shape_col2 = st.columns(2)

            with shape_col1:
                cp_sizeshape_advanced = st.checkbox(
                    "Calculate Advanced Moments",
                    value=get_param(params, "cp_sizeshape_advanced", True),
                    key="cp_sizeshape_advanced",
                    help="Calculate advanced moment-based features (Hu moments, etc.)",
                )
                if cp_sizeshape_advanced != get_param(params, "cp_sizeshape_advanced", True):
                    set_param("cp_sizeshape_advanced", str(cp_sizeshape_advanced).lower(), save=True)

            with shape_col2:
                cp_sizeshape_new = st.checkbox(
                    "Include cp_measure New Features",
                    value=get_param(params, "cp_sizeshape_new_features", True),
                    key="cp_sizeshape_new_features",
                    help="Include shape features from cp_measure that are not in CellProfiler 4: "
                    "additional regionprops from newer scikit-image (inertia tensor, "
                    "intensity weighted moments, etc.)",
                )
                if cp_sizeshape_new != get_param(params, "cp_sizeshape_new_features", True):
                    set_param("cp_sizeshape_new_features", str(cp_sizeshape_new).lower(), save=True)

            # Colocalization parameters
            if cp_enable_pearson or cp_enable_manders or cp_enable_costes or cp_enable_rwc:
                st.markdown("**Colocalization Parameters**")
                cp_coloc_threshold = st.number_input(
                    "Threshold Percentile",
                    value=get_param(params, "cp_coloc_threshold", 15),
                    min_value=0,
                    max_value=100,
                    key="cp_coloc_threshold",
                    help="Threshold percentile for Manders/Costes/RWC",
                )
                if cp_coloc_threshold != get_param(params, "cp_coloc_threshold", 15):
                    set_param("cp_coloc_threshold", cp_coloc_threshold, save=True)


def render_channels_tab(params: dict):
    """Render input source, channel selection, and mask selection tab."""
    project_root = Path(get_state("project_root", "project"))

    # Check if crop is enabled
    crop_enabled = get_param(params, "crop_enable", False)
    if crop_enabled:
        st.info("Test crop is enabled - showing cropped outputs")

    # ==================== INPUT SOURCE SELECTION ====================
    st.markdown("### Input Source")
    st.caption("Select which preprocessing output to use as input for feature extraction")

    available_preproc_dirs = scan_preprocessing_directories(project_root)

    if not available_preproc_dirs:
        st.warning("No preprocessing output directories found. Please run preprocessing first.")
        feat_input_source_options = ["Raw"]
        feat_input_source_display = ["Raw (not found)"]
    else:
        feat_input_source_display = [display for display, _ in available_preproc_dirs]
        feat_input_source_options = [dir_name for _, dir_name in available_preproc_dirs]

    # Get current selection from params
    current_feat_input = get_param(params, "feat_input_source", "")

    # Handle empty or "Auto" selection
    if not current_feat_input or current_feat_input == "Auto (use latest preprocessing)":
        if available_preproc_dirs:
            # If crop is enabled, prefer cropped version; otherwise use last (most processed)
            if crop_enabled:
                # Find a cropped version
                cropped_options = [opt for opt in feat_input_source_options if "_Crop" in opt or "Crop" in opt]
                if cropped_options:
                    current_feat_input = cropped_options[-1]  # Use last cropped option
                else:
                    current_feat_input = feat_input_source_options[-1]
            else:
                # Find a non-cropped version
                non_cropped = [opt for opt in feat_input_source_options if "_Crop" not in opt and "Crop" not in opt]
                if non_cropped:
                    current_feat_input = non_cropped[-1]
                else:
                    current_feat_input = feat_input_source_options[-1]

    # Find index of current selection
    try:
        if current_feat_input in feat_input_source_options:
            current_index = feat_input_source_options.index(current_feat_input)
        else:
            current_index = len(feat_input_source_options) - 1 if feat_input_source_options else 0
    except (ValueError, IndexError):
        current_index = 0

    # Dropdown selector
    feat_input_source_selected_display = st.selectbox(
        "Feature Extraction Input Source",
        options=feat_input_source_display,
        index=current_index,
        key="feat_input_source_display",
        help="Select which preprocessing output directory to use for feature extraction",
    )

    # Get actual directory name from selection
    if available_preproc_dirs and feat_input_source_selected_display in feat_input_source_display:
        selected_idx = feat_input_source_display.index(feat_input_source_selected_display)
        feat_input_source = feat_input_source_options[selected_idx]
    else:
        feat_input_source = "Raw"

    # Save selection
    if feat_input_source != get_param(params, "feat_input_source", ""):
        set_param("feat_input_source", feat_input_source, save=True)

    st.caption(f"Using directory: `{feat_input_source}/`")

    # ==================== MASK SELECTION ====================
    st.divider()
    st.markdown("### Segmentation Masks")
    st.caption("Select which segmentation/tracking outputs to measure features on")

    # Scan for available segmentation outputs
    available_seg_outputs = scan_segmentation_outputs(project_root)

    if not available_seg_outputs:
        st.warning("No segmentation outputs found. Please run segmentation first.")
        # Provide fallback options
        available_seg_outputs = [
            ("Nuclei (tracked masks)", "_tracked", "*_tracked.tif"),
            ("Nuclei (segmentation masks)", "_2d_stitched", "*_cp_masks.tif"),
        ]

    # Build selection options
    seg_display_options = [display for display, _, _ in available_seg_outputs]
    [path for _, path, _ in available_seg_outputs]

    # Get current selection
    current_masks_str = str(get_param(params, "feat_masks_selected", ""))
    # Support both new |-separated display names and legacy ,-separated dir names
    if "|" in current_masks_str:
        current_masks = [m.strip() for m in current_masks_str.split("|") if m.strip()]
    else:
        current_masks = [m.strip() for m in current_masks_str.split(",") if m.strip()] if current_masks_str else []

    # Build default selection from current masks
    default_selection = []
    if "|" in current_masks_str:
        # New format: display names — direct match against options
        for saved_display in current_masks:
            if saved_display in seg_display_options:
                default_selection.append(saved_display)
    else:
        # Legacy format: dir names — match via dir_name lookup
        for mask_dir in current_masks:
            for display, dir_name, _ in available_seg_outputs:
                if dir_name == mask_dir:
                    default_selection.append(display)
                    break

    # If no selection, auto-select based on crop status
    if not default_selection and seg_display_options:
        if crop_enabled:
            # Find cropped versions
            cropped_displays = [d for d, p, _ in available_seg_outputs if "Crop" in p or "Cropped" in d]
            if cropped_displays:
                default_selection = [cropped_displays[0]]
            else:
                default_selection = [seg_display_options[0]]
        else:
            # Find non-cropped versions
            non_cropped = [d for d, p, _ in available_seg_outputs if "Crop" not in p and "Cropped" not in d]
            if non_cropped:
                default_selection = [non_cropped[0]]
            else:
                default_selection = [seg_display_options[0]]

    # Multi-select for masks
    selected_masks_display = st.multiselect(
        "Masks to Measure",
        options=seg_display_options,
        default=default_selection,
        key="feat_masks_multiselect",
        help="Select one or more segmentation/tracking outputs to extract features from",
    )

    # Convert selection back to directory names, patterns, and labels
    selected_masks_info = []
    for display in selected_masks_display:
        for disp, dir_name, pattern in available_seg_outputs:
            if disp == display:
                disp_lower = disp.lower()
                if "cell" in disp_lower and "nuclei" not in disp_lower:
                    label = "cell"
                elif "cyto" in disp_lower:
                    label = "cyto"
                else:
                    label = "nuclei"
                selected_masks_info.append((dir_name, pattern, label))
                break

    # Store selection — use display names (unique) separated by |
    # Dir names are ambiguous when Nuclei and Cell share the same directory
    new_masks_str = "|".join(selected_masks_display)
    if new_masks_str != current_masks_str:
        set_param("feat_masks_selected", new_masks_str, save=True)
    # Always save indexed params so run_features_action can resolve directories
    if selected_masks_info:
        set_param("feat_masks_count", str(len(selected_masks_info)), save=True)
        for idx, (dir_name, pattern, label) in enumerate(selected_masks_info):
            set_param(f"feat_mask_pattern_{idx}", pattern, save=True)
            set_param(f"feat_mask_label_{idx}", label, save=True)
            set_param(f"feat_mask_dir_{idx}", dir_name, save=True)
            # Keep legacy key for backward compat
            set_param(f"feat_mask_pattern_{dir_name}", pattern, save=True)

    # Show selected masks info
    if selected_masks_info:
        st.caption(f"Selected {len(selected_masks_info)} mask source(s):")
        for dir_name, pattern, label in selected_masks_info:
            st.caption(f"  • `{dir_name}/` → `{pattern}` ({label})")

    # ==================== CHANNEL SELECTION ====================
    st.divider()
    st.markdown("### Channel Selection")

    channel_count = get_param(params, "channel_count", 0)

    # If we have a selected input source, detect channels from files
    if feat_input_source and channel_count == 0:
        input_dir = project_root / feat_input_source
        if input_dir.exists():
            import re

            channels = set()
            for tif_file in input_dir.rglob("*.tif"):
                # Look for patterns like _C0_, _C1_, etc.
                match = re.search(r"_C(\d+)_", tif_file.name)
                if match:
                    channels.add(int(match.group(1)))

            if channels:
                channel_count = len(channels)
                set_param("channel_count", channel_count, save=True)
                st.info(f"Detected {channel_count} channels from input files")

    if channel_count > 0:
        st.markdown("Select channels for feature extraction:")

        # All channels toggle
        all_channels = st.checkbox(
            "Extract from All Channels",
            value=get_param(params, "feat_all_channels", True),
            key="feat_all_channels",
        )
        if all_channels != get_param(params, "feat_all_channels", True):
            set_param("feat_all_channels", str(all_channels).lower(), save=True)

        if not all_channels:
            selected_channels = []
            selected_channel_indices = []

            # Get current selection from params
            current_feat_channels = get_param(params, "feat_selected_channel_indices", "")
            current_feat_indices = []
            if current_feat_channels:
                try:
                    current_feat_indices = [int(x.strip()) for x in current_feat_channels.split(",") if x.strip()]
                except ValueError:
                    current_feat_indices = list(range(channel_count))  # Default to all
            else:
                # No saved selection - default to all channels
                current_feat_indices = list(range(channel_count))

            cols = st.columns(min(channel_count, 4))

            for i in range(channel_count):
                ch_name = get_param(params, f"ch{i}_name", f"Channel {i}")
                with cols[i % len(cols)]:
                    # Use params as initial default; session state takes over after first render
                    default_checked = i in current_feat_indices
                    if st.checkbox(ch_name, value=default_checked, key=f"feat_ch_{i}"):
                        selected_channels.append(ch_name)
                        selected_channel_indices.append(str(i))

            if not selected_channels:
                st.warning("Select at least one channel")
            else:
                set_param("feat_selected_channels", ",".join(selected_channels), save=True)
                # Also store the actual channel indices for feature extraction
                set_param("feat_selected_channel_indices", ",".join(selected_channel_indices), save=True)
    else:
        st.info("Channel information not available - will use all channels")

    st.divider()
    st.markdown("### Channel-Specific Settings")

    col1, col2 = st.columns(2)

    with col1:
        normalize_per_channel = st.checkbox(
            "Normalize Per Channel",
            value=get_param(params, "feat_normalize_channel", True),
            key="feat_normalize_channel",
            help="Normalize intensity values per channel",
        )
        if normalize_per_channel != get_param(params, "feat_normalize_channel", True):
            set_param("feat_normalize_channel", str(normalize_per_channel).lower(), save=True)

    with col2:
        include_channel_prefix = st.checkbox(
            "Include Channel Prefix in Names",
            value=get_param(params, "feat_channel_prefix", True),
            key="feat_channel_prefix",
            help="Prefix feature names with channel name",
        )
        if include_channel_prefix != get_param(params, "feat_channel_prefix", True):
            set_param("feat_channel_prefix", str(include_channel_prefix).lower(), save=True)


def render_timepoint_tab(params: dict):
    """Render timepoint range selection tab."""
    st.markdown("### Timepoint Range")

    # Try to detect timepoints from selected input source
    project_root = Path(get_state("project_root", "project"))
    feat_input_source = get_param(params, "feat_input_source", "")

    num_timepoints = max(1, get_param(params, "num_timepoints", 1))

    # If we have a selected input source, scan for actual timepoints
    if feat_input_source:
        input_dir = project_root / feat_input_source
        if input_dir.exists():
            # Find all TIFF files and extract timepoint numbers
            import re

            timepoints = set()
            for tif_file in input_dir.rglob("*.tif"):
                # Look for patterns like _T0001, _T0002, etc.
                match = re.search(r"_T(\d+)", tif_file.name)
                if match:
                    timepoints.add(int(match.group(1)))

            if timepoints:
                num_timepoints = len(timepoints)
                # Update params with detected count
                if num_timepoints != get_param(params, "num_timepoints", 1):
                    set_param("num_timepoints", num_timepoints, save=True)

    if num_timepoints > 1:
        st.info(f"Dataset has {num_timepoints} timepoints")

        process_all = st.checkbox(
            "Process All Timepoints",
            value=get_param(params, "feat_all_timepoints", True),
            key="feat_all_timepoints",
        )
        if process_all != get_param(params, "feat_all_timepoints", True):
            set_param("feat_all_timepoints", str(process_all).lower(), save=True)

        if not process_all:
            col1, col2 = st.columns(2)
            max_tp = num_timepoints - 1

            with col1:
                start_val = min(max(0, get_param(params, "feat_start_tp", 0)), max_tp)
                start_tp = st.number_input(
                    "Start Timepoint",
                    min_value=0,
                    max_value=max_tp,
                    value=start_val,
                    key="feat_start_tp",
                )
                if start_tp != get_param(params, "feat_start_tp", 0):
                    set_param("feat_start_tp", start_tp, save=True)

            with col2:
                end_val = min(max(0, get_param(params, "feat_end_tp", max_tp)), max_tp)
                end_tp = st.number_input(
                    "End Timepoint",
                    min_value=0,
                    max_value=max_tp,
                    value=end_val,
                    key="feat_end_tp",
                )
                if end_tp != get_param(params, "feat_end_tp", max_tp):
                    set_param("feat_end_tp", end_tp, save=True)

            if start_tp > end_tp:
                st.error("Start timepoint must be less than or equal to end timepoint")

            # Timepoint skip
            tp_skip = st.number_input(
                "Timepoint Step",
                min_value=1,
                max_value=max(1, num_timepoints // 2),
                value=get_param(params, "feat_tp_step", 1),
                key="feat_tp_step",
                help="Process every Nth timepoint",
            )
            if tp_skip != get_param(params, "feat_tp_step", 1):
                set_param("feat_tp_step", tp_skip, save=True)

            # Calculate how many timepoints will be processed
            selected_tps = list(range(start_tp, end_tp + 1, tp_skip))
            st.caption(
                f"Will process {len(selected_tps)} timepoints: {selected_tps[:10]}{'...' if len(selected_tps) > 10 else ''}"
            )

    else:
        st.info("Single timepoint dataset - no range selection needed")


def render_output_tab(params: dict):
    """Render output settings tab."""
    st.markdown("### Output Format")

    col1, col2 = st.columns(2)

    with col1:
        output_format = st.selectbox(
            "Output Format",
            options=["parquet", "csv", "hdf5"],
            index=["parquet", "csv", "hdf5"].index(get_param(params, "feature_output_format", "parquet")),
            key="feature_output_format",
            help="Parquet is fastest, CSV is universal, HDF5 for large datasets",
        )
        if output_format != get_param(params, "feature_output_format", "parquet"):
            set_param("feature_output_format", output_format, save=True)

        if output_format == "csv":
            csv_compression = st.selectbox(
                "CSV Compression",
                options=["none", "gzip", "bz2"],
                index=["none", "gzip", "bz2"].index(get_param(params, "feat_csv_compression", "none")),
                key="feat_csv_compression",
            )
            if csv_compression != get_param(params, "feat_csv_compression", "none"):
                set_param("feat_csv_compression", csv_compression, save=True)

    with col2:
        split_by_timepoint = st.checkbox(
            "Split Output by Timepoint",
            value=get_param(params, "feat_split_tp", False),
            key="feat_split_tp",
            help="Create separate files for each timepoint",
        )
        if split_by_timepoint != get_param(params, "feat_split_tp", False):
            set_param("feat_split_tp", str(split_by_timepoint).lower(), save=True)

        include_metadata = st.checkbox(
            "Include Metadata Columns",
            value=get_param(params, "feat_include_meta", True),
            key="feat_include_meta",
            help="Include timepoint, scene, label_id columns",
        )
        if include_metadata != get_param(params, "feat_include_meta", True):
            set_param("feat_include_meta", str(include_metadata).lower(), save=True)

        add_timestamp = st.checkbox(
            "Add timestamp to output filename",
            value=get_param(params, "feat_output_add_timestamp", False),
            key="feat_output_add_timestamp",
            help="Append YYYYMMDD_HHMMSS to prevent overwriting previous runs",
        )
        if add_timestamp != get_param(params, "feat_output_add_timestamp", False):
            set_param("feat_output_add_timestamp", str(add_timestamp).lower(), save=True)

    st.divider()
    st.markdown("### Multi-Compartment Output")
    st.caption("How to handle features from multiple compartments (nuclei, cytoplasm, cell)")

    compartment_encoding = st.selectbox(
        "Compartment Encoding",
        options=[
            "Column prefix (nuclei_Area, cyto_Area)",
            "Separate tables per compartment",
        ],
        index=["Column prefix (nuclei_Area, cyto_Area)", "Separate tables per compartment"].index(
            get_param(params, "feat_compartment_encoding", "Column prefix (nuclei_Area, cyto_Area)")
        ),
        key="feat_compartment_encoding",
        help="Column prefix: All compartment features in one row per cell (best for classifiers). "
        "Separate tables: One table per compartment, merged on track_id/object_id.",
    )
    if compartment_encoding != get_param(params, "feat_compartment_encoding", "Column prefix (nuclei_Area, cyto_Area)"):
        set_param("feat_compartment_encoding", compartment_encoding, save=True)

    if "prefix" in compartment_encoding.lower():
        st.info(
            "All compartment features will be on the same row, prefixed with compartment name. "
            "Ideal for machine learning classifiers that need all features per cell."
        )
    else:
        st.warning(
            "Separate tables will need to be joined on track_id for classification. "
            "Consider using 'Column prefix' for easier classifier training."
        )

    st.divider()
    st.markdown("### Physical Calibration")
    st.caption("Voxel sizes from Load Data metadata (read-only)")

    # Get values from load data params
    voxel_xy_raw = get_param(params, "voxel_xy_um", None)
    voxel_z_raw = get_param(params, "voxel_z_um", None)
    voxel_xy = float(voxel_xy_raw) if voxel_xy_raw is not None else 1.0
    voxel_z = float(voxel_z_raw) if voxel_z_raw is not None else 1.0
    anisotropy = float(get_param(params, "anisotropy_ratio", voxel_z / voxel_xy if voxel_xy > 0 else 3.0))

    col3, col4 = st.columns(2)

    with col3:
        st.number_input(
            "Voxel XY Size (um)",
            value=voxel_xy,
            format="%.3f",
            key="voxel_xy_um_display",
            disabled=True,
        )

    with col4:
        st.number_input(
            "Voxel Z Size (um)",
            value=voxel_z,
            format="%.2f",
            key="voxel_z_um_display",
            disabled=True,
        )

    # Calculate volume
    voxel_volume = voxel_xy * voxel_xy * voxel_z
    st.caption(f"Voxel volume: {voxel_volume:.4f} um^3 | Anisotropy: {anisotropy:.2f}")

    convert_to_physical = st.checkbox(
        "Convert to Physical Units",
        value=get_param(params, "feat_physical_units", True),
        key="feat_physical_units",
        help="Convert measurements to physical units (um, um^2, um^3)",
    )
    if convert_to_physical != get_param(params, "feat_physical_units", True):
        set_param("feat_physical_units", str(convert_to_physical).lower(), save=True)


def render_performance_tab(params: dict):
    """Render performance settings tab."""
    st.markdown("### GPU Settings")

    col1, col2 = st.columns(2)

    with col1:
        use_gpu = st.checkbox(
            "Use GPU",
            value=get_param(params, "feature_use_gpu", True),
            key="feature_use_gpu",
            help="GPU acceleration for feature extraction",
        )
        if use_gpu != get_param(params, "feature_use_gpu", True):
            set_param("feature_use_gpu", str(use_gpu).lower(), save=True)

        if use_gpu:
            gpus = _detect_gpus()
            if gpus:
                gpu_labels = [f"GPU {gid}: {name} ({mem // (1024**3)} GB)" for gid, name, mem in gpus]
                gpu_id_by_label = {label: gid for label, (gid, _, _) in zip(gpu_labels, gpus)}

                # Restore saved selection
                saved_ids_str = str(get_param(params, "feat_gpu_device", "0"))
                saved_ids = {int(x.strip()) for x in saved_ids_str.split(",") if x.strip().isdigit()}
                default_labels = [lbl for lbl, gid in gpu_id_by_label.items() if gid in saved_ids]
                if not default_labels:
                    default_labels = [gpu_labels[0]]

                selected = st.multiselect(
                    "GPU Devices",
                    options=gpu_labels,
                    default=default_labels,
                    key="feat_gpu_device_select",
                    help="Select one or more GPUs for feature extraction",
                )
                selected_ids = sorted(gpu_id_by_label[lbl] for lbl in selected) if selected else [gpus[0][0]]
                gpu_device_str = ",".join(str(i) for i in selected_ids)
                if gpu_device_str != saved_ids_str:
                    set_param("feat_gpu_device", gpu_device_str, save=True)
            else:
                st.info("No GPU detected. Feature extraction will use CPU.")
                set_param("feat_gpu_device", "", save=True)

            gpu_batch_size = st.number_input(
                "GPU Batch Size (objects)",
                min_value=100,
                max_value=50000,
                value=get_param(params, "feat_gpu_batch", 10000),
                step=1000,
                key="feat_gpu_batch",
                help="Objects to process per GPU batch",
            )
            if gpu_batch_size != get_param(params, "feat_gpu_batch", 10000):
                set_param("feat_gpu_batch", gpu_batch_size, save=True)

    with col2:
        clear_cache = st.checkbox(
            "Clear GPU Cache Per Timepoint",
            value=get_param(params, "feat_clear_cache", True),
            key="feat_clear_cache",
        )
        if clear_cache != get_param(params, "feat_clear_cache", True):
            set_param("feat_clear_cache", str(clear_cache).lower(), save=True)

        gpu_slots = st.number_input(
            "GPU Slots Per Device",
            min_value=1,
            max_value=16,
            value=get_param(params, "feat_gpu_slots", 2),
            key="feat_gpu_slots",
            help="Maximum in-flight GPU work per selected device.",
        )
        if gpu_slots != get_param(params, "feat_gpu_slots", 2):
            set_param("feat_gpu_slots", gpu_slots, save=True)

        gpu_auto_tune = st.checkbox(
            "Auto-Tune GPU Slots",
            value=get_param(params, "feat_gpu_auto_tune", True),
            key="feat_gpu_auto_tune",
            help="Automatically cap slots per GPU based on free VRAM.",
        )
        if gpu_auto_tune != get_param(params, "feat_gpu_auto_tune", True):
            set_param("feat_gpu_auto_tune", str(gpu_auto_tune).lower(), save=True)

    st.divider()
    st.markdown("### CPU Parallelism")

    col3, col4 = st.columns(2)

    with col3:
        io_workers = st.number_input(
            "I/O Workers",
            min_value=1,
            max_value=16,
            value=get_param(params, "feat_io_workers", 4),
            key="feat_io_workers",
            help="Workers for loading data",
        )
        if io_workers != get_param(params, "feat_io_workers", 4):
            set_param("feat_io_workers", io_workers, save=True)

        compute_workers = st.number_input(
            "Compute Workers",
            min_value=1,
            max_value=32,
            value=get_param(params, "feat_compute_workers", 8),
            key="feat_compute_workers",
            help="Workers for CPU-based computations",
        )
        if compute_workers != get_param(params, "feat_compute_workers", 8):
            set_param("feat_compute_workers", compute_workers, save=True)

    with col4:
        chunk_size = st.number_input(
            "Chunk Size (objects)",
            min_value=100,
            max_value=10000,
            value=get_param(params, "feat_chunk_size", 1000),
            step=100,
            key="feat_chunk_size",
            help="Objects per processing chunk",
        )
        if chunk_size != get_param(params, "feat_chunk_size", 1000):
            set_param("feat_chunk_size", chunk_size, save=True)

        prefetch = st.number_input(
            "Prefetch Queue Size",
            min_value=1,
            max_value=128,
            value=get_param(params, "feat_prefetch", 16),
            key="feat_prefetch",
            help="Number of timepoints to prefetch",
        )
        if prefetch != get_param(params, "feat_prefetch", 16):
            set_param("feat_prefetch", prefetch, save=True)

    st.divider()
    st.markdown("### Memory Management")

    memory_limit = st.slider(
        "Memory Limit (GB)",
        min_value=1,
        max_value=128,
        value=get_param(params, "feat_memory_limit", 16),
        key="feat_memory_limit",
        help="Maximum RAM usage for feature extraction",
    )
    if memory_limit != get_param(params, "feat_memory_limit", 16):
        set_param("feat_memory_limit", memory_limit, save=True)


def run_features_action(params: dict):
    """Run feature extraction with current parameters."""
    import traceback

    from bfs2.api import run_features
    from bfs2.types import FeatureRequest

    from ..params import batch_update_params, reload_params_from_csv
    from ..widget_collectors import collect_features_widgets

    # Step 1: Collect all widget values from session_state and save to CSV atomically
    widget_values = collect_features_widgets()
    batch_update_params(widget_values, save=True)

    # Step 2: Reload params from CSV to get the freshly saved values
    params = reload_params_from_csv()

    project_root = Path(get_state("project_root", "project"))

    # Get input source (preprocessing directory)
    feat_input_source = get_param(params, "feat_input_source", "")
    if not feat_input_source:
        # Try to auto-detect
        available_preproc = scan_preprocessing_directories(project_root)
        if available_preproc:
            feat_input_source = available_preproc[-1][1]  # Use last (most processed)
        else:
            st.error("No preprocessing output found. Please run preprocessing first.")
            return

    raw_dir = project_root / feat_input_source
    if not raw_dir.exists():
        st.error(f"Input source directory not found: {raw_dir}")
        return

    st.info(f"Using input source: `{feat_input_source}/`")

    # Get selected masks
    masks_selected_str = get_param(params, "feat_masks_selected", "")
    if not masks_selected_str:
        # Try to auto-detect
        available_masks = scan_segmentation_outputs(project_root)
        if available_masks:
            masks_selected_str = available_masks[0][1]  # Use first available
        else:
            st.error("No segmentation outputs found. Please run segmentation first.")
            return

    # Validate masks directories exist — prefer indexed params, fallback to re-scan
    masks_count = int(get_param(params, "feat_masks_count", "0"))
    valid_masks = []
    if masks_count > 0:
        for idx in range(masks_count):
            dir_name = get_param(params, f"feat_mask_dir_{idx}", "")
            pattern = get_param(params, f"feat_mask_pattern_{idx}", "*.tif")
            label = get_param(params, f"feat_mask_label_{idx}", "nuclei")
            if dir_name and (project_root / dir_name).exists():
                valid_masks.append((dir_name, project_root / dir_name, pattern, label))
            elif dir_name:
                st.warning(f"Mask directory not found: {dir_name}")

    if not valid_masks:
        # Re-resolve from feat_masks_selected using scan_segmentation_outputs
        # Always try display-name matching first (handles single and multi-selection)
        available_outputs = scan_segmentation_outputs(project_root)
        avail_by_display = {disp: (dn, pat) for disp, dn, pat in available_outputs}
        avail_by_dir: dict[str, list[tuple[str, str]]] = {}
        for disp, dn, pat in available_outputs:
            avail_by_dir.setdefault(dn, []).append((disp, pat))

        # Parse selection: split on | if present, otherwise treat as single value
        if "|" in masks_selected_str:
            selected_items = [m.strip() for m in masks_selected_str.split("|") if m.strip()]
        else:
            selected_items = [masks_selected_str.strip()] if masks_selected_str.strip() else []

        for item in selected_items:
            if item in avail_by_display:
                # Match by display name (new format — single or multi-selection)
                dn, pattern = avail_by_display[item]
                mask_dir = project_root / dn
                if mask_dir.exists():
                    disp_lower = item.lower()
                    if "cell" in disp_lower and "nuclei" not in disp_lower:
                        label = "cell"
                    elif "cyto" in disp_lower:
                        label = "cyto"
                    else:
                        label = "nuclei"
                    valid_masks.append((dn, mask_dir, pattern, label))
                else:
                    st.warning(f"Mask directory not found: {dn}")
            elif item in avail_by_dir:
                # Match by directory name (legacy format)
                entries = avail_by_dir[item]
                disp, pattern = entries[0]
                mask_dir = project_root / item
                if mask_dir.exists():
                    disp_lower = disp.lower()
                    if "cell" in disp_lower and "nuclei" not in disp_lower:
                        label = "cell"
                    elif "cyto" in disp_lower:
                        label = "cyto"
                    else:
                        label = "nuclei"
                    valid_masks.append((item, mask_dir, pattern, label))
                else:
                    st.warning(f"Mask directory not found: {item}")
            elif (project_root / item).exists():
                # Direct directory path (legacy fallback)
                pattern = get_param(params, f"feat_mask_pattern_{item}", "*.tif")
                valid_masks.append((item, project_root / item, pattern, "nuclei"))
            else:
                st.warning(f"Mask directory not found: {item}")

    if not valid_masks:
        st.error("No valid mask directories found. Please run segmentation first.")
        return

    st.info(f"Using {len(valid_masks)} mask source(s): {', '.join([m[0] for m in valid_masks])}")

    # Check skip existing (account for input source prefix in filename)
    if get_param(params, "feat_skip_existing", False):
        features_dir = project_root / "features"
        output_format = get_param(params, "feature_output_format", "parquet")
        source_tag = f"_{feat_input_source}" if feat_input_source else ""
        # Check for any file matching the prefix (ignore timestamp)
        import glob as _glob

        pattern = str(features_dir / f"features{source_tag}*.{output_format}")
        if _glob.glob(pattern):
            st.warning("Feature output exists. Skipping (disable 'Skip if exists' to override)")
            return

    # Build measurements list
    measurements = []

    # Add basic metrics
    basic = get_param(params, "feat_basic_metrics", "voxels,int_mean,int_std")
    if basic:
        measurements.extend(basic.split(","))

    # Add position metrics
    position = get_param(params, "feat_position_metrics", "centroid,bbox")
    if position:
        measurements.extend(position.split(","))

    # Add shape metrics
    shape_basic = get_param(params, "feat_shape_basic", "volume,surface_area,sphericity")
    if shape_basic:
        measurements.extend(shape_basic.split(","))

    shape_adv = get_param(params, "feat_shape_advanced", "major_axis,minor_axis")
    if shape_adv:
        measurements.extend(shape_adv.split(","))

    # Get channels - use actual channel indices, not names
    if get_param(params, "feat_all_channels", True):
        # Auto-detect channels from raw directory
        import re

        detected_ch = set()
        if raw_dir.exists():
            for tif_file in raw_dir.rglob("*.tif"):
                match = re.search(r"_C(\d+)_", tif_file.name)
                if match:
                    detected_ch.add(int(match.group(1)))

        if detected_ch:
            channel_indices_str = ",".join(str(c) for c in sorted(detected_ch))
            channels = [get_param(params, f"ch{c}_name", f"Channel {c}") for c in sorted(detected_ch)]
        else:
            # Fallback: use channel_count from params
            ch_count = get_param(params, "channel_count", 1)
            if ch_count > 0:
                channel_indices_str = ",".join(str(i) for i in range(ch_count))
                channels = [get_param(params, f"ch{i}_name", f"Channel {i}") for i in range(ch_count)]
            else:
                channels = []
                channel_indices_str = "0"
    else:
        # Get the actual channel indices (not names)
        channel_indices_str = get_param(params, "feat_selected_channel_indices", "")
        channels_str = get_param(params, "feat_selected_channels", "")
        channels = channels_str.split(",") if channels_str else []

    st.info(
        f"Processing channels: {channels if channels else 'All'} (indices: {channel_indices_str if channel_indices_str else 'auto'})"
    )

    # Create progress tracking widgets
    progress_bar = st.progress(0)
    status_text = st.empty()
    output_container = st.container()

    # Create progress callback for real-time updates
    def progress_callback(stage: str, current: int, total: int, message: str = ""):
        try:
            if total > 0:
                progress_bar.progress(current / total)
            status_text.markdown(f"**{stage}: {message}** ({current}/{total})")
        except Exception:
            # Silently ignore Streamlit threading errors when using parallel workers
            print(f"[{stage}] {current}/{total} - {message}", flush=True)

    def output_callback(message: str):
        try:
            with output_container:
                st.text(message)
        except Exception:
            # Silently ignore Streamlit threading errors when using parallel workers
            print(message, flush=True)

    # For now, use the first mask directory (multi-mask support can be added later)
    # TODO: Loop over valid_masks for multi-compartment support
    primary_mask_dir = valid_masks[0][1]  # Path object
    primary_mask_pattern = valid_masks[0][2]  # Pattern string

    try:
        # Sanitize metric parameters to handle corrupted values from CSV
        valid_basic_metrics = ["voxels", "int_mean", "int_std", "int_min", "int_max", "int_sum", "min", "max"]
        valid_position_metrics = ["centroid", "bbox"]
        sanitized_basic = _parse_multiselect_default(
            get_param(params, "feat_basic_metrics", ""), valid_basic_metrics, "voxels,int_mean,int_std"
        )
        sanitized_position = _parse_multiselect_default(
            get_param(params, "feat_position_metrics", ""), valid_position_metrics, "centroid,bbox"
        )

        request = FeatureRequest(
            masks_dir=primary_mask_dir,  # Use selected masks directory
            raw_dir=raw_dir,  # Use selected input source
            channels=channels,
            output_dir=project_root,
            measurements=measurements,
            # Store selected masks info for multi-compartment processing
            compartments=[{"dir": m[0], "pattern": m[2], "label": m[3] or "nuclei"} for m in valid_masks],
            mask_pattern_nuclei=primary_mask_pattern,
            mask_pattern_nuclei_seg=primary_mask_pattern,
            mask_pattern_cyto=primary_mask_pattern,
            mask_pattern_cyto_seg=primary_mask_pattern,
            # Detailed measurement categories (sanitized)
            basic_metrics=",".join(sanitized_basic),
            position_metrics=",".join(sanitized_position),
            percentiles=get_param(params, "feat_percentiles", "p25,p50,p75"),
            shape_basic=get_param(params, "feat_shape_basic", "volume,surface_area,sphericity"),
            shape_advanced=get_param(params, "feat_shape_advanced", "major_axis,minor_axis"),
            # CellProfiler measurements
            cp_enabled=get_param(params, "feat_cp_enabled", False),
            cp_use_gpu=get_param(params, "cp_use_gpu", True),
            # Individual measurement enable flags from checkboxes
            cp_enable_intensity=get_param(params, "cp_enable_intensity", False),
            cp_enable_sizeshape=get_param(params, "cp_enable_sizeshape", False),
            cp_enable_texture=get_param(params, "cp_enable_texture", False),
            cp_enable_granularity=get_param(params, "cp_enable_granularity", False),
            cp_enable_neighbors=get_param(params, "cp_enable_neighbors", False),
            cp_enable_overlap=get_param(params, "cp_enable_overlap", False),
            cp_enable_zernike=get_param(params, "cp_enable_zernike", False),
            cp_enable_ferret=get_param(params, "cp_enable_ferret", False),
            cp_enable_radial_distribution=get_param(params, "cp_enable_radial_distribution", False),
            cp_enable_radial_zernikes=get_param(params, "cp_enable_radial_zernikes", False),
            # Colocalization enable flags
            cp_enable_pearson=get_param(params, "cp_enable_pearson", False),
            cp_enable_manders=get_param(params, "cp_enable_manders", False),
            cp_enable_costes=get_param(params, "cp_enable_costes", False),
            cp_enable_rwc=get_param(params, "cp_enable_rwc", False),
            # Legacy feature list strings
            cp_intensity=get_param(params, "feat_cp_intensity", "IntegratedIntensity,MeanIntensity,StdIntensity"),
            cp_areashape=get_param(params, "feat_cp_areashape", "Area,Perimeter,FormFactor"),
            cp_texture=get_param(params, "feat_cp_texture", ""),
            cp_neighbors=get_param(params, "feat_cp_neighbors", ""),
            # CellProfiler advanced parameters
            cp_texture_scale=get_param(params, "cp_texture_scales", "3"),
            cp_texture_gray_levels=get_param(params, "cp_texture_gray_levels", 256),
            cp_granularity_subsample=get_param(params, "cp_granularity_subsample", 0.25),
            cp_granularity_image_sample=get_param(params, "cp_granularity_image_sample", 0.25),
            cp_granularity_element_size=get_param(params, "cp_granularity_element_size", 10),
            cp_granularity_spectrum_length=get_param(params, "cp_granularity_spectrum_length", 16),
            cp_sizeshape_advanced=get_param(params, "cp_sizeshape_advanced", True),
            cp_sizeshape_new_features=get_param(params, "cp_sizeshape_new_features", True),
            cp_zernike_degree=get_param(params, "cp_zernike_degree", 9),
            # Radial distribution parameters
            cp_radial_scaled=get_param(params, "cp_radial_scaled", True),
            cp_radial_bin_count=get_param(params, "cp_radial_bin_count", 4),
            cp_radial_max_radius=get_param(params, "cp_radial_max_radius", 100),
            # Colocalization parameters
            cp_coloc_threshold=get_param(params, "cp_coloc_threshold", 15),
            # Neighbor configuration
            cp_neighbor_distance_method=get_param(params, "cp_neighbor_distance_method", "Adjacent (touching)"),
            cp_neighbor_expand_distance=get_param(params, "cp_neighbor_expand_distance", 5),
            cp_neighbor_mask_path=get_param(params, "cp_neighbor_mask_path", ""),
            cp_neighbor_mask_pattern=get_param(params, "cp_neighbor_mask_pattern", ""),
            # Additional measurements
            calc_neighbors=get_param(params, "feat_neighbors", False),
            n_neighbors=get_param(params, "feat_n_neighbors", 5),
            calc_radial=get_param(params, "feat_radial", False),
            n_rings=get_param(params, "feat_n_rings", 5),
            # Channel settings
            all_channels=get_param(params, "feat_all_channels", True),
            selected_channels=get_param(params, "feat_selected_channels", ""),
            selected_channel_indices=get_param(params, "feat_selected_channel_indices", ""),
            normalize_channel=get_param(params, "feat_normalize_channel", True),
            channel_prefix=get_param(params, "feat_channel_prefix", True),
            # Timepoint range
            all_timepoints=get_param(params, "feat_all_timepoints", True),
            start_timepoint=get_param(params, "feat_start_tp", 0),
            end_timepoint=get_param(params, "feat_end_tp", -1),
            timepoint_step=get_param(params, "feat_tp_step", 1),
            # Physical calibration
            voxel_xy_um=get_param(params, "voxel_xy_um", None),
            voxel_z_um=get_param(params, "voxel_z_um", None),
            physical_units=get_param(params, "feat_physical_units", True),
            # Processing options
            use_gpu=get_param(params, "feature_use_gpu", True),
            gpu_device=_parse_primary_gpu(get_param(params, "feat_gpu_device", "0")),
            gpu_devices=_parse_gpu_devices(get_param(params, "feat_gpu_device", "0")),
            gpu_slots_per_device=get_param(params, "feat_gpu_slots", 2),
            gpu_auto_tune=get_param(params, "feat_gpu_auto_tune", True),
            gpu_batch_size=get_param(params, "feat_gpu_batch", 10000),
            clear_cache=get_param(params, "feat_clear_cache", True),
            batch_size=get_param(params, "feat_chunk_size", 1000),
            io_workers=get_param(params, "feat_io_workers", 4),
            compute_workers=get_param(params, "feat_compute_workers", 8),
            chunk_size=get_param(params, "feat_chunk_size", 1000),
            prefetch=get_param(params, "feat_prefetch", 16),
            memory_limit_gb=get_param(params, "feat_memory_limit", 16),
            # Output options
            output_format=get_param(params, "feature_output_format", "parquet"),
            csv_compression=get_param(params, "feat_csv_compression", "none"),
            split_by_timepoint=get_param(params, "feat_split_tp", False),
            include_metadata=get_param(params, "feat_include_meta", True),
            # Filename options
            input_source=feat_input_source,
            add_timestamp=get_param(params, "feat_output_add_timestamp", False),
        )

        status_text.markdown("**Starting feature extraction...**")

        result = run_features(
            request,
            progress_callback=progress_callback,
            output_callback=output_callback,
        )

        progress_bar.progress(1.0)

        if result.success:
            status_text.markdown("**Feature extraction complete!**")
            st.success(f"Feature extraction complete! {result.num_objects} objects, {result.num_features} features")
            set_state("features_result", result.to_dict())
            add_completed_stage("features")
        else:
            status_text.markdown("**Feature extraction failed**")
            st.error(f"Feature extraction failed: {result.error_message}")

    except Exception as e:
        from bfs2.utils.stop_flag import StopProcessing, clear_stop

        progress_bar.progress(1.0)

        # Handle user-requested stop gracefully
        if isinstance(e, StopProcessing):
            status_text.markdown("**Processing stopped by user**")
            st.warning("Feature extraction stopped by user request. Partial results may be available.")
            clear_stop(project_root)
            return

        status_text.markdown("**Feature extraction error**")
        st.error(f"Feature extraction error: {e}")
        with st.expander("Error details"):
            st.code(traceback.format_exc())
        clear_stop(project_root)  # Clear stop flag on error too
