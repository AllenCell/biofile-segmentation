"""
Features Page for BFS2 Streamlit UI.

Handles GPU-accelerated feature extraction with CellProfiler measurements,
parallelism controls, and comprehensive measurement options.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from bfs2.adapters import params_to_feature_request
from bfs2.config.params_io import deserialize_mask_sets, serialize_mask_sets
from bfs2.types import FeatureRequest
from bfs2.utils.channel_naming import CHANNEL_REGEX_LAST_RE, parse_channel_index
from bfs2.utils.gpu_scheduler import detect_gpus as _detect_gpus

from ..assistant_panel import pressed_by_assistant
from ..background_jobs import JobState
from ..params import get_param, get_params, set_param
from ..perf_helpers import dir_mtime_token, scan_channel_indices
from ..stage_jobs import active_job, attach_to_job, render_job_panel, start_or_attach, stop_active_job
from ..state import (
    add_completed_stage,
    get_state,
    is_stage_completed,
    note_stage_skipped,
    restore_completed_stages_from_disk,
    set_state,
)
from ..state_manager import sm
from ..ui_kit import advanced_expander, page_header, run_bar, section, subsection


def _detect_all_gpu_ids() -> list[int]:
    """Auto-detect all available CUDA GPU device IDs."""
    try:
        import torch

        if torch.cuda.is_available():
            return list(range(torch.cuda.device_count()))
    except Exception:
        pass
    return [0]


def _parse_primary_gpu(gpu_device_param: str | int) -> int:
    """Extract the first GPU device ID from a comma-separated string or int."""
    s = str(gpu_device_param).strip()
    if s.lower() == "auto":
        return _detect_all_gpu_ids()[0]
    for part in s.split(","):
        part = part.strip()
        if part.isdigit():
            return int(part)
    return 0


def _parse_gpu_devices(gpu_device_param: str | int) -> list[int]:
    """Extract GPU device IDs from comma-separated string or int."""
    if isinstance(gpu_device_param, str) and gpu_device_param.strip().lower() == "auto":
        return _detect_all_gpu_ids()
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


def _get_expected_input_sources(params: dict) -> list[tuple[str, str]]:
    """Build expected preprocessing output sources from enabled pipeline stages.

    Returns (display_name, relative_path) tuples for outputs that would be
    produced by the current preprocessing configuration, regardless of whether
    they exist on disk yet.
    """
    sources: list[tuple[str, str]] = []

    # Always include Raw
    sources.append(("Raw", "preprocessed/Raw"))

    # Black reference
    br_enabled = str(get_param(params, "blackref_enabled", "false")).lower() == "true"
    br_mode = get_param(params, "blackref_mode", "offset")

    if br_enabled:
        if br_mode == "image":
            base = "BROffsetCorrected"
            base_display = "Black Ref Subtracted"
        else:
            base = "FixedOffsetCorrected"
            base_display = "Fixed Offset Corrected"
        sources.append((base_display, f"preprocessed/{base}"))
    else:
        base = "Raw"
        base_display = "Raw"

    # Z-attenuation
    zatt_enabled = str(get_param(params, "zatt_enabled", "false")).lower() == "true"
    if zatt_enabled and base != "Raw":
        zatt_name = f"{base}_AttenuationCorrected"
        sources.append((f"{base_display} + Attenuation", f"preprocessed/{zatt_name}"))

    # Denoise
    denoise_enabled = str(get_param(params, "denoise_enabled", "false")).lower() == "true"
    if denoise_enabled:
        denoise_base = base if not zatt_enabled else f"{base}_AttenuationCorrected"
        sources.append((f"{denoise_base} Denoised", f"preprocessed/{denoise_base}_Denoised"))

    # Label-free prediction
    lf_enabled = str(get_param(params, "label_free_enabled", "false")).lower() == "true"
    if lf_enabled:
        sources.append(("Label-Free Prediction", "preprocessed/LabelFree"))

    # Crop variants
    crop_enabled = str(get_param(params, "crop_enabled", "false")).lower() == "true"
    if crop_enabled:
        # Add cropped versions of all non-Raw sources
        crop_sources = []
        for display, path in sources:
            if "Crop" not in path and path != "preprocessed/LabelFree":
                crop_sources.append((f"{display} (Cropped)", f"{path}_Crop"))
        sources.extend(crop_sources)

    return sources


# Greedy-prefixed form: scan_channel_indices calls .search(), which would
# otherwise keep the FIRST token and disagree with parse_channel_index.
_CHANNEL_FILENAME_RE = CHANNEL_REGEX_LAST_RE


@st.cache_data(ttl=30, show_spinner=False)
def _cached_scan_channel_indices(source_dir: str, mtime_token: int) -> set[int]:
    """Cached per-directory channel-index scan (U14).

    ``_detect_channel_indices`` previously ``rglob``-ed every TIFF on every
    render. This wraps the pure scan in a 30s TTL cache keyed on the directory
    and a cheap mtime token so the recursive walk runs at most once per change
    (or every 30s).
    """
    return scan_channel_indices(source_dir, _CHANNEL_FILENAME_RE)


def _resolve_lf_channel_indices(params: dict) -> tuple[int | None, int | None]:
    """Return the virtual channel indices for label-free (nuclei, cell).

    Each element is ``None`` when the corresponding LF model is not configured.
    Explicit ``lf_nuclei_channel_index`` / ``lf_cell_channel_index`` params take
    priority; otherwise the canonical defaults
    (``channel_count`` for nuclei, ``channel_count + 1`` for cell) are used,
    gated on the model name appearing in ``label_free_models``.

    Each model is resolved independently so a partial config (e.g. nuclei
    explicit, cell from default) still surfaces both channels.
    """
    channel_count = int(get_param(params, "channel_count", 0) or 0)
    # Default to empty (not "nuclei") so projects without LF configured don't get
    # phantom LF channel assignments. _detect_channel_indices already gates the
    # LF branch on the source path containing "LabelFree", so an empty default
    # here is correct.
    models = str(get_param(params, "label_free_models", "") or "").lower()
    lf_nuclei_raw = str(get_param(params, "lf_nuclei_channel_index", "") or "").strip()
    lf_cell_raw = str(get_param(params, "lf_cell_channel_index", "") or "").strip()

    if lf_nuclei_raw.isdigit():
        nuclei_idx: int | None = int(lf_nuclei_raw)
    elif "nuclei" in models:
        nuclei_idx = channel_count
    else:
        nuclei_idx = None

    if lf_cell_raw.isdigit():
        cell_idx: int | None = int(lf_cell_raw)
    elif "cell" in models:
        cell_idx = channel_count + 1
    else:
        cell_idx = None

    return nuclei_idx, cell_idx


def _detect_channel_indices(
    project_root: Path,
    sources: list[str],
    params: dict,
) -> set[int]:
    """Return the union of channel indices across the given source dirs.

    For each source in ``sources`` (project-relative paths like
    ``"preprocessed/LabelFree_Crop"``), scans the directory for ``.tif`` /
    ``.tiff`` files matching ``_C<digits>_`` and adds the captured indices.

    When a source directory does not yet exist (pipeline configured but not run),
    falls back to the expected indices implied by params:

    * Real-channel sources contribute ``range(channel_count)``.
    * LabelFree sources contribute the LF virtual indices resolved by
      :func:`_resolve_lf_channel_indices`.
    """
    indices: set[int] = set()
    channel_count = int(get_param(params, "channel_count", 0) or 0)

    for source in sources:
        if not source:
            continue
        source_dir = project_root / source
        if source_dir.exists():
            found = _cached_scan_channel_indices(str(source_dir), dir_mtime_token(source_dir))
            if found:
                indices.update(found)
                continue
        # Pending or empty source: fall back to expected indices.
        if "LabelFree" in source:
            nuclei_idx, cell_idx = _resolve_lf_channel_indices(params)
            if nuclei_idx is not None:
                indices.add(nuclei_idx)
            if cell_idx is not None:
                indices.add(cell_idx)
        elif channel_count > 0:
            indices.update(range(channel_count))

    return indices


def _resolve_channel_display_name(idx: int, params: dict) -> str:
    """Map a channel index to a human-readable label, handling LF virtual indices.

    Resolves LF indices via :func:`_resolve_lf_channel_indices` so that channels
    inferred from ``label_free_models`` defaults still get their friendly name
    (not just channels backed by explicit ``lf_*_channel_index`` params).
    """
    nuclei_idx, cell_idx = _resolve_lf_channel_indices(params)
    if nuclei_idx is not None and idx == nuclei_idx:
        return f"Label-Free Nuclei (C{idx})"
    if cell_idx is not None and idx == cell_idx:
        return f"Label-Free Cell (C{idx})"
    return str(get_param(params, f"ch{idx}_name", f"Channel {idx}"))


def _get_expected_mask_types(params: dict) -> list[tuple[str, str, str]]:
    """Build expected segmentation mask types from enabled pipeline config.

    Returns (display_name, dir_name_hint, pattern) tuples for mask outputs
    that would be produced by the current segmentation configuration.
    """
    masks: list[tuple[str, str, str]] = []

    run_nuclei = str(get_param(params, "seg_run_nuclei", "true")).lower() == "true"
    run_cyto = str(get_param(params, "seg_run_cyto", "false")).lower() == "true"
    lf_enabled = str(get_param(params, "label_free_enabled", "false")).lower() == "true"

    nuclei_src = get_param(params, "seg_nuclei_input_source", "")
    cell_src = get_param(params, "seg_cell_input_source", "")

    if run_nuclei:
        masks.append(("Nuclei masks", "nuclei_seg", "*_cp_masks.tif"))
        if lf_enabled or "label" in str(nuclei_src).lower() or "lf" in str(nuclei_src).lower():
            masks.append(("Label-free Nuclei masks", "lf_nuclei_seg", "*_cp_masks.tif"))

    if run_cyto:
        masks.append(("Cell masks", "cell_seg", "*_cp_masks.tif"))
        if lf_enabled or "label" in str(cell_src).lower() or "lf" in str(cell_src).lower():
            masks.append(("Label-free Cell masks", "lf_cell_seg", "*_cp_masks.tif"))

    return masks


def scan_preprocessing_directories(project_root: Path) -> list[tuple[str, str]]:
    """
    Scan project_root/preprocessed/ for existing preprocessing output directories.

    Returns list of (human_readable_name, relative_path) tuples.
    Only includes directories that actually exist and have content.

    Structure: preprocessed/{preprocessing_type}/{scene_folders}/
    """
    preproc_dirs: list[tuple[str, str]] = []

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
        "Raw_AttenuationCorrected": "Raw + Attenuation",
        "Raw_AttenuationCorrected_Denoised": "Raw + Attenuation + Denoised",
        "Raw_AttenuationCorrected_Crop": "Raw + Attenuation (Cropped)",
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

    seg_outputs = []

    # Get channel indices from params to distinguish nuclei vs cell masks
    params = get_params()
    nuclei_channel = get_param(params, "nuclei_channel_index", "")
    cyto_channel = get_param(params, "cyto_channel_index", "")
    # Label-free virtual channel indices (higher than real channels, e.g. C2, C3)
    lf_nuclei_channel = get_param(params, "lf_nuclei_channel_index", "")
    lf_cell_channel = get_param(params, "lf_cell_channel_index", "")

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
                channel_masks: dict[str, list[Path]] = {}
                for mask_file in mask_files:
                    parsed_idx = parse_channel_index(mask_file.name)
                    if parsed_idx is not None:
                        ch_idx = str(parsed_idx)
                        if ch_idx not in channel_masks:
                            channel_masks[ch_idx] = []
                        channel_masks[ch_idx].append(mask_file)

                # Determine which channel indices to use for this folder.
                # LabelFree folders use virtual channel indices (lf_nuclei/lf_cell),
                # while fluorescent folders use the standard nuclei/cyto indices.
                is_label_free = "labelfree" in dir_name.lower()
                nuclei_ch = str(nuclei_channel) if nuclei_channel != "" else "0"
                cyto_ch = str(cyto_channel) if cyto_channel != "" else None
                if is_label_free:
                    if lf_nuclei_channel:
                        nuclei_ch = str(lf_nuclei_channel)
                    if lf_cell_channel:
                        cyto_ch = str(lf_cell_channel)

                # Add nuclei masks (matching channel index)
                if nuclei_ch in channel_masks:
                    seg_outputs.append(
                        (
                            f"Nuclei Segmentation - {seg_method}{display_suffix} [{preproc_clean}]",
                            f"segmented/{dir_name}",
                            f"*_C{nuclei_ch}_*_cp_masks*.tif",
                        )
                    )

                # Add cell/cyto masks (matching channel index)
                if cyto_ch and cyto_ch in channel_masks:
                    seg_outputs.append(
                        (
                            f"Cell Segmentation - {seg_method}{display_suffix} [{preproc_clean}]",
                            f"segmented/{dir_name}",
                            f"*_C{cyto_ch}_*_cp_masks*.tif",
                        )
                    )

                # If no channel indices matched, show all found channels
                matched_chs = {nuclei_ch, cyto_ch} if cyto_ch else {nuclei_ch}
                if not (matched_chs & set(channel_masks.keys())):
                    for ch_idx in sorted(channel_masks.keys()):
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
    page_header("Features", "Extract per-object measurements from the segmentation masks.")

    params = get_params()
    project_root = Path(get_state("project_root", "project"))

    # Check prerequisites - check both session state and disk
    seg_complete = is_stage_completed("segmentation")

    # Also check if segmentation output exists on disk
    segmented_dir = project_root / "segmented"
    has_segmentation = segmented_dir.exists() and any(segmented_dir.rglob("*_cp_masks*.tif"))

    can_run = True
    if not seg_complete and not has_segmentation:
        st.warning("Please run segmentation first (Segment tab). Feature extraction requires segmentation masks.")
        can_run = False

        # Provide button to scan for existing data
        if st.button("Scan Project for Existing Data", key="scan_project_feat") or pressed_by_assistant(
            "scan_project_feat"
        ):
            restore_completed_stages_from_disk(project_root)
            st.rerun()
    elif has_segmentation and not seg_complete:
        add_completed_stage("segmentation", save_to_csv=True)
        st.info("Detected existing segmentation masks.")
        st.success("Segmentation complete - ready for feature extraction")
    else:
        st.success("Segmentation complete - ready for feature extraction")

    # Create tabs for organized settings
    tabs = st.tabs(
        ["Measurements", "Channels", "Embeddings", "Timepoint Range", "Output Settings", "Performance"],
        # Keyed, so the Claude assistant can open the tab of a setting it changes.
        key="features_tab",
        on_change="rerun",
    )

    # ==================== MEASUREMENTS ====================
    with tabs[0]:
        render_measurements_tab(params)

    # ==================== CHANNELS ====================
    with tabs[1]:
        render_channels_tab(params)

    # ==================== EMBEDDINGS ====================
    with tabs[2]:
        render_embeddings_tab(params, project_root)

    # ==================== TIMEPOINT RANGE ====================
    with tabs[3]:
        render_timepoint_tab(params)

    # ==================== OUTPUT SETTINGS ====================
    with tabs[4]:
        render_output_tab(params)

    # ==================== PERFORMANCE ====================
    with tabs[5]:
        render_performance_tab(params)

    # ==================== RUN BUTTON ====================
    st.divider()

    render_job_panel("features", project_root, label="feature extraction")

    bar = run_bar(
        "run_feat",
        run_label="Save & Run Features",
        save_key="save_params_feat",
        save_label="Save Parameters",
        stop_key="stop_feat",
        stop_label="Stop Processing",
        run_disabled=not can_run,
    )

    if bar.save:
        from ..params import save_params_csv_simple

        save_params_csv_simple()
        st.success("Parameters saved")

    if bar.run:
        from bfs2.utils.stop_flag import clear_stop

        from ..params import save_params_csv_simple

        if active_job("features", project_root) is not None:
            st.warning("Feature extraction is already running for this project; its progress is shown above.")
        else:
            save_params_csv_simple()
            # Clear any stale stop flag before starting
            clear_stop(project_root)
            run_features_action(params)

    if bar.stop:
        from bfs2.utils.stop_flag import request_stop

        request_stop(project_root)
        stop_active_job("features", project_root)
        st.warning("Stop requested - processing will stop after current task completes")

    with advanced_expander():
        col_skip, col_debug = st.columns(2)

        with col_skip:
            sm.checkbox(
                "Skip if exists",
                "feat_skip_if_exists",
                default=False,
                help="Skip if feature output already exists",
            )

        with col_debug:
            sm.checkbox(
                "Debug Mode",
                "feat_debug",
                default=False,
                help="Save intermediate outputs for debugging",
            )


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
    section("GPU Basic Measurements (Fast)")
    st.caption("Fast per-object statistics computed directly on GPU using CuPy bincount operations")

    sm.checkbox(
        "Enable GPU Basic Measurements",
        "feat_gpu_basic_enabled",
        default=True,
        help="Fast intensity statistics and position metrics computed via CuPy",
    )

    if sm.get("feat_gpu_basic_enabled"):
        col1, col2 = st.columns(2)

        with col1:
            # Basic GPU measurements - only intensity stats
            basic_options = ["voxels", "int_mean", "int_std", "int_min", "int_max", "int_sum"]
            sm.multiselect(
                "Intensity Statistics",
                "feat_basic_metrics",
                options=basic_options,
                default=["voxels", "int_mean", "int_std"],
                help="Fast intensity statistics: voxel count, mean/std/min/max/sum intensity",
            )

        with col2:
            # Position metrics
            position_options = ["centroid", "bbox"]
            sm.multiselect(
                "Position Metrics",
                "feat_position_metrics",
                options=position_options,
                default=["centroid", "bbox"],
                help="centroid: intensity-weighted center (Z,Y,X). bbox: bounding box min/max coordinates",
            )

    st.divider()
    section("CellProfiler Measurements")
    st.caption(
        "CellProfiler-compatible measurements using cp_measure package. "
        "All shape, texture, and advanced intensity metrics require this."
    )

    sm.checkbox(
        "Enable CellProfiler Measurements",
        "feat_cp_enabled",
        default=False,
        help="Required for shape metrics, texture, granularity, and advanced intensity features",
    )

    if sm.get("feat_cp_enabled"):
        # GPU acceleration option
        col_gpu1, col_gpu2 = st.columns(2)
        with col_gpu1:
            sm.checkbox(
                "Use GPU Acceleration (CuPy)",
                "cp_use_gpu",
                default=True,
                help="Use GPU-accelerated cp_measure functions. Disable if GPU memory issues occur.",
            )

        # ================== INTENSITY MEASUREMENTS ==================
        subsection("Intensity Measurements")

        col_i1, col_i2 = st.columns(2)

        with col_i1:
            sm.checkbox(
                "Intensity Statistics",
                "cp_enable_intensity",
                default=True,
                help="Mean, StdDev, Integrated, Min, Max, Edge intensity + Quartiles (25%, 50%, 75%)",
            )

        with col_i2:
            sm.checkbox(
                "Radial Distribution",
                "cp_enable_radial_distribution",
                default=False,
                help="Intensity distribution in concentric rings from center to edge",
            )

        # ================== SIZE & SHAPE MEASUREMENTS ==================
        subsection("Size & Shape Measurements")

        col_s1, col_s2, col_s3, col_s4 = st.columns(4)

        with col_s1:
            sm.checkbox(
                "Size & Shape",
                "cp_enable_sizeshape",
                default=True,
                help="Area, Perimeter, Eccentricity, Solidity, Extent, FormFactor, Compactness, Euler#, Axes",
            )

        with col_s2:
            sm.checkbox(
                "Zernike Moments",
                "cp_enable_zernike",
                default=False,
                help="Zernike polynomial shape descriptors (rotation-invariant shape features)",
            )

        with col_s3:
            sm.checkbox(
                "Feret Diameter",
                "cp_enable_ferret",
                default=False,
                help="Min/Max caliper diameter via convex hull",
            )

        with col_s4:
            sm.checkbox(
                "Radial Zernikes",
                "cp_enable_radial_zernikes",
                default=False,
                help="Zernike descriptors of intensity distribution pattern",
            )

        # ================== TEXTURE MEASUREMENTS ==================
        subsection("Texture Measurements")

        col_t1, col_t2 = st.columns(2)

        with col_t1:
            sm.checkbox(
                "Haralick Texture (GLCM)",
                "cp_enable_texture",
                default=False,
                help="Gray Level Co-occurrence Matrix features: ASM, Contrast, Correlation, Entropy, etc. SLOW.",
            )

        with col_t2:
            sm.checkbox(
                "Granularity Spectrum",
                "cp_enable_granularity",
                default=False,
                help="Morphological opening spectrum - measures texture size distribution",
            )

        # ================== NEIGHBOR MEASUREMENTS ==================
        subsection("Neighbor & Spatial Measurements")
        st.caption("Measures relationships between objects based on touching/proximity")

        col_n1, col_n2 = st.columns(2)

        with col_n1:
            sm.checkbox(
                "Neighbors (Touching)",
                "cp_enable_neighbors",
                default=False,
                help="Number of touching neighbors, percent touching, distances to 1st/2nd closest",
            )

        with col_n2:
            sm.checkbox(
                "Object Overlap",
                "cp_enable_overlap",
                default=False,
                help="Overlap metrics between two mask sets (e.g., nuclei vs cytoplasm)",
            )

        # Neighbor configuration - only show when neighbors enabled
        if sm.get("cp_enable_neighbors") or sm.get("cp_enable_overlap"):
            subsection("Neighbor/Overlap Configuration")
            neighbor_col1, neighbor_col2 = st.columns(2)

            with neighbor_col1:
                # Static mask type options — configurable before processing runs.
                # Actual mask paths are resolved at runtime by the features engine.
                mask_type_options = ["Cell", "Nuclei", "Same as primary"]

                sm.selectbox(
                    "Neighbor Detection Mask",
                    "cp_neighbor_mask",
                    options=mask_type_options,
                    default="Cell",
                    help="Which mask determines if objects are 'neighbors'. "
                    "Use 'Cell' for cell/cytoplasm masks (touching cells = neighbors), "
                    "'Nuclei' for nuclei masks, or 'Same as primary' to reuse the primary feature mask.",
                )
                neighbor_mask = sm.get("cp_neighbor_mask")

                # If processed outputs exist, resolve path/pattern now for display
                project_root = Path(get_state("project_root", "project"))
                available_seg_outputs = scan_segmentation_outputs(project_root)
                if neighbor_mask != "Same as primary" and available_seg_outputs:
                    match_key = neighbor_mask.lower()
                    matched = False
                    for display, seg_path, seg_pattern in available_seg_outputs:
                        if match_key in display.lower():
                            set_param("cp_neighbor_mask_path", seg_path, save=True)
                            set_param("cp_neighbor_mask_pattern", seg_pattern, save=True)
                            matched = True
                            break
                    if not matched:
                        set_param("cp_neighbor_mask_path", "", save=True)
                        set_param("cp_neighbor_mask_pattern", "", save=True)
                else:
                    set_param("cp_neighbor_mask_path", "", save=True)
                    set_param("cp_neighbor_mask_pattern", "", save=True)

            with neighbor_col2:
                distance_options = ["Adjacent (touching)", "Expand by pixels", "Within distance"]

                sm.selectbox(
                    "Neighbor Distance Method",
                    "cp_neighbor_distance_method",
                    options=distance_options,
                    default="Adjacent (touching)",
                    help="How to determine neighbors: touching, expanded masks, or centroid distance",
                )
                neighbor_distance = sm.get("cp_neighbor_distance_method")

                if "Expand" in str(neighbor_distance) or "Within" in str(neighbor_distance):
                    sm.number_input(
                        "Distance (pixels)",
                        "cp_neighbor_expand_distance",
                        default=5,
                        min_value=1,
                        max_value=50,
                        help="Pixels to expand masks or max centroid distance",
                    )

        # ================== COLOCALIZATION ==================
        subsection("Colocalization (requires 2+ channels)")
        st.caption("Measures correlation between intensity patterns in different channels")

        col_c1, col_c2, col_c3, col_c4, col_c5 = st.columns(5)

        with col_c1:
            sm.checkbox(
                "Pearson",
                "cp_enable_pearson",
                default=False,
                help="Pearson correlation coefficient between channels",
            )

        with col_c2:
            sm.checkbox(
                "Manders M1/M2",
                "cp_enable_manders",
                default=False,
                help="Manders colocalization coefficients - fraction of signal overlap",
            )

        with col_c3:
            sm.checkbox(
                "Costes",
                "cp_enable_costes",
                default=False,
                help="Costes automatic threshold correlation",
            )

        with col_c4:
            sm.checkbox(
                "RWC",
                "cp_enable_rwc",
                default=False,
                help="Rank Weighted Colocalization - intensity-weighted overlap",
            )

        with col_c5:
            sm.checkbox(
                "Overlap",
                "cp_enable_coloc_overlap",
                default=False,
                help="Overlap coefficient and K1/K2 between the two channels' intensities",
            )
        st.caption("Measured for the first two selected channels, e.g. columns ending _C0xC1_nuclei")

        # ================== ADVANCED PARAMETERS ==================
        with advanced_expander("Advanced CP Parameters"):
            # Texture parameters
            if sm.get("cp_enable_texture"):
                subsection("Texture Parameters")
                tex_col1, tex_col2 = st.columns(2)

                with tex_col1:
                    sm.text_input(
                        "Texture Scales (comma-separated)",
                        "cp_texture_scales",
                        default="3",
                        help="Distance scales for co-occurrence matrix (e.g., '2,3,4,5')",
                    )

                with tex_col2:
                    sm.number_input(
                        "Gray Levels",
                        "cp_texture_gray_levels",
                        default=256,
                        min_value=2,
                        max_value=256,
                        help="Number of gray levels for texture quantization",
                    )

            # Granularity parameters
            if sm.get("cp_enable_granularity"):
                subsection("Granularity Parameters")
                gran_col1, gran_col2 = st.columns(2)

                with gran_col1:
                    sm.slider(
                        "Subsampling Factor",
                        "cp_granularity_subsample",
                        default=0.25,
                        min_value=0.1,
                        max_value=1.0,
                        step=0.05,
                        help="Subsampling for granularity calculation",
                    )

                    sm.number_input(
                        "Element Size",
                        "cp_granularity_element_size",
                        default=10,
                        min_value=1,
                        max_value=50,
                        help="Structuring element radius",
                    )

                with gran_col2:
                    sm.number_input(
                        "Spectrum Length",
                        "cp_granularity_spectrum_length",
                        default=16,
                        min_value=1,
                        max_value=64,
                        help="Number of granularity bins",
                    )

            # Zernike parameters
            if sm.get("cp_enable_zernike") or sm.get("cp_enable_radial_zernikes"):
                subsection("Zernike Parameters")
                zern_col1, zern_col2 = st.columns(2)
                with zern_col1:
                    sm.number_input(
                        "Zernike Degree",
                        "cp_zernike_degree",
                        default=9,
                        min_value=1,
                        max_value=20,
                        help="Maximum Zernike polynomial degree",
                    )
                with zern_col2:
                    sm.selectbox(
                        "3D Zernike Mode",
                        "cp_zernike_3d_mode",
                        options=["projections", "full3d"],
                        default="projections",
                        help="projections: 2D Zernike on XY/YZ/XZ max-projections (fast). "
                        "full3d: true 3D Zernike moments using spherical harmonics (GPU only, more descriptive).",
                    )

            # Radial distribution parameters
            if sm.get("cp_enable_radial_distribution"):
                subsection("Radial Distribution Parameters")
                rad_col1, rad_col2 = st.columns(2)

                with rad_col1:
                    sm.number_input(
                        "Number of Radial Bins",
                        "cp_radial_bin_count",
                        default=4,
                        min_value=2,
                        max_value=20,
                        help="Number of concentric rings from center to edge",
                    )

                with rad_col2:
                    sm.checkbox(
                        "Scale to Object Size",
                        "cp_radial_scaled",
                        default=True,
                        help="Scale bins to each object's size",
                    )

            # Size/shape parameters
            subsection("Size/Shape Parameters")
            shape_col1, shape_col2 = st.columns(2)

            with shape_col1:
                sm.checkbox(
                    "Calculate Advanced Moments",
                    "cp_sizeshape_advanced",
                    default=True,
                    help="Calculate advanced moment-based features (Hu moments, etc.)",
                )

            with shape_col2:
                sm.checkbox(
                    "Include cp_measure New Features",
                    "cp_sizeshape_new_features",
                    default=True,
                    help="Include shape features from cp_measure that are not in CellProfiler 4: "
                    "additional regionprops from newer scikit-image (inertia tensor, "
                    "intensity weighted moments, etc.)",
                )

            # Colocalization parameters
            if (
                sm.get("cp_enable_pearson")
                or sm.get("cp_enable_manders")
                or sm.get("cp_enable_costes")
                or sm.get("cp_enable_rwc")
                or sm.get("cp_enable_coloc_overlap")
            ):
                subsection("Colocalization Parameters")
                sm.number_input(
                    "Threshold Percentile",
                    "cp_coloc_threshold",
                    default=15,
                    min_value=0,
                    max_value=100,
                    help="Threshold percentile for Manders/RWC/Overlap",
                )


def render_channels_tab(params: dict):
    """Render input source, channel selection, and mask selection tab."""
    project_root = Path(get_state("project_root", "project"))

    # Check if crop is enabled
    crop_enabled = get_param(params, "crop_enabled", False)
    if crop_enabled:
        st.info("3D bounding box crop is enabled - showing cropped outputs")

    # ==================== INPUT SOURCE SELECTION ====================
    section("Input Source")
    st.caption("Select which preprocessing output to use as input for feature extraction")

    available_preproc_dirs = scan_preprocessing_directories(project_root)

    # Build options from enabled preprocessing stages so pipeline can be
    # configured before results exist. Existing outputs are shown as-is;
    # expected outputs from enabled stages are added if not already present.
    expected_sources = _get_expected_input_sources(params)
    existing_options = {dir_name for _, dir_name in available_preproc_dirs}

    # Merge: existing first, then expected that don't exist yet
    merged = list(available_preproc_dirs)
    for display, dir_name in expected_sources:
        if dir_name not in existing_options:
            merged.append((f"{display} (pending)", dir_name))

    if not merged:
        feat_input_source_options = ["Raw"]
        feat_input_source_display = ["Raw"]
    else:
        feat_input_source_display = [display for display, _ in merged]
        feat_input_source_options = [dir_name for _, dir_name in merged]

    # Get current selection from params (pipe-delimited for multi-select; comma/single for legacy)
    current_feat_input_raw = get_param(params, "feat_input_source", "")
    if "|" in current_feat_input_raw:
        current_feat_inputs = [s.strip() for s in current_feat_input_raw.split("|") if s.strip()]
    elif current_feat_input_raw:
        current_feat_inputs = [current_feat_input_raw.strip()]
    else:
        current_feat_inputs = []

    # Handle empty or "Auto" selection
    if not current_feat_inputs or current_feat_inputs == ["Auto (use latest preprocessing)"]:
        if available_preproc_dirs:
            # If crop is enabled, prefer cropped version; otherwise use last (most processed)
            if crop_enabled:
                cropped_options = [opt for opt in feat_input_source_options if "_Crop" in opt or "Crop" in opt]
                if cropped_options:
                    current_feat_inputs = [cropped_options[-1]]
                else:
                    current_feat_inputs = [feat_input_source_options[-1]]
            else:
                non_cropped = [opt for opt in feat_input_source_options if "_Crop" not in opt and "Crop" not in opt]
                if non_cropped:
                    current_feat_inputs = [non_cropped[-1]]
                else:
                    current_feat_inputs = [feat_input_source_options[-1]]

    # Map current dir_name selections to display labels for multiselect default
    dir_to_display = {dn: disp for disp, dn in zip(feat_input_source_display, feat_input_source_options, strict=False)}
    default_displays = [dir_to_display[dn] for dn in current_feat_inputs if dn in dir_to_display]
    # If saved selection no longer matches available options, fall back to last option
    if not default_displays and feat_input_source_display:
        default_displays = [feat_input_source_display[-1]]

    # Guard against stale widget state referencing options that no longer exist
    widget_key = "feat_input_source_display"
    if widget_key in st.session_state:
        existing = st.session_state[widget_key]
        if not isinstance(existing, list) or not all(opt in feat_input_source_display for opt in existing):
            del st.session_state[widget_key]

    # Multi-select: extract features from one or more preprocessing input sources
    feat_input_source_selected_displays = st.multiselect(
        "Feature Extraction Input Source(s)",
        options=feat_input_source_display,
        default=default_displays,
        key=widget_key,
        help=(
            "Select one or more preprocessing outputs. Feature extraction will run once per "
            "source, saving each table with the source name as a prefix."
        ),
    )

    # Map display labels back to directory names
    display_to_dir = dict(zip(feat_input_source_display, feat_input_source_options, strict=False))
    feat_input_source_list = [display_to_dir[d] for d in feat_input_source_selected_displays if d in display_to_dir]

    # Persist only real project-relative source paths; empty when nothing selected
    if not feat_input_source_list:
        feat_input_source = ""
    elif len(feat_input_source_list) == 1:
        feat_input_source = feat_input_source_list[0]
    else:
        feat_input_source = "|".join(feat_input_source_list)
    if feat_input_source != get_param(params, "feat_input_source", ""):
        set_param("feat_input_source", feat_input_source, save=True)

    if len(feat_input_source_list) == 1:
        st.caption(f"Using directory: `{feat_input_source_list[0]}/`")
    else:
        st.caption("Using directories: " + ", ".join(f"`{dn}/`" for dn in feat_input_source_list))

    # ==================== MASK SELECTION ====================
    st.divider()
    section("Segmentation Masks")
    st.caption("Select which segmentation/tracking outputs to measure features on")

    # Scan for available segmentation outputs
    available_seg_outputs = scan_segmentation_outputs(project_root)

    # Build expected mask types from segmentation config so pipeline can be
    # configured before segmentation runs
    expected_masks = _get_expected_mask_types(params)
    existing_displays = {display for display, _, _ in available_seg_outputs}
    for display, dir_name, pattern in expected_masks:
        if display not in existing_displays:
            available_seg_outputs.append((f"{display} (pending)", dir_name, pattern))

    # Build selection options
    seg_display_options = [display for display, _, _ in available_seg_outputs]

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

    # If no selection AND no CSV value was set, auto-select based on crop status.
    # When the CSV has a value that didn't match available options (e.g., project
    # outputs not yet generated), don't override with a default.
    if not default_selection and seg_display_options and not current_masks_str:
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

    # Multi-select for masks — delete key before create to avoid key/default conflict
    _masks_sel = default_selection
    if "feat_masks_multiselect" in st.session_state:
        _ss_val = st.session_state["feat_masks_multiselect"]
        if isinstance(_ss_val, list):
            _valid = [v for v in _ss_val if v in seg_display_options]
            if _valid:
                _masks_sel = _valid
        try:
            del st.session_state["feat_masks_multiselect"]
        except Exception:
            pass

    def _on_feat_masks_change():
        _sel = st.session_state.get("feat_masks_multiselect", [])
        _new = "|".join(_sel)
        _cur = str(get_param(get_params(), "feat_masks_selected", ""))
        if _new != _cur:
            set_param("feat_masks_selected", _new, save=True)

    selected_masks_display = st.multiselect(
        "Masks to Measure",
        options=seg_display_options,
        default=_masks_sel,
        key="feat_masks_multiselect",
        on_change=_on_feat_masks_change,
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
    # Always save indexed params so run_features_action can resolve directories
    if selected_masks_info:
        set_param("feat_masks_count", str(len(selected_masks_info)), save=True)
        for idx, (dir_name, pattern, label) in enumerate(selected_masks_info):
            set_param(f"feat_mask_pattern_{idx}", pattern, save=True)
            set_param(f"feat_mask_label_{idx}", label, save=True)
            set_param(f"feat_mask_dir_{idx}", dir_name, save=True)
            # Keep legacy key for backward compat
            set_param(f"feat_mask_pattern_{dir_name}", pattern, save=True)
        # Serialize the full mask set into the registered JSON blob so the
        # selection survives Save/reload even when the (unregistered) indexed
        # feat_mask_dir_{i}/... rows are pruned on a fresh-defaults reload.
        set_param("feat_mask_sets", serialize_mask_sets(selected_masks_info), save=True)

    # Show selected masks info
    if selected_masks_info:
        st.caption(f"Selected {len(selected_masks_info)} mask source(s):")
        for dir_name, pattern, label in selected_masks_info:
            st.caption(f"  • `{dir_name}/` → `{pattern}` ({label})")

    # ==================== CHANNEL SELECTION ====================
    st.divider()
    section("Channel Selection")

    # Detect the union of channel indices across all selected sources. This
    # handles label-free virtual indices (e.g., C3, C4 when n_real=3), which
    # the previous range(channel_count) iteration silently dropped.
    detected_indices = sorted(_detect_channel_indices(project_root, feat_input_source_list, params))

    if detected_indices:
        st.markdown("Select channels for feature extraction:")

        # All channels toggle
        sm.checkbox(
            "Extract from All Channels",
            "feat_all_channels",
            default=True,
        )

        if not sm.get("feat_all_channels"):
            selected_channels: list[str] = []
            selected_channel_indices: list[str] = []

            current_feat_channels = get_param(params, "feat_selected_channel_indices", "")
            if current_feat_channels:
                try:
                    current_feat_indices = {int(x.strip()) for x in current_feat_channels.split(",") if x.strip()}
                except ValueError:
                    current_feat_indices = set(detected_indices)
            else:
                current_feat_indices = set(detected_indices)

            cols = st.columns(min(len(detected_indices), 4))

            for col_pos, i in enumerate(detected_indices):
                ch_name = _resolve_channel_display_name(i, params)
                with cols[col_pos % len(cols)]:
                    default_checked = i in current_feat_indices
                    sm.checkbox(ch_name, f"feat_ch_{i}", default=default_checked)
                    if sm.get(f"feat_ch_{i}"):
                        selected_channels.append(ch_name)
                        selected_channel_indices.append(str(i))

            if not selected_channels:
                st.warning("Select at least one channel")
            else:
                set_param("feat_selected_channels", ",".join(selected_channels), save=True)
                set_param("feat_selected_channel_indices", ",".join(selected_channel_indices), save=True)
    else:
        st.info(
            "No channels detected. Select at least one input source that contains "
            "TIFF files matching the `_C<index>_` naming pattern."
        )

    st.divider()
    section("Channel-Specific Settings")

    col1, col2 = st.columns(2)

    with col1:
        sm.checkbox(
            "Normalize Per Channel",
            "feat_normalize_channel",
            default=True,
            help="Normalize intensity values per channel",
        )

    with col2:
        sm.checkbox(
            "Include Channel Prefix in Names",
            "feat_channel_prefix",
            default=True,
            help="Prefix feature names with channel name",
        )


# ==================== EMBEDDINGS TAB ====================

#: Columns of the model table the Embeddings tab draws, in order.
EMBEDDING_MODEL_TABLE_COLUMNS = ("name", "backend", "embed_dim", "canonical_size", "weights", "status")


def embedding_model_rows(model_dir: Path) -> list[dict[str, str]]:
    """One row per ``<model_dir>/<name>/config.yaml``: backend, embed_dim, canonical_size, weights, status.

    A config that does not load is listed with its error in ``status`` rather than hidden, so a
    typo in one model's YAML is visible next to the models that work; ``status`` is ``"ok"`` for
    a loadable model.
    """
    # Lazy: the embeddings module imports the whole feature pipeline, which only this tab needs.
    from bfs2.features.embeddings import discover_embedding_models, load_embedding_config

    rows: list[dict[str, str]] = []
    for name, folder in discover_embedding_models(model_dir).items():
        try:
            config = load_embedding_config(folder)
        except Exception as exc:  # noqa: BLE001 -- a malformed YAML or a bad scalar is this row's status
            rows.append(
                {
                    "name": name,
                    "backend": "",
                    "embed_dim": "",
                    "canonical_size": "",
                    "weights": "",
                    "status": f"not loadable: {exc}",
                }
            )
            continue
        canonical = " x ".join(str(v) for v in config.canonical_size) if config.canonical_size else ""
        if config.target_spacing_um and config.canonical_size:
            canonical += " @ " + "/".join(f"{v:g}" for v in config.target_spacing_um) + " um"
        rows.append(
            {
                "name": name,
                "backend": config.backend,
                "embed_dim": str(config.embedding_dim),
                "canonical_size": canonical if config.volumetric else f"{config.crop_size} px crops",
                "weights": config.weights_path.name if config.weights_path is not None else "random init",
                "status": "ok",
            }
        )
    return rows


def embedding_settings_problem(params: dict, search_roots: list[Path]) -> str | None:
    """What the features stage would refuse the ``emb_*`` rows for, in its own words, or None.

    Runs the stage's own ``parse_embedding_settings`` with ``emb_enabled`` forced on, so the
    ``fov`` refusal for a 3-D model, a 2-D/3-D mix, a shared column prefix, a model name the
    folder lacks and missing voxel sampling are all reported here before a run, and the check
    cannot drift from the runtime's.
    """
    from bfs2.features.embeddings import parse_embedding_settings

    try:
        parse_embedding_settings({**params, "emb_enabled": True}, search_roots)
    except Exception as exc:  # noqa: BLE001 -- a malformed config.yaml (YAMLError, TypeError) is the answer too
        return str(exc)
    return None


def _embedding_models_token(model_dir: Path) -> int:
    """Change token for the model folder: its entries plus every ``<name>/config.yaml`` mtime, so an edited
    config refreshes the cached scan while unrelated reruns hit the cache."""
    token = dir_mtime_token(model_dir)
    try:
        for config in model_dir.glob("*/config.yaml"):
            token = max(token, config.stat().st_mtime_ns)
    except OSError:
        pass
    return token


@st.cache_data(ttl=60, show_spinner=False)
def _cached_embedding_model_rows(model_dir: str, token: int) -> list[dict[str, str]]:
    """``embedding_model_rows`` once per folder state, not once per rerun (the folder may be a network share)."""
    del token  # part of the cache key only
    return embedding_model_rows(Path(model_dir))


@st.cache_data(ttl=60, show_spinner=False)
def _cached_embedding_settings_problem(params_items: tuple, search_roots: tuple[str, ...], token: int) -> str | None:
    """``embedding_settings_problem`` keyed on the params and the folder state, so a rerun that changed
    neither re-reads no config."""
    del token  # part of the cache key only
    return embedding_settings_problem(dict(params_items), [Path(r) for r in search_roots])


def embedding_model_options(names: list[str], stored: object) -> list[str]:
    """Multiselect options: the loadable models plus whatever ``emb_models`` already names.

    A stored name the folder cannot load right now (a broken config, a renamed folder, an
    unreachable share) stays visible instead of being pruned, because a pruned selection is
    saved back as empty and empty means EVERY model, which silently changes the run.
    """
    options = list(names)
    stored_names = stored if isinstance(stored, list) else str(stored or "").split(",")
    options += [s.strip() for s in stored_names if s.strip() and s.strip() not in options]
    return options


def render_embeddings_tab(params: dict, project_root: Path):
    """Self-supervised embedding vectors (the ``emb_*`` rows) added to the feature table."""
    from bfs2.features.embeddings import DEFAULT_EMBEDDING_MODEL_DIR, EMBEDDING_LEVELS, resolve_embedding_model_dir

    section("Self-Supervised Embeddings")
    st.caption(
        "Add `emb_<model>_<i>` columns from a self-supervised model to every object row: DINOv2 (2-D, "
        "`bfs models fetch-embedding`) or CellDINO-3D (3-D, one masked volume per object). The models are "
        "folders holding a `config.yaml` under the model folder below."
    )

    sm.checkbox(
        "Enable embeddings",
        "emb_enabled",
        default=False,
        help="Run the embedding phase after the measurements. The columns join the main feature table; "
        "fov level also writes features/embeddings/*_fov_embeddings.parquet.",
    )

    sm.text_input(
        "Model folder",
        "emb_model_dir",
        default=DEFAULT_EMBEDDING_MODEL_DIR,
        help="Folder holding <model>/config.yaml (+ weights). A relative path is looked up under the working "
        "directory, the project root and the install, in that order.",
    )

    configured = str(sm.get("emb_model_dir") or DEFAULT_EMBEDDING_MODEL_DIR)
    enabled = bool(sm.get("emb_enabled"))
    # A missing folder is only a problem once the phase is switched on; a fresh project has none.
    report_missing = st.warning if enabled else st.caption
    rows: list[dict[str, str]] = []
    try:
        model_dir = resolve_embedding_model_dir(configured, [project_root])
    except FileNotFoundError as exc:
        report_missing(str(exc))
    else:
        rows = _cached_embedding_model_rows(str(model_dir), _embedding_models_token(model_dir))
        if rows:
            st.caption(f"Models in `{model_dir}`")
            st.dataframe(
                [{c: r[c] for c in EMBEDDING_MODEL_TABLE_COLUMNS} for r in rows], hide_index=True, width="stretch"
            )
        else:
            report_missing(
                f"No <model>/config.yaml under {model_dir}. Install one with `bfs models fetch-embedding <name>`."
            )

    names = [r["name"] for r in rows if r["status"] == "ok"]
    if names:
        # The text-input fallback (folder without models) leaves a comma-separated string under this
        # key; once the folder has models the multiselect must see a list, or "a,b" is one unknown option.
        stored_models = st.session_state.get("emb_models")
        if isinstance(stored_models, str):
            st.session_state["emb_models"] = [n.strip() for n in stored_models.split(",") if n.strip()]
        sm.multiselect(
            "Models",
            "emb_models",
            options=embedding_model_options(names, get_param(get_params(), "emb_models", "")),
            default=[],
            help="Models to run; empty runs every model in the folder, so every config there must load. 2-D and "
            "3-D models cannot be mixed in one run, and two models must not share a column prefix.",
        )
    else:
        sm.text_input(
            "Models",
            "emb_models",
            default="",
            help="Comma-separated model names to run (empty = every model in the folder).",
        )

    col1, col2, col3 = st.columns(3)
    with col1:
        sm.selectbox(
            "Level",
            "emb_level",
            options=list(EMBEDDING_LEVELS),
            default="fov",
            help="fov: one vector per field of view (median of tiled crops), replicated onto its objects, plus "
            "a per-FOV parquet sidecar. object: one masked crop per object. A celldino3d (3-D) model "
            "refuses fov, since it embeds one volume per object: choose object for it.",
        )
    with col2:
        sm.number_input(
            "Batch size",
            "emb_batch_size",
            default=64,
            min_value=1,
            max_value=4096,
            step=1,
            help="Crops (or object volumes) per forward pass. 3-D models also build their crops this many at a "
            "time; 32 matches the CellDINO-3D `extract` command.",
        )
    with col3:
        sm.number_input(
            "Crop size (px, 2-D)",
            "emb_crop_size",
            default=0,
            min_value=0,
            max_value=4096,
            step=16,
            help="Object-level crop size for 2-D models; 0 uses the model's own. 3-D models ignore it "
            "(their canonical_size sets the crop).",
        )

    sm.text_input(
        "Channel order",
        "emb_channel_order",
        default="",
        help="Comma-separated image channel indices fed to the model's inputs, in order. Empty: 2-D models take "
        "channels 0..n-1 (DINOv2 JUMP expects DNA, ER, RNA, AGP, Mito); a 3-D model takes the channel the "
        "primary mask was segmented on (the _C<n>_ token of its filename).",
    )

    # Only once the folder resolved and holds models; the folder problems were reported above.
    problem = (
        _cached_embedding_settings_problem(
            tuple(sorted((str(k), str(v)) for k, v in get_params().items())),
            (str(project_root),),
            _embedding_models_token(model_dir),
        )
        if rows
        else None
    )
    if problem and enabled:
        st.error(problem)
    elif problem:
        st.caption(problem)


def render_timepoint_tab(params: dict):
    """Render timepoint range selection tab."""
    section("Timepoint Range")

    # Try to detect timepoints from selected input source

    # Use tp_range from load data (saved in processing_parameters.csv) as the
    # single source of truth. No guessing from metadata or disk scans — headless
    # and GUI must use the same values.
    tp_range_str = str(get_param(params, "tp_range", "")).strip()
    tp_start_param = 0
    tp_end_param = 0
    if tp_range_str:
        if "-" in tp_range_str:
            try:
                parts = tp_range_str.split("-")
                tp_start_param = int(parts[0].strip())
                tp_end_param = int(parts[1].strip())
            except (ValueError, IndexError):
                pass
        else:
            try:
                tp_start_param = int(tp_range_str.strip())
                tp_end_param = tp_start_param
            except ValueError:
                pass
    num_timepoints = max(1, tp_end_param - tp_start_param + 1) if tp_end_param >= tp_start_param else 1

    if num_timepoints > 1:
        st.info(f"Timepoint range from Load Data: {tp_start_param}-{tp_end_param} ({num_timepoints} timepoints)")

        sm.checkbox(
            "Process All Timepoints",
            "feat_all_timepoints",
            default=True,
        )

        if not sm.get("feat_all_timepoints"):
            col1, col2 = st.columns(2)

            with col1:
                sm.number_input(
                    "Start Timepoint",
                    "feat_start_tp",
                    default=tp_start_param,
                    min_value=tp_start_param,
                    max_value=tp_end_param,
                )

            with col2:
                sm.number_input(
                    "End Timepoint",
                    "feat_end_tp",
                    default=tp_end_param,
                    min_value=tp_start_param,
                    max_value=tp_end_param,
                )

            start_tp = sm.get("feat_start_tp")
            end_tp = sm.get("feat_end_tp")
            if start_tp > end_tp:
                st.error("Start timepoint must be less than or equal to end timepoint")

            # Timepoint skip
            sm.number_input(
                "Timepoint Step",
                "feat_tp_step",
                default=1,
                min_value=1,
                max_value=max(1, num_timepoints // 2),
                help="Process every Nth timepoint",
            )

            # Calculate how many timepoints will be processed
            tp_skip = sm.get("feat_tp_step")
            selected_tps = list(range(start_tp, end_tp + 1, tp_skip))
            st.caption(
                f"Will process {len(selected_tps)} timepoints: {selected_tps[:10]}{'...' if len(selected_tps) > 10 else ''}"
            )

    else:
        if not tp_range_str:
            st.warning("No timepoint range set in Load Data. Set tp_range before configuring features.")
        else:
            st.info("Single timepoint dataset - no range selection needed")


def render_output_tab(params: dict):
    """Render output settings tab."""
    section("Output Format")

    col1, col2 = st.columns(2)

    with col1:
        sm.selectbox(
            "Output Format",
            "feature_output_format",
            options=["parquet", "csv", "hdf5"],
            default="parquet",
            help="Parquet is fastest, CSV is universal, HDF5 for large datasets",
        )

        if sm.get("feature_output_format") == "csv":
            sm.selectbox(
                "CSV Compression",
                "feat_csv_compression",
                options=["none", "gzip", "bz2"],
                default="none",
            )

    with col2:
        sm.checkbox(
            "Split Output by Timepoint",
            "feat_split_tp",
            default=False,
            help="Create separate files for each timepoint",
        )

        sm.checkbox(
            "Split Output by Scene",
            "feat_split_scene",
            default=False,
            help="Create separate feature files for each scene",
        )

        sm.checkbox(
            "Include Metadata Columns",
            "feat_include_meta",
            default=True,
            help="Include timepoint, scene, label_id columns",
        )

        sm.checkbox(
            "Add timestamp to output filename",
            "feat_output_add_timestamp",
            default=False,
            help="Append YYYYMMDD_HHMMSS to prevent overwriting previous runs",
        )

    st.divider()
    section("Multi-Compartment Output")
    st.caption("How to handle features from multiple compartments (nuclei, cytoplasm, cell)")

    compartment_options = [
        "Column prefix (nuclei_Area, cyto_Area)",
        "Separate tables per compartment",
    ]
    sm.selectbox(
        "Compartment Encoding",
        "feat_compartment_encoding",
        options=compartment_options,
        default="Column prefix (nuclei_Area, cyto_Area)",
        help="Column prefix: All compartment features in one row per cell (best for classifiers). "
        "Separate tables: One table per compartment, merged on track_id/object_id.",
    )

    if "prefix" in str(sm.get("feat_compartment_encoding")).lower():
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
    section("Physical Calibration")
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

    sm.checkbox(
        "Convert to Physical Units",
        "feat_physical_units",
        default=True,
        help="Convert measurements to physical units (um, um^2, um^3)",
    )


def render_performance_tab(params: dict):
    """Render performance settings tab."""
    section("GPU Settings")

    col1, col2 = st.columns(2)

    with col1:
        sm.checkbox(
            "Use GPU",
            "feature_use_gpu",
            default=True,
            help="GPU acceleration for feature extraction",
        )

        if sm.get("feature_use_gpu"):
            gpus = _detect_gpus()
            if gpus:
                gpu_labels = [f"GPU {gid}: {name} ({mem // (1024**3)} GB)" for gid, name, mem in gpus]
                gpu_id_by_label = {label: gid for label, (gid, _, _) in zip(gpu_labels, gpus, strict=False)}

                # Restore saved selection — default to ALL detected GPUs if no preference saved
                all_gpu_ids_str = ",".join(str(gid) for gid, _, _ in gpus)
                saved_ids_str = str(get_param(params, "feat_gpu_device", all_gpu_ids_str))
                saved_ids = {int(x.strip()) for x in saved_ids_str.split(",") if x.strip().isdigit()}
                default_labels = [lbl for lbl, gid in gpu_id_by_label.items() if gid in saved_ids]
                if not default_labels:
                    default_labels = list(gpu_labels)  # Select all GPUs by default

                # Delete key before create to avoid key/default conflict
                _feat_gpu_sel = default_labels
                if "feat_gpu_device_select" in st.session_state:
                    _ss_val = st.session_state["feat_gpu_device_select"]
                    if isinstance(_ss_val, list):
                        _valid = [v for v in _ss_val if v in gpu_labels]
                        if _valid:
                            _feat_gpu_sel = _valid
                    try:
                        del st.session_state["feat_gpu_device_select"]
                    except Exception:
                        pass

                def _on_feat_gpu_change():
                    _sel = st.session_state.get("feat_gpu_device_select", [])
                    _ids = sorted(gpu_id_by_label[lbl] for lbl in _sel) if _sel else [gpus[0][0]]
                    _new_str = ",".join(str(i) for i in _ids)
                    if _new_str != str(get_param(get_params(), "feat_gpu_device", "")):
                        set_param("feat_gpu_device", _new_str, save=True)

                st.multiselect(
                    "GPU Devices",
                    options=gpu_labels,
                    default=_feat_gpu_sel,
                    key="feat_gpu_device_select",
                    on_change=_on_feat_gpu_change,
                    help="Select one or more GPUs for feature extraction",
                )
            else:
                st.info("No GPU detected. Feature extraction will use CPU.")
                set_param("feat_gpu_device", "", save=True)

            sm.number_input(
                "GPU Batch Size (objects)",
                "feat_gpu_batch",
                default=10000,
                min_value=100,
                max_value=50000,
                step=1000,
                help="Objects to process per GPU batch",
            )

    with col2:
        sm.checkbox(
            "Clear GPU Cache Per Timepoint",
            "feat_clear_cache",
            default=True,
        )

        sm.number_input(
            "GPU Slots Per Device",
            "feat_gpu_slots",
            default=2,
            min_value=1,
            max_value=16,
            help="Maximum in-flight GPU work per selected device.",
        )

        sm.checkbox(
            "Auto-Tune GPU Slots",
            "feat_gpu_auto_tune",
            default=True,
            help="Automatically cap slots per GPU based on free VRAM.",
        )

    st.divider()
    section("CPU Parallelism")

    col3, col4 = st.columns(2)

    with col3:
        sm.number_input(
            "I/O Workers",
            "feat_io_workers",
            default=4,
            min_value=1,
            max_value=16,
            help="Workers for loading data",
        )

        sm.number_input(
            "Compute Workers",
            "feat_compute_workers",
            default=8,
            min_value=1,
            max_value=32,
            help="Workers for CPU-based computations",
        )

    with col4:
        sm.number_input(
            "Prefetch Queue Size",
            "feat_prefetch",
            default=16,
            min_value=1,
            max_value=128,
            help="Number of timepoints to prefetch",
        )


def run_features_action(params: dict):
    """Run feature extraction with current parameters."""

    from bfs2.api import run_features
    from bfs2.utils.scene_selection import get_selected_scene_keys

    from ..params import batch_update_params, reload_params_from_csv
    from ..stage_context import apply_force_rerun
    from ..widget_collectors import collect_features_widgets

    # A job started by an earlier script run (one that a reload or a second
    # click tore down) is still the run in progress: attach to it rather than
    # start a second one over the same inputs.
    active = active_job("features", Path(get_state("project_root", "project")))
    if active is not None:
        st.warning("Feature extraction is already running for this project; attaching to it.")
        attach_to_job(active, st.progress(active.progress(), text=active.current or "Running..."), label="features")
        return

    # Step 1: Collect all widget values from session_state and save to CSV atomically
    widget_values = collect_features_widgets()
    batch_update_params(widget_values, save=True, backup=True)

    # Step 2: Reload params from CSV to get the freshly saved values
    params = reload_params_from_csv()
    # Force Rerun All (Pipeline page) overrides feat_skip_if_exists for this run
    # only — the saved checkbox keeps whatever the user set it to.
    params = apply_force_rerun(params)

    project_root = Path(get_state("project_root", "project"))

    # Filelist scene selection: pass selected scene-folder keys to the
    # features pipeline so only selected scenes are extracted.
    selected_scene_keys = get_selected_scene_keys(get_state("dataset_paths"))
    if selected_scene_keys is not None:
        if not selected_scene_keys:
            st.error("No rows are marked selected in the file list. Mark at least one row to run features.")
            return
        st.info(f"Filtering features to {len(selected_scene_keys)} selected scene(s)")

    # Get input source(s) (preprocessing directory) — supports multi-select via "|"-delimited values
    feat_input_source_raw = get_param(params, "feat_input_source", "")
    if "|" in feat_input_source_raw:
        feat_input_sources = [s.strip() for s in feat_input_source_raw.split("|") if s.strip()]
    elif feat_input_source_raw:
        feat_input_sources = [feat_input_source_raw.strip()]
    else:
        feat_input_sources = []

    if not feat_input_sources:
        # Try to auto-detect
        available_preproc = scan_preprocessing_directories(project_root)
        if available_preproc:
            feat_input_sources = [available_preproc[-1][1]]  # Use last (most processed)
        else:
            st.error("No preprocessing output found. Please run preprocessing first.")
            return

    # Resolve each source to a (source_name, raw_dir) pair, auto-falling back to available
    # preprocessing outputs only when a single source is selected (multi-select preserves
    # the user's explicit list and defers to the pending check below).
    source_jobs: list[tuple[str, Path]] = []
    if len(feat_input_sources) == 1:
        feat_input_source = feat_input_sources[0]
        raw_dir = project_root / feat_input_source
        if not raw_dir.exists():
            available_preproc = scan_preprocessing_directories(project_root)
            if available_preproc:
                _resolved_display, _resolved_dir = available_preproc[-1]
                raw_dir = project_root / _resolved_dir
                st.caption(f"Input source `{feat_input_source}/` pending — using available: `{_resolved_dir}/`")
                feat_input_source = _resolved_dir
            else:
                st.caption(f"Input source pending: `{feat_input_source}/`")
        source_jobs.append((feat_input_source, raw_dir))
    else:
        for src in feat_input_sources:
            source_jobs.append((src, project_root / src))

    _existing_sources = [name for name, rd in source_jobs if rd.exists()]
    if _existing_sources:
        st.info(f"Using {len(_existing_sources)} input source(s): {', '.join(_existing_sources)}")

    # Representative values used by downstream channel detection (channels should be identical across sources)
    feat_input_source = source_jobs[0][0]
    raw_dir = source_jobs[0][1]

    # Get selected masks
    masks_selected_str = get_param(params, "feat_masks_selected", "")
    if not masks_selected_str:
        # Try to auto-detect
        available_masks = scan_segmentation_outputs(project_root)
        if available_masks:
            masks_selected_str = available_masks[0][1]  # Use first available

    # Scan actual segmentation outputs once — used for resolving pending hints
    available_outputs = scan_segmentation_outputs(project_root)

    def _infer_label(display_name: str) -> str:
        dl = display_name.lower()
        if "cell" in dl and "nuclei" not in dl:
            return "cell"
        if "cyto" in dl:
            return "cyto"
        return "nuclei"

    # Pending mask hints (from _get_expected_mask_types) use placeholder dir_names
    # like "nuclei_seg", "cell_seg". When the real segmentation output exists,
    # resolve the hint to the actual directory by matching on label.
    _PENDING_HINT_LABELS = {
        "nuclei_seg": "nuclei",
        "cell_seg": "cell",
        "lf_nuclei_seg": "nuclei",
        "lf_cell_seg": "cell",
    }

    def _resolve_pending_mask(hint_dir: str, hint_label: str) -> tuple[str, Path, str] | None:
        """Try to find a real segmentation output matching a pending mask hint."""
        target_label = _PENDING_HINT_LABELS.get(hint_dir, hint_label)
        for disp, dn, pat in available_outputs:
            if _infer_label(disp) == target_label:
                real_dir = project_root / dn
                if real_dir.exists():
                    return dn, real_dir, pat
        return None

    # Resolve mask directories — accept pending (non-existent) directories so
    # users can configure the pipeline before upstream stages have run.
    # When a pending hint dir is used but a real output exists, auto-resolve.
    # Rehydrate from the registered JSON blob first: the indexed
    # feat_mask_dir_{i}/... rows are NOT in the registry, so a fresh-defaults
    # reload prunes them while feat_mask_sets survives. Reconstruct the indexed
    # view from the blob so the existing resolution logic below still applies.
    mask_sets_blob = deserialize_mask_sets(get_param(params, "feat_mask_sets", ""))
    indexed_dirs_present = any(
        get_param(params, f"feat_mask_dir_{i}", "")
        for i in range(max(0, int(get_param(params, "feat_masks_count", 0) or 0)))
    )
    if mask_sets_blob and not indexed_dirs_present:
        params = dict(params)
        params["feat_masks_count"] = str(len(mask_sets_blob))
        for idx, (d, pattern, label) in enumerate(mask_sets_blob):
            params[f"feat_mask_dir_{idx}"] = d
            params[f"feat_mask_pattern_{idx}"] = pattern
            params[f"feat_mask_label_{idx}"] = label
    masks_count = max(0, int(get_param(params, "feat_masks_count", 0) or 0))
    valid_masks = []
    if masks_count > 0:
        for idx in range(masks_count):
            dir_name = get_param(params, f"feat_mask_dir_{idx}", "")
            pattern = get_param(params, f"feat_mask_pattern_{idx}", "*.tif")
            label = get_param(params, f"feat_mask_label_{idx}", "nuclei")
            if not dir_name:
                continue
            mask_dir = project_root / dir_name
            if mask_dir.exists():
                valid_masks.append((dir_name, mask_dir, pattern, label))
            elif dir_name in _PENDING_HINT_LABELS:
                # Pending hint — try to auto-discover a real output
                resolved = _resolve_pending_mask(dir_name, label)
                if resolved:
                    rdn, rdir, rpat = resolved
                    valid_masks.append((rdn, rdir, rpat, label))
                    st.caption(f"  Resolved pending '{dir_name}' → `{rdn}/`")
                else:
                    # Keep as pending — will be validated before execution
                    valid_masks.append((dir_name, mask_dir, pattern, label))
                    st.caption(f"  Mask '{dir_name}' is pending")
            else:
                valid_masks.append((dir_name, mask_dir, pattern, label))
                if not mask_dir.exists():
                    st.caption(f"  Mask '{dir_name}' is pending")

    if not valid_masks:
        # Re-resolve from feat_masks_selected display names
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
            # Strip "(pending)" suffix from display name for matching
            clean = item.replace(" (pending)", "").strip()
            if item in avail_by_display:
                dn, pattern = avail_by_display[item]
                valid_masks.append((dn, project_root / dn, pattern, _infer_label(item)))
            elif clean in avail_by_display:
                # Pending display name matched after stripping suffix
                dn, pattern = avail_by_display[clean]
                valid_masks.append((dn, project_root / dn, pattern, _infer_label(clean)))
            elif item in avail_by_dir:
                entries = avail_by_dir[item]
                disp, pattern = entries[0]
                valid_masks.append((item, project_root / item, pattern, _infer_label(disp)))
            elif item:
                # Pending hint — try auto-discovery by label
                label = _infer_label(item)
                resolved = _resolve_pending_mask(item, label)
                if resolved:
                    rdn, rdir, rpat = resolved
                    valid_masks.append((rdn, rdir, rpat, label))
                else:
                    pattern = get_param(params, f"feat_mask_pattern_{item}", "*.tif")
                    valid_masks.append((item, project_root / item, pattern, label))

    if not valid_masks and not masks_selected_str:
        st.error("No mask directories configured. Please select masks in the Measurements tab.")
        return

    # Show mask summary
    _existing_masks = [m[0] for m in valid_masks if m[1].exists()]
    _pending_masks = [m[0] for m in valid_masks if not m[1].exists()]
    if _existing_masks:
        st.info(f"Using {len(_existing_masks)} mask source(s): {', '.join(_existing_masks)}")
    if _pending_masks:
        st.caption(f"Pending mask source(s): {', '.join(_pending_masks)}")

    # --- Validate paths exist before running ---
    # Parameters have been saved; now check if we can actually execute.
    _missing = []
    for _src_name, _src_dir in source_jobs:
        if not _src_dir.exists():
            _missing.append(f"Input source: {_src_name}")
    for dir_name, mask_dir, _, _ in valid_masks:
        if not mask_dir.exists():
            _missing.append(f"Mask: {dir_name}")
    if _missing:
        st.warning("The following directories don't exist yet (pending):\n- " + "\n- ".join(_missing))
        st.info("Parameters saved. Run upstream pipeline stages first, then re-run features.")
        return

    # Check skip existing (account for input source prefix in filename) per source
    if get_param(params, "feat_skip_if_exists", False):
        features_dir = project_root / "features"
        output_format = get_param(params, "feature_output_format", "parquet")
        import glob as _glob

        remaining_jobs: list[tuple[str, Path]] = []
        for _src_name, _src_dir in source_jobs:
            source_tag = f"_{Path(_src_name).name}" if _src_name else ""
            pattern = str(features_dir / f"features{source_tag}*.{output_format}")
            if _glob.glob(pattern):
                st.caption(f"Skipping `{_src_name}/` — feature output already exists.")
            else:
                remaining_jobs.append((_src_name, _src_dir))

        if not remaining_jobs:
            st.warning(
                "All selected sources already have feature outputs. Skipping (disable 'Skip if exists' to override)."
            )
            note_stage_skipped("features")  # nothing left to do is not a refusal: a pipeline run goes on
            return
        source_jobs = remaining_jobs

    # Get channels - use actual channel indices, not names
    if get_param(params, "feat_all_channels", True):
        # Auto-detect channels from raw directory

        detected_ch = set()
        if raw_dir.exists():
            for tif_file in raw_dir.rglob("*.tif"):
                ch = parse_channel_index(tif_file.name)
                if ch is not None:
                    detected_ch.add(ch)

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

    # For now, use the first mask directory (multi-mask support can be added later)
    # TODO: Loop over valid_masks for multi-compartment support
    primary_mask_dir = valid_masks[0][1]  # Path object

    # Run feature extraction once per selected input source. Each run produces a
    # feature table prefixed by the source basename (handled downstream in
    # batch_processor). Requests are built here, on the page thread; only the
    # extraction itself runs on the job.
    total_jobs = len(source_jobs)
    requests: list[tuple[str, str, FeatureRequest]] = []
    for job_idx, (src_name, src_raw_dir) in enumerate(source_jobs, start=1):
        job_header = f"[{job_idx}/{total_jobs}] {src_name}" if total_jobs > 1 else src_name
        request = params_to_feature_request(
            params,
            primary_mask_dir,
            src_raw_dir,
            project_root,
            channels,
            use_gpu_flag=True,
            # Runtime-only fields the CSV can't carry: per-job source name,
            # the configured compartment mask sets, and the scene filter.
            input_source=src_name,
            compartments=[{"dir": m[0], "pattern": m[2], "label": m[3] or "nuclei"} for m in valid_masks],
            selected_scene_keys=sorted(selected_scene_keys) if selected_scene_keys else None,
        )
        requests.append((src_name, job_header, request))

    def _features_worker(job: JobState) -> dict:
        """On the background thread: no Streamlit calls in here."""
        from bfs2.utils.stop_flag import StopProcessing, clear_stop

        def _progress(stage: str, current: int, total: int, message: str = "") -> None:
            job.update(completed=current, total=total, current=f"{stage}: {message} ({current}/{total})")

        sources: list[dict] = []
        last_result = None
        stopped = False
        try:
            for src_name, job_header, request in requests:
                job.update(completed=0, total=0, current=f"Starting feature extraction for {job_header}...")
                result = run_features(
                    request, progress_callback=_progress, output_callback=lambda m: job.log("info", m)
                )
                last_result = result
                entry = {
                    "source": src_name,
                    "success": bool(result.success),
                    "num_objects": getattr(result, "num_objects", 0),
                    "num_features": getattr(result, "num_features", 0),
                    "error": result.error_message,
                }
                sources.append(entry)
                if result.success:
                    job.log("info", f"{src_name}: {entry['num_objects']} objects, {entry['num_features']} features")
                else:
                    job.log("warning", f"{src_name} failed: {result.error_message}")
        except StopProcessing:
            stopped = True
        finally:
            # A stop or an error must not leave the flag set for the next run,
            # and a failed job never reaches the completion hook.
            clear_stop(project_root)
        return {
            "sources": sources,
            "last_result": last_result.to_dict() if last_result is not None else None,
            "any_failed": any(not e["success"] for e in sources),
            "total_jobs": total_jobs,
            "stopped": stopped,
        }

    start_or_attach(
        "features",
        project_root,
        _features_worker,
        on_complete=_features_on_complete,
        render_summary=_render_features_summary,
        label="feature extraction",
    )


def _features_on_complete(job: JobState) -> None:
    """Session-state side effects of a finished run (page thread only)."""
    r = job.result
    if job.status == "completed" and r.get("last_result") is not None and not r.get("any_failed"):
        set_state("features_result", r["last_result"])
        add_completed_stage("features")
    elif job.status == "completed" and r.get("any_failed"):  # not a run that had nothing to extract
        job.stage_failed = True


def _render_features_summary(job: JobState) -> None:
    r = job.result
    for entry in r.get("sources", []):
        if entry["success"]:
            st.success(f"`{entry['source']}`: {entry['num_objects']} objects, {entry['num_features']} features")
        else:
            st.error(f"`{entry['source']}` failed: {entry['error']}")
    if job.status == "stopped":
        st.warning("Feature extraction stopped by user request. Partial results may be available.")
    elif r.get("last_result") is not None and not r.get("any_failed"):
        st.markdown("**All feature extractions complete!**")
    elif r.get("any_failed") and r.get("total_jobs", 0) > 1:
        st.markdown("**Feature extraction completed with failures**")
