"""
Preprocessing Page for BFS2 Streamlit UI.

Handles black reference, z-attenuation, and denoising settings.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from bfs2.utils.folder_naming import (
    get_input_source_display_name,
    get_preproc_folder_name,
    get_step_input_options,
    resolve_preprocessing_paths,
)
from bfs2.utils.path_utils import is_url_path

from ..params import get_param, get_params, set_param
from ..state import add_completed_stage, get_state, restore_completed_stages_from_disk, set_state

# Display value mappings for radio buttons (param values -> display text)
BLACKREF_MODE_DISPLAY = {"offset": "Fixed Pixel Offset", "image": "Image Subtraction"}
DENOISE_METHOD_DISPLAY = {"dynamic": "Dynamic Rescaling", "constant": "Constant Rescaling"}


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


def render_constant_rescaling_ui(params: dict, paths: dict):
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
    st.markdown("#### Constant Rescaling Parameters")
    st.caption(
        "Analyze intensities to determine optimal rescaling values. Input analysis helps set raw_max; output analysis helps set out_min/out_max."
    )

    # Get channels to denoise
    denoise_channels_str = get_param(params, "denoise_channels", "0")
    from bfs2.preprocessing.intensity_analysis import parse_channel_list

    channels_to_denoise = parse_channel_list(denoise_channels_str)

    # Get channel names for display
    channel_count = int(get_param(params, "channel_count", 0))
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
        if "selected" in dataset_df.columns and "scene" in dataset_df.columns:
            selected_rows = dataset_df[dataset_df["selected"]]
            if len(selected_rows) > 0:
                selected_scene_indices = set(selected_rows["scene"].unique().tolist())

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
    st.markdown("##### Intensity Analysis")

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1, 1, 1])
    with ctrl_col1:
        sample_count = st.number_input(
            "Timepoints to sample",
            min_value=3,
            max_value=20,
            value=get_param(params, "intensity_sample_count", 5),
            key="intensity_sample_count",
        )
        set_param("intensity_sample_count", sample_count, save=True)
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
        analyze_input_btn = st.button(
            "Analyze Inputs", key="analyze_input_btn", disabled=(not paths["input_exists"] or not available_scenes)
        )
    with btn_col2:
        analyze_output_btn = st.button(
            "Analyze Outputs", key="analyze_output_btn", disabled=(not paths["output_exists"])
        )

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
    for ch in channels_to_denoise:
        ch_name = channel_names.get(ch, f"Channel {ch}")
        input_stats = input_results.get(ch) if input_results else None
        output_stats = output_results.get(ch) if output_results else None

        # Only show section if we have results for this channel
        if not input_stats and not output_stats:
            continue

        st.markdown("---")
        st.markdown(f"##### {ch_name} (Ch{ch})")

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
                        fig = create_intensity_histogram_figure(input_stats, current_raw_max, f"{ch_name} Input")
                        st.pyplot(fig)

                        # Save button for input plot
                        if st.button("Save", key=f"save_input_plot_ch{ch}", help="Save plot to preprocessed folder"):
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
                    btn_r1, btn_r2, btn_r3 = st.columns(3)
                    with btn_r1:
                        if st.button(f"P99×2\n{recs['raw_max_p99_2x']:,}", key=f"apply_input_p99_ch{ch}"):
                            _apply_param_and_sync(f"const_ch{ch}_raw_max", recs["raw_max_p99_2x"])
                            st.rerun()
                    with btn_r2:
                        if st.button(f"P99.9×2\n{recs['raw_max_p999_2x']:,}", key=f"apply_input_p999_ch{ch}"):
                            _apply_param_and_sync(f"const_ch{ch}_raw_max", recs["raw_max_p999_2x"])
                            st.rerun()
                    with btn_r3:
                        if st.button(f"Max\n{recs['raw_max_max']:,}", key=f"apply_input_max_ch{ch}"):
                            _apply_param_and_sync(f"const_ch{ch}_raw_max", recs["raw_max_max"])
                            st.rerun()
            elif input_stats and "error" in input_stats:
                st.warning(f"Error: {input_stats['error']}")
            else:
                st.info("Click 'Analyze Inputs' to get recommendations")

        # ---- Output Analysis (right column) ----
        with plot_col2:
            is_float_stats = get_state("output_is_float_stats", False)
            output_header = (
                f"**Output Float Stats** - {output_scene_name}" if output_scene_name else "**Output Float Stats**"
            )
            st.markdown(output_header)

            if output_stats and "error" not in output_stats:
                # Stats table - different formatting for float vs uint16
                if is_float_stats:
                    # Float stats from denoise runner
                    st.caption(
                        f"Min: {output_stats.get('min', 0):.4f} | Max: {output_stats.get('max', 1):.4f} | "
                        f"P99: {output_stats.get('p99', 0):.4f} | Mode: {output_stats.get('mode', 0):.4f}"
                    )
                elif output_stats.get("overall"):
                    # Legacy uint16 stats
                    overall = output_stats["overall"]
                    st.caption(
                        f"Min: {overall['min']:,} | Max: {overall['max']:,} | "
                        f"P99: {overall['p99_max']:,} | P99.9: {overall['p99.9_max']:,}"
                    )

                # Histogram
                if output_stats.get("histogram") and output_stats["histogram"].get("counts"):
                    try:
                        import matplotlib.pyplot as plt

                        current_out_min = float(get_param(params, f"const_ch{ch}_out_min", 0.0))
                        current_out_max = float(get_param(params, f"const_ch{ch}_out_max", 1.0))

                        if is_float_stats:
                            # Use float histogram
                            from bfs2.preprocessing.intensity_analysis import create_float_histogram_figure

                            fig, pixel_stats = create_float_histogram_figure(
                                output_stats, current_out_min, current_out_max, f"{ch_name} Float Output"
                            )
                        else:
                            # Fallback to uint16 histogram
                            from bfs2.preprocessing.intensity_analysis import create_output_histogram_figure

                            fig, pixel_stats = create_output_histogram_figure(
                                output_stats, current_out_min, current_out_max, f"{ch_name} Output"
                            )
                        st.pyplot(fig)

                        # Display pixel distribution stats
                        if pixel_stats and pixel_stats.get("total", 0) > 0:
                            below_pct = pixel_stats.get("below_min_pct", 0)
                            in_range_pct = pixel_stats.get("in_range_pct", 0)
                            above_pct = pixel_stats.get("above_max_pct", 0)
                            st.caption(
                                f"[LOW] Below out_min (->0): {pixel_stats['below_min']:,} ({below_pct:.1f}%) | "
                                f"[OK] In range (stretched): {pixel_stats['in_range']:,} ({in_range_pct:.1f}%) | "
                                f"[HIGH] Above out_max (->65535): {pixel_stats['above_max']:,} ({above_pct:.1f}%)"
                            )

                        # Save button for output plot
                        if st.button("Save", key=f"save_output_plot_ch{ch}", help="Save plot to preprocessed folder"):
                            if is_float_stats:
                                from bfs2.preprocessing.intensity_analysis import create_float_histogram_figure

                                save_fig, _ = create_float_histogram_figure(
                                    output_stats, current_out_min, current_out_max, f"{ch_name} Float Output"
                                )
                            else:
                                from bfs2.preprocessing.intensity_analysis import create_output_histogram_figure

                                save_fig, _ = create_output_histogram_figure(
                                    output_stats, current_out_min, current_out_max, f"{ch_name} Output"
                                )
                            plots_dir = project_root / "preprocessed" / "constant_denoise_intensity_plots"
                            plots_dir.mkdir(parents=True, exist_ok=True)
                            scene_prefix = output_scene_name.replace("_", "-") if output_scene_name else "scene"
                            filename = f"{scene_prefix}_ch{ch}_output_float.png"
                            save_fig.savefig(plots_dir / filename, dpi=150, bbox_inches="tight")
                            plt.close(save_fig)
                            st.success(f"Saved: {filename}")

                        plt.close(fig)
                    except Exception as e:
                        st.warning(f"Could not render histogram: {e}")

                # Recommendation buttons for out_min/out_max
                if is_float_stats:
                    from bfs2.preprocessing.intensity_analysis import get_float_histogram_mode

                    mode_val = get_float_histogram_mode(output_stats)
                    p99_val = output_stats.get("p99")
                    output_stats.get("p99.9")
                    max_val = output_stats.get("max")

                    st.markdown("**Apply to Output Range (float):**")

                    # Out Min options
                    out_btn1, out_btn2 = st.columns(2)
                    with out_btn1:
                        st.caption("Out Min (float)")
                        if mode_val is not None:
                            if st.button(f"Mode: {mode_val:.4f}", key=f"apply_outmin_mode_ch{ch}"):
                                _apply_param_and_sync(f"const_ch{ch}_out_min", mode_val)
                                st.rerun()
                    with out_btn2:
                        st.caption("Out Max (float)")
                        if p99_val is not None:
                            if st.button(f"P99: {p99_val:.4f}", key=f"apply_outmax_p99_ch{ch}"):
                                _apply_param_and_sync(f"const_ch{ch}_out_max", p99_val)
                                st.rerun()
                        if max_val is not None:
                            if st.button(f"Max: {max_val:.4f}", key=f"apply_outmax_max_ch{ch}"):
                                _apply_param_and_sync(f"const_ch{ch}_out_max", max_val)
                                st.rerun()
                elif output_stats.get("overall"):
                    from bfs2.preprocessing.intensity_analysis import get_histogram_mode

                    overall = output_stats["overall"]
                    mode_val = get_histogram_mode(output_stats)

                    st.markdown("**Apply to Output Range:**")

                    # Out Min options
                    out_btn1, out_btn2 = st.columns(2)
                    with out_btn1:
                        st.caption("Out Min")
                        if mode_val is not None:
                            if st.button(f"Mode: {mode_val:,}", key=f"apply_outmin_mode_ch{ch}"):
                                _apply_param_and_sync(f"const_ch{ch}_out_min", mode_val)
                                st.rerun()
                        if st.button(f"Min: {overall['min']:,}", key=f"apply_outmin_min_ch{ch}"):
                            _apply_param_and_sync(f"const_ch{ch}_out_min", overall["min"])
                            st.rerun()
                        if st.button("0", key=f"apply_outmin_0_ch{ch}"):
                            _apply_param_and_sync(f"const_ch{ch}_out_min", 0)
                            st.rerun()

                    with out_btn2:
                        st.caption("Out Max")
                        if st.button(f"Max: {overall['max']:,}", key=f"apply_outmax_max_ch{ch}"):
                            _apply_param_and_sync(f"const_ch{ch}_out_max", overall["max"])
                            st.rerun()
                        if st.button(f"P99.9: {overall['p99.9_max']:,}", key=f"apply_outmax_p999_ch{ch}"):
                            _apply_param_and_sync(f"const_ch{ch}_out_max", overall["p99.9_max"])
                            st.rerun()
            elif output_stats and "error" in output_stats:
                st.warning(f"Error: {output_stats['error']}")
            else:
                st.info("Run denoise, then click 'Analyze Outputs'")

    # ---- Per-Channel Parameter Inputs ----
    st.markdown("---")
    st.markdown("##### Per-Channel Rescaling Settings")

    for ch in channels_to_denoise:
        ch_name = channel_names.get(ch, f"Channel {ch}")

        with st.expander(f"{ch_name} (Ch{ch}) Settings", expanded=True):
            col1, col2, col3 = st.columns(3)

            with col1:
                raw_max = st.number_input(
                    "Raw Max",
                    min_value=1,
                    max_value=100000,
                    value=int(get_param(params, f"const_ch{ch}_raw_max", 2000)),
                    key=f"const_ch{ch}_raw_max",
                    help="Input scaling: image / raw_max → [0, 1]",
                )
                if raw_max != int(get_param(params, f"const_ch{ch}_raw_max", 2000)):
                    set_param(f"const_ch{ch}_raw_max", str(raw_max))

            with col2:
                # Allow larger range since denoised floats can exceed 1.0 significantly
                out_min_val = float(get_param(params, f"const_ch{ch}_out_min", 0.0))
                out_min = st.number_input(
                    "Out Min (float)",
                    min_value=0.0,
                    max_value=10000.0,
                    value=out_min_val,
                    step=0.001,
                    format="%.4f",
                    key=f"const_ch{ch}_out_min",
                    help="Float threshold: denoised values below this become 0 (use Mode for background)",
                )
                if out_min != out_min_val:
                    set_param(f"const_ch{ch}_out_min", str(out_min))

            with col3:
                # Allow larger range since denoised floats can exceed 1.0 significantly
                out_max_val = float(get_param(params, f"const_ch{ch}_out_max", 1.0))
                out_max = st.number_input(
                    "Out Max (float)",
                    min_value=0.0,
                    max_value=10000.0,
                    value=out_max_val,
                    step=0.01,
                    format="%.4f",
                    key=f"const_ch{ch}_out_max",
                    help="Float threshold: this value maps to 65535. Values above are clipped.",
                )
                if out_max != out_max_val:
                    set_param(f"const_ch{ch}_out_max", str(out_max))


def render_preprocessing_page():
    """Render the Preprocessing page."""
    st.subheader("Preprocessing")

    params = get_params()

    # Check if data is loaded
    raw_path = get_param(params, "raw", "")

    # Also check if there's an existing project with data
    project_root = Path(get_state("project_root", "project"))

    # Check for existing preprocessed data even if raw_path is not set
    preprocessed_dir = project_root / "preprocessed"
    has_preprocessed = preprocessed_dir.exists() and any(preprocessed_dir.rglob("*.tif"))

    if not raw_path and not has_preprocessed:
        st.warning("Please load data in the Load Data tab first")
        st.info("Set the project root and enter the path to your microscopy file, then click 'Save & Mark Complete'")

        # Provide button to scan for existing data
        if st.button("Scan Project for Existing Data", key="scan_project_preproc"):
            # Show what we're scanning
            st.info(f"Scanning: {project_root}")
            restored = restore_completed_stages_from_disk(project_root)
            if restored:
                st.success(f"Found completed stages: {', '.join(restored)}")
                # Mark load_data as complete if we found any data
                add_completed_stage("load_data")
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
        return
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

    # Top controls row - Save Raw on left, Debug on right
    top_col1, top_col2 = st.columns(2)
    with top_col1:
        raw_col1, raw_col2 = st.columns(2)
        with raw_col1:
            save_raw = st.checkbox(
                "Save Raw TIFFs",
                value=get_param(params, "save_raw", False),
                key="save_raw_tiffs",
                help="Extract and save raw TIFFs before preprocessing",
            )
            if save_raw != get_param(params, "save_raw", False):
                set_param("save_raw", str(save_raw).lower())
        with raw_col2:
            skip_raw = st.checkbox(
                "Skip if exists",
                value=get_param(params, "raw_skip_if_exists", True),
                key="raw_skip_if_exists",
                help="Skip raw extraction if output already exists",
            )
            if skip_raw != get_param(params, "raw_skip_if_exists", True):
                set_param("raw_skip_if_exists", str(skip_raw).lower())

    with top_col2:
        debug_mode = st.checkbox(
            "Debug Mode",
            value=get_param(params, "debug_mode_preproc", False),
            key="debug_mode_preproc",
            help="Enable verbose console logging",
        )
        if debug_mode != get_param(params, "debug_mode_preproc", False):
            set_param("debug_mode_preproc", str(debug_mode).lower())

    # Create tabs for each preprocessing stage
    tabs = st.tabs(["Black Reference", "Z-Attenuation", "Denoise", "Performance"])

    # ==================== BLACK REFERENCE ====================
    with tabs[0]:
        render_black_reference_tab(params)

    # ==================== Z-ATTENUATION ====================
    with tabs[1]:
        render_z_attenuation_tab(params)

    # ==================== DENOISE ====================
    with tabs[2]:
        render_denoise_tab(params)

    # ==================== PERFORMANCE ====================
    with tabs[3]:
        render_performance_tab(params)

    # ==================== RUN BUTTON ====================
    st.divider()
    render_run_section(params)


def render_black_reference_tab(params: dict):
    """Render Black Reference correction settings."""
    st.markdown("### Black Reference Correction")

    col1, col2 = st.columns([2, 1])
    with col1:
        blackref_enabled = st.checkbox(
            "Enable Black Reference Correction",
            value=get_param(params, "blackref_enabled", False),
            key="blackref_enabled",
            help="Subtract camera dark current / black level",
        )
        if blackref_enabled != get_param(params, "blackref_enabled", False):
            set_param("blackref_enabled", str(blackref_enabled).lower())

    with col2:
        skip_br = st.checkbox(
            "Skip if exists",
            value=get_param(params, "blackref_skip_if_exists", True),
            key="blackref_skip_if_exists",
            help="Skip if output already exists",
        )
        if skip_br != get_param(params, "blackref_skip_if_exists", True):
            set_param("blackref_skip_if_exists", str(skip_br).lower())

    if not blackref_enabled:
        return

    # Display input/output paths
    project_root = Path(get_state("project_root", "project"))
    _render_path_display(project_root, params, "black_reference")

    current_mode = get_param(params, "blackref_mode", "offset")
    if current_mode not in BLACKREF_MODE_DISPLAY:
        current_mode = "offset"
    mode_val = st.radio(
        "Correction Mode",
        options=list(BLACKREF_MODE_DISPLAY.keys()),
        index=list(BLACKREF_MODE_DISPLAY.keys()).index(current_mode),
        key="blackref_mode",
        format_func=lambda x: BLACKREF_MODE_DISPLAY.get(x, x),
        horizontal=True,
        help="Offset: subtract fixed value. Image: subtract reference image.",
    )
    if mode_val != get_param(params, "blackref_mode", "offset"):
        set_param("blackref_mode", mode_val)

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

    if mode_val == "offset":
        offset_value = st.number_input(
            "Pixel Offset Value",
            min_value=0,
            max_value=10000,
            value=int(get_param(params, "blackref_pixel_offset", 100)),
            key="blackref_pixel_offset",
            help="Fixed value to subtract from all pixels",
        )
        if offset_value != get_param(params, "blackref_pixel_offset", 100):
            set_param("blackref_pixel_offset", offset_value)
    else:
        # BR path is now set per-file in Load Data page (br_path column in dataset_df)
        st.info("Set Black Reference path in Load Data page")

        save_proj = st.checkbox(
            "Save BR Projections (QC)",
            value=get_param(params, "blackref_save_projections", False),
            key="blackref_save_projections",
            help="Save median-projected BR images for quality control",
        )
        if save_proj != get_param(params, "blackref_save_projections", False):
            set_param("blackref_save_projections", str(save_proj).lower())


def render_z_attenuation_tab(params: dict):
    """Render Z-Attenuation & Photobleaching settings."""
    st.markdown("### Z-Attenuation & Photobleaching Correction")

    col1, col2 = st.columns([2, 1])
    with col1:
        zatt_enabled = st.checkbox(
            "Enable Z-Attenuation Correction",
            value=get_param(params, "zatt_enabled", False),
            key="zatt_enabled",
            help="Correct for intensity decay with depth and over time",
        )
        if zatt_enabled != get_param(params, "zatt_enabled", False):
            set_param("zatt_enabled", str(zatt_enabled).lower())

    with col2:
        skip_zatt = st.checkbox(
            "Skip if exists", value=get_param(params, "zatt_skip_if_exists", True), key="zatt_skip_if_exists"
        )
        if skip_zatt != get_param(params, "zatt_skip_if_exists", True):
            set_param("zatt_skip_if_exists", str(skip_zatt).lower())

        regen_plots = st.checkbox(
            "Regenerate plots only",
            value=get_param(params, "zatt_regenerate_plots_only", False),
            key="zatt_regenerate_plots_only",
            help="Skip all processing and regenerate PDF from saved diagnostic data. "
            "Requires a prior run with plots enabled. Nearly instant.",
        )
        if regen_plots != get_param(params, "zatt_regenerate_plots_only", False):
            set_param("zatt_regenerate_plots_only", str(regen_plots).lower())

    if not zatt_enabled:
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

    zatt_input_source = st.selectbox(
        "Input Source",
        options=zatt_input_options,
        format_func=get_input_source_display_name,
        index=zatt_input_options.index(current_zatt_input) if current_zatt_input in zatt_input_options else 0,
        key="zatt_input_source",
        help="Auto: uses output from previous stage. Select a specific folder to override.",
    )
    if zatt_input_source != get_param(params, "zatt_input_source", "auto"):
        set_param("zatt_input_source", zatt_input_source)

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

    # Z Model settings
    st.markdown("**Z-Axis Correction**")
    zcol1, zcol2 = st.columns(2)

    with zcol1:
        z_model = st.selectbox(
            "Z Model",
            options=["exp", "ma", "none"],
            index=["exp", "ma", "none"].index(get_param(params, "zatt_z_model", "exp")),
            key="zatt_z_model",
            help="exp: exponential decay, ma: moving average, none: skip",
        )
        if z_model != get_param(params, "zatt_z_model", "exp"):
            set_param("zatt_z_model", z_model)

        z_fit_auto = st.selectbox(
            "Z Fit Auto",
            options=["max_hi", "max_stat", "none"],
            index=["max_hi", "max_stat", "none"].index(get_param(params, "zatt_z_fit_auto", "max_hi")),
            key="zatt_z_fit_auto",
            help="Automatic Z fit detection method",
        )
        if z_fit_auto != get_param(params, "zatt_z_fit_auto", "max_hi"):
            set_param("zatt_z_fit_auto", z_fit_auto)

    with zcol2:
        # Handle legacy "True"/"False" values from old configs
        z_boost_options = ["none", "max_hi", "max_stat", "fit_start"]
        current_z_boost = get_param(params, "zatt_z_boost_min_auto", "fit_start")
        # Convert legacy boolean strings to new format
        if str(current_z_boost).lower() in ("true", "1", "yes"):
            current_z_boost = "fit_start"
        elif str(current_z_boost).lower() in ("false", "0", "no"):
            current_z_boost = "none"
        if current_z_boost not in z_boost_options:
            current_z_boost = "fit_start"

        z_boost_min = st.selectbox(
            "Z Boost Min Auto",
            options=z_boost_options,
            index=z_boost_options.index(current_z_boost),
            key="zatt_z_boost_min_auto",
            help="Auto-detect boost start: fit_start (recommended), max_hi, max_stat, none",
        )
        if z_boost_min != get_param(params, "zatt_z_boost_min_auto", "fit_start"):
            set_param("zatt_z_boost_min_auto", z_boost_min)

        target_pct = st.number_input(
            "Target Percentile",
            min_value=1.0,
            max_value=99.0,
            value=float(get_param(params, "zatt_target_percentile", 60.0)),
            step=1.0,
            key="zatt_target_percentile",
            help="Target percentile for normalization",
        )
        if target_pct != get_param(params, "zatt_target_percentile", 60.0):
            set_param("zatt_target_percentile", target_pct)

    # Time Model settings
    with st.expander("Time-Axis Correction (Photobleaching)"):
        tcol1, tcol2 = st.columns(2)
        with tcol1:
            time_model = st.selectbox(
                "Time Model",
                options=["auto", "exp", "ma", "none"],
                index=["auto", "exp", "ma", "none"].index(get_param(params, "zatt_time_model", "auto")),
                key="zatt_time_model",
                help="auto: detect best, exp: exponential, ma: moving average",
            )
            if time_model != get_param(params, "zatt_time_model", "auto"):
                set_param("zatt_time_model", time_model)

            time_window = st.number_input(
                "Time Window",
                min_value=3,
                max_value=21,
                value=int(get_param(params, "zatt_time_window", 5)),
                key="zatt_time_window",
            )
            if time_window != get_param(params, "zatt_time_window", 5):
                set_param("zatt_time_window", time_window)

        with tcol2:
            max_gain = st.number_input(
                "Max Gain",
                min_value=1.0,
                max_value=30.0,
                value=float(get_param(params, "zatt_max_gain", 10.0)),
                step=0.5,
                key="zatt_max_gain",
            )
            if max_gain != get_param(params, "zatt_max_gain", 10.0):
                set_param("zatt_max_gain", max_gain)

            boost_only = st.checkbox(
                "Boost Only (no attenuation)", value=get_param(params, "zatt_boost_only", False), key="zatt_boost_only"
            )
            if boost_only != get_param(params, "zatt_boost_only", False):
                set_param("zatt_boost_only", str(boost_only).lower())

    # Advanced Z-Attenuation Settings
    with st.expander("Advanced Settings"):
        adv_col1, adv_col2 = st.columns(2)
        with adv_col1:
            apply_gain = st.checkbox(
                "Apply Gain Correction", value=get_param(params, "zatt_apply_gain", True), key="zatt_apply_gain"
            )
            if apply_gain != get_param(params, "zatt_apply_gain", True):
                set_param("zatt_apply_gain", str(apply_gain).lower())

            boost_only_z = st.checkbox(
                "Boost Only Z",
                value=get_param(params, "zatt_boost_only_z", True),
                key="zatt_boost_only_z",
                help="Only boost (never attenuate) along Z",
            )
            if boost_only_z != get_param(params, "zatt_boost_only_z", True):
                set_param("zatt_boost_only_z", str(boost_only_z).lower())

            boost_only_t = st.checkbox(
                "Boost Only Time",
                value=get_param(params, "zatt_boost_only_t", True),
                key="zatt_boost_only_t",
                help="Only boost (never attenuate) over time",
            )
            if boost_only_t != get_param(params, "zatt_boost_only_t", True):
                set_param("zatt_boost_only_t", str(boost_only_t).lower())

        with adv_col2:
            z_chunk = st.number_input(
                "Z Chunk Size",
                min_value=8,
                max_value=128,
                value=int(get_param(params, "zatt_z_chunk", 32)),
                key="zatt_z_chunk",
                help="Z chunking for memory efficiency",
            )
            if z_chunk != get_param(params, "zatt_z_chunk", 32):
                set_param("zatt_z_chunk", z_chunk)

            xy_stride = st.number_input(
                "XY Stride",
                min_value=1,
                max_value=32,
                value=int(get_param(params, "zatt_xy_stride", 16)),
                key="zatt_xy_stride",
                help="XY subsampling for prepass",
            )
            if xy_stride != get_param(params, "zatt_xy_stride", 16):
                set_param("zatt_xy_stride", xy_stride)

            prepass_fast = st.checkbox(
                "Fast Prepass",
                value=get_param(params, "zatt_prepass_fast", True),
                key="zatt_prepass_fast",
                help="Use spatial subsampling in prepass",
            )
            if prepass_fast != get_param(params, "zatt_prepass_fast", True):
                set_param("zatt_prepass_fast", str(prepass_fast).lower())

    # Diagnostics
    with st.expander("Diagnostics & Output"):
        dcol1, dcol2 = st.columns(2)
        with dcol1:
            save_plots = st.checkbox(
                "Save Diagnostic Plots", value=get_param(params, "zatt_save_plots", True), key="zatt_save_plots"
            )
            if save_plots != get_param(params, "zatt_save_plots", True):
                set_param("zatt_save_plots", str(save_plots).lower())

            save_z_fits = st.checkbox(
                "Save Z Fit Data", value=get_param(params, "zatt_save_z_fits", True), key="zatt_save_z_fits"
            )
            if save_z_fits != get_param(params, "zatt_save_z_fits", True):
                set_param("zatt_save_z_fits", str(save_z_fits).lower())

        with dcol2:
            save_fits = st.checkbox(
                "Save Time Fit Data", value=get_param(params, "zatt_save_fits", True), key="zatt_save_fits"
            )
            if save_fits != get_param(params, "zatt_save_fits", True):
                set_param("zatt_save_fits", str(save_fits).lower())

            use_gpu = st.checkbox("Use GPU", value=get_param(params, "zatt_use_gpu", True), key="zatt_use_gpu")
            if use_gpu != get_param(params, "zatt_use_gpu", True):
                set_param("zatt_use_gpu", str(use_gpu).lower())


def render_denoise_tab(params: dict):
    """Render Cellpose 3 Denoising settings."""
    st.markdown("### Cellpose 3 Denoising")

    col1, col2 = st.columns([2, 1])
    with col1:
        denoise_enabled = st.checkbox(
            "Enable Denoising",
            value=get_param(params, "denoise_enabled", False),
            key="denoise_enabled",
            help="Use Cellpose 3 neural network denoising",
        )
        if denoise_enabled != get_param(params, "denoise_enabled", False):
            set_param("denoise_enabled", str(denoise_enabled).lower())

    with col2:
        skip_dn = st.checkbox(
            "Skip if exists", value=get_param(params, "denoise_skip_if_exists", True), key="denoise_skip_if_exists"
        )
        if skip_dn != get_param(params, "denoise_skip_if_exists", True):
            set_param("denoise_skip_if_exists", str(skip_dn).lower())

    if not denoise_enabled:
        return

    # Display input/output paths
    project_root = Path(get_state("project_root", "project"))
    paths = _render_path_display(project_root, params, "denoise")

    # Model and method
    mcol1, mcol2 = st.columns(2)

    with mcol1:
        model_options = ["denoise_cyto3", "denoise_cyto2", "denoise_nuclei", "deblur_cyto3"]
        current_model = get_param(params, "denoise_model", "denoise_cyto3")
        if current_model not in model_options:
            current_model = "denoise_cyto3"
        denoise_model = st.selectbox(
            "Denoise Model", options=model_options, index=model_options.index(current_model), key="denoise_model"
        )
        if denoise_model != get_param(params, "denoise_model", "denoise_cyto3"):
            set_param("denoise_model", denoise_model)

    with mcol2:
        current_method = get_param(params, "denoise_method", "dynamic")
        if current_method not in DENOISE_METHOD_DISPLAY:
            current_method = "dynamic"
        denoise_method = st.radio(
            "Rescaling Method",
            options=list(DENOISE_METHOD_DISPLAY.keys()),
            index=list(DENOISE_METHOD_DISPLAY.keys()).index(current_method),
            key="denoise_method",
            format_func=lambda x: DENOISE_METHOD_DISPLAY.get(x, x),
            horizontal=True,
            help="Dynamic: auto-adjust per image. Constant: fixed scaling.",
        )
        if denoise_method != get_param(params, "denoise_method", "dynamic"):
            set_param("denoise_method", denoise_method)

    # Input source selection - use centralized options from folder_naming
    st.markdown("**Input Source:**")
    input_source_options = get_step_input_options("denoise")
    current_input_source = get_param(params, "denoise_input_source", "auto")
    if current_input_source not in input_source_options:
        current_input_source = "auto"

    input_col1, input_col2 = st.columns([1, 2])
    with input_col1:
        input_source = st.selectbox(
            "Input Source",
            options=input_source_options,
            format_func=get_input_source_display_name,
            index=input_source_options.index(current_input_source),
            key="denoise_input_source",
            help="Select the specific folder to use as input for denoising",
        )
        if input_source != get_param(params, "denoise_input_source", "auto"):
            set_param("denoise_input_source", input_source)

    with input_col2:
        if input_source == "custom":
            custom_path = st.text_input(
                "Custom Input Path",
                value=get_param(params, "denoise_input_path", ""),
                key="denoise_input_path",
                help="Path to input directory for denoising",
            )
            if custom_path != get_param(params, "denoise_input_path", ""):
                set_param("denoise_input_path", custom_path)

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

        # Initialize checkbox state from CSV only on first render
        for i in range(channel_count):
            checkbox_key = f"denoise_ch_{proj_hash}_{i}"
            if checkbox_key not in st.session_state:
                st.session_state[checkbox_key] = dn_select_all or i in current_dn_indices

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
    else:
        st.info("Load data first to see channel names")

    # Show Constant Rescaling parameters when constant method is selected
    if denoise_method == "constant":
        render_constant_rescaling_ui(params, paths)

    # Advanced settings - show different options based on rescaling method
    # Dynamic mode: Normalization, P Low/High, Eval Mode, GPU
    # Constant mode: Eval Mode, GPU only (rescaling is handled in Constant Rescaling section)
    if denoise_method == "dynamic":
        with st.expander("Advanced Denoise Settings (Dynamic Mode)"):
            st.caption("These settings control how each timepoint is normalized before denoising.")
            acol1, acol2 = st.columns(2)

            with acol1:
                norm_options = ["none", "minmax", "percentile"]
                current_norm = get_param(params, "denoise_norm", "percentile")
                if current_norm not in norm_options:
                    current_norm = "percentile"
                denoise_norm = st.selectbox(
                    "Normalization", options=norm_options, index=norm_options.index(current_norm), key="denoise_norm"
                )
                if denoise_norm != get_param(params, "denoise_norm", "percentile"):
                    set_param("denoise_norm", denoise_norm)

                if denoise_norm == "percentile":
                    p_low = st.number_input(
                        "P Low", 0.0, 50.0, float(get_param(params, "denoise_p_low", 1.0)), key="denoise_p_low"
                    )
                    p_high = st.number_input(
                        "P High", 50.0, 100.0, float(get_param(params, "denoise_p_high", 99.0)), key="denoise_p_high"
                    )
                    if p_low != get_param(params, "denoise_p_low", 1.0):
                        set_param("denoise_p_low", p_low)
                    if p_high != get_param(params, "denoise_p_high", 99.0):
                        set_param("denoise_p_high", p_high)

            with acol2:
                eval_options = ["3d", "slice"]
                current_eval = get_param(params, "denoise_eval_mode", "3d")
                if current_eval not in eval_options:
                    current_eval = "3d"
                eval_mode = st.selectbox(
                    "Evaluation Mode",
                    options=eval_options,
                    index=eval_options.index(current_eval),
                    key="denoise_eval_mode",
                    help="3d: full volume (recommended), slice: 2D slice-by-slice",
                )
                if eval_mode != get_param(params, "denoise_eval_mode", "3d"):
                    set_param("denoise_eval_mode", eval_mode)

                use_gpu = st.checkbox(
                    "Use GPU", value=get_param(params, "denoise_use_gpu", True), key="denoise_use_gpu"
                )
                if use_gpu != get_param(params, "denoise_use_gpu", True):
                    set_param("denoise_use_gpu", str(use_gpu).lower())
    else:
        # Constant mode - only show eval mode and GPU options
        with st.expander("Denoise Execution Settings"):
            acol1, acol2 = st.columns(2)

            with acol1:
                eval_options = ["3d", "slice"]
                current_eval = get_param(params, "denoise_eval_mode", "3d")
                if current_eval not in eval_options:
                    current_eval = "3d"
                eval_mode = st.selectbox(
                    "Evaluation Mode",
                    options=eval_options,
                    index=eval_options.index(current_eval),
                    key="denoise_eval_mode",
                    help="3d: full volume (recommended), slice: 2D slice-by-slice",
                )
                if eval_mode != get_param(params, "denoise_eval_mode", "3d"):
                    set_param("denoise_eval_mode", eval_mode)

            with acol2:
                use_gpu = st.checkbox(
                    "Use GPU", value=get_param(params, "denoise_use_gpu", True), key="denoise_use_gpu"
                )
                if use_gpu != get_param(params, "denoise_use_gpu", True):
                    set_param("denoise_use_gpu", str(use_gpu).lower())

    # CP3 Environment Settings
    with st.expander("Cellpose 3 Environment"):
        st.markdown("Configure how to run Cellpose 3 for denoising.")

        # Environment type selection
        env_type_options = ["conda", "uv", "venv", "direct"]
        current_env_type = get_param(params, "cp3_env_type", "conda")
        if current_env_type not in env_type_options:
            current_env_type = "conda"
        env_type = st.selectbox(
            "Environment Type",
            options=env_type_options,
            index=env_type_options.index(current_env_type),
            key="cp3_env_type",
            help="conda: use conda environment, uv: use uv-managed venv, venv: standard venv, direct: explicit Python path",
        )
        if env_type != get_param(params, "cp3_env_type", "conda"):
            set_param("cp3_env_type", env_type)

        if env_type == "conda":
            env_name = st.text_input(
                "Conda Environment Name",
                value=get_param(params, "cp3_env_name", "bfs2-cp3"),
                key="cp3_env_name",
                help="Name of conda environment with Cellpose 3",
            )
            if env_name != get_param(params, "cp3_env_name", "bfs2-cp3"):
                set_param("cp3_env_name", env_name)

        elif env_type in ["uv", "venv"]:
            env_path = st.text_input(
                f"{'uv' if env_type == 'uv' else 'Venv'} Environment Path",
                value=get_param(params, "cp3_env_path", ""),
                key="cp3_env_path",
                help=f"Path to {env_type} virtual environment directory",
            )
            if env_path != get_param(params, "cp3_env_path", ""):
                set_param("cp3_env_path", env_path)

        else:  # direct
            python_path = st.text_input(
                "Python Executable Path",
                value=get_param(params, "cp3_python", ""),
                key="cp3_python",
                help="Full path to Python executable with Cellpose 3",
            )
            if python_path != get_param(params, "cp3_python", ""):
                set_param("cp3_python", python_path)


def render_performance_tab(params: dict):
    """Render performance/parallelism settings."""
    st.markdown("### Performance Settings")

    st.markdown("**Thread Pools**")
    st.caption("Configure parallel workers for different operation types.")

    # I/O Workers - for downloads, file reading/writing
    # Optimal for ND2: 4 workers. For fast NVMe (7GB/s), can go higher.
    io_workers = st.slider(
        "I/O Workers",
        min_value=1,
        max_value=64,
        value=int(get_param(params, "io_workers", 4)),
        key="io_workers",
        help="Parallel workers for file I/O. Controls concurrent extraction jobs AND threads per ND2 read. "
        "Memory scales with this value (each job holds a Z-stack in RAM). Start low: 4-8.",
    )
    set_param("io_workers", io_workers)

    # CPU Workers - for CPU-bound operations (black ref, z-attenuation)
    # For high-core CPUs (13900K=32 threads, Threadripper=64+), allow up to 64 workers
    cpu_workers = st.slider(
        "CPU Workers",
        min_value=1,
        max_value=64,
        value=int(get_param(params, "cpu_workers", 8)),
        key="cpu_workers",
        help="Parallel threads for CPU-bound operations (black reference, z-attenuation). Recommended: 1.5x your thread count.",
    )
    set_param("cpu_workers", cpu_workers)

    # GPU Workers - for GPU-bound operations (denoising)
    gpu_workers = st.slider(
        "GPU Workers",
        min_value=1,
        max_value=32,
        value=int(get_param(params, "gpu_workers", 2)),
        key="gpu_workers",
        help="Thread pool size for denoise subprocess. More threads = better GPU utilization via I/O pipelining.",
    )
    set_param("gpu_workers", gpu_workers)

    st.markdown("**Multi-GPU Scheduler**")
    st.caption("Used by GPU preprocessing stages (z-attenuation and denoise).")

    from bfs2.utils.gpu_scheduler import detect_gpus

    gpus = detect_gpus()
    if gpus:
        gpu_labels = [f"GPU {gid}: {name} ({mem // (1024**3)} GB)" for gid, name, mem in gpus]
        gpu_id_by_label = {label: gid for label, (gid, _, _) in zip(gpu_labels, gpus)}

        saved_ids_str = str(get_param(params, "gpu_devices", get_param(params, "gpu_device", "0")))
        saved_ids = {int(x.strip()) for x in saved_ids_str.split(",") if x.strip().isdigit()}
        default_labels = [lbl for lbl, gid in gpu_id_by_label.items() if gid in saved_ids]
        if not default_labels:
            default_labels = [gpu_labels[0]]

        selected = st.multiselect(
            "GPU Devices",
            options=gpu_labels,
            default=default_labels,
            key="gpu_devices_select",
            help="Select one or more GPUs for preprocessing (z-attenuation, denoise).",
        )
        selected_ids = sorted(gpu_id_by_label[lbl] for lbl in selected) if selected else [gpus[0][0]]
        gpu_devices_str = ",".join(str(i) for i in selected_ids)
        if gpu_devices_str != saved_ids_str:
            set_param("gpu_devices", gpu_devices_str, save=True)

        primary_device = selected_ids[0]
        if primary_device != int(get_param(params, "gpu_device", 0)):
            set_param("gpu_device", primary_device, save=True)
    else:
        st.info("No GPU detected. GPU preprocessing stages will use CPU.")

    gpu_slots = st.number_input(
        "GPU Slots Per Device",
        min_value=1,
        max_value=16,
        value=int(get_param(params, "gpu_slots_per_device", 1)),
        key="gpu_slots_per_device",
        help="Maximum in-flight GPU tasks per selected device.",
    )
    if gpu_slots != int(get_param(params, "gpu_slots_per_device", 1)):
        set_param("gpu_slots_per_device", gpu_slots)

    gpu_auto_tune = st.checkbox(
        "Auto-Tune GPU Slots",
        value=get_param(params, "gpu_auto_tune", True),
        key="gpu_auto_tune",
        help="Automatically cap slots per device using available VRAM.",
    )
    if gpu_auto_tune != get_param(params, "gpu_auto_tune", True):
        set_param("gpu_auto_tune", str(gpu_auto_tune).lower())

    st.markdown("---")
    st.markdown("**Stage Parallelism**")
    st.caption("Control how many files/scenes are processed concurrently at each pipeline stage.")

    # Parallel Scenes - how many scenes processed concurrently per stage
    parallel_scenes = st.slider(
        "Parallel Scenes",
        min_value=1,
        max_value=16,
        value=int(get_param(params, "parallel_scenes", 4)),
        key="parallel_scenes",
        help="Number of scenes to process in parallel at each stage. Higher = more memory usage. Network sources: keep at 2-4. Local NVMe: can go higher (8-16).",
    )
    set_param("parallel_scenes", parallel_scenes)


def render_run_section(params: dict):
    """Render the run button and status."""
    enabled_stages = []
    if get_param(params, "blackref_enabled", False):
        enabled_stages.append("Black Reference")
    if get_param(params, "zatt_enabled", False):
        enabled_stages.append("Z-Attenuation")
    if get_param(params, "denoise_enabled", False):
        enabled_stages.append("Denoise")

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

    if not raw_path and preprocessed_dir.exists():
        # Find existing preprocessed folders
        preproc_folders = sorted([d.name for d in preprocessed_dir.iterdir() if d.is_dir()])
        if preproc_folders:
            st.markdown("#### Continue from Existing Data")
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
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Save Parameters", key="save_params_preproc"):
            from ..params import save_params_csv_simple

            save_params_csv_simple()
            st.success("Parameters saved to CSV")

    with col2:
        if enabled_stages:
            if st.button("Save & Run Preprocessing", type="primary", key="run_preproc_btn"):
                from bfs2.utils.stop_flag import clear_stop

                from ..params import save_params_csv_simple

                save_params_csv_simple()
                clear_stop(project_root)  # Clear any stale stop flag
                run_preprocessing_action(params)
        else:
            st.warning("No preprocessing stages enabled")

    with col3:
        if st.button("Stop Processing", key="stop_preproc"):
            from bfs2.utils.stop_flag import request_stop

            request_stop(project_root)
            st.warning("Stop requested - processing will stop after current task completes")


def run_preprocessing_action(params: dict):
    """Run preprocessing with current parameters."""
    from bfs2.api import run_preprocessing
    from bfs2.types import PreprocessRequest

    from ..params import batch_update_params, reload_params_from_csv
    from ..widget_collectors import collect_preprocess_widgets

    # Step 1: Collect all widget values from session_state and save to CSV atomically
    widget_values = collect_preprocess_widgets()
    batch_update_params(widget_values, save=True)

    # Step 2: Reload params from CSV to get the freshly saved values
    params = reload_params_from_csv()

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

    project_root = Path(get_state("project_root", "project"))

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
        if csv_path and Path(csv_path).exists():
            import pandas as pd

            try:
                df = pd.read_csv(csv_path)
                # Use CSV as input if it has multiple rows (per-scene entries) or scene column
                if len(df) > 1 or "scene" in df.columns:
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
            if "selected" in dataset_df.columns and "scene" in dataset_df.columns:
                selected_rows = dataset_df[dataset_df["selected"]]
                if len(selected_rows) > 0:
                    single_path_scenes = sorted(selected_rows["scene"].unique().tolist())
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
    # Output dir should be project_root - the orchestrator creates /preprocessed/ subdirs
    output_dir = project_root

    # Parse scene selection - convert "all" or "0,1,2" to list of ints
    scenes_param = get_param(params, "scene", "all")
    scenes_list = None
    if scenes_param and scenes_param != "all":
        try:
            scenes_list = [int(s.strip()) for s in str(scenes_param).split(",") if s.strip()]
        except ValueError:
            scenes_list = None  # Fall back to all scenes

    with st.spinner("Running preprocessing..."):
        try:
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

            # Get BR path from state (set in Load Data page)
            br_path_str = get_state("br_path_input", "")
            br_path = Path(br_path_str) if br_path_str else None

            request = PreprocessRequest(
                input_path=input_path,
                output_dir=output_dir,  # Orchestrator creates preprocessed/ subdirs
                scenes=request_scenes,  # Pass selected scenes (None = all, or per-row from CSV)
                save_raw=get_param(params, "save_raw", False),
                black_reference=blackref_enabled,
                black_reference_mode=blackref_mode,
                black_reference_offset=int(get_param(params, "blackref_pixel_offset", 100)),
                black_reference_path=br_path,
                z_attenuation=zatt_enabled,
                z_attenuation_method=get_param(params, "zatt_z_model", "exp"),
                denoise=denoise_enabled,
                denoise_model=get_param(params, "denoise_model", "denoise_cyto3"),
                crop_enabled=crop_enabled,
                crop_percentage=int(get_param(params, "crop_percentage", 100)),
                crop_roi_channel=int(get_param(params, "crop_roi_channel", 0)),
                crop_use_gpu=get_param(params, "crop_use_gpu", True),
                gpu_device=_primary_gpu(get_param(params, "gpu_devices", get_param(params, "gpu_device", 0))),
                gpu_devices=_parse_gpu_ids(get_param(params, "gpu_devices", get_param(params, "gpu_device", "0"))),
                gpu_slots_per_device=int(get_param(params, "gpu_slots_per_device", 1)),
                gpu_auto_tune=get_param(params, "gpu_auto_tune", True),
                # Pass full params dict for channel metadata (channel_count, ch*_name)
                extra_params=params,
            )

            result = run_preprocessing(request)

            if result.success:
                st.success(f"Preprocessing complete! Output: {output_dir}")
                set_state("preprocess_result", result.to_dict())
                # Store the preprocessing folder name for downstream steps
                set_param("preproc_output_folder", output_folder)
                set_state("preproc_output_folder", output_folder)
                add_completed_stage("preprocessing")
            else:
                st.error(f"Preprocessing failed: {result.error_message}")

        except Exception as e:
            st.error(f"Preprocessing error: {e}")
