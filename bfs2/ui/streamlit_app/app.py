"""
BFS2 Streamlit Application Main Entry Point.

This module provides the main entry point for the BFS2 Streamlit GUI.
It handles:
- Page routing and navigation
- Session state initialization
- Logging configuration
- Layout and theming

Usage:
    streamlit run bfs2/ui/streamlit_app/app.py
    # or
    bfs-ui
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import NamedTuple

import streamlit as st

from .assistant_panel import (
    consume_assistant_updates,
    finish_assistant_press,
    is_claude_window,
    open_claude_window_project,
    render_assistant_panel,
    render_assistant_watcher,
    render_claude_window,
    render_page_changes,
)
from .assistant_sync import follow_assistant_project, render_assistant_sync, sync_assistant_work
from .examples import DOCS_BASE_URL, render_examples_page
from .native_dialog import native_dialogs_available, pick_file, pick_folder, start_folder
from .params import get_param, get_params, set_param
from .params import load_params_csv_simple as load_params_csv
from .params import save_params_csv_simple as save_params_csv
from .script_control import SCRIPT_CONTROL_EXCEPTIONS, is_rerun
from .stage_jobs import render_sidebar_jobs
from .state import (
    STAGES,
    get_state,
    init_state,
    is_stage_completed,
    restore_completed_stages_from_disk,
    set_state,
    sync_widget_state_from_params,
)
from .state_manager import sm
from .ui_kit import advanced_expander, inject_global_css, page_header, section, status_badge

# Also the taskbar/window icon when the launcher opens BFS2 as an app window.
PAGE_ICON = Path(__file__).with_name("assets") / "bfs2_icon.png"


def configure_page():
    """Configure Streamlit page settings."""
    st.set_page_config(
        page_title="BFS2 - Bioimage Feature Suite",
        page_icon=str(PAGE_ICON) if PAGE_ICON.is_file() else ":material/biotech:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_global_css()


@st.cache_resource
def _detect_gpu_status() -> tuple[str, str, bool]:
    """Detect GPU availability once and cache for the session."""
    torch_status = "PyTorch: not installed"
    cupy_status = "CuPy: not installed"
    gpu_available = False

    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            torch_status = f"PyTorch: {gpu_name[:20]}..."
            gpu_available = True
        else:
            torch_status = "PyTorch: CPU-only"
    except Exception as e:
        torch_status = f"PyTorch: unavailable ({type(e).__name__})"

    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() > 0:
            props = cp.cuda.runtime.getDeviceProperties(0)
            raw_name = props.get("name", b"CUDA GPU")
            if isinstance(raw_name, bytes):
                gpu_name = raw_name.decode("utf-8", errors="ignore")
            else:
                gpu_name = str(raw_name)
            cupy_status = f"CuPy: {gpu_name[:20]}..."
            gpu_available = True
        else:
            cupy_status = "CuPy: no CUDA device"
    except ImportError:
        pass
    except Exception as e:
        cupy_status = f"CuPy: unavailable ({type(e).__name__})"

    return torch_status, cupy_status, gpu_available


class NavPage(NamedTuple):
    label: str
    icon: str
    page_key: str


NAV_GROUPS: tuple[tuple[str, tuple[NavPage, ...]], ...] = (
    (
        "Get started",
        (
            NavPage("Home", "home", "home"),
            NavPage("Learn & Examples", "school", "examples"),
        ),
    ),
    (
        "Analyze",
        (
            NavPage("Load Data", "upload_file", "load_data"),
            NavPage("Preprocess", "auto_fix_high", "preprocessing"),
            NavPage("Segment", "bubble_chart", "segmentation"),
            NavPage("Features", "query_stats", "features"),
            NavPage("Classify", "category", "classification"),
            NavPage("Profile", "hub", "profiling"),
            NavPage("Track", "route", "tracking"),
            NavPage("Plugins", "extension", "plugins"),
            NavPage("Postprocess", "inventory_2", "postprocessing"),
        ),
    ),
    (
        "Review & automate",
        (
            NavPage("Visualize", "visibility", "visualization"),
            NavPage("Pipeline", "account_tree", "pipeline"),
            NavPage("Settings", "settings", "settings"),
        ),
    ),
)


def nav_button_icon(icon: str, completed: bool) -> str:
    return ":material/check_circle:" if completed else f":material/{icon}:"


def abbreviate_path(path: str, limit: int = 32) -> str:
    """Keep the tail of a long path, cut at a folder boundary, so it fits the sidebar in two lines."""
    if len(path) <= limit:
        return path
    tail = path[-limit:]
    cut = min((i for i in (tail.find("/"), tail.find("\\")) if i >= 0), default=-1)
    return f"...{tail[cut:] if cut >= 0 else tail}"


def _select_project_folder(folder: Path) -> None:
    """Open ``folder`` as the project and rerun (the Browse… dialog and "Select This" both land here)."""
    # Pending value: applied before the Project Root text_input on the next run, which
    # avoids Streamlit's error for writing a widget's key after it is created.
    set_state("_pending_project_root", str(folder))
    set_state("browse_dir_path", str(folder))
    # Also update non-widget project_root state now so init_params reads the new CSV
    # location (not the previous project's).
    from .project_switch import open_project

    open_project(str(folder))
    # Force sync so widget state matches the new project's CSV values
    sync_widget_state_from_params(get_params())
    st.rerun()


def _read_params_table(source):
    """Read a parameters CSV as text, so a value such as ``1`` is not saved back as ``1.0``.

    pandas parses a Value column of numbers with a blank cell as floats; parameters are
    strings, and the project CSV must keep what the user wrote.
    """
    import pandas as pd

    return pd.read_csv(source, dtype=str, keep_default_na=False)


def _import_params_csv(df, configs_path: Path, params_path: Path) -> bool:
    """Make ``df`` this project's parameters CSV; False (with an error shown) if it is not one."""
    # Validate this is a processing_parameters CSV (must have Parameter and Value columns)
    required_cols = {"Parameter", "Value"}
    if not required_cols.issubset(set(df.columns)):
        st.error(f"Invalid parameters CSV. Must have 'Parameter' and 'Value' columns. Found: {list(df.columns)[:5]}...")
        return False
    configs_path.mkdir(parents=True, exist_ok=True)
    from .params import save_params_csv as save_csv_func

    save_csv_func(params_path, df.to_dict(orient="records"))
    load_params_csv(str(params_path))
    set_state("params_csv_path", str(params_path))
    # Its stages_completed and project_root rows describe the project it came from, not this one:
    # this project's outputs decide what ran, and its folder is the root, as open_project stamps it.
    restore_completed_stages_from_disk(configs_path.parent)
    set_param("project_root", str(configs_path.parent), save=True)
    return True


def _after_params_import(message: str) -> None:
    """Show ``message`` and rerun with every widget reading the imported parameters.

    The sidebar widgets above the import already rendered with the old values, so without the
    sync and rerun they kept them until the next interaction. A toast survives the rerun.
    """
    st.toast(message, icon=":material/check_circle:")
    sync_widget_state_from_params(get_params())
    st.rerun()


def render_sidebar():
    """Render the sidebar navigation with project management."""
    if PAGE_ICON.is_file():
        st.logo(str(PAGE_ICON), size="large")
    with st.sidebar:
        st.markdown("**BFS2**")
        st.caption("Bioimage Feature Suite 2.0")

        # ==================== PROJECT SETTINGS ====================
        # Project root directory - only update if changed
        current_project = get_state("project_root", "project")

        # Check for pending project root (set by Browse Directory "Select This" button)
        # Must be applied BEFORE the widget is created to avoid Streamlit's widget-key error
        pending_root = get_state("_pending_project_root")
        if pending_root:
            current_project = pending_root
            set_state("project_root", pending_root)
            set_state("_pending_project_root", None)  # Clear the pending value
            st.session_state["sidebar_project_root"] = pending_root

        # Initialize widget key from current project (no value= to avoid double-bind)
        if "sidebar_project_root" not in st.session_state:
            st.session_state["sidebar_project_root"] = current_project

        # Without a project root, every parameter is read from (and written to) a
        # blank CSV under the install directory. That is indistinguishable from a
        # project whose values happen to be unset, which is how a session ended up
        # reading defaults while appearing to be configured.
        from .params import using_fallback_project_root

        project_card = st.container(border=True)
        with project_card:
            project_summary = st.container()
            change_project = st.expander(
                "Change project", expanded=using_fallback_project_root(current_project), icon=":material/folder_open:"
            )
        with change_project:
            st.text_input("Project Root", key="sidebar_project_root", help="Directory for all output files")
            if native_dialogs_available(st.context.ip_address) and st.button(
                "Browse…",
                key="browse_project_native",
                icon=":material/folder_open:",
                width="stretch",
                help="Choose the project folder in your system's folder dialog, starting at the current project",
            ):
                chosen = pick_folder(start_folder(current_project), "Choose the BFS2 project folder")
                if chosen is not None:
                    _select_project_folder(chosen)
        project_root = st.session_state.get("sidebar_project_root", current_project)

        with project_summary:
            st.markdown(f"**{Path(project_root).name or project_root}**" if project_root else "**No project**")
            st.caption(abbreviate_path(str(project_root)), help=str(project_root))
            if using_fallback_project_root(project_root):
                st.warning(
                    "**No project loaded.** Parameters are being read from a scratch file under the "
                    "install directory, not from a project. Voxel sizes, filename pattern and input "
                    "path will all read blank. Set a Project Root above, or import a "
                    "processing_parameters.csv, before configuring Load Data.",
                    icon=":material/warning:",
                )
        if project_root != current_project:
            from .project_switch import open_project

            open_project(project_root)
            set_state("browse_dir_path", str(project_root))  # browse from the new project, not the old one
            # sync_widget_state_from_params runs later in main() (line ~627)
            # so widget state will be updated before pages render.
            # Do NOT call st.rerun() here — it causes a rerun loop that
            # prevents navigation buttons from working.

        # Browse directory functionality
        with change_project:
            st.caption("Browse folders")
            browse_path = get_state("browse_dir_path", str(current_project) if current_project else str(Path.cwd()))
            browse_dir = Path(browse_path)

            # Ensure browse_dir exists, fallback to cwd
            if not browse_dir.exists():
                browse_dir = Path.cwd()
                set_state("browse_dir_path", str(browse_dir))

            st.caption(f"Current: {abbreviate_path(str(browse_dir))}", help=str(browse_dir))

            # Navigation buttons
            if st.button("Parent", key="browse_parent", icon=":material/arrow_upward:", width="stretch"):
                parent = browse_dir.parent
                if parent.exists():
                    set_state("browse_dir_path", str(parent))
                    st.rerun()
            if st.button("Select This", key="browse_select", type="primary", width="stretch"):
                _select_project_folder(browse_dir)

            # List subdirectories
            try:
                subdirs = sorted([d for d in browse_dir.iterdir() if d.is_dir() and not d.name.startswith(".")])[:20]
                if subdirs:
                    selected_subdir = st.selectbox(
                        "Subdirectories",
                        options=["(Select to navigate)"] + [d.name for d in subdirs],
                        key="browse_subdir_select",
                        label_visibility="collapsed",
                    )
                    if selected_subdir != "(Select to navigate)":
                        new_path = browse_dir / selected_subdir
                        if new_path.exists():
                            set_state("browse_dir_path", str(new_path))
                            st.rerun()
                else:
                    st.caption("No subdirectories")
            except PermissionError:
                st.warning("Permission denied")

            # Create project directory if needed
            project_path = Path(project_root)
            if st.button("Create Project Dir", key="create_proj_btn", icon=":material/create_new_folder:"):
                from .params import ensure_project_dir_synced

                ensure_project_dir_synced(project_root, file_list_csv=get_state("csv_filepath"))
                st.success(f"Created: {project_path}")

        # Use configs subfolder for processing_parameters.csv
        configs_path = project_path / "configs"
        params_path = configs_path / "processing_parameters.csv"

        # Parameters CSV management. Open by default: importing a parameters CSV is a
        # first step for most sessions, and a collapsed section hid it.
        with st.expander("Parameters", icon=":material/tune:", expanded=True):
            parameter_actions = st.container()
            if native_dialogs_available(st.context.ip_address) and st.button(
                "Import CSV…",
                key="browse_params_csv_native",
                icon=":material/upload_file:",
                help="Import a processing_parameters.csv chosen in your system's file dialog, "
                "starting in this project's configs folder",
            ):
                chosen = pick_file(start_folder(configs_path, project_path), "Import a BFS2 processing_parameters.csv")
                if chosen is not None:
                    imported = False
                    try:
                        imported = _import_params_csv(_read_params_table(chosen), configs_path, params_path)
                    except Exception as e:
                        st.error(f"Import failed: {e}")
                    if imported:
                        _after_params_import(f"Parameters imported from {chosen.name}")
            # Import CSV via file uploader (drag & drop support)
            uploaded_csv = st.file_uploader(
                "Import Parameters CSV",
                type=["csv"],
                key="sidebar_csv_uploader",
                help="Upload a processing_parameters.csv file (must have Parameter, Value columns)",
            )
            if uploaded_csv is not None:
                # Only process if not already processed
                upload_key = f"processed_{uploaded_csv.name}_{uploaded_csv.size}"
                if not get_state(upload_key):
                    imported = False
                    try:
                        imported = _import_params_csv(_read_params_table(uploaded_csv), configs_path, params_path)
                    except Exception as e:
                        st.error(f"Import failed: {e}")
                    if imported:
                        set_state(upload_key, True)
                        _after_params_import("Parameters imported!")

        with parameter_actions:
            action_row = st.container(horizontal=True)
            with action_row:
                load_clicked = st.button(
                    "Load", key="load_csv_btn", help="Load from project folder", icon=":material/folder_open:"
                )
                save_clicked = st.button(
                    "Save", key="save_csv_btn", help="Save to project folder", icon=":material/save:"
                )

            if load_clicked:
                # Try configs subfolder first, then project root for backwards compatibility
                loaded_path = None
                if params_path.exists():
                    loaded_path = params_path
                elif (project_path / "processing_parameters.csv").exists():
                    loaded_path = project_path / "processing_parameters.csv"

                if loaded_path:
                    load_params_csv(str(loaded_path))
                    set_state("params_csv_path", str(loaded_path))
                    restore_completed_stages_from_disk(project_root)
                    fresh_params = get_params()
                    sync_widget_state_from_params(fresh_params)
                    st.rerun()
                else:
                    st.warning("No CSV found")

            if save_clicked:
                # Ensure configs directory exists
                configs_path.mkdir(parents=True, exist_ok=True)
                # Ensure project_root is saved to the CSV
                from .params import update_params_in_csv

                update_params_in_csv(params_path, {"project_root": project_root}, stage_hint="io")
                save_params_csv(str(params_path))
                st.success("Saved to configs/")

            # Export/download button - check both locations
            export_path = None
            if params_path.exists():
                export_path = params_path
            elif (project_path / "processing_parameters.csv").exists():
                export_path = project_path / "processing_parameters.csv"

            if export_path:
                with action_row:
                    try:
                        st.download_button(
                            "Export",
                            data=export_path.read_text(),
                            file_name="processing_parameters.csv",
                            mime="text/csv",
                            key="export_csv_btn",
                            icon=":material/download:",
                        )
                    except Exception:
                        pass

        # ==================== NAVIGATION ====================
        current_page = get_state("current_page", "home")

        for group, pages in NAV_GROUPS:
            st.caption(group)
            with st.container(gap="xxsmall"):
                for label, icon, page_key in pages:
                    completed = is_stage_completed(page_key) or is_stage_completed(page_key.replace("_", ""))
                    if st.button(
                        label,
                        key=f"nav_{page_key}",
                        type="primary" if page_key == current_page else "secondary",
                        icon=nav_button_icon(icon, completed),
                        width="stretch",
                    ):
                        if page_key != current_page:
                            set_state("current_page", page_key)
                            st.rerun()

        if project_root:
            render_sidebar_jobs(Path(project_root), current_page=current_page)
            render_assistant_sync(str(project_root))
            render_assistant_watcher(current_page)

        st.divider()

        # ==================== SYSTEM ====================
        st.caption("System")
        completed_count = sum(1 for stage in STAGES if is_stage_completed(stage))
        torch_status, cupy_status, gpu_available = _detect_gpu_status()
        with st.container(horizontal=True):
            status_badge(
                f"{completed_count}/{len(STAGES)} stages",
                "success" if completed_count == len(STAGES) else "info" if completed_count else "neutral",
            )
            status_badge("GPU available" if gpu_available else "No GPU", "success" if gpu_available else "neutral")
        st.caption(torch_status)
        st.caption(cupy_status)

        try:
            from bfs2 import __version__

            st.caption(f"BFS2 v{__version__}")
        except ImportError:
            st.caption("BFS2")


def render_home_page():
    """Render the home page."""
    page_header(
        "Home",
        subtitle="From microscopy images to measurable biology: restore images, segment cells, and explore "
        "their shape, behavior and organization.",
    )

    params = get_params()
    project_root = get_state("project_root", "")
    missing = st.session_state.get("_missing_last_project_root")
    if missing:
        st.warning(
            f"The last project folder was not found: {missing}. If it moved or its drive is not "
            "connected, reconnect it and reload, or choose the folder again in the sidebar. The "
            "project shown below is the default one, not your last project."
        )
    with st.container(border=True):
        # `or str(project_root)`: a filesystem root has an empty .name, so the
        # heading would read "Current project:" with no identity at all.
        project_label = Path(project_root).name or str(project_root)
        st.subheader(f"Current project: {project_label}" if project_root else "Choose a project to begin")
        st.caption(str(project_root) if project_root else "Set your project folder in the sidebar.")
        raw_path = get_param(params, "raw", "")
        filelist_df = get_state("filelist_df")
        input_col, status_col, action_col = st.columns(3)
        with input_col:
            if get_param(params, "input_mode", "") == "CSV File of Paths":
                count = len(filelist_df) if filelist_df is not None else 0
                st.metric("Filelist rows", count)
            else:
                st.metric("Input file", Path(raw_path).name if raw_path else "Not loaded")
        with status_col:
            completed = sum(1 for stage in STAGES if is_stage_completed(stage))
            st.metric("Stages marked complete", f"{completed}/{len(STAGES)}")
        with action_col:
            if st.button("Open project pipeline", key="home_pipeline", width="stretch", disabled=not project_root):
                set_state("current_page", "pipeline")
                st.rerun()
        st.caption("Review enabled stages and outputs in Pipeline. Stage status does not replace visual review.")

    render_assistant_panel()

    section("What would you like to do?")
    data_col, examples_col, results_col = st.columns(3)
    with data_col, st.container(border=True):
        st.subheader("Analyze your images")
        st.write("Choose a project folder in the sidebar, then load images and check channels and calibration.")
        if st.button("Open Load Data", key="home_load_data", type="primary", width="stretch"):
            set_state("current_page", "load_data")
            st.rerun()
    with examples_col, st.container(border=True):
        st.subheader("Learn a workflow")
        st.write("Explore worked guides for pretrained models, model fine-tuning and complete pipelines.")
        if st.button("Browse examples", key="home_examples", width="stretch"):
            set_state("current_page", "examples")
            st.rerun()
    with results_col, st.container(border=True):
        st.subheader("Inspect your results")
        st.write("Open your project's images, segmentation overlays and measurements for visual review.")
        if st.button("Open Visualize", key="home_visualize", width="stretch"):
            set_state("current_page", "visualization")
            st.rerun()

    section("Featured workflow")
    with st.container(border=True):
        st.subheader("Measure 3D spheroid wall thickness")
        st.write("Follow a spheroid from image restoration and cell segmentation to shell and lumen measurements.")
        st.caption("3D · Written guide · Downloadable example bundle awaiting validation")
        st.link_button(
            "Read the spheroid guide",
            f"{DOCS_BASE_URL}/workflows/training/3d-spheroid-thickness-pipeline.html",
        )

    with st.expander("How the pipeline fits together"):
        st.markdown("""
        1. **Load Data** — select images and confirm channels, voxel sizes and crops.
        2. **Preprocess & Segment** — restore image quality and identify nuclei or cells.
        3. **Features, Classify & Track** — measure objects and follow their behavior.
        4. **Plugins & Postprocess** — add workflow-specific measurements and export results.
        5. **Visualize** — inspect images, masks and measurements.

        Use individual stage pages to review settings. Pipeline brings your enabled stages together for a run.
        """)
        st.link_button("Open documentation", f"{DOCS_BASE_URL}/")

    debug_mode = get_param(params, "debug_mode", False)

    if debug_mode:
        with advanced_expander("Debug: Auto-Reload Settings"):
            st.caption("Quickly reload previous parameter and filelist CSVs during debugging")

            sm.checkbox(
                "Enable auto-reload on startup",
                "debug_auto_reload_cb",
                default=False,
                param_name="debug_auto_reload",
                help="When enabled, automatically loads the specified CSV files when Streamlit restarts",
            )

            col1, col2 = st.columns(2)

            with col1:
                sm.text_input(
                    "Parameters CSV Path",
                    "debug_params_csv_input",
                    default="",
                    param_name="debug_params_csv_path",
                    help="Full path to processing_parameters.csv to auto-load",
                )
                params_csv_path = sm.get("debug_params_csv_input")

                if st.button("Load Params CSV Now", key="load_debug_params"):
                    if params_csv_path and Path(params_csv_path).exists():
                        load_params_csv(params_csv_path)
                        fresh_params = get_params()
                        sync_widget_state_from_params(fresh_params)
                        st.success(f"Loaded: {Path(params_csv_path).name}")
                        st.rerun()
                    else:
                        st.error("File not found")

            with col2:
                sm.text_input(
                    "Filelist CSV Path",
                    "debug_filelist_csv_input",
                    default="",
                    param_name="debug_filelist_csv_path",
                    help="Full path to filelist CSV to auto-load",
                )
                filelist_csv_path = sm.get("debug_filelist_csv_input")

                if st.button("Load Filelist CSV Now", key="load_debug_filelist"):
                    if filelist_csv_path and Path(filelist_csv_path).exists():
                        # Load filelist and store in session state
                        import pandas as pd

                        try:
                            filelist_df = pd.read_csv(filelist_csv_path)
                            set_state("filelist_df", filelist_df)
                            set_state("filelist_csv_path", filelist_csv_path)
                            # Set input mode to CSV
                            set_param("input_mode", "CSV File of Paths")
                            st.success(f"Loaded {len(filelist_df)} rows from: {Path(filelist_csv_path).name}")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Failed to load: {e}")
                    else:
                        st.error("File not found")

            # Save current paths button
            if st.button("Save Debug Paths to Params CSV", key="save_debug_paths"):
                save_params_csv()
                st.success("Debug paths saved to parameters CSV")


def render_settings_page():
    """Render settings page."""
    page_header("Settings")

    section("GPU Settings")
    st.checkbox(
        "Enable GPU acceleration",
        value=True,
    )

    section("Logging")
    st.selectbox(
        "Log level",
        ["DEBUG", "INFO", "WARNING", "ERROR"],
        index=1,
    )

    section("Output")
    st.selectbox(
        "Default feature output format",
        ["parquet", "csv"],
    )


# Per-page "Debug Mode" checkbox session-state keys -> their default value. Any of
# these being checked turns on verbose (INFO) console logging app-wide (see
# render_current_page). ``debug_mode`` (Load Data) defaults on. Keep in sync with the
# sm.checkbox("Debug Mode", ...) keys in each page module.
DEBUG_MODE_FLAGS: dict[str, bool] = {
    "debug_mode": True,  # load_data
    "debug_mode_preproc": False,  # preprocessing
    "seg_debug_mode": False,  # segment
    "feat_debug": False,  # features
    "track_debug": False,  # track
}


_DEBUG_SNAPSHOT_KEY = "_debug_mode_snapshot"
_CONSOLE_DEBUG_KEY = "_console_debug_on"


def resolve_console_debug(session_state) -> bool:
    """Resolve the global console-verbose flag with **last-writer-wins** semantics.

    Each page's Debug Mode checkbox uses its own key; whichever one the user just
    toggled sets the single global flag, regardless of the others' states. Works by
    snapshotting all debug values each rerun and, when one differs from its
    snapshot, adopting that box's new value as the global. Mutates ``session_state``
    (snapshot + global flag). Defaults to ``debug_mode``'s default (on) on first use
    so the console is verbose out of the box.
    """
    current = {key: bool(session_state.get(key, default)) for key, default in DEBUG_MODE_FLAGS.items()}
    snapshot = session_state.get(_DEBUG_SNAPSHOT_KEY)
    if snapshot is None:
        # First render: seed the global from the primary (Load Data) box, which
        # defaults on -> verbose out of the box.
        global_on = current["debug_mode"]
    else:
        global_on = bool(session_state.get(_CONSOLE_DEBUG_KEY, current["debug_mode"]))
        # A checkbox that changed since last render is the "last writer" and wins.
        for key in DEBUG_MODE_FLAGS:
            if current[key] != bool(snapshot.get(key, DEBUG_MODE_FLAGS[key])):
                global_on = current[key]
    session_state[_DEBUG_SNAPSHOT_KEY] = current
    session_state[_CONSOLE_DEBUG_KEY] = global_on
    return global_on


def console_debug_enabled(session_state) -> bool:
    """Read the global console-verbose flag last resolved by :func:`resolve_console_debug`.

    For code that wants to emit a diagnostic without going through a logger (raw
    ``stderr`` traces that must survive the logging config). Read-only — the flag is
    owned by ``resolve_console_debug``, which runs once per rerun in the dispatcher.
    """
    return bool(session_state.get(_CONSOLE_DEBUG_KEY, DEBUG_MODE_FLAGS["debug_mode"]))


def render_current_page():
    """Render the current page based on state."""
    from .pages import (
        render_classification_page,
        render_features_page,
        render_load_data_page,
        render_pipeline_page,
        render_plugins_page,
        render_postprocessing_page,
        render_preprocessing_page,
        render_profiling_page,
        render_segment_page,
        render_track_page,
        render_visualize_page,
    )

    current_page = get_state("current_page", "home")

    # The per-page "Debug Mode" checkboxes all drive console log verbosity globally,
    # last-writer-wins: whichever box the user just toggled sets the global level.
    # Applied here in the dispatcher (runs every rerun, every page) so it holds on
    # all steps. DEBUG -> full logger.debug diagnostics + info + errors on the
    # console; WARNING -> only warnings/errors (info still goes to the JSONL log
    # file). Verbose by default.
    try:
        from bfs2.utils.logging_setup import set_console_level

        set_console_level("DEBUG" if resolve_console_debug(st.session_state) else "WARNING")
    except Exception:  # noqa: BLE001 — console verbosity is best-effort, never break a page
        pass

    page_renderers = {
        "home": render_home_page,
        "examples": render_examples_page,
        "load_data": render_load_data_page,
        "preprocessing": render_preprocessing_page,
        "segmentation": render_segment_page,
        "features": render_features_page,
        "classification": render_classification_page,
        "profiling": render_profiling_page,
        "tracking": render_track_page,
        "plugins": render_plugins_page,
        "postprocessing": render_postprocessing_page,
        "visualization": render_visualize_page,
        "pipeline": render_pipeline_page,
        "settings": render_settings_page,
    }

    renderer = page_renderers.get(current_page, render_home_page)
    render_page_changes(current_page)
    renderer()


def auto_reload_debug_settings():
    """Auto-reload parameter and filelist CSVs if debug_auto_reload is enabled."""
    # Check if already auto-loaded this session
    if get_state("_debug_auto_loaded", False):
        return

    params = get_params()
    debug_mode = get_param(params, "debug_mode", False)
    auto_reload = get_param(params, "debug_auto_reload", False)

    if not (debug_mode and auto_reload):
        return

    # Mark as loaded to prevent repeated loading
    set_state("_debug_auto_loaded", True)

    # Auto-load params CSV
    params_csv_path = get_param(params, "debug_params_csv_path", "")
    if params_csv_path and Path(params_csv_path).exists():
        try:
            load_params_csv(params_csv_path)
            # Force immediate sync so all widget state matches the CSV
            fresh_params = get_params()
            sync_widget_state_from_params(fresh_params)
            st.toast(f"Auto-loaded params: {Path(params_csv_path).name}")
        except Exception as e:
            st.warning(f"Failed to auto-load params CSV: {e}")

    # Auto-load filelist CSV
    filelist_csv_path = get_param(params, "debug_filelist_csv_path", "")
    if filelist_csv_path and Path(filelist_csv_path).exists():
        try:
            import pandas as pd

            filelist_df = pd.read_csv(filelist_csv_path)
            set_state("filelist_df", filelist_df)
            set_state("filelist_csv_path", filelist_csv_path)
            set_param("input_mode", "CSV File of Paths", save=False)
            st.toast(f"Auto-loaded filelist: {Path(filelist_csv_path).name}")
        except Exception as e:
            st.warning(f"Failed to auto-load filelist CSV: {e}")


def main():
    """Main entry point for Streamlit app."""
    from bfs2.utils.console_guard import install_console_guards

    install_console_guards()

    # Configure page
    configure_page()

    # Initialize state
    init_state()

    if is_claude_window():
        # The Claude tab: its own session on the same process, showing only the conversation.
        # It must not take Claude's page changes (the BFS tab follows them) or render BFS widgets.
        open_claude_window_project()
        get_params()
        render_claude_window()
        return

    # Configure logging
    try:
        from bfs2.utils.logging_setup import configure_logging

        project_root = Path(get_state("project_root", "project"))
        # Log files only into a project that exists: creating logs/ made the folder, and the
        # app then treated it as a real project and wrote a defaults CSV into it.
        configure_logging(log_dir=project_root / "logs" if project_root.is_dir() else None)
    except Exception:
        pass

    # configure_logging re-adds the console handler at INFO every rerun; re-apply the
    # last-known Debug Mode console level NOW so logs emitted before render_current_page
    # (e.g. widget-state hydration) also honor it. The dispatcher re-resolves toggles.
    try:
        from bfs2.utils.logging_setup import set_console_level

        set_console_level("DEBUG" if st.session_state.get(_CONSOLE_DEBUG_KEY, True) else "WARNING")
    except Exception:  # noqa: BLE001 — console verbosity is best-effort
        pass

    # Auto-restore completed stages on first load
    if not get_state("_stages_restored", False):
        project_root = get_state("project_root", "project")
        project_path = Path(project_root)
        if project_path.exists():
            restore_completed_stages_from_disk(project_root)
            set_state("_stages_restored", True)

    # Auto-reload debug settings if enabled
    auto_reload_debug_settings()

    # A project folder Claude set, a page it opened, or parameters it saved, must land before any widget renders.
    try:
        follow_assistant_project()
    except Exception:  # noqa: BLE001 - the assistant must never take the app down
        logging.getLogger(__name__).exception("Could not open the project folder Claude set")
    consume_assistant_updates()
    # Claude's background runs advance the stage list as a page run would; a project folder it set is opened.
    try:
        sync_assistant_work()
    except Exception:  # noqa: BLE001 - the assistant must never take the app down
        logging.getLogger(__name__).exception("Could not bring the app up to date with Claude's background work")

    # Hydrate widget state from processing_parameters.csv BEFORE any widgets
    # render. This must happen before render_sidebar() and render_current_page()
    # so that Streamlit widgets are "born" with the correct CSV values.
    params = get_params()
    sync_widget_state_from_params(params)

    try:
        # Render sidebar (widgets created AFTER sync populated session_state)
        render_sidebar()

        # Render current page
        render_current_page()
    except SCRIPT_CONTROL_EXCEPTIONS as exc:
        # A page that reruns before drawing Claude's button keeps the click for that next run.
        if not is_rerun(exc):
            finish_assistant_press()
        raise
    else:
        finish_assistant_press()
    finally:
        # All widgets for this run have rendered (or rendering raised) —
        # release the on_change-write pause set by reload helpers so a
        # render exception can't leave callbacks paused across reruns.
        if st.session_state.get("_widget_callbacks_paused", False):
            st.session_state["_widget_callbacks_paused"] = False


if __name__ == "__main__":
    main()
