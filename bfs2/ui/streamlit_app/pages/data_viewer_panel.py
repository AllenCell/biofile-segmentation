"""
Streamlit launcher/status panel for the interactive Data Viewer.

This is a thin control surface: the actual dashboard runs as a separate process
in its own native window (see ``bfs2/ui/dashboard/launch.py``). The panel
discovers the result artifacts, shows whether the dashboard window is alive, and
offers Open/Update/Stop controls. A single window is reused per session — if one
is already alive, "Update" pushes a ``set_sources`` IPC command instead of
spawning a second process.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import streamlit as st

from bfs2.analytics.track_data import discover_sources
from bfs2.analytics.workspace import comparison_name, workspaces_home
from bfs2.visualization import ipc

from ..assistant_panel import pressed_by_assistant

__all__ = [
    "build_dashboard_launch_args",
    "compare_candidates",
    "comparison_home",
    "render_data_viewer_launcher",
]


def comparison_home(roots: Sequence[str | Path]) -> Path:
    """The folder a comparison window of ``roots`` keeps its presets, logs and IPC in (never a project).

    The same folder the launched viewer derives (``launch.build_config``), so the
    panel finds the window's heartbeat there.
    """
    return workspaces_home() / comparison_name(roots)


def compare_candidates(parent: str | Path, current: str | Path) -> list[str]:
    """Projects (with a features table) inside ``parent``, the current project first, as posix paths."""
    from bfs2.ui.dashboard.batch_qc_panel import discover_projects

    here = Path(current).resolve().as_posix()
    found = discover_projects([parent]) if str(parent).strip() else []
    return list(dict.fromkeys([here, *found]))


def build_dashboard_launch_args(
    project_root: str | Path,
    image_dirs: list[Path] | list[str],
    mask_dirs: list[Path] | list[str],
    source_type: str,
    session_id: str,
    host: str = "127.0.0.1",
    *,
    annotation_mode: bool = False,
    annotation_classes: str = "",
    annotation_save_name: str = "annotations",
    annotation_add_timestamp: bool = True,
    annotation_file: str = "",
    debug: bool = False,
    project_roots: Sequence[str | Path] = (),
    chain: str = "",
) -> list[str]:
    """Build the ``-m bfs2.ui.dashboard.launch`` argument list (pure).

    Returns the args *after* the Python executable so it is deterministic to
    unit-test; the caller prepends ``sys.executable``.

    When ``annotation_mode`` is on, annotation flags are emitted so the spawned
    Data Viewer's napari opens with the cell-annotation interface + training set.
    They are placed BEFORE the ``--image-dirs``/``--mask-dirs`` lists (which use
    ``nargs="*"``) so argparse can't swallow a scalar flag value into a dir list.

    Two or more ``project_roots`` open a comparison of them (``--project-roots``,
    a list like the dir lists, so it goes after every scalar flag, ``--chain``
    included) instead of ``project_root``.
    """
    roots = list(dict.fromkeys(str(r).replace("\\", "/") for r in project_roots))
    target = ["--project-root", str(project_root).replace("\\", "/")] if len(roots) < 2 else []
    args = [
        "-m",
        "bfs2.ui.dashboard.launch",
        *target,
        "--source-type",
        source_type if source_type in {"tif", "zarr"} else "tif",
        "--session-id",
        session_id,
        "--host",
        host,
    ]
    if annotation_mode:
        args.append("--annotation-mode")
        if annotation_classes:
            args.extend(["--annotation-classes", annotation_classes])
        args.extend(["--annotation-save-name", annotation_save_name])
        args.extend(["--annotation-add-timestamp", "1" if annotation_add_timestamp else "0"])
        if annotation_file:
            args.extend(["--annotation-file", str(annotation_file).replace("\\", "/")])
    if debug:
        args.append("--debug")
    if chain and len(roots) >= 2:
        args.extend(["--chain", chain])
    if len(roots) >= 2:
        args.append("--project-roots")
        args.extend(roots)
    if image_dirs:
        args.append("--image-dirs")
        args.extend(str(d).replace("\\", "/") for d in image_dirs)
    if mask_dirs:
        args.append("--mask-dirs")
        args.extend(str(d).replace("\\", "/") for d in mask_dirs)
    return args


def render_data_viewer_launcher(
    image_dirs: list[Path],
    mask_dirs: list[Path],
    source_type: str,
    project_root: Path,
    params: dict,
    session_id: str,
) -> None:
    """Render the Data Viewer launcher/status controls."""
    from ..state_manager import sm

    # Annotation mode mirrors the Visualize page's "Enable Annotation Mode" +
    # custom classes so the Data Viewer's napari opens with the annotation
    # interface + training set (the primary mis-classification-fixing workflow).
    # viz_custom_classes is persisted via set_param into the params dict (it is
    # NOT a widget key, so it never lands in st.session_state) — read it from
    # params, not session_state.
    annotation_mode = bool(sm.get("viz_enable_annotations"))
    annotation_classes = str(params.get("viz_custom_classes", "") or "")
    annotation_save_name = sm.get("viz_annotation_save_name") or "annotations"
    annotation_add_timestamp = bool(sm.get("viz_ann_add_timestamp", True))
    # The specific annotation file picked in the Visualize tab ("Load from
    # Annotation File"), persisted to params; loaded verbatim when set.
    annotation_file = str(params.get("viz_selected_annotation_file", "") or "")
    # Surface which training set the launched napari will load/save (the file
    # picked in Visualize → "Load from Annotation File"); empty = napari starts a
    # fresh annotations file. Helps confirm the selection is plumbed through.
    print(
        f"[BFS Data Viewer] annotation training set -> {annotation_file or '(none; napari will create a new file)'}",
        flush=True,
    )

    sources = discover_sources(project_root)
    if not sources.has_features:
        st.info(
            "No features table found. Run **Feature Extraction** (and ideally "
            "**Tracking** + **Classification**) first — the Data Viewer needs a "
            "features table under `features/` (`features.parquet`, `features.csv`, "
            "or a `<source>_features[_<timestamp>].csv` output)."
        )
        return

    alive = ipc.is_alive(project_root, session_id, "dashboard")
    port = ipc.dashboard_port(project_root, session_id)
    if alive and port:
        st.success(f"Data Viewer window is running (port {port}).")
    else:
        st.caption("Data Viewer window is not running.")

    proc_key = f"dv_proc_{session_id}"
    col1, col2 = st.columns(2)

    with col1:
        label = "Update Data Viewer" if alive else "Open Data Viewer"
        # Claude presses it (tools.TOOL_BUTTONS["open_data_viewer"]) only when the user's message asked.
        if st.button(label, key=f"dv_open_{session_id}", width="stretch") or pressed_by_assistant(
            f"dv_open_{session_id}"
        ):
            if alive:
                ipc.write_dashboard_command(
                    project_root,
                    session_id,
                    action="set_sources",
                    image_dirs=[str(d) for d in image_dirs],
                    mask_dirs=[str(d) for d in mask_dirs],
                    source_type=source_type,
                    annotation_mode=annotation_mode,
                    annotation_classes=annotation_classes,
                    annotation_save_name=annotation_save_name,
                    annotation_add_timestamp=annotation_add_timestamp,
                    annotation_file=annotation_file,
                )
                st.toast("Sent update to the running Data Viewer.")
            else:
                args = build_dashboard_launch_args(
                    project_root,
                    image_dirs,
                    mask_dirs,
                    source_type,
                    session_id,
                    annotation_mode=annotation_mode,
                    annotation_classes=annotation_classes,
                    annotation_save_name=annotation_save_name,
                    annotation_add_timestamp=annotation_add_timestamp,
                    annotation_file=annotation_file,
                )
                creationflags = subprocess.CREATE_NEW_CONSOLE if hasattr(subprocess, "CREATE_NEW_CONSOLE") else 0
                proc = subprocess.Popen([sys.executable, *args], creationflags=creationflags)  # noqa: S603
                st.session_state[proc_key] = proc
                st.toast("Launching Data Viewer window…")

    with col2:
        if st.button("Stop", key=f"dv_stop_{session_id}", width="stretch"):
            proc = st.session_state.get(proc_key)
            if proc is not None:
                try:
                    proc.terminate()
                except Exception:
                    pass
                st.session_state.pop(proc_key, None)
            st.toast("Stopped Data Viewer.")

    _render_compare_projects(project_root, image_dirs, mask_dirs, source_type, session_id)


def _render_compare_projects(
    project_root: Path,
    image_dirs: list[Path],
    mask_dirs: list[Path],
    source_type: str,
    session_id: str,
) -> None:
    """The "Compare projects" picker: open (or update) one Data Viewer over several projects."""
    if not st.toggle(
        "Compare projects",
        key=f"dv_cmp_on_{session_id}",
        help="Open one Data Viewer over several projects (e.g. the same plate imaged at several laser powers). "
        "Nothing is written into the projects.",
    ):
        return
    from bfs2.ui.dashboard.batch_qc_panel import common_chains, preferred_chain

    parent = st.text_input(
        "Folder holding the projects", value=Path(project_root).parent.as_posix(), key=f"dv_cmp_parent_{session_id}"
    )
    options = compare_candidates(parent, project_root)
    picked_key = f"dv_cmp_projects_{session_id}"
    # Drop a remembered pick the folder no longer offers before the widget is built.
    if picked_key in st.session_state:
        st.session_state[picked_key] = [p for p in st.session_state[picked_key] if p in options]
    picked = st.multiselect(
        "Projects",
        options=options,
        default=None if picked_key in st.session_state else options[:1],
        format_func=lambda p: Path(p).name,
        key=picked_key,
    )
    shared, _per_root = common_chains(picked) if picked else ([], {})
    chain_key = f"dv_cmp_chain_{session_id}"
    if st.session_state.get(chain_key) not in shared:
        st.session_state.pop(chain_key, None)
    preferred = preferred_chain(shared)
    chain = st.selectbox(
        "Features chain",
        options=shared,
        index=shared.index(preferred) if preferred in shared else None,
        key=chain_key,
        help="Every project is read on this preprocessing chain (non-denoised first for intensities).",
    )
    if len(picked) < 2:
        st.caption("Pick two or more projects.")
        return
    if not shared:
        st.warning("These projects have no features chain in common; pick projects measured on the same chain.")
        return
    live_key = f"dv_cmp_home_{session_id}"
    live_home = st.session_state.get(live_key)
    alive = bool(live_home) and ipc.is_alive(live_home, session_id, "dashboard")
    label = "Update comparison" if alive else "Open comparison"
    if st.button(label, key=f"dv_cmp_open_{session_id}", width="stretch"):
        if alive:
            ipc.write_dashboard_command(
                live_home,
                session_id,
                action="set_sources",
                image_dirs=[str(d) for d in image_dirs],
                mask_dirs=[str(d) for d in mask_dirs],
                source_type=source_type,
                project_roots=list(picked),
                chain=chain or "",
            )
            st.toast(f"Sent {len(picked)} projects to the running comparison.")
        else:
            args = build_dashboard_launch_args(
                project_root,
                image_dirs,
                mask_dirs,
                source_type,
                session_id,
                project_roots=picked,
                chain=chain or "",
            )
            creationflags = subprocess.CREATE_NEW_CONSOLE if hasattr(subprocess, "CREATE_NEW_CONSOLE") else 0
            proc = subprocess.Popen([sys.executable, *args], creationflags=creationflags)  # noqa: S603
            st.session_state[f"dv_cmp_proc_{session_id}"] = proc
            st.session_state[live_key] = comparison_home(picked).as_posix()
            st.toast(f"Opening a Data Viewer over {len(picked)} projects…")
