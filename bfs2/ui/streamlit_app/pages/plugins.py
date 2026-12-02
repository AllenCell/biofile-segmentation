"""
Plugins page for BFS2 Streamlit UI.

Dedicated page for selecting, configuring, and running BFS2 plugins.
Lives between Tracking and Postprocessing in the navigation so plugin
outputs land on disk before the Postprocessing stage discovers and packages
them into OME-Zarr + the project manifest.

Plugin widget values are persisted to ``processing_parameters.csv`` so they
can be read by headless/CLI mode. Each widget is stored under
``plugin_<plugin_id>_<widget_key>`` in the CSV.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import streamlit as st

from ..background_jobs import JobState
from ..params import get_params, set_param
from ..stage_jobs import active_job, render_job_panel, start_or_attach, stop_active_job
from ..state import get_state, set_state
from ..state_manager import sm

if TYPE_CHECKING:
    from bfs2.plugins.base import BFS2Plugin, PluginWidget


logger = logging.getLogger(__name__)


def _coerce_numeric_widget_args(
    default: float | int | None,
    min_value: float | int | None,
    max_value: float | int | None,
    step: float | int | None,
) -> tuple[float | int | None, float | int | None, float | int | None, float | int | None]:
    """Normalize numeric widget args to a single type.

    Streamlit's ``number_input`` and ``slider`` reject mixed int/float for
    ``value``, ``min_value``, ``max_value`` and ``step``. If any argument is a
    float the rest are coerced to float; otherwise everything is coerced to
    int. ``None`` values are left as-is.
    """
    values = [default, min_value, max_value, step]
    has_float = any(isinstance(v, float) for v in values if v is not None)
    if has_float:

        def cast(v: float | int | None) -> float | int | None:
            return float(v) if v is not None else None
    else:

        def cast(v: float | int | None) -> float | int | None:
            return int(v) if v is not None else None

    return cast(default), cast(min_value), cast(max_value), cast(step)


def _parse_range_value(
    raw: Any,
    min_value: int,
    max_value: int,
    default: tuple[int, int],
) -> tuple[int, int]:
    """Parse a stored ``"lo,hi"`` range into a clamped, ordered ``(lo, hi)``.

    Accepts the comma-joined string a ``range_slider`` persists, a ``(lo, hi)``
    tuple/list, or ``None``/blank (falls back to ``default``). Values are
    clamped to ``[min_value, max_value]`` and ordered ``lo <= hi`` so a stale
    CSV value or shifted bounds can't crash ``st.slider``.
    """
    if isinstance(raw, (tuple, list)):
        parts: list[Any] = list(raw)
    elif raw is None:
        parts = []
    else:
        parts = [p for p in str(raw).split(",") if str(p).strip() != ""]
    parsed: list[int] = []
    for p in parts:
        try:
            parsed.append(int(float(p)))
        except (TypeError, ValueError):
            continue
    if len(parsed) < 2:
        parsed = [int(default[0]), int(default[1])]
    lo, hi = parsed[0], parsed[1]
    if lo > hi:
        lo, hi = hi, lo
    lo = max(min_value, min(lo, max_value))
    hi = max(min_value, min(hi, max_value))
    return lo, hi


def _gpu_labels_and_id_map(
    detected: list[tuple[int, str, int]],
) -> tuple[list[str], dict[str, int]]:
    """Build performance-tab-style GPU labels and a ``label -> id`` map.

    ``detected`` is the ``detect_gpus()`` output of ``(id, name, mem_bytes)``
    tuples. Returns the display labels (``"GPU 0: <name> (<GB> GB)"``) and a
    mapping from each label back to its integer device id, mirroring the
    segmentation/postprocessing GPU multiselect.
    """
    labels = [f"GPU {gid}: {name} ({mem // (1024**3)} GB)" for gid, name, mem in detected]
    id_by_label = {label: gid for label, (gid, _, _) in zip(labels, detected, strict=False)}
    return labels, id_by_label


def _render_plugin_widget(widget: PluginWidget, plugin: BFS2Plugin, params: dict[str, str]) -> Any:
    """Render a single PluginWidget as a Streamlit widget and return its value.

    Loads saved values from the processing_parameters.csv so that plugin
    configurations persist across sessions and can be read by CLI/headless mode.
    """
    from bfs2.plugins.base import PluginWidget as _PluginWidget  # noqa: PLC0415

    if not isinstance(widget, _PluginWidget):
        plugin_name = getattr(plugin, "name", type(plugin).__name__)
        raise TypeError(
            f"Plugin {plugin_name!r} returned a non-PluginWidget object "
            f"({type(widget).__name__}) from get_widgets_for_render(). "
            "Return bfs2.plugins.base.PluginWidget instances instead."
        )

    csv_key = plugin.csv_key(widget.key)

    if widget.widget_type == "number_input":
        default, min_value, max_value, step = _coerce_numeric_widget_args(
            widget.default, widget.min_value, widget.max_value, widget.step
        )
        sm.number_input(
            widget.label,
            csv_key,
            default=default,
            min_value=min_value,
            max_value=max_value,
            step=step,
            format=widget.format,
            help=widget.help,
        )
    elif widget.widget_type == "range_slider":
        min_v = int(widget.min_value if widget.min_value is not None else 0)
        max_v = int(widget.max_value if widget.max_value is not None else 1)
        if max_v < min_v:
            max_v = min_v
        if isinstance(widget.default, (tuple, list)) and len(widget.default) == 2:
            default_tuple = (int(widget.default[0]), int(widget.default[1]))
        else:
            default_tuple = (min_v, max_v)
        current = _parse_range_value(params.get(csv_key), min_v, max_v, default_tuple)
        # Bind the clamped tuple so a stale/out-of-range session value can't
        # raise StreamlitValueError when the bounds shift between renders.
        st.session_state[csv_key] = current

        def _on_range_change(_key: str = csv_key) -> None:
            val = st.session_state.get(_key)
            if isinstance(val, (tuple, list)) and len(val) == 2:
                set_param(_key, f"{int(val[0])},{int(val[1])}", save=True)

        st.slider(
            widget.label,
            min_value=min_v,
            max_value=max_v,
            step=int(widget.step) if widget.step else 1,
            key=csv_key,
            on_change=_on_range_change,
            help=widget.help,
        )
        sel = st.session_state.get(csv_key, current)
        return tuple(int(v) for v in sel) if isinstance(sel, (tuple, list)) else current
    elif widget.widget_type == "gpu_multiselect":
        try:
            from bfs2.utils.gpu_scheduler import detect_gpus  # noqa: PLC0415

            detected = detect_gpus()
        except Exception:  # pragma: no cover - GPU detection is environment-specific
            detected = []
        if not detected:
            suffix = "(no GPU detected; enter device ids, e.g. '0,1')"
            sm.text_input(
                widget.label,
                csv_key,
                default=str(widget.default) if widget.default else "auto",
                help=f"{widget.help} {suffix}" if widget.help else suffix,
            )
            return sm.get(csv_key, widget.default)
        labels, id_by_label = _gpu_labels_and_id_map(detected)
        saved_ids = {int(x) for x in str(params.get(csv_key, "") or "").split(",") if x.strip().isdigit()}
        default_labels = [lbl for lbl, gid in id_by_label.items() if gid in saved_ids]
        if not default_labels:
            default_labels = list(labels)  # default to ALL detected GPUs
        sel_key = f"{csv_key}_select"
        # Delete the bound key before re-creating so the explicit default can
        # apply, but carry forward any still-valid prior selection.
        if sel_key in st.session_state:
            prev = st.session_state[sel_key]
            if isinstance(prev, list):
                kept = [v for v in prev if v in labels]
                if kept:
                    default_labels = kept
            del st.session_state[sel_key]

        def _on_gpu_change(_sel: str = sel_key, _csv: str = csv_key, _map: dict[str, int] = id_by_label) -> None:
            chosen = st.session_state.get(_sel, [])
            ids = sorted(_map[lbl] for lbl in chosen if lbl in _map)
            set_param(_csv, ",".join(str(i) for i in ids), save=True)

        st.multiselect(
            widget.label,
            options=labels,
            default=default_labels,
            key=sel_key,
            on_change=_on_gpu_change,
            help=widget.help,
        )
        chosen = st.session_state.get(sel_key, default_labels)
        ids = sorted(id_by_label[lbl] for lbl in chosen if lbl in id_by_label)
        return ",".join(str(i) for i in ids) if ids else "auto"
    elif widget.widget_type == "slider":
        default, min_value, max_value, step = _coerce_numeric_widget_args(
            widget.default,
            widget.min_value if widget.min_value is not None else 0.0,
            widget.max_value if widget.max_value is not None else 100.0,
            widget.step,
        )
        sm.slider(
            widget.label,
            csv_key,
            default=default,
            min_value=min_value,
            max_value=max_value,
            step=step,
            help=widget.help,
        )
    elif widget.widget_type == "checkbox":
        sm.checkbox(
            widget.label,
            csv_key,
            default=bool(widget.default),
            help=widget.help,
        )
    elif widget.widget_type == "selectbox":
        options = widget.options or []
        sm.selectbox(
            widget.label,
            csv_key,
            options=options,
            default=widget.default,
            help=widget.help,
        )
    elif widget.widget_type == "multiselect":
        options = widget.options or []
        raw_default = widget.default if widget.default is not None else []
        if isinstance(raw_default, str):
            default_list = [v.strip() for v in raw_default.split(",") if v.strip()]
        elif isinstance(raw_default, (list, tuple)):
            default_list = [str(v) for v in raw_default]
        else:
            default_list = []
        # Keep only defaults still in options so the widget doesn't crash
        # when options change between renders (e.g. predictions CSV regenerated).
        default_list = [v for v in default_list if v in options]
        sm.multiselect(
            widget.label,
            csv_key,
            options=options,
            default=default_list,
            help=widget.help,
        )
    elif widget.widget_type in ("text_input", "file_path"):
        sm.text_input(
            widget.label,
            csv_key,
            default=str(widget.default) if widget.default else "",
            help=widget.help,
        )

    return sm.get(csv_key, widget.default)


@st.cache_data(show_spinner=False)
def _scene_subfolders(root: Path, max_depth: int = 3, max_results: int = 100) -> list[Path]:
    """Return per-scene leaf folders under a stage root that hold actual data.

    The "Available pipeline data" panel otherwise shows only the top-level
    stage folder (e.g. ``<project>/tracked``), but plugins need the per-scene
    subfolder where files live (e.g.
    ``tracked/<masks>_tracked/<scene>_S0/tracking_data.json``). This walks the
    tree bounded by ``max_depth``/``max_results`` and collects every directory
    (other than ``root``) that directly contains files. Cached because it may
    scan a slow network drive on each Streamlit rerun.
    """
    if not root.is_dir():
        return []
    results: list[Path] = []

    def walk(d: Path, depth: int) -> None:
        if len(results) >= max_results:
            return
        subdirs: list[Path] = []
        has_files = False
        try:
            for child in d.iterdir():
                if child.is_dir():
                    subdirs.append(child)
                elif child.is_file():
                    has_files = True
        except OSError:
            return
        if has_files and d != root:
            results.append(d)
        if depth < max_depth:
            for sub in sorted(subdirs):
                walk(sub, depth + 1)

    walk(root, 0)
    return results


def _serialize_plugin_params_for_save(
    selected_names: list[str],
    plugin_widget_params: dict[str, dict[str, Any]],
    plugins: dict[str, BFS2Plugin],
) -> dict[str, str]:
    """Build the CSV updates dict for an explicit plugin-settings save.

    Serializes the current selection plus every displayed widget value (using
    the same bool/list conventions as the on-change auto-save) into
    ``{csv_key: str_value}`` so a single ``batch_update_params`` persists them.
    """
    updates: dict[str, str] = {"plugin_selected": ",".join(selected_names)}
    for name, wparams in plugin_widget_params.items():
        plugin = plugins.get(name)
        if plugin is None:
            continue
        for wkey, value in wparams.items():
            if isinstance(value, bool):
                sval = str(value).lower()
            elif isinstance(value, (list, tuple)):
                sval = ",".join(str(v) for v in value)
            elif value is None:
                sval = ""
            else:
                sval = str(value)
            updates[plugin.csv_key(wkey)] = sval
    return updates


def _collect_input_images(project_root: Path) -> dict[str, Path]:
    """Collect available pipeline output paths for plugins."""
    images: dict[str, Path] = {}

    known_dirs = {
        "raw": project_root / "raw",
        "preprocessed": project_root / "preprocessed",
        "segmented": project_root / "segmented",
        "tracked": project_root / "tracked",
        "features": project_root / "FEATURES",
    }
    for name, path in known_dirs.items():
        if path.exists():
            images[name] = path

    skip_dirs = {
        "configs",
        "plugins",
        "manifest_logs",
        "ZarrOut",
        "logs",
        "plugin_output",
        ".git",
        "__pycache__",
    }
    if project_root.is_dir():
        for subdir in project_root.iterdir():
            if subdir.is_dir() and subdir.name not in skip_dirs and subdir.name not in images:
                images[subdir.name] = subdir

    return images


def render_plugins_page() -> None:
    """Render the dedicated Plugins page."""
    from bfs2.plugins import builtin_plugins_dir, discover_all_plugins

    st.title("Plugins")
    st.caption(
        "Run custom plugins as a dedicated pipeline stage. Plugin outputs are "
        "written under `<project>/plugin_output/<plugin_id>/` and packaged into "
        "OME-Zarr + the project manifest by the subsequent Postprocessing stage."
    )

    project_root = Path(get_state("project_root", "project"))
    project_plugins_dir = project_root / "plugins"
    builtin_dir = builtin_plugins_dir()
    params = get_params()

    # Discover from BOTH project's plugins/ dir and the installed bfs2/plugins/
    # package dir. Project plugins shadow built-ins on name collision.
    plugins = discover_all_plugins(project_plugins_dir, builtin_dir)

    with st.expander("Plugin sources", expanded=False):
        st.markdown(
            f"- **Project plugins** (overrides built-ins): `{project_plugins_dir}` "
            f"{'(not present)' if not project_plugins_dir.exists() else ''}\n"
            f"- **Built-in plugins**: `{builtin_dir}`"
        )
        st.caption(
            "Place `plugin_*.py` files in the project plugins folder to extend or "
            "override the built-ins. Each plugin must subclass `BFS2Plugin`."
        )

    if not plugins:
        st.warning(
            "No plugins found in either the project plugin directory or the "
            "built-in bfs2/plugins/ package. Check that the package is installed."
        )
        return

    plugin_names = list(plugins.keys())

    sm.multiselect(
        "Select Plugin(s) to Run",
        "plugin_selector_multi",
        options=plugin_names,
        default=[plugin_names[0]] if plugin_names else [],
        param_name="plugin_selected",
        help=(
            "Choose one or more plugins. Selected plugins will run in order "
            "when you click Run. The selection is saved to "
            "processing_parameters.csv so headless CLI runs can reuse it."
        ),
    )
    selected_names = sm.get("plugin_selector_multi") or []
    if not isinstance(selected_names, list):
        selected_names = [selected_names] if selected_names else []

    if not selected_names:
        st.info("No plugin selected.")
        return

    input_images = _collect_input_images(project_root)

    if input_images:
        with st.expander("Available pipeline data", expanded=False):
            for name, path in sorted(input_images.items()):
                st.markdown(f"- **{name}**: `{path}`")
                for leaf in _scene_subfolders(path):
                    st.markdown(f"    - `{leaf}`")
    else:
        st.warning("No pipeline output data found in the project directory.")

    plugin_widget_params: dict[str, dict[str, Any]] = {}
    plugin_validation_errors: dict[str, str | None] = {}
    for selected_name in selected_names:
        plugin = plugins.get(selected_name)
        if plugin is None:
            st.error(f"Plugin `{selected_name}` is no longer available.")
            continue

        with st.expander(f"{selected_name} (v{plugin.version})", expanded=True):
            if plugin.author:
                st.caption(f"**Author:** {plugin.author}")
            if plugin.description:
                st.markdown(plugin.description)

            metric_defs = getattr(plugin, "metric_definitions", None)
            if metric_defs:
                with st.expander("Metric Reference", expanded=False):
                    for col_name, col_desc in metric_defs.items():
                        st.markdown(f"**`{col_name}`** — {col_desc}")

            st.markdown("**Parameters:**")
            widget_params: dict[str, Any] = {}
            all_widgets = plugin.get_widgets_for_render(project_root)
            normal_widgets = [w for w in all_widgets if not getattr(w, "advanced", False)]
            advanced_widgets = [w for w in all_widgets if getattr(w, "advanced", False)]
            for widget in normal_widgets:
                value = _render_plugin_widget(widget, plugin, params)
                widget_params[widget.key] = value
            if advanced_widgets:
                with st.expander("Advanced", expanded=False):
                    for widget in advanced_widgets:
                        value = _render_plugin_widget(widget, plugin, params)
                        widget_params[widget.key] = value

            plugin_widget_params[selected_name] = widget_params
            err = plugin.validate_inputs(widget_params, input_images)
            plugin_validation_errors[selected_name] = err
            if err:
                st.error(f"Validation: {err}")

    st.divider()

    # Explicit save: widgets already persist on change, but this snapshots the
    # current selection AND every displayed value -- including auto-seeded
    # defaults the user never edited (voxel spacing, auto-detected tracking
    # JSON) -- to processing_parameters.csv in one atomic write, so a reload or
    # a headless `bfs` run uses exactly what is shown here.
    if st.button("💾 Save plugin settings", width="stretch", key="save_plugin_btn"):
        from ..params import batch_update_params

        updates = _serialize_plugin_params_for_save(selected_names, plugin_widget_params, plugins)
        batch_update_params(updates, save=True)
        st.success(
            f"Saved plugin selection and {len(updates) - 1} parameter(s). "
            "Reload and headless `bfs` runs will use these settings."
        )

    any_validation_error = any(err for err in plugin_validation_errors.values())
    run_label = f"Run {len(selected_names)} Plugin(s)" if len(selected_names) > 1 else f"Run {selected_names[0]}"
    render_job_panel("plugins", project_root, label="plugin run")
    run_col, stop_col = st.columns(2)
    with stop_col:
        if st.button("Stop Plugins", key="stop_plugin_btn", width="stretch"):
            stop_active_job("plugins", project_root)
            st.warning("Stop requested - the run will stop after the current plugin completes")
    with run_col:
        run_clicked = st.button(
            run_label,
            type="primary",
            width="stretch",
            disabled=any_validation_error,
            key="run_plugin_btn",
        )
    if run_clicked:
        if active_job("plugins", project_root) is not None:
            st.warning("A plugin run is already in progress for this project; its progress is shown above.")
        else:
            to_run = [
                (name, plugins[name], plugin_widget_params.get(name, {})) for name in selected_names if name in plugins
            ]

            def _plugins_worker(job: JobState) -> dict:
                return _run_plugins(job, to_run, project_root, input_images)

            start_or_attach(
                "plugins",
                project_root,
                _plugins_worker,
                on_complete=_plugins_on_complete,
                render_summary=_render_plugins_summary,
                label="plugin run",
            )

    last_results = get_state("plugin_results", None)
    if last_results:
        st.divider()
        for last_result in last_results:
            name = last_result.get("plugin_name", "?")
            if last_result.get("success"):
                st.success(f"{name} completed successfully")
                if last_result.get("summary"):
                    st.markdown("**Results:**")
                    for key, value in last_result["summary"].items():
                        st.markdown(f"- **{key}:** {value}")
                if last_result.get("output_paths"):
                    st.markdown("**Output files:**")
                    for out_name, path in last_result["output_paths"].items():
                        st.markdown(f"- {out_name}: `{path}`")
            else:
                st.error(f"{name} failed: {last_result.get('error_message', 'Unknown error')}")


def _run_plugins(
    job: JobState, to_run: list[tuple[str, Any, dict[str, Any]]], project_root: Path, input_images: Any
) -> dict:
    """Run each selected plugin in turn on the job thread. No Streamlit calls in here.

    Returns ``{"results": [...], "stopped": bool, "ok": bool}`` where each
    result mirrors what the page stores in ``plugin_results``.
    """
    results: list[dict[str, Any]] = []
    stopped = False
    job.update(total=max(len(to_run), 1), completed=0, current="Starting plugins...")
    for i, (selected_name, plugin, widget_params) in enumerate(to_run, start=1):
        if job.stop_requested:
            stopped = True
            break
        job.update(current=f"Running {selected_name}...")
        try:
            result = plugin.run(widget_params, project_root, input_images)
            if result.success:
                try:
                    from bfs2.postprocessing.plugin_manifest import write_plugin_manifest

                    write_plugin_manifest(plugin.output_layout(project_root), plugin, result, widget_params)
                except Exception as manifest_exc:  # noqa: BLE001 - the manifest is a side artifact
                    logger.warning("Plugin %s manifest write failed: %s", selected_name, manifest_exc)
                job.log("info", f"{selected_name} completed successfully")
            else:
                job.log("warning", f"{selected_name} failed: {result.error_message}")
            results.append(
                {
                    "plugin_name": selected_name,
                    "success": result.success,
                    "error_message": result.error_message,
                    "output_paths": {k: str(v) for k, v in result.output_paths.items()},
                    "summary": result.summary,
                }
            )
        except Exception as exc:  # noqa: BLE001 - one plugin's failure must not sink the run
            logger.exception("Plugin %s failed", selected_name)
            job.log("error", f"{selected_name} failed: {exc}")
            results.append({"plugin_name": selected_name, "success": False, "error_message": str(exc)})
        job.update(completed=i)
    return {"results": results, "stopped": stopped, "ok": all(r.get("success") for r in results) and not stopped}


def _plugins_on_complete(job: JobState) -> None:
    # The page renders plugin_results below the buttons, so a run that
    # finished while nobody was watching still shows up on the next load.
    # A job with no payload (the worker raised) leaves the previous results alone.
    if "results" in job.result:
        set_state("plugin_results", job.result["results"])


def _render_plugins_summary(job: JobState) -> None:
    r = job.result
    for res in r.get("results", []):
        if res.get("success"):
            st.success(f"{res.get('plugin_name', '?')} completed successfully")
        else:
            st.error(f"{res.get('plugin_name', '?')} failed: {res.get('error_message')}")
    if job.status == "stopped" or r.get("stopped"):
        st.warning("Plugin run stopped by request")
