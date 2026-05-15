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

from ..params import get_params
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
            help=widget.help,
        )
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

    any_validation_error = any(err for err in plugin_validation_errors.values())
    run_label = f"Run {len(selected_names)} Plugin(s)" if len(selected_names) > 1 else f"Run {selected_names[0]}"
    if st.button(
        run_label,
        type="primary",
        width="stretch",
        disabled=any_validation_error,
        key="run_plugin_btn",
    ):
        results: list[dict[str, Any]] = []
        for selected_name in selected_names:
            plugin = plugins.get(selected_name)
            if plugin is None:
                continue
            widget_params = plugin_widget_params.get(selected_name, {})
            with st.spinner(f"Running {selected_name}..."):
                try:
                    result = plugin.run(widget_params, project_root, input_images)
                    if result.success:
                        try:
                            from bfs2.postprocessing.plugin_manifest import (
                                write_plugin_manifest,
                            )

                            write_plugin_manifest(
                                plugin.output_layout(project_root),
                                plugin,
                                result,
                                widget_params,
                            )
                        except Exception as manifest_exc:
                            logger.warning(
                                "Plugin %s manifest write failed: %s",
                                selected_name,
                                manifest_exc,
                            )
                    results.append(
                        {
                            "plugin_name": selected_name,
                            "success": result.success,
                            "error_message": result.error_message,
                            "output_paths": {k: str(v) for k, v in result.output_paths.items()},
                            "summary": result.summary,
                        }
                    )
                except Exception as exc:
                    logger.exception("Plugin %s failed", selected_name)
                    results.append(
                        {
                            "plugin_name": selected_name,
                            "success": False,
                            "error_message": str(exc),
                        }
                    )
        set_state("plugin_results", results)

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
