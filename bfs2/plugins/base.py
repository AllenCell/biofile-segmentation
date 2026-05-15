"""
BFS2 Plugin Base Classes.

Defines the plugin template that all postprocessing plugins must follow.
Plugin authors subclass BFS2Plugin, declare GUI widgets via PluginWidget
dataclasses, and implement a run() method.

Naming Convention:
    - File names: ``plugin_<snake_case_name>.py`` (e.g. ``plugin_intensity_stats.py``)
    - Class names: ``<PascalCase>Plugin`` (e.g. ``IntensityStatsPlugin``)
    - Plugin name: Human-readable (e.g. ``"Intensity Statistics"``)
    - Widget keys: ``snake_case`` (e.g. ``"percentile_low"``)
    - CSV param keys: auto-generated as ``plugin_<id>_<widget_key>``

Usage:
    from bfs2.plugins import BFS2Plugin, PluginWidget, PluginResult

    class MyPlugin(BFS2Plugin):
        name = "My Analysis"
        description = "Computes something useful"

        def get_widgets(self):
            return [PluginWidget(key="threshold", label="Threshold", ...)]

        def run(self, params, project_root, input_images):
            ...
            return PluginResult(success=True)
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal


def _slugify(name: str) -> str:
    """Convert a plugin name to a snake_case slug for CSV parameter keys.

    Examples:
        "Intensity Statistics" -> "intensity_statistics"
        "My Custom Plugin" -> "my_custom_plugin"
    """
    slug = name.lower().strip()
    slug = re.sub(r"[^a-z0-9]+", "_", slug)
    return slug.strip("_")


@dataclass
class PluginWidget:
    """Declarative definition of a single Streamlit widget for plugin configuration.

    Each widget maps to one row in the processing_parameters.csv when saved,
    using the key format: ``plugin_<plugin_id>_<widget_key>``.

    Attributes:
        key: Unique parameter name (e.g. "threshold"). Must be unique per plugin.
            Stored in CSV as ``plugin_<id>_<key>``.
        label: Display label shown in the UI (e.g. "Intensity Threshold").
        widget_type: Type of Streamlit widget to render.
        default: Default value for the widget.
        min_value: Minimum value (for number_input/slider).
        max_value: Maximum value (for number_input/slider).
        step: Step size (for number_input/slider).
        options: List of options (for selectbox).
        help: Tooltip text shown in the UI.
    """

    key: str
    label: str
    widget_type: Literal[
        "number_input",
        "slider",
        "checkbox",
        "selectbox",
        "multiselect",
        "text_input",
        "file_path",
    ] = "number_input"
    default: Any = 0
    min_value: float | None = None
    max_value: float | None = None
    step: float | None = None
    options: list[str] | None = None
    help: str = ""
    advanced: bool = False


@dataclass
class PluginResult:
    """Result returned by a plugin execution.

    Attributes:
        success: Whether the plugin ran successfully.
        error_message: Error description if success is False.
        output_paths: Map of output name to file path (e.g. {"csv": Path(...)}).
        summary: Arbitrary metrics or messages for display in the UI.
    """

    success: bool = True
    error_message: str | None = None
    output_paths: dict[str, Path] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)


class BFS2Plugin(ABC):
    """Base class for BFS2 postprocessing plugins.

    Subclass this to create a plugin. Set class attributes for metadata,
    implement get_widgets() to define the GUI, and implement run() for
    the analysis logic.

    Naming Convention:
        - File: ``plugin_<snake_name>.py`` (e.g. ``plugin_intensity_stats.py``)
        - Class: ``<PascalName>Plugin`` (e.g. ``IntensityStatsPlugin``)
        - name: Human-readable string (e.g. ``"Intensity Statistics"``)

    Class Attributes:
        name: Human-readable plugin name (required, must override default).
        description: Short description of what the plugin does.
        version: Plugin version string.
        author: Plugin author name.
    """

    name: str = "Unnamed Plugin"
    description: str = ""
    version: str = "0.1.0"
    author: str = ""

    @property
    def plugin_id(self) -> str:
        """Snake_case identifier derived from plugin name.

        Used as prefix for CSV parameter keys:
        ``plugin_<plugin_id>_<widget_key>``.

        Example: "Intensity Statistics" -> "intensity_statistics"
        """
        return _slugify(self.name)

    def csv_key(self, widget_key: str) -> str:
        """Return the CSV parameter key for a widget.

        Args:
            widget_key: The widget's key attribute.

        Returns:
            Full CSV key, e.g. ``"plugin_intensity_statistics_percentile_low"``.
        """
        return f"plugin_{self.plugin_id}_{widget_key}"

    def get_default_params(self) -> dict[str, Any]:
        """Return default parameter values from widget definitions.

        Useful for headless/CLI execution when no GUI is available.
        Keys match the PluginWidget.key values (not CSV keys).

        Returns:
            Dict of widget key -> default value.
        """
        return {w.key: w.default for w in self.get_widgets()}

    @abstractmethod
    def get_widgets(self) -> list[PluginWidget]:
        """Return widget definitions for the GUI.

        Called by the Streamlit UI to render configuration controls.
        Each PluginWidget maps to one Streamlit input widget.

        Returns:
            List of PluginWidget instances defining the plugin's parameters.
        """
        ...

    def get_widgets_for_render(
        self,
        project_root: Path | None = None,
    ) -> list[PluginWidget]:
        """Return widgets with options populated from project context.

        Override this to dynamically populate widget ``options`` (e.g.
        populate a multiselect from classifier predictions discovered
        under ``project_root``). The default implementation delegates to
        :meth:`get_widgets` so plugins that don't need context-aware
        widgets do not need to override it.

        Args:
            project_root: Path to the current project directory, or
                ``None`` when rendering outside a project (e.g. CLI).

        Returns:
            List of PluginWidget instances defining the plugin's parameters.
        """
        del project_root  # unused in default implementation
        return self.get_widgets()

    @abstractmethod
    def run(
        self,
        params: dict[str, Any],
        project_root: Path,
        input_images: dict[str, Path],
    ) -> PluginResult:
        """Execute the plugin analysis.

        Args:
            params: Parameter values keyed by PluginWidget.key.
                Values are already type-converted by the UI widgets.
            project_root: Path to the current project directory.
            input_images: Available pipeline outputs keyed by name.
                Common keys: "raw", "preprocessed", "segmented",
                "tracked", "features". Values are directory paths.

        Returns:
            PluginResult with success status, output paths, and summary.
        """
        ...

    def validate_inputs(
        self,
        params: dict[str, Any],
        input_images: dict[str, Path],
    ) -> str | None:
        """Optional pre-run validation.

        Override to check that required inputs exist or parameters are valid
        before execution. Called before run().

        Args:
            params: Parameter values keyed by PluginWidget.key.
            input_images: Available pipeline output paths.

        Returns:
            Error message string if validation fails, or None if valid.
        """
        return None
