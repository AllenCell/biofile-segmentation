"""Headless plugin-parameter marshalling must match what the GUI hands plugins.

CSV values are always strings. ``_extract_plugin_params`` converts them back to
the Python types the Streamlit page passes to ``plugin.run()``: a list for
multiselect, an int ``(lo, hi)`` tuple for range_slider, a comma-joined string
for gpu_multiselect, and float-vs-int keyed on the widget's declared default.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from bfs2.cli import _extract_plugin_params
from bfs2.plugins.base import BFS2Plugin, PluginResult, PluginWidget


class MarshallingPlugin(BFS2Plugin):
    """Fake plugin exercising every widget type the CLI marshals."""

    name = "Marshalling Plugin"
    description = "Widget-type coverage for headless param extraction"

    def get_widgets(self) -> list[PluginWidget]:
        return [
            PluginWidget(
                key="channels",
                label="Channels",
                widget_type="multiselect",
                default=[],
                options=["0: 488", "1: 640"],
            ),
            PluginWidget(
                key="timepoint_range",
                label="Timepoints",
                widget_type="range_slider",
                default=(0, 10),
                min_value=0,
                max_value=10,
                step=1,
            ),
            PluginWidget(
                key="gpu_devices",
                label="GPUs",
                widget_type="gpu_multiselect",
                default="auto",
            ),
            PluginWidget(
                key="radius_um",
                label="Radius (um)",
                widget_type="number_input",
                default=50.0,
                step=1.0,
                format="%.2f",
            ),
            PluginWidget(
                key="min_track_length",
                label="Min track length",
                widget_type="number_input",
                default=3,
                step=1.0,
            ),
            PluginWidget(
                key="smoothing_iterations",
                label="Smoothing iterations",
                widget_type="number_input",
                default=3,
                min_value=1,
                max_value=10,
                step=1,
            ),
            PluginWidget(
                key="fit_sphere",
                label="Fit sphere",
                widget_type="checkbox",
                default=True,
            ),
        ]

    def run(
        self,
        params: dict[str, Any],
        project_root: Path,
        input_images: dict[str, Path],
    ) -> PluginResult:
        return PluginResult(success=True)


def _extract(**csv_values: str) -> dict[str, Any]:
    plugin = MarshallingPlugin()
    params = {plugin.csv_key(k): v for k, v in csv_values.items()}
    return _extract_plugin_params(plugin, params)


@pytest.mark.unit
def test_multiselect_value_becomes_list_of_labels():
    """A saved multiselect must arrive as a list, not one comma-joined string."""
    assert _extract(channels="0: 488,1: 640")["channels"] == ["0: 488", "1: 640"]


@pytest.mark.unit
def test_range_slider_value_becomes_int_tuple():
    assert _extract(timepoint_range="2,7")["timepoint_range"] == (2, 7)


@pytest.mark.unit
def test_range_slider_unparseable_value_falls_back_to_default():
    assert _extract(timepoint_range="abc")["timepoint_range"] == (0, 10)


@pytest.mark.unit
def test_gpu_multiselect_value_stays_a_string():
    """The GUI stores/returns device ids as a comma-joined string."""
    assert _extract(gpu_devices="0,1")["gpu_devices"] == "0,1"


@pytest.mark.unit
def test_fractional_value_on_integral_step_widget_stays_float():
    """``step=1.0`` is only a UI increment; a typed 47.35 must not truncate."""
    value = _extract(radius_um="47.35")["radius_um"]
    assert isinstance(value, float)
    assert value == pytest.approx(47.35)


@pytest.mark.unit
def test_all_int_widget_stays_int():
    value = _extract(smoothing_iterations="5")["smoothing_iterations"]
    assert isinstance(value, int)
    assert value == 5


@pytest.mark.unit
def test_int_default_with_float_step_becomes_float_like_the_gui():
    """_coerce_numeric_widget_args floats the whole widget if any arg is a float."""
    value = _extract(min_track_length="5")["min_track_length"]
    assert isinstance(value, float)
    assert value == pytest.approx(5.0)


@pytest.mark.unit
def test_checkbox_false_string_becomes_false():
    assert _extract(fit_sphere="False")["fit_sphere"] is False
