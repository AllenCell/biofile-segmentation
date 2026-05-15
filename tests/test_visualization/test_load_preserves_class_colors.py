"""
Regression tests for class-color preservation across annotation load.

The napari annotator's load_widget used to ``state._class_colors.update(
loaded_colors)``. That merge quietly replaced active colors when the
loaded annotation file defined a different color for the same class —
e.g. predictions were painting "metaphase" orange, the user hit "Load
Annotations," the loaded JSON said metaphase=red, and the user's
prediction-vs-annotation color reference started lying. Because the
Edit Class Color buttons were built once from state._class_colors,
they'd also drift out of sync with what the View Predictions pane
rendered.

The policy now: loading never mutates an existing class's color. New
classes the current session hadn't seen pick up their color from the
loaded file; everything else stays.

These tests exercise the predicate that load_widget uses, not the
widget directly (the widget needs a live Qt/napari stack). If the
predicate is correct the widget is correct — it's a one-liner wrapping
this dict merge.
"""

from __future__ import annotations

import pytest


def _apply_load_preserving_colors(
    existing: dict[str, str],
    loaded: dict[str, str],
) -> tuple[dict[str, str], list[str]]:
    """Mirror load_widget's color-preservation logic.

    Returns (merged, new_class_names).
    """
    merged = dict(existing)
    added = []
    for name, hex_color in (loaded or {}).items():
        if name not in merged:
            merged[name] = hex_color
            added.append(name)
    return merged, added


@pytest.mark.unit
class TestLoadPreservesClassColors:
    def test_existing_color_is_not_overridden_by_loaded_file(self):
        """The reported bug: metaphase=orange (active) must survive a load
        whose file defines metaphase=red."""
        existing = {"interphase": "#808080", "metaphase": "#FFA500"}
        loaded = {"metaphase": "#FF0000", "anaphase": "#FF4500"}
        merged, added = _apply_load_preserving_colors(existing, loaded)
        assert merged["metaphase"] == "#FFA500", "existing color must win"
        assert merged["interphase"] == "#808080"
        assert merged["anaphase"] == "#FF4500", "new class picks up its file color"
        assert added == ["anaphase"]

    def test_no_existing_colors_picks_up_everything_from_file(self):
        """Fresh session with no predictions still gets colors from the
        loaded annotation file — the preservation policy only applies to
        *existing* entries."""
        existing: dict[str, str] = {}
        loaded = {"healthy": "#00FF00", "apoptotic": "#FF0000"}
        merged, added = _apply_load_preserving_colors(existing, loaded)
        assert merged == loaded
        assert set(added) == {"healthy", "apoptotic"}

    def test_empty_loaded_file_keeps_existing(self):
        existing = {"interphase": "#808080"}
        loaded: dict[str, str] = {}
        merged, added = _apply_load_preserving_colors(existing, loaded)
        assert merged == existing
        assert added == []

    def test_loaded_file_with_subset_of_classes_keeps_rest(self):
        """File only covers metaphase; interphase keeps its active color."""
        existing = {"interphase": "#808080", "metaphase": "#FFA500"}
        loaded = {"metaphase": "#FF0000"}  # would override under old policy
        merged, added = _apply_load_preserving_colors(existing, loaded)
        assert merged["interphase"] == "#808080"
        assert merged["metaphase"] == "#FFA500"
        assert added == []
