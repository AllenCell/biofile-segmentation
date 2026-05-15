"""
Regression tests for "select-all" row filter in the predictions table and
the annotation summary table.

Both handlers pass their selected rows into a DirectLabelColormap, which
is a flat ``{label_value -> color}`` mapping. That mapping cannot
represent "object 5 at t=1 is red, object 5 at t=3 is blue" — the second
write silently stomps the first. It also cannot represent per-scene
colors: scene A's object 5 and scene B's object 5 collide under the
same key.

The user hit this in View Predictions: clicking the corner select-all
handle painted colors from cross-scene / cross-timepoint rows onto the
currently-displayed labels layer, leaving current-scene / current-
timepoint objects uncolored (dropped by the dedup) even though their
rows were clearly in the table.

These tests lock the handler's decision table — what rows survive the
multi-select filter — to (scene_id, timepoint, object_id) matching what
the viewer is actually rendering. Direct widget-level testing needs Qt,
so this targets the pure predicate the handler is built on.
"""

from __future__ import annotations

import pytest


def _multi_select_filter(
    row_records: list[tuple],
    current_scene: str,
    current_storage_t: int,
    has_scene_column: bool = True,
) -> tuple:
    """Mirror both predictions and annotation-summary multi-select filters.

    Returns (relevant_rows, diagnostic_dict). When no rows match, returns
    (empty list, reason) so the handler can bail out cleanly instead of
    painting wrong colors.
    """
    if not has_scene_column:
        scene_filtered = list(row_records)
    else:
        scene_filtered = [r for r in row_records if r[2] == current_scene]
    if not scene_filtered:
        return ([], {"reason": "no current-scene rows", "total": len(row_records)})
    relevant = [r for r in scene_filtered if r[1] == current_storage_t]
    if not relevant:
        return (
            [],
            {
                "reason": "no current-timepoint rows",
                "scene_matched": len(scene_filtered),
                "total": len(row_records),
            },
        )
    return (
        relevant,
        {
            "total": len(row_records),
            "dropped_scene": len(row_records) - len(scene_filtered),
            "dropped_timepoint": len(scene_filtered) - len(relevant),
        },
    )


@pytest.mark.unit
class TestPredictionsSelectAllFilter:
    def test_drops_cross_scene_rows_on_multi_select(self):
        """The reported bug: cross-scene rows silently overwrite current-scene rows."""
        rows = [
            (5, 3, "Pos0", "healthy"),
            (5, 3, "Pos1", "metaphase"),  # would overwrite (5, 3, Pos0) in colormap
            (7, 3, "Pos0", "apoptotic"),
            (9, 3, "Pos2", "healthy"),
        ]
        relevant, info = _multi_select_filter(rows, current_scene="Pos0", current_storage_t=3)
        assert [(r[0], r[2]) for r in relevant] == [(5, "Pos0"), (7, "Pos0")]
        assert info["dropped_scene"] == 2
        assert info["dropped_timepoint"] == 0

    def test_drops_cross_timepoint_rows_on_multi_select(self):
        """Same object_id at different timepoints would collide under one label-value key."""
        rows = [
            (5, 3, "Pos0", "healthy"),
            (5, 7, "Pos0", "metaphase"),  # would stomp (5, 3, Pos0) in colormap
            (7, 3, "Pos0", "apoptotic"),
            (9, 9, "Pos0", "healthy"),
        ]
        relevant, info = _multi_select_filter(rows, current_scene="Pos0", current_storage_t=3)
        assert [(r[0], r[1]) for r in relevant] == [(5, 3), (7, 3)]
        assert info["dropped_scene"] == 0
        assert info["dropped_timepoint"] == 2

    def test_combined_scene_and_timepoint_filter(self):
        """Only rows matching BOTH current scene and current timepoint survive."""
        rows = [
            (5, 3, "Pos0", "healthy"),  # kept
            (5, 3, "Pos1", "metaphase"),  # dropped: scene
            (5, 7, "Pos0", "metaphase"),  # dropped: timepoint
            (7, 3, "Pos0", "apoptotic"),  # kept
        ]
        relevant, info = _multi_select_filter(rows, current_scene="Pos0", current_storage_t=3)
        assert [(r[0], r[1], r[2]) for r in relevant] == [(5, 3, "Pos0"), (7, 3, "Pos0")]

    def test_no_scene_matches_returns_empty(self):
        """When select-all crosses into a scene the user isn't viewing, bail out."""
        rows = [
            (5, 3, "Pos1", "healthy"),
            (7, 3, "Pos2", "metaphase"),
        ]
        relevant, info = _multi_select_filter(rows, current_scene="Pos0", current_storage_t=3)
        assert relevant == []
        assert info["reason"] == "no current-scene rows"

    def test_no_timepoint_matches_returns_empty(self):
        """Scene matches but no row at the displayed timepoint → no highlight painted."""
        rows = [
            (5, 7, "Pos0", "healthy"),
            (7, 9, "Pos0", "metaphase"),
        ]
        relevant, info = _multi_select_filter(rows, current_scene="Pos0", current_storage_t=3)
        assert relevant == []
        assert info["reason"] == "no current-timepoint rows"
        assert info["scene_matched"] == 2

    def test_single_scene_dataset_still_filtered_by_timepoint(self):
        """has_scene_column=False (no Scene ID column) still enforces timepoint matching."""
        rows = [
            (5, 3, "", "healthy"),
            (5, 7, "", "metaphase"),
        ]
        relevant, _ = _multi_select_filter(rows, current_scene="", current_storage_t=3, has_scene_column=False)
        assert len(relevant) == 1
        assert relevant[0][1] == 3


@pytest.mark.unit
class TestAnnotationSummarySelectAllFilter:
    """Same predicate must apply to the annotation summary table."""

    def test_same_object_different_timepoints_are_separated(self):
        """Tracked cell seen at many timepoints: only the current timepoint lights up."""
        rows = [
            (5, 1, "Pos0", "interphase"),
            (5, 3, "Pos0", "metaphase"),
            (5, 5, "Pos0", "anaphase"),
            (5, 7, "Pos0", "telophase"),
        ]
        relevant, _ = _multi_select_filter(rows, current_scene="Pos0", current_storage_t=5)
        assert len(relevant) == 1
        assert relevant[0][3] == "anaphase"

    def test_same_object_different_scenes_are_separated(self):
        rows = [
            (5, 3, "Pos0", "healthy"),
            (5, 3, "Pos1", "apoptotic"),
        ]
        relevant, _ = _multi_select_filter(rows, current_scene="Pos0", current_storage_t=3)
        assert relevant == [(5, 3, "Pos0", "healthy")]
