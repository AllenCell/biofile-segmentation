"""
Regression tests for the table select-all / multi-row scene filter.

The annotation summary table's "click the corner above the row numbers"
gesture selects every row. Without the filter here, that selection would
pass object IDs from **every scene** into highlight_selected_objects,
which paints class colors onto the currently-loaded labels layer — so a
same-numbered object in the current scene gets colored with another
scene's class label. The user reported this as "wrong colors for masks
that share an ID across scenes."

The handler itself is entangled with magicgui/Qt; this test covers the
pure decision table (what rows make it into the highlight set, and
whether a scene switch is triggered) so a regression here is caught
without a display.
"""

from __future__ import annotations

import pytest


def _filter_selection(row_records: list[tuple], current_scene: str) -> tuple:
    """Mirror sync_canvas_to_table_selection's row-filter decision.

    Returns (relevant_rows, should_switch_to_scene_or_None).

    * Single selection → keep as-is; if scene differs, request scene switch.
    * Multi selection → keep only rows whose scene matches current; NEVER
      request a scene switch (user didn't pick one row).
    """
    if not row_records:
        return ([], None)
    if len(row_records) == 1:
        obj_id, t, scene, cls = row_records[0]
        switch = scene if (scene and current_scene and scene != current_scene) else None
        return (row_records, switch)
    relevant = [r for r in row_records if r[2] == current_scene]
    return (relevant, None)


@pytest.mark.unit
class TestMultiRowSelectionFilter:
    def test_select_all_drops_cross_scene_rows(self):
        """Select-all with mixed scenes keeps only the current scene's rows."""
        rows = [
            (5, 3, "Pos0", "healthy"),
            (5, 3, "Pos1", "metaphase"),
            (7, 4, "Pos0", "apoptotic"),
            (9, 2, "Pos2", "healthy"),
        ]
        relevant, switch = _filter_selection(rows, current_scene="Pos0")
        assert switch is None, "multi-select must not trigger a scene switch"
        assert [(r[0], r[1]) for r in relevant] == [(5, 3), (7, 4)]

    def test_select_all_no_current_scene_rows(self):
        """If none of the selected rows are from current scene, return empty
        so the handler can bail out without repainting."""
        rows = [
            (5, 3, "Pos1", "healthy"),
            (9, 2, "Pos2", "metaphase"),
        ]
        relevant, switch = _filter_selection(rows, current_scene="Pos0")
        assert relevant == []
        assert switch is None

    def test_single_row_different_scene_triggers_switch(self):
        """Single-row click is a navigation gesture — preserve scene-switch."""
        rows = [(5, 3, "Pos1", "metaphase")]
        relevant, switch = _filter_selection(rows, current_scene="Pos0")
        assert relevant == rows
        assert switch == "Pos1", "single click on a foreign-scene row should request a switch"

    def test_single_row_same_scene_no_switch(self):
        rows = [(5, 3, "Pos0", "healthy")]
        relevant, switch = _filter_selection(rows, current_scene="Pos0")
        assert relevant == rows
        assert switch is None

    def test_empty_current_scene_does_not_switch_on_single_row(self):
        """Before any scene loads, current_scene is "". Don't try to "switch"
        to a blank scene — the scene-switch predicate requires both sides."""
        rows = [(5, 3, "Pos1", "metaphase")]
        relevant, switch = _filter_selection(rows, current_scene="")
        assert relevant == rows
        assert switch is None

    def test_multi_select_in_single_scene_keeps_everything(self):
        """Filter is only dropping rows when they genuinely don't belong."""
        rows = [
            (5, 3, "Pos0", "healthy"),
            (7, 4, "Pos0", "apoptotic"),
        ]
        relevant, switch = _filter_selection(rows, current_scene="Pos0")
        assert relevant == rows
        assert switch is None

    def test_first_scene_id_comes_from_relevant_not_row_records(self):
        """The handler writes annotation_widget.scene_id from `relevant[0]`,
        not from the raw select-all; this test documents that contract so
        someone doesn't accidentally switch back to `row_records[0]`.

        Why it matters: if the first selected row is from Pos1 but the user
        is in Pos0, pulling scene_id from row_records[0] would write "Pos1"
        into the widget — and the next annotation shortcut would save to
        Pos1 instead of the scene the user is looking at.
        """
        rows = [
            (5, 3, "Pos1", "metaphase"),  # first row, cross-scene
            (7, 4, "Pos0", "healthy"),
            (9, 5, "Pos0", "apoptotic"),
        ]
        relevant, _ = _filter_selection(rows, current_scene="Pos0")
        assert relevant[0][2] == "Pos0", "relevant[0] must be a current-scene row so widget.scene_id stays correct"
