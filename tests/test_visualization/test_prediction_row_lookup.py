"""Rows are matched by (scene, object id, timepoint) — never by position.

Clicking object 461 in the annotation summary selected 471 in View Predictions
and left both highlighted. Two causes, both covered here: a row index is not an
object id once the table has been sorted, and the previous selection has to be
cleared or the two tables show different objects.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def qapp():
    pytest.importorskip("qtpy.QtWidgets", reason="no Qt binding installed", exc_type=ImportError)
    from qtpy.QtWidgets import QApplication

    yield QApplication.instance() or QApplication([])


def _table(qapp, rows):
    """rows: list of (scene, object_id, timepoint)."""
    from qtpy.QtWidgets import QTableWidget, QTableWidgetItem

    t = QTableWidget(len(rows), 3)
    t.setHorizontalHeaderLabels(["Scene ID", "Object ID", "Timepoint"])
    for r, (scene, obj, tp) in enumerate(rows):
        for c, value in enumerate((scene, obj, tp)):
            t.setItem(r, c, QTableWidgetItem(str(value)))
    return t


@pytest.mark.gui
def test_matches_by_object_id_not_row_position(qapp):
    """The 461 -> 471 case: sorted table, so row index != object id."""
    from bfs2.visualization.annotation_widget import prediction_rows_for_objects

    # Descending object ids: object 461 sits at row 1, not row 461.
    t = _table(qapp, [("S0", 471, 1), ("S0", 461, 1), ("S0", 451, 1)])
    assert prediction_rows_for_objects(t.model(), [461], 1, "S0") == [1]


@pytest.mark.gui
def test_a_different_scene_with_the_same_ids_is_not_matched(qapp):
    from bfs2.visualization.annotation_widget import prediction_rows_for_objects

    t = _table(qapp, [("S1", 461, 1), ("S0", 461, 1)])
    assert prediction_rows_for_objects(t.model(), [461], 1, "S0") == [1]


@pytest.mark.gui
def test_a_different_timepoint_is_not_matched(qapp):
    """Both timepoints are checked: a lookup that always returned the LAST
    matching row would satisfy the t=1 case alone."""
    from bfs2.visualization.annotation_widget import prediction_rows_for_objects

    t = _table(qapp, [("S0", 461, 2), ("S0", 461, 1)])
    assert prediction_rows_for_objects(t.model(), [461], 1, "S0") == [1]
    assert prediction_rows_for_objects(t.model(), [461], 2, "S0") == [0]


@pytest.mark.gui
def test_a_multi_row_selection_maps_to_every_matching_row(qapp):
    from bfs2.visualization.annotation_widget import prediction_rows_for_objects

    t = _table(qapp, [("S0", 10, 1), ("S0", 20, 1), ("S0", 30, 1)])
    assert prediction_rows_for_objects(t.model(), [30, 10], 1, "S0") == [0, 2]


@pytest.mark.gui
def test_an_object_absent_from_the_table_selects_nothing(qapp):
    """Better an empty selection than an arbitrary row."""
    from bfs2.visualization.annotation_widget import prediction_rows_for_objects

    t = _table(qapp, [("S0", 10, 1)])
    assert prediction_rows_for_objects(t.model(), [999], 1, "S0") == []


@pytest.mark.gui
def test_no_object_ids_selects_nothing(qapp):
    from bfs2.visualization.annotation_widget import prediction_rows_for_objects

    t = _table(qapp, [("S0", 10, 1)])
    assert prediction_rows_for_objects(t.model(), [], 1, "S0") == []
