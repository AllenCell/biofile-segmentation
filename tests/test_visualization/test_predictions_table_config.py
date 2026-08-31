"""Regression tests for the View Predictions table setup.

``configure_predictions_table`` runs inside a best-effort ``try/except`` that
logs at DEBUG, so anything raising partway through leaves the table at Qt's
defaults and says nothing. That happened: the block installed a
``QSortFilterProxyModel`` via ``native.setModel(...)``, but magicgui's ``Table``
is a ``QTableWidget`` whose ``setModel()`` is a private method that raises. The
three lines after it never ran, so the table kept single-cell selection with no
selected-row highlight, and the corner-button select-all had nothing to select
rows with — reported as "the row does not get highlighted, I can only view one
row, and the top-left corner click does not work".

``test_predictions_table_never_calls_setmodel`` parses the AST (not the source
text, which mentions ``setModel`` in prose) and runs everywhere. The functional
tests need a Qt binding and are the local/GUI gate.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

# Qt needs an offscreen platform on headless runners.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

WIDGET_SOURCE = Path(__file__).resolve().parents[2] / "bfs2" / "visualization" / "annotation_widget.py"


@pytest.mark.unit
def test_predictions_table_never_calls_setmodel():
    """No setModel() call survives in the widget module.

    magicgui tables are QTableWidgets; setModel() is private there and raises,
    taking the rest of its enclosing try block with it.
    """
    tree = ast.parse(WIDGET_SOURCE.read_text(encoding="utf-8"))
    offenders = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "setModel"
    ]
    assert not offenders, (
        f"setModel() called at line(s) {offenders}; QTableWidget.setModel() is private and raises, "
        "silently skipping the rest of the table configuration. Sort the dataframe instead."
    )


@pytest.fixture
def qapp():
    # qtpy imports without a binding and only raises on submodule access, so
    # skipping on "qtpy" alone would ERROR on a bindingless CI rather than skip.
    pytest.importorskip(
        "qtpy.QtWidgets",
        reason="no Qt binding installed",
        # qtpy raises QtBindingsNotFoundError — an ImportError but NOT a
        # ModuleNotFoundError, which is all pytest 9.1 catches by default.
        exc_type=ImportError,
    )
    from qtpy.QtWidgets import QApplication

    yield QApplication.instance() or QApplication([])


@pytest.fixture
def configured_table(qapp):
    """A 3-row table put through the real configuration function."""
    from qtpy.QtWidgets import QTableWidget, QTableWidgetItem

    from bfs2.visualization.annotation_widget import configure_predictions_table

    table = QTableWidget(3, 2)
    table.setHorizontalHeaderLabels(["Object ID", "Predicted Class"])
    for row in range(3):
        table.setItem(row, 0, QTableWidgetItem(str(row)))
        table.setItem(row, 1, QTableWidgetItem("mitotic"))
    clicks: list[int] = []
    configure_predictions_table(table, clicks.append)
    return table, clicks


@pytest.mark.gui
def test_configure_predictions_table_selects_whole_rows(configured_table):
    """Clicking a row selects the row, not a single cell."""
    from qtpy.QtWidgets import QAbstractItemView

    table, _ = configured_table
    assert table.selectionMode() == QAbstractItemView.SelectionMode.ExtendedSelection
    assert table.selectionBehavior() == QAbstractItemView.SelectionBehavior.SelectRows

    table.selectRow(1)
    selected = {index.row() for index in table.selectionModel().selectedIndexes()}
    assert selected == {1}
    # SelectRows means the whole row comes back, which is what the selection
    # handler reads columns off of.
    assert len(table.selectionModel().selectedIndexes()) == table.columnCount()


@pytest.mark.gui
def test_configure_predictions_table_corner_button_selects_all_rows(configured_table):
    """The top-left corner button (selectAll) reaches every row."""
    table, _ = configured_table
    assert table.isCornerButtonEnabled()

    table.selectAll()
    selected = {index.row() for index in table.selectionModel().selectedIndexes()}
    assert selected == {0, 1, 2}


@pytest.mark.gui
def test_configure_predictions_table_applies_row_highlight(configured_table):
    """The selected row gets the high-contrast paint delegate, not Qt defaults."""
    table, _ = configured_table
    assert type(table.itemDelegate()).__name__ == "_HighlightRowDelegate"


@pytest.mark.gui
def test_configure_predictions_table_header_click_calls_back(configured_table):
    """Header clicks are routed to the caller's data-side sort.

    Qt's own sorting stays off — it would sort the DisplayRole strings, putting
    "10" before "2" in Object ID.
    """
    table, clicks = configured_table
    assert table.isSortingEnabled() is False

    table.horizontalHeader().sectionClicked.emit(0)
    assert clicks == [0]
