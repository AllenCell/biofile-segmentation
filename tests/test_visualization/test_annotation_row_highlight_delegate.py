"""Regression tests for the annotation-table selected-row highlight delegate.

The delegate reads and writes ``QStyleOptionViewItem.palette``. Under PySide6
the old unscoped enum aliases (``QPalette.Text``) resolve on the *class* only —
PySide6's forgiveness mode is a class-level shim, so ``some_palette.Text`` on an
*instance* raises ``AttributeError``. PyQt5 allowed both, which is why the crash
only appeared after the PySide6 switch: selecting a row in the annotation
summary raised out of ``QStyledItemDelegate.paint`` and cascaded through
napari's event filters.

CI installs no Qt binding, so the functional test below skips there; it is the
local/GUI gate. ``test_no_instance_level_qt_enum_access`` is the part that runs
everywhere and keeps the pattern from creeping back in.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

# Qt needs an offscreen platform on headless runners.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def qapp():
    # qtpy itself imports without a binding and only raises on submodule
    # access, so skipping on "qtpy" alone would ERROR on a bindingless CI
    # rather than skip. Resolve the binding here.
    pytest.importorskip(
        "qtpy.QtWidgets",
        reason="no Qt binding installed",
        # qtpy raises QtBindingsNotFoundError — an ImportError, but NOT a
        # ModuleNotFoundError. pytest 9.1 narrowed importorskip's default to
        # ModuleNotFoundError, so without this it propagates and ERRORS.
        exc_type=ImportError,
    )
    from qtpy.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.mark.gui
def test_highlight_delegate_paints_selected_row_without_error(qapp):
    """Test that the delegate paints a selected row without raising.

    Guards the PySide6 scoped-enum crash: instance-level ``option.palette.Text``
    raised AttributeError for every selected cell once the annotation summary
    had rows.
    """
    from qtpy.QtCore import QRect
    from qtpy.QtGui import QPainter, QPixmap
    from qtpy.QtWidgets import (
        QStyle,
        QStyleOptionViewItem,
        QTableWidget,
        QTableWidgetItem,
    )

    from bfs2.visualization.annotation_widget import _make_highlight_delegate

    table = QTableWidget(2, 2)
    for row in range(2):
        for col in range(2):
            table.setItem(row, col, QTableWidgetItem(f"r{row}c{col}"))
    index = table.model().index(1, 0)

    delegate = _make_highlight_delegate()

    option = QStyleOptionViewItem()
    option.rect = QRect(0, 0, 80, 20)
    option.state = QStyle.StateFlag.State_Enabled | QStyle.StateFlag.State_Selected | QStyle.StateFlag.State_Active

    # Keep the pixmap alive: a temporary would be freed under the painter.
    pixmap = QPixmap(80, 20)
    painter = QPainter(pixmap)
    try:
        delegate.paint(painter, option, index)
    finally:
        painter.end()


@pytest.mark.gui
def test_highlight_delegate_init_style_option_sets_highlight_colors(qapp):
    """Test that initStyleOption writes the orange highlight onto the palette.

    ``option.palette`` can hand back a copy, so the delegate must assign the
    modified palette back; this asserts the write actually lands.
    """
    from qtpy.QtCore import QRect
    from qtpy.QtGui import QPalette
    from qtpy.QtWidgets import (
        QStyle,
        QStyleOptionViewItem,
        QTableWidget,
        QTableWidgetItem,
    )

    from bfs2.visualization.annotation_widget import (
        _SELECTION_BG_HEX,
        _SELECTION_FG_HEX,
        _make_highlight_delegate,
    )

    table = QTableWidget(1, 1)
    table.setItem(0, 0, QTableWidgetItem("cell"))
    index = table.model().index(0, 0)

    option = QStyleOptionViewItem()
    option.rect = QRect(0, 0, 80, 20)
    option.state = QStyle.StateFlag.State_Enabled | QStyle.StateFlag.State_Selected | QStyle.StateFlag.State_Active

    _make_highlight_delegate().initStyleOption(option, index)

    assert option.palette.color(QPalette.ColorRole.Highlight).name() == _SELECTION_BG_HEX.lower()
    assert option.palette.color(QPalette.ColorRole.HighlightedText).name() == _SELECTION_FG_HEX.lower()


@pytest.mark.unit
def test_no_instance_level_qt_enum_access():
    """Test that no Qt enum is read off an object instance in visualization code.

    Runs without a Qt binding, which is the point: CI installs none, so a
    reintroduced ``option.palette.Text`` would otherwise ship green and only
    surface as a crash in a real napari session.
    """
    # e.g. `option.palette.Text` / `opt.palette.HighlightedText` — a capitalized
    # enum member read off something that is clearly an instance, not a class.
    #
    # Two spellings, because both crash identically under PySide6 and only the
    # first was being checked:
    #   1. an attribute chain — `option.palette.Text`
    #   2. a local variable — `palette = option.palette` then `palette.Text`,
    #      which the chain pattern cannot see at all.
    # `QPalette.Text` on the CLASS is fine (forgiveness mode is class-level),
    # so the local-variable pattern must not match a capitalized receiver.
    chained = re.compile(r"\.palette\.(?=[A-Z])(?!ColorRole\b|ColorGroup\b)\w+")
    # A lowercase-initial receiver is an instance; `QPalette.Text` on the CLASS
    # is fine, since PySide6's forgiveness mode is a class-level shim. The
    # receiver is filtered in Python rather than folded into the pattern
    # because a case-insensitive flag would defeat the very lowercase check
    # that separates the instance form from the class form.
    on_variable = re.compile(r"\b([a-z_]\w*)\.(?=[A-Z])(?!ColorRole\b|ColorGroup\b)(\w+)")

    def offends(line: str) -> bool:
        if chained.search(line):
            return True
        return any("palette" in match.group(1).lower() for match in on_variable.finditer(line))

    viz_dir = Path(__file__).resolve().parents[2] / "bfs2" / "visualization"
    hits = [
        f"{path.name}:{lineno}: {line.strip()}"
        for path in sorted(viz_dir.rglob("*.py"))
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if offends(line)
    ]

    assert not hits, "Use scoped enums (QPalette.ColorRole.X) — PySide6 rejects instance access:\n" + "\n".join(hits)


@pytest.mark.unit
def test_the_enum_scan_catches_both_spellings():
    """The scan itself needs testing — it silently passed on half the forms.

    Only the `option.palette.Text` chain was detected. The local-variable form
    (`palette = option.palette` then `palette.Text`) crashes identically under
    PySide6 and went unseen.
    """
    chained = re.compile(r"\.palette\.(?=[A-Z])(?!ColorRole\b|ColorGroup\b)\w+")
    on_variable = re.compile(r"\b([a-z_]\w*)\.(?=[A-Z])(?!ColorRole\b|ColorGroup\b)(\w+)")

    def offends(line: str) -> bool:
        if chained.search(line):
            return True
        return any("palette" in m.group(1).lower() for m in on_variable.finditer(line))

    must_flag = [
        "option.palette.Text",
        "palette.Text",
        "some_palette.HighlightedText",
    ]
    # Known gap, stated rather than papered over: an alias whose name does not
    # mention palette (`pal = option.palette` on one line, `pal.Highlight` on
    # the next) is invisible to a line-based scan. Catching it needs AST
    # dataflow. The convention in this package is to keep `palette` in the
    # name, which is what makes the scan above sufficient in practice.
    known_gap = "pal.Highlight"
    must_pass = [
        "QPalette.Text",  # class access is what forgiveness mode supports
        "option.palette.color(QPalette.ColorRole.Text)",
        "palette.color(QPalette.ColorRole.Highlight)",
        "palette.setColor(QPalette.ColorRole.Text, color)",
        "option.palette = palette",
    ]

    assert [line for line in must_flag if not offends(line)] == []
    assert [line for line in must_pass if offends(line)] == []
    assert not offends(known_gap), "if this starts passing, tighten the docstring above"
