"""`headerData` needs a real Qt.Orientation enum, not the int 1.

PyQt5 coerced ints to enums; PySide6 and PyQt6 do not. Every View Predictions
row click raised

    TypeError: headerData called with wrong argument types (int, int, int)

before doing anything, so the panel highlighted nothing and navigated
nowhere — and the canvas->row sync raised on every mask click. Same
scoped-enum trap as the QPalette crash that opened this branch.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.mark.unit
def test_no_positional_int_orientation_survives_in_visualization_code():
    """Runs without a Qt binding — this is the part CI can enforce.

    Parsed rather than grepped: a regex also matches the helper's own
    docstring, which quotes the broken form to explain why it is broken.
    The AST sees calls only.
    """
    import ast

    viz_dir = Path(__file__).resolve().parents[2] / "bfs2" / "visualization"
    hits = []
    for path in sorted(viz_dir.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Attribute) and func.attr == "headerData"):
                continue
            if len(node.args) < 2:
                continue
            orientation = node.args[1]
            if isinstance(orientation, ast.Constant) and isinstance(orientation.value, int):
                hits.append(f"{path.name}:{node.lineno}: headerData(..., {orientation.value}, ...)")

    assert not hits, "Pass Qt.Orientation.Horizontal, not an int — PySide6/PyQt6 reject it:\n" + "\n".join(hits)


@pytest.mark.gui
def test_header_label_reads_the_column_names():
    pytest.importorskip("qtpy.QtWidgets", reason="no Qt binding installed", exc_type=ImportError)
    from qtpy.QtWidgets import QApplication, QTableWidget

    from bfs2.visualization.annotation_widget import header_label

    app = QApplication.instance() or QApplication([])
    assert app is not None
    table = QTableWidget(1, 3)
    table.setHorizontalHeaderLabels(["Object ID", "Timepoint", "Predicted Class"])
    model = table.model()

    assert [header_label(model, c) for c in range(3)] == ["Object ID", "Timepoint", "Predicted Class"]


@pytest.mark.gui
def test_the_old_int_orientation_really_does_raise():
    """Pins WHY the helper exists, so nobody 'simplifies' it back."""
    pytest.importorskip("qtpy.QtWidgets", reason="no Qt binding installed", exc_type=ImportError)
    from qtpy.QtWidgets import QApplication, QTableWidget

    app = QApplication.instance() or QApplication([])
    assert app is not None
    # Hold the widget: `QTableWidget(1, 1).model()` keeps no Python reference to the
    # widget, so it is garbage-collected and the C++ object behind the model dies with
    # it. headerData then raises RuntimeError("Internal C++ object already deleted")
    # instead of the TypeError this test exists to pin -- a shiboken lifetime bug in
    # the fixture, not in the code under test. The other tests here already do this.
    table = QTableWidget(1, 1)
    model = table.model()

    with pytest.raises(TypeError):
        model.headerData(0, 1, 0)


@pytest.mark.gui
def test_an_unreadable_header_yields_empty_not_an_exception():
    pytest.importorskip("qtpy.QtWidgets", reason="no Qt binding installed", exc_type=ImportError)

    from bfs2.visualization.annotation_widget import header_label

    class Broken:
        def headerData(self, *args, **kwargs):
            raise RuntimeError("model deleted")

    assert header_label(Broken(), 0) == ""


@pytest.mark.unit
def test_the_build_marker_is_identifiable_in_a_napari_log():
    """The marker names the copy of this module a napari session is running.

    Shape, not a literal: the marker is meant to be bumped whenever a fix ships
    for hand-copying into an installed .venv, so pinning its value would just
    fail on every bump.
    """
    from bfs2.visualization.annotation_widget import ANNOTATION_WIDGET_BUILD

    assert re.fullmatch(r"[a-z0-9-]+-\d{4}-\d{2}-\d{2}", ANNOTATION_WIDGET_BUILD), (
        f"Build marker {ANNOTATION_WIDGET_BUILD!r} should read '<what-changed>-<YYYY-MM-DD>' so a log "
        "line identifies which copy of annotation_widget.py is loaded."
    )
