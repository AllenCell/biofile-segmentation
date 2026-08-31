"""Clear Annotation applies to the whole table selection, across every scene.

The corner select-all handle selects every row — 889 in a real session — and
the clear is NOT filtered to the loaded scene the way the highlight path is,
then autosaves. So a misplaced click was one keystroke from wiping a training
set, with only an ``[INFO] Cleared N annotation(s)`` line to show for it.

Single-row clears are the normal workflow and must never be interrupted.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from bfs2.visualization.annotation_widget import (  # noqa: E402
    confirm_bulk_clear,
    describe_clear_scope,
)


@pytest.mark.unit
def test_single_row_clear_is_never_interrupted():
    assert confirm_bulk_clear([(5, 1, "scene_a")]) is True


@pytest.mark.unit
def test_an_empty_selection_needs_no_confirmation():
    assert confirm_bulk_clear([]) is True


@pytest.mark.unit
def test_scope_names_the_scene_for_a_single_scene_clear():
    scope = describe_clear_scope([(5, 1, "scene_a"), (6, 1, "scene_a")])
    assert scope == "2 annotations in scene_a"


@pytest.mark.unit
def test_scope_counts_scenes_because_the_clear_is_not_scene_filtered():
    scope = describe_clear_scope([(5, 1, "scene_a"), (6, 1, "scene_b"), (7, 1, "scene_c")])
    assert scope == "3 annotations across 3 scenes"


@pytest.mark.unit
def test_scope_tolerates_annotations_with_no_scene_id():
    assert describe_clear_scope([(5, 1, ""), (6, 1, None)]) == "2 annotations"


@pytest.mark.unit
def test_scope_is_singular_for_one_row():
    assert describe_clear_scope([(5, 1, "scene_a")]) == "1 annotation in scene_a"


@pytest.mark.unit
def test_multi_row_clear_proceeds_when_no_dialog_can_be_shown(monkeypatch, capsys):
    """Failing closed would make Clear a silent no-op — its own trap.

    The absence of a QApplication is forced rather than assumed: another test
    in the session may already have created one, which would silently turn
    this into a test of the dialog path instead.
    """
    qtwidgets = pytest.importorskip("qtpy.QtWidgets", exc_type=ImportError)
    monkeypatch.setattr(qtwidgets.QApplication, "instance", staticmethod(lambda: None))

    assert confirm_bulk_clear([(5, 1, "scene_a"), (6, 1, "scene_b")]) is True
    assert "Could not confirm bulk clear" in capsys.readouterr().out


@pytest.mark.gui
def test_multi_row_clear_is_cancellable(monkeypatch):
    # qtpy imports fine with no binding and only raises on submodule access,
    # so skipping on "qtpy" alone would ERROR rather than skip on a
    # bindingless runner. Resolve the binding here.
    pytest.importorskip("qtpy.QtWidgets", exc_type=ImportError)
    from qtpy.QtWidgets import QApplication, QMessageBox

    app = QApplication.instance() or QApplication([])
    assert app is not None

    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Cancel))
    assert confirm_bulk_clear([(5, 1, "scene_a"), (6, 1, "scene_b")]) is False

    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))
    assert confirm_bulk_clear([(5, 1, "scene_a"), (6, 1, "scene_b")]) is True


@pytest.mark.unit
def test_clear_widget_asks_before_deleting():
    import inspect

    from bfs2.visualization import annotation_widget

    source = inspect.getsource(annotation_widget.create_annotation_widgets)
    confirm = source.index("if not confirm_bulk_clear(annotations_to_clear):")
    remove = source.index("state.annotation_manager.remove_annotation(")
    assert confirm < remove, "the confirmation must gate the removal loop, not follow it"
