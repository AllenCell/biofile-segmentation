"""The predictions panel must not read its own layer writes back as clicks.

Assigning ``layer.colormap`` and ``layer.selected_label`` re-emits
``events.selected_label``, which both the predictions and annotation panels
listen to. Each then selects a table row, which re-runs that table's row
handler, which paints again. In a real session that loop re-applied the
colormap hundreds of times per click and kept re-asserting a stale object over
the one actually clicked.

These are structural tests, parsed from the AST. The loop needs a live napari
canvas to reproduce and a synthetic harness did not trigger it, so what is
pinned here is the invariant that broke: every write is inside the guard, and
the guard covers the writes rather than a whole handler.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

WIDGET_SOURCE = Path(__file__).resolve().parents[2] / "bfs2" / "visualization" / "annotation_widget.py"


def _predictions_widget() -> ast.FunctionDef:
    tree = ast.parse(WIDGET_SOURCE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "create_predictions_viewer_widget":
            return node
    raise AssertionError("create_predictions_viewer_widget not found")


def _guarded_line_ranges(fn: ast.FunctionDef) -> list[range]:
    """Line spans of every ``with _painting_layers():`` block."""
    spans = []
    for node in ast.walk(fn):
        if not isinstance(node, ast.With):
            continue
        for item in node.items:
            call = item.context_expr
            if isinstance(call, ast.Call) and getattr(call.func, "id", None) == "_painting_layers":
                spans.append(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    return spans


def _layer_writes(fn: ast.FunctionDef) -> list[tuple[str, int]]:
    """(attribute, lineno) for every assignment to a Labels layer property."""
    # `color` and `show_selected_label` belong here too: they were left out
    # of the original set and three unguarded writes slipped through behind
    # that gap (CodeRabbit caught them on PR #651).
    watched = {"colormap", "selected_label", "color", "show_selected_label"}
    writes = []
    for node in ast.walk(fn):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Attribute) and target.attr in watched:
                writes.append((target.attr, node.lineno))
    return writes


@pytest.mark.unit
def test_every_layer_write_is_inside_the_paint_guard():
    fn = _predictions_widget()
    spans = _guarded_line_ranges(fn)
    assert spans, "no _painting_layers() blocks — the guard was removed"

    unguarded = [
        f"{attr} at line {lineno}" for attr, lineno in _layer_writes(fn) if not any(lineno in span for span in spans)
    ]
    assert not unguarded, (
        "These writes re-emit events.selected_label outside the guard and will be read back "
        f"as a user click, restarting the feedback loop: {unguarded}"
    )


@pytest.mark.unit
def test_the_row_handler_does_not_deafen_the_annotation_panel_wholesale():
    """A mask click must reach BOTH panels.

    Wrapping the whole row handler in the annotation panel's guard meant an
    object present in both tables could only ever highlight in one.
    """
    source = WIDGET_SOURCE.read_text(encoding="utf-8")
    assert "_annotation_handlers_stood_down" not in source, (
        "The blanket stand-down is back. Guard the layer writes (_painting_layers), "
        "not the entire prediction row handler."
    )


@pytest.mark.unit
def test_the_guard_releases_both_flags_in_a_finally():
    """A raise mid-paint must not leave either panel permanently deaf."""
    fn = _predictions_widget()
    guard = next(
        (n for n in ast.walk(fn) if isinstance(n, ast.FunctionDef) and n.name == "_painting_layers"),
        None,
    )
    assert guard is not None, "_painting_layers is gone"
    tries = [n for n in ast.walk(guard) if isinstance(n, ast.Try)]
    assert tries and any(t.finalbody for t in tries), "_painting_layers must release its flags in a finally"


@pytest.mark.unit
def test_both_panels_mirror_each_other_explicitly():
    """Neither direction may rely on an event leaking between the panels.

    The annotation -> predictions direction worked only because the
    `selected_label` write leaked into the predictions canvas sync; once those
    writes were guarded, predictions -> annotation did not work at all. Both
    are explicit calls now, so they behave the same way in both directions.
    """
    import inspect

    from bfs2.visualization import annotation_widget

    predictions = inspect.getsource(annotation_widget.create_predictions_viewer_widget)
    interface = inspect.getsource(annotation_widget.create_full_annotation_interface)

    assert "state._select_prediction_rows = _select_prediction_rows" in predictions, (
        "the predictions panel must expose a selector for the annotation panel to call"
    )
    assert '_mirror = getattr(state, "_select_summary_row", None)' in predictions, (
        "a prediction row click must select the matching annotation summary row"
    )
    assert '_mirror_pred = getattr(state, "_select_prediction_rows", None)' in interface, (
        "an annotation row click must select the matching prediction row"
    )


@pytest.mark.unit
def test_a_multi_row_selection_is_not_mirrored_into_the_summary():
    """Select-all must keep every row selected.

    The summary mirrors one object. When the first selected object is
    annotated, it highlights that object and mirrors it straight back into
    this table, whose selector clears first — so a corner-button select-all
    collapsed to row 0 and its class colours were repainted away.
    """
    fn = _predictions_widget()
    inner = next(
        n for n in ast.walk(fn) if isinstance(n, ast.FunctionDef) and n.name == "_on_table_selection_changed_inner"
    )
    mirror_ifs = [
        n
        for n in ast.walk(inner)
        if isinstance(n, ast.If) and any(isinstance(x, ast.Name) and x.id == "_mirror" for x in ast.walk(n.test))
    ]
    assert mirror_ifs, "the row handler no longer mirrors into the annotation summary"
    for node in mirror_ifs:
        names = {x.id for x in ast.walk(node.test) if isinstance(x, ast.Name)}
        assert "is_single_selection" in names, (
            f"the summary mirror at line {node.lineno} also runs for a multi-row selection"
        )

    # The multi-row branch clears the summary instead, inside the paint guard
    # so the summary's own row handler does not run on that clear.
    guarded_clears = [
        call
        for node in mirror_ifs
        for stmt in node.orelse
        for w in ast.walk(stmt)
        if isinstance(w, ast.With)
        and any(getattr(getattr(i.context_expr, "func", None), "id", None) == "_painting_layers" for i in w.items)
        for call in ast.walk(w)
        if isinstance(call, ast.Call) and getattr(call.func, "attr", None) == "clearSelection"
    ]
    assert guarded_clears, "a multi-row selection must clear the stale summary selection under _painting_layers"


@pytest.mark.unit
def test_prediction_colours_reach_every_labels_layer():
    """The nuclei layer must take the predicted class too, like the summary.

    Both paint paths wrote the primary (cell) layer only, so "Color cells by
    prediction" and a row highlight left the nuclei mask at its own colours.
    """
    fn = _predictions_widget()
    nested = {n.name: n for n in ast.walk(fn) if isinstance(n, ast.FunctionDef)}

    def calls(node: ast.AST) -> set[str]:
        return {getattr(c.func, "id", "") for c in ast.walk(node) if isinstance(c, ast.Call)}

    painter = nested.get("_paint_labels_layers")
    assert painter is not None, "_paint_labels_layers is gone"
    loops = [n for n in ast.walk(painter) if isinstance(n, ast.For) and "_all_labels_layers" in calls(n.iter)]
    assert loops, "_paint_labels_layers must iterate every Labels layer"
    # A fresh DirectLabelColormap has use_selection=False and the layer's
    # colormap setter does not copy show_selected_label, so without this the
    # 3D isolation applied just before the paint is silently undone.
    assigned = {
        t.attr
        for n in ast.walk(painter)
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Attribute)
    }
    assert {"use_selection", "selection"} <= assigned, (
        "_paint_labels_layers must carry the layer's selection state onto the new colormap"
    )
    for name in ("apply_prediction_colors", "highlight_selected_predictions"):
        assert "_paint_labels_layers" in calls(nested[name]), f"{name} paints only the primary layer"
    assert "_all_labels_layers" in calls(nested["restore_original_colors"]), (
        "restore_original_colors must restore the nuclei layer's colormap too"
    )


@pytest.mark.unit
def test_the_mirror_clears_the_previous_selection():
    """Otherwise the two tables show different objects at once (461 and 471)."""
    import inspect

    from bfs2.visualization import annotation_widget

    src = inspect.getsource(annotation_widget.create_predictions_viewer_widget)
    body = src.split("def _select_prediction_rows")[1].split("state._select_prediction_rows")[0]
    assert "clearSelection()" in body, "_select_prediction_rows must clear before selecting"


@pytest.mark.unit
def test_a_mirrored_selection_does_not_re_run_the_row_handler():
    """Otherwise the two panels drive each other in a loop.

    _mirroring is deliberately NOT _painting_layers: the canvas sync's
    selectRow *should* still run the row handler (that is what paints a mask
    click), so reusing the paint guard here would kill mask-click painting.
    """
    import inspect

    from bfs2.visualization import annotation_widget

    src = inspect.getsource(annotation_widget.create_predictions_viewer_widget)
    assert "_mirroring = [False]" in src
    handler = src.split("def on_table_selection_changed():")[1]
    assert "if _mirroring[0]:" in handler.split("def ")[0], (
        "the row handler must return early while another panel is mirroring into this table"
    )
    selector = src.split("def _select_prediction_rows")[1].split("state._select_prediction_rows")[0]
    assert "_mirroring[0] = True" in selector and "_mirroring[0] = False" in selector
    assert "finally:" in selector, "the mirroring flag must be released even if selection raises"


@pytest.mark.unit
def test_the_cross_scene_path_also_mirrors_into_the_summary():
    """A cross-scene click returns as soon as the switch is queued.

    The mirroring at the end of the row handler is never reached on that path,
    so it has to happen in the scene-loaded callback as well or the summary
    stays on the previous scene's selection.
    """
    import inspect

    from bfs2.visualization import annotation_widget

    src = inspect.getsource(annotation_widget.create_predictions_viewer_widget)
    finish = src.split("def _finish(loaded_scene_id: str):")[1].split("vis_state.on_scene_loaded_callbacks.append")[0]
    assert "_select_summary_row" in finish, "cross-scene prediction clicks must mirror into the summary too"
    assert "target_scene" in finish
