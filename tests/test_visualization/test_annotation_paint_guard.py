"""The annotation panel must not read its own layer writes back as clicks.

Assigning ``layer.colormap`` re-emits ``events.selected_label`` in napari, so
an unguarded repaint reaches every panel's canvas handler, each selects a row,
each row handler repaints — and the app hangs. Only a live canvas reproduces
the full loop, so these pin the two halves that are checkable headlessly: the
guard's own semantics, and the invariant that every write sits inside it.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from bfs2.visualization.annotation_widget import make_paint_guard

WIDGET_SOURCE = Path(inspect.getfile(make_paint_guard)).read_text(encoding="utf-8")

# Every one of these re-emits selected_label (colormap included — that is the
# trap) and so must never be assigned outside the guard.
LAYER_WRITE_ATTRS = {"colormap", "color", "selected_label", "show_selected_label"}


class _State:
    pass


@pytest.mark.unit
def test_paint_guard_holds_the_local_flag_when_no_predictions_panel_exists():
    syncing = [False]
    guard = make_paint_guard(_State(), syncing)

    with guard():
        assert syncing[0] is True
    assert syncing[0] is False


@pytest.mark.unit
def test_paint_guard_prefers_the_predictions_panel_guard():
    """The predictions panel's canvas handler does not read our flag.

    Holding only ``syncing`` is what let an annotation repaint escape into the
    predictions panel and come back as a click.
    """
    from contextlib import contextmanager

    pred_flag = [False]
    syncing = [False]
    state = _State()

    @contextmanager
    def _both():
        pred_flag[0] = True
        syncing[0] = True
        try:
            yield
        finally:
            pred_flag[0] = False
            syncing[0] = False

    state._painting_layers = _both
    guard = make_paint_guard(state, syncing)

    with guard():
        assert pred_flag[0] is True
        assert syncing[0] is True
    assert pred_flag[0] is False
    assert syncing[0] is False


@pytest.mark.unit
def test_paint_guard_is_reentrant_and_does_not_release_an_outer_hold():
    """A guarded write nested inside a guarded handler must not open the gate."""
    syncing = [False]
    guard = make_paint_guard(_State(), syncing)

    with guard():
        with guard():
            assert syncing[0] is True
        assert syncing[0] is True, "the inner exit released the outer hold"
    assert syncing[0] is False


@pytest.mark.unit
def test_paint_guard_releases_when_the_write_raises():
    syncing = [False]
    guard = make_paint_guard(_State(), syncing)

    with pytest.raises(RuntimeError):
        with guard():
            raise RuntimeError("colormap assignment failed")
    assert syncing[0] is False, "a failed write left every canvas handler muted"


def _function_node(name: str) -> ast.FunctionDef:
    tree = ast.parse(WIDGET_SOURCE)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in annotation_widget.py")


def _unguarded_layer_writes(func: ast.FunctionDef) -> list[str]:
    """Attribute writes to a layer that are not lexically inside the guard."""
    guarded: set[int] = set()
    for node in ast.walk(func):
        if not isinstance(node, ast.With):
            continue
        holds_guard = any(
            isinstance(item.context_expr, ast.Call)
            and getattr(item.context_expr.func, "id", None) == "_painting_labels_layers"
            for item in node.items
        )
        if holds_guard:
            for inner in ast.walk(node):
                guarded.add(id(inner))

    offenders = []
    for node in ast.walk(func):
        if not isinstance(node, ast.Assign) or id(node) in guarded:
            continue
        for target in node.targets:
            if isinstance(target, ast.Attribute) and target.attr in LAYER_WRITE_ATTRS:
                offenders.append(f"line {node.lineno}: .{target.attr}")
    return offenders


@pytest.mark.unit
def test_highlight_selected_objects_writes_layers_only_under_the_guard():
    """The proven loop: this function's writes drove the watchdog hang."""
    offenders = _unguarded_layer_writes(_function_node("highlight_selected_objects"))
    assert offenders == [], f"unguarded layer writes re-enter the canvas handlers: {offenders}"


@pytest.mark.unit
@pytest.mark.parametrize(
    "func_name",
    [
        "apply_annotation_colors",
        "restore_annotation_colors",
        "_restore_secondary_label_colormaps",
        "_mark_clicked_mask",
    ],
)
def test_annotation_repainters_write_layers_only_under_the_guard(func_name):
    """Same leak, one click away: these repaint from the same handlers."""
    offenders = _unguarded_layer_writes(_function_node(func_name))
    assert offenders == [], f"{func_name} has unguarded layer writes: {offenders}"


def _select_summary_row_source() -> str:
    """The nested _select_summary_row closure, extracted by AST."""
    tree = ast.parse(WIDGET_SOURCE)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_select_summary_row":
            return ast.get_source_segment(WIDGET_SOURCE, node) or ""
    raise AssertionError("_select_summary_row not found")


@pytest.mark.unit
def test_a_missing_summary_row_clears_without_consulting_the_protection_guard():
    """The stale-selection clear must not be gated on _row_selection_is_protected.

    That guard is armed at the end of every successful call and released only
    by a click in the annotation table, so honouring it here suppressed every
    clear after the first mirrored selection — the previous row stayed
    highlighted, which is what "the tables do not sync" looked like.
    """
    source = _select_summary_row_source()
    miss_branch = source.split("if matched_row is None:", 1)
    assert len(miss_branch) == 2, "the miss branch moved; re-derive this check"
    # Up to the return that ends the branch.
    branch = miss_branch[1].split("return False", 1)[0]

    # Comments in this branch discuss the guard by name, so strip them: the
    # question is whether the CODE calls it.
    code = "\n".join(line.split("#", 1)[0] for line in branch.splitlines())
    assert "clearSelection()" in code, "a miss must clear the stale selection"
    assert "_row_selection_is_protected(" not in code, (
        "the clear is gated again; a stale guard will suppress it for the rest of the session"
    )


@pytest.mark.unit
def test_the_miss_branch_reports_only_after_it_has_acted():
    """A message printed before an early return claimed a clear that never ran."""
    branch = _select_summary_row_source().split("if matched_row is None:", 1)[1].split("return False", 1)[0]
    code = "\n".join(line.split("#", 1)[0] for line in branch.splitlines())
    assert code.index("clearSelection()") < code.index("has no annotation summary row"), (
        "the log runs before the clear, so it can describe something that did not happen"
    )


class _FakeLayer:
    """Minimal stand-in: napari Labels only needs selected_label here."""

    def __init__(self, name, selected_label=1, raises=False):
        self.name = name
        self.selected_label = selected_label
        self._raises = raises

    def __setattr__(self, key, value):
        if key == "selected_label" and getattr(self, "_raises", False):
            raise RuntimeError("layer rejected the write")
        object.__setattr__(self, key, value)


@pytest.mark.unit
def test_every_labels_layer_follows_the_selection():
    """The 3D bug: in 3D each layer draws ONLY its own selected_label.

    A nuclei layer left at its default 1 renders cell 1's nucleus beside the
    selected cell — a nucleus apparently outside its cell. Invisible in 2D,
    where every mask renders and colour marks the selection.
    """
    from bfs2.visualization.annotation_widget import apply_selected_label

    cells = _FakeLayer("C0 masks", selected_label=114)
    nuclei = _FakeLayer("C1 masks", selected_label=1)

    assert apply_selected_label([cells, nuclei], 114) == 2
    assert nuclei.selected_label == 114, "the nuclei layer still points at another cell"


@pytest.mark.unit
def test_a_layer_that_rejects_the_write_does_not_stop_the_others():
    from bfs2.visualization.annotation_widget import apply_selected_label

    bad = _FakeLayer("broken", raises=True)
    good = _FakeLayer("C1 masks", selected_label=1)

    assert apply_selected_label([bad, good], 7) == 1
    assert good.selected_label == 7


@pytest.mark.unit
def test_the_selected_label_write_sits_inside_the_paint_guard():
    """It re-emits events.selected_label on a layer nobody clicked.

    That is precisely why this used to be primary-only; the guard is what
    makes applying it everywhere safe, so the two must not drift apart.
    """
    offenders = []
    for name in ("highlight_selected_objects", "highlight_selected_predictions"):
        func = _function_node(name)
        guarded: set[int] = set()
        for node in ast.walk(func):
            if isinstance(node, ast.With) and any(
                isinstance(i.context_expr, ast.Call)
                and getattr(i.context_expr.func, "id", "") in {"_painting_labels_layers", "_painting_layers"}
                for i in node.items
            ):
                for inner in ast.walk(node):
                    guarded.add(id(inner))
        for node in ast.walk(func):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", "") == "apply_selected_label"
                and id(node) not in guarded
            ):
                offenders.append(f"{name}:{node.lineno}")
    assert offenders == [], f"apply_selected_label called outside the paint guard: {offenders}"


@pytest.mark.unit
@pytest.mark.parametrize(("ndisplay", "isolate"), [(2, False), (3, True)])
def test_isolation_follows_the_display_mode(ndisplay, isolate):
    """3D must isolate; 2D must not — the two are opposite requirements.

    napari does not draw the selected label last, so in 3D anything in front
    occludes it whatever the opacity. In 2D isolating hid every other mask and
    made picking the next cell impossible (a previously reported bug).
    """
    from bfs2.visualization.annotation_widget import show_selected_only_in_3d

    assert show_selected_only_in_3d(ndisplay) is isolate


@pytest.mark.unit
def test_show_selected_is_applied_to_both_layers():
    """Isolating the cell but not its nucleus leaves the other's full field up."""
    from bfs2.visualization.annotation_widget import apply_show_selected

    cells = _FakeLayer("C0 masks")
    nuclei = _FakeLayer("C1 masks")
    cells.show_selected_label = False
    nuclei.show_selected_label = False

    assert apply_show_selected([cells, nuclei], True) == 2
    assert cells.show_selected_label is True
    assert nuclei.show_selected_label is True

    assert apply_show_selected([cells, nuclei], False) == 2
    assert nuclei.show_selected_label is False


@pytest.mark.unit
def test_a_layer_without_show_selected_is_skipped_not_fatal():
    from bfs2.visualization.annotation_widget import apply_show_selected

    class _Bare:
        name = "image layer"

    good = _FakeLayer("C0 masks")
    good.show_selected_label = False

    assert apply_show_selected([_Bare(), good], True) == 1
    assert good.show_selected_label is True


@pytest.mark.unit
def test_switching_display_mode_reapplies_the_highlight():
    """Ctrl+Y does not re-run the click, so the mode handler must re-apply.

    Without it a row selected in 2D stays buried after flipping to 3D, and one
    selected in 3D stays isolated — hiding every other mask — on the way back.
    """
    source = WIDGET_SOURCE
    assert "viewer.dims.events.ndisplay.connect(_on_ndisplay_changed)" in source, "nothing reacts to the 2D/3D toggle"
    handler = _function_node("_on_ndisplay_changed")
    body = ast.get_source_segment(source, handler) or ""
    assert "apply_show_selected(" in body
    assert "apply_selected_label(" in body, (
        "a layer added since the click sits at its default label; in 3D that draws another cell"
    )


@pytest.mark.unit
def test_the_remembered_highlight_is_dropped_when_the_selection_is_cleared():
    """Otherwise the next Ctrl+Y isolates an object the user deselected.

    Isolation hides every other mask, so reviving a stale id blanks the canvas
    around one cell that is no longer selected.
    """
    source = WIDGET_SOURCE
    forget = _function_node("_forget_highlight")
    body = ast.get_source_segment(source, forget) or ""
    assert "_last_highlighted_ids" in body and "_last_highlighted_scene" in body

    # Every path that undoes the highlight must call it.
    for name in ("clear_selection", "restore_annotation_colors"):
        undo = ast.get_source_segment(source, _function_node(name)) or ""
        assert "_forget_highlight" in undo, f"{name} leaves a stale highlight behind"


@pytest.mark.unit
def test_a_scene_switch_invalidates_the_remembered_highlight():
    """Object ids repeat across scenes: the same id elsewhere is another cell."""
    body = ast.get_source_segment(WIDGET_SOURCE, _function_node("_on_ndisplay_changed")) or ""
    assert "_last_highlighted_scene" in body, (
        "the mode handler re-asserts a remembered id without checking the scene it came from"
    )


@pytest.mark.unit
def test_the_canvas_handler_forgets_the_highlight_before_it_clears():
    """Clicking background or an unannotated mask deselects — remember nothing.

    Both branches clear the table; leaving the memo behind means the next
    Ctrl+Y re-isolates a cell the user clicked away from.
    """
    handler = None
    for node in ast.walk(ast.parse(WIDGET_SOURCE)):
        if isinstance(node, ast.FunctionDef) and node.name == "sync_table_to_canvas_selection":
            handler = ast.get_source_segment(WIDGET_SOURCE, node) or ""
    assert handler is not None
    chunks = handler.split("native_table.clearSelection()")[:-1]
    assert len(chunks) == 2, "the clear paths changed; re-derive this check"
    for chunk in chunks:
        assert "_forget_highlight()" in chunk[-400:], "a clear path leaves a stale remembered highlight"


@pytest.mark.unit
@pytest.mark.parametrize("func_name", ["apply_prediction_colors", "apply_annotation_colors"])
def test_colour_all_modes_un_isolate_every_layer(func_name):
    """Colour-by-class renders the whole field, so isolation must come off.

    Resetting only the primary left the nuclei layer isolated after a 3D row
    click, so the colour-all view showed a single nucleus.
    """
    body = ast.get_source_segment(WIDGET_SOURCE, _function_node(func_name)) or ""
    assert "apply_show_selected(" in body, f"{func_name} still resets isolation on one layer only"
    assert "False" in body.split("apply_show_selected(")[1][:80]
