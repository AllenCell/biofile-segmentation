"""Helpers behind the annotation-summary row click.

Clicking a row used to take 2-4 s: the Z-navigation step ran three separate
full-volume passes (``==``, ``.any()``, ``scipy.ndimage.center_of_mass``) over
a freshly ``.compute()``-ed Dask Z-stack, with no caching, on every click.

It also highlighted only the first Labels layer, so in a session with cell
segmentation *and* nuclei loaded as separate sources the nuclei stayed at full
brightness while the cell layer dimmed.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from bfs2.visualization.annotation_widget import ordered_labels_layers, z_center_of_label


@pytest.mark.unit
def test_z_center_of_label_matches_scipy_center_of_mass():
    """Test that the single-pass Z centre agrees with scipy's reference."""
    ndimage = pytest.importorskip("scipy.ndimage", reason="scipy not installed")

    rng = np.random.default_rng(0)
    volume = np.zeros((7, 12, 12), dtype=np.uint16)
    # An off-centre, irregular blob so a wrong weighting shows up.
    volume[1:4, 2:6, 3:9] = 7
    volume[5, 0:2, 0:2] = 7
    volume[rng.integers(0, 7), 11, 11] = 3  # a different label, must be ignored

    expected = ndimage.center_of_mass(volume == 7)[0]

    assert z_center_of_label(volume, 7) == pytest.approx(expected)


@pytest.mark.unit
def test_z_center_of_label_returns_none_when_label_absent():
    """Test that a missing label yields None rather than snapping Z to 0.

    Returning 0.0 would yank the viewer to the first slice whenever a row
    referenced an object not present at that timepoint.
    """
    volume = np.zeros((4, 5, 5), dtype=np.uint16)
    volume[2, 1, 1] = 9

    assert z_center_of_label(volume, 42) is None


@pytest.mark.unit
def test_z_center_of_label_single_voxel_is_its_own_slice():
    """Test the degenerate case: one voxel sits exactly on its own Z."""
    volume = np.zeros((5, 3, 3), dtype=np.uint16)
    volume[3, 1, 1] = 4

    assert z_center_of_label(volume, 4) == pytest.approx(3.0)


@pytest.mark.unit
def test_ordered_labels_layers_puts_primary_first():
    """Test that the primary layer leads, since its colormap is tracked apart."""
    a, b, c = object(), object(), object()

    assert ordered_labels_layers([a, b, c], primary=b) == [b, a, c]


@pytest.mark.unit
def test_ordered_labels_layers_keeps_all_layers():
    """Test that no layer is dropped — the nuclei layer must be included."""
    a, b = object(), object()

    result = ordered_labels_layers([a, b], primary=a)

    assert len(result) == 2
    assert set(map(id, result)) == {id(a), id(b)}


@pytest.mark.unit
def test_ordered_labels_layers_tolerates_primary_not_in_list():
    """Test that a stale primary ref (post scene switch) doesn't inject a ghost."""
    a, b = object(), object()
    stale = object()

    assert ordered_labels_layers([a, b], primary=stale) == [a, b]


@pytest.mark.unit
def test_ordered_labels_layers_handles_no_primary():
    """Test the no-primary case returns a copy in viewer order."""
    layers = [object(), object()]

    result = ordered_labels_layers(layers, primary=None)

    assert result == layers
    assert result is not layers, "must not alias the caller's list"


@pytest.mark.unit
def test_ordered_labels_layers_uses_identity_not_equality():
    """Test that equal-but-distinct layers aren't collapsed.

    Layer objects can define __eq__; deduplicating by equality would silently
    drop a real second layer from the highlight.
    """

    class _AlwaysEqual:
        def __eq__(self, other):
            return True

        __hash__ = None  # type: ignore[assignment]

    first, second = _AlwaysEqual(), _AlwaysEqual()

    result = ordered_labels_layers([first, second], primary=second)

    assert len(result) == 2
    assert result[0] is second
    assert result[1] is first


@pytest.mark.unit
def test_secondary_unselected_fill_is_opaque_enough_to_stay_visible():
    """Test that non-selected objects on C1 don't fade to invisible.

    The row-click highlight applies a per-label colormap to every Labels
    layer. C0 and C1 share object ids, so the selected object lights up on
    both — but every OTHER label falls through to the unlisted default, and at
    the primary layer's alpha 0.3 the whole nuclei layer read as gone.
    """
    from bfs2.visualization.annotation_widget import _UNSELECTED_RGBA, _UNSELECTED_RGBA_SECONDARY

    primary_alpha = _UNSELECTED_RGBA[3]
    secondary_alpha = _UNSELECTED_RGBA_SECONDARY[3]

    assert secondary_alpha > primary_alpha, "secondary fill must be more opaque than the primary's"
    assert secondary_alpha >= 0.5, "below ~0.5 alpha small nuclei stop being legible"
    assert len(_UNSELECTED_RGBA_SECONDARY) == 4, "RGBA expected"
    assert all(0.0 <= c <= 1.0 for c in _UNSELECTED_RGBA_SECONDARY), "napari wants 0-1 floats"


def _rows():
    return [
        {"object_id": 3, "timepoint": 1, "scene_id": "S1", "label": "metaphase"},
        {"object_id": 3, "timepoint": 1, "scene_id": "S2", "label": "anaphase"},
        {"object_id": 7, "timepoint": 4, "scene_id": "S2", "label": "interphase"},
    ]


@pytest.mark.unit
def test_find_summary_row_locates_the_clicked_object():
    """Test the lookup used to re-select a row after a scene switch."""
    from bfs2.visualization.annotation_widget import find_summary_row

    assert find_summary_row(_rows(), object_id=7, storage_timepoint=4, scene_id="S2") == 2


@pytest.mark.unit
def test_find_summary_row_does_not_cross_scenes():
    """Test that the same object id in another scene is not matched.

    Object ids repeat across scenes, so ignoring scene would re-select a row
    for a different biological cell after switching.
    """
    from bfs2.visualization.annotation_widget import find_summary_row

    assert find_summary_row(_rows(), object_id=3, storage_timepoint=1, scene_id="S1") == 0
    assert find_summary_row(_rows(), object_id=3, storage_timepoint=1, scene_id="S2") == 1


@pytest.mark.unit
def test_find_summary_row_returns_none_when_filtered_out():
    """Test the hidden-by-filter case reports None rather than a wrong row."""
    from bfs2.visualization.annotation_widget import find_summary_row

    assert find_summary_row(_rows(), object_id=99, storage_timepoint=1, scene_id="S1") is None
    assert find_summary_row([], object_id=3, storage_timepoint=1, scene_id="S1") is None
    assert find_summary_row(None, object_id=3, storage_timepoint=1, scene_id="S1") is None


@pytest.mark.unit
def test_find_summary_row_matches_the_timepoint():
    """Test that a different timepoint for the same object is not matched."""
    from bfs2.visualization.annotation_widget import find_summary_row

    assert find_summary_row(_rows(), object_id=7, storage_timepoint=9, scene_id="S2") is None


class _FakeManager:
    def __init__(self, annotations):
        self._annotations = annotations

    def get_all_annotations(self):
        return self._annotations


class _FakeState:
    def __init__(self, visible, all_annotations):
        if visible is not _MISSING:
            self._summary_visible_annotations = visible
        self.annotation_manager = _FakeManager(all_annotations)


_MISSING = object()


@pytest.mark.unit
def test_empty_visible_cache_is_an_answer_not_a_miss():
    """Test that a filter hiding every row does NOT fall back to the full list.

    Table row indices index the visible list. Substituting the full list
    resolves a row against something the table is not showing — which picks a
    different cell, and in the clear path deletes a different record.
    """
    from bfs2.visualization.annotation_widget import resolve_visible_annotations

    state = _FakeState(visible=[], all_annotations=[{"object_id": 1}, {"object_id": 2}])

    assert resolve_visible_annotations(state) == []


@pytest.mark.unit
def test_unpopulated_cache_falls_back_to_the_full_list():
    """Test that None (update_summary not yet run) still falls back."""
    from bfs2.visualization.annotation_widget import resolve_visible_annotations

    everything = [{"object_id": 1}, {"object_id": 2}]
    state = _FakeState(visible=None, all_annotations=everything)

    assert resolve_visible_annotations(state) == everything


@pytest.mark.unit
def test_missing_attribute_falls_back_to_the_full_list():
    """Test a state that never had the cache attribute at all."""
    from bfs2.visualization.annotation_widget import resolve_visible_annotations

    everything = [{"object_id": 7}]
    state = _FakeState(visible=_MISSING, all_annotations=everything)

    assert resolve_visible_annotations(state) == everything


@pytest.mark.unit
def test_populated_cache_is_returned_verbatim():
    """Test that a filtered subset is used as-is, not merged with the full list."""
    from bfs2.visualization.annotation_widget import resolve_visible_annotations

    subset = [{"object_id": 2}]
    state = _FakeState(visible=subset, all_annotations=[{"object_id": 1}, {"object_id": 2}])

    assert resolve_visible_annotations(state) is subset


@pytest.mark.unit
def test_no_manager_yields_an_empty_list():
    """Test the pre-manager state rather than raising during widget setup."""
    from bfs2.visualization.annotation_widget import resolve_visible_annotations

    class _Bare:
        pass

    assert resolve_visible_annotations(_Bare()) == []


# --------------------------------------------------------------------------
# Repopulate ordering: the table refresh must not eat the row selection.
#
# ``update_summary`` re-applies a cross-scene click's row AND replaces the
# table contents. Doing those in the wrong order silently broke the feature
# twice over: replacing the contents clears the selection, so selecting first
# left the row unhighlighted, and the replacement itself makes Qt emit
# ``itemSelectionChanged`` — which the canvas<->table handler cannot
# distinguish from a click, so it highlighted whatever row Qt was left on and
# drove Z to that unrelated cell.
#
# Both are statement-ordering properties of a closure that needs a live Qt
# table to call, so assert them against the source. That is weaker than a
# functional test but it runs on every CI job, including the ones with no Qt
# binding installed.
# --------------------------------------------------------------------------


def _summary_widget_source() -> str:
    import inspect

    from bfs2.visualization import annotation_widget

    return inspect.getsource(annotation_widget.create_annotation_summary_widget)


@pytest.mark.unit
def test_table_repopulate_happens_before_the_row_is_reselected():
    source = _summary_widget_source()
    repopulate = source.index("annotations_table.value = {")
    reselect = source.index("_reselect_fn(")
    assert repopulate < reselect, (
        "update_summary re-applies the row selection before replacing the table "
        "contents; the replacement clears the selection, so the clicked row comes "
        "back unhighlighted"
    )


@pytest.mark.unit
def test_table_repopulate_is_wrapped_in_the_sync_guard():
    source = _summary_widget_source()
    guard = source.index('_syncing = getattr(state, "_syncing", None)')
    repopulate = source.index("annotations_table.value = {")
    release = source.index("if _guarding:\n                _syncing[0] = False")
    assert guard < repopulate < release, (
        "the table repopulate must hold the canvas<->table sync guard, or the "
        "selection event Qt emits during it is processed as a user click"
    )


@pytest.mark.unit
def test_restoring_a_protected_row_does_not_renavigate_z():
    import inspect

    from bfs2.visualization import annotation_widget

    source = inspect.getsource(annotation_widget.create_full_annotation_interface)
    assert "def _select_summary_row(scene_id_val, object_id_val, storage_timepoint, navigate: bool = True)" in source
    assert "if navigate and _z_layer is not None" in source, (
        "the repopulate restore path passes navigate=False; Z navigation must be "
        "gated on it, or a table refresh would yank Z back after the user scrolled"
    )
    assert "_reselect_fn(*_protected, navigate=False)" in _summary_widget_source()


# --------------------------------------------------------------------------
# Cross-scene click protection.
#
# Loading a scene adds every Labels layer and each fires selected_label with
# its default of 1. On the secondary (nuclei) layer that label is unannotated,
# so the canvas->table handler read it as "user clicked an unannotated cell",
# cleared the table selection and ran its colormap recovery — deselecting the
# row and leaving the cell grey instead of its class color.
#
# The guard existed but read the wrong flag. Real event order:
#     C0 selected_label=168  -> row selected
#     C1 selected_label=1    -> the damaging clear
#     _select_summary_row    -> arms _protected_row (too late)
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_pending_cross_scene_click_protects_the_row():
    from bfs2.visualization.annotation_widget import _row_selection_is_protected

    state = SimpleNamespace(_pending_row_selection=("scene_b", 168, 1), _protected_row=None)
    assert _row_selection_is_protected(state), (
        "_pending_row_selection is the flag that is set when the secondary layer's "
        "default label arrives; checking only _protected_row leaves the window open"
    )


@pytest.mark.unit
def test_applied_row_stays_protected_after_pending_is_consumed():
    from bfs2.visualization.annotation_widget import _row_selection_is_protected

    state = SimpleNamespace(_pending_row_selection=None, _protected_row=("scene_b", 168, 1))
    assert _row_selection_is_protected(state)


@pytest.mark.unit
def test_an_idle_table_is_not_protected():
    from bfs2.visualization.annotation_widget import _row_selection_is_protected

    assert not _row_selection_is_protected(SimpleNamespace(_pending_row_selection=None, _protected_row=None))
    assert not _row_selection_is_protected(SimpleNamespace())


@pytest.mark.unit
def test_both_clear_selection_paths_consult_the_predicate():
    import inspect

    from bfs2.visualization import annotation_widget

    source = inspect.getsource(annotation_widget.create_full_annotation_interface)
    assert 'getattr(state, "_protected_row", None) is not None' not in source, (
        "a clearSelection guard still reads _protected_row directly; it is armed too "
        "late to stop the secondary layer's default-label clear"
    )
    # Scoped to the canvas->table handler, which is where the damaging clears
    # come from: loading a scene fires selected_label on every Labels layer and
    # a secondary layer reports its default 1. Scanning the WHOLE interface
    # instead also caught _select_summary_row, whose clear must NOT be gated
    # (see the test below) — same words, opposite requirement.
    import ast

    handler = None
    for node in ast.walk(ast.parse(inspect.getsource(annotation_widget))):
        if isinstance(node, ast.FunctionDef) and node.name == "sync_table_to_canvas_selection":
            handler = ast.get_source_segment(inspect.getsource(annotation_widget), node)
    assert handler is not None, "sync_table_to_canvas_selection not found"
    assert "clearSelection()" in handler, "the handler no longer clears; re-derive this check"
    for chunk in handler.split("native_table.clearSelection()")[:-1]:
        assert "_row_selection_is_protected(state)" in chunk[-600:], (
            "a clearSelection in the canvas->table handler is not guarded; the "
            "secondary layer's default label will wipe the cross-scene selection"
        )


@pytest.mark.unit
def test_protection_is_armed_when_the_switch_is_requested():
    import inspect

    from bfs2.visualization import annotation_widget

    source = inspect.getsource(annotation_widget.create_full_annotation_interface)
    # The timepoint is coerced to timepoint_int before these lines: int() on a
    # blank one used to raise inside the scene-loaded callback and abort the
    # rest of the chain. The ordering below is what this test is about.
    request = source.index("state._pending_row_selection = (target_scene, object_id_int, timepoint_int)")
    arm = source.index("state._protected_row = (target_scene, int(object_id_int), timepoint_int)")
    # The message, not the call: the print became multi-line when the
    # "settled, stopping retries" suffix was added.
    applied = source.index("[INFO] Applied row {visible_row}")
    assert request < arm < applied, (
        "the row protection must be armed at scene-switch request time, before any "
        "layer is added, not after _select_summary_row has applied the row"
    )


@pytest.mark.unit
def test_retry_chain_keeps_asserting_until_the_user_takes_over():
    import inspect

    from bfs2.visualization import annotation_widget

    source = inspect.getsource(annotation_widget.create_full_annotation_interface)
    assert "if not _row_selection_is_protected(state):\n                        return" in source, (
        "the retry chain must stop on the protection flag, not on "
        "_pending_row_selection — applying the row clears that, so the first "
        "attempt became the only one and a later dims reset undid the Z move"
    )


@pytest.mark.unit
def test_z_navigation_is_verified_by_reading_dims_back():
    import inspect

    from bfs2.visualization import annotation_widget

    source = inspect.getsource(annotation_widget.create_full_annotation_interface)
    assert "_got = int(viewer.dims.current_step[1])" in source
    assert "Z navigation did not stick" in source, (
        "a Z write that is silently reverted must be distinguishable in the log from never having navigated at all"
    )


# --------------------------------------------------------------------------
# Z navigation must not fire on data with no Z axis.
#
# `data[t] if ndim == 4 else data` passed a (T, Y, X) array through as if it
# were one Z volume, so the computed "Z centre" was really a timepoint index —
# and writing it to axis 1, which is Y for that layout, jumped the canvas to an
# unrelated spatial position after a row click.
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_four_d_data_navigates_axis_one():
    from bfs2.visualization.annotation_widget import labels_z_axis

    assert labels_z_axis(4) == 1, "(T, Z, Y, X) is the layout this app loads"


@pytest.mark.unit
@pytest.mark.parametrize("ndim", [0, 1, 2, 3, 5])
def test_anything_else_refuses_to_navigate(ndim):
    from bfs2.visualization.annotation_widget import labels_z_axis

    assert labels_z_axis(ndim) is None


@pytest.mark.unit
def test_three_d_is_refused_because_it_is_ambiguous():
    """(T, Y, X) and (Z, Y, X) are indistinguishable from shape alone.

    Guessing was worse than refusing: for (T, Y, X) the old code moved Y.
    """
    from bfs2.visualization.annotation_widget import labels_z_axis

    assert labels_z_axis(3) is None


@pytest.mark.unit
def test_both_z_navigation_call_sites_consult_the_guard():
    import inspect

    from bfs2.visualization import annotation_widget

    annotation_source = inspect.getsource(annotation_widget.create_full_annotation_interface)
    predictions_source = inspect.getsource(annotation_widget.create_predictions_viewer_widget)

    assert 'labels_z_axis(getattr(data, "ndim", 0)) is None' in annotation_source
    assert 'labels_z_axis(getattr(data, "ndim", 0)) is None' in predictions_source, (
        "the predictions viewer had the same `if ndim == 4 else data` fallthrough"
    )
    assert "vol = data[t_idx] if" not in annotation_source, "the unguarded fallthrough must be gone"


@pytest.mark.unit
def test_the_predictions_table_is_found_by_type_not_position():
    """`predictions_widget[6]` silently disconnects if a widget is inserted.

    The connect block only prints a warning, so a shifted index makes the
    View Predictions panel look normal and do nothing on row click —
    indistinguishable from a bug in the handler.
    """
    import inspect

    from bfs2.visualization import annotation_widget

    source = inspect.getsource(annotation_widget.create_full_annotation_interface)
    # The assignment, not the mention: the comment above the fix names the old form.
    assert "pred_table = predictions_widget[6]" not in source
    assert "isinstance(w, _Table)" in source
    assert "View Predictions row selection is DISCONNECTED" in source


@pytest.mark.unit
def test_a_missing_predictions_file_says_so_at_info():
    """Absence must be distinguishable from a broken panel.

    It previously showed only as `[DEBUG] predictions_df is None: True`
    hundreds of lines earlier, so a log with no predictions activity looked
    identical to a View Predictions panel that had stopped working.
    """
    import inspect

    from bfs2.visualization import annotation_widget

    source = inspect.getsource(annotation_widget.create_full_annotation_interface)
    assert "View Predictions panel NOT created" in source
    assert "--predictions_file" in source


# --------------------------------------------------------------------------
# The two tables must not fight.
#
# `highlight_selected_predictions` sets `layer.colormap` and then
# `layer.selected_label`. The second write fires `events.selected_label`,
# which the ANNOTATION panel is also connected to — so its handler cleared
# the annotation table's selection (the object is not annotated) and restored
# the original colormap over the prediction colours just painted. Both
# reported symptoms, one cause.
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_the_predictions_panel_guards_its_own_writes_not_the_whole_handler():
    """The guard moved from the handler to the writes.

    Holding it across the entire row handler also deafened the annotation
    panel to genuine mask clicks, so an object present in both tables could
    only ever highlight in one. The writes still need covering — a dims change
    fires events.current_step and the annotation panel recolours on it — so
    every layer AND dims write sits inside _painting_layers instead.
    """
    import inspect

    from bfs2.visualization import annotation_widget

    source = inspect.getsource(annotation_widget.create_predictions_viewer_widget)
    assert 'guard = getattr(state, "_syncing", None)' in source, "the annotation guard is still held during writes"
    assert "with _painting_layers():" in source
    assert "_annotation_handlers_stood_down" not in source, (
        "the blanket stand-down is back; guard the writes, not the handler"
    )
    assert "set_current_step" not in source.split("with _painting_layers():")[0], (
        "a dims write escaped the guard and will let the annotation panel repaint over prediction colours"
    )


@pytest.mark.unit
def test_the_predictions_panel_reuses_the_cached_z_lookup():
    """It re-scanned the whole volume per click — ~800 ms on a real mask."""
    import inspect

    from bfs2.visualization import annotation_widget

    interface = inspect.getsource(annotation_widget.create_full_annotation_interface)
    predictions = inspect.getsource(annotation_widget.create_predictions_viewer_widget)

    assert "state._nav_z_center = _nav_z_center" in interface
    assert 'getattr(state, "_nav_z_center", None)' in predictions
    # The full-volume scan survives only as the fallback. Compare against the
    # CALL, not the word — the comment above the fix also says center_of_mass.
    assert predictions.index('getattr(state, "_nav_z_center", None)') < predictions.index(
        "ndimage.center_of_mass(mask)"
    )


@pytest.mark.unit
def test_the_retry_chain_stops_once_the_row_and_z_are_settled():
    import inspect

    from bfs2.visualization import annotation_widget

    source = inspect.getsource(annotation_widget.create_full_annotation_interface)
    assert "state._row_selection_settled = settled" in source
    assert 'if getattr(state, "_row_selection_settled", False):' in source
    assert "state._row_selection_settled = False" in source, (
        "a new scene switch must clear it, or the next switch skips its first attempt"
    )
