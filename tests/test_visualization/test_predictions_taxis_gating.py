"""
Tests for predictions viewer T-axis gating on dims.current_step events.

Regression coverage: when the user is reviewing classification predictions
and moves the Z slider to look at different Z planes, the previous
implementation re-ran ``apply_prediction_colors`` on every dims change
(T, Z, Y, X). Setting a new ``DirectLabelColormap`` on the Labels layer
can re-emit ``selected_label``, which kicks the annotation summary's
sync handler and snaps the table selection back to the first matching
annotation row — pulling the user out of their Z review.

The fix caches the last T index and only re-applies prediction colors
when T actually changes. These tests exercise that gating pattern.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest


class _Dims:
    """Minimal napari.Dims stand-in carrying only current_step + ndim."""

    def __init__(self, current_step: tuple[int, ...]):
        self.current_step = current_step
        self.ndim = len(current_step)


def _make_gated_callback(viewer, checkbox, apply_fn):
    """Rebuild the gated callback pattern from create_predictions_viewer_widget.

    Kept here as a standalone helper so the gating logic can be tested
    without pulling in napari/magicgui. The production code inlines this
    same pattern (see annotation_widget.create_predictions_viewer_widget).
    """
    try:
        last_t = [int(viewer.dims.current_step[0]) if viewer.dims.ndim >= 1 else None]
    except Exception:
        last_t = [None]

    def on_timepoint_changed(event=None):
        try:
            current_t = int(viewer.dims.current_step[0]) if viewer.dims.ndim >= 1 else None
        except Exception:
            return
        if current_t == last_t[0]:
            return
        last_t[0] = current_t
        if checkbox.value:
            apply_fn()

    return on_timepoint_changed, last_t


@pytest.mark.unit
class TestPredictionsTAxisGating:
    """Verify apply_prediction_colors only fires on T-axis changes."""

    def _make_fixture(self, current_step=(0, 0, 0, 0), checkbox_value=True):
        calls = {"apply": 0}

        def apply_fn():
            calls["apply"] += 1

        viewer = SimpleNamespace(dims=_Dims(current_step))
        checkbox = SimpleNamespace(value=checkbox_value)
        cb, last_t = _make_gated_callback(viewer, checkbox, apply_fn)
        return cb, viewer, checkbox, calls, last_t

    def test_t_change_triggers_apply(self):
        """Moving the T slider must re-apply prediction colors."""
        cb, viewer, _checkbox, calls, _last_t = self._make_fixture(current_step=(0, 5, 10, 10))

        viewer.dims.current_step = (1, 5, 10, 10)  # T changed 0 -> 1
        cb()

        assert calls["apply"] == 1

    def test_z_change_does_not_trigger_apply(self):
        """Moving the Z slider must NOT re-apply prediction colors."""
        cb, viewer, _checkbox, calls, _last_t = self._make_fixture(current_step=(0, 5, 10, 10))

        viewer.dims.current_step = (0, 8, 10, 10)  # Z changed 5 -> 8, T unchanged
        cb()

        assert calls["apply"] == 0

    def test_y_x_changes_do_not_trigger_apply(self):
        """Y/X changes (pan/zoom in 2D) must NOT re-apply prediction colors."""
        cb, viewer, _checkbox, calls, _last_t = self._make_fixture(current_step=(0, 5, 10, 10))

        viewer.dims.current_step = (0, 5, 20, 30)  # Y and X changed, T unchanged
        cb()

        assert calls["apply"] == 0

    def test_same_t_noop(self):
        """Firing the event without any change (redundant emit) must be a no-op."""
        cb, viewer, _checkbox, calls, _last_t = self._make_fixture(current_step=(3, 5, 10, 10))

        cb()  # nothing changed
        cb()

        assert calls["apply"] == 0

    def test_multiple_t_changes_each_trigger_apply(self):
        """Each distinct T change should trigger one apply."""
        cb, viewer, _checkbox, calls, _last_t = self._make_fixture(current_step=(0, 5, 10, 10))

        for new_t in [1, 2, 5, 10]:
            viewer.dims.current_step = (new_t, 5, 10, 10)
            cb()

        assert calls["apply"] == 4

    def test_checkbox_disabled_blocks_apply_even_on_t_change(self):
        """When the 'color by prediction' checkbox is off, apply must not fire."""
        cb, viewer, _checkbox, calls, _last_t = self._make_fixture(current_step=(0, 5, 10, 10), checkbox_value=False)

        viewer.dims.current_step = (5, 5, 10, 10)  # T changed
        cb()

        assert calls["apply"] == 0

    def test_last_t_updates_even_when_checkbox_off(self):
        """last_t must advance on T change even if the apply call is skipped,
        so that re-enabling the checkbox doesn't misfire on a stale Z change."""
        cb, viewer, checkbox, calls, last_t = self._make_fixture(current_step=(0, 5, 10, 10), checkbox_value=False)

        viewer.dims.current_step = (7, 5, 10, 10)  # T changed, checkbox off
        cb()
        assert calls["apply"] == 0
        assert last_t[0] == 7

        # Now user turns checkbox on and moves Z (T still 7): must be no-op
        checkbox.value = True
        viewer.dims.current_step = (7, 9, 10, 10)  # Z only
        cb()

        assert calls["apply"] == 0
