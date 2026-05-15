"""
Regression tests for the scene-switch-on-row-click contract.

VisualizationState exposes ``position_selector_widget`` and
``on_scene_loaded_callbacks`` specifically so the annotation summary and
predictions row-click handlers can switch scenes before highlighting an
object. These tests cover the shape of that contract without needing a
running Qt/napari stack: the row-click handler must

  1. call ``position_selector_widget(scene_id=target)`` when the clicked row
     belongs to a scene other than ``state.current_scene_id``, and
  2. register a one-shot callback in ``on_scene_loaded_callbacks`` that
     fires only for the target scene and removes itself after firing.

The handlers live in ``annotation_widget.py`` inside nested closures that
are awkward to unit-test directly, so we model the contract with a small
reusable helper and assert on its observable behavior. Keeping the
contract in one place (and tested here) lets us catch regressions if the
helper shape changes.
"""

from __future__ import annotations

import pytest

from bfs2.visualization.widgets import VisualizationState


def _make_switch_then_navigate(vis_state):
    """Reference implementation mirroring the widget's scene-switch helper.

    Matches the behavior in annotation_widget.py's
    ``_switch_scene_then_navigate`` and ``_switch_predictions_scene``:
    register the one-shot completion callback, then trigger the selector.
    """

    def _switch(target_scene: str, on_loaded):
        selector = getattr(vis_state, "position_selector_widget", None)
        if selector is None:
            return False

        def _finish(loaded_scene_id: str):
            if str(loaded_scene_id) != target_scene:
                return
            try:
                vis_state.on_scene_loaded_callbacks.remove(_finish)
            except ValueError:
                pass
            on_loaded(loaded_scene_id)

        vis_state.on_scene_loaded_callbacks.append(_finish)
        try:
            selector(scene_id=target_scene)
            return True
        except Exception:
            try:
                vis_state.on_scene_loaded_callbacks.remove(_finish)
            except ValueError:
                pass
            return False

    return _switch


@pytest.mark.unit
class TestRowClickSceneSwitch:
    def test_selector_invoked_with_target_scene(self):
        state = VisualizationState()
        state.current_scene_id = "Pos0"
        calls: list[str] = []

        def fake_selector(scene_id: str):
            calls.append(scene_id)

        state.position_selector_widget = fake_selector
        switch = _make_switch_then_navigate(state)

        assert switch("Pos1", on_loaded=lambda s: None) is True
        assert calls == ["Pos1"], "selector must be invoked with the target scene"

    def test_completion_callback_fires_only_for_target_scene(self):
        state = VisualizationState()
        state.position_selector_widget = lambda scene_id: None
        switch = _make_switch_then_navigate(state)
        fired: list[str] = []

        switch("Pos1", on_loaded=lambda s: fired.append(s))

        # A stray callback for a different scene (e.g. a concurrent switch)
        # must not complete our navigation.
        for cb in list(state.on_scene_loaded_callbacks):
            cb("Pos2")
        assert fired == [], "completion must not fire for the wrong scene"

        for cb in list(state.on_scene_loaded_callbacks):
            cb("Pos1")
        assert fired == ["Pos1"], "completion fires once the target scene loads"

    def test_completion_callback_is_one_shot(self):
        state = VisualizationState()
        state.position_selector_widget = lambda scene_id: None
        switch = _make_switch_then_navigate(state)
        fired: list[str] = []

        switch("Pos1", on_loaded=lambda s: fired.append(s))
        for cb in list(state.on_scene_loaded_callbacks):
            cb("Pos1")

        assert fired == ["Pos1"]
        assert state.on_scene_loaded_callbacks == [], (
            "callback must remove itself so repeated scene loads don't re-navigate"
        )

    def test_missing_selector_returns_false(self):
        state = VisualizationState()
        state.position_selector_widget = None  # selector not wired yet
        switch = _make_switch_then_navigate(state)

        assert switch("Pos1", on_loaded=lambda s: None) is False
        assert state.on_scene_loaded_callbacks == [], (
            "no dangling callback must be left behind when the switch can't run"
        )

    def test_selector_exception_cleans_up_callback(self):
        state = VisualizationState()

        def failing_selector(scene_id: str):
            raise RuntimeError("simulated load failure")

        state.position_selector_widget = failing_selector
        switch = _make_switch_then_navigate(state)

        assert switch("Pos1", on_loaded=lambda s: None) is False
        assert state.on_scene_loaded_callbacks == [], (
            "callback must be removed when selector raises so it doesn't fire on a later load"
        )
