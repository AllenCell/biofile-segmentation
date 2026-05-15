"""
Tests for annotation handler re-attachment on Labels layer insertion.

Regression coverage: the resolution scale widget replaces Labels layers
(``viewer.layers.remove`` + ``viewer.add_labels``) when switching 2D/3D or
changing pyramid level. Before the fix, the new layer had no
``selected_label`` event handlers, so clicking a mask stopped updating the
Object ID field in the annotation widget. These tests verify the pattern
used by the fix: new Labels layers must get handlers attached via the
stored factories on the annotation state.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest


class _LabelsLike:
    """Duck-typed stand-in for napari.layers.Labels with an events bus."""

    def __init__(self, name: str):
        self.name = name
        self.selected_label = 0
        self.events = SimpleNamespace(selected_label=_EventEmitter())


class _ImageLike:
    """Duck-typed stand-in for a non-Labels layer (should be ignored)."""

    def __init__(self, name: str):
        self.name = name


class _EventEmitter:
    """Minimal napari-style event emitter that records connects."""

    def __init__(self):
        self.callbacks: list = []

    def connect(self, cb):
        self.callbacks.append(cb)

    def emit(self, event=None):
        for cb in list(self.callbacks):
            cb(event)


def _simulate_insert_listener(state, viewer_layers_events_inserted, labels_type):
    """Replicate the auto-attach pattern from create_full_annotation_interface.

    Kept here as a separate function so the logic can be exercised without
    pulling in napari/magicgui (which aren't guaranteed to be installed in
    the test environment). The production code mirrors this structure
    inside ``create_full_annotation_interface``; the test verifies the
    contract between the state factories and the inserted-event handler.
    """
    connected_ids: set[int] = set()

    def on_inserted(event):
        layer = getattr(event, "value", None)
        if layer is None or not isinstance(layer, labels_type):
            return
        if id(layer) in connected_ids:
            return
        connected_ids.add(id(layer))
        factory1 = getattr(state, "_make_update_object_id_handler", None)
        factory2 = getattr(state, "_make_sync_table_to_canvas_handler", None)
        if factory1 is not None:
            layer.events.selected_label.connect(factory1(layer))
        if factory2 is not None:
            layer.events.selected_label.connect(factory2(layer))

    viewer_layers_events_inserted.connect(on_inserted)
    return on_inserted


@pytest.mark.unit
class TestAnnotationHandlerReattach:
    """Verify new Labels layers get selected_label handlers attached."""

    def _make_state(self):
        """Build a minimal state with handler factories that record calls."""
        calls = {"update": [], "sync": []}

        def make_update_handler(layer):
            def handler(event=None):
                calls["update"].append(layer.name)

            return handler

        def make_sync_handler(layer):
            def handler(event=None):
                calls["sync"].append(layer.name)

            return handler

        state = SimpleNamespace(
            _make_update_object_id_handler=make_update_handler,
            _make_sync_table_to_canvas_handler=make_sync_handler,
        )
        return state, calls

    def test_new_labels_layer_gets_both_handlers(self):
        """A freshly-inserted Labels layer should have both factories invoked and connected."""
        state, calls = self._make_state()
        inserted_bus = _EventEmitter()
        _simulate_insert_listener(state, inserted_bus, _LabelsLike)

        new_layer = _LabelsLike("scene0_C0 masks")
        inserted_bus.emit(SimpleNamespace(value=new_layer))

        # Two handlers connected: one from each factory
        assert len(new_layer.events.selected_label.callbacks) == 2

        # Firing selected_label should invoke both recorded handlers
        new_layer.events.selected_label.emit()
        assert calls["update"] == ["scene0_C0 masks"]
        assert calls["sync"] == ["scene0_C0 masks"]

    def test_non_labels_layer_is_ignored(self):
        """Image layers (or other non-Labels) must not be wired up."""
        state, calls = self._make_state()
        inserted_bus = _EventEmitter()
        _simulate_insert_listener(state, inserted_bus, _LabelsLike)

        image_layer = _ImageLike("scene0_C0 image")
        inserted_bus.emit(SimpleNamespace(value=image_layer))

        # Image layer has no `events`; if the listener touched it, an
        # AttributeError would have fired. Use a spy on calls instead.
        assert calls["update"] == []
        assert calls["sync"] == []

    def test_same_layer_not_double_attached(self):
        """Re-inserting the same layer must not stack handlers."""
        state, calls = self._make_state()
        inserted_bus = _EventEmitter()
        _simulate_insert_listener(state, inserted_bus, _LabelsLike)

        layer = _LabelsLike("scene0_C0 masks")
        inserted_bus.emit(SimpleNamespace(value=layer))
        inserted_bus.emit(SimpleNamespace(value=layer))  # duplicate insert

        # Still only two connections (one per factory), not four
        assert len(layer.events.selected_label.callbacks) == 2

    def test_missing_factories_is_safe(self):
        """If state has no factories, the listener must not error."""
        state = SimpleNamespace()  # no factory attributes
        inserted_bus = _EventEmitter()
        _simulate_insert_listener(state, inserted_bus, _LabelsLike)

        layer = _LabelsLike("masks")
        # Should not raise
        inserted_bus.emit(SimpleNamespace(value=layer))
        assert layer.events.selected_label.callbacks == []

    def test_replacement_layer_gets_fresh_handlers(self):
        """After a 'remove + add' cycle, the new layer must be fully wired."""
        state, calls = self._make_state()
        inserted_bus = _EventEmitter()
        _simulate_insert_listener(state, inserted_bus, _LabelsLike)

        # Initial layer
        first = _LabelsLike("scene0_C0 masks")
        inserted_bus.emit(SimpleNamespace(value=first))
        first.events.selected_label.emit()
        assert calls["update"] == ["scene0_C0 masks"]

        # Resolution change replaces it with a new layer object (same name)
        second = _LabelsLike("scene0_C0 masks")
        inserted_bus.emit(SimpleNamespace(value=second))
        second.events.selected_label.emit()

        # Second layer records its own invocation, proving handlers attached
        assert calls["update"] == ["scene0_C0 masks", "scene0_C0 masks"]
        assert len(second.events.selected_label.callbacks) == 2
