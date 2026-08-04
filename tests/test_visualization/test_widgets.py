"""
Tests for MagicGUI widgets.

Validates widget creation and state management logic.
"""

import numpy as np
import pytest

# Skip all tests in this module if magicgui is not available
magicgui = pytest.importorskip("magicgui", reason="magicgui not installed")

from bfs2.visualization.widgets import (
    VisualizationState,
    _set_lineage_dock_visible,
    select_track_at_timepoint,
    update_track_filter_choices,
)


class _FakeLabelsLayer:
    """Minimal napari-Labels stand-in recording selected_label writes."""

    def __init__(self, name, selected_label=0):
        self.name = name
        self._sel = selected_label
        self.sel_writes = []
        self.show_selected_label = False

    @property
    def selected_label(self):
        return self._sel

    @selected_label.setter
    def selected_label(self, v):
        self._sel = v
        self.sel_writes.append(v)


class _FakeViewer:
    def __init__(self, layers):
        self.layers = layers


class _FakeField:
    def __init__(self, value=""):
        self._v = value
        self.writes = []

    @property
    def value(self):
        return self._v

    @value.setter
    def value(self, v):
        self._v = v
        self.writes.append(v)


class _FakeTFW:
    def __init__(self, value=""):
        self.track_id = _FakeField(value)


def _state_with_tracked_layer(tracked, *, available=(5,), other=None, tfw_value=""):
    state = VisualizationState()
    state.available_track_ids = list(available)
    layers = [other, tracked] if other is not None else [tracked]
    state.viewer = _FakeViewer(layers)
    state.track_filter_widget = _FakeTFW(tfw_value)
    return state


@pytest.mark.unit
class TestSelectTrackAtTimepoint:
    """The single shared 'select a track' routine (pure with fakes, no Qt)."""

    def test_equal_value_forces_toggle(self):
        # selected_label already == tid -> bounce through 0 so the event re-fires.
        layer = _FakeLabelsLayer("pos tracked", selected_label=5)
        state = _state_with_tracked_layer(layer, available=(5,))
        assert select_track_at_timepoint(state, 5) is True
        assert layer.sel_writes == [0, 5]
        assert layer.show_selected_label is True
        assert state.current_selected_track_id == 5

    def test_distinct_value_single_assign(self):
        layer = _FakeLabelsLayer("pos tracked", selected_label=2)
        state = _state_with_tracked_layer(layer, available=(2, 5))
        assert select_track_at_timepoint(state, 5) is True
        assert layer.sel_writes == [5]

    def test_unknown_id_returns_false_without_touching_layer(self):
        layer = _FakeLabelsLayer("pos tracked", selected_label=2)
        state = _state_with_tracked_layer(layer, available=(2,))
        assert select_track_at_timepoint(state, 99) is False
        assert layer.sel_writes == []

    def test_picks_tracked_layer_not_masks(self):
        masks = _FakeLabelsLayer("pos C0 masks", selected_label=0)
        tracked = _FakeLabelsLayer("pos tracked", selected_label=0)
        state = _state_with_tracked_layer(tracked, available=(5,), other=masks)
        assert select_track_at_timepoint(state, 5) is True
        assert tracked.sel_writes == [5]
        assert masks.sel_writes == []  # the segmentation layer is never touched

    def test_compare_before_write_skips_equal_filter_field(self):
        # tfw field already shows the tid -> NOT rewritten (avoids re-entrant auto_call).
        layer = _FakeLabelsLayer("pos tracked", selected_label=2)
        state = _state_with_tracked_layer(layer, available=(5,), tfw_value="5")
        select_track_at_timepoint(state, 5)
        assert state.track_filter_widget.track_id.writes == []

    def test_writes_filter_field_when_different(self):
        layer = _FakeLabelsLayer("pos tracked", selected_label=2)
        state = _state_with_tracked_layer(layer, available=(5,), tfw_value="2")
        select_track_at_timepoint(state, 5)
        assert state.track_filter_widget.track_id.writes == ["5"]

    def test_no_tracked_layer_returns_false(self):
        masks = _FakeLabelsLayer("pos C0 masks", selected_label=0)
        state = VisualizationState()
        state.available_track_ids = [5]
        state.viewer = _FakeViewer([masks])
        assert select_track_at_timepoint(state, 5) is False


@pytest.mark.unit
class TestVisualizationState:
    """Test VisualizationState class."""

    def test_initialization(self):
        """Test state initialization with defaults."""
        state = VisualizationState()

        assert state.viewer is None
        assert state.raw_dir == ""
        assert state.mask_dir == ""
        assert state.available_positions == []
        assert state.current_track_data is None
        assert state.current_tracks_layer is None
        assert state.available_track_ids == []
        assert state.track_filter_widget is None
        assert state.voxel_size == (0.50, 0.16, 0.16)

    def test_initialization_lineage_dock_is_none(self):
        """The lineage-tree dock handle starts unset (created at scene load)."""
        assert VisualizationState().lineage_tree_dock is None


class _FakeDock:
    """Minimal stand-in for a napari QtViewerDockWidget with a setVisible spy."""

    def __init__(self, raises: bool = False):
        self.visible = None
        self.calls = []
        self._raises = raises

    def setVisible(self, value):
        if self._raises:
            raise RuntimeError("Qt boom")
        self.visible = value
        self.calls.append(value)


@pytest.mark.unit
class TestSetLineageDockVisible:
    """The Show-Lineage-Tree dock visibility toggle (pure, no Qt needed)."""

    def test_show(self):
        state = VisualizationState()
        state.lineage_tree_dock = _FakeDock()
        assert _set_lineage_dock_visible(state, True) is True
        assert state.lineage_tree_dock.visible is True

    def test_hide(self):
        state = VisualizationState()
        state.lineage_tree_dock = _FakeDock()
        assert _set_lineage_dock_visible(state, False) is True
        assert state.lineage_tree_dock.visible is False

    def test_no_dock_is_noop(self):
        # No dock handle (e.g. before scene load) -> returns False, never raises.
        assert _set_lineage_dock_visible(VisualizationState(), True) is False

    def test_swallows_qt_exception(self):
        state = VisualizationState()
        state.lineage_tree_dock = _FakeDock(raises=True)
        assert _set_lineage_dock_visible(state, False) is False

    def test_initialization_custom_voxel_size(self):
        """Test state initialization with custom voxel size."""
        state = VisualizationState(voxel_size=(1.0, 0.2, 0.2))

        assert state.voxel_size == (1.0, 0.2, 0.2)

    def test_state_modification(self):
        """Test that state can be modified."""
        state = VisualizationState()

        state.raw_dir = "/path/to/raw"
        state.mask_dir = "/path/to/masks"
        state.available_positions = ["pos1", "pos2"]

        assert state.raw_dir == "/path/to/raw"
        assert state.mask_dir == "/path/to/masks"
        assert len(state.available_positions) == 2


import os
import sys

# Skip widget creation tests when no Qt backend is usable. The previous
# heuristic (``DISPLAY == ""``) missed WSL2 and other setups where DISPLAY
# is set but Qt bindings aren't installed, causing magicgui to raise
# ``QtBindingsNotFoundError``. Probe qtpy directly instead.
try:
    from qtpy import QtCore  # noqa: F401

    _QT_AVAILABLE = True
except Exception:
    _QT_AVAILABLE = False

_SKIP_WIDGET_TESTS = (
    not _QT_AVAILABLE
    or os.environ.get("CI", "false").lower() == "true"
    or (os.environ.get("DISPLAY", "") == "" and sys.platform == "linux")
)


@pytest.mark.unit
@pytest.mark.skipif(_SKIP_WIDGET_TESTS, reason="Widget tests require display/Qt backend")
class TestWidgetCreation:
    """Test widget creation functions."""

    def test_create_position_selector_widget(self):
        """Test position selector widget creation."""
        from bfs2.visualization.widgets import create_position_selector_widget

        state = VisualizationState()
        positions = ["pos1", "pos2", "pos3"]

        widget = create_position_selector_widget(state, positions)

        assert widget is not None
        assert hasattr(widget, "scene_id")
        assert callable(widget)

    def test_create_track_filter_widget(self):
        """Test track filter widget creation."""
        from bfs2.visualization.widgets import create_track_filter_widget

        state = VisualizationState()
        widget = create_track_filter_widget(state)

        assert widget is not None
        assert hasattr(widget, "show_selected")
        assert hasattr(widget, "track_id")
        assert callable(widget)

    def test_scene_load_clears_previous_tracking_json_path(self):
        """A scene switch must not leave the previous scene's tracking JSON path.

        It is only assigned on the zarr branch, and the load bails out early when
        the scene has no data -- so without an explicit reset the lineage tree's
        volume shading (which prefers this path) would shade the new scene with
        the previous scene's volumes.
        """
        from bfs2.visualization.widgets import create_position_selector_widget

        class _FakeDims:
            ndisplay = 2

        class _FakeViewer:
            def __init__(self):
                self.dims = _FakeDims()
                self.layers = []

        state = VisualizationState()
        state.viewer = _FakeViewer()
        state.current_tracking_json_path = "/stale/scene_A/tracking_data.json"

        widget = create_position_selector_widget(state, ["pos1"])
        widget(scene_id="pos1")  # no data on disk -> bails out after the reset

        assert state.current_tracking_json_path is None


@pytest.mark.unit
class TestTrackFilterUpdate:
    """Test track filter choice updates."""

    def test_update_track_filter_choices_with_tracks(self):
        """Test updating choices when tracks are available."""
        state = VisualizationState()
        state.available_track_ids = [1, 2, 3, 5, 8]

        # Create mock widget
        class MockChoices:
            def __init__(self):
                self._value = None
                self.enabled = False

            @property
            def value(self):
                return self._value

            @value.setter
            def value(self, val):
                self._value = val

        class MockWidget:
            def __init__(self):
                self.track_id = MockChoices()
                self.show_selected = MockChoices()
                self.show_lineage = MockChoices()

        state.track_filter_widget = MockWidget()

        # Update choices
        update_track_filter_choices(state)

        # Verify widget was updated - track_id value is cleared (empty string)
        # and widgets are enabled
        assert state.track_filter_widget.track_id.value == ""
        assert state.track_filter_widget.track_id.enabled is True
        assert state.track_filter_widget.show_selected.value is False
        assert state.track_filter_widget.show_selected.enabled is True

    def test_update_track_filter_choices_no_tracks(self):
        """Test updating choices when no tracks are available."""
        state = VisualizationState()
        state.available_track_ids = []

        # Create mock widget
        class MockChoices:
            def __init__(self):
                self._value = None
                self.enabled = True

            @property
            def value(self):
                return self._value

            @value.setter
            def value(self, val):
                self._value = val

        class MockWidget:
            def __init__(self):
                self.track_id = MockChoices()
                self.show_selected = MockChoices()
                self.show_lineage = MockChoices()

        state.track_filter_widget = MockWidget()

        # Update choices
        update_track_filter_choices(state)

        # Verify widget was disabled
        assert state.track_filter_widget.track_id.value == ""
        assert state.track_filter_widget.track_id.enabled is False
        assert state.track_filter_widget.show_selected.value is False
        assert state.track_filter_widget.show_selected.enabled is False

    def test_update_track_filter_choices_no_widget(self):
        """Test updating when widget is None."""
        state = VisualizationState()
        state.available_track_ids = [1, 2, 3]
        state.track_filter_widget = None

        # Should not crash when widget is None
        update_track_filter_choices(state)


@pytest.mark.unit
class TestTrackFiltering:
    """Test track filtering logic (via widget callback simulation)."""

    def test_filter_to_single_track(self):
        """Test filtering to show single track."""
        state = VisualizationState()

        # Set up mock track data
        state.current_track_data = np.array(
            [
                [1, 0, 50, 100, 200],
                [1, 1, 51, 101, 201],
                [2, 0, 60, 110, 210],
                [2, 1, 61, 111, 211],
                [3, 0, 70, 120, 220],
            ]
        )

        state.available_track_ids = [1, 2, 3]

        # Create mock tracks layer
        class MockTracksLayer:
            def __init__(self):
                self.data = None
                self.properties = None

            def refresh(self):
                pass

        state.current_tracks_layer = MockTracksLayer()

        # Simulate filtering to track 2
        track_id = 2
        track_mask = state.current_track_data[:, 0] == track_id
        filtered_track_data = state.current_track_data[track_mask]

        # Verify filtering result
        assert len(filtered_track_data) == 2
        assert np.all(filtered_track_data[:, 0] == 2)

    def test_restore_all_tracks(self):
        """Test restoring all tracks after filtering."""
        state = VisualizationState()

        # Set up mock track data
        original_track_data = np.array(
            [
                [1, 0, 50, 100, 200],
                [1, 1, 51, 101, 201],
                [2, 0, 60, 110, 210],
            ]
        )

        state.current_track_data = original_track_data.copy()
        state.available_track_ids = [1, 2]

        # Create mock tracks layer
        class MockTracksLayer:
            def __init__(self):
                self.data = None
                self.properties = None

            def refresh(self):
                pass

        state.current_tracks_layer = MockTracksLayer()

        # Simulate restoring all tracks
        state.current_tracks_layer.data = state.current_track_data

        # Verify restoration
        assert len(state.current_tracks_layer.data) == 3
        assert np.array_equal(state.current_tracks_layer.data, original_track_data)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
