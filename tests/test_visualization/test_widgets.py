"""
Tests for MagicGUI widgets.

Validates widget creation and state management logic.
"""

import numpy as np
import pytest

# Skip all tests in this module if magicgui is not available
magicgui = pytest.importorskip("magicgui", reason="magicgui not installed")

from bfs2.visualization.widgets import VisualizationState, update_track_filter_choices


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

# Skip widget creation tests on headless CI environments
_SKIP_WIDGET_TESTS = (
    os.environ.get("CI", "false").lower() == "true" or
    os.environ.get("DISPLAY", "") == "" and sys.platform == "linux"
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
        assert hasattr(widget, 'position')
        assert hasattr(widget, '__call__')

    def test_create_track_filter_widget(self):
        """Test track filter widget creation."""
        from bfs2.visualization.widgets import create_track_filter_widget

        state = VisualizationState()
        widget = create_track_filter_widget(state)

        assert widget is not None
        assert hasattr(widget, 'show_selected')
        assert hasattr(widget, 'track_id')
        assert hasattr(widget, '__call__')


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
                self._choices = []
                self.enabled = False

            @property
            def value(self):
                return self._value

            @value.setter
            def value(self, val):
                self._value = val

            @property
            def choices(self):
                return self._choices

            @choices.setter
            def choices(self, val):
                self._choices = val

        class MockWidget:
            def __init__(self):
                self.track_id = MockChoices()
                self.show_selected = MockChoices()

        state.track_filter_widget = MockWidget()

        # Update choices
        update_track_filter_choices(state)

        # Verify widget was updated
        assert state.track_filter_widget.track_id.choices == [1, 2, 3, 5, 8]
        assert state.track_filter_widget.track_id.value == 1
        assert state.track_filter_widget.track_id.enabled is True
        assert state.track_filter_widget.show_selected.enabled is True

    def test_update_track_filter_choices_no_tracks(self):
        """Test updating choices when no tracks are available."""
        state = VisualizationState()
        state.available_track_ids = []

        # Create mock widget
        class MockChoices:
            def __init__(self):
                self._value = None
                self._choices = []
                self.enabled = True

            @property
            def value(self):
                return self._value

            @value.setter
            def value(self, val):
                self._value = val

            @property
            def choices(self):
                return self._choices

            @choices.setter
            def choices(self, val):
                self._choices = val

        class MockWidget:
            def __init__(self):
                self.track_id = MockChoices()
                self.show_selected = MockChoices()

        state.track_filter_widget = MockWidget()

        # Update choices
        update_track_filter_choices(state)

        # Verify widget was disabled
        assert state.track_filter_widget.track_id.choices == []
        assert state.track_filter_widget.track_id.value is None
        assert state.track_filter_widget.track_id.enabled is False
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
        state.current_track_data = np.array([
            [1, 0, 50, 100, 200],
            [1, 1, 51, 101, 201],
            [2, 0, 60, 110, 210],
            [2, 1, 61, 111, 211],
            [3, 0, 70, 120, 220],
        ])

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
        original_track_data = np.array([
            [1, 0, 50, 100, 200],
            [1, 1, 51, 101, 201],
            [2, 0, 60, 110, 210],
        ])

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
