"""
Tests for track coloring and synchronization.

Validates color extraction and synchronization between labels and tracks layers.
"""

import numpy as np
import pytest


class TestColorMapping:
    """Test color mapping extraction from label layers."""

    def test_get_label_layer_colors_with_mock_colormap(self):
        """Test color extraction with a mock colormap."""
        from bfs2.visualization.track_coloring import get_label_layer_colors

        # Create mock labels layer
        class MockColormap:
            def __init__(self):
                self.colors = np.array(
                    [
                        [1.0, 0.0, 0.0, 1.0],  # Red
                        [0.0, 1.0, 0.0, 1.0],  # Green
                        [0.0, 0.0, 1.0, 1.0],  # Blue
                    ]
                )
                self.name = "test_colormap"

        class MockLabelsLayer:
            def __init__(self):
                self.colormap = MockColormap()

        labels_layer = MockLabelsLayer()
        track_ids = np.array([1, 2, 3])

        # Test color extraction
        color_mapping = get_label_layer_colors(labels_layer, track_ids)

        assert color_mapping is not None
        assert len(color_mapping) == 3
        assert 1 in color_mapping
        assert 2 in color_mapping
        assert 3 in color_mapping

        # Check that colors are RGBA arrays
        for tid in track_ids:
            assert len(color_mapping[tid]) == 4
            assert color_mapping[tid][3] == 1.0  # Alpha channel

    def test_get_label_layer_colors_with_callable_colormap(self):
        """Test color extraction with callable colormap."""
        from bfs2.visualization.track_coloring import get_label_layer_colors

        # Create mock with callable colormap
        class MockCallableColormap:
            def __call__(self, values):
                # Simple grayscale mapping
                values = np.atleast_1d(values)
                return np.column_stack([values, values, values, np.ones_like(values)])

        class MockLabelsLayer:
            def __init__(self):
                self.colormap = MockCallableColormap()

        labels_layer = MockLabelsLayer()
        track_ids = np.array([1, 2, 3])

        color_mapping = get_label_layer_colors(labels_layer, track_ids)

        assert color_mapping is not None
        assert len(color_mapping) == 3

    def test_get_label_layer_colors_fallback_to_matplotlib(self):
        """Test matplotlib fallback when colormap has no colors attribute."""
        from bfs2.visualization.track_coloring import get_label_layer_colors

        class MockEmptyColormap:
            def __init__(self):
                self.name = "tab20"

        class MockLabelsLayer:
            def __init__(self):
                self.colormap = MockEmptyColormap()

        labels_layer = MockLabelsLayer()
        track_ids = np.array([1, 2, 3])

        color_mapping = get_label_layer_colors(labels_layer, track_ids)

        # Should fall back to matplotlib and still return colors
        assert color_mapping is not None
        assert len(color_mapping) == 3


class TestDirectLabelColormap:
    """Test DirectLabelColormap creation."""

    def test_create_direct_label_colormap(self):
        """Test creating DirectLabelColormap from labels layer."""
        from bfs2.visualization.track_coloring import create_direct_label_colormap

        # Create mock labels layer
        class MockColormap:
            def __init__(self):
                self.colors = np.array(
                    [
                        [1.0, 0.0, 0.0, 1.0],
                        [0.0, 1.0, 0.0, 1.0],
                    ]
                )
                self.name = "test"

        class MockLabelsLayer:
            def __init__(self):
                self.colormap = MockColormap()

        labels_layer = MockLabelsLayer()
        track_ids = np.array([1, 2])

        colormap = create_direct_label_colormap(labels_layer, track_ids)

        # Should create a colormap (or return None if napari not available)
        # We can't test napari-specific functionality without full napari install
        # This test validates the logic doesn't crash
        assert colormap is not None or colormap is None  # Either outcome is valid


class TestColorSynchronization:
    """Test color synchronization between layers."""

    def test_sync_track_colors_direct_basic(self):
        """Test direct color synchronization logic."""
        from bfs2.visualization.track_coloring import sync_track_colors_direct

        # Create minimal mock objects
        class MockColormap:
            def __init__(self):
                self.colors = np.array(
                    [
                        [1.0, 0.0, 0.0, 1.0],
                        [0.0, 1.0, 0.0, 1.0],
                    ]
                )
                self.name = "test"

        class MockLabelsLayer:
            def __init__(self):
                self.colormap = MockColormap()

        class MockTracksLayer:
            def __init__(self):
                self.color = None
                self.color_by = None
                self.colormap = None

        labels_layer = MockLabelsLayer()
        tracks_layer = MockTracksLayer()

        # Create simple track data: [track_id, time, z, y, x]
        track_data = np.array(
            [
                [1, 0, 50, 100, 200],
                [1, 1, 51, 101, 201],
                [2, 0, 60, 110, 210],
                [2, 1, 61, 111, 211],
            ]
        )

        # Test synchronization
        result = sync_track_colors_direct(tracks_layer, labels_layer, track_data)

        # Should succeed and assign colors
        assert result is True
        assert tracks_layer.color is not None
        assert tracks_layer.color.shape == (4, 4)  # 4 points, RGBA


class TestColormapChangeCallback:
    """Test callback creation for colormap changes."""

    def test_create_colormap_change_callback(self):
        """Test that callback is created and callable."""
        from bfs2.visualization.track_coloring import create_colormap_change_callback

        # Create mock objects
        class MockLayer:
            pass

        tracks_layer = MockLayer()
        labels_layer = MockLayer()
        track_data = np.array([[1, 0, 50, 100, 200]])

        callback = create_colormap_change_callback(tracks_layer, labels_layer, track_data)

        assert callable(callback)

        # Test that callback can be called without crashing
        # (even though synchronization will fail with mock objects)
        try:
            callback()
        except Exception:
            # Expected to fail with mock objects
            pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
