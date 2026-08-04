"""
Tests for Napari viewer utilities.

Validates track loading, position discovery, and data loading logic.
"""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import tifffile

# Skip all tests in this module if scipy or dask are not available
scipy = pytest.importorskip("scipy", reason="scipy not installed")
dask = pytest.importorskip("dask", reason="dask not installed")

from bfs2.visualization.napari_viewer import (
    _disable_layer_thumbnail,
    discover_positions,
    extract_tracks_from_masks_fast,
    load_lineage_graph_from_json,
    load_tracks_from_json,
)


@pytest.mark.unit
class TestDisableLayerThumbnail:
    """Test the thumbnail-update neutralizer (napari issue #7407)."""

    def test_disable_layer_thumbnail_makes_update_a_noop(self):
        """Test that _update_thumbnail no longer runs after disabling."""

        class FakeLayer:
            def __init__(self):
                self.update_count = 0

            def _update_thumbnail(self, *args, **kwargs):
                self.update_count += 1
                raise RuntimeError("sequence argument must have length equal to input rank")

        layer = FakeLayer()
        _disable_layer_thumbnail(layer)

        # The original would raise; the no-op must not, and must not run.
        layer._update_thumbnail()
        layer._update_thumbnail(object(), kw=1)
        assert layer.update_count == 0


@pytest.mark.unit
class TestTrackLoading:
    """Test track data loading from JSON."""

    def test_load_tracks_from_json_basic(self):
        """Test basic track loading from JSON."""
        # Create temporary JSON file
        tracking_data = {
            "tracks": {
                "1": [
                    {"timepoint": 1, "centroid": [50.0, 100.0, 200.0], "track_id": 1},
                    {"timepoint": 2, "centroid": [51.0, 101.0, 201.0], "track_id": 1},
                ],
                "2": [
                    {"timepoint": 1, "centroid": [60.0, 110.0, 210.0], "track_id": 2},
                    {"timepoint": 2, "centroid": [61.0, 111.0, 211.0], "track_id": 2},
                ],
            }
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
            json.dump(tracking_data, tmp)
            tmp_path = tmp.name

        try:
            tracks = load_tracks_from_json(tmp_path)

            assert tracks is not None
            assert tracks.shape == (4, 5)  # 4 points, 5 columns
            assert tracks.dtype == float

            # Check track IDs
            assert 1 in tracks[:, 0]
            assert 2 in tracks[:, 0]

            # Check time conversion (1-based to 0-based)
            assert tracks[0, 1] == 0  # Timepoint 1 -> 0
            assert tracks[1, 1] == 1  # Timepoint 2 -> 1

        finally:
            os.unlink(tmp_path)

    def test_load_tracks_from_json_nonexistent(self):
        """Test loading from nonexistent file."""
        tracks = load_tracks_from_json("/nonexistent/tracking_data.json")
        assert tracks is None

    def test_load_tracks_from_json_empty(self):
        """Test loading from JSON with no tracks."""
        tracking_data = {"tracks": {}}

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
            json.dump(tracking_data, tmp)
            tmp_path = tmp.name

        try:
            tracks = load_tracks_from_json(tmp_path)
            assert tracks is None
        finally:
            os.unlink(tmp_path)


@pytest.mark.unit
class TestLineageGraph:
    """Test lineage graph loading."""

    def test_load_lineage_graph_with_parent_id(self):
        """Test lineage graph loading from parent_id field."""
        tracking_data = {
            "tracks": {
                "1": [{"timepoint": 1, "track_id": 1}],
                "2": [{"timepoint": 2, "track_id": 2, "parent_id": 1}],
                "3": [{"timepoint": 2, "track_id": 3, "parent_id": 1}],
            }
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
            json.dump(tracking_data, tmp)
            tmp_path = tmp.name

        try:
            graph = load_lineage_graph_from_json(tmp_path)

            assert len(graph) == 2  # Tracks 2 and 3 have parents
            assert 2 in graph
            assert 3 in graph
            assert graph[2] == [1]
            assert graph[3] == [1]

        finally:
            os.unlink(tmp_path)

    def test_load_lineage_graph_with_children_ids(self):
        """Test lineage graph loading from children_ids field."""
        tracking_data = {
            "tracks": {
                "1": [{"timepoint": 1, "track_id": 1, "children_ids": [2, 3]}],
                "2": [{"timepoint": 2, "track_id": 2}],
                "3": [{"timepoint": 2, "track_id": 3}],
            }
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
            json.dump(tracking_data, tmp)
            tmp_path = tmp.name

        try:
            graph = load_lineage_graph_from_json(tmp_path)

            assert len(graph) == 2
            assert 2 in graph
            assert 3 in graph
            assert graph[2] == [1]
            assert graph[3] == [1]

        finally:
            os.unlink(tmp_path)

    def test_load_lineage_graph_nonexistent(self):
        """Test loading from nonexistent file."""
        graph = load_lineage_graph_from_json("/nonexistent/tracking_data.json")
        assert graph == {}

    def test_load_lineage_graph_from_json_caches_repeat_calls(self, monkeypatch):
        """Test the JSON is parsed once then served from cache on repeat calls."""
        import bfs2.visualization.napari_viewer as nv

        tracking_data = {
            "tracks": {
                "1": [{"timepoint": 1, "track_id": 1}],
                "2": [{"timepoint": 2, "track_id": 2, "parent_id": 1}],
            }
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
            json.dump(tracking_data, tmp)
            tmp_path = tmp.name

        try:
            nv._load_lineage_graph_cached.cache_clear()

            calls = []
            real_load = json.load
            monkeypatch.setattr(nv.json, "load", lambda fh: calls.append(1) or real_load(fh))

            g1 = load_lineage_graph_from_json(tmp_path)
            g2 = load_lineage_graph_from_json(tmp_path)

            assert g1 == {2: [1]} and g2 == g1
            assert len(calls) == 1  # second call hit the lru_cache, no re-parse
        finally:
            nv._load_lineage_graph_cached.cache_clear()
            os.unlink(tmp_path)

    def test_load_lineage_graph_from_json_returns_fresh_copy(self):
        """Test mutating a returned graph does not corrupt the cached parse."""
        import bfs2.visualization.napari_viewer as nv

        tracking_data = {
            "tracks": {
                "1": [{"timepoint": 1, "track_id": 1}],
                "2": [{"timepoint": 2, "track_id": 2, "parent_id": 1}],
            }
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
            json.dump(tracking_data, tmp)
            tmp_path = tmp.name

        try:
            nv._load_lineage_graph_cached.cache_clear()
            g1 = load_lineage_graph_from_json(tmp_path)
            g1[2].append(999)  # mutate the returned (fresh) list
            g1[42] = [7]  # mutate the returned (fresh) dict

            g2 = load_lineage_graph_from_json(tmp_path)
            assert g2 == {2: [1]}  # cache unaffected by the mutation above
        finally:
            nv._load_lineage_graph_cached.cache_clear()
            os.unlink(tmp_path)


@pytest.mark.unit
class TestMaskExtraction:
    """Test track extraction from mask files."""

    def test_extract_tracks_from_masks_fast(self):
        """Test fast track extraction from mask files."""
        # Create temporary mask files
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create simple 3D masks with labeled regions
            mask1 = np.zeros((5, 50, 60), dtype=np.uint16)
            mask1[1:3, 10:20, 15:25] = 1  # Label 1

            mask2 = np.zeros((5, 50, 60), dtype=np.uint16)
            mask2[2:4, 12:22, 17:27] = 1  # Label 1 moved

            mask1_path = os.path.join(tmpdir, "pos1_T001_tracked.tif")
            mask2_path = os.path.join(tmpdir, "pos1_T002_tracked.tif")

            tifffile.imwrite(mask1_path, mask1)
            tifffile.imwrite(mask2_path, mask2)

            mask_files = [mask1_path, mask2_path]

            # Extract tracks
            tracks = extract_tracks_from_masks_fast(mask_files, max_timepoints=2)

            assert tracks is not None
            assert tracks.shape[0] == 2  # 2 timepoints
            assert tracks.shape[1] == 5  # 5 columns

            # Check track ID
            assert tracks[0, 0] == 1  # Label 1
            assert tracks[1, 0] == 1  # Label 1

            # Check timepoints
            assert tracks[0, 1] == 0  # T=0
            assert tracks[1, 1] == 1  # T=1

    def test_extract_tracks_from_masks_fast_empty_masks(self):
        """Test extraction from empty masks."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create empty mask
            mask = np.zeros((5, 50, 60), dtype=np.uint16)
            mask_path = os.path.join(tmpdir, "pos1_T001_tracked.tif")
            tifffile.imwrite(mask_path, mask)

            tracks = extract_tracks_from_masks_fast([mask_path], max_timepoints=1)

            # Should return None or empty array
            assert tracks is None or len(tracks) == 0


@pytest.mark.unit
class TestPositionDiscovery:
    """Test position discovery from directory structure."""

    def test_discover_positions_basic(self):
        """Test basic position discovery."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create position directories with tracked files
            pos1_dir = os.path.join(tmpdir, "pos1")
            pos2_dir = os.path.join(tmpdir, "pos2")
            pos3_dir = os.path.join(tmpdir, "pos3_no_tracks")

            os.makedirs(pos1_dir)
            os.makedirs(pos2_dir)
            os.makedirs(pos3_dir)

            # Create tracked files in pos1 and pos2
            open(os.path.join(pos1_dir, "pos1_T001_tracked.tif"), "w").close()
            open(os.path.join(pos2_dir, "pos2_T001_tracked.tif"), "w").close()

            # pos3 has no tracked files

            positions = discover_positions(tmpdir)

            assert len(positions) == 2
            assert "pos1" in positions
            assert "pos2" in positions
            assert "pos3_no_tracks" not in positions

    def test_discover_positions_empty_directory(self):
        """Test discovery in empty directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            positions = discover_positions(tmpdir)
            assert positions == []


@pytest.mark.unit
class TestDataLoading:
    """Test complete position data loading.

    Note: Full integration tests are complex and require complete directory structures.
    These tests validate the logic flow and error handling.
    """

    def test_load_position_data_missing_directory(self):
        """Test loading with missing directory."""
        from bfs2.visualization.napari_viewer import load_position_data

        result = load_position_data("nonexistent_position", "/nonexistent/raw", "/nonexistent/masks")

        # Should return empty dict when mask directory doesn't exist
        assert result == {}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.unit
class TestUnwrapSingleLevel:
    """Test that a one-element pyramid list is not declared multiscale."""

    def test_single_element_list_is_unwrapped(self):
        """The zarr loaders always return a list; pyramid_levels=0 gives one level."""
        from bfs2.visualization.napari_viewer import _unwrap_single_level

        arr = np.zeros((2, 4, 8, 8), dtype=np.uint16)
        assert _unwrap_single_level([arr]) is arr

    def test_multi_element_list_is_preserved(self):
        """A genuine pyramid stays a list so napari renders it multiscale."""
        from bfs2.visualization.napari_viewer import _unwrap_single_level

        levels = [
            np.zeros((2, 4, 8, 8), dtype=np.uint16),
            np.zeros((2, 4, 4, 4), dtype=np.uint16),
        ]
        assert _unwrap_single_level(levels) is levels

    def test_bare_array_is_passed_through(self):
        """A non-list input (the TIF path) is returned unchanged."""
        from bfs2.visualization.napari_viewer import _unwrap_single_level

        arr = np.zeros((2, 4, 8, 8), dtype=np.uint16)
        assert _unwrap_single_level(arr) is arr
