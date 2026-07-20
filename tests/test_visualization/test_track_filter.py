"""Unit tests for apply_track_filter (multi-track napari filtering)."""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.visualization.widgets import VisualizationState, apply_track_filter, track_focus_coord


class _StubTracksLayer:
    """Minimal stand-in for a napari Tracks layer."""

    def __init__(self):
        self.data = None
        self.properties = {}
        self.graph = {}
        self.refreshed = 0

    def refresh(self):
        self.refreshed += 1


def _state_with_tracks() -> VisualizationState:
    # Columns: track_id, t, z, y, x
    data = np.array(
        [
            [1, 0, 5, 10, 10],
            [1, 1, 6, 11, 11],
            [2, 0, 4, 20, 20],
            [2, 1, 4, 21, 21],
            [3, 0, 3, 30, 30],
        ],
        dtype=float,
    )
    state = VisualizationState()
    state.current_track_data = data
    state.current_tracks_layer = _StubTracksLayer()
    state.available_track_ids = [1, 2, 3]
    state.original_track_graph = {2: [1]}  # track 2's parent is track 1
    return state


@pytest.mark.unit
def test_apply_single_track():
    state = _state_with_tracks()
    n = apply_track_filter(state, [1])
    assert n == 2
    assert set(state.current_tracks_layer.properties["track_id"]) == {1}
    assert state.current_tracks_layer.refreshed == 1


@pytest.mark.unit
def test_apply_multi_track_keeps_lineage_edge():
    state = _state_with_tracks()
    n = apply_track_filter(state, [1, 2])
    assert n == 4
    assert set(state.current_tracks_layer.properties["track_id"]) == {1, 2}
    # Edge 2->1 fully inside the selection is retained.
    assert state.current_tracks_layer.graph == {2: [1]}


@pytest.mark.unit
def test_apply_multi_track_handles_scalar_parent():
    """A scalar parent value (not a list) in the graph must not raise."""
    state = _state_with_tracks()
    state.original_track_graph = {2: 1}  # scalar parent instead of [1]
    n = apply_track_filter(state, [1, 2])
    assert n == 4
    assert state.current_tracks_layer.graph == {2: [1]}


@pytest.mark.unit
def test_apply_multi_track_drops_dangling_edge():
    state = _state_with_tracks()
    apply_track_filter(state, [2])  # parent 1 not selected
    assert state.current_tracks_layer.graph == {}


@pytest.mark.unit
def test_apply_empty_restores_all():
    state = _state_with_tracks()
    n = apply_track_filter(state, [])
    assert n == 5
    assert set(state.current_tracks_layer.properties["track_id"]) == {1, 2, 3}
    assert state.current_tracks_layer.graph == {}


@pytest.mark.unit
def test_apply_unknown_track_returns_zero():
    state = _state_with_tracks()
    n = apply_track_filter(state, [999])
    assert n == 0


@pytest.mark.unit
def test_apply_no_layer_returns_zero():
    state = VisualizationState()
    assert apply_track_filter(state, [1]) == 0


@pytest.mark.unit
def test_track_focus_coord_match():
    # Columns: track_id, t, z, y, x
    data = np.array(
        [
            [1, 0, 5, 10, 10],
            [1, 1, 6, 11, 12],
            [2, 0, 4, 20, 20],
        ],
        dtype=float,
    )
    assert track_focus_coord(data, 1, 1) == (6.0, 11.0, 12.0)


@pytest.mark.unit
def test_track_focus_coord_no_match():
    data = np.array([[1, 0, 5, 10, 10]], dtype=float)
    assert track_focus_coord(data, 1, 99) is None  # timepoint absent
    assert track_focus_coord(data, 42, 0) is None  # track_id absent


@pytest.mark.unit
def test_track_focus_coord_empty_or_none():
    assert track_focus_coord(None, 1, 0) is None
    assert track_focus_coord(np.empty((0, 5)), 1, 0) is None
    assert track_focus_coord(np.zeros((3, 3)), 1, 0) is None  # too few columns
