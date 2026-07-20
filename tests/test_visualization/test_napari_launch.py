"""Unit tests for the Data Viewer napari launcher script generation."""

from __future__ import annotations

import pytest

from bfs2.visualization.napari_launch import build_napari_script


@pytest.mark.unit
def test_script_compiles_and_loads_widgets(tmp_path):
    src = build_napari_script(str(tmp_path), "raw", "mask", "tif")
    compile(src, "<napari>", "exec")
    assert "create_position_selector_widget" in src
    assert "apply_track_filter" in src
    # The filter widget must be wired back into the state for refresh logic.
    assert "state.track_filter_widget = filter_widget" in src
    assert "napari.run()" in src


@pytest.mark.unit
def test_poll_block_present_with_session(tmp_path):
    ipc_dir = str(tmp_path / ".napari_ipc" / "s1")
    src = build_napari_script(str(tmp_path), "raw", "mask", "tif", session_id="s1", ipc_dir_path=ipc_dir)
    assert "QTimer" in src
    assert "napari_command.json" in src
    compile(src, "<napari>", "exec")


@pytest.mark.unit
def test_poll_block_absent_without_session(tmp_path):
    src = build_napari_script(str(tmp_path), "raw", "mask", "tif")
    assert "QTimer" not in src
    assert "napari_command.json" not in src


@pytest.mark.unit
def test_zarr_source_uses_zarr_loader(tmp_path):
    src = build_napari_script(str(tmp_path), "raw", "mask", "zarr")
    assert "discover_positions_zarr" in src
    assert 'state.source_type = "zarr"' in src


@pytest.mark.unit
def test_invalid_source_type_falls_back_to_tif(tmp_path):
    src = build_napari_script(str(tmp_path), "raw", "mask", "bogus")
    assert 'state.source_type = "tif"' in src


@pytest.mark.unit
def test_initial_filter_embedded(tmp_path):
    src = build_napari_script(str(tmp_path), "raw", "mask", "tif", initial_track_filter=[7, 9])
    assert "[7, 9]" in src
    compile(src, "<napari>", "exec")


@pytest.mark.unit
def test_scene_embedded(tmp_path):
    src = build_napari_script(str(tmp_path), "raw", "mask", "tif", scene="Position_S2")
    assert "Position_S2" in src
