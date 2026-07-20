"""Unit tests for the Data Viewer <-> napari file IPC (bfs2.visualization.ipc)."""

from __future__ import annotations

import time

import pytest

from bfs2.visualization import ipc


@pytest.mark.unit
def test_ipc_dir_created(tmp_path):
    d = ipc.ipc_dir(tmp_path, "sess1")
    assert d.exists()
    assert d.name == "sess1"
    assert d.parent.name == ".napari_ipc"


@pytest.mark.unit
def test_napari_command_monotonic_seq(tmp_path):
    s1 = ipc.write_napari_command(tmp_path, "s", track_ids=[1, 2])
    s2 = ipc.write_napari_command(tmp_path, "s", track_ids=[3])
    assert s2 == s1 + 1
    cmd = ipc.read_command(tmp_path, "s", "napari")
    assert cmd["track_ids"] == [3]
    assert cmd["action"] == "filter_tracks"


@pytest.mark.unit
def test_dashboard_command_roundtrip(tmp_path):
    seq = ipc.write_dashboard_command(
        tmp_path, "s", action="set_sources", image_dirs=["a"], mask_dirs=["b"], source_type="zarr", scene="S0"
    )
    cmd = ipc.read_command(tmp_path, "s", "dashboard")
    assert seq == 1
    assert cmd["action"] == "set_sources"
    assert cmd["source_type"] == "zarr"
    assert cmd["scene"] == "S0"


@pytest.mark.unit
def test_should_apply():
    assert ipc.should_apply({"seq": 5}, 4) is True
    assert ipc.should_apply({"seq": 4}, 4) is False
    assert ipc.should_apply(None, 0) is False


@pytest.mark.unit
def test_is_alive_fresh_vs_stale(tmp_path):
    assert ipc.is_alive(tmp_path, "s", "dashboard") is False
    ipc.write_heartbeat(tmp_path, "s", "dashboard", port=8055)
    assert ipc.is_alive(tmp_path, "s", "dashboard") is True
    # Force a stale timestamp.
    ipc.write_heartbeat(tmp_path, "s", "dashboard", port=8055, last_seen=time.time() - 100)
    assert ipc.is_alive(tmp_path, "s", "dashboard", stale_secs=6) is False


@pytest.mark.unit
def test_dashboard_port_when_alive(tmp_path):
    assert ipc.dashboard_port(tmp_path, "s") is None
    ipc.write_heartbeat(tmp_path, "s", "dashboard", port=8061)
    assert ipc.dashboard_port(tmp_path, "s") == 8061


@pytest.mark.unit
def test_napari_poll_source_contains_hooks(tmp_path):
    src = ipc.napari_poll_source(str(tmp_path / "ipc"), state_var="state")
    assert "apply_track_filter" in src
    assert "QTimer" in src
    assert "filter_tracks" in src
    # Must be syntactically valid Python.
    compile(src, "<poll>", "exec")
