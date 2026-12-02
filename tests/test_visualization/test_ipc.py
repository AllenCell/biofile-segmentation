"""Unit tests for the Data Viewer <-> napari file IPC (bfs2.visualization.ipc)."""

from __future__ import annotations

import time
from pathlib import Path
from unittest import mock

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
def test_napari_command_defaults_no_focus(tmp_path):
    """Backward-compatible callers (no timepoint/zoom) get null/false focus keys."""
    ipc.write_napari_command(tmp_path, "s", track_ids=[1])
    cmd = ipc.read_command(tmp_path, "s", "napari")
    assert cmd["timepoint"] is None
    assert cmd["zoom"] is False


@pytest.mark.unit
def test_napari_command_with_focus(tmp_path):
    """timepoint/zoom are written into the command json when provided."""
    ipc.write_napari_command(tmp_path, "s", track_ids=[4], timepoint=7, zoom=True)
    cmd = ipc.read_command(tmp_path, "s", "napari")
    assert cmd["timepoint"] == 7
    assert cmd["zoom"] is True


@pytest.mark.unit
def test_napari_command_with_select_cell(tmp_path):
    """object_id/select_cell ride along so a click can drive the annotation widget."""
    ipc.write_napari_command(tmp_path, "s", track_ids=[4], select_cell=True)
    cmd = ipc.read_command(tmp_path, "s", "napari")
    assert cmd["select_cell"] is True
    assert cmd["object_id"] is None
    ipc.write_napari_command(tmp_path, "s", track_ids=[4], object_id=12)
    cmd = ipc.read_command(tmp_path, "s", "napari")
    assert cmd["object_id"] == 12
    assert cmd["select_cell"] is False


@pytest.mark.unit
def test_napari_poll_source_contains_focus_logic(tmp_path):
    """The injected poll block carries the timepoint/zoom focus helper."""
    src = ipc.napari_poll_source(str(tmp_path / "ipc"), viewer_var="viewer", state_var="state")
    assert "track_focus_coord" in src
    assert "_bfs_focus_timepoint_and_zoom" in src
    assert "current_step" in src
    assert "camera.center" in src
    assert "camera.zoom" in src
    compile(src, "<poll>", "exec")


@pytest.mark.unit
def test_napari_poll_source_converts_timepoint_and_selects(tmp_path):
    """The poll block converts the 1-based feature timepoint to napari 0-based and
    drives a single-track click through the shared select_track_at_timepoint routine
    (ONE selected_label assignment — no double-set no-op)."""
    src = ipc.napari_poll_source(str(tmp_path / "ipc"), viewer_var="viewer", state_var="state")
    assert "_tp0 = max(0, int(_tp) - 1)" in src  # 1-based feature tp -> 0-based napari
    assert "select_track_at_timepoint as _bfs_select_track" in src
    assert "_bfs_select_track(state, int(_tids[0]))" in src
    # The redundant double-set helpers are gone.
    assert "_bfs_highlight_mask" not in src
    assert "_bfs_select_annotation_cell" not in src
    compile(src, "<poll>", "exec")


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
    # A single-project command names no comparison.
    assert (cmd["project_roots"], cmd["workspace"], cmd["chain"]) == ([], "", "")


@pytest.mark.unit
def test_dashboard_command_carries_a_comparison(tmp_path):
    ipc.write_dashboard_command(
        tmp_path, "s", action="set_sources", project_roots=["D:/a", Path("D:/b")], workspace="laser", chain="BR_Crop"
    )
    cmd = ipc.read_command(tmp_path, "s", "dashboard")
    assert cmd["project_roots"] == ["D:/a", str(Path("D:/b"))]
    assert (cmd["workspace"], cmd["chain"]) == ("laser", "BR_Crop")


@pytest.mark.unit
def test_dashboard_command_carries_annotation_fields(tmp_path):
    # The annotation_* fields ride along so a running Data Viewer's NEXT napari
    # launch honors the Visualize-tab annotation settings (and the "Update" path
    # no longer raises TypeError on these kwargs).
    ipc.write_dashboard_command(
        tmp_path,
        "s",
        action="set_sources",
        annotation_mode=True,
        annotation_classes="a,b",
        annotation_save_name="myset",
        annotation_add_timestamp=False,
        annotation_file="/p/annotations/prev.json",
    )
    cmd = ipc.read_command(tmp_path, "s", "dashboard")
    assert cmd["annotation_mode"] is True
    assert cmd["annotation_classes"] == "a,b"
    assert cmd["annotation_save_name"] == "myset"
    assert cmd["annotation_add_timestamp"] is False
    assert cmd["annotation_file"] == "/p/annotations/prev.json"


@pytest.mark.unit
def test_selection_roundtrip(tmp_path):
    """write_selection -> read_selection returns the selected track ids."""
    assert ipc.read_selection(tmp_path, "s") is None
    seq = ipc.write_selection(tmp_path, "s", [5, 9])
    assert seq == 1
    sel = ipc.read_selection(tmp_path, "s")
    assert sel["action"] == "select_tracks"
    assert sel["track_ids"] == [5, 9]
    assert sel["seq"] == 1
    assert "ts" in sel


@pytest.mark.unit
def test_selection_monotonic_seq(tmp_path):
    """Each write_selection bumps the seq so the dashboard ignores stale ones."""
    s1 = ipc.write_selection(tmp_path, "s", [1])
    s2 = ipc.write_selection(tmp_path, "s", [2, 3])
    s3 = ipc.write_selection(tmp_path, "s", [4])
    assert s1 == 1
    assert s2 == s1 + 1
    assert s3 == s2 + 1
    sel = ipc.read_selection(tmp_path, "s")
    assert sel["track_ids"] == [4]
    assert sel["seq"] == s3


@pytest.mark.unit
def test_selection_coerces_track_ids_to_int(tmp_path):
    """Numpy/str-ish ids are coerced to plain ints for JSON round-trip."""
    ipc.write_selection(tmp_path, "s", [True, 2.0])
    sel = ipc.read_selection(tmp_path, "s")
    assert sel["track_ids"] == [1, 2]


@pytest.mark.unit
def test_selection_seq_independent_of_command_seq(tmp_path):
    """selection.json carries its own seq, not shared with napari_command.json."""
    ipc.write_napari_command(tmp_path, "s", track_ids=[1])
    ipc.write_napari_command(tmp_path, "s", track_ids=[2])
    # First selection still starts at 1 despite two napari commands existing.
    assert ipc.write_selection(tmp_path, "s", [3]) == 1


@pytest.mark.unit
def test_should_apply_with_selection(tmp_path):
    """should_apply works against a selection command (reverse-channel polling)."""
    ipc.write_selection(tmp_path, "s", [7])
    sel = ipc.read_selection(tmp_path, "s")
    assert ipc.should_apply(sel, 0) is True
    assert ipc.should_apply(sel, sel["seq"]) is False


@pytest.mark.unit
def test_napari_poll_source_contains_selection_writeback(tmp_path):
    """The poll block wires a click->dashboard selection writeback on the tracks layer."""
    src = ipc.napari_poll_source(str(tmp_path / "ipc"), state_var="state")
    assert "write_selection" in src
    assert "_bfs_ensure_selection_hook" in src
    assert "mouse_double_click_callbacks" in src
    assert "current_tracks_layer" in src
    assert "available_track_ids" in src
    compile(src, "<poll>", "exec")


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


@pytest.mark.unit
def test_napari_poll_source_centers_in_world_coords(tmp_path):
    """FIX 1: focus coord is scaled by state.voxel_size before camera.center."""
    src = ipc.napari_poll_source(str(tmp_path / "ipc"), state_var="state")
    # The world coordinate is the data coord times the per-axis voxel size.
    assert 'getattr(_state, "voxel_size"' in src
    assert "float(_c) * float(_s)" in src
    assert "_world" in src
    # camera.center is assigned the WORLD coordinate, not the raw data coord.
    assert "_viewer.camera.center = tuple(_world)" in src
    compile(src, "<poll>", "exec")


@pytest.mark.unit
def test_napari_poll_source_absolute_zoom(tmp_path):
    """FIX 2: zoom is set to an absolute target, never compounded (no `* 2.0`)."""
    src = ipc.napari_poll_source(str(tmp_path / "ipc"), state_var="state")
    assert "_BFS_FOCUS_ZOOM" in src
    assert "_viewer.camera.zoom = _BFS_FOCUS_ZOOM" in src
    # No multiplicative/compounding zoom that would runaway on repeated clicks.
    assert "camera.zoom = float(getattr(_viewer.camera" not in src
    assert "* 2.0" not in src
    compile(src, "<poll>", "exec")


@pytest.mark.unit
def test_napari_poll_source_switches_scene_for_position(tmp_path):
    """FIX 3: poll loop switches scene (or skips) when cmd position differs."""
    src = ipc.napari_poll_source(str(tmp_path / "ipc"), state_var="state")
    assert "_bfs_switch_scene_if_needed" in src
    # Uses the position selector + normalized scene matching to switch.
    assert "position_selector_widget" in src
    assert "norm_scene_value" in src
    assert "current_scene_id" in src
    assert "_selector.scene_id.value" in src
    # The filter is only applied when the scene matches/was switched.
    assert "if _bfs_switch_scene_if_needed(cmd):" in src
    compile(src, "<poll>", "exec")


# --------------------------------------------------------------------------- F77
# _atomic_write_json must retry os.replace on a transient PermissionError
# (WinError 32) before giving up, and write_heartbeat must tolerate a give-up
# (never raise) so the heartbeat callback can't return HTTP 500.


@pytest.mark.unit
def test_atomic_write_json_retries_replace_on_permission_error(tmp_path):
    """A transient PermissionError on os.replace is retried, then succeeds."""
    path = tmp_path / "x.json"
    real_replace = ipc.os.replace
    calls = {"n": 0}

    def flaky_replace(src, dst):
        calls["n"] += 1
        if calls["n"] < 3:  # fail twice, then let the real replace through
            raise PermissionError(32, "file in use by another process")
        return real_replace(src, dst)

    with (
        mock.patch.object(ipc.os, "replace", side_effect=flaky_replace),
        mock.patch.object(ipc.time, "sleep"),  # don't actually sleep in the test
    ):
        ipc._atomic_write_json(path, {"ok": True})

    assert calls["n"] == 3
    assert ipc._read_json(path) == {"ok": True}


@pytest.mark.unit
def test_atomic_write_json_gives_up_after_retries_and_cleans_tmp(tmp_path):
    """Persistent PermissionError exhausts retries, re-raises, and removes the tmp."""
    path = tmp_path / "y.json"

    with (
        mock.patch.object(ipc.os, "replace", side_effect=PermissionError(32, "locked")),
        mock.patch.object(ipc.time, "sleep"),
        pytest.raises(PermissionError),
    ):
        ipc._atomic_write_json(path, {"ok": True})

    # No leaked .tmp<pid> sidecar files, and the target was never created.
    assert list(tmp_path.glob("*.tmp*")) == []
    assert not path.exists()


@pytest.mark.unit
def test_write_heartbeat_returns_true_on_success(tmp_path):
    """A normal heartbeat write succeeds and reports True."""
    assert ipc.write_heartbeat(tmp_path, "s", "dashboard", port=8070) is True
    assert ipc.read_heartbeat(tmp_path, "s", "dashboard")["port"] == 8070


@pytest.mark.unit
def test_write_heartbeat_tolerates_persistent_permission_error(tmp_path):
    """A heartbeat write that can't replace the file returns False, never raises."""
    with (
        mock.patch.object(ipc.os, "replace", side_effect=PermissionError(32, "locked")),
        mock.patch.object(ipc.time, "sleep"),
    ):
        result = ipc.write_heartbeat(tmp_path, "s", "dashboard")

    assert result is False  # missed heartbeat is harmless; caller never sees a 500
