"""Unit tests for the Data Viewer napari launcher script generation."""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.visualization.napari_launch import build_napari_script, resolve_tracked_mask_dir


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


@pytest.mark.unit
def test_scene_resolved_by_normalized_match(tmp_path):
    """The requested (normalized) scene is matched against discovered folders.

    The dashboard passes a normalized key like ``S0`` but the real folder is a
    long name; the script must resolve it via ``norm_scene_value`` rather than a
    direct ``in scene_ids`` membership test.
    """
    src = build_napari_script(str(tmp_path), "raw", "mask", "tif", scene="S0")
    # Imports the normalizer from the analytics module.
    assert "from bfs2.analytics.track_data import norm_scene_value" in src
    # Normalized-match logic, not a direct membership test.
    assert "norm_scene_value(_requested)" in src
    assert "norm_scene_value(sid) == _token" in src
    # Falls back to the first discovered scene when nothing matches.
    assert "scene_ids[0]" in src
    compile(src, "<napari>", "exec")


@pytest.mark.unit
def test_poll_block_contains_focus_logic(tmp_path):
    """When a session is set, the poll block carries timepoint/zoom focus logic."""
    ipc_dir = str(tmp_path / ".napari_ipc" / "s1")
    src = build_napari_script(str(tmp_path), "raw", "mask", "tif", session_id="s1", ipc_dir_path=ipc_dir)
    assert "_bfs_focus_timepoint_and_zoom" in src
    assert "track_focus_coord" in src
    assert "current_step" in src
    assert "camera.center" in src
    assert "camera.zoom" in src
    compile(src, "<napari>", "exec")


@pytest.mark.unit
def test_poll_block_contains_selection_writeback(tmp_path):
    """With a session, the script wires napari->dashboard selection writeback."""
    ipc_dir = str(tmp_path / ".napari_ipc" / "s1")
    src = build_napari_script(str(tmp_path), "raw", "mask", "tif", session_id="s1", ipc_dir_path=ipc_dir)
    assert "write_selection" in src
    assert "_bfs_ensure_selection_hook" in src
    assert "mouse_double_click_callbacks" in src
    compile(src, "<napari>", "exec")


@pytest.mark.unit
def test_no_selection_writeback_without_session(tmp_path):
    """The plain (no-IPC) script has no selection writeback wiring."""
    src = build_napari_script(str(tmp_path), "raw", "mask", "tif")
    assert "write_selection" not in src
    assert "_bfs_ensure_selection_hook" not in src


@pytest.mark.unit
def test_position_selector_wired_onto_state(tmp_path):
    """FIX 3: the scene selector is stored on state so the poll loop can switch."""
    src = build_napari_script(str(tmp_path), "raw", "mask", "tif")
    assert "state.position_selector_widget = selector" in src
    compile(src, "<napari>", "exec")


@pytest.mark.unit
def test_layers_configured_for_volumetric_and_show_selected(tmp_path):
    """Image layers get attenuated_mip + continuous contrast; tracked labels get
    show_selected_label; and 'Show Selected Track Only' is checked on an initial
    selection."""
    src = build_napari_script(str(tmp_path), "raw", "mask", "tif", initial_track_filter=[5])
    assert 'rendering = "attenuated_mip"' in src
    assert "reset_contrast_limits()" in src
    assert "show_selected_label = True" in src
    assert "filter_widget.show_selected.value = True" in src
    # Continuous auto-contrast wired to slice changes.
    assert "viewer.dims.events.current_step.connect(_bfs_continuous_autocontrast)" in src
    compile(src, "<napari>", "exec")


@pytest.mark.unit
def test_initial_filter_seeds_clicked_track_before_show_selected(tmp_path):
    """A cold launch must seed the CLICKED track id into the selection state, the
    filter widget, and the tracked-labels layer BEFORE show-selected is enabled.

    Otherwise the track-filter auto_call (fired when show_selected flips on) sees
    an empty track_id field and falls back to the tracked-labels layer's default
    selected_label (napari's label 1) -- so the window would isolate track 1, not
    the clicked track. Regression guard for the "napari loads track 1" bug.
    """
    src = build_napari_script(str(tmp_path), "raw", "mask", "tif", initial_track_filter=[7])
    # The clicked id is seeded onto state + the widget...
    assert "state.current_selected_track_id = _seed_id" in src
    assert "filter_widget.track_id.value = str(_seed_id)" in src
    # ...and onto the tracked-labels layer's selection.
    assert "_layer.selected_label = _seed_id" in src
    # Only adopt the seed when it is a known track id (avoid breaking the filter).
    assert 'getattr(state, "available_track_ids", [])' in src
    # Ordering is load-bearing: the widget seed must precede enabling show-selected.
    assert src.index("filter_widget.track_id.value = str(_seed_id)") < src.index(
        "filter_widget.show_selected.value = True"
    )
    compile(src, "<napari>", "exec")


@pytest.mark.unit
def test_focus_sets_z_plane(tmp_path):
    """The IPC focus moves the Z slice (axis 1) to the track's centroid Z plane."""
    ipc_dir = str(tmp_path / ".napari_ipc" / "s1")
    src = build_napari_script(str(tmp_path), "raw", "mask", "tif", session_id="s1", ipc_dir_path=ipc_dir)
    # Z plane derived from the focus coord and written into dims.current_step axis 1.
    assert "_zc = int(round(float(_coord[0])))" in src
    assert "_step[_ax] = _zc" in src
    compile(src, "<napari>", "exec")


@pytest.mark.unit
def test_poll_block_camera_and_scene_fixes(tmp_path):
    """The injected poll block carries the world-scale, absolute-zoom and scene fixes."""
    ipc_dir = str(tmp_path / ".napari_ipc" / "s1")
    src = build_napari_script(str(tmp_path), "raw", "mask", "tif", session_id="s1", ipc_dir_path=ipc_dir)
    # FIX 1: world-coordinate centering (data coord * voxel_size).
    assert "float(_c) * float(_s)" in src
    assert "_viewer.camera.center = tuple(_world)" in src
    # FIX 2: absolute (non-compounding) zoom.
    assert "_viewer.camera.zoom = _BFS_FOCUS_ZOOM" in src
    assert "* 2.0" not in src
    # FIX 3: scene switch / skip on position mismatch.
    assert "_bfs_switch_scene_if_needed" in src
    compile(src, "<napari>", "exec")


@pytest.mark.unit
def test_resolve_tracked_mask_dir_finds_tracked(tmp_path):
    """Returns the ``*_tracked`` dir holding the scene's tracking_data.json."""
    base = "20260220_H2B lumenoid"
    long_scene = f"{base}_some_long_suffix_S0"
    tracked = tmp_path / "tracked" / f"{base}_3d_flows_tracked"
    scene_dir = tracked / long_scene
    scene_dir.mkdir(parents=True)
    (scene_dir / "tracking_data.json").write_text("{}", encoding="utf-8")

    fallback = str(tmp_path / "segmented" / "masks")
    resolved = resolve_tracked_mask_dir(tmp_path, "S0", "tif", fallback)
    assert resolved == str(tracked)


@pytest.mark.unit
def test_resolve_tracked_mask_dir_falls_back_without_json(tmp_path):
    """Returns the fallback when no tracking_data.json exists under tracked/."""
    base = "20260220_H2B lumenoid"
    long_scene = f"{base}_some_long_suffix_S0"
    tracked = tmp_path / "tracked" / f"{base}_3d_flows_tracked"
    (tracked / long_scene).mkdir(parents=True)  # scene folder but no tracking_data.json

    fallback = str(tmp_path / "segmented" / "masks")
    resolved = resolve_tracked_mask_dir(tmp_path, "S0", "tif", fallback)
    assert resolved == fallback


@pytest.mark.unit
def test_resolve_tracked_mask_dir_falls_back_when_no_tracked_root(tmp_path):
    """Returns the fallback unchanged when there is no tracked/ dir at all."""
    fallback = str(tmp_path / "segmented" / "masks")
    assert resolve_tracked_mask_dir(tmp_path, "S0", "tif", fallback) == fallback


@pytest.mark.unit
def test_resolve_tracked_mask_dir_zarr_uses_fallback(tmp_path):
    """Zarr sources keep their own tracking-json discovery -> always fallback."""
    tracked = tmp_path / "tracked" / "base_tracked" / "scene_S0"
    tracked.mkdir(parents=True)
    (tracked / "tracking_data.json").write_text("{}", encoding="utf-8")
    fallback = str(tmp_path / "zarr_masks")
    assert resolve_tracked_mask_dir(tmp_path, "S0", "zarr", fallback) == fallback


@pytest.mark.unit
def test_annotation_mode_emits_interface(tmp_path):
    """With annotation_mode, the script attaches the annotation interface + loads
    the training set, reusing create_full_annotation_interface."""
    annotations_file = str(tmp_path / "annotations" / "a.json")
    src = build_napari_script(
        str(tmp_path),
        "raw",
        "mask",
        "tif",
        annotation_mode=True,
        annotations_file=annotations_file,
        annotation_classes="healthy,apoptotic",
    )
    assert "create_full_annotation_interface" in src
    assert "AnnotationTemplate" in src
    assert annotations_file.replace("\\", "/") in src
    assert "healthy,apoptotic" in src
    # Re-attaches the widget after an IPC-driven scene switch inserts new layers.
    assert "layers.events.inserted" in src
    compile(src, "<napari>", "exec")


@pytest.mark.unit
def test_annotation_block_stashes_annotation_state(tmp_path):
    """The annotation block captures the AnnotationState onto the VisualizationState
    so the IPC poll loop can drive the annotation widget on a click."""
    src = build_napari_script(
        str(tmp_path),
        "raw",
        "mask",
        "tif",
        annotation_mode=True,
        annotations_file=str(tmp_path / "a.json"),
    )
    assert "_ann_widget, _ann_state = create_full_annotation_interface" in src
    assert "state._bfs_annotation_state = _ann_state" in src
    compile(src, "<napari>", "exec")


@pytest.mark.unit
def test_launch_napari_uses_selected_annotation_file_verbatim(tmp_path, monkeypatch):
    """A picked annotation file is loaded verbatim (no fresh timestamp); without one
    the path derives from the save name. Also asserts the launch-time heartbeat."""
    import bfs2.visualization.napari_launch as nl

    captured = {}
    hb = []
    monkeypatch.setattr(nl, "build_napari_script", lambda *a, **k: captured.update(k) or "x = 1")
    monkeypatch.setattr(nl, "resolve_tracked_mask_dir", lambda *a, **k: "mask")
    monkeypatch.setattr(nl.subprocess, "Popen", lambda *a, **k: object())
    monkeypatch.setattr(nl.ipc, "ipc_dir", lambda *a, **k: tmp_path / ".napari_ipc" / "s")
    monkeypatch.setattr(nl.ipc, "write_heartbeat", lambda *a, **k: hb.append(a) or True)
    monkeypatch.setattr(nl.ipc, "write_napari_command", lambda *a, **k: 1)

    nl.launch_napari(
        str(tmp_path),
        ["img"],
        ["mask"],
        "tif",
        session_id="s",
        annotation_mode=True,
        annotation_file="/p/annotations/prev.json",
    )
    assert captured["annotation_mode"] is True
    assert captured["annotations_file"] == "/p/annotations/prev.json"  # verbatim
    # Launch-time heartbeat written immediately so a click mid-startup won't relaunch.
    assert hb, "expected a launch-time napari heartbeat"

    captured.clear()
    nl.launch_napari(
        str(tmp_path),
        ["img"],
        ["mask"],
        "tif",
        session_id="s",
        annotation_mode=True,
        annotation_save_name="foo",
        annotation_add_timestamp=False,
    )
    assert captured["annotations_file"].replace("\\", "/").endswith("annotations/foo.json")


@pytest.mark.unit
def test_annotation_mode_off_emits_no_interface(tmp_path):
    """Default (annotation off) must not inject any annotation code (regression)."""
    src = build_napari_script(str(tmp_path), "raw", "mask", "tif")
    assert "create_full_annotation_interface" not in src
    assert "AnnotationTemplate" not in src
    compile(src, "<napari>", "exec")


@pytest.mark.unit
def test_annotation_classes_injection_safe(tmp_path):
    """A class name containing a double-quote must not break the generated literal."""
    src = build_napari_script(
        str(tmp_path),
        "raw",
        "mask",
        "tif",
        annotation_mode=True,
        annotations_file=str(tmp_path / "a.json"),
        annotation_classes='he"llo,x',
    )
    compile(src, "<napari>", "exec")


@pytest.mark.unit
def test_pkg_parent_path_injected(tmp_path):
    """The directory containing the bfs2 package is prepended to sys.path."""
    import bfs2

    pkg_parent = str(Path(bfs2.__file__).resolve().parent.parent).replace("\\", "/")
    src = build_napari_script(str(tmp_path), "raw", "mask", "tif")
    assert f'sys.path.insert(0, r"{pkg_parent}")' in src
    compile(src, "<napari>", "exec")


@pytest.mark.unit
def test_raw_and_mask_dir_set_before_source_type_branch(tmp_path):
    """raw_dir/mask_dir must be assigned unconditionally, not only on the TIF branch.

    Leaving them empty in zarr mode made every image layer fall back to the
    generic "raw" suffix and handed add_tracks_layer an empty mask_dir. Asserting
    mere presence is not enough -- the assignments existed inside the ``else``
    before the fix -- so pin that they precede the source_type branch.
    """
    src = build_napari_script(str(tmp_path), "rawdir", "maskdir", "zarr")
    compile(src, "<napari>", "exec")

    branch = src.index('if state.source_type == "zarr":')
    assert 0 <= src.index('state.raw_dir = r"rawdir"') < branch
    assert 0 <= src.index('state.mask_dir = r"maskdir"') < branch
    assert 'state.zarr_raw_dir = r"rawdir"' in src
    assert 'state.zarr_mask_dir = r"maskdir"' in src


@pytest.mark.unit
def test_tif_script_still_sets_raw_and_mask_dir(tmp_path):
    """The TIF branch keeps the same assignments after the hoist."""
    src = build_napari_script(str(tmp_path), "rawdir", "maskdir", "tif")
    compile(src, "<napari>", "exec")
    branch = src.index('if state.source_type == "zarr":')
    assert 0 <= src.index('state.raw_dir = r"rawdir"') < branch
    assert 0 <= src.index('state.mask_dir = r"maskdir"') < branch
