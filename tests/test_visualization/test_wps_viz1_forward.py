"""WPS-M-VIZ1 forwarding tests: the 6 Display-Options reach the launched napari script.

The persistence round-trip is covered by ``test_wps_phase2_viz.py``. These tests
prove the *forwarding* half: that ``launch_napari_subprocess`` interpolates the 6
display-option values into the generated child-process script, that the generated
script is valid Python, that the defaults are wired (not silently dropped) as
strict NO-OP literals, and that the colormap whitelist coercion guards against
unexpected raw strings (injection guard).

The function spawns the script via ``subprocess.Popen([sys.executable, "-u",
"-c", script])`` and returns nothing, so we mock ``subprocess.Popen`` (capturing
the argv and script from the call args), ``time.sleep`` (the post-spawn crash
poll), and the module-level ``streamlit`` handle.

The last two tests cover the crash-diagnostics wiring instead: the child must
enable ``faulthandler`` and run unbuffered, or a native Qt crash leaves an
empty launch log.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest import mock

import pytest

import bfs2.ui.streamlit_app.pages.visualize as viz


def _capture_launch(tmp_path: Path, mask_dir: Path | None = None, **viz_kwargs) -> dict[str, Any]:
    """Call launch_napari_subprocess with mocks; return the spawn's argv + script.

    ``tmp_path`` is the project root. ``mask_dir`` defaults to it; pass a
    separate directory when a test needs to tell the two apart. The launch log
    is written under ``project_root/logs`` (created on demand).
    """
    captured: dict[str, Any] = {}

    class _FakeProc:
        def poll(self):
            # Non-None -> function takes the "exited immediately" branch which only
            # reads the (empty) log and calls st.* mocks; avoids the success path.
            return 0

    def _fake_popen(args, *a, **k):
        # args == [sys.executable, <interpreter flags...>, "-c", script].
        # Read the script as the value after "-c" rather than by a fixed
        # index, so adding an interpreter flag can't silently hand every
        # test the flag string instead of the script.
        captured["argv"] = list(args)
        captured["script"] = args[args.index("-c") + 1]
        return _FakeProc()

    with (
        mock.patch.object(viz, "st", mock.MagicMock()),
        mock.patch("subprocess.Popen", side_effect=_fake_popen),
        mock.patch("time.sleep", lambda *_a, **_k: None),
    ):
        viz.launch_napari_subprocess(
            selected_layers=[],
            params={},
            project_root=tmp_path,
            mask_dirs=[mask_dir or tmp_path],
            **viz_kwargs,
        )

    assert "script" in captured, "subprocess.Popen was not called; script not captured"
    return captured


def _capture_script(tmp_path: Path, **viz_kwargs) -> str:
    """Return just the generated child script."""
    return _capture_launch(tmp_path, **viz_kwargs)["script"]


@pytest.mark.unit
def test_launch_napari_subprocess_forwards_viz_options_into_script(tmp_path):
    """Non-default options are interpolated into the generated child script."""
    script = _capture_script(
        tmp_path,
        viz_colormap="viridis",
        viz_auto_contrast=False,
        viz_3d=True,
        viz_label_colormap="random",
        viz_tracks_display="points",
        viz_outlines=True,
    )

    # Interpolated config literals.
    assert 'viz_colormap = "viridis"' in script
    assert "viz_auto_contrast = False" in script
    assert "viz_3d = True" in script
    assert 'viz_label_colormap = "random"' in script
    assert 'viz_tracks_display = "points"' in script
    assert "viz_outlines = True" in script

    # The apply function and its per-scene registration are emitted.
    assert "def _apply_display_options(state):" in script
    assert "_apply_display_options(state)" in script
    assert "state.on_scene_loaded_callbacks.append(lambda _sid: _apply_display_options(state))" in script

    # NON-TRACKED-only guard for the label colormap (preserve track<->label sync).
    assert 'is_tracked_layer = "tracked" in layer.name.lower()' in script
    assert "if not is_tracked_layer and viz_label_colormap" in script

    # 3D + outline + tracks application lines present.
    assert "v.dims.ndisplay = 3" in script
    assert "layer.contour = 1" in script
    assert "layer.tail_length = 0" in script
    assert "layer.head_length = 0" in script


@pytest.mark.unit
def test_launch_napari_subprocess_defaults_are_noop_literals(tmp_path):
    """At registered defaults the script embeds the NO-OP literals (not dropped)."""
    script = _capture_script(tmp_path)  # all 6 at signature defaults

    assert 'viz_colormap = "gray"' in script
    assert "viz_auto_contrast = True" in script
    assert "viz_3d = False" in script
    assert 'viz_label_colormap = "default"' in script
    assert 'viz_tracks_display = "both"' in script
    assert "viz_outlines = False" in script


@pytest.mark.unit
def test_launch_napari_subprocess_generated_script_is_valid_python(tmp_path):
    """The generated child script must compile (doubled braces / interpolation OK)."""
    script = _capture_script(
        tmp_path,
        viz_colormap="magma",
        viz_3d=True,
        viz_label_colormap="glasbey",
        viz_tracks_display="lines",
        viz_outlines=True,
    )
    compile(script, "<napari_launch_script>", "exec")


@pytest.mark.unit
def test_viz_colormap_invalid_value_falls_back_to_gray(tmp_path):
    """An out-of-allow-list colormap is coerced to gray (injection guard)."""
    script = _capture_script(tmp_path, viz_colormap="rm -rf /; viridis")

    assert 'viz_colormap = "gray"' in script
    assert "rm -rf" not in script


@pytest.mark.unit
def test_viz_label_colormap_and_tracks_display_invalid_fall_back(tmp_path):
    """Out-of-allow-list label/tracks values coerce to their NO-OP defaults."""
    script = _capture_script(
        tmp_path,
        viz_label_colormap="evil_value",
        viz_tracks_display="bogus",
    )

    assert 'viz_label_colormap = "default"' in script
    assert 'viz_tracks_display = "both"' in script
    assert "evil_value" not in script
    assert "bogus" not in script


@pytest.mark.unit
def test_generated_script_enables_faulthandler(tmp_path):
    """Test that the child script installs a native-crash handler.

    A Qt/PySide6 segfault never reaches Python's excepthook, so without
    faulthandler the launch log is silent and a crashed annotation session
    leaves nothing to debug.
    """
    script = _capture_script(tmp_path)

    assert "import faulthandler" in script
    assert "faulthandler.enable()" in script


@pytest.mark.unit
def test_napari_child_is_spawned_unbuffered(tmp_path):
    """Test that the child runs with -u so the log survives a hard crash.

    Redirected stdout is block-buffered; on a segfault the last several KB —
    exactly the lines before the crash — would never be flushed.
    """
    argv = _capture_launch(tmp_path)["argv"]

    assert "-u" in argv
    assert argv.index("-u") < argv.index("-c"), "-u must precede -c to apply"


@pytest.mark.unit
def test_launch_log_is_written_to_project_logs_dir(tmp_path):
    """Test that the launch log lands in project_root/logs, not the mask dir.

    Writing it into whichever mask folder happened to be selected first
    scattered crash logs through the output tree and made them hard to find.
    """
    project_root = tmp_path / "project"
    mask_dir = tmp_path / "masks"
    project_root.mkdir()
    mask_dir.mkdir()

    _capture_launch(project_root, mask_dir=mask_dir)

    logs = list((project_root / "logs").glob("napari_launch_*.log"))
    assert len(logs) == 1, f"expected one launch log under project_root/logs, got {logs}"
    assert not list(mask_dir.glob("napari_launch_*.log")), "log still written into the mask dir"


@pytest.mark.unit
def test_rapid_relaunch_writes_two_distinct_logs(tmp_path):
    """Test that two back-to-back launches don't truncate each other's log."""
    _capture_launch(tmp_path)
    _capture_launch(tmp_path)

    logs = list((tmp_path / "logs").glob("napari_launch_*.log"))
    assert len(logs) == 2, f"rapid relaunch collided into {len(logs)} log file(s)"


@pytest.mark.unit
def test_async_slicing_enabled_only_when_3d_requested(tmp_path):
    """Test that async slicing follows the 3D request, not a blanket opt-in.

    Its worker thread deadlocked against the dims slider in a 2D session,
    where serving 3D Dask slicing buys nothing.
    """
    assert 'os.environ.setdefault("NAPARI_ASYNC", "0")' in _capture_script(tmp_path, viz_3d=False)
    assert 'os.environ.setdefault("NAPARI_ASYNC", "1")' in _capture_script(tmp_path, viz_3d=True)


@pytest.mark.unit
def test_generated_script_maximizes_the_window(tmp_path):
    """Test that the child opens maximized.

    napari only persists window geometry on a clean close, so a killed session
    (or a first run) otherwise comes back at napari's default size.
    """
    script = _capture_script(tmp_path)

    assert "maximize_napari_window(state.viewer)" in script, "viewer is state.viewer in the generated script"
    # The warning message must survive as a literal: it sits inside an
    # rf-string, so a single brace would be eaten by the outer interpolation.
    assert "{_max_err}" in script


@pytest.mark.unit
@pytest.mark.parametrize(
    ("selected", "expected_first"),
    [
        (["segmented/stitched_with_metadata_S0", "tracked/Denoised_Crop"], "tracked/Denoised_Crop"),
        (["segmented/A", "segmented/B_tracked"], "segmented/B_tracked"),
        (["segmented/A", "ZarrOut/tracked/child"], "ZarrOut/tracked/child"),
        (["ZarrOut/segmented", "ZarrOut/TRACK_zarr"], "ZarrOut/TRACK_zarr"),
        (["SEG_zarr", "TRACK_zarr"], "TRACK_zarr"),
        (["segmented/A", "segmented/B"], "segmented/A"),
    ],
)
def test_tracked_mask_dir_first_makes_a_tracked_folder_primary(selected, expected_first):
    ordered = viz.tracked_mask_dir_first([Path(p) for p in selected])

    assert ordered[0] == Path(expected_first)
    assert sorted(ordered) == sorted(Path(p) for p in selected)


@pytest.mark.unit
def test_launch_makes_the_tracked_source_primary_whatever_the_selection_order(tmp_path):
    """Only the primary mask source gets the Tracks layer; a segmentation folder
    picked first used to take that slot and the tracks silently never loaded."""
    seg = tmp_path / "segmented" / "stitched_with_metadata_S0"
    tracked = tmp_path / "tracked" / "FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop"
    captured: dict[str, Any] = {}

    class _FakeProc:
        def poll(self):
            return 0

    def _fake_popen(args, *a, **k):
        captured["script"] = args[args.index("-c") + 1]
        return _FakeProc()

    with (
        mock.patch.object(viz, "st", mock.MagicMock()),
        mock.patch("subprocess.Popen", side_effect=_fake_popen),
        mock.patch("time.sleep", lambda *_a, **_k: None),
    ):
        viz.launch_napari_subprocess(selected_layers=[], params={}, project_root=tmp_path, mask_dirs=[seg, tracked])

    script = captured["script"]
    assert f'mask_dir = r"{tracked.as_posix()}"' in script
    assert f"additional_mask_dirs = {[seg.as_posix()]}" in script
