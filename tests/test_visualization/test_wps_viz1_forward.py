"""WPS-M-VIZ1 forwarding tests: the 6 Display-Options reach the launched napari script.

The persistence round-trip is covered by ``test_wps_phase2_viz.py``. These tests
prove the *forwarding* half: that ``launch_napari_subprocess`` interpolates the 6
display-option values into the generated child-process script, that the generated
script is valid Python, that the defaults are wired (not silently dropped) as
strict NO-OP literals, and that the colormap whitelist coercion guards against
unexpected raw strings (injection guard).

The function spawns the script via ``subprocess.Popen([sys.executable, "-c",
script])`` and returns nothing, so we mock ``subprocess.Popen`` (capturing the
script from the call args), ``time.sleep`` (the post-spawn crash poll), and the
module-level ``streamlit`` handle.
"""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

import bfs2.ui.streamlit_app.pages.visualize as viz


def _capture_script(tmp_path: Path, **viz_kwargs) -> str:
    """Call launch_napari_subprocess with mocks and return the generated script.

    The mask directory must exist (the function writes a launch log inside it).
    """
    captured: dict[str, str] = {}

    class _FakeProc:
        def poll(self):
            # Non-None -> function takes the "exited immediately" branch which only
            # reads the (empty) log and calls st.* mocks; avoids the success path.
            return 0

    def _fake_popen(args, *a, **k):
        # args == [sys.executable, "-c", script]
        captured["script"] = args[2]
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
            mask_dirs=[tmp_path],
            **viz_kwargs,
        )

    assert "script" in captured, "subprocess.Popen was not called; script not captured"
    return captured["script"]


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
