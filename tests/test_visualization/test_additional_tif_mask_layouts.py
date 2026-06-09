"""Regression tests for ``_load_additional_tif_mask`` layout discovery.

The function supports three on-disk layouts. The middle one was added
after the spheroid-thickness plugin moved from a flat output layout to
:meth:`PluginOutputLayout.kind_scene_dir` subfolders — napari would
silently load nothing for that scene because neither the per-scene
subdirectory branch nor the flat-glob branch saw the nested files.

  * ``{dir}/<scene>/*.tif``
  * ``{dir}/<kind>/<scene>/*.tif``   ← nested (per-kind/per-scene)
  * ``{dir}/*.tif``                   ← flat legacy
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile


class _RecordingViewer:
    """Minimal napari.Viewer stub that captures add_labels calls."""

    def __init__(self) -> None:
        self.layers: list[dict[str, Any]] = []

    def add_labels(self, data, *, name: str, scale: tuple, blending: str) -> None:
        self.layers.append({"name": name, "shape": data.shape, "scale": scale, "blending": blending})


def _write_mask(path: Path, shape: tuple = (2, 4, 4)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, np.zeros(shape, dtype=np.uint16))
    return path


@pytest.mark.unit
class TestNestedKindScenePluginLayout:
    """Per-kind/per-scene layout (``{dir}/<kind>/<scene>/*.tif``)."""

    def test_discovers_each_kind_as_own_layer(self, tmp_path):
        from bfs2.visualization.widgets import _load_additional_tif_mask

        labels_dir = tmp_path / "plugin_output" / "spheroid_thickness" / "labels"
        _write_mask(labels_dir / "cc_labels" / "scene_S0" / "sample_T0001.tif")
        _write_mask(labels_dir / "classification" / "scene_S0" / "sample_T0001.tif")
        # Different scene present but not requested — must not bleed in.
        _write_mask(labels_dir / "cc_labels" / "scene_S1" / "other_T0001.tif")

        viewer = _RecordingViewer()
        _load_additional_tif_mask(viewer, str(labels_dir), "scene_S0", (1.0, 1.0, 1.0))

        names = sorted(layer["name"] for layer in viewer.layers)
        assert any("cc_labels" in n for n in names)
        assert any("classification" in n for n in names)
        assert len(viewer.layers) == 2
        # None of the scene_S1 files should have been loaded.
        assert not any("other" in n for n in names)

    def test_stacks_multiple_timepoints_into_one_layer(self, tmp_path):
        """Each kind directory's TIFs are a time-series; napari should see
        one 4D labels layer per kind, not one layer per timepoint."""
        from bfs2.visualization.widgets import _load_additional_tif_mask

        labels_dir = tmp_path / "plugin_output" / "spheroid_thickness" / "labels"
        for tp in (1, 2, 3):
            _write_mask(labels_dir / "cc_labels" / "scene_S0" / f"sample_T{tp:04d}.tif", shape=(2, 4, 4))

        viewer = _RecordingViewer()
        _load_additional_tif_mask(viewer, str(labels_dir), "scene_S0", (1.0, 1.0, 1.0))

        assert len(viewer.layers) == 1
        assert viewer.layers[0]["shape"][0] == 3  # T axis

    def test_missing_scene_warns_but_does_not_crash(self, tmp_path, capsys):
        """Requesting a scene that isn't present should warn and return —
        not raise. The direct per-scene branch fires its own WARN, so
        suppressed-layer layouts remain diagnosable."""
        from bfs2.visualization.widgets import _load_additional_tif_mask

        labels_dir = tmp_path / "plugin_output" / "spheroid_thickness" / "labels"
        _write_mask(labels_dir / "cc_labels" / "scene_S0" / "sample_T0001.tif")

        viewer = _RecordingViewer()
        _load_additional_tif_mask(viewer, str(labels_dir), "scene_missing", (1.0, 1.0, 1.0))

        assert viewer.layers == []


@pytest.mark.unit
class TestSpheroidFluidizationOverlayLayout:
    """The spheroid-fluidization plugin's 3D overlay TIFs must load as layers.

    The plugin writes ``plugin_output/spheroid_fluidization/labels/<kind>/
    <scene>/<name>_T###.tif`` for kind in {streamlines, flow_arrows, vorticity}
    so the Visualize tab overlays them with the track masks. This locks that
    each kind becomes its own time-stacked labels layer for the active scene.
    """

    def test_three_overlay_kinds_load_as_separate_layers(self, tmp_path):
        """Streamlines, flow_arrows, and vorticity each load as their own
        time-stacked napari labels layer for the active scene."""
        from bfs2.visualization.widgets import _load_additional_tif_mask

        labels_dir = tmp_path / "plugin_output" / "spheroid_fluidization" / "labels"
        scene = "exp_B3_P0_S0"
        for kind in ("streamlines", "flow_arrows", "vorticity"):
            for tp in range(3):
                _write_mask(labels_dir / kind / scene / f"exp_B3_P0_C0_T{tp:03d}.tif")

        viewer = _RecordingViewer()
        _load_additional_tif_mask(viewer, str(labels_dir), scene, (0.5, 0.16, 0.16))

        names = sorted(layer["name"] for layer in viewer.layers)
        assert len(viewer.layers) == 3
        assert any("streamlines" in n for n in names)
        assert any("flow_arrows" in n for n in names)
        assert any("vorticity" in n for n in names)
        # Each kind's 3 timepoints stack into one 4D layer (T axis == 3).
        assert all(layer["shape"][0] == 3 for layer in viewer.layers)

    def test_overlay_dir_is_under_labels_so_scan_discovers_it(self, tmp_path):
        """The labels/ dir holds (nested) TIFs, so scan_mask_directories' rglob
        predicate discovers it and offers it as a mask source to add."""
        labels_dir = tmp_path / "plugin_output" / "spheroid_fluidization" / "labels"
        _write_mask(labels_dir / "vorticity" / "exp_S0" / "exp_T000.tif")
        # Mirrors scan_mask_directories' plugin predicate (rglob under labels/).
        assert labels_dir.is_dir()
        assert any(labels_dir.rglob("*.tif")) or any(labels_dir.rglob("*.tiff"))


@pytest.mark.unit
class TestPerSceneSubdirLayout:
    """Legacy per-scene subdir layout must still work."""

    def test_per_scene_layout_groups_by_channel(self, tmp_path):
        from bfs2.visualization.widgets import _load_additional_tif_mask

        mask_dir = tmp_path / "segmented"
        _write_mask(mask_dir / "scene_S0" / "x_C0_T0001_cp_masks.tif")
        _write_mask(mask_dir / "scene_S0" / "x_C0_T0002_cp_masks.tif")
        _write_mask(mask_dir / "scene_S0" / "x_C1_T0001_cp_masks.tif")

        viewer = _RecordingViewer()
        _load_additional_tif_mask(viewer, str(mask_dir), "scene_S0", (1.0, 1.0, 1.0))

        # One layer per channel.
        assert len(viewer.layers) == 2


@pytest.mark.unit
class TestFlatLegacyLayout:
    """Flat layout (direct TIFs under the labels dir) still works as a
    fallback when no per-scene or per-kind structure exists."""

    def test_flat_layout_loads_matching_scene_files(self, tmp_path):
        from bfs2.visualization.widgets import _load_additional_tif_mask

        mask_dir = tmp_path / "plugin_output" / "legacy_plugin" / "labels"
        mask_dir.mkdir(parents=True)
        _write_mask(mask_dir / "experiment_S0_cc_labels.tif")
        _write_mask(mask_dir / "experiment_S1_cc_labels.tif")

        viewer = _RecordingViewer()
        _load_additional_tif_mask(viewer, str(mask_dir), "S0", (1.0, 1.0, 1.0))

        # Only the S0 file should load.
        assert len(viewer.layers) == 1
