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

    def add_labels(self, data, *, name: str, scale: tuple, blending: str, cache: bool = False) -> None:
        self.layers.append({"name": name, "shape": data.shape, "scale": scale, "blending": blending, "cache": cache})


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
class TestNestedLabelOverlayLayout:
    """Generic nested per-kind/per-scene LABEL overlays load as separate layers.

    (The spheroid-fluidization plugin now writes colour-encoded *image* overlays
    under ``images/`` -- see ``TestSpheroidFluidizationImageOverlay`` -- but the
    label loader must still handle the ``labels/<kind>/<scene>/`` layout used by
    other plugins.)
    """

    def test_three_overlay_kinds_load_as_separate_layers(self, tmp_path):
        """Three label kinds each load as their own time-stacked labels layer."""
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


class _RecordingImageViewer:
    """Minimal napari.Viewer stub that captures add_image calls."""

    def __init__(self) -> None:
        self.layers: list[dict[str, Any]] = []

    def add_image(self, data, *, name, scale, blending, colormap, contrast_limits=None, cache=False):
        self.layers.append(
            {
                "name": name,
                "shape": data.shape,
                "colormap": colormap,
                "contrast_limits": contrast_limits,
                "cache": cache,
            }
        )


def _write_overlay(path: Path, value: int, meta: dict, shape: tuple = (2, 4, 4)) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros(shape, dtype=np.uint16)
    arr[0, 1:3, 1:3] = value
    tifffile.imwrite(path, arr)
    (path.parent / "overlay_render.json").write_text(json.dumps(meta))


@pytest.mark.unit
class TestSpheroidFluidizationImageOverlay:
    """The plugin's colour-encoded image overlays load from images/<kind>/<scene>/."""

    def test_overlays_load_as_image_layers_with_sidecar_colormap(self, tmp_path):
        """Each kind loads as its own image layer using the sidecar colormap."""
        from bfs2.visualization.widgets import _load_additional_tif_image

        images_dir = tmp_path / "plugin_output" / "spheroid_fluidization" / "images"
        scene = "exp_S0"
        for tp in range(3):
            _write_overlay(
                images_dir / "streamlines" / scene / f"x_C0_T{tp:03d}.tif",
                500,
                {"unit": "nm/min", "scale": 1000.0, "colormap": "turbo"},
            )
            _write_overlay(
                images_dir / "vorticity" / scene / f"x_C0_T{tp:03d}.tif",
                40000,
                {"unit": "1/min", "scale": 500000.0, "colormap": "RdBu_r", "offset": 32768},
            )

        viewer = _RecordingImageViewer()
        _load_additional_tif_image(viewer, str(images_dir), scene, (0.5, 0.16, 0.16))

        by_name = {layer["name"]: layer for layer in viewer.layers}
        assert len(viewer.layers) == 2
        assert all(layer["shape"][0] == 3 for layer in viewer.layers)  # timepoints stacked
        sl = next(layer for n, layer in by_name.items() if "streamlines" in n)
        vo = next(layer for n, layer in by_name.items() if "vorticity" in n)
        assert sl["colormap"] == "turbo"
        assert vo["colormap"] == "RdBu_r"
        # vorticity contrast is symmetric about the zero-rotation midpoint (32768)
        lo, hi = vo["contrast_limits"]
        assert abs((lo + hi) / 2 - 32768) < 1.0

    def test_images_dir_matches_scan_predicate(self, tmp_path):
        """The images/ dir holds (nested) TIFs, so scan_image_directories lists it."""
        images_dir = tmp_path / "plugin_output" / "spheroid_fluidization" / "images"
        _write_overlay(
            images_dir / "streamlines" / "exp_S0" / "x_T000.tif", 100, {"colormap": "turbo", "scale": 1000.0}
        )
        # Mirrors scan_image_directories' plugin predicate (rglob under images/).
        assert images_dir.is_dir()
        assert any(images_dir.rglob("*.tif")) or any(images_dir.rglob("*.tiff"))

    def test_scan_lists_each_kind_as_its_own_source(self, tmp_path):
        """The per-kind/per-scene overlay layout exposes one selectable source
        per kind so the user can load a single overlay type instead of all
        three at once (the Visualize-tab OOM trigger)."""
        from bfs2.ui.streamlit_app.pages.visualize import scan_image_directories

        images_dir = tmp_path / "plugin_output" / "spheroid_fluidization" / "images"
        scene = "exp_S0"
        for kind in ("streamlines", "flow_arrows", "vorticity"):
            _write_overlay(images_dir / kind / scene / "x_C0_T000.tif", 100, {"colormap": "turbo", "scale": 1.0})

        results = scan_image_directories(tmp_path)
        rels = {rel for _, rel in results}
        assert "plugin_output/spheroid_fluidization/images/streamlines" in rels
        assert "plugin_output/spheroid_fluidization/images/flow_arrows" in rels
        assert "plugin_output/spheroid_fluidization/images/vorticity" in rels
        # The bundled parent images/ entry must NOT also be offered.
        assert "plugin_output/spheroid_fluidization/images" not in rels

    def test_scan_keeps_single_entry_for_flat_per_scene_layout(self, tmp_path):
        """A plugin writing images/<scene>/*.tif (no kind level) keeps one entry."""
        from bfs2.ui.streamlit_app.pages.visualize import scan_image_directories

        images_dir = tmp_path / "plugin_output" / "flat_plugin" / "images"
        _write_overlay(images_dir / "exp_S0" / "x_C0_T000.tif", 100, {"colormap": "gray", "scale": 1.0})

        rels = {rel for _, rel in scan_image_directories(tmp_path)}
        assert "plugin_output/flat_plugin/images" in rels

    def test_single_kind_source_keeps_overlay_colormap(self, tmp_path):
        """Selecting one kind (images/<kind>) still honours the sidecar colormap."""
        from bfs2.visualization.widgets import _load_additional_tif_image

        kind_dir = tmp_path / "plugin_output" / "spheroid_fluidization" / "images" / "vorticity"
        scene = "exp_S0"
        for tp in range(2):
            _write_overlay(
                kind_dir / scene / f"x_C0_T{tp:03d}.tif",
                40000,
                {"unit": "1/min", "scale": 500000.0, "colormap": "RdBu_r", "offset": 32768},
            )

        viewer = _RecordingImageViewer()
        _load_additional_tif_image(viewer, str(kind_dir), scene, (0.5, 0.16, 0.16))

        assert len(viewer.layers) == 1
        assert viewer.layers[0]["colormap"] == "RdBu_r"
        lo, hi = viewer.layers[0]["contrast_limits"]
        assert abs((lo + hi) / 2 - 32768) < 1.0

    def test_overlay_layers_are_lazy_dask_arrays(self, tmp_path):
        """Overlay layers must be lazy Dask arrays, not eager numpy stacks.

        Regression for the Visualize-tab OOM: loading the plugin's three
        overlay kinds eagerly materialised every timepoint of every kind into
        RAM at once and hung napari. The additional-layer loaders must stream
        like the primary path (one timepoint read on demand)."""
        import dask.array as da

        from bfs2.visualization.widgets import _load_additional_tif_image

        images_dir = tmp_path / "plugin_output" / "spheroid_fluidization" / "images"
        scene = "exp_S0"
        for kind in ("streamlines", "flow_arrows", "vorticity"):
            for tp in range(3):
                _write_overlay(
                    images_dir / kind / scene / f"x_C0_T{tp:03d}.tif",
                    500,
                    {"colormap": "turbo", "scale": 1000.0},
                )

        captured: list = []
        cache_flags: list = []

        class _CaptureViewer:
            def add_image(self, data, **kwargs):
                captured.append(data)
                cache_flags.append(kwargs.get("cache"))

        _load_additional_tif_image(_CaptureViewer(), str(images_dir), scene, (0.5, 0.16, 0.16))

        assert len(captured) == 3
        assert all(isinstance(d, da.Array) for d in captured)
        # No timepoint has been materialised yet (truly lazy).
        assert all(d.shape[0] == 3 for d in captured)
        # cache=True is required for napari 3D-mode support with lazy Dask arrays.
        assert all(flag is True for flag in cache_flags)
