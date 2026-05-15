"""Tests for plugin glob helpers and advanced widget attributes.

Verifies that plugin_threshold_filter and plugin_mask_overlay_export use
source-specific glob patterns to avoid picking up unrelated TIFFs, and
expose advanced override widgets.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.plugins.plugin_mask_overlay_export import (
    MaskOverlayExportPlugin,
    _glob_tifs_ovl,
    _resolve_dir_ovl,
)
from bfs2.plugins.plugin_threshold_filter import (
    ThresholdFilterPlugin,
    _glob_tifs_tf,
    _resolve_dir_tf,
)

# ---------------------------------------------------------------------------
# _glob_tifs_tf / _glob_tifs_ovl
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestGlobTifs:
    """Both helpers share the same logic: custom > source-specific > *.tif."""

    @pytest.fixture()
    def seg_dir(self, tmp_path):
        d = tmp_path / "segmented"
        d.mkdir()
        (d / "scene_cp_masks.tif").touch()
        (d / "scene_classification.tif").touch()  # unrelated
        return d

    @pytest.fixture()
    def tracked_dir(self, tmp_path):
        d = tmp_path / "tracked"
        d.mkdir()
        (d / "scene_tracked.tif").touch()
        (d / "scene_extra.tif").touch()  # unrelated
        return d

    # -- threshold_filter helper --

    def test_glob_tifs_tf_segmented_prefers_cp_masks(self, seg_dir):
        files = _glob_tifs_tf(seg_dir, "segmented", "")
        assert len(files) == 1
        assert files[0].name == "scene_cp_masks.tif"

    def test_glob_tifs_tf_falls_back_to_all_tif(self, tmp_path):
        d = tmp_path / "preprocessed"
        d.mkdir()
        (d / "img.tif").touch()
        files = _glob_tifs_tf(d, "preprocessed", "")
        assert len(files) == 1

    # -- mask_overlay_export helper --

    def test_glob_tifs_ovl_tracked_prefers_tracked(self, tracked_dir):
        files = _glob_tifs_ovl(tracked_dir, "tracked", "")
        assert len(files) == 1
        assert files[0].name == "scene_tracked.tif"

    def test_glob_tifs_ovl_custom_glob_wins(self, tracked_dir):
        files = _glob_tifs_ovl(tracked_dir, "tracked", "*.tif")
        assert len(files) == 2  # both files match broad glob


# ---------------------------------------------------------------------------
# _resolve_dir helpers
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestResolveDir:
    def test_resolve_dir_tf(self, tmp_path):
        d = tmp_path / "data"
        d.mkdir()
        assert _resolve_dir_tf(str(d), "raw", {}, tmp_path) == d
        assert _resolve_dir_tf("", "raw", {"raw": d}, tmp_path) == d

    def test_resolve_dir_ovl(self, tmp_path):
        d = tmp_path / "data"
        d.mkdir()
        assert _resolve_dir_ovl(str(d), "tracked", {}, tmp_path) == d
        assert _resolve_dir_ovl("", "tracked", {"tracked": d}, tmp_path) == d


# ---------------------------------------------------------------------------
# Advanced widget attributes
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestAdvancedWidgets:
    def test_threshold_filter_advanced_widgets(self):
        plugin = ThresholdFilterPlugin()
        widgets = {w.key: w for w in plugin.get_widgets()}
        assert widgets["image_path"].advanced is True
        assert widgets["image_glob"].advanced is True
        # Core widgets not advanced
        assert widgets["image_source"].advanced is False
        assert widgets["method"].advanced is False

    def test_mask_overlay_export_advanced_widgets(self):
        plugin = MaskOverlayExportPlugin()
        widgets = {w.key: w for w in plugin.get_widgets()}
        assert widgets["image_path"].advanced is True
        assert widgets["mask_path"].advanced is True
        assert widgets["mask_glob"].advanced is True
        # Core widgets not advanced
        assert widgets["image_source"].advanced is False
        assert widgets["mask_source"].advanced is False


# ---------------------------------------------------------------------------
# validate_inputs with overrides
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestValidateWithOverrides:
    def test_threshold_filter_override_bypasses_source_check(self, tmp_path):
        plugin = ThresholdFilterPlugin()
        result = plugin.validate_inputs(
            {"image_source": "preprocessed", "image_path": str(tmp_path)},
            {},
        )
        assert result is None

    def test_mask_overlay_override_bypasses_source_check(self, tmp_path):
        plugin = MaskOverlayExportPlugin()
        result = plugin.validate_inputs(
            {
                "image_source": "preprocessed",
                "mask_source": "tracked",
                "image_path": str(tmp_path),
                "mask_path": str(tmp_path),
            },
            {},
        )
        assert result is None

    def test_threshold_filter_none_params_do_not_crash(self, tmp_path):
        plugin = ThresholdFilterPlugin()
        result = plugin.validate_inputs(
            {"image_source": "preprocessed", "image_path": None, "image_glob": None},
            {"preprocessed": tmp_path},
        )
        assert result is None

    def test_mask_overlay_none_params_do_not_crash(self, tmp_path):
        plugin = MaskOverlayExportPlugin()
        result = plugin.validate_inputs(
            {
                "image_source": "preprocessed",
                "mask_source": "tracked",
                "image_path": None,
                "mask_path": None,
                "mask_glob": None,
            },
            {"preprocessed": tmp_path, "tracked": tmp_path},
        )
        assert result is None


@pytest.mark.unit
class TestTiffOnlyFiltering:
    """Custom globs must filter out non-TIFF files."""

    def test_custom_glob_filters_non_tiff_tf(self, tmp_path):
        d = tmp_path / "data"
        d.mkdir()
        (d / "img.tif").touch()
        (d / "img.jpg").touch()
        files = _glob_tifs_tf(d, "raw", "*img*")
        assert len(files) == 1
        assert files[0].name == "img.tif"

    def test_custom_glob_filters_non_tiff_ovl(self, tmp_path):
        d = tmp_path / "data"
        d.mkdir()
        (d / "mask_tracked.tif").touch()
        (d / "mask_tracked.png").touch()
        files = _glob_tifs_ovl(d, "tracked", "*mask*")
        assert len(files) == 1
        assert files[0].name == "mask_tracked.tif"
