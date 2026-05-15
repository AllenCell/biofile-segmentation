"""Tests for plugin glob helpers and advanced widget attributes.

Verifies that plugin_intensity_stats, plugin_threshold_filter, and
plugin_mask_overlay_export use source-specific glob patterns to avoid
picking up unrelated TIFFs, and expose advanced override widgets.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.plugins.plugin_intensity_stats import (
    IntensityStatsPlugin,
    _glob_tifs,
    _resolve_dir,
)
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
# _glob_tifs / _glob_tifs_tf / _glob_tifs_ovl
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestGlobTifs:
    """All three helpers share the same logic: custom > source-specific > *.tif."""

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

    # -- intensity_stats helper --

    def test_glob_tifs_segmented_prefers_cp_masks(self, seg_dir):
        files = _glob_tifs(seg_dir, "segmented", "")
        assert len(files) == 1
        assert files[0].name == "scene_cp_masks.tif"

    def test_glob_tifs_tracked_prefers_tracked(self, tracked_dir):
        files = _glob_tifs(tracked_dir, "tracked", "")
        assert len(files) == 1
        assert files[0].name == "scene_tracked.tif"

    def test_glob_tifs_custom_glob_wins(self, seg_dir):
        files = _glob_tifs(seg_dir, "segmented", "*_classification.tif")
        assert len(files) == 1
        assert files[0].name == "scene_classification.tif"

    def test_glob_tifs_falls_back_to_all_tif(self, tmp_path):
        d = tmp_path / "raw"
        d.mkdir()
        (d / "image_001.tif").touch()
        (d / "image_002.tif").touch()
        files = _glob_tifs(d, "raw", "")
        assert len(files) == 2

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
    def test_explicit_absolute_path(self, tmp_path):
        d = tmp_path / "my_masks"
        d.mkdir()
        result = _resolve_dir(str(d), "segmented", {}, tmp_path)
        assert result == d

    def test_explicit_relative_path(self, tmp_path):
        d = tmp_path / "my_masks"
        d.mkdir()
        result = _resolve_dir("my_masks", "segmented", {}, tmp_path)
        assert result == d

    def test_falls_back_to_input_images(self, tmp_path):
        seg = tmp_path / "segmented"
        seg.mkdir()
        result = _resolve_dir("", "segmented", {"segmented": seg}, tmp_path)
        assert result == seg

    def test_returns_none_when_nothing_available(self, tmp_path):
        result = _resolve_dir("", "segmented", {}, tmp_path)
        assert result is None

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
    def test_intensity_stats_advanced_widgets(self):
        plugin = IntensityStatsPlugin()
        widgets = {w.key: w for w in plugin.get_widgets()}
        assert widgets["image_path"].advanced is True
        assert widgets["mask_path"].advanced is True
        assert widgets["mask_glob"].advanced is True
        # Core widgets not advanced
        assert widgets["image_source"].advanced is False
        assert widgets["mask_source"].advanced is False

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
    def test_intensity_stats_override_bypasses_source_check(self, tmp_path):
        plugin = IntensityStatsPlugin()
        # No "preprocessed" in input_images, but explicit override provided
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

    def test_intensity_stats_no_override_requires_source(self):
        plugin = IntensityStatsPlugin()
        result = plugin.validate_inputs(
            {"image_source": "preprocessed", "mask_source": "tracked", "image_path": "", "mask_path": ""},
            {},
        )
        assert result is not None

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

    def test_intensity_stats_none_params_do_not_crash(self):
        """params with None values must not raise AttributeError on .strip()."""
        plugin = IntensityStatsPlugin()
        result = plugin.validate_inputs(
            {
                "image_source": "preprocessed",
                "mask_source": "tracked",
                "image_path": None,
                "mask_path": None,
                "mask_glob": None,
            },
            {"preprocessed": Path("/tmp"), "tracked": Path("/tmp")},
        )
        assert result is None

    def test_threshold_filter_none_params_do_not_crash(self):
        plugin = ThresholdFilterPlugin()
        result = plugin.validate_inputs(
            {"image_source": "preprocessed", "image_path": None, "image_glob": None},
            {"preprocessed": Path("/tmp")},
        )
        assert result is None

    def test_mask_overlay_none_params_do_not_crash(self):
        plugin = MaskOverlayExportPlugin()
        result = plugin.validate_inputs(
            {
                "image_source": "preprocessed",
                "mask_source": "tracked",
                "image_path": None,
                "mask_path": None,
                "mask_glob": None,
            },
            {"preprocessed": Path("/tmp"), "tracked": Path("/tmp")},
        )
        assert result is None


@pytest.mark.unit
class TestTiffOnlyFiltering:
    """Custom globs must filter out non-TIFF files."""

    def test_custom_glob_filters_non_tiff(self, tmp_path):
        d = tmp_path / "data"
        d.mkdir()
        (d / "scene_cp_masks.tif").touch()
        (d / "scene_overlay.png").touch()
        # Broad custom glob matches both, but only TIFF should be returned.
        files = _glob_tifs(d, "segmented", "*scene*")
        assert len(files) == 1
        assert files[0].name == "scene_cp_masks.tif"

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
