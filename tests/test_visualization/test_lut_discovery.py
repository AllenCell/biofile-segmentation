"""
Tests for discover_lut_path: locating object_id_to_track_id.csv so the
annotation tool's Track ID column populates.

The LUT is written by tracking into tracked/{name}_tracked/{scene}/, which is
usually a different folder than the segmentation masks the annotator opens.
discover_lut_path resolves it from an explicit tracking dir, the mask dir
itself, or by auto-discovering the project's tracked/ folder.
"""

from __future__ import annotations

import pytest

from bfs2.visualization.annotation_widget import discover_lut_path

_FNAME = "object_id_to_track_id.csv"


def _make_lut(directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / _FNAME).write_text("scene_id,timepoint,object_id,track_id\n", encoding="utf-8")


@pytest.mark.unit
class TestDiscoverLutPath:
    def test_finds_via_explicit_tracking_dir(self, tmp_path):
        tracking_dir = tmp_path / "tracked" / "masks_tracked"
        _make_lut(tracking_dir / "Pos0")
        mask_dir = tmp_path / "segmented" / "masks"

        found = discover_lut_path(mask_dir, "Pos0", tracking_dir=tracking_dir)

        assert found == tracking_dir / "Pos0" / _FNAME

    def test_finds_in_mask_dir_directly(self, tmp_path):
        """Works when mask_dir already IS the tracked dir."""
        mask_dir = tmp_path / "tracked" / "masks_tracked"
        _make_lut(mask_dir / "Pos0")

        found = discover_lut_path(mask_dir, "Pos0")

        assert found == mask_dir / "Pos0" / _FNAME

    def test_auto_discovers_project_tracked_folder(self, tmp_path):
        """mask_dir points at segmentation; LUT auto-found under project tracked/."""
        _make_lut(tmp_path / "tracked" / "masks_tracked" / "Pos0")
        mask_dir = tmp_path / "segmented" / "masks"
        mask_dir.mkdir(parents=True, exist_ok=True)

        found = discover_lut_path(mask_dir, "Pos0")

        assert found == tmp_path / "tracked" / "masks_tracked" / "Pos0" / _FNAME

    def test_returns_none_when_absent(self, tmp_path):
        mask_dir = tmp_path / "segmented" / "masks"
        mask_dir.mkdir(parents=True, exist_ok=True)

        assert discover_lut_path(mask_dir, "Pos0") is None

    def test_precedence_tracking_dir_over_mask_dir(self, tmp_path):
        """An explicit tracking_dir wins over a LUT sitting in mask_dir."""
        mask_dir = tmp_path / "tracked" / "masks_tracked"
        _make_lut(mask_dir / "Pos0")
        tracking_dir = tmp_path / "tracked" / "other_tracked"
        _make_lut(tracking_dir / "Pos0")

        found = discover_lut_path(mask_dir, "Pos0", tracking_dir=tracking_dir)

        assert found == tracking_dir / "Pos0" / _FNAME
