"""Plane counts read from TIFF headers, which let a 2-D input skip the Z-only requirements."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

from bfs2.utils.tiff_writer import mask_plane_count, tiff_plane_count

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(("shape", "planes"), [((16, 16), 1), ((1, 16, 16), 1), ((5, 16, 16), 5)])
def test_tiff_plane_count_reads_the_z_extent(tmp_path, shape, planes):
    path = tmp_path / "stack.tif"
    tifffile.imwrite(path, np.zeros(shape, dtype=np.uint16))
    assert tiff_plane_count(path) == planes


def test_tiff_plane_count_is_none_when_unreadable(tmp_path):
    assert tiff_plane_count(None) is None
    assert tiff_plane_count(tmp_path / "missing.tif") is None


def test_mask_plane_count_reads_any_mask_tiff_in_the_folder(tmp_path):
    scene = tmp_path / "Raw_2d_stitched_tracked" / "site_S0"
    scene.mkdir(parents=True)
    tifffile.imwrite(scene / "site_S0_C0_T0001_tracked.tif", np.zeros((1, 16, 16), dtype=np.uint16))
    assert mask_plane_count(tmp_path / "Raw_2d_stitched_tracked") == 1
    assert mask_plane_count(tmp_path / "absent") is None


def test_mask_plane_count_skips_segmentation_debug_folders(tmp_path):
    """A PreprocessCrops composite is (1, 2, Y, X) for a 2-D project, read as 2 planes.

    Debug TIFFs never stand in for a mask: alone they give no plane count, and beside
    a mask the mask decides, whatever order the folder walk takes.
    """
    variant = tmp_path / "Raw_2d_stitched"
    crops = variant / "a_S0" / "PreprocessCrops"
    crops.mkdir(parents=True)
    tifffile.imwrite(crops / "a_composite.tif", np.zeros((1, 2, 16, 16), dtype=np.uint16))
    assert mask_plane_count(variant) is None
    (variant / "b_S0").mkdir()
    tifffile.imwrite(variant / "b_S0" / "b_S0_C0_T0001_cp_masks.tif", np.zeros((1, 16, 16), dtype=np.uint16))
    assert mask_plane_count(variant) == 1
