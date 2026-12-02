"""A single-plane segmentation input runs 2D+stitching whatever the CSV says."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

from bfs2.segmentation.orchestrator import single_plane_method_updates

pytestmark = pytest.mark.unit

FLOWS = {"seg_nuclei_method": "3d_flows", "seg_cell_method": "3d_flows"}


@pytest.mark.parametrize("shape", [(32, 32), (1, 32, 32)])
def test_a_single_plane_tiff_switches_both_methods(tmp_path, shape):
    path = tmp_path / "site_C0_T0001.tif"
    tifffile.imwrite(path, np.zeros(shape, dtype=np.uint16))
    assert single_plane_method_updates(FLOWS, path) == {
        "seg_nuclei_method": "2d_stitched",
        "seg_cell_method": "2d_stitched",
    }


def test_a_stack_keeps_3d_flows(tmp_path):
    path = tmp_path / "stack_C0_T0001.tif"
    tifffile.imwrite(path, np.zeros((3, 32, 32), dtype=np.uint16))
    assert single_plane_method_updates(FLOWS, path) == {}


def test_an_unreadable_or_absent_input_changes_nothing(tmp_path):
    assert single_plane_method_updates(FLOWS, None) == {}
    assert single_plane_method_updates(FLOWS, tmp_path / "missing.tif") == {}
