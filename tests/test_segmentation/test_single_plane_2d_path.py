"""A 2-D dataset (a one-slice stack) reaches Cellpose's 2-D path as the bare plane.

Runs without torch or Cellpose (CI), unlike the end-to-end regression test in test_band_run3d.py.
"""

import numpy as np
import pytest

from bfs2.segmentation.cellpose_eval import single_plane_for_2d_path

pytestmark = pytest.mark.unit

TWO_D = {"do_3D": False, "stitch_threshold": 0.0}


def test_a_one_slice_stack_becomes_its_plane():
    x = np.arange(12, dtype=np.float32).reshape(1, 3, 4)
    plane, z_axis, channel_axis = single_plane_for_2d_path(x, z_axis=0, channel_axis=None, **TWO_D)
    assert plane.shape == (3, 4) and z_axis is None and channel_axis is None
    assert np.array_equal(plane, x[0])


def test_a_nuclei_and_cell_plane_keeps_its_channels():
    x = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)  # (Z, C, Y, X)
    plane, z_axis, channel_axis = single_plane_for_2d_path(x, z_axis=0, channel_axis=1, **TWO_D)
    assert plane.shape == (2, 3, 4) and z_axis is None and channel_axis == 0
    assert np.array_equal(plane[1], x[0, 1])


@pytest.mark.parametrize(
    "shape,z_axis,kwargs",
    [
        ((5, 3, 4), 0, TWO_D),  # a real stack
        ((1, 3, 4), 0, {"do_3D": True, "stitch_threshold": 0.0}),  # the 3-D path takes z_axis
        ((1, 3, 4), 0, {"do_3D": False, "stitch_threshold": 0.5}),  # stitching takes z_axis
        ((3, 4), None, TWO_D),  # already a plane
    ],
    ids=["stack", "3d-path", "stitched", "plane"],
)
def test_everything_else_is_left_alone(shape, z_axis, kwargs):
    x = np.zeros(shape, np.float32)
    out, z, c = single_plane_for_2d_path(x, z_axis=z_axis, channel_axis=None, **kwargs)
    assert out is x and z == z_axis and c is None
