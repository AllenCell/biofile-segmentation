"""A single-plane file carries no Z spacing, and must not be refused for it.

CZI got this rule in #789; ND2 (every ND2, local or remote, goes through
RemoteND2Reader) and the BioImage path (TIFF, OME-TIFF, other plugins) still
demanded a Z spacing even when there is only one plane to space. For a single
plane Z is reported as unknown -- never defaulted: a stored 1.0 would reach later
3-D files in the project as if it were measured. A real z-stack without Z spacing
is still refused, loudly.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.io import metadata_extractor, remote_file_utils

pytestmark = pytest.mark.unit


# --------------------------------------------------------------------- BioImage
def _ome_tiff(tmp_path, n_z: int, physical_z: float | None):
    tifffile = pytest.importorskip("tifffile")
    pytest.importorskip("bioio_ome_tiff")
    path = tmp_path / f"z{n_z}.ome.tif"
    meta = {"axes": "ZYX", "PhysicalSizeX": 0.2, "PhysicalSizeY": 0.2}
    if physical_z is not None:
        meta["PhysicalSizeZ"] = physical_z
    tifffile.imwrite(path, np.zeros((n_z, 32, 32), dtype=np.uint16), metadata=meta, ome=True, photometric="minisblack")
    return path


def test_single_plane_ome_tiff_without_z_spacing_is_read_with_z_unknown(tmp_path):
    meta = metadata_extractor.extract_metadata(str(_ome_tiff(tmp_path, n_z=1, physical_z=None)))

    assert meta.voxel_size_x_um == pytest.approx(0.2)
    assert meta.voxel_size_z_um is None, "a single plane's Z spacing is unknown, not a default"


def test_z_stack_ome_tiff_without_z_spacing_is_still_refused(tmp_path):
    with pytest.raises(ValueError, match="Z"):
        metadata_extractor.extract_metadata(str(_ome_tiff(tmp_path, n_z=3, physical_z=None)))


def test_z_stack_ome_tiff_with_z_spacing_keeps_it(tmp_path):
    meta = metadata_extractor.extract_metadata(str(_ome_tiff(tmp_path, n_z=3, physical_z=0.5)))

    assert meta.voxel_size_z_um == pytest.approx(0.5)


def test_z_size_unreadable_keeps_the_z_requirement():
    """An unreadable dimension must not be what relaxes the sampling check."""

    class _NoDims:
        @property
        def dims(self):
            raise RuntimeError("reader could not report dimensions")

    assert metadata_extractor._z_size(_NoDims()) is None


# -------------------------------------------------------------------------- ND2
def _fake_nd2(monkeypatch, *, num_z: int, voxel_z: float):
    class _Reader:
        channels = ["DAPI"]
        num_channels, num_timepoints, num_scenes = 1, 1, 1
        height, width = 64, 64
        scene_names, scene_positions, estimated_well_ids = [], [], []
        time_interval_ms = None
        voxel_size_x_um = voxel_size_y_um = 0.325

        def __init__(self, _url):
            self.num_z = num_z
            self.voxel_size_z_um = voxel_z

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    monkeypatch.setattr(remote_file_utils, "RemoteND2Reader", _Reader)


@pytest.mark.parametrize("reported_z", [0.0, None])
def test_single_plane_nd2_without_z_spacing_is_read_with_z_unknown(monkeypatch, reported_z):
    _fake_nd2(monkeypatch, num_z=1, voxel_z=reported_z)

    meta = metadata_extractor.extract_metadata("/data/plate_single_plane.nd2")

    assert meta.voxel_size_x_um == pytest.approx(0.325)
    assert meta.voxel_size_z_um is None, "0 or None for a single plane means unknown"


def test_z_stack_nd2_without_z_spacing_is_still_refused(monkeypatch):
    _fake_nd2(monkeypatch, num_z=5, voxel_z=0.0)

    with pytest.raises(ValueError, match="Z"):
        metadata_extractor.extract_metadata("/data/plate_stack.nd2")
