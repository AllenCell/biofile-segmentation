"""ZSlabSource: a volume read a z-range at a time, indexed like the array it stands for."""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.io.zslab_source import ZSlabSource, as_zslab_source, dask_zslab_source, reader_zslab_source


def _vol(shape=(11, 9, 7)) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 60000, size=shape).astype(np.uint16)


def _counting_source(vol: np.ndarray, reads: list) -> ZSlabSource:
    def read(z0: int, z1: int) -> np.ndarray:
        reads.append((z0, z1))
        return vol[z0:z1].copy()

    return ZSlabSource(read, vol.shape, vol.dtype)


@pytest.mark.unit
def test_indexing_a_source_returns_what_indexing_the_array_returns():
    """Test int, slice, stepped, negative and tuple keys against NumPy indexing."""
    vol = _vol()
    src = as_zslab_source(vol)
    keys = [
        3,
        -1,
        slice(None),
        slice(2, 9),
        slice(1, 10, 3),
        slice(9, 1, -2),
        slice(5, 5),
        (4, slice(1, 6)),
        (2, 3, 4),
        (slice(0, 11, 4), slice(None, None, 2), slice(1, None, 3)),
        (slice(2, 8), 5),
        (slice(3, 3), slice(None, None, 8)),
    ]
    for key in keys:
        np.testing.assert_array_equal(src[key], vol[key], err_msg=repr(key))
    np.testing.assert_array_equal(src.read_planes([7, 2, 3, 4, 9]), vol[[7, 2, 3, 4, 9]])
    with pytest.raises(IndexError):
        src[11]
    with pytest.raises(TypeError, match="int or a slice"):
        src[[1, 2]]


@pytest.mark.unit
def test_a_subsampled_key_reads_one_plane_at_a_time():
    """Test that vol[a:b, ::8, ::8] never asks the reader for more than one plane."""
    vol = _vol((20, 16, 16))
    reads: list = []
    src = _counting_source(vol, reads)
    np.testing.assert_array_equal(src[2:15, ::8, ::8], vol[2:15, ::8, ::8])
    assert reads and all(z1 - z0 == 1 for z0, z1 in reads)


@pytest.mark.unit
def test_crop_map_and_slabs_read_lazily_and_compose():
    """Test crop/crop_yx/map/iter_slabs against the same operations on the array."""
    vol = _vol((13, 10, 12))
    reads: list = []
    src = _counting_source(vol, reads)
    cropped = src.crop(slice(2, 11), slice(1, 8), slice(3, 12)).map(lambda p: p // 2)
    assert reads == []  # building views reads nothing
    assert cropped.shape == (9, 7, 9)
    got = np.concatenate([planes for _, _, planes in cropped.iter_slabs(4)])
    np.testing.assert_array_equal(got, vol[2:11, 1:8, 3:12] // 2)
    assert max(z1 - z0 for z0, z1 in reads) <= 4
    np.testing.assert_array_equal(src.crop_yx(slice(2, 5), slice(None)).read(0, 13), vol[:, 2:5])
    with pytest.raises(ValueError, match="unit-step"):
        src.crop(slice(0, 10, 2))


@pytest.mark.unit
def test_a_source_refuses_to_be_read_whole_and_checks_what_the_reader_returns():
    """Test np.asarray raises, and a reader returning the wrong shape or dtype fails at the read."""
    vol = _vol()
    with pytest.raises(TypeError, match="refusing to read a whole"):
        np.asarray(as_zslab_source(vol))
    wrong_shape = ZSlabSource(lambda z0, z1: vol[z0 : z1 + 1], vol.shape, vol.dtype)
    with pytest.raises(ValueError, match="expected"):
        wrong_shape.read(0, 2)
    wrong_dtype = ZSlabSource(lambda z0, z1: vol[z0:z1].astype(np.int32), vol.shape, vol.dtype)
    with pytest.raises(ValueError, match="expected"):
        wrong_dtype.read(0, 2)
    with pytest.raises(ValueError, match="Z, Y, X"):
        ZSlabSource(lambda z0, z1: vol, (3, 4), vol.dtype)
    assert as_zslab_source(vol).read(9, 30).shape == (2, 9, 7)  # clamped like a slice


@pytest.mark.unit
def test_reader_and_dask_sources_read_the_requested_planes():
    """Test the ND2/CZI reader adapter (crop relative to the scene) and the dask adapter."""
    da = pytest.importorskip("dask.array")
    vol = _vol((9, 6, 5))

    class Reader:
        num_z, dtype = vol.shape[0], vol.dtype
        calls: list = []

        def scene_shape(self, s):
            return vol.shape[1:]

        def read_zstack(self, t, c, s, crop, max_workers=None):
            self.calls.append((t, c, s, crop, max_workers))
            z0, z1, y0, y1, x0, x1 = crop
            return vol[z0:z1, y0:y1, x0:x1]

    reader = Reader()
    src = reader_zslab_source(reader, t=2, c=1, s=3, max_workers=4)
    np.testing.assert_array_equal(src.read(3, 7), vol[3:7])
    assert reader.calls == [(2, 1, 3, (3, 7, 0, 6, 0, 5), 4)]

    lazy = dask_zslab_source(da.from_array(vol, chunks=(2, -1, -1)))
    np.testing.assert_array_equal(lazy.read(1, 8), vol[1:8])
    with pytest.raises(ValueError, match="Z, Y, X"):
        dask_zslab_source(da.zeros((2, 3)))
