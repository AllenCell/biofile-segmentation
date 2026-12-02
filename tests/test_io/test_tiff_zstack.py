"""TiffZStack returns exactly what ``tifffile.imread`` does, decoding only the planes asked for."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.io import tiff_zstack
from bfs2.io.tiff_zstack import TiffZStack, open_tiff_zstack


def _volume(z=7, y=19, x=23, dtype=np.uint16, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 60000, size=(z, y, x)).astype(dtype)


WRITERS = {
    "zstd_bigtiff": lambda p, v: tifffile.imwrite(p, v, bigtiff=True, compression="zstd", metadata={"axes": "ZYX"}),
    "zstd_classic": lambda p, v: tifffile.imwrite(p, v, compression="zstd", compressionargs={"level": 3}),
    "uncompressed": lambda p, v: tifffile.imwrite(p, v, metadata={"axes": "ZYX"}),
    "ome_zstd": lambda p, v: tifffile.imwrite(p, v, ome=True, compression="zstd", metadata={"axes": "ZYX"}),
    "iterator": lambda p, v: _write_iter(p, v),
}


def _write_iter(path, vol):
    with tifffile.TiffWriter(path, bigtiff=True) as tw:
        tw.write(iter(vol), shape=vol.shape, dtype=vol.dtype, compression="zstd", photometric="minisblack")


@pytest.mark.unit
@pytest.mark.parametrize("layout", sorted(WRITERS))
@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.uint8])
def test_tiff_zstack_indexing_matches_imread(tmp_path, layout, dtype):
    """Test that every supported index form returns the same values, dtype and shape as imread()[key]."""
    vol = _volume(dtype=dtype)
    path = tmp_path / f"{layout}.tif"
    WRITERS[layout](path, vol)
    ref = tifffile.imread(path)
    with open_tiff_zstack(path) as stack:
        assert stack.shape == ref.shape == vol.shape
        assert stack.dtype == ref.dtype
        assert len(stack) == vol.shape[0] and stack.ndim == 3 and stack.nbytes == ref.nbytes
        for key in [
            slice(None),
            slice(2, 5),
            slice(None, None, 3),
            slice(5, 1, -2),
            4,
            -1,
            [6, 0, 3, 3],
            np.array([1, 5]),
            (slice(1, 6), slice(None, None, 4), slice(3, 17, 2)),
            (2, slice(4, 9)),
            (np.array([0, 6]), 3),
        ]:
            got = stack[key]
            np.testing.assert_array_equal(got, ref[key], err_msg=f"{layout} {key!r}")
            assert got.dtype == ref.dtype and got.shape == ref[key].shape
        np.testing.assert_array_equal(np.asarray(stack), ref)
        np.testing.assert_array_equal(stack.read(1, 4), ref[1:4])
        np.testing.assert_array_equal(stack.read_rows(2, 5, 3, 11), ref[2:5, 3:11])
        slabs = list(stack.iter_slabs(3))
        assert [(z0, z1) for z0, z1, _ in slabs] == [(0, 3), (3, 6), (6, 7)]
        np.testing.assert_array_equal(np.concatenate([s for _, _, s in slabs]), ref)


@pytest.mark.unit
def test_tiff_zstack_decodes_only_the_requested_pages(tmp_path, monkeypatch):
    """Test that reading a slab of a compressed stack decodes those pages, not the volume."""
    vol = _volume(z=12)
    path = tmp_path / "v.tif"
    WRITERS["zstd_bigtiff"](path, vol)
    keys: list = []
    real = tifffile.TiffFile.asarray

    def spy(self, key=None, **kwargs):
        keys.append(key)
        return real(self, key=key, **kwargs)

    monkeypatch.setattr(tifffile.TiffFile, "asarray", spy)
    with TiffZStack(path) as stack:
        assert stack.paged
        stack[[2, 9]]
        stack[4:7]
    assert keys == [[2, 9], [4, 5, 6]]


@pytest.mark.unit
def test_tiff_zstack_memory_maps_an_uncompressed_stack(tmp_path):
    """Test that an uncompressed contiguous stack is memory-mapped like tifffile.memmap."""
    vol = _volume()
    path = tmp_path / "raw.tif"
    WRITERS["uncompressed"](path, vol)
    with TiffZStack(path) as stack:
        assert isinstance(stack.read(0, 2), np.memmap)


@pytest.mark.unit
@pytest.mark.parametrize("planes", [1, 3])
def test_tiff_zstack_reads_unpaged_layouts_whole(tmp_path, monkeypatch, planes):
    """Test that a single-plane file and an RGB-style <=4-plane page read as (Z, Y, X), decoded on first access only."""
    vol = _volume(z=planes)
    path = tmp_path / "small.tif"
    tifffile.imwrite(path, vol if planes > 1 else vol[0], compression="zstd")
    ref = tifffile.imread(path)
    ref = ref[np.newaxis] if ref.ndim == 2 else ref
    decodes: list[int] = []
    real_asarray = tifffile.TiffFile.asarray
    monkeypatch.setattr(
        tifffile.TiffFile, "asarray", lambda self, *a, **k: decodes.append(1) or real_asarray(self, *a, **k)
    )
    with TiffZStack(path) as stack:
        assert stack.shape == ref.shape and stack.paged is (planes == 1)
        assert decodes == [], "opening an unpaged stack decoded it"
        np.testing.assert_array_equal(stack[:], ref)
        np.testing.assert_array_equal(stack[[0]], ref[[0]])


@pytest.mark.unit
def test_tiff_zstack_rejects_a_hyperstack(tmp_path):
    """Test that a TZCYX hyperstack is not mistaken for a stack of its pages."""
    data = np.zeros((2, 3, 2, 8, 9), dtype=np.uint16)
    path = tmp_path / "hyper.tif"
    tifffile.imwrite(path, data, imagej=True, metadata={"axes": "TZCYX"})
    with pytest.raises(ValueError, match="not a \\(Z, Y, X\\) stack"):
        TiffZStack(path)


@pytest.mark.unit
def test_tiff_zstack_index_errors(tmp_path):
    """Test that out-of-range planes and unsupported keys raise instead of returning wrong data."""
    path = tmp_path / "v.tif"
    WRITERS["zstd_bigtiff"](path, _volume())
    with TiffZStack(path) as stack:
        with pytest.raises(IndexError):
            stack[7]
        with pytest.raises(IndexError):
            stack[[0, 9]]
        with pytest.raises(IndexError):
            stack[..., 0]
        with pytest.raises(IndexError):
            stack[0, 0, 0, 0]


@pytest.mark.unit
def test_tiff_zstack_module_imports_only_numpy_tifffile_and_stdlib():
    """Test that the CP3 runner can load this file by path (no bfs2 imports)."""
    tree = ast.parse(Path(tiff_zstack.__file__).read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots <= {"__future__", "os", "threading", "typing", "numpy", "tifffile", "zarr"}, roots


@pytest.mark.unit
def test_tiff_zstack_crop_view_matches_imread_crop(tmp_path):
    """Test that a lazy y/x crop indexes like imread()[:, y, x] and reports the cropped shape."""
    vol = _volume(z=9, y=30, x=26)
    path = tmp_path / "v.tif"
    WRITERS["zstd_bigtiff"](path, vol)
    ref = tifffile.imread(path)[:, 4:21, 3:19]
    with TiffZStack(path) as stack:
        view = stack.crop_yx(slice(4, 21), slice(3, 19))
        assert view.shape == ref.shape and view.nbytes == ref.nbytes and len(view) == 9
        for key in [slice(None), slice(2, 7), 3, [8, 1], (slice(1, 4), slice(2, 9)), (5, slice(None, None, 2))]:
            np.testing.assert_array_equal(view[key], ref[key], err_msg=repr(key))
        np.testing.assert_array_equal(view.read(2, 5), ref[2:5])
        np.testing.assert_array_equal(np.asarray(view), ref)
