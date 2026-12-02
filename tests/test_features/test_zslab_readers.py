"""z-slab readers must return exactly the slices of what the whole-volume loaders return."""

from __future__ import annotations

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

from bfs2.features.image_readers import ArrayZSlabSource, MaskReader, RawReader, TiffZSlabSource  # noqa: E402
from bfs2.features.image_utils import load_plain_tiff_zyx  # noqa: E402


def _stack(shape=(9, 20, 24), dtype=np.uint16, seed=0):
    return np.random.default_rng(seed).integers(0, 4000, shape).astype(dtype)


LAYOUTS = {
    "uncompressed": {},
    "zstd": {"compression": "zstd"},
    "zstd, several strips per page": {"compression": "zstd", "rowsperstrip": 3},
    "tiled": {"tile": (16, 16)},
    "imagej": {"imagej": True},
    "bigtiff": {"bigtiff": True},
}


@pytest.mark.unit
@pytest.mark.parametrize("layout", list(LAYOUTS))
@pytest.mark.parametrize("dtype", [np.uint16, np.uint32, np.float32])
def test_tiff_slabs_equal_slices_of_the_whole_read(tmp_path, layout, dtype):
    """Test that every page range equals the same slice of load_plain_tiff_zyx."""
    if layout == "imagej" and dtype == np.uint32:
        pytest.skip("ImageJ hyperstacks cannot hold uint32")
    vol = _stack(dtype=dtype)
    path = tmp_path / "v.tif"
    tifffile.imwrite(path, vol, photometric="minisblack", **LAYOUTS[layout])
    whole = load_plain_tiff_zyx(str(path))
    with TiffZSlabSource.open(str(path), lambda a: a) as src:
        assert src.shape == whole.shape
        for z0, z1 in [(0, 9), (0, 1), (3, 7), (8, 9)]:
            got = src.read(z0, z1)
            assert got.dtype == whole.dtype and np.array_equal(got, whole[z0:z1])
        with pytest.raises(IndexError):
            src.read(5, 10)


@pytest.mark.unit
def test_layouts_that_are_not_one_page_per_plane_are_refused(tmp_path):
    """Test that 2D, RGB and 4D files return None (they are read whole instead)."""
    tifffile.imwrite(tmp_path / "plane.tif", _stack((20, 24)))
    tifffile.imwrite(tmp_path / "rgb.tif", _stack((20, 24, 3), np.uint8), photometric="rgb")
    tifffile.imwrite(tmp_path / "zc.tif", _stack((5, 2, 20, 24)), imagej=True, metadata={"axes": "ZCYX"})
    for name in ("plane.tif", "rgb.tif", "zc.tif"):
        assert TiffZSlabSource.open(str(tmp_path / name), lambda a: a) is None, name


@pytest.mark.unit
def test_mask_reader_slabs_equal_get(tmp_path):
    """Test that a mask's slabs equal get(), including the float -> int32 conversion."""
    for name, vol in (
        ("int_T0001_cp_masks.tif", _stack(dtype=np.uint32)),
        ("flt_T0002_cp_masks.tif", _stack(dtype=np.float32)),
    ):
        tifffile.imwrite(tmp_path / name, vol, photometric="minisblack", compression="zstd")
    reader = MaskReader(str(tmp_path), "*_cp_masks*.tif")
    for t in (1, 2):
        whole = reader.get(t)
        with reader.slab_source(t) as src:
            assert isinstance(src, TiffZSlabSource)
            got = np.concatenate([src.read(z0, min(z0 + 4, 9)) for z0 in range(0, 9, 4)])
        assert got.dtype == whole.dtype and np.array_equal(got, whole)


def _raw_layouts(tmp_path):
    """Directory layouts RawReader resolves differently, each with two channels at t=3."""
    vols = {c: _stack(seed=c + 1) for c in (0, 1)}
    layouts = {}
    d = tmp_path / "per_channel_glob"
    d.mkdir()
    for c, v in vols.items():
        tifffile.imwrite(d / f"img_C{c}_T0003.tif", v, photometric="minisblack", compression="zstd")
    layouts["per-channel glob"] = (RawReader(str(d), "*.tif", "none", 1.0, 99.0), [0, 1])
    d = tmp_path / "placeholder"
    d.mkdir()
    for c, v in vols.items():
        tifffile.imwrite(d / f"img_T003_C{c}.tif", v, photometric="minisblack")
    layouts["{t}/{c} pattern"] = (RawReader(str(d), "img_T{t:03d}_C{c}.tif", "none", 1.0, 99.0), [0, 1])
    d = tmp_path / "single_channel"
    d.mkdir()
    tifffile.imwrite(d / "img_T0003.tif", vols[0], photometric="minisblack")
    layouts["single-channel dir"] = (RawReader(str(d), "*.tif", "none", 1.0, 99.0), [0])
    d = tmp_path / "extra"
    d.mkdir()
    tifffile.imwrite(d / "seg_C7_T0003_megaseg_masks.tif", (vols[1] > 2000).astype(np.uint8))
    layouts["synthetic mask channel"] = (
        RawReader(str(tmp_path / "per_channel_glob"), "*.tif", "percentile", 1.0, 99.0, {7: str(d)}),
        [7],
    )
    layouts["percentile normalisation"] = (
        RawReader(str(tmp_path / "per_channel_glob"), "*.tif", "percentile", 1.0, 99.0),
        [0, 1],
    )
    return layouts


@pytest.mark.unit
def test_raw_reader_slabs_equal_get_channel_for_every_layout(tmp_path):
    """Test that slab_source(t, c) slices equal get_channel(t, c) in every directory layout."""
    for name, (reader, channels) in _raw_layouts(tmp_path).items():
        for c in channels:
            whole = reader.get_channel(3, c)
            with reader.slab_source(3, c) as src:
                streamed = isinstance(src, TiffZSlabSource)
                got = np.concatenate([src.read(z0, min(z0 + 2, 9)) for z0 in range(0, 9, 2)])
            assert got.dtype == whole.dtype == np.float32, name
            assert np.array_equal(got, whole), name
            # Global statistics (percentiles) cannot be applied per slab: read whole.
            assert streamed == (name != "percentile normalisation"), name


@pytest.mark.unit
def test_raw_reader_slab_source_raises_like_get_channel(tmp_path):
    """Test that a missing timepoint raises FileNotFoundError from slab_source too."""
    reader, _ = _raw_layouts(tmp_path)["{t}/{c} pattern"]
    with pytest.raises(FileNotFoundError):
        reader.slab_source(4, 0)


@pytest.mark.unit
def test_array_source_rejects_non_volumes():
    """Test that the in-memory source only takes (Z, Y, X) arrays."""
    with pytest.raises(ValueError, match="Z, Y, X"):
        ArrayZSlabSource(np.zeros((4, 4)))
