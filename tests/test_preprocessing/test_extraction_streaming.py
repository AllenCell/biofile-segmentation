"""Raw extraction corrects stacks at ~2 B/voxel and streams stacks too large to hold.

The offset/black-reference correction is per voxel, so a slab-by-slab int32
correction must equal the whole-stack int32 path bit for bit; and a stack read,
corrected and written in z-slabs must produce the same TIFF bytes as one read and
written whole.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.preprocessing import raw_extraction as rx


def _whole_stack_correction(z_stack: np.ndarray, correction) -> np.ndarray:
    """The whole-stack int32 path the slab correction replaced, verbatim."""
    z_stack_32 = z_stack.astype(np.int32)
    z_stack_32 -= correction
    np.clip(z_stack_32, 0, 65535, out=z_stack_32)
    return z_stack_32.astype(np.uint16)


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [np.uint16, np.uint8, np.int32])
def test_slab_correction_equals_the_whole_stack_int32_path(dtype):
    """Test offsets (positive, zero, negative) and 2-D/3-D black references against the old formula."""
    rng = np.random.default_rng(1)
    for shape in [(1, 7, 9), (17, 13, 11), (33, 5, 6)]:
        hi = 255 if dtype is np.uint8 else 65535
        stack = rng.integers(0, hi + 1, size=shape).astype(dtype)
        corrections = [0, 100, 70000, -500, rng.integers(0, 3000, size=shape[1:]).astype(np.uint16)]
        corrections += [rng.integers(0, 3000, size=shape).astype(np.uint16), rng.integers(-50, 50, size=shape[1:])]
        for corr in corrections:
            expected = _whole_stack_correction(stack, corr)
            got = rx._correct_zstack(stack.copy(), corr)
            assert got.dtype == np.uint16
            np.testing.assert_array_equal(got, expected)


@pytest.mark.unit
def test_slab_correction_refuses_a_float_reference_like_the_whole_stack_path():
    """Test that a float black reference raises the same casting error as before."""
    stack = np.ones((4, 3, 3), dtype=np.uint16)
    with pytest.raises(TypeError, match="Cannot cast ufunc 'subtract' output"):
        _whole_stack_correction(stack, np.ones((3, 3)))
    with pytest.raises(TypeError, match="Cannot cast ufunc 'subtract' output"):
        rx._correct_zstack(stack, np.ones((3, 3)))


class _FakeReader:
    """Stands in for RemoteND2Reader/CZIReader: a (C, Z, Y, X) acquisition with crop-aware reads."""

    data: np.ndarray = np.zeros((1, 1, 1, 1), dtype=np.uint16)
    reads: list = []

    def __init__(self, *_args, **_kwargs) -> None:
        self.num_z = self.data.shape[1]
        self.height = self.data.shape[2]
        self.width = self.data.shape[3]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def _crop(self, c, crop):
        vol = self.data[c]
        if crop is not None:
            z0, z1, y0, y1, x0, x1 = crop
            vol = vol[z0:z1, y0:y1, x0:x1]
        _FakeReader.reads.append(vol.shape[0])
        return np.array(vol)

    def read_zstack(self, t=0, c=0, s=0, max_workers=1, crop=None):
        return self._crop(c, crop)

    def read_zstack_multichannel(self, t, channels, s=0, max_workers=1, crop=None):
        return {c: self._crop(c, crop) for c in channels}


def _acquisition(shape=(2, 23, 31, 29)) -> np.ndarray:
    rng = np.random.default_rng(2)
    return rng.integers(0, 6000, size=shape).astype(np.uint16)


def _extract(tmp_path: Path, name: str, monkeypatch, *, stream_planes, multi, crop, offset, br, reader=None):
    monkeypatch.setattr(rx, "RemoteND2Reader", reader or _FakeReader)
    out = tmp_path / name
    common = {
        "raw_path_str": str(tmp_path / "acq.nd2"),
        "raw_path_stem": "acq",
        "output_dir": out,
        "scene_idx": 0,
        "tp": 0,
        "num_scenes": 1,
        "crop_enabled": crop is not None,
        "crop_params": crop or {},
        "apply_offset": offset,
        "br_image": br,
        "skip_if_exists": False,
        "stream_planes": stream_planes,
    }
    if multi:
        rx._extract_multi_channel_timepoint(channels=[0, 1], **common)
    else:
        rx._extract_single_channel_timepoint(ch=1, **common)
    return {p.name: p.read_bytes() for p in sorted(out.rglob("*.tif"))}


CROP = {"z_start": 2, "z_end": 21, "y_start": 3, "y_end": 30, "x_start": 1, "x_end": 25}


@pytest.mark.unit
@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("crop", [None, CROP])
@pytest.mark.parametrize("correction", ["none", "offset", "br"])
@pytest.mark.parametrize("planes", [1, 4, 7])
def test_streamed_extraction_writes_the_bytes_of_the_whole_stack(
    tmp_path, monkeypatch, multi, crop, correction, planes
):
    """Test that z-slab reads, corrections and writes produce byte-identical stacks."""
    _FakeReader.data = _acquisition()
    offset = 120 if correction == "offset" else None
    br = None
    if correction == "br":
        rng = np.random.default_rng(3)
        ys = slice(CROP["y_start"], CROP["y_end"]) if crop else slice(None)
        xs = slice(CROP["x_start"], CROP["x_end"]) if crop else slice(None)
        br = {c: rng.integers(0, 400, size=(31, 29)).astype(np.uint16)[ys, xs] for c in (0, 1)}
    ref = _extract(tmp_path, "whole", monkeypatch, stream_planes=None, multi=multi, crop=crop, offset=offset, br=br)
    _FakeReader.reads = []
    got = _extract(tmp_path, "slabs", monkeypatch, stream_planes=planes, multi=multi, crop=crop, offset=offset, br=br)
    assert max(_FakeReader.reads) <= planes, "a slab read more planes than asked"
    assert got.keys() == ref.keys() and len(ref) == (2 if multi else 1)
    for name in ref:
        assert got[name] == ref[name], name
        assert not list((tmp_path / "slabs").rglob(".*partial")), "partial file left behind"


class _SceneReader(_FakeReader):
    """A multi-scene CZI stand-in: the reader's frame is larger than the scene being read."""

    def __init__(self, *_args, **_kwargs) -> None:
        super().__init__()
        self.height += 9
        self.width += 5

    def scene_shape(self, s: int = 0) -> tuple[int, int]:
        return self.data.shape[2], self.data.shape[3]


@pytest.mark.unit
@pytest.mark.parametrize("multi", [False, True])
def test_streamed_extraction_uses_the_scene_shape_not_the_reader_frame(tmp_path, monkeypatch, multi):
    """Test that an uncropped streamed scene is sized by scene_shape, as the whole-stack read is."""
    _FakeReader.data = _acquisition()
    kw = {"multi": multi, "crop": None, "offset": None, "br": None, "reader": _SceneReader}
    ref = _extract(tmp_path, "whole", monkeypatch, stream_planes=None, **kw)
    got = _extract(tmp_path, "slabs", monkeypatch, stream_planes=4, **kw)
    assert got == ref and len(ref) == (2 if multi else 1)


@pytest.mark.unit
def test_streamed_extraction_falls_back_for_an_incomplete_crop_box(tmp_path, monkeypatch):
    """Test that a crop box missing its ends is read whole (the old path's behaviour) instead of guessed."""
    _FakeReader.data = _acquisition()
    assert not rx._extract_streamed(
        str(tmp_path / "acq.nd2"), {0: tmp_path / "x.tif"}, 0, 0, 1, True, {"z_start": 1}, None, None, True, 1, 4
    )


@pytest.mark.unit
def test_a_failed_stream_leaves_no_file_under_the_final_name(tmp_path):
    """Test that a sink that fails mid-stack removes its partial file and raises."""
    sink = rx._PlaneSink(tmp_path / "out.tif", (6, 4, 4))
    sink.push(np.zeros((2, 4, 4), dtype=np.uint16))
    sink.push(np.zeros((2, 5, 5), dtype=np.uint16))  # wrong plane shape: the writer fails
    with pytest.raises(RuntimeError, match="writing out.tif failed"):
        sink.close()
    assert not (tmp_path / "out.tif").exists() and not list(tmp_path.glob(".*partial"))


@pytest.mark.unit
def test_extraction_streams_only_stacks_that_do_not_fit_whole():
    """Test the decision: two stacks per task within the budget read whole; beyond it, slabs sized to it."""
    plane = 100 * 100 * 2
    args = {"height": 100, "width": 100, "num_z": 50, "num_channels": 1, "read_workers": 2}
    fits = int(2 * plane * 50 / rx.HOST_RAM_SAFE_FRACTION) + 10
    assert rx._extraction_stream_planes(available_bytes=fits, **args) is None
    planes = rx._extraction_stream_planes(available_bytes=fits // 4, **args)
    assert planes is not None and 1 <= planes < 50
    assert rx._extraction_stream_planes(available_bytes=1, **{**args, "num_z": 4}) is None  # too shallow


class _FakeBioImage:
    """Stands in for bioio.BioImage over a (C, Z, Y, X) acquisition, returning dask arrays."""

    data: np.ndarray = np.zeros((1, 1, 1, 1), dtype=np.uint16)

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def set_scene(self, _scene) -> None:
        pass

    def get_image_dask_data(self, _order, C=0, T=0):
        import dask.array as da

        return da.from_array(self.data[C], chunks=(3, -1, -1))


@pytest.mark.unit
@pytest.mark.parametrize("crop", [None, CROP])
def test_streamed_bioio_extraction_writes_the_bytes_of_the_whole_stack(tmp_path, monkeypatch, crop):
    """Test the BioImage (dask) reader path: slab slices of the lazy array give the same file."""
    pytest.importorskip("dask.array")
    _FakeBioImage.data = _acquisition()
    monkeypatch.setattr(rx, "BioImage", _FakeBioImage)
    files = {}
    for name, planes in (("whole", None), ("slabs", 4)):
        out = tmp_path / name
        rx._extract_single_channel_timepoint(
            raw_path_str=str(tmp_path / "acq.tif"),
            raw_path_stem="acq",
            output_dir=out,
            scene_idx=0,
            ch=1,
            tp=0,
            num_scenes=1,
            crop_enabled=crop is not None,
            crop_params=crop or {},
            apply_offset=50,
            br_image=None,
            skip_if_exists=False,
            stream_planes=planes,
        )
        files[name] = {p.name: p.read_bytes() for p in out.rglob("*.tif")}
    assert files["slabs"] == files["whole"] and len(files["whole"]) == 1


@pytest.mark.unit
@pytest.mark.parametrize("multi", [False, True])
def test_streamed_extraction_rewrites_a_partial_existing_output(tmp_path, monkeypatch, multi):
    """Test that skip-if-exists on the streamed path rejects a stack a failed write left behind."""
    _FakeReader.data = _acquisition()
    ref = _extract(tmp_path, "whole", monkeypatch, stream_planes=None, multi=multi, crop=None, offset=120, br=None)
    out = tmp_path / "slabs" / "acq_S0"
    out.mkdir(parents=True)
    name = sorted(ref)[-1]
    vol = tifffile.imread(next((tmp_path / "whole").rglob(name)))

    def planes():
        for z in range(vol.shape[0]):
            if z == 3:
                raise RuntimeError("write died")
            yield vol[z]

    with pytest.raises(RuntimeError), tifffile.TiffWriter(out / name) as tw:
        tw.write(planes(), shape=vol.shape, dtype=vol.dtype, compression="zstd")
    monkeypatch.setattr(rx, "RemoteND2Reader", _FakeReader)
    common = {
        "raw_path_str": str(tmp_path / "acq.nd2"),
        "raw_path_stem": "acq",
        "output_dir": tmp_path / "slabs",
        "scene_idx": 0,
        "tp": 0,
        "num_scenes": 1,
        "crop_enabled": False,
        "crop_params": {},
        "apply_offset": 120,
        "br_image": None,
        "skip_if_exists": True,
        "stream_planes": 4,
    }
    if multi:
        rx._extract_multi_channel_timepoint(channels=[0, 1], **common)
    else:
        rx._extract_single_channel_timepoint(ch=1, **common)
    assert (out / name).read_bytes() == ref[name]
