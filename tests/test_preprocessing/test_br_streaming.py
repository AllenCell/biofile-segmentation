"""Black-reference and offset subtraction read large stacks lazily and still write the same bytes.

A stack whose output goes through the streaming writer (over
``_BR_STREAM_WRITE_BYTE_BUDGET``) was read whole first; now it is read a plane chunk
at a time, cropped lazily. Below the budget nothing changes. The offset paths wrote
large stacks with one ``imwrite``; streaming them must not change a byte.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.io.tiff_zstack import TiffZStack
from bfs2.preprocessing import black_reference as br

CROP = {"crop_y_min": 3, "crop_y_max": 40, "crop_x_min": 2, "crop_x_max": 31}


def _raw(path: Path, shape=(19, 45, 33), seed=0) -> np.ndarray:
    vol = np.random.default_rng(seed).integers(0, 5000, size=shape).astype(np.uint16)
    tifffile.imwrite(path, vol, compression="zstd", metadata={"axes": "ZYX"})
    return vol


@pytest.fixture
def capped_reads(monkeypatch):
    """Cap every lazy read at the writer's z-chunk and record the reads."""
    reads: list[int] = []
    real = TiffZStack.read_planes

    def capped(self, planes):
        planes = list(planes)
        assert len(planes) <= br._BR_STREAM_WRITE_Z_CHUNK, f"read of {len(planes)} planes"
        reads.append(len(planes))
        return real(self, planes)

    monkeypatch.setattr(TiffZStack, "read_planes", capped)
    monkeypatch.setattr(br, "_BR_STREAM_WRITE_Z_CHUNK", 4)
    return reads


@pytest.mark.unit
@pytest.mark.parametrize("crop", [None, CROP])
def test_br_subtraction_of_a_large_stack_reads_it_lazily_and_writes_the_same_bytes(
    tmp_path, monkeypatch, capped_reads, crop
):
    """Test process_single_file above the streaming budget against the old read-whole + stream write."""
    pytest.importorskip("cv2")
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    raw_file = in_dir / "pos_S0_C0_T0001.tif"
    vol = _raw(raw_file)
    ys = slice(CROP["crop_y_min"], CROP["crop_y_max"]) if crop else slice(None)
    xs = slice(CROP["crop_x_min"], CROP["crop_x_max"]) if crop else slice(None)
    br_img = np.random.default_rng(1).integers(0, 300, size=vol[0][ys, xs].shape).astype(np.uint16)
    monkeypatch.setattr(br, "_BR_STREAM_WRITE_BYTE_BUDGET", 0)

    status, _ = br.process_single_file(
        raw_file, tmp_path / "out", in_dir, {"C0": br_img}, compression="zstd", compress_level=1, crop_region=crop
    )
    assert status == "success"
    assert capped_reads, "the stack was not read lazily"

    # What the previous code did for a stack over the budget: read whole, crop, stream-write.
    ref = tmp_path / "ref.tif"
    br.subtract_black_reference_streaming_write(
        tifffile.imread(raw_file)[:, ys, xs],
        br_img,
        ref,
        bigtiff=True,
        compression="zstd",
        compressionargs={"level": 1},
        metadata={"axes": "ZYX"},
    )
    assert (tmp_path / "out" / raw_file.name).read_bytes() == ref.read_bytes()


@pytest.mark.unit
@pytest.mark.parametrize("crop", [None, CROP])
@pytest.mark.parametrize("channels", [None, {1}])
def test_fixed_offset_of_a_large_stack_writes_the_bytes_of_one_imwrite(
    tmp_path, monkeypatch, capped_reads, crop, channels
):
    """Test apply_fixed_offset_to_tiffs: streamed corrected and cropped-copy outputs equal the old imwrite."""
    pytest.importorskip("cv2")
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    raw_file = in_dir / "pos_S0_C0_T0001.tif"
    _raw(raw_file)
    br.apply_fixed_offset_to_tiffs(
        str(in_dir), str(tmp_path / "ram"), 150, channels_to_correct=channels, crop_region=crop
    )
    monkeypatch.setattr(br, "_BR_STREAM_WRITE_BYTE_BUDGET", 0)
    br.apply_fixed_offset_to_tiffs(
        str(in_dir), str(tmp_path / "lazy"), 150, channels_to_correct=channels, crop_region=crop
    )
    copies_plain = channels is not None and crop is None  # shutil.copy2: no read at all
    assert bool(capped_reads) is not copies_plain
    assert (tmp_path / "lazy" / raw_file.name).read_bytes() == (tmp_path / "ram" / raw_file.name).read_bytes()


@pytest.mark.unit
def test_offset_stage_file_of_a_large_stack_writes_the_bytes_of_one_imwrite(tmp_path, monkeypatch, capped_reads):
    """Test process_single_file_offset (TIFF input) streamed against its imwrite output."""
    pytest.importorskip("cv2")
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    raw_file = in_dir / "pos_S0_C0_T0001.tif"
    _raw(raw_file)
    out = {}
    for name, budget in (("ram", 10**12), ("lazy", 0)):
        monkeypatch.setattr(br, "_BR_STREAM_WRITE_BYTE_BUDGET", budget)
        status, _ = br.process_single_file_offset(raw_file, tmp_path / name, in_dir, 200, compression="zstd")
        assert status == "success"
        out[name] = next((tmp_path / name).rglob("*.tif")).read_bytes()
    assert capped_reads
    assert out["lazy"] == out["ram"]


@pytest.mark.unit
def test_offset_streaming_rejects_an_offset_its_dtype_cannot_hold(tmp_path):
    """Test the streamed offset keeps subtract_pixel_offset_inplace's range check."""
    with pytest.raises(ValueError, match="out of range for dtype uint16"):
        br.subtract_black_reference_streaming_write(np.zeros((5, 4, 4), np.uint16), 70000, tmp_path / "x.tif")


@pytest.mark.unit
def test_raw_stack_reservation_holds_a_whole_stack_or_its_plane_chunks(tmp_path, monkeypatch):
    """Test the per-file host-RAM reservation for a stack read whole and one streamed."""
    raw_file = tmp_path / "pos_S0_C0_T0001.tif"
    vol = _raw(raw_file, shape=(6, 10, 12))
    assert br._raw_stack_reservation(raw_file) == 3 * vol.nbytes
    monkeypatch.setattr(br, "_BR_STREAM_WRITE_BYTE_BUDGET", 0)
    assert br._raw_stack_reservation(raw_file) == 2 * br._BR_STREAM_WRITE_Z_CHUNK * 10 * 12 * 2
    assert br._raw_stack_reservation(tmp_path / "missing.tif") == 0
    # The reservation follows the read path's decision, which is taken on the CROPPED output:
    # a crop that brings the stack under budget is read whole, so the whole stack is reserved.
    monkeypatch.setattr(br, "_BR_STREAM_WRITE_BYTE_BUDGET", 6 * 10 * 12 * 2 - 1)
    small_crop = {"crop_y_min": 0, "crop_y_max": 5, "crop_x_min": 0, "crop_x_max": 12}
    for crop_region, streams in ((None, True), (small_crop, False)):
        stack, lazy = br._open_raw_stack(raw_file, crop_region, br._crop_stack_to_region)
        assert (lazy is not None) is streams
        if lazy is not None:
            lazy.close()
        expected = 2 * br._BR_STREAM_WRITE_Z_CHUNK * 10 * 12 * 2 if streams else 3 * vol.nbytes
        assert br._raw_stack_reservation(raw_file, crop_region) == expected

    reserved: list[int] = []

    class _Budget:
        def reserve(self, nbytes):
            import contextlib

            reserved.append(nbytes)
            return contextlib.nullcontext()

    monkeypatch.setattr(br, "HOST_RAM", _Budget())
    assert br._with_ram_reserved(lambda p, k: (p.name, k), raw_file, 7) == (raw_file.name, 7)
    assert br._with_ram_reserved(lambda p: p.name, raw_file, crop_region=small_crop) == raw_file.name
    assert reserved == [br._raw_stack_reservation(raw_file), 3 * vol.nbytes]
