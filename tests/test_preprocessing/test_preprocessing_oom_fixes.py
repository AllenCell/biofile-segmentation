"""Focused tests for preprocessing OOM/correctness fixes.

Covers:
- ISSUE 5a: ``_percentiles_multi_chunked`` z-chunked CPU path correctness.
- ISSUE 5b: ``apply_and_write_full`` / ``_async`` auto-delegate large volumes
  to the streaming writer.
- ISSUE 5c: non-inplace ``subtract_black_reference`` / ``subtract_pixel_offset``
  delegate to the cv2 inplace variants and match the old float32 results.
- ISSUE 9: ``apply_crop_to_volume`` 4D ``axis_order`` disambiguation.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest


# --------------------------------------------------------------------------- #
# ISSUE 5a: percentiles chunked CPU path                                       #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_percentiles_multi_chunked_cpu_matches_global_percentile():
    """Test that the chunked per-slice percentiles equal a direct per-slice calc."""
    from bfs2.preprocessing.z_attenuation import _percentiles_multi_chunked

    rng = np.random.default_rng(0)
    arr = (rng.random((20, 12, 12)) * 1000).astype(np.float32)
    qs = [5.0, 50.0, 95.0]

    out = _percentiles_multi_chunked(arr, qs, use_gpu=False, xy_stride=1, z_chunk=8)

    assert out.shape == (len(qs), arr.shape[0])
    expected = np.stack([np.percentile(arr.reshape(arr.shape[0], -1), q, axis=1) for q in qs]).astype(np.float32)
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-3)


@pytest.mark.unit
@pytest.mark.parametrize("xy_stride", [1, 2, 3])
@pytest.mark.parametrize("z_chunk", [1, 4, 8, 64])
def test_percentiles_multi_chunked_cpu_matches_full_f32_volume(xy_stride, z_chunk):
    """Test the chunked CPU path equals np.percentile on the full-f32 volume.

    The old implementation upcast the entire volume to float32 before
    striding/chunking; the chunked path must reproduce it exactly for every
    qs/xy_stride/z_chunk combination (uint16 input exercises the upcast).
    """
    from bfs2.preprocessing.z_attenuation import _percentiles_multi_chunked

    rng = np.random.default_rng(7)
    arr = (rng.random((13, 15, 17)) * 4000).astype(np.uint16)
    qs = [1.0, 25.0, 50.0, 75.0, 99.0]

    out = _percentiles_multi_chunked(arr, qs, use_gpu=False, xy_stride=xy_stride, z_chunk=z_chunk)

    # Reference: the pre-fix behavior — full volume upcast to f32, then strided.
    a = np.asarray(arr, dtype=np.float32)[:, ::xy_stride, ::xy_stride]
    expected = np.percentile(a.reshape(a.shape[0], -1), qs, axis=1).astype(np.float32)

    assert out.shape == (len(qs), arr.shape[0])
    np.testing.assert_array_equal(out, expected)


@pytest.mark.unit
def test_percentiles_multi_chunked_cpu_chunk_invariant():
    """Test that the result is identical regardless of z_chunk size."""
    from bfs2.preprocessing.z_attenuation import _percentiles_multi_chunked

    rng = np.random.default_rng(1)
    arr = (rng.random((17, 8, 8)) * 500).astype(np.float32)
    qs = [10.0, 90.0]

    a = _percentiles_multi_chunked(arr, qs, use_gpu=False, xy_stride=1, z_chunk=4)
    b = _percentiles_multi_chunked(arr, qs, use_gpu=False, xy_stride=1, z_chunk=64)
    np.testing.assert_array_equal(a, b)


# --------------------------------------------------------------------------- #
# ISSUE 5b: auto-delegation to streaming writer for large volumes             #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_should_stream_apply_threshold():
    """Test that volumes over the float32 working-set budget select streaming."""
    from bfs2.preprocessing import z_attenuation

    small = np.zeros((4, 16, 16), dtype=np.uint16)
    assert z_attenuation._should_stream_apply(small) is False

    class _Big:
        nbytes = z_attenuation._FULL_APPLY_BYTE_BUDGET  # *4 > budget

    assert z_attenuation._should_stream_apply(_Big()) is True


@pytest.mark.unit
def test_apply_and_write_full_delegates_large_volume(tmp_path):
    """Test that a large volume routes apply_and_write_full to the streaming writer."""
    from bfs2.preprocessing import z_attenuation

    vol = np.zeros((4, 8, 8), dtype=np.uint16)
    info = {
        "bg": np.zeros(4, np.float32),
        "gain_z": np.ones(4, np.float32),
    }
    out_path = Path(tmp_path) / "out.tif"

    with (
        patch.object(z_attenuation, "_should_stream_apply", return_value=True),
        patch.object(z_attenuation, "apply_and_write_streaming") as mock_stream,
    ):
        z_attenuation.apply_and_write_full(vol, info, 1.0, False, 1.0, out_path, False)

    mock_stream.assert_called_once()


@pytest.mark.unit
def test_apply_and_write_full_small_volume_not_delegated(tmp_path):
    """Test that a small volume writes directly without delegating to streaming."""
    from bfs2.preprocessing import z_attenuation

    vol = np.full((3, 8, 8), 100, dtype=np.uint16)
    info = {
        "bg": np.zeros(3, np.float32),
        "gain_z": np.ones(3, np.float32),
    }
    out_path = Path(tmp_path) / "out.tif"

    with patch.object(z_attenuation, "apply_and_write_streaming") as mock_stream:
        z_attenuation.apply_and_write_full(vol, info, 1.0, False, 1.0, out_path, False)

    mock_stream.assert_not_called()
    assert out_path.exists()


@pytest.mark.unit
@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("z_apply_chunk", [1, 3, 64])
def test_apply_and_write_streaming_roundtrip_matches_full(tmp_path, compress, z_apply_chunk):
    """Test the streamed TIFF reads back as the FULL volume, pixel-identical.

    Regression test: each chunked ``tw.write`` used to create its own shaped
    TIFF series, so ``imread()`` silently returned only the first
    ``z_apply_chunk`` slices of a large streamed volume.
    """
    from tifffile import imread

    from bfs2.preprocessing import z_attenuation

    rng = np.random.default_rng(21)
    vol = (rng.random((7, 12, 10)) * 3000).astype(np.uint16)
    info = {
        "bg": np.full(7, 40.0, np.float32),
        "gain_z": np.linspace(1.0, 2.0, 7).astype(np.float32),
    }

    full_path = Path(tmp_path) / "full.tif"
    stream_path = Path(tmp_path) / "stream.tif"
    z_attenuation.apply_and_write_full(vol, info, 1.1, False, 0.8, full_path, compress)
    z_attenuation.apply_and_write_streaming(vol, info, 1.1, False, z_apply_chunk, 0.8, stream_path, compress)

    streamed = imread(str(stream_path))
    assert streamed.shape == vol.shape
    np.testing.assert_array_equal(streamed, imread(str(full_path)))


@pytest.mark.unit
def test_apply_and_write_full_delegated_output_reads_back_complete(tmp_path):
    """Test that the auto-delegated streaming output is a fully-readable file."""
    from tifffile import imread

    from bfs2.preprocessing import z_attenuation

    rng = np.random.default_rng(22)
    vol = (rng.random((9, 10, 10)) * 2000).astype(np.uint16)
    info = {
        "bg": np.zeros(9, np.float32),
        "gain_z": np.ones(9, np.float32),
    }
    out_path = Path(tmp_path) / "out.tif"

    # Force the small test volume over the streaming budget so the real
    # delegation path (not a mock) writes the file in multiple z-chunks.
    with patch.object(z_attenuation, "_FULL_APPLY_BYTE_BUDGET", 1):
        z_attenuation.apply_and_write_full(vol, info, 1.0, False, 1.0, out_path, False, z_apply_chunk=4)

    arr = imread(str(out_path))
    assert arr.shape == vol.shape
    np.testing.assert_array_equal(arr, vol)


def _oblique_info(z: int) -> dict:
    """Minimal oblique-fit info dict for the apply-and-write helpers."""
    return {
        "bg": np.full(z, 80.0, np.float32),
        "oblique_alpha": -0.02,
        "oblique_beta": -4.5,
        "oblique_m_x": 0.3,
        "oblique_m_y": -0.1,
        "oblique_target": 120.0,
        "oblique_max_gain": 6.0,
        "oblique_boost_only_z": False,
    }


@pytest.mark.unit
def test_apply_and_write_oblique_full_delegates_large_volume(tmp_path):
    """Test that a large volume routes the oblique apply to its streaming writer."""
    from bfs2.preprocessing import z_attenuation

    vol = (np.arange(4 * 8 * 8).reshape(4, 8, 8) % 1000).astype(np.uint16)
    out_path = Path(tmp_path) / "out.tif"

    with (
        patch.object(z_attenuation, "_should_stream_apply", return_value=True),
        patch.object(z_attenuation, "apply_and_write_oblique_streaming") as mock_stream,
    ):
        z_attenuation.apply_and_write_oblique_full(vol, _oblique_info(4), 1.0, 1.0, out_path, False)

    mock_stream.assert_called_once()


@pytest.mark.unit
@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("z_apply_chunk", [1, 3, 64])
def test_apply_and_write_oblique_streaming_matches_full(tmp_path, compress, z_apply_chunk):
    """Test that the streaming oblique writer produces pixel-identical output."""
    from tifffile import imread

    from bfs2.preprocessing import z_attenuation

    rng = np.random.default_rng(11)
    vol = (rng.random((7, 12, 10)) * 3000).astype(np.uint16)
    info = _oblique_info(7)

    full_path = Path(tmp_path) / "full.tif"
    stream_path = Path(tmp_path) / "stream.tif"
    z_attenuation.apply_and_write_oblique_full(vol, info, 1.2, 0.9, full_path, compress)
    z_attenuation.apply_and_write_oblique_streaming(
        vol, info, 1.2, 0.9, stream_path, compress, z_apply_chunk=z_apply_chunk
    )

    streamed = imread(str(stream_path))
    assert streamed.shape == vol.shape
    np.testing.assert_array_equal(streamed, imread(str(full_path)))


# --------------------------------------------------------------------------- #
# ISSUE 5c: non-inplace subtraction delegates and matches old float32 results  #
# --------------------------------------------------------------------------- #
def _old_subtract_black_reference(raw_stack, br_image):
    dt = raw_stack.dtype
    rf = raw_stack.astype(np.float32)
    bf = br_image.astype(np.float32)
    sub = rf - bf[np.newaxis, :, :]
    mx = np.iinfo(dt).max if np.issubdtype(dt, np.integer) else sub.max()
    return np.clip(sub, 0, mx).astype(dt)


def _old_subtract_pixel_offset(raw_stack, offset_value):
    dt = raw_stack.dtype
    rf = raw_stack.astype(np.float32)
    corrected = rf - float(offset_value)
    mx = np.iinfo(dt).max if np.issubdtype(dt, np.integer) else corrected.max()
    return np.clip(corrected, 0, mx).astype(dt)


@pytest.mark.unit
def test_subtract_black_reference_matches_old_float_path():
    """Test that delegated subtract_black_reference equals the old float32 clip."""
    from bfs2.preprocessing.black_reference import subtract_black_reference

    rng = np.random.default_rng(2)
    raw = (rng.random((6, 16, 16)) * 1000).astype(np.uint16)
    br = (rng.random((16, 16)) * 600).astype(np.uint16)

    result = subtract_black_reference(raw, br)
    expected = _old_subtract_black_reference(raw, br)

    assert result.dtype == raw.dtype
    np.testing.assert_array_equal(result, expected)


@pytest.mark.unit
def test_subtract_pixel_offset_matches_old_float_path():
    """Test that delegated subtract_pixel_offset equals the old float32 clip."""
    from bfs2.preprocessing.black_reference import subtract_pixel_offset

    rng = np.random.default_rng(3)
    raw = (rng.random((5, 12, 12)) * 300).astype(np.uint16)

    # offset both below and above values to exercise saturation
    for offset in (50, 500):
        result = subtract_pixel_offset(raw, offset)
        expected = _old_subtract_pixel_offset(raw, offset)
        assert result.dtype == raw.dtype
        np.testing.assert_array_equal(result, expected)


@pytest.mark.unit
def test_subtract_pixel_offset_inplace_4d_matches_3d_slices():
    """Test that the 4D inplace offset path matches per-(T,Z) 3D subtraction."""
    from bfs2.preprocessing.black_reference import subtract_pixel_offset_inplace

    rng = np.random.default_rng(4)
    raw4d = (rng.random((3, 4, 10, 10)) * 200).astype(np.uint16)
    original = raw4d.copy()

    out4d = subtract_pixel_offset_inplace(raw4d, 75)

    # Input must be untouched (results write to a fresh out buffer), so the
    # per-slice expected is computed from the unmodified input.
    np.testing.assert_array_equal(raw4d, original)
    expected = np.empty_like(original)
    for t in range(original.shape[0]):
        expected[t] = subtract_pixel_offset_inplace(original[t], 75)
    np.testing.assert_array_equal(out4d, expected)


@pytest.mark.unit
def test_subtract_pixel_offset_inplace_rejects_out_of_range_offset():
    """Test that an offset outside the dtype range raises a clear ValueError."""
    from bfs2.preprocessing.black_reference import subtract_pixel_offset_inplace

    raw = np.zeros((2, 4, 4), dtype=np.uint16)
    with pytest.raises(ValueError, match="out of range"):
        subtract_pixel_offset_inplace(raw, 70000)


# --------------------------------------------------------------------------- #
# ISSUE 9: 4D crop axis_order disambiguation                                   #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_apply_crop_to_volume_4d_axis_order_tzyx_crops_z_axis():
    """Test that axis_order='TZYX' crops the Z axis of a short timelapse."""
    from bfs2.preprocessing.crop import apply_crop_to_volume

    # Short timelapse (T=5 < 10) would be misread as (Z, C, Y, X) by the heuristic.
    vol = np.arange(5 * 20 * 16 * 16).reshape(5, 20, 16, 16).astype(np.uint16)
    coords = (4, 12, 2, 14, 3, 13)  # z 4:12, y 2:14, x 3:13

    cropped = apply_crop_to_volume(vol, coords, axis_order="TZYX")

    assert cropped.shape == (5, 8, 12, 10)
    np.testing.assert_array_equal(cropped, vol[:, 4:12, 2:14, 3:13])


@pytest.mark.unit
def test_apply_crop_to_volume_4d_axis_order_zcyx_crops_z_axis():
    """Test that axis_order='ZCYX' crops the leading Z axis and keeps channels."""
    from bfs2.preprocessing.crop import apply_crop_to_volume

    vol = np.arange(20 * 3 * 16 * 16).reshape(20, 3, 16, 16).astype(np.uint16)
    coords = (4, 12, 2, 14, 3, 13)

    cropped = apply_crop_to_volume(vol, coords, axis_order="ZCYX")

    assert cropped.shape == (8, 3, 12, 10)
    np.testing.assert_array_equal(cropped, vol[4:12, :, 2:14, 3:13])


@pytest.mark.unit
def test_apply_crop_to_volume_4d_ambiguous_without_axis_order_raises():
    """Ambiguous 4D input (shape[1] < 10) now raises instead of guessing.

    The old behavior silently treated a small second axis as (Z, C, Y, X),
    which mis-cropped short timelapses (T, Z, Y, X) on the time axis. The
    ambiguous path now requires an explicit axis_order.
    """
    from bfs2.preprocessing.crop import apply_crop_to_volume

    coords = (4, 12, 2, 14, 3, 13)

    # second dim < 10 -> ambiguous (could be channels or short-timelapse z-axis)
    vol_ambiguous = np.zeros((20, 3, 16, 16), dtype=np.uint16)
    with pytest.raises(ValueError, match="axis_order"):
        apply_crop_to_volume(vol_ambiguous, coords)


@pytest.mark.unit
def test_apply_crop_to_volume_4d_unambiguous_tzyx_without_axis_order():
    """Test that unambiguous 4D input (shape[1] >= 10) still defaults to (T, Z, Y, X)."""
    from bfs2.preprocessing.crop import apply_crop_to_volume

    coords = (4, 12, 2, 14, 3, 13)

    # second dim >= 10 -> treated as (T, Z, Y, X)
    vol_tz = np.zeros((20, 30, 16, 16), dtype=np.uint16)
    assert apply_crop_to_volume(vol_tz, coords).shape == (20, 8, 12, 10)


@pytest.mark.unit
def test_apply_crop_to_volume_invalid_axis_order_raises():
    """Test that an unsupported axis_order raises a clear ValueError."""
    from bfs2.preprocessing.crop import apply_crop_to_volume

    vol = np.zeros((5, 20, 16, 16), dtype=np.uint16)
    coords = (4, 12, 2, 14, 3, 13)

    with pytest.raises(ValueError, match="axis_order"):
        apply_crop_to_volume(vol, coords, axis_order="XYZT")
