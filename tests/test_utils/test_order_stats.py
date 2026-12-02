"""exact_percentiles must return np.percentile's result bit for bit: same value, same numpy dtype."""

import numpy as np
import pytest

from bfs2.utils import order_stats
from bfs2.utils.order_stats import exact_percentiles

# Python floats and ints (weak promotion), numpy scalars (strong), both ends, and ranks that land
# below, at and above a half-way virtual index (the two branches of numpy's _lerp).
PERCENTILES = (0, 0.0, 0.1, 1, 1.0, 2.5, 33.3, 50, 62.5, 85, 90.0, 97.5, 99, 99.9, 100)
NUMPY_PERCENTILES = (np.float64(1), np.float64(33.3), np.float32(90), np.float32(99.5), np.int64(50))


def _same(got, want) -> bool:
    got, want = np.asarray(got), np.asarray(want)
    return got.dtype == want.dtype and got.tobytes() == want.tobytes()


def _assert_matches_numpy(data, percentiles=PERCENTILES + NUMPY_PERCENTILES, **kwargs):
    reference = data[:, kwargs["plane_mask"]] if "plane_mask" in kwargs else data
    got = exact_percentiles(data, percentiles, **kwargs)
    for p, value in zip(percentiles, got, strict=True):
        want = np.percentile(reference, p, method="linear")
        assert _same(value, want), f"p={p!r} ({type(p).__name__}): {value!r} vs np.percentile {want!r}"


def _random(rng, dtype, n):
    if dtype == np.float32:
        x = (rng.standard_normal(n) * rng.choice([1e-3, 1.0, 1e4])).astype(np.float32)
        x[rng.random(n) < 0.1] = 0.0
        return x
    info = np.iinfo(dtype)
    high = int(rng.choice([7, 300, int(info.max)]))
    low = max(int(info.min), -high)
    return rng.integers(low, high + 1, n).astype(dtype)


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int8, np.int16, np.float32])
def test_exact_percentiles_random_volumes_match_numpy_bitwise(dtype):
    rng = np.random.default_rng(7)
    for _ in range(60):
        _assert_matches_numpy(_random(rng, dtype, int(rng.integers(1, 3000))))


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_exact_percentiles_many_slabs_match_numpy(monkeypatch, dtype):
    """Force tiny slabs so both histogram passes accumulate over many reads."""
    monkeypatch.setattr(order_stats, "_SLAB_ELEMENTS", 50)
    rng = np.random.default_rng(1)
    _assert_matches_numpy(_random(rng, dtype, 7 * 11 * 13).reshape(7, 11, 13))


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_exact_percentiles_plane_mask_matches_gathered_pixels(monkeypatch, dtype):
    """``plane_mask`` selects volume[:, mask] without gathering it: the ROI tissue-pixel percentiles."""
    monkeypatch.setattr(order_stats, "_SLAB_ELEMENTS", 64)
    rng = np.random.default_rng(3)
    volume = _random(rng, dtype, 9 * 17 * 19).reshape(9, 17, 19)
    mask = rng.random((17, 19)) < 0.3
    _assert_matches_numpy(volume, plane_mask=mask)


@pytest.mark.unit
def test_exact_percentiles_non_contiguous_views_match_numpy():
    rng = np.random.default_rng(5)
    base = rng.integers(0, 65536, (12, 30, 40)).astype(np.uint16)
    _assert_matches_numpy(base[1:10, ::3, 5:37])  # an ROI crop of a strided downsample
    _assert_matches_numpy(base.transpose(2, 0, 1))
    _assert_matches_numpy(base.astype(np.float32)[::2, :, ::-1])


@pytest.mark.unit
def test_exact_percentiles_float32_nan_returns_float32_nan():
    x = np.array([3.0, np.nan, 1.0, 2.0], np.float32)
    for value, want in zip(exact_percentiles(x, (0, 50.0, np.float64(99))), (0, 50.0, np.float64(99)), strict=True):
        ref = np.percentile(x, want)
        assert np.isnan(value) and np.isnan(ref)
        assert np.asarray(value).dtype == np.asarray(ref).dtype == np.float32


@pytest.mark.unit
def test_exact_percentiles_float32_infinities_and_extremes_match_numpy():
    finfo = np.finfo(np.float32)
    x = np.array([-np.inf, finfo.min, -1.0, -finfo.tiny, 0.0, finfo.tiny, 1.0, finfo.max, np.inf], np.float32)
    with np.errstate(invalid="ignore", over="ignore"):
        _assert_matches_numpy(x)
        _assert_matches_numpy(np.array([np.inf, np.inf, 1.0], np.float32))
        _assert_matches_numpy(np.array([-np.inf, -np.inf], np.float32))


@pytest.mark.unit
def test_exact_percentiles_signed_zeros():
    _assert_matches_numpy(np.array([-0.0, -0.0, -0.0], np.float32))  # one sign: bit-identical
    _assert_matches_numpy(np.array([0.0, 0.0], np.float32))
    mixed = np.array([-0.0, 0.0, -0.0, 0.0, 1.0], np.float32)
    for p, value in zip(PERCENTILES, exact_percentiles(mixed, PERCENTILES), strict=True):
        assert value == np.percentile(mixed, p)  # equal values; the zero's sign may differ


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int8, np.int16, np.float32])
def test_exact_percentiles_dtype_extremes_and_single_values(dtype):
    if dtype == np.float32:
        values = [np.finfo(dtype).min, np.finfo(dtype).max]
    else:
        values = [np.iinfo(dtype).min, np.iinfo(dtype).max]
    with np.errstate(over="ignore"):
        _assert_matches_numpy(np.array(values, dtype))  # the full range, where b - a can wrap
        _assert_matches_numpy(np.array([values[1]], dtype))
        _assert_matches_numpy(np.full((3, 4, 5), values[0], dtype))
        _assert_matches_numpy(np.array(5, dtype))  # 0-d


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [np.uint32, np.int64, np.float64, np.float16])
def test_exact_percentiles_other_dtypes_use_numpy(dtype):
    rng = np.random.default_rng(11)
    volume = (rng.random((4, 6, 7)) * 1000).astype(dtype)
    _assert_matches_numpy(volume)
    _assert_matches_numpy(volume, plane_mask=rng.random((6, 7)) < 0.5)


@pytest.mark.unit
def test_exact_percentiles_rejects_what_numpy_rejects():
    x = np.arange(10, dtype=np.uint16)
    with pytest.raises(ValueError, match="range"):
        exact_percentiles(x, (101.0,))
    with pytest.raises(ValueError, match="range"):
        exact_percentiles(x, (-1,))
    with pytest.raises(IndexError):
        exact_percentiles(np.zeros(0, np.uint16), (50.0,))
    with pytest.raises(IndexError):
        exact_percentiles(np.zeros((3, 4, 4), np.float32), (50.0,), plane_mask=np.zeros((4, 4), bool))
    with pytest.raises(TypeError, match="real scalar"):
        exact_percentiles(x, ([1, 99],))
    with pytest.raises(ValueError, match="plane_mask"):
        exact_percentiles(np.zeros((3, 4, 4), np.uint16), (50.0,), plane_mask=np.ones((4, 5), bool))


@pytest.mark.unit
def test_exact_percentiles_does_not_copy_the_volume(monkeypatch):
    """The point of the module: no whole-volume flatten; every read is one slab at most."""
    monkeypatch.setattr(order_stats, "_SLAB_ELEMENTS", 100)
    volume = np.arange(20 * 10 * 10, dtype=np.uint16).reshape(20, 10, 10)
    sizes = [chunk.size for chunk in order_stats._slabs(volume, None)]
    assert max(sizes) == 100 and sum(sizes) == volume.size
