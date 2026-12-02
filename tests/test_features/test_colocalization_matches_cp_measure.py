"""The GPU colocalization measures agree with cp_measure's definitions.

The GPU functions run on NumPy here (``to_gpu`` is the identity), so the
segmented code is checked against ``cp_measure.core.measurecolocalization`` on
the CPU. Images are quantised like 16-bit data scaled to 0-1, so objects
contain many tied values -- which is what separates dense from ordinal ranks.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cp_measure")

from cp_measure.core import measurecolocalization as cpm  # noqa: E402

from bfs2.features.cp_measure_gpu import measurecolocalization as mc  # noqa: E402

# cp_measure sums float32 images in float32 (numpy reductions keep the input
# dtype), the segmented code in float64.
FLOAT32_SUMS = {"rtol": 1e-5, "atol": 1e-7}


@pytest.fixture
def numpy_gpu(monkeypatch):
    """Run the GPU branch of the module on NumPy arrays."""
    monkeypatch.setattr(mc, "GPU_AVAILABLE", True)
    monkeypatch.setattr(mc, "to_gpu", lambda arr, stream=None: arr)


def _objects():
    """A mask of contiguous labels 1..8 and two 16-bit images scaled to 0-1.

    1-3: ordinary objects, channel 2 partly follows channel 1
    4: a single voxel                         -> Pearson NaN
    5: channel 1 constant                     -> Pearson NaN
    6: channel 1 all zero                     -> zero totals: Manders/RWC/overlap NaN
    7: bright, low-contrast (0.9 +- a few steps) -> one-pass variance cancels
    8: no voxel above both thresholds          -> 0.0
    """
    rng = np.random.default_rng(7)
    shape = (6, 40, 40)
    mask = np.zeros(shape, dtype=np.int32)
    mask[0:3, 0:12, 0:12] = 1
    mask[2:6, 14:26, 3:15] = 2
    mask[1:5, 28:38, 20:38] = 3
    mask[5, 0, 39] = 4
    mask[0:2, 30:36, 0:8] = 5
    mask[3:6, 0:8, 30:38] = 6
    mask[0:6, 12:24, 28:40] = 7
    mask[0:2, 0:4, 16:20] = 8

    raw1 = rng.integers(0, 3000, shape)
    raw2 = (raw1 // 2 + rng.integers(0, 1500, shape)).astype(np.int64)
    raw1[mask == 5] = 1234
    raw1[mask == 6] = 0
    raw1[mask == 7] = 58982 + rng.integers(0, 6, int((mask == 7).sum()))
    raw2[mask == 7] = 30000 + raw1[mask == 7] - 58982 + rng.integers(0, 3, int((mask == 7).sum()))
    obj8 = mask == 8
    raw1[obj8] = np.where(np.arange(obj8.sum()) % 2 == 0, 4000, 1)
    raw2[obj8] = np.where(np.arange(obj8.sum()) % 2 == 0, 1, 4000)

    p1 = (raw1.astype(np.uint16).astype(np.float32) / 65535).astype(np.float32)
    p2 = (raw2.astype(np.uint16).astype(np.float32) / 65535).astype(np.float32)
    return p1, p2, mask


def _assert_matches(result, expected, **tol):
    assert set(result) == set(expected)
    for key in expected:
        np.testing.assert_allclose(result[key], expected[key], equal_nan=True, err_msg=key, **tol)


@pytest.mark.unit
def test_pearson_gpu_matches_cp_measure_including_low_contrast_objects(numpy_gpu):
    """Test that segmented Pearson/slope match cp_measure, NaN cases and bright low-contrast objects included."""
    p1, p2, mask = _objects()
    result = mc.get_correlation_pearson_gpu(p1, p2, mask, use_gpu=True)
    expected = cpm.get_correlation_pearson(p1, p2, mask)

    np.testing.assert_allclose(
        result[cpm.F_CORRELATION_FORMAT], expected[cpm.F_CORRELATION_FORMAT], rtol=1e-9, equal_nan=True
    )
    assert np.isnan(result[cpm.F_CORRELATION_FORMAT][3]) and np.isnan(result[cpm.F_CORRELATION_FORMAT][4])


@pytest.mark.unit
def test_pearson_gpu_slope_is_cp_measures_formula_in_float64(numpy_gpu):
    """Test that the slope is cov/var(ddof=1) as cp_measure defines it, with the variance in float64.

    cp_measure takes ``numpy.var`` of the float32 pixels, which numpy computes in
    float32: for the bright low-contrast object its float32 mean is off by more
    than the spread, and the slope moves by ~1e-5. Its slope for a constant
    object is 0.0 or NaN depending on that same rounding; it is NaN here.
    """
    p1, p2, mask = _objects()
    result = mc.get_correlation_pearson_gpu(p1, p2, mask, use_gpu=True)[cpm.F_SLOPE_FORMAT]
    expected = cpm.get_correlation_pearson(p1, p2, mask)[cpm.F_SLOPE_FORMAT]

    exact = []
    for label in range(1, int(mask.max()) + 1):
        fi, si = p1[mask == label].astype(np.float64), p2[mask == label].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            exact.append(np.cov(fi, si)[0, 1] / np.var(fi, ddof=1) if fi.size > 1 else np.nan)

    np.testing.assert_allclose(result, exact, rtol=1e-9, equal_nan=True)
    defined = [i for i in range(len(expected)) if i != 4]
    np.testing.assert_allclose(np.take(result, defined), np.take(expected, defined), rtol=1e-4, equal_nan=True)
    assert np.isnan(result[4])


@pytest.mark.unit
def test_manders_gpu_matches_cp_measure_with_zero_totals(numpy_gpu):
    """Test that Manders matches cp_measure, giving NaN (not 0.0) where a channel's total is zero."""
    p1, p2, mask = _objects()
    result = mc.get_correlation_manders_fold_gpu(p1, p2, mask, thr=15, use_gpu=True)
    expected = cpm.get_correlation_manders_fold(p1, p2, mask, thr=15)

    _assert_matches(result, expected, **FLOAT32_SUMS)
    assert np.isnan(result[f"{cpm.F_MANDERS_FORMAT}_1"][5])
    assert result[f"{cpm.F_MANDERS_FORMAT}_1"][7] == 0.0


@pytest.mark.unit
@pytest.mark.parametrize("thr", [0, 15, 60])
def test_rwc_gpu_matches_cp_measure_with_tied_values(numpy_gpu, thr):
    """Test that RWC ranks tied intensities densely, as cp_measure does."""
    p1, p2, mask = _objects()
    result = mc.get_correlation_rwc_gpu(p1, p2, mask, thr=thr, use_gpu=True)
    expected = cpm.get_correlation_rwc(p1, p2, mask, thr=thr)

    _assert_matches(result, expected, **FLOAT32_SUMS)


@pytest.mark.unit
@pytest.mark.parametrize("use_gpu", [True, False])
def test_overlap_matches_cp_measure(numpy_gpu, use_gpu):
    """Test that the overlap coefficient and K1/K2 match cp_measure's get_correlation_overlap."""
    p1, p2, mask = _objects()
    p1[mask == 6] = p1[mask == 1][: int((mask == 6).sum())]  # cp_measure raises on the all-zero object
    result = mc.get_correlation_overlap_gpu(p1, p2, mask, thr=15, use_gpu=use_gpu)
    expected = cpm.get_correlation_overlap(p1, p2, mask, thr=15)

    _assert_matches(result, expected, **FLOAT32_SUMS)


@pytest.mark.unit
def test_overlap_of_an_object_dark_in_one_channel_is_nan_where_cp_measure_raises(numpy_gpu):
    """Test that an object whose thresholded voxels are all zero gives NaN instead of ZeroDivisionError."""
    p1, p2, mask = _objects()
    with pytest.raises(ZeroDivisionError):
        cpm.get_correlation_overlap(p1, p2, mask, thr=15)

    result = mc.get_correlation_overlap_gpu(p1, p2, mask, thr=15, use_gpu=False)

    assert np.isnan(result[cpm.F_OVERLAP_FORMAT][5]) and np.isnan(result[f"{cpm.F_K_FORMAT}_1"][5])
    assert np.isfinite(result[cpm.F_OVERLAP_FORMAT][0])


@pytest.mark.unit
def test_overlap_gpu_with_no_objects_returns_empty_lists(numpy_gpu):
    """Test that a mask without labels yields empty overlap lists."""
    empty = np.zeros((2, 2), dtype=np.int32)
    result = mc.get_correlation_overlap_gpu(np.zeros((2, 2)), np.zeros((2, 2)), empty, use_gpu=True)
    assert result == {cpm.F_OVERLAP_FORMAT: [], f"{cpm.F_K_FORMAT}_1": [], f"{cpm.F_K_FORMAT}_2": []}


@pytest.mark.unit
def test_pearson_gpu_with_no_objects_returns_empty_lists(numpy_gpu):
    """Test that a mask without labels yields empty Pearson lists."""
    empty = np.zeros((2, 2), dtype=np.int32)
    result = mc.get_correlation_pearson_gpu(np.zeros((2, 2)), np.zeros((2, 2)), empty, use_gpu=True)
    assert result == {cpm.F_CORRELATION_FORMAT: [], cpm.F_SLOPE_FORMAT: []}


@pytest.mark.unit
def test_costes_at_the_source_scale_is_cp_measures_search(monkeypatch):
    """Test that Costes at an explicit scale is exactly cp_measure's Costes for that scale."""
    p1, p2, mask = _objects()
    result = mc.get_correlation_costes_gpu(p1, p2, mask, scale=65535)

    monkeypatch.setattr(cpm, "infer_scale", lambda _data: 65535)
    expected = cpm.get_correlation_costes(p1, p2, mask)

    assert result == expected
    assert result != mc.get_correlation_costes_gpu(p1, p2, mask, scale=1), "the scale must reach the search"


@pytest.mark.unit
def test_costes_without_a_scale_infers_it_like_cp_measure(numpy_gpu):
    """Test that the GPU registry's Costes with no scale is exactly cp_measure's get_correlation_costes."""
    p1, p2, mask = _objects()
    assert mc.get_correlation_costes_gpu(p1, p2, mask, use_gpu=True) == cpm.get_correlation_costes(p1, p2, mask)


@pytest.mark.unit
def test_segment_dense_rank_ties_share_a_rank_within_each_label():
    """Test that _segment_dense_rank gives tied values one rank and restarts at 0 per label."""
    idx = np.array([0, 0, 0, 0, 1, 1, 1], dtype=np.int32)
    values = np.array([3.0, 1.0, 3.0, 2.0, 9.0, 9.0, 4.0])
    counts = np.bincount(idx, minlength=2)
    starts = np.cumsum(counts) - counts

    rank, top = mc._segment_dense_rank(idx, values, counts, starts)

    assert rank.tolist() == [2, 0, 2, 1, 1, 1, 0]
    assert top.tolist() == [2, 1]
