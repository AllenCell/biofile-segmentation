"""Unit tests for intensity_analysis pure-function helpers."""

import numpy as np
import pytest
import tifffile

from bfs2.preprocessing import intensity_analysis as ia


@pytest.mark.unit
def test_trim_high_outliers_empty_array_returns_zero_threshold():
    """An empty array returns itself with a 0.0 sentinel threshold."""
    arr = np.array([], dtype=np.float32)
    trimmed, trim_hi = ia._trim_high_outliers(arr)
    assert trimmed.size == 0
    assert trim_hi == 0.0


@pytest.mark.unit
def test_trim_high_outliers_uniform_array_keeps_all_values():
    """When P99.99 equals the array's max, nothing is trimmed (avoids stripping
    legitimate flat-signal datasets)."""
    arr = np.full(10_000, 0.5, dtype=np.float32)
    trimmed, trim_hi = ia._trim_high_outliers(arr)
    assert trimmed.size == arr.size
    assert trim_hi == 0.5


@pytest.mark.unit
def test_trim_high_outliers_with_hot_pixels_drops_top_tail():
    """A bulk distribution with a few extreme outliers should have the top tail
    trimmed and return a threshold below the max."""
    rng = np.random.default_rng(seed=0)
    bulk = rng.normal(loc=0.5, scale=0.05, size=100_000).astype(np.float32)
    bulk[-5:] = 1000.0  # hot pixels
    trimmed, trim_hi = ia._trim_high_outliers(bulk)
    assert trimmed.size < bulk.size
    assert trim_hi < 1000.0
    # The trim should not chew into the bulk — keep most of the data
    assert trimmed.size >= int(bulk.size * 0.999)


@pytest.mark.unit
def test_trim_high_outliers_custom_percentile_lowers_threshold():
    """A lower percentile parameter trims more aggressively."""
    arr = np.arange(10_000, dtype=np.float32)
    _, trim_hi_99 = ia._trim_high_outliers(arr, p_hi=99.0)
    _, trim_hi_999 = ia._trim_high_outliers(arr, p_hi=99.9)
    # Stricter percentile → lower threshold
    assert trim_hi_99 < trim_hi_999


@pytest.mark.unit
def test_trim_high_outliers_default_percentile_matches_module_constant():
    """Default trim level matches the documented OUTLIER_TRIM_HI_PERCENTILE constant."""
    assert ia.OUTLIER_TRIM_HI_PERCENTILE == 99.99
    arr = np.arange(100_000, dtype=np.float32)
    _, trim_hi_default = ia._trim_high_outliers(arr)
    _, trim_hi_explicit = ia._trim_high_outliers(arr, p_hi=ia.OUTLIER_TRIM_HI_PERCENTILE)
    assert trim_hi_default == trim_hi_explicit


@pytest.mark.unit
def test_trim_high_outliers_threshold_is_python_float():
    """Threshold is a Python float (JSON-serialisable for stats records)."""
    arr = np.linspace(0, 1, 1000, dtype=np.float32)
    _, trim_hi = ia._trim_high_outliers(arr)
    assert isinstance(trim_hi, float)


# ---------------------------------------------------------------------------
# compute_float_stats — used by Generate Float Stats + label-free preview
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_compute_float_stats_schema_and_400_bin_histogram():
    """Stats dict carries every documented key and a 400-bin histogram."""
    rng = np.random.default_rng(seed=7)
    vol = rng.normal(loc=0.3, scale=0.05, size=(8, 64, 64)).astype(np.float32)
    stats = ia.compute_float_stats(vol)

    for key in (
        "min",
        "max",
        "mean",
        "p99",
        "p99.9",
        "mode",
        "trim_hi",
        "trim_hi_percentile",
        "histogram",
    ):
        assert key in stats, f"missing key {key}"
    assert stats["trim_hi_percentile"] == 99.99
    assert len(stats["histogram"]["counts"]) == 400
    assert len(stats["histogram"]["bin_edges"]) == 401
    assert len(stats["histogram"]["bin_centers"]) == 400


@pytest.mark.unit
def test_compute_float_stats_reports_full_min_max_but_trims_percentiles():
    """min/max reflect the full volume (so users see the true extremes);
    p99/p99.9 reflect the trimmed distribution (so a hot pixel can't pull them)."""
    vol = np.full((4, 32, 32), 0.4, dtype=np.float32)
    vol[0, 0, 0] = -50.0  # extreme low
    vol[0, 0, 1] = 999.0  # hot pixel

    stats = ia.compute_float_stats(vol)

    # Full-volume min/max are preserved
    assert stats["min"] == -50.0
    assert stats["max"] == 999.0
    # The trim cut off the upper outlier — p99.9 lives near the bulk, not at 999
    assert stats["p99.9"] < 10.0


@pytest.mark.unit
def test_compute_float_stats_handles_negative_outputs():
    """Label-free model heads can emit negative floats; the stats path must
    not assume non-negative input."""
    rng = np.random.default_rng(seed=1)
    vol = rng.normal(loc=-0.5, scale=0.2, size=(4, 32, 32)).astype(np.float32)
    stats = ia.compute_float_stats(vol)

    assert stats["min"] < 0
    # Histogram bin edges should span the negative range
    assert stats["histogram"]["bin_edges"][0] < 0


def _labelfree_like_volume() -> np.ndarray:
    """Narrow background peak at -0.5 plus a bright tail, like a label-free prediction."""
    rng = np.random.default_rng(seed=0)
    background = rng.normal(-0.5, 0.08, 900_000)
    signal = rng.gamma(2.0, 0.8, 100_000) - 0.3
    return np.concatenate([background, signal]).astype(np.float32)


@pytest.mark.unit
def test_compute_float_stats_sparse_low_outliers_keep_modal_peak():
    """A few extreme negative voxels (fp16 inference) must not flatten the histogram peak."""
    vol = _labelfree_like_volume()
    vol[np.random.default_rng(seed=1).choice(vol.size, 30, replace=False)] = -250.0
    stats = ia.compute_float_stats(vol.reshape(10, 100, 1000))

    edges = stats["histogram"]["bin_edges"]
    assert edges[1] - edges[0] < 0.05
    assert stats["mode"] == pytest.approx(-0.5, abs=0.03)
    assert stats["min"] == -250.0
    assert stats["trim_lo"] > -1.0


@pytest.mark.unit
def test_compute_float_stats_ignores_non_finite_voxels():
    """inf/NaN voxels (fp16 overflow) are dropped instead of poisoning every statistic."""
    vol = _labelfree_like_volume()
    vol[:3] = np.inf
    vol[3:5] = np.nan
    vol[5:7] = -np.inf
    stats = ia.compute_float_stats(vol.reshape(10, 100, 1000))

    for key in ("min", "max", "mean", "p99", "p99.9", "mode", "trim_lo", "trim_hi"):
        assert np.isfinite(stats[key]), key
    assert stats["mode"] == pytest.approx(-0.5, abs=0.03)


@pytest.mark.unit
def test_compute_float_stats_all_non_finite_returns_error():
    """A prediction with no finite voxel yields an error result instead of raising."""
    vol = np.array([np.nan, np.inf, -np.inf, np.nan], dtype=np.float32).reshape(1, 2, 2)
    stats = ia.compute_float_stats(vol)

    assert "no finite values" in stats["error"]


@pytest.mark.unit
def test_create_float_histogram_figure_counts_trimmed_tail_voxels():
    """Voxels trimmed from the histogram still appear in the below/above pixel summary."""
    vol = _labelfree_like_volume()
    vol[:30] = -250.0
    stats = ia.compute_float_stats(vol.reshape(10, 100, 1000))
    _, pixel_stats = ia.create_float_histogram_figure(stats, -0.4, 3.0)

    assert pixel_stats["total"] == vol.size
    assert stats["trimmed_lo_count"] >= 30
    assert pixel_stats["below_min"] + pixel_stats["in_range"] + pixel_stats["above_max"] == vol.size


@pytest.mark.unit
def test_create_float_histogram_figure_left_edge_follows_trimmed_low():
    """The plot's left edge tracks the trimmed range, not a lone extreme minimum."""
    vol = _labelfree_like_volume()
    vol[:30] = -250.0
    stats = ia.compute_float_stats(vol.reshape(10, 100, 1000))
    fig, _ = ia.create_float_histogram_figure(stats, -0.4, 3.0)

    assert fig.axes[0].get_xlim()[0] > -1.0


@pytest.mark.unit
def test_compute_float_stats_uniform_volume_no_trim():
    """A fully uniform volume has P99.99 == max → no trim; histogram bins
    collapse around the single value."""
    vol = np.full((4, 16, 16), 0.25, dtype=np.float32)
    stats = ia.compute_float_stats(vol)

    assert stats["min"] == stats["max"] == 0.25
    # All counts should land in a single bin
    assert max(stats["histogram"]["counts"]) == vol.size


# ---------------------------------------------------------------------------
# analyze_channel_intensities — runs on a directory of TIFFs
# ---------------------------------------------------------------------------


def _write_fake_tiffs(out_dir, channel: int, n_timepoints: int = 3, hot_pixel: bool = False):
    """Create n_timepoints TIFFs named {stem}_C{channel}_T{tp:04d}.tif under out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed=99)
    for tp in range(1, n_timepoints + 1):
        # Small synthetic stack: 4 Z × 32 × 32, uint16 around 200 with normal spread
        img = rng.normal(loc=200.0, scale=10.0, size=(4, 32, 32)).clip(0, 65535).astype(np.uint16)
        if hot_pixel:
            img[0, 0, 0] = 65535  # one extreme outlier per stack
        path = out_dir / f"scene_S0_C{channel}_T{tp:04d}.tif"
        tifffile.imwrite(str(path), img)


@pytest.mark.unit
def test_analyze_channel_intensities_returns_error_on_no_files(tmp_path):
    """An empty / non-matching directory yields a structured error, not a crash."""
    result = ia.analyze_channel_intensities(tmp_path, channel=0)
    assert "error" in result
    assert result["channel"] == 0


@pytest.mark.unit
def test_analyze_channel_intensities_basic_run(tmp_path):
    """Happy path: stats per timepoint + 400-bin trimmed histogram + recs."""
    _write_fake_tiffs(tmp_path, channel=1, n_timepoints=3)
    result = ia.analyze_channel_intensities(tmp_path, channel=1)

    assert result["channel"] == 1
    assert result["files_total"] == 3
    assert len(result["timepoints"]) == 3
    # Histogram has the documented bin resolution + trim metadata
    assert len(result["histogram"]["counts"]) == 400
    assert result["histogram"]["trim_hi_percentile"] == 99.99
    # Recommendations dict carries all documented keys
    for key in ("raw_max_p99_2x", "raw_max_p999_2x", "raw_max_max", "recommended", "basis"):
        assert key in result["recommendations"]
    assert result["recommendations"]["recommended"] == int(result["overall"]["p99_max"] * 2)


@pytest.mark.unit
def test_analyze_channel_intensities_trims_hot_pixel_from_percentiles(tmp_path):
    """A single 65535 hot pixel per stack should not be reflected in p99.9 —
    that's the whole point of the P99.99 trim path."""
    _write_fake_tiffs(tmp_path, channel=2, n_timepoints=3, hot_pixel=True)
    result = ia.analyze_channel_intensities(tmp_path, channel=2)

    # The full-range max still shows the hot pixel (so users see the true extreme)
    assert result["overall"]["max"] == 65535
    # ...but the trimmed p99.9 lives near the bulk (~200), nowhere near 65535
    assert result["overall"]["p99.9_max"] < 1000


@pytest.mark.unit
def test_analyze_channel_intensities_samples_when_more_files_than_count(tmp_path):
    """sample_count limits how many timepoints are read; the rest are listed in
    files_total but not in the per-timepoint detail array."""
    _write_fake_tiffs(tmp_path, channel=0, n_timepoints=10)
    result = ia.analyze_channel_intensities(tmp_path, channel=0, sample_count=4)

    assert result["files_total"] == 10
    assert result["files_sampled"] == 4
    assert len(result["timepoints"]) == 4


# ---------------------------------------------------------------------------
# _compute_per_file_stats — vectorized single-pass replacement for the
# previous ~7-scans-per-file CPU code path. Behaviour must match the
# legacy semantics exactly (so the rest of the pipeline keeps working)
# but cost much less per call.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_compute_per_file_stats_returns_expected_keys():
    """Returned stats dict carries every key the per-timepoint UI reads."""
    rng = np.random.default_rng(seed=3)
    img = rng.normal(loc=200.0, scale=10.0, size=(4, 32, 32)).clip(0, 65535).astype(np.uint16)
    stats, full_flat = ia._compute_per_file_stats(img)

    for key in ("min", "max", "mean", "median", "p95", "p99", "p99.9"):
        assert key in stats, f"missing key {key}"


@pytest.mark.unit
def test_compute_per_file_stats_flat_is_cpu_float32_contiguous():
    """Histogram accumulator expects float32, contiguous, on host memory."""
    img = np.full((2, 16, 16), 100, dtype=np.uint16)
    _, full_flat = ia._compute_per_file_stats(img)

    assert isinstance(full_flat, np.ndarray)
    assert full_flat.dtype == np.float32
    assert full_flat.flags["C_CONTIGUOUS"]
    assert full_flat.size == img.size


@pytest.mark.unit
def test_compute_per_file_stats_min_max_reflect_full_volume():
    """min/max come from the raw volume (so users see true extremes), not the
    outlier-trimmed distribution. This preserves the legacy contract that the
    UI's "Max" column shows the actual hottest pixel value."""
    img = np.full((2, 32, 32), 200, dtype=np.uint16)
    img[0, 0, 0] = 65535  # one hot pixel
    img[0, 0, 1] = 1  # one cold pixel
    stats, _ = ia._compute_per_file_stats(img)

    assert stats["min"] == 1
    assert stats["max"] == 65535


@pytest.mark.unit
def test_compute_per_file_stats_percentiles_use_trimmed_distribution():
    """p95/p99/p99.9 must come from the outlier-trimmed distribution so a
    single 65535 hot pixel doesn't pull them. This was the contract of the
    pre-optimization three-separate-np.percentile-calls path."""
    rng = np.random.default_rng(seed=4)
    img = rng.normal(loc=200.0, scale=5.0, size=(4, 32, 32)).clip(0, 65535).astype(np.uint16)
    img[0, 0, 0] = 65535  # hot pixel that must NOT pull the high percentiles
    stats, _ = ia._compute_per_file_stats(img)

    # Bulk lives near 200, hot pixel near 65535 — trimmed p99.9 stays near bulk.
    assert stats["p99.9"] < 1000
    assert stats["max"] == 65535  # full-range max still reports the hot pixel


@pytest.mark.unit
def test_compute_per_file_stats_uniform_volume_collapses_safely():
    """Uniform volume → trim_hi == max → fast path that skips the second
    percentile call. All percentile values still resolve to the constant."""
    img = np.full((4, 16, 16), 500, dtype=np.uint16)
    stats, _ = ia._compute_per_file_stats(img)

    assert stats["min"] == 500
    assert stats["max"] == 500
    assert stats["p95"] == 500
    assert stats["p99"] == 500
    assert stats["p99.9"] == 500


@pytest.mark.unit
def test_compute_per_file_stats_matches_legacy_numpy_values():
    """The vectorized path must produce the same numeric output as the
    pre-optimization individual-call path on representative data. Compares
    against the explicit numpy formula it replaces."""
    rng = np.random.default_rng(seed=11)
    img = rng.normal(loc=300.0, scale=15.0, size=(6, 48, 48)).clip(0, 65535).astype(np.uint16)

    stats, _ = ia._compute_per_file_stats(img)

    # Reference values: the exact expressions from the pre-optimization code.
    trimmed, _ = ia._trim_high_outliers(img.ravel())
    assert stats["min"] == int(img.min())
    assert stats["max"] == int(img.max())
    assert stats["mean"] == round(float(img.mean()), 1)
    assert stats["median"] == int(np.median(img))
    assert stats["p95"] == int(np.percentile(trimmed, 95))
    assert stats["p99"] == int(np.percentile(trimmed, 99))
    assert stats["p99.9"] == int(np.percentile(trimmed, 99.9))


# ---------------------------------------------------------------------------
# _compute_trimmed_histogram — GPU-accelerated replacement for the final
# _trim_high_outliers + np.histogram path. Must produce identical bin
# counts/edges to the CPU path on the same input.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_compute_trimmed_histogram_returns_expected_shapes():
    """400-bin histogram → 400 counts, 401 edges, plus a scalar trim threshold."""
    rng = np.random.default_rng(seed=5)
    flat = rng.normal(loc=0.5, scale=0.1, size=200_000).astype(np.float32)
    trim_hi, counts, edges = ia._compute_trimmed_histogram(flat, bins=400)

    assert isinstance(trim_hi, float)
    assert counts.shape == (400,)
    assert edges.shape == (401,)


@pytest.mark.unit
def test_compute_trimmed_histogram_matches_cpu_reference():
    """Output must match the explicit _trim_high_outliers + np.histogram
    pre-optimization path. (When cupy isn't available the helper takes the
    CPU branch anyway, so this is the contract on CI runners too.)"""
    rng = np.random.default_rng(seed=6)
    flat = rng.normal(loc=200.0, scale=8.0, size=100_000).astype(np.float32)
    flat[-3:] = 60000.0  # plant a few hot values

    trim_hi, counts, edges = ia._compute_trimmed_histogram(flat, bins=400)

    expected_trimmed, expected_trim_hi = ia._trim_high_outliers(flat)
    expected_counts, expected_edges = np.histogram(expected_trimmed, bins=400)

    assert trim_hi == pytest.approx(expected_trim_hi, rel=1e-5)
    # CPU branch is the reference; GPU branch is numerically equivalent (same
    # cupy sort algorithm + same bin edges). Allow a tiny tolerance on edges
    # for the GPU float-roundtrip case but require identical counts.
    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_allclose(edges, expected_edges, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# GPU-branch coverage via a cupy stand-in. Per CLAUDE.md ("GPU-dependent
# code: mock CuPy/CUDA with unittest.mock"), this exercises the _GPU_AVAILABLE
# = True code path on CI runners that don't have a CUDA device.
# ---------------------------------------------------------------------------


class _FakeCupyArray:
    """Minimal stand-in for a cupy ndarray. Wraps a numpy array; .get()
    returns the underlying numpy data; reductions and indexing return more
    _FakeCupyArrays so the chained ``flat.min().get()`` / ``flat[mask]``
    pattern in intensity_analysis works unmodified."""

    def __init__(self, arr):
        self._arr = np.asarray(arr)

    @property
    def size(self):
        return self._arr.size

    def get(self):
        return self._arr.copy()

    def ravel(self):
        return _FakeCupyArray(self._arr.ravel())

    def min(self):
        return _FakeCupyArray(np.array(self._arr.min()))

    def max(self):
        return _FakeCupyArray(np.array(self._arr.max()))

    def mean(self):
        return _FakeCupyArray(np.array(self._arr.mean()))

    def __getitem__(self, idx):
        if isinstance(idx, _FakeCupyArray):
            idx = idx._arr
        return _FakeCupyArray(self._arr[idx])

    def __le__(self, other):
        return _FakeCupyArray(self._arr <= other)


class _FakeCupyModule:
    """Just the cupy surface intensity_analysis touches."""

    @staticmethod
    def asarray(x):
        if isinstance(x, _FakeCupyArray):
            return x
        return _FakeCupyArray(x)

    @staticmethod
    def asnumpy(x):
        if isinstance(x, _FakeCupyArray):
            return x._arr.copy()
        return np.asarray(x)

    @staticmethod
    def percentile(arr, q):
        a = arr._arr if isinstance(arr, _FakeCupyArray) else np.asarray(arr)
        q_vals = q._arr if isinstance(q, _FakeCupyArray) else q
        return _FakeCupyArray(np.percentile(a, q_vals))

    @staticmethod
    def median(arr):
        a = arr._arr if isinstance(arr, _FakeCupyArray) else np.asarray(arr)
        return _FakeCupyArray(np.array(np.median(a)))

    @staticmethod
    def histogram(arr, bins=400):
        a = arr._arr if isinstance(arr, _FakeCupyArray) else np.asarray(arr)
        c, e = np.histogram(a, bins=bins)
        return _FakeCupyArray(c), _FakeCupyArray(e)


@pytest.fixture
def fake_gpu(monkeypatch):
    """Force intensity_analysis to take its GPU branches using the fake cupy."""
    monkeypatch.setattr(ia, "_cp", _FakeCupyModule)
    monkeypatch.setattr(ia, "_GPU_AVAILABLE", True)


@pytest.mark.unit
def test_compute_per_file_stats_gpu_branch_matches_cpu_output(fake_gpu):
    """The mocked-GPU path must produce the same numeric stats as the CPU
    path on the same data — this is the whole correctness contract of the
    optimization."""
    rng = np.random.default_rng(seed=21)
    img = rng.normal(loc=300.0, scale=12.0, size=(4, 48, 48)).clip(0, 65535).astype(np.uint16)
    img[0, 0, 0] = 65535  # hot pixel to exercise the trim_hi < max branch

    gpu_stats, gpu_flat = ia._compute_per_file_stats(img)

    # Reference: compute the same stats via the pre-optimization expressions.
    trimmed_ref, _ = ia._trim_high_outliers(img.ravel())
    assert gpu_stats["min"] == int(img.min())
    assert gpu_stats["max"] == int(img.max())
    assert gpu_stats["mean"] == round(float(img.mean()), 1)
    assert gpu_stats["median"] == int(np.median(img))
    assert gpu_stats["p95"] == int(np.percentile(trimmed_ref, 95))
    assert gpu_stats["p99"] == int(np.percentile(trimmed_ref, 99))
    assert gpu_stats["p99.9"] == int(np.percentile(trimmed_ref, 99.9))
    # The returned histogram-flat is still a CPU float32 array.
    assert isinstance(gpu_flat, np.ndarray)
    assert gpu_flat.dtype == np.float32


@pytest.mark.unit
def test_compute_per_file_stats_gpu_uniform_branch(fake_gpu):
    """Uniform volume → trim_hi == max → fast path that skips the second
    percentile call. Exercises the ``else`` branch under the GPU code path."""
    img = np.full((2, 16, 16), 700, dtype=np.uint16)
    stats, _ = ia._compute_per_file_stats(img)

    assert stats["min"] == stats["max"] == 700
    assert stats["p95"] == stats["p99"] == stats["p99.9"] == 700


@pytest.mark.unit
def test_compute_trimmed_histogram_gpu_branch_matches_cpu(fake_gpu):
    """GPU histogram output must equal the CPU reference. The mocked path
    runs through ``_cp.asarray`` → ``_cp.percentile`` → ``_cp.histogram``
    and the final ``.get()`` round-trip."""
    rng = np.random.default_rng(seed=22)
    flat = rng.normal(loc=200.0, scale=8.0, size=80_000).astype(np.float32)
    flat[-3:] = 60000.0

    trim_hi, counts, edges = ia._compute_trimmed_histogram(flat, bins=400)

    expected_trimmed, expected_trim_hi = ia._trim_high_outliers(flat)
    expected_counts, expected_edges = np.histogram(expected_trimmed, bins=400)

    assert trim_hi == pytest.approx(expected_trim_hi, rel=1e-5)
    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_allclose(edges, expected_edges, rtol=1e-5, atol=1e-5)


@pytest.mark.unit
def test_compute_trimmed_histogram_gpu_uniform_volume(fake_gpu):
    """Uniform input → trim_hi >= max → GPU path keeps the full flat (no
    masking). All counts land in a single bin."""
    flat = np.full(50_000, 0.5, dtype=np.float32)
    trim_hi, counts, edges = ia._compute_trimmed_histogram(flat, bins=400)

    assert trim_hi == pytest.approx(0.5)
    assert int(counts.sum()) == flat.size
    assert int(counts.max()) == flat.size  # one bin contains everything
