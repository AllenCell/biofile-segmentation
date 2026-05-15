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
