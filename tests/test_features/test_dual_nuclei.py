"""Tests for bfs2/features/dual_nuclei.py — derived ratio features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bfs2.features.dual_nuclei import append_dual_nuclei_ratio_features


def _make_features_df(
    primary_means: list[float],
    secondary_means: list[float],
    primary_idx: int = 0,
    secondary_idx: int = 2,
) -> pd.DataFrame:
    """Build a minimal features DataFrame with the expected column naming."""
    return pd.DataFrame(
        {
            "object_id": list(range(1, len(primary_means) + 1)),
            "timepoint": [1] * len(primary_means),
            f"gpu_int_mean_C{primary_idx}_nuclei": primary_means,
            f"gpu_int_mean_C{secondary_idx}_nuclei": secondary_means,
        }
    )


@pytest.mark.unit
def test_append_dual_nuclei_adds_three_expected_columns() -> None:
    df = _make_features_df([100.0, 200.0, 300.0], [300.0, 200.0, 100.0])

    append_dual_nuclei_ratio_features(df, primary_channel_idx=0, secondary_channel_idx=2)

    assert "nuclei_C0_C2_ratio" in df.columns
    assert "nuclei_C0_C2_normdiff" in df.columns
    assert "nuclei_C0_C2_log2ratio" in df.columns


@pytest.mark.unit
def test_append_dual_nuclei_ratio_values_in_expected_ranges() -> None:
    df = _make_features_df([100.0, 200.0, 300.0], [300.0, 200.0, 100.0])
    append_dual_nuclei_ratio_features(df, primary_channel_idx=0, secondary_channel_idx=2)

    ratio = df["nuclei_C0_C2_ratio"].to_numpy()
    normdiff = df["nuclei_C0_C2_normdiff"].to_numpy()

    # Row 0: mostly secondary -> ratio near 0.25, normdiff near -0.5
    # Row 1: balanced -> ratio near 0.5, normdiff near 0.0
    # Row 2: mostly primary -> ratio near 0.75, normdiff near +0.5
    np.testing.assert_allclose(ratio, [0.25, 0.5, 0.75], atol=1e-5)
    np.testing.assert_allclose(normdiff, [-0.5, 0.0, 0.5], atol=1e-5)
    # Ratios are bounded
    assert (ratio >= 0.0).all() and (ratio <= 1.0).all()
    assert (normdiff >= -1.0).all() and (normdiff <= 1.0).all()


@pytest.mark.unit
def test_append_dual_nuclei_log2ratio_sign_matches_dominant_channel() -> None:
    df = _make_features_df([1000.0, 10.0, 500.0], [10.0, 1000.0, 500.0])
    append_dual_nuclei_ratio_features(df, primary_channel_idx=0, secondary_channel_idx=2)

    log2ratio = df["nuclei_C0_C2_log2ratio"].to_numpy()
    assert log2ratio[0] > 0  # primary dominant
    assert log2ratio[1] < 0  # secondary dominant
    assert abs(log2ratio[2]) < 0.01  # balanced → near zero


@pytest.mark.unit
def test_append_dual_nuclei_handles_zero_intensity_without_crash() -> None:
    """Both channels zero should not raise (eps guards the denominator)."""
    df = _make_features_df([0.0, 100.0], [0.0, 100.0])
    append_dual_nuclei_ratio_features(df, primary_channel_idx=0, secondary_channel_idx=2)

    ratio = df["nuclei_C0_C2_ratio"].to_numpy()
    normdiff = df["nuclei_C0_C2_normdiff"].to_numpy()
    # Row 0 has 0/eps ≈ 0 for ratio, (0-0)/eps = 0 for normdiff. Finite.
    assert np.isfinite(ratio).all()
    assert np.isfinite(normdiff).all()
    # Row 1: balanced
    np.testing.assert_allclose(ratio[1], 0.5, atol=1e-4)


@pytest.mark.unit
def test_append_dual_nuclei_handles_nan_intensity() -> None:
    """NaN in an intensity column should propagate to derived features, not crash."""
    df = _make_features_df([100.0, float("nan")], [200.0, 100.0])
    append_dual_nuclei_ratio_features(df, primary_channel_idx=0, secondary_channel_idx=2)

    ratio = df["nuclei_C0_C2_ratio"].to_numpy()
    # Row 0: valid inputs -> finite ratio
    assert np.isfinite(ratio[0])
    # Row 1: NaN primary -> NaN derived columns
    assert np.isnan(ratio[1])


@pytest.mark.unit
def test_append_dual_nuclei_skips_when_column_missing(caplog) -> None:
    """Missing secondary intensity column -> no columns added, warning logged."""
    df = pd.DataFrame(
        {
            "object_id": [1, 2],
            "timepoint": [1, 1],
            "gpu_int_mean_C0_nuclei": [100.0, 200.0],
            # secondary channel intensity intentionally omitted
        }
    )
    n_cols_before = len(df.columns)

    with caplog.at_level("WARNING"):
        append_dual_nuclei_ratio_features(df, primary_channel_idx=0, secondary_channel_idx=2)

    assert len(df.columns) == n_cols_before
    assert any("missing intensity column" in rec.message for rec in caplog.records)


@pytest.mark.unit
def test_append_dual_nuclei_skips_when_channels_identical() -> None:
    df = _make_features_df([100.0], [200.0])
    n_cols_before = len(df.columns)
    append_dual_nuclei_ratio_features(df, primary_channel_idx=0, secondary_channel_idx=0)
    assert len(df.columns) == n_cols_before


@pytest.mark.unit
def test_append_dual_nuclei_empty_df_returns_unchanged() -> None:
    df = pd.DataFrame(columns=["object_id", "timepoint"])
    result = append_dual_nuclei_ratio_features(df, primary_channel_idx=0, secondary_channel_idx=1)
    assert result is df
    assert len(result) == 0
