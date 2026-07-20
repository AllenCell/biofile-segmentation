"""Unit tests for pure-NumPy curve fitting (bfs2.analytics.regression)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bfs2.analytics.regression import fit_exponential, fit_linear


@pytest.mark.unit
def test_fit_linear_perfect_line_gives_r2_one_and_correct_coeffs():
    """A noiseless line recovers slope/intercept exactly and r2 == 1."""
    x = [0, 1, 2, 3, 4]
    y = [1.0, 3.0, 5.0, 7.0, 9.0]  # y = 2x + 1

    res = fit_linear(x, y)

    assert res["model"] == "linear"
    assert "error" not in res
    assert res["n"] == 5
    assert res["coeffs"]["slope"] == pytest.approx(2.0)
    assert res["coeffs"]["intercept"] == pytest.approx(1.0)
    assert res["r2"] == pytest.approx(1.0)
    assert res["rmse"] == pytest.approx(0.0, abs=1e-9)
    assert res["equation"].startswith("y = ")
    # Overlay grid is sorted/unique and predictions align with it.
    assert res["x_fit"] == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert res["y_fit"] == pytest.approx([1.0, 3.0, 5.0, 7.0, 9.0])


@pytest.mark.unit
def test_fit_linear_recovers_negative_slope():
    """A decreasing line is fit with a negative slope and r2 == 1."""
    x = [0, 1, 2, 3]
    y = [10.0, 7.0, 4.0, 1.0]  # y = -3x + 10

    res = fit_linear(x, y)

    assert res["coeffs"]["slope"] == pytest.approx(-3.0)
    assert res["coeffs"]["intercept"] == pytest.approx(10.0)
    assert res["r2"] == pytest.approx(1.0)


@pytest.mark.unit
def test_fit_exponential_perfect_curve_gives_r2_near_one():
    """A noiseless y = a*exp(b x) recovers a, b and r2 ~ 1."""
    a, b = 2.5, 0.4
    x = np.array([0, 1, 2, 3, 4, 5], dtype=float)
    y = a * np.exp(b * x)

    res = fit_exponential(x, y)

    assert res["model"] == "exponential"
    assert "error" not in res
    assert res["n"] == 6
    assert res["coeffs"]["a"] == pytest.approx(a, rel=1e-6)
    assert res["coeffs"]["b"] == pytest.approx(b, rel=1e-6)
    assert res["r2"] == pytest.approx(1.0, abs=1e-6)
    assert res["rmse"] == pytest.approx(0.0, abs=1e-6)
    assert "exp" in res["equation"]
    # Predictions on the sorted grid match the original curve.
    assert res["y_fit"] == pytest.approx((a * np.exp(b * np.unique(x))).tolist())


@pytest.mark.unit
def test_fit_exponential_r2_on_original_scale_for_noisy_data():
    """r2 is reported on the original y scale and degrades with noise."""
    rng = np.random.default_rng(0)
    x = np.linspace(0, 4, 30)
    y = 1.5 * np.exp(0.5 * x) * (1.0 + rng.normal(0, 0.05, x.size))
    y = np.abs(y)  # keep strictly positive

    res = fit_exponential(x, y)

    assert "error" not in res
    assert 0.9 < res["r2"] <= 1.0


@pytest.mark.unit
def test_fit_linear_too_few_points_returns_error():
    """Fewer than two points cannot define a line."""
    res = fit_linear([1.0], [2.0])
    assert res == {"model": "linear", "error": res["error"]}
    assert "2 points" in res["error"]


@pytest.mark.unit
def test_fit_linear_all_equal_x_returns_error():
    """A vertical point cloud has an undefined slope."""
    res = fit_linear([3.0, 3.0, 3.0], [1.0, 2.0, 3.0])
    assert "error" in res
    assert "x values are equal" in res["error"]
    assert "coeffs" not in res


@pytest.mark.unit
def test_fit_exponential_non_positive_y_returns_error():
    """Non-positive y leaves too few points for the log-linear fit."""
    res = fit_exponential([0, 1, 2], [-1.0, 0.0, -3.0])
    assert "error" in res
    assert "positive y" in res["error"]


@pytest.mark.unit
def test_fit_exponential_too_few_points_returns_error():
    """A single positive point cannot define an exponential."""
    res = fit_exponential([0, 1, 2], [5.0, -1.0, 0.0])
    assert "error" in res
    assert res["model"] == "exponential"


@pytest.mark.unit
def test_fit_exponential_all_equal_x_returns_error():
    """All-equal x means the growth rate is unidentifiable."""
    res = fit_exponential([2.0, 2.0, 2.0], [1.0, 2.0, 3.0])
    assert "error" in res
    assert "x values are equal" in res["error"]


@pytest.mark.unit
def test_fit_linear_reports_slope_unit_from_x_and_y_units():
    """A volume-vs-time fit with x=min, y=um^3 reports the slope as um^3/min."""
    x = [0, 1, 2, 3, 4]
    y = [1.0, 3.0, 5.0, 7.0, 9.0]  # y = 2x + 1

    res = fit_linear(x, y, x_unit="min", y_unit="um^3")

    assert res["coeff_units"]["slope"] == "um^3/min"
    assert res["coeff_units"]["intercept"] == "um^3"
    assert "um^3/min" in res["equation"]
    # Coefficients themselves are unchanged by the unit labels.
    assert res["coeffs"]["slope"] == pytest.approx(2.0)


@pytest.mark.unit
def test_fit_linear_without_units_is_dimensionless_and_unchanged():
    """Omitting units leaves the slope dimensionless (back-compatible)."""
    x = [0, 1, 2, 3, 4]
    y = [1.0, 3.0, 5.0, 7.0, 9.0]

    res = fit_linear(x, y)

    assert res["coeff_units"]["slope"] is None
    assert res["coeff_units"]["intercept"] is None
    assert res["equation"] == "y = 2 * x + 1"


@pytest.mark.unit
def test_fit_exponential_reports_growth_rate_unit():
    """The exponential growth rate b is reported as 1/<x_unit>."""
    a, b = 2.5, 0.4
    x = np.array([0, 1, 2, 3, 4, 5], dtype=float)
    y = a * np.exp(b * x)

    res = fit_exponential(x, y, x_unit="min", y_unit="um^3")

    assert res["coeff_units"]["a"] == "um^3"
    assert res["coeff_units"]["b"] == "1/min"
    assert "1/min" in res["equation"]


@pytest.mark.unit
def test_fit_linear_drops_non_finite_pairs():
    """NaN/inf rows are dropped before fitting (n reflects clean points)."""
    x = [0, 1, 2, math.nan, 3]
    y = [1.0, 3.0, 5.0, 10.0, 7.0]  # the NaN-x row is dropped

    res = fit_linear(x, y)

    assert res["n"] == 4
    assert res["coeffs"]["slope"] == pytest.approx(2.0)
    assert res["r2"] == pytest.approx(1.0)
