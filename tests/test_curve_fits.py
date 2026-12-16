"""Unit tests for the curve-fit engine (bfs2.analytics.curve_fits)."""

from __future__ import annotations

import json
import math
import os
import re
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from bfs2.analytics import curve_fits as cf
from bfs2.analytics.curve_fits import (
    FLAG_CODES,
    MODEL_SETS,
    MODELS,
    CurveFit,
    FitOptions,
    compare_nested,
    ec_x,
    explain_flags,
    fit_curve,
    fit_groups,
    fit_models,
    fits_to_frame,
    lowess_curve,
)

pytestmark = pytest.mark.unit

# GitHub-hosted runners (the public mirror) are shared 2-4 core VMs where these fits take up to
# 1.5x their CPU budget, so the budgets are tripled there: about twice the slowest hosted run seen.
_CPU_BUDGET_SCALE = 3.0 if os.environ.get("RUNNER_ENVIRONMENT") == "github-hosted" else 1.0

# Vehicle + 9 three-fold doses (1 nM .. 6.6 uM, in uM), 3 replicate wells each.
DOSES = np.array([0.0] + [1e-3 * 3**i for i in range(9)])
X_DOSE = np.repeat(DOSES, 3)
INHIBITOR = {"bottom": 10.0, "top": 100.0, "log_ec50": math.log10(0.3), "hill": -1.2}
AGONIST = {"bottom": 5.0, "top": 80.0, "log_ec50": math.log10(0.05), "hill": 1.5}


def _hill4(x: np.ndarray, bottom: float, top: float, log_ec50: float, hill: float) -> np.ndarray:
    """Reference 4PL written independently of the module (dose 0 -> zero-dose plateau)."""
    with np.errstate(divide="ignore"):
        log_x = np.where(x > 0, np.log10(np.where(x > 0, x, 1.0)), -np.inf)
    with np.errstate(over="ignore", invalid="ignore"):
        frac = 1.0 / (1.0 + np.power(10.0, (log_ec50 - log_x) * hill))
    return bottom + (top - bottom) * np.nan_to_num(frac, nan=0.5)


def _plate(truth: dict[str, float], seed: int, sd: float = 5.0, x: np.ndarray = X_DOSE) -> np.ndarray:
    return _hill4(x, **truth) + np.random.default_rng(seed).normal(0, sd, x.size)


def _cpu_best_of_two(fn) -> float:
    """CPU time of the faster of two runs.

    CPU, not wall: under xdist the wall time of these single-threaded fits roughly doubles
    (the 96-group 4PL went 0.37 -> 1.41 s at -n 32) while the CPU time stays within ~2.5x of
    the 0.35 s it takes alone, so a 2.5 s budget is robust and still fails a 10x regression.
    """
    times = []
    for _ in range(2):
        t0 = time.process_time()
        fn()
        times.append(time.process_time() - t0)
    return min(times)


# --------------------------------------------------------------------------
# Registry and options
# --------------------------------------------------------------------------


def test_models_registry_contains_required_models_with_unique_names():
    required = {
        "constant",
        "linear",
        "poly2",
        "poly3",
        "power",
        "log_linear",
        "exponential",
        "exp_plateau",
        "michaelis_menten",
        "hill4",
        "hill3",
        "hill5",
        "boltzmann",
        "logistic_growth",
        "gompertz",
        "lowess",
    }
    assert required <= set(MODELS)
    for name, spec in MODELS.items():
        assert spec.name == name
        assert spec.label and spec.equation
        if name != "lowess":
            assert spec.func is not None and spec.guess is not None and spec.params


def test_model_sets_reference_registered_models():
    for names in MODEL_SETS.values():
        assert set(names) <= set(MODELS)
    assert MODEL_SETS["dose_response"] == ("constant", "hill4", "hill3")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"weighting": "squared"}, "weighting="),
        ({"ci_method": "profile"}, "ci_method="),
        ({"confidence": 1.0}, "confidence="),
        ({"n_bootstrap": 2}, "n_bootstrap="),
        ({"n_curve": 1}, "n_curve="),
        ({"dose_unit": "mg/mL"}, "molar unit"),
        ({"fixed": {"tpo": 100.0}}, "unknown parameter"),
        ({"fixed": {"top": math.nan}}, "finite numbers"),
    ],
)
def test_fit_options_invalid_values_raise_actionable_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        FitOptions(**kwargs)


@pytest.mark.parametrize(("param", "value"), [("n0", 0), ("A", 0.0), ("km", -1.0)])
def test_fit_options_refuse_a_fixed_divisor_that_is_not_positive(param, value):
    """Regression: a fixed n0 = 0 passed validation and reached ``(K - n0) / n0`` as a ZeroDivisionError."""
    with pytest.raises(ValueError, match=f"Fixed {param} must be > 0"):
        FitOptions(fixed={param: value})
    fit = fit_curve("logistic_growth", np.arange(10.0), np.linspace(1, 10, 10), options=FitOptions(fixed={"n0": 1.0}))
    assert fit.params["n0"] == 1.0


def test_fit_curve_unknown_model_and_bad_lengths_raise():
    with pytest.raises(ValueError, match="Unknown curve model 'hill7'"):
        fit_curve("hill7", [1, 2, 3], [1, 2, 3])
    with pytest.raises(ValueError, match="same length"):
        fit_curve("linear", [1, 2, 3], [1, 2])


def test_fit_curve_weights_must_match_the_weighting():
    with pytest.raises(ValueError, match="needs per-point weights"):
        fit_curve("linear", [1, 2, 3], [1, 2, 3], options=FitOptions(weighting="inverse_variance"))
    with pytest.raises(ValueError, match="does not use them"):
        fit_curve("linear", [1, 2, 3], [1, 2, 3], weights=[1, 1, 1])
    with pytest.raises(ValueError, match="one value per point"):
        fit_curve("linear", [1, 2, 3], [1, 2, 3], weights=[1, 1], options=FitOptions(weighting="inverse_variance"))


def test_module_imports_neither_statsmodels_nor_lmfit():
    source = Path(cf.__file__).read_text(encoding="utf-8")
    assert not re.search(r"^\s*(import|from)\s+(statsmodels|lmfit)\b", source, flags=re.MULTILINE)


# --------------------------------------------------------------------------
# Parameter recovery for every model
# --------------------------------------------------------------------------

_T = np.linspace(0.0, 60.0, 31)
_RECOVERY_CASES = {
    "constant": (_T, lambda x: np.full(x.size, 4.0), {"c": 4.0}),
    "linear": (_T, lambda x: 1.0 + 0.5 * x, {"intercept": 1.0, "slope": 0.5}),
    "poly2": (_T, lambda x: 1.0 - 0.2 * x + 0.01 * x**2, {"c0": 1.0, "c1": -0.2, "c2": 0.01}),
    "poly3": (_T, lambda x: 2.0 + 0.1 * x - 0.01 * x**2 + 2e-4 * x**3, {"c0": 2.0, "c1": 0.1, "c2": -0.01, "c3": 2e-4}),
    "power": (_T[1:], lambda x: 3.0 * x**0.7, {"a": 3.0, "b": 0.7}),
    "log_linear": (np.logspace(-2, 2, 15), lambda x: 5.0 + 2.0 * np.log10(x), {"a": 5.0, "b": 2.0}),
    "exponential": (_T, lambda x: 2.5 * np.exp(0.04 * x), {"a": 2.5, "k": 0.04}),
    "exp_plateau": (
        _T + 10.0,
        lambda x: 50.0 - 40.0 * np.exp(-0.1 * (x - 10.0)),
        {"y0": 10.0, "plateau": 50.0, "k": 0.1},
    ),
    "michaelis_menten": (np.logspace(-1, 2, 15), lambda x: 8.0 * x / (2.0 + x), {"vmax": 8.0, "km": 2.0}),
    "hill4": (X_DOSE, lambda x: _hill4(x, **AGONIST), AGONIST),
    "hill3": (X_DOSE, lambda x: _hill4(x, 5.0, 80.0, -1.0, 1.0), {"bottom": 5.0, "top": 80.0, "log_ec50": -1.0}),
    "boltzmann": (
        np.linspace(-80, 40, 25),
        lambda x: 2.0 + 98.0 / (1.0 + np.exp((-20.0 - x) / 8.0)),
        {"bottom": 2.0, "top": 100.0, "v50": -20.0, "slope": 8.0},
    ),
    "logistic_growth": (
        np.linspace(0, 40, 41),
        lambda t: 300.0 / (1.0 + ((300.0 - 5.0) / 5.0) * np.exp(-0.3 * t)),
        {"n0": 5.0, "K": 300.0, "r": 0.3},
    ),
    "gompertz": (
        np.arange(0, 300, 5.0),
        lambda t: 1200.0 * np.exp(-np.exp(6.0 * math.e / 1200.0 * (40.0 - t) + 1.0)),
        {"A": 1200.0, "mu": 6.0, "lag": 40.0},
    ),
}


@pytest.mark.parametrize("model", sorted(_RECOVERY_CASES))
def test_fit_curve_recovers_noiseless_parameters(model):
    """Each model recovers the parameters that generated noiseless data."""
    x, func, truth = _RECOVERY_CASES[model]
    fit = fit_curve(model, x, func(x))
    assert fit.ok, fit.message
    for name, value in truth.items():
        assert fit.params[name] == pytest.approx(value, rel=1e-3, abs=1e-6), name
    assert fit.r2 == pytest.approx(1.0, abs=1e-6)
    assert len(fit.x_curve) == len(fit.y_curve) == 200
    assert fit.n == len(fit.x_used) == len(fit.residuals)


def test_hill5_recovers_an_asymmetric_curve_and_its_half_max_ec50():
    x = np.repeat(np.array([0.0] + [1e-3 * 2**i for i in range(14)]), 2)
    bottom, top, log_c, hill, s = 0.0, 100.0, -1.0, 1.2, 0.5
    with np.errstate(over="ignore"):
        frac = 1.0 / (1.0 + np.power(10.0, (log_c - np.log10(np.where(x > 0, x, 1e-300))) * hill))
    y = bottom + (top - bottom) * frac**s + np.random.default_rng(3).normal(0, 1.0, x.size)
    fit = fit_curve("hill5", x, y)
    assert fit.ok, fit.message
    assert fit.params["s"] == pytest.approx(s, rel=0.2)
    # Half-maximal dose solves frac**s = 0.5, not log_ec50 when s != 1.
    half_max = 10 ** (log_c - math.log10(0.5 ** (-1 / s) - 1) / hill)
    assert fit.derived["ec50"] == pytest.approx(half_max, rel=0.15)


# --------------------------------------------------------------------------
# Dose-response behaviour
# --------------------------------------------------------------------------


@pytest.mark.parametrize("truth", [INHIBITOR, AGONIST], ids=["inhibitory", "stimulatory"])
def test_hill4_recovers_ec50_within_ten_percent(truth):
    fit = fit_curve("hill4", X_DOSE, _plate(truth, seed=11, sd=3.0))
    assert fit.ok, fit.message
    true_ec50 = 10 ** truth["log_ec50"]
    assert fit.derived["ec50"] == pytest.approx(true_ec50, rel=0.10)
    assert fit.derived["ec50_ci_low"] < fit.derived["ec50"] < fit.derived["ec50_ci_high"]
    assert fit.params["bottom"] <= fit.params["top"]
    assert np.sign(fit.params["hill"]) == np.sign(truth["hill"])
    assert "zero_dose_used_as_asymptote" in fit.flags
    assert fit.band_low and len(fit.band_low) == len(fit.x_curve)
    assert fit.x_curve[0] == pytest.approx(DOSES[1])  # log grid from the lowest dose > 0


def test_hill4_wald_ci_coverage_of_log_ec50_is_nominal():
    covered = 0
    for seed in range(200):
        fit = fit_curve("hill4", X_DOSE, _plate(INHIBITOR, seed=1000 + seed))
        assert fit.ok
        covered += fit.ci_low["log_ec50"] <= INHIBITOR["log_ec50"] <= fit.ci_high["log_ec50"]
    assert 0.90 <= covered / 200 <= 0.99


def test_hill3_on_inhibitory_data_is_reported_with_bottom_below_top():
    fit = fit_curve("hill3", X_DOSE, _plate({**INHIBITOR, "hill": -1.0}, seed=2))
    assert fit.ok
    assert fit.params["bottom"] < fit.params["top"]
    assert "orientation_swapped" in fit.flags
    assert fit.derived["hill"] == -1.0
    # The swapped report still describes a falling curve.
    assert fit.y_curve[0] > fit.y_curve[-1]
    assert fit.derived["ec50"] == pytest.approx(0.3, rel=0.25)


def test_hill4_orientation_swap_permutes_the_covariance():
    """A swapped solution is reported in standard orientation with the matching covariance."""
    y = _plate(INHIBITOR, seed=4)
    fit = fit_curve("hill4", X_DOSE, y)
    problem = cf._make_problem(MODELS["hill4"], X_DOSE, y, {}, 1.0)
    p = np.array([fit.params["top"], fit.params["bottom"], fit.params["log_ec50"], -fit.params["hill"]])
    sol = cf._solve(problem, X_DOSE, y, np.ones(y.size), p, problem.lower, problem.upper)
    swapped = CurveFit(model="hill4")
    cf._summarize(swapped, problem, X_DOSE, y, np.ones(y.size), sol, FitOptions(), "linear", 1.0)
    assert "orientation_swapped" in swapped.flags
    for name in ("bottom", "top", "log_ec50", "hill"):
        assert swapped.params[name] == pytest.approx(fit.params[name], rel=1e-5)
        assert swapped.se[name] == pytest.approx(fit.se[name], rel=1e-3)
    assert swapped.cov["bottom"]["hill"] == pytest.approx(fit.cov["bottom"]["hill"], rel=1e-3)


def test_vehicle_as_zero_dose_asymptote_narrows_the_log_ec50_ci():
    """Doses that miss the top plateau: vehicle wells pin it (drc LL.4 behaviour)."""
    doses = np.array([0.0] + [0.1 * 2**i for i in range(8)])
    x = np.repeat(doses, 3)
    widths_with, widths_without = [], []
    for seed in range(10):
        y = _plate(INHIBITOR, seed=seed, x=x)
        with_vehicle = fit_curve("hill4", x, y)
        without = fit_curve("hill4", x, y, options=FitOptions(include_zero_dose=False))
        assert "zero_dose_used_as_asymptote" in with_vehicle.flags
        assert "zero_dose_excluded" in without.flags
        assert without.n == with_vehicle.n - 3
        assert without.excluded == [0, 1, 2]
        widths_with.append(with_vehicle.ci_high["log_ec50"] - with_vehicle.ci_low["log_ec50"])
        widths_without.append(without.ci_high["log_ec50"] - without.ci_low["log_ec50"])
    assert np.median(widths_with) < 0.6 * np.median(widths_without)


def test_robust_fit_keeps_ec50_close_despite_two_outliers():
    y = _plate(INHIBITOR, seed=1)
    dirty = y.copy()
    dirty[5] += 80.0
    dirty[17] -= 70.0
    clean_ec50 = fit_curve("hill4", X_DOSE, y).derived["ec50"]
    ols = fit_curve("hill4", X_DOSE, dirty).derived["ec50"]
    robust = fit_curve("hill4", X_DOSE, dirty, options=FitOptions(robust=True)).derived["ec50"]
    assert abs(ols - 0.3) / 0.3 > 0.25  # the outliers do bias least squares
    assert robust == pytest.approx(0.3, rel=0.15)
    assert robust == pytest.approx(clean_ec50, rel=0.15)


def test_exclude_outliers_drops_the_planted_points_and_flags_them():
    y = _plate(INHIBITOR, seed=7)
    y[5] += 80.0
    y[17] -= 70.0
    fit = fit_curve("hill4", X_DOSE, y, options=FitOptions(exclude_outliers=True))
    assert fit.ok
    assert "outliers_excluded:2" in fit.flags
    assert fit.excluded == [5, 17]
    assert fit.n == X_DOSE.size - 2
    assert y[5] not in fit.y_used and y[17] not in fit.y_used
    assert fit.derived["ec50"] == pytest.approx(0.3, rel=0.25)


def test_flat_data_gives_no_effect_and_no_overflow():
    y = 50.0 + np.random.default_rng(5).normal(0, 5, X_DOSE.size)
    with np.errstate(all="raise"):  # surfaces any numpy overflow as an exception
        fit = fit_curve("hill4", X_DOSE, y)
    assert fit.ok
    assert "no_dose_effect" in fit.flags
    assert "ec50_ambiguous" in fit.flags or any(f.startswith("param_at_bound:") for f in fit.flags)
    assert math.isnan(fit.derived["ec50"])  # EC values are suppressed without an effect
    assert math.isnan(ec_x(fit, 50)[0])
    json.dumps(fit.to_dict(), allow_nan=False)


@pytest.mark.parametrize(
    ("model", "x", "y", "count_text"),
    [
        ("hill4", [0.1, 1.0, 10.0], [90.0, 50.0, 10.0], "got 3"),
        ("hill4", [0, 0, 0, 1, 1, 1], [1.0, 2, 3, 4, 5, 6], "got 2"),
        ("linear", [2.0, 2.0, 2.0], [1.0, 2.0, 3.0], "got 1"),
        ("exponential", [1.0], [2.0], "got 1"),
    ],
)
def test_too_few_points_or_doses_fail_with_model_and_count(model, x, y, count_text):
    fit = fit_curve(model, x, y)
    assert not fit.ok
    assert MODELS[model].label in fit.message
    assert count_text in fit.message


def test_four_doses_make_hill4_ineligible_so_it_is_not_best():
    x = np.repeat(np.array([1.0, 10.0, 100.0, 1000.0]), 25)
    y = 50 + 10 * np.log10(x) + np.random.default_rng(0).normal(0, 3, x.size)
    fits = {f.model: f for f in fit_models(["constant", "linear", "log_linear", "hill4"], x, y)}
    assert "too_few_doses" in fits["hill4"].flags
    assert not fits["hill4"].best
    assert math.isnan(fits["hill4"].delta_aicc) and math.isnan(fits["hill4"].akaike_weight)
    assert fits["log_linear"].best


def test_hill3_with_fixed_plateaus_takes_the_slope_sign_from_the_data():
    y = _hill4(X_DOSE, 0.0, 100.0, math.log10(0.3), -1.0) + np.random.default_rng(8).normal(0, 2, X_DOSE.size)
    fit = fit_curve("hill3", X_DOSE, y, options=FitOptions(fixed={"bottom": 0.0, "top": 100.0}))
    assert fit.ok
    assert fit.derived["hill"] == -1.0
    assert fit.params["bottom"] == 0.0 and fit.params["top"] == 100.0
    assert fit.se["top"] == 0.0 and fit.fixed == {"bottom": 0.0, "top": 100.0}
    assert set(fit.cov) == {"log_ec50"}
    assert fit.dof == fit.n - 1
    assert fit.derived["ec50"] == pytest.approx(0.3, rel=0.1)


def test_hill4_with_fixed_bottom_and_top_is_a_reduced_model():
    y = _hill4(X_DOSE, 0.0, 100.0, -1.0, 1.0) + np.random.default_rng(9).normal(0, 2, X_DOSE.size)
    fit = fit_curve("hill4", X_DOSE, y, options=FitOptions(fixed={"bottom": 0, "top": 100}))
    assert fit.ok and fit.dof == fit.n - 2
    assert fit.n_free == 2
    assert fit.params["log_ec50"] == pytest.approx(-1.0, abs=0.05)


@pytest.mark.parametrize("model", ["hill4", "hill3", "hill5", "boltzmann"])
def test_a_response_of_order_1e_12_fits_like_the_same_response_in_units(model):
    """Regression: plateau bounds 5e-12 wide were padded by 1e-9 each, crossed, and every start failed."""
    x, y = X_DOSE, _plate(AGONIST, seed=2)
    if model == "boltzmann":  # a sigmoid in x itself
        x = np.repeat(np.linspace(-5.0, 5.0, 11), 3)
        y = 5.0 + 75.0 / (1.0 + np.exp(-x / 1.2)) + np.random.default_rng(2).normal(0, 2, x.size)
    unit = fit_curve(model, x, y / 100.0)
    tiny = fit_curve(model, x, y * 1e-14)
    assert unit.ok and tiny.ok, tiny.message
    # abs=0: approx's default abs=1e-12 alone accepted any plateau of order 1e-12, a collapsed curve included.
    assert tiny.params["bottom"] == pytest.approx(unit.params["bottom"] * 1e-12, rel=1e-3, abs=0.0)
    assert tiny.params["top"] == pytest.approx(unit.params["top"] * 1e-12, rel=1e-3, abs=0.0)
    assert sorted(tiny.flags) == sorted(unit.flags)


def _noisy_case(model: str) -> tuple[np.ndarray, np.ndarray]:
    if model == "hill5":
        return X_DOSE, _plate(AGONIST, seed=4)
    x, func, _ = _RECOVERY_CASES[model]
    y = func(x)
    return x, y + np.random.default_rng(len(model)).normal(0, 0.02 * float(np.ptp(y)) or 0.1, x.size)


@pytest.mark.parametrize("scale", [2.0**-45, 2.0**50], ids=["3e-14", "1e15"])
@pytest.mark.parametrize("model", sorted(set(MODELS) - {"lowess"}))
def test_a_rescaled_response_rescales_exactly_the_y_unit_parameters(model, scale):
    """Regression (W5-20): the optimizer's tolerances are absolute, so at 1e-12 it accepted the flat start
    (bottom == top) as converged, and at 1e17 the units alone made the covariance look rank deficient."""
    x, y = _noisy_case(model)
    ref = fit_curve(model, x, y)
    fit = fit_curve(model, x, y * scale)
    assert ref.ok and fit.ok, fit.message
    assert sorted(fit.flags) == sorted(ref.flags)
    for name, value in ref.params.items():
        unit = scale if name in MODELS[model].y_scaled else 1.0
        spread = ref.se[name] if math.isfinite(ref.se[name]) else 0.0
        assert abs(fit.params[name] / unit - value) <= 1e-6 * max(abs(value), spread), name
        assert fit.se[name] / unit == pytest.approx(ref.se[name], rel=1e-4), name


@pytest.mark.parametrize("model", ["hill3", "hill4", "hill5"])
def test_a_large_baseline_under_a_dose_response_shifts_only_the_plateaus(model):
    """Regression (W7-02): residuals and plateau bounds were scaled by the response's magnitude, so on a
    baseline of 1e8 both were about 1e-6 wide, the bound-scaled gradient was below gtol at the start, and
    the start (bottom 1.96, top 99.5, log EC50 -1.34) came back as a converged fit."""
    x = np.logspace(-3, 1, 30)
    curve = 100.0 * x / (0.05 + x)
    ref = fit_curve(model, x, curve)
    fit = fit_curve(model, x, 1e8 + curve)
    assert ref.ok and fit.ok, fit.message
    assert fit.params["log_ec50"] == pytest.approx(ref.params["log_ec50"], abs=1e-7)
    assert fit.params["log_ec50"] == pytest.approx(math.log10(0.05), abs=1e-6)
    for name in ("bottom", "top"):
        assert fit.params[name] - 1e8 == pytest.approx(ref.params[name], abs=1e-6), name
    assert sorted(fit.flags) == sorted(ref.flags)


@pytest.mark.parametrize("model", sorted(name for name, m in MODELS.items() if m.y_level))
def test_a_baseline_of_1e8_shifts_exactly_the_level_parameters(model):
    """Regression (W7-02): the curve was evaluated on the baseline and the baseline subtracted from y again,
    which left the finite-difference Jacobian a few significant bits; a noisy 4PL moved by 1.5%."""
    x, y = _noisy_case(model)
    ref = fit_curve(model, x, y)
    fit = fit_curve(model, x, 1e8 + y)
    assert ref.ok and fit.ok, fit.message
    assert sorted(fit.flags) == sorted(ref.flags)
    for name, value in ref.params.items():
        shift = 1e8 if name in MODELS[model].y_level else 0.0
        spread = ref.se[name] if math.isfinite(ref.se[name]) else 0.0
        assert abs(fit.params[name] - shift - value) <= 1e-4 * max(abs(value), spread), name
        assert fit.se[name] == pytest.approx(ref.se[name], rel=1e-3), name


@pytest.mark.parametrize("model", ["hill3", "hill4"])
def test_a_fixed_plateau_on_a_baseline_is_measured_from_the_same_center(model):
    x, y = X_DOSE, _plate(AGONIST, seed=2)
    ref = fit_curve(model, x, y, options=FitOptions(fixed={"top": 80.0}))
    fit = fit_curve(model, x, 1e8 + y, options=FitOptions(fixed={"top": 1e8 + 80.0}))
    assert ref.ok and fit.ok, fit.message
    assert fit.params["log_ec50"] == pytest.approx(ref.params["log_ec50"], abs=1e-6)
    assert fit.params["bottom"] - 1e8 == pytest.approx(ref.params["bottom"], abs=1e-5)
    assert fit.params["top"] == 1e8 + 80.0


def test_every_models_level_parameters_move_with_a_baseline():
    """A ``y_level`` parameter is measured from the response's center, which is only the same curve when
    adding c to each of them adds c to the model."""
    x = np.linspace(0.5, 5.0, 9)
    for model in MODELS.values():
        assert set(model.y_level) <= set(model.y_scaled), model.name
        if not model.y_level:
            continue
        assert model.func is not None
        params = [1.0 + 0.25 * i for i in range(len(model.params))]
        shifted = [p + 7.0 if name in model.y_level else p for name, p in zip(model.params, params, strict=True)]
        np.testing.assert_allclose(model.func(x, *shifted), model.func(x, *params) + 7.0, rtol=1e-12, atol=1e-12)


def test_spread_scale_measures_the_variation_and_falls_back_to_the_magnitude():
    assert cf._spread_scale(np.array([1e8, 1e8 + 100.0])) == 64.0  # max |y - midrange| = 50
    assert cf._spread_scale(np.array([1e8, 1e8 + 100.0]), np.array([1.0, 4.0])) == 256.0  # weighted: 200
    assert cf._spread_scale(np.array([np.nan, 2.0, 6.0])) == 4.0  # the midrange of what is finite
    assert cf._spread_scale(np.array([3.0, 3.0])) == 4.0  # no variation: the magnitude
    assert cf._spread_scale(np.zeros(3)) == 1.0


def test_a_weight_whose_square_overflows_does_not_escape_the_solver():
    """Regression (W7-03): the cost was rescaled by r_scale**2, a Python float power that raised OverflowError
    for a weighted response near 2**520 even when the fit was exact."""
    x = np.linspace(0.1, 9.0, 10)
    y, w = np.full(10, 2.0**40), np.full(10, 2.0**960)
    fit = fit_curve("constant", x, y, weights=w, options=FitOptions(weighting="inverse_variance"))
    assert fit.ok, fit.message
    assert fit.params["c"] == 2.0**40 and fit.rss == 0.0
    problem = cf._make_problem(MODELS["constant"], x, y, {}, 1.0)
    exact = cf._solve(problem, x, y, np.sqrt(w), np.array([2.0**40]), problem.lower, problem.upper)
    assert exact.success and exact.cost == 0.0
    steps = y * (1.0 + (x > 4.0))  # a true cost of about 2**1040: past float range
    beyond = cf._solve(problem, x, steps, np.sqrt(w), np.array([2.0**40]), problem.lower, problem.upper)
    assert beyond.cost == math.inf


@pytest.mark.parametrize("model", ["constant", "linear", "hill4"])
@pytest.mark.parametrize("robust", [False, True])
def test_weights_whose_sums_of_squares_overflow_fail_the_fit_with_a_reason(model, robust):
    """Regression: the fit summary squared the weighted response's scale (and, robust, the residuals' robust
    scale) as Python floats, which raised OverflowError out of fit_curve for y up to 1e100 (the largest it
    accepts) with inverse-variance weights of 1e308. Those weighted sums of squares overflow float64, so no
    statistic of the fit means anything: it fails and says why."""
    x = np.linspace(0.1, 9.0, 10)
    y = 1e100 * (0.5 + 0.05 * x + 0.01 * np.sin(7.0 * x))
    options = FitOptions(weighting="inverse_variance", robust=robust)
    fit = fit_curve(model, x, y, weights=np.full(10, 1e308), options=options)
    assert not fit.ok
    assert "overflow" in fit.message and "Rescale the weights" in fit.message, fit.message


def test_a_flat_response_whose_round_off_floor_overflows_is_still_flat():
    """The round-off floor of a sum of squares, n * (1e-12 * max|y * sqrt(w)|)**2, overflows float64 here (its
    square alone is 1e310) while the fit's own sums of squares do not: the floor is inf rather than an
    OverflowError, and a constant fit to a constant is flat, with an R2 of 1."""
    x = np.linspace(0.1, 9.0, 10)
    fit = fit_curve(
        "constant", x, np.full(10, 1e100), weights=np.full(10, 1e134), options=FitOptions(weighting="inverse_variance")
    )
    assert fit.ok, fit.message
    assert fit.params["c"] == pytest.approx(1e100, rel=1e-15) and math.isfinite(fit.rss) and fit.r2 == 1.0
    assert math.isinf(fit.aicc)  # log(max(rss, floor)) of an infinite floor


def test_every_models_y_unit_parameters_are_its_own():
    for model in MODELS.values():
        assert set(model.y_scaled) <= set(model.params), model.name
        assert bool(model.y_scaled) == bool(model.params), model.name  # every parametric model has a y unit


def test_power_of_two_scale_is_exact_and_ignores_what_is_not_finite():
    assert cf._power_of_two_scale(np.array([3.0, -100.0])) == 128.0
    assert cf._power_of_two_scale(np.array([64.0])) == 128.0  # strictly above: |values| / scale < 1
    assert cf._power_of_two_scale(np.array([1e-14, np.nan, -np.inf])) == 2.0**-46
    for nothing in (np.zeros(3), np.array([]), np.array([np.nan, np.inf])):
        assert cf._power_of_two_scale(nothing) == 1.0
    y = np.array([0.3, 7.1, 1e-3])
    assert np.array_equal(y / cf._power_of_two_scale(y) * cf._power_of_two_scale(y), y)


def test_covariance_rank_test_ignores_the_units_of_the_parameters():
    rng = np.random.default_rng(0)
    jac = rng.normal(size=(20, 2))
    plain = cf._covariance(jac, 2.0, 2)
    unit = np.array([1e-16, 1.0])  # a first parameter in units of a 1e-16 response
    in_units = jac / unit  # the same Jacobian with respect to that parameter in its own units
    assert np.isinf(cf._covariance(in_units, 2.0, 2)).all()  # the units alone trip the rank test
    scaled = cf._covariance(in_units, 2.0, 2, unit)
    np.testing.assert_allclose(scaled, plain * np.outer(unit, unit), rtol=1e-12)
    assert np.isinf(cf._covariance(np.c_[jac[:, :1], 2 * jac[:, :1]], 2.0, 2, unit)).all()  # a real deficiency


def test_clip_start_stays_inside_bounds_narrower_than_its_pad():
    lower, upper = np.array([-1e-12, -np.inf, 0.0]), np.array([4e-12, np.inf, 1.0])
    start = cf._clip_start([1e-6, 5.0, 0.0], lower, upper)
    assert np.all(start > lower) and np.all(start < upper)
    assert start[1] == 5.0 and start[2] == pytest.approx(1e-9)


def test_hill5_needs_seven_doses_to_be_ranked():
    x = np.repeat(np.logspace(-2, 1, 6), 3)
    fit = fit_curve("hill5", x, _plate(AGONIST, seed=1, x=x))
    assert "too_few_doses" in fit.flags


def test_ec50_outside_the_dose_range_is_flagged_as_extrapolated():
    x = np.repeat(np.logspace(-3, -1, 6), 3)  # all doses far below EC50 = 3
    y = _hill4(x, 0.0, 100.0, math.log10(3.0), 1.0) + np.random.default_rng(1).normal(0, 0.5, x.size)
    fit = fit_curve("hill4", x, y)
    assert fit.ok
    assert "ec50_extrapolated" in fit.flags
    assert "plateau_not_reached" in fit.flags


def test_steep_hill_slope_is_flagged_step_like():
    x = np.repeat(np.logspace(-2, 2, 12), 3)
    y = _hill4(x, 0.0, 100.0, 0.0, 8.0) + np.random.default_rng(2).normal(0, 1, x.size)
    fit = fit_curve("hill4", x, y)
    assert "step_like_hill" in fit.flags


def test_pec50_requires_a_molar_dose_unit():
    y = _plate(AGONIST, seed=3)
    assert "pec50" not in fit_curve("hill4", X_DOSE, y).derived
    fit = fit_curve("hill4", X_DOSE, y, options=FitOptions(dose_unit="uM"))
    assert fit.derived["pec50"] == pytest.approx(6.0 - math.log10(fit.derived["ec50"]))
    assert fit.derived["pec50_ci_low"] < fit.derived["pec50"] < fit.derived["pec50_ci_high"]


def test_boltzmann_on_a_dilution_series_suggests_a_hill_model():
    y = _plate(AGONIST, seed=6)[3:]
    fit = fit_curve("boltzmann", X_DOSE[3:], y)
    assert "log_spaced_x" in fit.flags


def test_negative_x_is_reported_as_out_of_domain_for_power_law():
    fit = fit_curve("power", [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.2, 5.1, 6.3])
    assert fit.ok
    assert "x_out_of_domain:1" in fit.flags and "zero_dose_excluded" in fit.flags
    assert fit.excluded == [0, 1]
    assert fit.n == 4


# --------------------------------------------------------------------------
# Growth and general models
# --------------------------------------------------------------------------


def test_exponential_decay_to_noisy_baseline_uses_all_points():
    """The old log-linear fit dropped y <= 0 and returned k ~ -0.05 for a true -0.08."""
    x = np.linspace(0, 60, 50)
    ks = []
    for seed in range(20):
        y = 100.0 * np.exp(-0.08 * x) + np.random.default_rng(seed).normal(0, 3, x.size)
        assert np.any(y <= 0)
        fit = fit_curve("exponential", x, y)
        assert fit.ok and fit.n == x.size
        ks.append(fit.params["k"])
    assert np.mean(ks) == pytest.approx(-0.08, rel=0.05)
    assert fit.derived["half_time"] == pytest.approx(math.log(2) / abs(fit.params["k"]))
    assert fit.derived["half_time_ci_low"] < fit.derived["half_time"] < fit.derived["half_time_ci_high"]


def test_exponential_growth_reports_doubling_time():
    x = np.linspace(0, 40, 21)
    y = 10.0 * np.exp(0.05 * x) * (1 + np.random.default_rng(0).normal(0, 0.02, x.size))
    fit = fit_curve("exponential", x, y)
    assert fit.derived["doubling_time"] == pytest.approx(math.log(2) / 0.05, rel=0.05)


def test_logistic_on_early_phase_data_flags_the_unreached_plateau():
    t = np.arange(0, 48, 2.0)
    y = 5.0 * np.exp(0.08 * t) + np.random.default_rng(3).normal(0, 1, t.size)
    fit = fit_curve("logistic_growth", t, y)
    assert fit.ok
    assert "plateau_not_reached" in fit.flags
    assert "param_at_bound:K" in fit.flags or fit.params["K"] <= 100 * y.max()
    assert fit.derived["doubling_time"] == pytest.approx(math.log(2) / fit.params["r"])
    assert fit.derived["x0"] == 0.0


def test_gompertz_recovers_asymptote_rate_and_lag_from_noisy_data():
    t = np.arange(0, 300, 5.0)
    y = 1200.0 * np.exp(-np.exp(6.0 * math.e / 1200.0 * (40.0 - t) + 1.0))
    y = y + np.random.default_rng(1).normal(0, 20, t.size)
    fit = fit_curve("gompertz", t, y)
    assert fit.ok
    assert fit.params["A"] == pytest.approx(1200, rel=0.03)
    assert fit.params["mu"] == pytest.approx(6.0, rel=0.05)
    assert fit.params["lag"] == pytest.approx(40.0, abs=3.0)
    assert "plateau_not_reached" not in fit.flags


def test_growth_models_refuse_non_positive_data_with_a_message():
    fit = fit_curve("gompertz", [0, 1, 2, 3], [-1.0, -2.0, -3.0, -4.0])
    assert not fit.ok
    assert "Gompertz" in fit.message and "positive y" in fit.message


def test_poly2_reports_its_vertex():
    x = np.linspace(-5, 5, 21)
    fit = fit_curve("poly2", x, 3.0 + (x - 1.0) ** 2)
    assert fit.derived["vertex_x"] == pytest.approx(1.0)
    assert fit.derived["vertex_y"] == pytest.approx(3.0)


def test_linear_fit_to_a_parabola_has_nonrandom_residuals():
    x = np.linspace(0, 10, 40)
    fit = fit_curve("linear", x, (x - 5.0) ** 2)
    assert "nonrandom_residuals" in fit.flags
    assert fit.runs_p < 0.05


# --------------------------------------------------------------------------
# Weighting, bootstrap and convergence
# --------------------------------------------------------------------------


def test_inverse_variance_weights_pull_the_fit_toward_precise_points():
    x = np.array([0.0, 1, 2, 3, 4, 5])
    y = np.array([0.0, 1, 2, 3, 4, 10])  # last point is off the line
    weights = np.array([100.0, 100, 100, 100, 100, 0.01])
    plain = fit_curve("linear", x, y)
    weighted = fit_curve("linear", x, y, weights=weights, options=FitOptions(weighting="inverse_variance"))
    assert weighted.params["slope"] == pytest.approx(1.0, abs=0.01)
    assert plain.params["slope"] > 1.3


def test_relative_and_binomial_weighting_fit_and_validate_ranges():
    x = np.linspace(0, 10, 20)
    y = 2.0 * np.exp(0.2 * x) * (1 + np.random.default_rng(0).normal(0, 0.05, x.size))
    relative = fit_curve("exponential", x, y, options=FitOptions(weighting="relative"))
    assert relative.params["k"] == pytest.approx(0.2, rel=0.05)

    doses = np.repeat(np.logspace(-2, 2, 9), 2)
    frac = _hill4(doses, 0.0, 1.0, 0.0, 1.0)
    counts = np.full(doses.size, 200.0)
    binomial = fit_curve("hill4", doses, frac, weights=counts, options=FitOptions(weighting="binomial"))
    assert binomial.ok and binomial.derived["ec50"] == pytest.approx(1.0, rel=0.01)

    bad = fit_curve("hill4", doses, frac * 500, weights=counts, options=FitOptions(weighting="binomial"))
    assert not bad.ok and "binomial weighting" in bad.message


@pytest.mark.parametrize("weighting", ["relative", "binomial"])
def test_model_specific_weights_enter_aicc_as_the_weighted_likelihood(weighting):
    """Regression: relative/binomial weights come from each model's own fit, so AICc must carry -sum(ln w).

    Without it two models were ranked on RSS of differently weighted residuals. Each model's weights
    are rebuilt here from its unweighted fit (the first pass of the weighted one).
    """
    x = np.repeat(np.logspace(-2, 2, 9), 3)
    rng = np.random.default_rng(5)
    counts = np.full(x.size, 80.0) if weighting == "binomial" else None
    truth = _hill4(x, 0.05, 0.9, 0.0, 1.0)
    y = rng.binomial(80, truth) / 80.0 if counts is not None else truth * (1 + rng.normal(0, 0.1, x.size))
    options = FitOptions(weighting=weighting)
    fits = {f.model: f for f in fit_models(["constant", "hill4", "hill3"], x, y, weights=counts, options=options)}
    for model, fit in fits.items():
        plain = fit_curve(model, x, y)
        yhat = np.asarray(plain.y_used) - np.asarray(plain.residuals)
        w = cf._weights_from_fit(weighting, np.asarray(plain.y_used), yhat, counts)
        n, kk = fit.n, fit.n_free + 1
        rss = float(np.sum(w * np.asarray(fit.residuals) ** 2))
        expected = n * math.log(rss / n) - float(np.sum(np.log(w))) + 2 * kk + 2 * kk * (kk + 1) / (n - kk - 1)
        assert fit.aicc == pytest.approx(expected, rel=1e-9, abs=1e-6), model
    assert sum(f.akaike_weight for f in fits.values()) == pytest.approx(1.0)


def test_relative_weights_on_an_all_zero_response_warn_nothing():
    zeros = np.zeros(6)
    tiny = np.full(6, 1e-160)  # squares to a subnormal: an overflow rather than a divide
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # numpy's divide-by-zero / overflow RuntimeWarning would raise
        # The weight of a zero fit stays what it was (inf).
        assert np.array_equal(cf._weights_from_fit("relative", zeros, zeros, None), np.full(6, np.inf))
        assert np.isinf(cf._weights_from_fit("relative", tiny, tiny, None)).all()
        fit = fit_curve("linear", [0.1, 0.3, 1, 3, 10, 30], zeros, options=FitOptions(weighting="relative"))
    assert not fit.ok and "did not converge" in fit.message


def test_bootstrap_ci_brackets_the_estimate_and_is_reproducible():
    y = _plate(INHIBITOR, seed=12)
    options = FitOptions(ci_method="bootstrap", n_bootstrap=60, seed=4)
    fit = fit_curve("hill4", X_DOSE, y, options=options)
    again = fit_curve("hill4", X_DOSE, y, options=options)
    assert fit.derived["bootstrap_success"] >= 0.8
    assert fit.ci_low["log_ec50"] < fit.params["log_ec50"] < fit.ci_high["log_ec50"]
    assert fit.ci_low["bottom"] < fit.ci_high["bottom"] < fit.ci_low["top"]  # replicates share orientation
    assert fit.ci_low == again.ci_low
    assert fit.derived["ec50_ci_low"] == pytest.approx(10 ** fit.ci_low["log_ec50"])


def test_bootstrap_without_replicates_resamples_residuals():
    x = np.linspace(0, 10, 15)
    y = 1.0 + 0.5 * x + np.random.default_rng(0).normal(0, 0.2, x.size)
    boot = fit_curve("linear", x, y, options=FitOptions(ci_method="bootstrap", n_bootstrap=200))
    wald = fit_curve("linear", x, y)
    assert boot.derived["bootstrap_success"] == 1.0
    assert boot.ci_low["slope"] < boot.params["slope"] < boot.ci_high["slope"]
    boot_width = boot.ci_high["slope"] - boot.ci_low["slope"]
    wald_width = wald.ci_high["slope"] - wald.ci_low["slope"]
    assert 0.6 < boot_width / wald_width < 1.4


def test_failed_convergence_returns_a_message_naming_model_and_remedy(monkeypatch):
    def never_converges(fun, x0, **kwargs):
        x0 = np.asarray(x0, float)
        return SimpleNamespace(
            x=x0,
            cost=1.0,
            fun=fun(x0),
            jac=np.zeros((1, x0.size)),
            active_mask=np.zeros(x0.size, int),
            success=False,
            status=0,
            message="max nfev",
        )

    monkeypatch.setattr(cf.optimize, "least_squares", never_converges)
    fit = fit_curve("hill4", X_DOSE, _plate(INHIBITOR, seed=0))
    assert not fit.ok
    assert "did_not_converge" in fit.flags
    assert fit.message.startswith("4PL (Hill) did not converge (maximum function evaluations reached)")
    assert "Try 3PL" in fit.message
    assert explain_flags(fit)[fit.flags.index("did_not_converge")] == fit.message


def test_singular_covariance_is_flagged_unidentifiable():
    # Two of the three exp_plateau parameters trade off exactly on a straight line at y0.
    fit = fit_curve("exp_plateau", [0.0, 1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0, 5.0])
    assert fit.ok
    assert "unidentifiable" in fit.flags or any(f.startswith("param_at_bound") for f in fit.flags)
    json.dumps(fit.to_dict(), allow_nan=False)


_X10 = np.linspace(0, 9, 10)
_RNG_Y = np.random.default_rng(0).random(10)
_DEGENERATE = {
    "all_zero_y": (_X10, np.zeros(10)),  # used to raise 'math domain error' in AICc
    "constant_y": (_X10, np.full(10, 7.0)),
    "tiny_y": (_X10, 1e-300 * (1 + _RNG_Y)),
    "one_x": (np.full(10, 3.0), _RNG_Y),
    "two_x": (np.repeat([1.0, 2.0], 5), _RNG_Y),
    "negative_x": (_X10 - 20, _RNG_Y),
    "inf_and_nan": (np.r_[_X10, 10.0, np.nan], np.r_[_RNG_Y, np.inf, 1.0]),
    "empty": (np.array([]), np.array([])),
    "unix_time_x": (1e9 + _X10, _RNG_Y),  # used to overflow in the exponential and power fits
    "negative_y": (_X10, -1 - _RNG_Y),
    "step": (_X10, (_X10 > 4).astype(float)),
}


@pytest.mark.parametrize("case", sorted(_DEGENERATE))
def test_degenerate_inputs_never_raise_or_warn(case):
    x, y = _DEGENERATE[case]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for options in (FitOptions(), FitOptions(robust=True, exclude_outliers=True)):
            for fit in fit_models(list(MODELS), x, y, options=options):
                json.dumps(fit.to_dict(), allow_nan=False)
                assert len(explain_flags(fit)) == len(fit.flags)
                assert fit.ok or fit.message


def test_values_too_large_to_square_are_refused_with_a_message():
    y = 1e300 * (1 + _RNG_Y)
    fit = fit_curve("linear", _X10, y)
    assert not fit.ok and "too large" in fit.message and "Rescale" in fit.message
    assert not lowess_curve(_X10, y).ok


def test_exponential_on_absolute_timestamps_is_anchored_at_the_first_x():
    t = 1.7e9 + np.arange(0, 600, 30.0)  # Unix seconds
    fit = fit_curve("exponential", t, 50.0 * np.exp(0.002 * (t - t[0])))
    assert fit.ok
    assert fit.derived["x0"] == t[0]
    assert fit.params["a"] == pytest.approx(50.0, rel=1e-6)
    assert fit.params["k"] == pytest.approx(0.002, rel=1e-6)


# --------------------------------------------------------------------------
# Model selection
# --------------------------------------------------------------------------


def _selection_hits(models, generate, n_runs=50):
    hits = 0
    for seed in range(n_runs):
        x, y, truth = generate(np.random.default_rng(seed))
        best = [f.model for f in fit_models(models, x, y) if f.best]
        hits += best == [truth]
    return hits / n_runs


_XL = np.linspace(0, 10, 30)
_TG = np.arange(0, 48, 2.0)


@pytest.mark.parametrize(
    ("models", "generate"),
    [
        (["linear", "poly2"], lambda r: (_XL, 2 + 0.5 * _XL + r.normal(0, 0.5, _XL.size), "linear")),
        (["linear", "poly2"], lambda r: (_XL, 2 + 0.5 * _XL + 0.08 * _XL**2 + r.normal(0, 0.5, _XL.size), "poly2")),
        (
            ["exponential", "logistic_growth"],
            lambda r: (_TG, 5 * np.exp(0.06 * _TG) * (1 + r.normal(0, 0.05, _TG.size)), "exponential"),
        ),
        (
            ["exponential", "logistic_growth"],
            lambda r: (_TG, 100 / (1 + 19 * np.exp(-0.25 * _TG)) + r.normal(0, 2, _TG.size), "logistic_growth"),
        ),
    ],
    ids=["linear", "poly2", "exponential", "logistic"],
)
def test_aicc_picks_the_generating_model_in_nine_of_ten_runs(models, generate):
    assert _selection_hits(models, generate) >= 0.9


def test_fit_models_akaike_weights_sum_to_one_and_mark_one_best():
    fits = fit_models(["constant", "hill4", "hill3"], X_DOSE, _plate(INHIBITOR, seed=3))
    weights = [f.akaike_weight for f in fits]
    assert sum(weights) == pytest.approx(1.0)
    assert sum(f.best for f in fits) == 1
    assert min(f.delta_aicc for f in fits) == 0.0
    hill4 = next(f for f in fits if f.model == "hill4")
    assert 0.0 <= hill4.derived["p_vs_hill3"] <= 1.0
    assert hill4.p_vs_constant < 1e-6


def test_fit_models_with_a_fixed_hill_slope_ranks_without_the_nested_test():
    """A fixed slope leaves hill4 with hill3's free parameters: no F-test, and no ValueError."""
    fits = {
        f.model: f
        for f in fit_models(
            ["constant", "hill4", "hill3"], X_DOSE, _plate(INHIBITOR, seed=3), options=FitOptions(fixed={"hill": -1.0})
        )
    }
    assert all(f.ok for f in fits.values())
    assert fits["hill4"].dof == fits["hill3"].dof
    assert "p_vs_hill3" not in fits["hill4"].derived
    assert sum(f.best for f in fits.values()) == 1


def test_a_fit_with_too_few_points_for_aicc_is_flagged_not_silently_unranked():
    """AICc with K = k + 1 needs n >= k + 3; at n = k + 2 it is infinite, and the flag must say why."""
    x = np.array([0.0, 0.01, 0.1, 1.0, 10.0, 100.0])
    y = _hill4(x, 10.0, 100.0, 0.0, 1.0) + np.array([1.0, -1.0, 2.0, -2.0, 1.0, 0.5])
    fits = {f.model: f for f in fit_models(["constant", "hill4", "hill3"], x, y)}
    hill4 = fits["hill4"]
    assert hill4.ok and hill4.n == 6 and math.isinf(hill4.aicc)
    assert "too_few_points" in hill4.flags and not hill4.best
    assert "needs at least 7" in explain_flags(hill4)[hill4.flags.index("too_few_points")]
    assert "too_few_points" not in fits["hill3"].flags  # n = 6 = k + 3
    assert math.isfinite(fits["hill3"].aicc)


@pytest.mark.parametrize("value", [0.0, 3.3, 37.3])
@pytest.mark.parametrize("model", ["hill4", "hill3", "linear", "exponential"])
def test_a_flat_response_is_no_effect_whatever_its_round_off(model, value):
    """y with no variation beyond round-off: never a significant effect, no EC50, an R2 in [0, 1]."""
    fit = fit_curve(model, X_DOSE, np.full(X_DOSE.size, value))
    assert fit.ok
    assert fit.p_vs_constant == 1.0
    assert "no_dose_effect" in fit.flags
    assert 0.0 <= fit.r2 <= 1.0
    if MODELS[model].zero_dose_asymptote:
        assert math.isnan(fit.derived["ec50"])


def test_fit_models_prefers_the_simpler_of_indistinguishable_models():
    """poly2 has the lower AICc here, but by less than 2, so linear is chosen."""
    x = np.linspace(0, 10, 30)
    y = 1 + 2 * x + 0.015 * x**2 + np.random.default_rng(0).normal(0, 1, x.size)
    fits = {f.model: f for f in fit_models(["poly2", "linear"], x, y)}
    assert fits["poly2"].delta_aicc == 0.0
    assert 0.0 < fits["linear"].delta_aicc < 2.0
    assert fits["linear"].best and not fits["poly2"].best
    assert "indistinguishable" in fits["linear"].flags


def test_fit_models_does_not_rank_fits_on_different_points():
    x = np.array([0.0, 1, 2, 3, 4, 5, 6, 7])
    y = 1 + 2 * x + np.random.default_rng(1).normal(0, 0.1, x.size)
    fits = {f.model: f for f in fit_models(["linear", "power"], x, y)}
    assert "different_points" in fits["power"].flags
    assert math.isnan(fits["power"].akaike_weight)
    assert fits["linear"].best and fits["linear"].akaike_weight == 1.0


def test_fit_models_with_bic_and_unknown_criterion():
    fits = fit_models(["linear", "poly2"], _XL, 1 + _XL, criterion="bic")
    assert [f.model for f in fits if f.best] == ["linear"]
    with pytest.raises(ValueError, match="criterion="):
        fit_models(["linear"], _XL, _XL, criterion="aic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown curve model"):
        fit_models(["linear", "cubic"], _XL, _XL)


def test_compare_nested_matches_a_hand_computed_f_test():
    from scipy import stats

    x = np.linspace(0, 10, 25)
    y = 1 + 0.3 * x + 0.05 * x**2 + np.random.default_rng(2).normal(0, 0.5, x.size)
    simple, complex_ = fit_curve("linear", x, y), fit_curve("poly2", x, y)
    rss1 = float(np.sum((y - np.polyval(np.polyfit(x, y, 1), x)) ** 2))
    rss2 = float(np.sum((y - np.polyval(np.polyfit(x, y, 2), x)) ** 2))
    f_hand = ((rss1 - rss2) / 1) / (rss2 / (x.size - 3))
    f_stat, p = compare_nested(simple, complex_)
    assert f_stat == pytest.approx(f_hand, rel=1e-6)
    assert p == pytest.approx(stats.f.sf(f_hand, 1, x.size - 3), rel=1e-6)
    with pytest.raises(ValueError, match="fewer parameters"):
        compare_nested(complex_, simple)
    with pytest.raises(ValueError, match="same points"):
        compare_nested(fit_curve("constant", x[:-1], y[:-1]), complex_)
    assert all(math.isnan(v) for v in compare_nested(fit_curve("linear", [1.0], [1.0]), complex_))


def test_ec_x_matches_the_closed_form_for_rising_and_falling_curves():
    rising = fit_curve("hill4", X_DOSE, _plate(AGONIST, seed=5, sd=2.0))
    ec50, h = rising.derived["ec50"], rising.params["hill"]
    for pct in (10, 20, 80, 90):
        value, (lo, hi) = ec_x(rising, pct)
        assert value == pytest.approx(ec50 * (pct / (100 - pct)) ** (1 / h), rel=1e-9)
        assert lo < value < hi
    # On a falling curve ECx is still the dose with x% of the effect from the zero-dose plateau.
    falling = fit_curve("hill4", X_DOSE, _plate(INHIBITOR, seed=5, sd=2.0))
    value, _ = ec_x(falling, 80)
    p = falling.params
    response = _hill4(np.array([value]), p["bottom"], p["top"], p["log_ec50"], p["hill"])[0]
    assert (p["top"] - response) / (p["top"] - p["bottom"]) == pytest.approx(0.8, rel=1e-6)
    assert rising.derived["ec90"] == pytest.approx(ec_x(rising, 90)[0])
    with pytest.raises(ValueError, match="hill3, hill4 or hill5"):
        ec_x(fit_curve("linear", _XL, _XL), 50)
    with pytest.raises(ValueError, match="between 0 and 100"):
        ec_x(rising, 100)


# --------------------------------------------------------------------------
# LOWESS
# --------------------------------------------------------------------------


def test_lowess_follows_a_sine_and_scales_to_twenty_thousand_points():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 5000)
    fit = lowess_curve(x, np.sin(x) + rng.normal(0, 0.3, x.size), frac=0.2)
    assert fit.ok and fit.model == "lowess"
    assert np.max(np.abs(np.array(fit.y_curve) - np.sin(np.array(fit.x_curve)))) < 0.3
    assert math.isnan(fit.aicc)

    big_x = rng.uniform(0, 10, 20_000)
    big_y = np.sin(big_x) + rng.normal(0, 0.3, big_x.size)
    assert _cpu_best_of_two(lambda: lowess_curve(big_x, big_y)) < 2.5


def test_lowess_matches_a_direct_implementation_on_small_data():
    rng = np.random.default_rng(1)
    x = np.sort(rng.uniform(0, 10, 120))
    y = np.sin(x) + rng.normal(0, 0.3, x.size)
    r = math.ceil(0.3 * x.size)

    def smooth(points, robust):
        out = []
        for x0 in points:
            d = np.abs(x - x0)
            h = np.partition(d, r - 1)[r - 1]
            w = np.clip(1 - (d / h) ** 3, 0, 1) ** 3 * robust
            coef = np.polyfit(x - x0, y, 1, w=np.sqrt(w))
            out.append(coef[1])
        return np.array(out)

    robust = np.ones(x.size)
    for _ in range(2):
        resid = y - smooth(x, robust)
        robust = np.clip(1 - (resid / (6 * np.median(np.abs(resid)))) ** 2, 0, 1) ** 2
    expected = smooth(np.linspace(x[0], x[-1], 50), robust)
    fit = lowess_curve(x, y, n_out=50)
    assert np.array(fit.y_curve) == pytest.approx(expected, abs=1e-9)


def test_lowess_handles_ties_bad_input_and_keeps_input_order():
    x = np.repeat(np.arange(10.0), 20)
    fit = lowess_curve(x, 2 * x, frac=0.05)
    assert np.all(np.isfinite(fit.y_curve))
    shuffled = lowess_curve([3.0, 1.0, math.nan, 2.0, 5.0, 4.0], [3.1, 0.9, 1.0, 2.0, 5.2, 3.8])
    assert shuffled.excluded == [2]
    assert shuffled.x_used == [3.0, 1.0, 2.0, 5.0, 4.0]
    assert len(shuffled.residuals) == 5
    assert not lowess_curve([1.0, 2.0], [1.0, 2.0]).ok
    with pytest.raises(ValueError, match="frac="):
        lowess_curve([1, 2, 3], [1, 2, 3], frac=0)
    assert fit_curve("lowess", x, 2 * x).model == "lowess"


# --------------------------------------------------------------------------
# Groups, tables, serialization and explanations
# --------------------------------------------------------------------------


def test_fit_groups_fits_each_group_and_maps_excluded_rows_to_the_frame():
    frames = []
    for name, truth in (("drugA", INHIBITOR), ("drugB", AGONIST)):
        frames.append(pd.DataFrame({"dose": X_DOSE, "resp": _plate(truth, seed=7), "compound": name}))
    df = pd.concat(frames, ignore_index=True)
    df.loc[3, "resp"] = np.nan
    df.loc[len(df)] = {"dose": 1.0, "resp": 50.0, "compound": None}
    fits = fit_groups(df, "dose", "resp", "compound", ["constant", "hill4"])
    assert [(f.group, f.model) for f in fits] == [
        ("drugA", "constant"),
        ("drugA", "hill4"),
        ("drugB", "constant"),
        ("drugB", "hill4"),
        ("(missing)", "constant"),
        ("(missing)", "hill4"),
    ]
    hill_a = fits[1]
    assert hill_a.excluded == [3]
    assert hill_a.derived["ec50"] == pytest.approx(0.3, rel=0.25)
    assert fits[3].derived["ec50"] == pytest.approx(0.05, rel=0.25)
    assert not fits[5].ok  # a single row cannot hold a 4PL

    ungrouped = fit_groups(df, "dose", "resp", None, ["linear"])
    assert len(ungrouped) == 1 and ungrouped[0].group is None
    with pytest.raises(ValueError, match=r"column\(s\) \['conc'\] not found"):
        fit_groups(df, "conc", "resp", None, ["linear"])


def test_ninety_six_groups_of_hill4_fit_within_the_cpu_budget():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "dose": np.tile(X_DOSE, 96),
            "resp": np.concatenate([_hill4(X_DOSE, **INHIBITOR) + rng.normal(0, 5, X_DOSE.size) for _ in range(96)]),
            "well_group": np.repeat([f"g{i:02d}" for i in range(96)], X_DOSE.size),
        }
    )
    result: list[CurveFit] = []

    def run():
        result[:] = fit_groups(frame, "dose", "resp", "well_group", ["hill4"])

    assert _cpu_best_of_two(run) < 2.5 * _CPU_BUDGET_SCALE
    assert len(result) == 96 and all(f.ok for f in result)


def test_fits_to_frame_has_one_row_per_group_and_model_with_param_columns():
    df = pd.DataFrame({"dose": np.tile(X_DOSE, 2), "resp": np.concatenate([_plate(INHIBITOR, 1), _plate(AGONIST, 2)])})
    df["compound"] = np.repeat(["a", "b"], X_DOSE.size)
    fits = fit_groups(df, "dose", "resp", "compound", ["constant", "hill4", "hill3"])
    frame = fits_to_frame(fits)
    assert len(frame) == 6
    assert list(frame[["group", "model"]].itertuples(index=False, name=None)) == [
        (g, m) for g in ("a", "b") for m in ("constant", "hill4", "hill3")
    ]
    for col in (
        "n",
        "n_distinct_x",
        "r2",
        "aicc",
        "delta_aicc",
        "akaike_weight",
        "best",
        "p_vs_constant",
        "flags",
        "log_ec50",
        "log_ec50_se",
        "log_ec50_ci_low",
        "log_ec50_ci_high",
        "ec50",
        "ec50_ci_low",
        "ec50_ci_high",
        "hill",
    ):
        assert col in frame.columns, col
    assert frame["best"].sum() == 2
    assert frame.loc[frame["model"] == "constant", "ec50"].isna().all()
    assert fits_to_frame([]).columns.tolist()[:2] == ["group", "model"]


def test_curve_fit_round_trips_through_strict_json():
    fits = fit_models(["constant", "hill4", "hill3", "lowess"], X_DOSE, _plate(INHIBITOR, seed=3))
    fits.append(fit_curve("hill4", [1.0, 2.0], [1.0, 2.0]))  # a failed fit with NaN statistics
    for fit in fits:
        fit.context = {"x": "dose", "scene": None}
        payload = json.loads(json.dumps(fit.to_dict(), allow_nan=False))
        back = CurveFit.from_dict(payload)
        assert back.to_dict() == payload
        assert back.model == fit.model and back.flags == fit.flags and back.best == fit.best
        if fit.ok and fit.model != "lowess":
            assert back.params == fit.params and back.cov == fit.cov
    with pytest.raises(ValueError, match="unknown key"):
        CurveFit.from_dict({"model": "linear", "slope": 1.0})


def test_explain_flags_covers_every_flag_code():
    fit = CurveFit(model="hill4", n=12, n_distinct_x=4, dof=8, p_vs_constant=0.4, runs_p=0.01, message="m")
    fit.flags = [f"{code}:3" if code in ("x_out_of_domain", "outliers_excluded") else code for code in FLAG_CODES]
    fit.flags = [
        "param_at_bound:hill" if f == "param_at_bound" else "bootstrap_unstable:120" if f == "bootstrap_unstable" else f
        for f in fit.flags
    ]
    sentences = explain_flags(fit)
    assert len(sentences) == len(FLAG_CODES)
    assert not any(s.startswith("Unrecognised") for s in sentences)
    joined = " ".join(sentences)
    assert "'hill'" in joined and "120 bootstrap" in joined and "p = 0.4" in joined
    assert explain_flags(CurveFit(model="hill4", flags=["mystery"])) == ["Unrecognised flag 'mystery'."]
