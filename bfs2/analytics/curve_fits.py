"""
Curve-fitting engine for the Data Viewer, dose-response and growth analysis.

Pure NumPy + ``scipy.optimize`` / ``scipy.stats`` code with no Dash or store
access, so the viewer, the assistant and any headless caller share one set of
numbers. It provides:

- a model registry (:data:`MODELS`): constant, linear, poly2/poly3, power law,
  log-linear, exponential (nonlinear least squares on ALL points), exponential
  to a plateau, Michaelis-Menten (Emax), 4PL/3PL/5PL Hill (log-logistic) with
  EC50, Boltzmann sigmoid, logistic and Gompertz growth, plus LOWESS;
- data-driven starting guesses with bounds, multi-start for the sigmoids and
  fixed-parameter (reduced) models;
- weighting (inverse variance, relative 1/Y^2, binomial), a robust soft-L1
  path and optional outlier exclusion;
- Wald and bootstrap confidence intervals, a delta-method confidence band,
  derived values (EC50 with an asymmetric CI, pEC50, ECx, doubling/half time);
- AICc/BIC model selection over *eligible* fits with Akaike weights, an
  extra-sum-of-squares F-test against "no effect", the nested 3PL vs 4PL test
  and a runs test on the residuals;
- a stable flag vocabulary (:data:`FLAG_CODES`) that the UI and the assistant
  both read, with :func:`explain_flags` turning flags into sentences.

Every fit returns a :class:`CurveFit`; failures are ``ok=False`` with a message
naming the model and a remedy, never an exception (bad *arguments* such as an
unknown model name still raise ``ValueError``).

Usage::

    from bfs2.analytics.curve_fits import FitOptions, fit_models

    fits = fit_models(["constant", "hill4", "hill3"], dose, response)
    best = next(f for f in fits if f.best)
    best.derived["ec50"], best.derived["ec50_ci_low"], best.flags
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Literal, NamedTuple

import numpy as np
import pandas as pd
from scipy import optimize, stats

from bfs2.types.requests import as_literal

__all__ = [
    "FLAG_CODES",
    "MODELS",
    "MODEL_SETS",
    "CurveFit",
    "CurveModel",
    "FitOptions",
    "compare_nested",
    "ec_x",
    "explain_flags",
    "fit_curve",
    "fit_groups",
    "fit_models",
    "fits_to_frame",
    "lowess_curve",
]

Family = Literal["general", "dose_response", "growth", "smooth"]
XDomain = Literal["any", "nonnegative", "positive"]
Weighting = Literal["none", "inverse_variance", "relative", "binomial"]
CIMethod = Literal["wald", "bootstrap"]
Criterion = Literal["aicc", "bic"]

WEIGHTINGS: tuple[Weighting, ...] = ("none", "inverse_variance", "relative", "binomial")
CI_METHODS: tuple[CIMethod, ...] = ("wald", "bootstrap")
CRITERIA: tuple[Criterion, ...] = ("aicc", "bic")
# Molar dose units accepted for pEC50 (= -log10(EC50 in mol/L)).
DOSE_UNITS: dict[str, float] = {"M": 1.0, "mM": 1e-3, "uM": 1e-6, "nM": 1e-9, "pM": 1e-12, "fM": 1e-15}

# Stable flag codes. Some carry a ``:<detail>`` suffix (``param_at_bound:hill``,
# ``outliers_excluded:2``); the code is the part before the colon.
FLAG_CODES: tuple[str, ...] = (
    "zero_dose_used_as_asymptote",
    "zero_dose_excluded",
    "x_out_of_domain",
    "ec50_extrapolated",
    "ec50_ambiguous",
    "param_at_bound",
    "plateau_not_reached",
    "step_like_hill",
    "too_few_doses",
    "too_few_points",
    "no_dose_effect",
    "nonrandom_residuals",
    "outliers_excluded",
    "orientation_swapped",
    "confounded_with_batch",
    "did_not_converge",
    "unidentifiable",
    "log_spaced_x",
    "indistinguishable",
    "different_points",
    "bootstrap_unstable",
)

LN2 = math.log(2.0)
_Z_MAX = 300.0  # |log10| exponent clip for the Hill term (10**300 is finite)
_EXP_MAX = 700.0  # natural-exponent clip (exp(700) is finite)
_TINY = 1e-300
_MAX_ABS = 1e100  # larger |x| or |y| overflows squared residuals
_NFEV_PER_PARAM = 100  # scipy's own trf default; bounds a hopeless fit to well under a second
_STEP_LIKE_HILL = 5.0
_HILL_BOUND = 10.0
_OUTLIER_Z = 3.0
_BOOTSTRAP_MIN_SUCCESS = 0.8
_PLATEAU_FRACTION = 0.9
_RUNS_EXACT_MAX = 100
_LOWESS_EXACT_MAX = 2000
_LOWESS_GRID = 500
_LOWESS_CHUNK_ELEMENTS = 2_000_000


# --------------------------------------------------------------------------
# Model functions
# --------------------------------------------------------------------------


def _safe_exp(z: np.ndarray) -> np.ndarray:
    return np.exp(np.clip(z, -_EXP_MAX, _EXP_MAX))


def _constant(x: np.ndarray, c: float) -> np.ndarray:
    return np.full(np.shape(x), c, dtype=float)


def _linear(x: np.ndarray, intercept: float, slope: float) -> np.ndarray:
    return intercept + slope * x


def _poly2(x: np.ndarray, c0: float, c1: float, c2: float) -> np.ndarray:
    return c0 + x * (c1 + x * c2)


def _poly3(x: np.ndarray, c0: float, c1: float, c2: float, c3: float) -> np.ndarray:
    return c0 + x * (c1 + x * (c2 + x * c3))


def _power(x: np.ndarray, a: float, b: float) -> np.ndarray:
    return a * np.power(x, b)


def _log_linear(x: np.ndarray, a: float, b: float) -> np.ndarray:
    return a + b * np.log10(x)


def _exponential(x: np.ndarray, a: float, k: float) -> np.ndarray:
    # x is already shifted to x - x0 (anchored model), so a is y at the first x.
    return a * _safe_exp(k * x)


def _exp_plateau(x: np.ndarray, y0: float, plateau: float, k: float) -> np.ndarray:
    # x is already shifted to x - x0 (anchored model), so y0 is y at the first x.
    return plateau - (plateau - y0) * _safe_exp(-k * x)


def _michaelis_menten(x: np.ndarray, vmax: float, km: float) -> np.ndarray:
    return vmax * x / (km + x)


def _hill_fraction(x: np.ndarray, log_ec50: float, hill: float) -> np.ndarray:
    """Fraction of the way from ``bottom`` to ``top`` (0..1) of the Hill term.

    Dose 0 is evaluated as the zero-dose asymptote (``bottom`` for a positive
    Hill slope, ``top`` for a negative one), which is how vehicle wells enter a
    4PL fit (drc LL.4 behaviour). The exponent is clipped so nothing overflows.
    """
    x = np.asarray(x, dtype=float)
    positive = x > 0
    log_x = np.log10(np.where(positive, x, 1.0))
    at_zero = math.copysign(_Z_MAX, hill) if hill != 0 else 0.0
    z = np.where(positive, (log_ec50 - log_x) * hill, at_zero)
    return 1.0 / (1.0 + np.power(10.0, np.clip(z, -_Z_MAX, _Z_MAX)))


def _hill4(x: np.ndarray, bottom: float, top: float, log_ec50: float, hill: float) -> np.ndarray:
    return bottom + (top - bottom) * _hill_fraction(x, log_ec50, hill)


def _hill3(x: np.ndarray, bottom: float, top: float, log_ec50: float) -> np.ndarray:
    return _hill4(x, bottom, top, log_ec50, 1.0)


def _hill5(x: np.ndarray, bottom: float, top: float, log_ec50: float, hill: float, s: float) -> np.ndarray:
    return bottom + (top - bottom) * np.power(_hill_fraction(x, log_ec50, hill), s)


def _boltzmann(x: np.ndarray, bottom: float, top: float, v50: float, slope: float) -> np.ndarray:
    z = (v50 - x) / slope if slope != 0 else np.sign(v50 - x) * _EXP_MAX
    return bottom + (top - bottom) / (1.0 + _safe_exp(z))


def _logistic_growth(t: np.ndarray, n0: float, K: float, r: float) -> np.ndarray:  # noqa: N803 - K is the textbook name
    # t is already shifted to t - t0 (anchored model), so n0 is N at the first t.
    return K / (1.0 + ((K - n0) / n0) * _safe_exp(-r * t))


def _gompertz(t: np.ndarray, A: float, mu: float, lag: float) -> np.ndarray:  # noqa: N803 - A is the textbook name
    return A * np.exp(-_safe_exp(mu * math.e / A * (lag - t) + 1.0))


# --------------------------------------------------------------------------
# Starting guesses and bounds
# --------------------------------------------------------------------------

_INF = math.inf


class _Guess(NamedTuple):
    starts: list[list[float]]
    lower: list[float]
    upper: list[float]


class _GuessError(ValueError):
    """The data cannot be described by the model at all (message is user-facing)."""


def _level_means(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    levels, inverse = np.unique(x, return_inverse=True)
    return levels, np.bincount(inverse, weights=y) / np.bincount(inverse)


def _direction(x: np.ndarray, y: np.ndarray) -> float:
    """+1 when y rises with x (Spearman rho >= 0), else -1."""
    if x.size < 2:
        return 1.0
    rx = stats.rankdata(x) - (x.size + 1) / 2.0
    ry = stats.rankdata(y) - (y.size + 1) / 2.0
    denom = math.sqrt(float(np.sum(rx * rx) * np.sum(ry * ry)))
    rho = float(np.sum(rx * ry)) / denom if denom > 0 else 0.0
    return -1.0 if rho < 0 else 1.0


def _span(y: np.ndarray) -> tuple[float, float, float]:
    lo, hi = float(np.min(y)), float(np.max(y))
    return lo, hi, (hi - lo) or max(abs(hi), 1.0)


def _guess_constant(x: np.ndarray, y: np.ndarray) -> _Guess:
    return _Guess([[float(np.mean(y))]], [-_INF], [_INF])


def _guess_poly(degree: int) -> Callable[[np.ndarray, np.ndarray], _Guess]:
    def guess(x: np.ndarray, y: np.ndarray) -> _Guess:
        coef = np.polynomial.Polynomial.fit(x, y, degree).convert().coef
        start = np.zeros(degree + 1)
        start[: coef.size] = coef
        return _Guess([start.tolist()], [-_INF] * (degree + 1), [_INF] * (degree + 1))

    return guess


def _guess_log_linear(x: np.ndarray, y: np.ndarray) -> _Guess:
    slope, intercept = np.polyfit(np.log10(x), y, 1)
    return _Guess([[float(intercept), float(slope)]], [-_INF, -_INF], [_INF, _INF])


def _sign_of_bulk(y: np.ndarray) -> float:
    return -1.0 if np.count_nonzero(y < 0) > np.count_nonzero(y > 0) else 1.0


def _guess_power(x: np.ndarray, y: np.ndarray) -> _Guess:
    sign = _sign_of_bulk(y)
    usable = sign * y > 0
    starts = [[float(np.mean(y)) or 1.0, 1.0]]
    if np.count_nonzero(usable) >= 2 and np.ptp(np.log(x[usable])) > 0:
        b, log_a = np.polyfit(np.log(x[usable]), np.log(sign * y[usable]), 1)
        starts.insert(0, [sign * float(_safe_exp(log_a)), float(b)])
    return _Guess(starts, [-_INF, -_INF], [_INF, _INF])


def _guess_exponential(x: np.ndarray, y: np.ndarray) -> _Guess:
    sign = _sign_of_bulk(y)
    usable = sign * y > 0
    span_x = float(np.ptp(x)) or 1.0
    levels, means = _level_means(x, y)
    k2 = _direction(x, y) * sign / span_x
    starts = [[float(means[0] * _safe_exp(-k2 * levels[0])) or sign, k2]]
    if np.count_nonzero(usable) >= 2 and np.ptp(x[usable]) > 0:
        # Log-linear start only; the fit itself is nonlinear least squares on all y.
        k, log_a = np.polyfit(x[usable], np.log(sign * y[usable]), 1)
        starts.insert(0, [sign * float(_safe_exp(log_a)), float(k)])
    return _Guess(starts, [-_INF, -_INF], [_INF, _INF])


def _guess_exp_plateau(x: np.ndarray, y: np.ndarray) -> _Guess:
    _, means = _level_means(x, y)
    span_x = float(np.ptp(x)) or 1.0
    y0, plateau = float(means[0]), float(means[-1])
    return _Guess(
        [[y0, plateau, 3.0 / span_x], [y0, plateau, 0.5 / span_x]],
        [-_INF, -_INF, 0.0],
        [_INF, _INF, _INF],
    )


def _guess_michaelis_menten(x: np.ndarray, y: np.ndarray) -> _Guess:
    positive = x[x > 0]
    if positive.size == 0:
        raise _GuessError("needs at least one point with x > 0")
    _, means = _level_means(x, y)
    vmax = float(means.max()) if abs(means.max()) >= abs(means.min()) else float(means.min())
    starts = [[vmax, float(np.median(positive))], [vmax, float(positive.min())], [vmax, float(positive.max())]]
    return _Guess(starts, [-_INF, _TINY], [_INF, _INF])


class _HillBasis(NamedTuple):
    low: float
    high: float
    log_ec50: float
    direction: float
    lower: list[float]
    upper: list[float]


def _hill_basis(x: np.ndarray, y: np.ndarray) -> _HillBasis:
    levels, means = _level_means(x, y)
    positive = levels > 0
    if not positive.any():
        raise _GuessError("needs at least one dose > 0")
    raw_lo, raw_hi, span = _span(y)
    low, high = float(means.min()), float(means.max())
    log_levels = np.log10(levels[positive])
    l_min, l_max = float(log_levels.min()), float(log_levels.max())
    width = max(l_max - l_min, 1.0)
    mid = 0.5 * (low + high)
    log_ec50 = float(log_levels[np.argmin(np.abs(means[positive] - mid))])
    lower = [raw_lo - 2 * span, raw_lo - 2 * span, l_min - 3 * width]
    upper = [raw_hi + 2 * span, raw_hi + 2 * span, l_max + 3 * width]
    return _HillBasis(low, high, log_ec50, _direction(x, y), lower, upper)


def _guess_hill4(x: np.ndarray, y: np.ndarray) -> _Guess:
    b = _hill_basis(x, y)
    starts = [[b.low, b.high, b.log_ec50, b.direction * h] for h in (1.0, 3.0)]
    starts += [[b.low, b.high, b.log_ec50, -b.direction * h] for h in (1.0, 3.0)]
    return _Guess(starts, [*b.lower, -_HILL_BOUND], [*b.upper, _HILL_BOUND])


def _guess_hill3(x: np.ndarray, y: np.ndarray) -> _Guess:
    # The Hill slope is +1 inside the optimizer; a falling response is
    # represented by bottom > top and put in standard orientation afterwards.
    b = _hill_basis(x, y)
    rising = [b.low, b.high, b.log_ec50]
    falling = [b.high, b.low, b.log_ec50]
    starts = [rising, falling] if b.direction > 0 else [falling, rising]
    return _Guess(starts, b.lower, b.upper)


def _guess_hill5(x: np.ndarray, y: np.ndarray) -> _Guess:
    b = _hill_basis(x, y)
    starts = [[b.low, b.high, b.log_ec50, b.direction * h, 1.0] for h in (1.0, 3.0)]
    starts += [[b.low, b.high, b.log_ec50, -b.direction * h, 1.0] for h in (1.0, 3.0)]
    return _Guess(starts, [*b.lower, -_HILL_BOUND, 0.1], [*b.upper, _HILL_BOUND, 10.0])


def _guess_boltzmann(x: np.ndarray, y: np.ndarray) -> _Guess:
    levels, means = _level_means(x, y)
    raw_lo, raw_hi, span = _span(y)
    low, high = float(means.min()), float(means.max())
    span_x = float(np.ptp(x)) or 1.0
    v50 = float(levels[np.argmin(np.abs(means - 0.5 * (low + high)))])
    sign = _direction(x, y)
    starts = [
        [low, high, v50, sign * span_x / 10.0],
        [low, high, v50, sign * span_x / 4.0],
        [low, high, float(np.mean(x)), sign * span_x / 10.0],
    ]
    x_lo, x_hi = float(np.min(x)), float(np.max(x))
    lower = [raw_lo - 2 * span, raw_lo - 2 * span, x_lo - 3 * span_x, -10 * span_x]
    upper = [raw_hi + 2 * span, raw_hi + 2 * span, x_hi + 3 * span_x, 10 * span_x]
    return _Guess(starts, lower, upper)


def _guess_logistic_growth(t: np.ndarray, y: np.ndarray) -> _Guess:
    y_max = float(np.max(y))
    if y_max <= 0:
        raise _GuessError("needs positive y (a population that grows from N0 > 0 towards K)")
    _, means = _level_means(t, y)
    span_t = float(np.ptp(t)) or 1.0
    n0 = max(float(means[0]), y_max * 1e-6)
    r0 = max(math.log(max(float(means[-1]), n0) / n0) / span_t, 1.0 / span_t)
    starts = [[n0, 1.2 * y_max, 2.0 * r0], [n0, 3.0 * y_max, r0], [n0, 1.05 * y_max, 4.0 / span_t]]
    return _Guess(starts, [y_max * 1e-9, y_max * 1e-9, 0.0], [_INF, 100.0 * y_max, _INF])


def _guess_gompertz(t: np.ndarray, y: np.ndarray) -> _Guess:
    y_max = float(np.max(y))
    if y_max <= 0:
        raise _GuessError("needs positive y (it rises from 0 towards an asymptote A > 0)")
    levels, means = _level_means(t, y)
    span_t = float(np.ptp(t)) or 1.0
    if levels.size > 1:
        slopes = np.diff(means) / np.diff(levels)
        i = int(np.argmax(slopes))
        mu = float(slopes[i]) if slopes[i] > 0 else y_max / span_t
        lag = float(levels[i]) - float(means[i]) / mu
    else:
        mu, lag = y_max / span_t, float(levels[0])
    t_lo, t_hi = float(np.min(t)), float(np.max(t))
    starts = [[1.05 * y_max, mu, lag], [2.0 * y_max, 0.5 * mu, lag]]
    return _Guess(
        starts,
        [y_max * 1e-9, 0.0, t_lo - 10 * span_t],
        [100.0 * y_max, _INF, t_hi + 10 * span_t],
    )


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CurveModel:
    """One registry entry.

    ``func(x, *params)`` evaluates the model; ``guess(x, y)`` returns starting
    vectors and bounds (``None`` for the non-parametric LOWESS smoother).
    ``anchored`` models are fitted on ``x - x0`` with ``x0`` the smallest fitted
    x (reported as ``derived["x0"]``), so their first parameter is the value at
    the first observation. ``zero_dose_asymptote`` models treat dose 0 as the
    zero-dose plateau and are drawn on a log-x grid. ``y_scaled`` names the
    parameters in units of y (they scale with the response); the optimizer
    works on them divided by the response's scale. ``y_level`` names those of
    them that move with an additive baseline (y + c is fitted by each + c):
    the optimizer measures them from the middle of the response, in units of
    its variation, so a curve of height 100 on a baseline of 1e8 is not
    reduced to round-off.
    """

    name: str
    label: str
    family: Family
    params: tuple[str, ...]
    func: Callable[..., np.ndarray] | None
    guess: Callable[[np.ndarray, np.ndarray], _Guess] | None
    x_domain: XDomain
    equation: str
    remedy: str = "Try a simpler model, or check that the x range covers the response."
    anchored: bool = False
    zero_dose_asymptote: bool = False
    log_x_curve: bool = False
    extra_distinct_x: int = 0
    y_scaled: tuple[str, ...] = ()
    y_level: tuple[str, ...] = ()


_SIGMOID_REMEDY = "Try 3PL, fix Top=100 for normalized data, or switch on Robust."
_GROWTH_REMEDY = "Try exponential or linear, or include later time points so the plateau is observed."

_REGISTRY: tuple[CurveModel, ...] = (
    CurveModel(
        "constant",
        "No effect (constant)",
        "general",
        ("c",),
        _constant,
        _guess_constant,
        "any",
        "y = c",
        y_scaled=("c",),
        y_level=("c",),
    ),
    CurveModel(
        "linear",
        "Linear",
        "general",
        ("intercept", "slope"),
        _linear,
        _guess_poly(1),
        "any",
        "y = intercept + slope*x",
        y_scaled=("intercept", "slope"),
        y_level=("intercept",),
    ),
    CurveModel(
        "poly2",
        "Polynomial (2nd order)",
        "general",
        ("c0", "c1", "c2"),
        _poly2,
        _guess_poly(2),
        "any",
        "y = c0 + c1*x + c2*x^2",
        y_scaled=("c0", "c1", "c2"),
        y_level=("c0",),
    ),
    CurveModel(
        "poly3",
        "Polynomial (3rd order)",
        "general",
        ("c0", "c1", "c2", "c3"),
        _poly3,
        _guess_poly(3),
        "any",
        "y = c0 + c1*x + c2*x^2 + c3*x^3",
        y_scaled=("c0", "c1", "c2", "c3"),
        y_level=("c0",),
    ),
    CurveModel(
        "power",
        "Power law",
        "general",
        ("a", "b"),
        _power,
        _guess_power,
        "positive",
        "y = a*x^b",
        y_scaled=("a",),
    ),
    CurveModel(
        "log_linear",
        "Log-linear",
        "general",
        ("a", "b"),
        _log_linear,
        _guess_log_linear,
        "positive",
        "y = a + b*log10(x)",
        log_x_curve=True,
        y_scaled=("a", "b"),
        y_level=("a",),
    ),
    CurveModel(
        "exponential",
        "Exponential",
        "growth",
        ("a", "k"),
        _exponential,
        _guess_exponential,
        "any",
        "y = a*exp(k*(x - x0))",
        anchored=True,
        y_scaled=("a",),
    ),
    CurveModel(
        "exp_plateau",
        "Exponential to plateau",
        "general",
        ("y0", "plateau", "k"),
        _exp_plateau,
        _guess_exp_plateau,
        "any",
        "y = plateau - (plateau - y0)*exp(-k*(x - x0))",
        anchored=True,
        y_scaled=("y0", "plateau"),
        y_level=("y0", "plateau"),
    ),
    CurveModel(
        "michaelis_menten",
        "Michaelis-Menten (Emax)",
        "dose_response",
        ("vmax", "km"),
        _michaelis_menten,
        _guess_michaelis_menten,
        "nonnegative",
        "y = vmax*x/(km + x)",
        y_scaled=("vmax",),
    ),
    CurveModel(
        "hill4",
        "4PL (Hill)",
        "dose_response",
        ("bottom", "top", "log_ec50", "hill"),
        _hill4,
        _guess_hill4,
        "nonnegative",
        "y = bottom + (top - bottom)/(1 + 10^((log_ec50 - log10(x))*hill))",
        remedy=_SIGMOID_REMEDY,
        zero_dose_asymptote=True,
        log_x_curve=True,
        y_scaled=("bottom", "top"),
        y_level=("bottom", "top"),
    ),
    CurveModel(
        "hill3",
        "3PL (Hill slope ±1)",
        "dose_response",
        ("bottom", "top", "log_ec50"),
        _hill3,
        _guess_hill3,
        "nonnegative",
        "y = bottom + (top - bottom)/(1 + 10^((log_ec50 - log10(x))*hill)), hill = ±1",
        remedy="Fix Top=100 and Bottom=0 for normalized data, or switch on Robust.",
        zero_dose_asymptote=True,
        log_x_curve=True,
        y_scaled=("bottom", "top"),
        y_level=("bottom", "top"),
    ),
    CurveModel(
        "hill5",
        "5PL (asymmetric Hill)",
        "dose_response",
        ("bottom", "top", "log_ec50", "hill", "s"),
        _hill5,
        _guess_hill5,
        "nonnegative",
        "y = bottom + (top - bottom)/(1 + 10^((log_ec50 - log10(x))*hill))^s",
        remedy=_SIGMOID_REMEDY,
        zero_dose_asymptote=True,
        log_x_curve=True,
        extra_distinct_x=1,
        y_scaled=("bottom", "top"),
        y_level=("bottom", "top"),
    ),
    CurveModel(
        "boltzmann",
        "Boltzmann sigmoid",
        "general",
        ("bottom", "top", "v50", "slope"),
        _boltzmann,
        _guess_boltzmann,
        "any",
        "y = bottom + (top - bottom)/(1 + exp((v50 - x)/slope))",
        remedy="Try a Hill (4PL) model on log dose, or fix bottom and top.",
        y_scaled=("bottom", "top"),
        y_level=("bottom", "top"),
    ),
    CurveModel(
        "logistic_growth",
        "Logistic growth",
        "growth",
        ("n0", "K", "r"),
        _logistic_growth,
        _guess_logistic_growth,
        "any",
        "y = K/(1 + ((K - n0)/n0)*exp(-r*(t - t0)))",
        remedy=_GROWTH_REMEDY,
        anchored=True,
        y_scaled=("n0", "K"),
    ),
    CurveModel(
        "gompertz",
        "Gompertz growth (Zwietering)",
        "growth",
        ("A", "mu", "lag"),
        _gompertz,
        _guess_gompertz,
        "any",
        "y = A*exp(-exp(mu*e/A*(lag - t) + 1))",
        remedy=_GROWTH_REMEDY,
        y_scaled=("A", "mu"),
    ),
    CurveModel(
        "lowess",
        "LOWESS smoother",
        "smooth",
        (),
        None,
        None,
        "any",
        "local-linear tricube smoother (no equation)",
    ),
)

MODELS: dict[str, CurveModel] = {m.name: m for m in _REGISTRY}

MODEL_SETS: dict[str, tuple[str, ...]] = {
    "dose_response": ("constant", "hill4", "hill3"),
    "growth": ("constant", "linear", "exponential", "logistic_growth", "gompertz"),
    "general": ("linear", "poly2", "exp_plateau", "power"),
    "smooth": ("lowess",),
}

_ALL_PARAMS = frozenset(p for m in _REGISTRY for p in m.params)
# Parameters their model divides by (logistic_growth n0, gompertz A, michaelis_menten km + x at x = 0): a
# fixed value must be > 0 like a free one, or evaluating the model divides by zero.
_POSITIVE_PARAMS = frozenset({"n0", "A", "km"})


def _model(name: str) -> CurveModel:
    try:
        return MODELS[name]
    except KeyError:
        raise ValueError(f"Unknown curve model {name!r}. Known models: {', '.join(MODELS)}.") from None


# --------------------------------------------------------------------------
# Options and result
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FitOptions:
    """Settings shared by every model in one fitting run.

    ``fixed`` holds parameter values to keep constant (e.g. ``{"bottom": 0,
    "top": 100}`` for normalized data); it applies to every model that has that
    parameter and is ignored by the others. ``weighting="inverse_variance"``
    reads 1/variance per point and ``"binomial"`` reads the number of objects
    per point from the ``weights`` argument; ``"relative"`` weights by
    1/fitted^2 (Prism's relative weighting). ``dose_unit`` (a molar unit such
    as ``"uM"``) enables pEC50.
    """

    robust: bool = False
    weighting: Weighting = "none"
    fixed: Mapping[str, float] = field(default_factory=dict)
    include_zero_dose: bool = True
    ci_method: CIMethod = "wald"
    n_bootstrap: int = 200
    seed: int = 0
    exclude_outliers: bool = False
    confidence: float = 0.95
    n_curve: int = 200
    dose_unit: str | None = None

    def __post_init__(self) -> None:
        as_literal(self.weighting, WEIGHTINGS, field="weighting")
        as_literal(self.ci_method, CI_METHODS, field="ci_method")
        if not 0.5 <= self.confidence < 1.0:
            raise ValueError(f"confidence={self.confidence!r} must be in [0.5, 1); use e.g. 0.95 for 95% intervals.")
        if self.n_bootstrap < 10:
            raise ValueError(f"n_bootstrap={self.n_bootstrap} is too small; use at least 10 (200 is typical).")
        if self.n_curve < 2:
            raise ValueError(f"n_curve={self.n_curve} must be at least 2 points.")
        if self.dose_unit is not None and self.dose_unit not in DOSE_UNITS:
            raise ValueError(
                f"dose_unit={self.dose_unit!r} is not a molar unit. Expected one of: {', '.join(DOSE_UNITS)}."
            )
        unknown = sorted(set(self.fixed) - _ALL_PARAMS)
        if unknown:
            raise ValueError(
                f"Cannot fix unknown parameter(s) {unknown}. Parameters of the registered models: "
                f"{', '.join(sorted(_ALL_PARAMS))}."
            )
        bad = {k: v for k, v in self.fixed.items() if not isinstance(v, int | float) or not math.isfinite(v)}
        if bad:
            raise ValueError(f"Fixed parameter values must be finite numbers; got {bad}.")
        singular = {k: v for k, v in self.fixed.items() if k in _POSITIVE_PARAMS and v <= 0}
        if singular:
            raise ValueError(
                f"Fixed {', '.join(sorted(singular))} must be > 0 (logistic growth n0, Gompertz A and "
                f"Michaelis-Menten km divide the model); got {singular}. Fix a positive value or leave it free."
            )


_FLOAT_FIELDS = (
    "rss",
    "r2",
    "adj_r2",
    "rmse",
    "aicc",
    "bic",
    "delta_aicc",
    "akaike_weight",
    "p_vs_constant",
    "runs_p",
    "confidence",
)
_FLOAT_DICT_FIELDS = ("params", "se", "ci_low", "ci_high", "fixed", "derived")
_FLOAT_LIST_FIELDS = ("x_curve", "y_curve", "band_low", "band_high", "residuals", "x_used", "y_used")


@dataclass
class CurveFit:
    """Result of one model fitted to one group (JSON-safe via :meth:`to_dict`).

    ``params``/``se``/``ci_low``/``ci_high`` hold every parameter (fixed ones
    with SE 0 and a zero-width interval); ``cov`` is the covariance of the free
    parameters only. ``excluded`` lists the input positions that were NOT
    fitted (non-finite, outside the model's x domain, dose 0 when excluded, or
    an excluded outlier), so the fitted points are exactly the complement.
    ``delta_aicc``/``akaike_weight`` are set by :func:`fit_models` and are NaN
    for fits that were not ranked. ``context`` is free for the UI (axis, scene,
    filter hash) and is never read here.
    """

    model: str
    group: str | None = None
    ok: bool = False
    message: str = ""
    params: dict[str, float] = field(default_factory=dict)
    se: dict[str, float] = field(default_factory=dict)
    ci_low: dict[str, float] = field(default_factory=dict)
    ci_high: dict[str, float] = field(default_factory=dict)
    cov: dict[str, dict[str, float]] = field(default_factory=dict)
    fixed: dict[str, float] = field(default_factory=dict)
    derived: dict[str, float] = field(default_factory=dict)
    n: int = 0
    n_distinct_x: int = 0
    dof: int = 0
    rss: float = math.nan
    r2: float = math.nan
    adj_r2: float = math.nan
    rmse: float = math.nan
    aicc: float = math.nan
    bic: float = math.nan
    delta_aicc: float = math.nan
    akaike_weight: float = math.nan
    best: bool = False
    p_vs_constant: float = math.nan
    runs_p: float = math.nan
    confidence: float = 0.95
    flags: list[str] = field(default_factory=list)
    excluded: list[int] = field(default_factory=list)
    x_curve: list[float] = field(default_factory=list)
    y_curve: list[float] = field(default_factory=list)
    band_low: list[float] = field(default_factory=list)
    band_high: list[float] = field(default_factory=list)
    residuals: list[float] = field(default_factory=list)
    x_used: list[float] = field(default_factory=list)
    y_used: list[float] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return MODELS[self.model].label if self.model in MODELS else self.model

    @property
    def n_free(self) -> int:
        return len(self.cov) if self.cov else max(self.n - self.dof, 0)

    def to_dict(self) -> dict[str, Any]:
        """Plain-JSON dict: non-finite floats become ``None`` (strict JSON)."""
        out = _json_safe(asdict(self))
        assert isinstance(out, dict)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CurveFit:
        """Inverse of :meth:`to_dict` (``None`` floats come back as NaN)."""
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"CurveFit.from_dict got unknown key(s) {unknown}; expected a CurveFit.to_dict() payload.")
        kwargs: dict[str, Any] = dict(data)
        for name in _FLOAT_FIELDS:
            if name in kwargs:
                kwargs[name] = _as_float(kwargs[name])
        for name in _FLOAT_DICT_FIELDS:
            if name in kwargs:
                kwargs[name] = {str(k): _as_float(v) for k, v in (kwargs[name] or {}).items()}
        for name in _FLOAT_LIST_FIELDS:
            if name in kwargs:
                kwargs[name] = [_as_float(v) for v in (kwargs[name] or [])]
        if "cov" in kwargs:
            kwargs["cov"] = {
                str(r): {str(c): _as_float(v) for c, v in (row or {}).items()}
                for r, row in (kwargs["cov"] or {}).items()
            }
        for name in ("flags", "excluded"):
            if name in kwargs:
                kwargs[name] = list(kwargs[name] or [])
        kwargs["context"] = dict(kwargs.get("context") or {})
        return cls(**kwargs)


def _as_float(value: Any) -> float:
    return math.nan if value is None else float(value)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        f = float(value)
        return f if math.isfinite(f) else None
    return value


# --------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------


class _Solution(NamedTuple):
    p: np.ndarray
    cost: float
    jac: np.ndarray
    active: np.ndarray
    success: bool
    message: str


def _clip_start(start: Sequence[float] | np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    p = np.asarray(start, dtype=float)
    p = np.where(np.isfinite(p), p, 0.0)
    # Off the bounds, by at most a quarter of their width: bounds narrower than the pad (a response
    # of order 1e-12) would otherwise cross, and every start would land outside them.
    room = 0.25 * (upper - lower)
    pad_lo = np.where(np.isfinite(lower), np.minimum(1e-9 * np.maximum(np.abs(lower), 1.0), room), 0.0)
    pad_hi = np.where(np.isfinite(upper), np.minimum(1e-9 * np.maximum(np.abs(upper), 1.0), room), 0.0)
    return np.clip(p, lower + pad_lo, upper - pad_hi)


def _power_of_two_scale(values: np.ndarray) -> float:
    """The power of two just above max|values| (1.0 when none is finite and nonzero).

    Dividing by a power of two is exact, so a problem rescaled by it is the same problem.
    """
    with np.errstate(all="ignore"):
        magnitude = np.abs(np.asarray(values, dtype=float))
    finite = magnitude[np.isfinite(magnitude)]
    top = float(finite.max()) if finite.size else 0.0
    return math.ldexp(1.0, math.frexp(top)[1]) if top > 0 else 1.0


def _midrange(y: np.ndarray) -> float:
    finite = y[np.isfinite(y)]
    return 0.5 * (float(finite.min()) + float(finite.max())) if finite.size else 0.0


def _spread_scale(y: np.ndarray, sw: np.ndarray | float = 1.0) -> float:
    """The power of two above max|(y - midrange) * sw|; above max|y * sw| when y does not vary.

    A curve lives in the response's variation, not in its baseline: scaled by its magnitude, a
    curve of height 100 on a baseline of 1e8 left residuals and plateau bounds about 1e-6 wide,
    below the optimizer's absolute tolerances, and the start was returned as converged.
    """
    with np.errstate(all="ignore"):
        deviation = (y - _midrange(y)) * sw
        if np.any(np.isfinite(deviation) & (deviation != 0)):
            return _power_of_two_scale(deviation)
        return _power_of_two_scale(y * sw)


def _solve(
    problem: _Problem,
    x: np.ndarray,
    y: np.ndarray,
    sw: np.ndarray,
    start: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    loss: str = "linear",
    f_scale: float = 1.0,
) -> _Solution:
    # The optimizer sees the parameters as ``(p - problem.offset) / problem.scale`` and the residuals in
    # units of the weighted response's variation, so its absolute tolerances mean the same for a response
    # of 1e-12 as for one of 1, and for a curve on a baseline of 1e8 as for the same curve on none.
    # Unscaled, a 1e-12 response's gradient was already below gtol at the start: both plateaus started at
    # the midpoint of their (identical) bounds and that flat curve was returned as converged.
    scale, offset = problem.scale, problem.offset
    r_scale = _spread_scale(y, sw)
    with np.errstate(all="ignore"):
        y_rel = y - problem.center

    def residuals(q: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            return (problem.from_center(x, q * scale) - y_rel) * sw / r_scale

    try:
        # Non-finite trial steps are rejected by the optimizer and checked below.
        with np.errstate(all="ignore"):
            q_lower, q_upper = (lower - offset) / scale, (upper - offset) / scale
            res = optimize.least_squares(
                residuals,
                _clip_start((np.asarray(start, float) - offset) / scale, q_lower, q_upper),
                bounds=(q_lower, q_upper),
                method="trf",
                loss=loss,
                f_scale=f_scale / r_scale,
                x_scale="jac",
                max_nfev=_NFEV_PER_PARAM * max(lower.size, 2),
            )
    except (ValueError, np.linalg.LinAlgError) as exc:
        k = lower.size
        return _Solution(np.asarray(start, float), math.inf, np.empty((0, k)), np.zeros(k, int), False, str(exc))
    p = offset + res.x * scale
    finite = bool(np.all(np.isfinite(res.fun))) and bool(np.all(np.isfinite(p)))
    message = str(res.message) if finite else "the model produced non-finite values"
    if res.status == 0:
        message = "maximum function evaluations reached"
    jac = res.jac * (r_scale / scale)  # d residual / d p in the caller's units
    # One factor at a time: r_scale**2 alone overflows (an OverflowError) for weights near 2**960, even
    # when the cost is zero; this way a zero cost stays zero and only a cost past float range is inf.
    cost = float(res.cost) * r_scale * r_scale
    return _Solution(p, cost, jac, res.active_mask, bool(res.success) and finite, message)


def _solve_starts(
    problem: _Problem,
    x: np.ndarray,
    y: np.ndarray,
    sw: np.ndarray,
    starts: Sequence[Sequence[float]],
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    loss: str = "linear",
    f_scale: float = 1.0,
) -> _Solution:
    """Best converged solution over the starts.

    The first two starts are the data-driven ones; the rest are only tried
    when neither of those converged (they mostly reach the same curve in the
    other orientation, so running them always would double the cost).
    """
    best: _Solution | None = None
    first_failure: _Solution | None = None
    for i, start in enumerate(starts):
        if i >= 2 and best is not None:
            break
        sol = _solve(problem, x, y, sw, np.asarray(start, float), lower, upper, loss=loss, f_scale=f_scale)
        if sol.success:
            if best is None or sol.cost < best.cost:
                best = sol
        elif first_failure is None:
            first_failure = sol
    if best is not None:
        return best
    assert first_failure is not None
    return first_failure


def _covariance(jac: np.ndarray, s2: float, k: int, scale: np.ndarray | None = None) -> np.ndarray:
    """``s2 * inv(J^T J)`` via SVD; all-inf when J is rank deficient (as curve_fit).

    ``scale`` (one unit per parameter, as :attr:`_Problem.scale`) makes the rank test on the
    Jacobian of the scaled parameters, so a plateau of 1e-12 next to a log EC50 of 1 is not a
    rank deficiency of the units.
    """
    inf = np.full((k, k), np.inf)
    if jac.shape != (jac.shape[0], k) or jac.shape[0] == 0 or not np.all(np.isfinite(jac)) or not math.isfinite(s2):
        return inf
    unit = np.ones(k) if scale is None else np.asarray(scale, dtype=float)
    scaled = jac * unit
    norm = _power_of_two_scale(scaled)  # an exact rescale that keeps sv**2 clear of underflow (a 1e-300 response)
    _, sv, vt = np.linalg.svd(scaled / norm, full_matrices=False)
    if sv.size < k or sv[0] <= 0:
        return inf
    threshold = np.finfo(float).eps * max(jac.shape) * sv[0]
    if np.any(sv <= threshold):
        return inf
    return (vt.T / sv**2) @ vt * (s2 / norm / norm) * np.outer(unit, unit)


def _robust_scale(r: np.ndarray) -> float:
    """1.4826 * median absolute deviation (a normal-consistent SD estimate)."""
    if r.size == 0:
        return 0.0
    return 1.4826 * float(np.median(np.abs(r - np.median(r))))


# --------------------------------------------------------------------------
# Fitting one model
# --------------------------------------------------------------------------


@dataclass
class _Problem:
    """A model with its fixed parameters substituted and its x anchor applied.

    ``scale`` holds one unit per free parameter: the response's power-of-two scale for a parameter
    in units of y (``spec.y_scaled``), 1 for the rest. ``center`` is the response's midrange when the
    model has ``spec.y_level`` parameters (0 otherwise); those are measured from it, in units of the
    response's variation, and the optimizer works on ``(p - offset) / scale``.
    """

    spec: CurveModel
    free: list[str]
    fixed: dict[str, float]
    x0: float
    hill_sign: float  # hill3 only: the slope the optimizer uses (+1 or -1)
    lower: np.ndarray
    upper: np.ndarray
    starts: list[list[float]]
    scale: np.ndarray
    center: float

    @property
    def offset(self) -> np.ndarray:
        """Each free parameter's origin in the optimizer: ``center`` for a level, 0 for the rest."""
        return np.array([self.center if name in self.spec.y_level else 0.0 for name in self.free])

    def full_params(self, p_free: Sequence[float]) -> list[float]:
        values = dict(zip(self.free, p_free, strict=True))
        values.update(self.fixed)
        return [float(values[name]) for name in self.spec.params]

    def __call__(self, x: np.ndarray, *p_free: float) -> np.ndarray:
        return self._evaluate(x, self.full_params(p_free))

    def from_center(self, x: np.ndarray, p_free: np.ndarray) -> np.ndarray:
        """``self(x, *p) - center``, with the level parameters of ``p_free`` given as offsets from ``center``.

        Every ``y_level`` model moves with its levels (y + c is fitted by each + c), so this is the same
        curve without the baseline added to it and subtracted again: on a baseline of 1e8 that
        cancellation left the optimizer's finite-difference Jacobian a few significant bits.
        """
        values = dict(zip(self.free, p_free, strict=True))
        values.update({n: v - self.center if n in self.spec.y_level else v for n, v in self.fixed.items()})
        return self._evaluate(x, [float(values[name]) for name in self.spec.params])

    def _evaluate(self, x: np.ndarray, params: list[float]) -> np.ndarray:
        xs = np.asarray(x, dtype=float) - self.x0
        if self.spec.name == "hill3":
            bottom, top, log_ec50 = params
            return _hill4(xs, bottom, top, log_ec50, self.hill_sign)
        assert self.spec.func is not None
        return self.spec.func(xs, *params)


def _make_problem(
    spec: CurveModel, x: np.ndarray, y: np.ndarray, fixed: dict[str, float], hill_sign: float
) -> _Problem:
    x0 = float(np.min(x)) if spec.anchored else 0.0
    assert spec.guess is not None
    guess = spec.guess(x - x0, y)
    free = [p for p in spec.params if p not in fixed]
    idx = [spec.params.index(p) for p in free]
    lower = np.asarray(guess.lower, float)[idx]
    upper = np.asarray(guess.upper, float)[idx]
    starts = [[float(s[i]) for i in idx] for s in guess.starts]
    if spec.name == "hill3" and hill_sign < 0:
        # Mirror the start orientation for the falling variant.
        b, t = spec.params.index("bottom"), spec.params.index("top")
        starts = [[s[t] if i == b else s[b] if i == t else s[i] for i in idx] for s in guess.starts]
    y_unit, level_unit = _power_of_two_scale(y), _spread_scale(y)
    scale = np.array([level_unit if p in spec.y_level else y_unit if p in spec.y_scaled else 1.0 for p in free])
    center = _midrange(y) if spec.y_level else 0.0
    return _Problem(spec, free, fixed, x0, hill_sign, lower, upper, starts, scale, center)


def _weights_from_fit(weighting: Weighting, y: np.ndarray, yhat: np.ndarray, counts: np.ndarray | None) -> np.ndarray:
    """Relative (1/fitted^2) or binomial (n / (p (1 - p))) weights from a first, unweighted fit."""
    if weighting == "relative":
        scale = max(float(np.max(np.abs(yhat))), _TINY)
        # An all-zero fit squares 1e-3 * _TINY to 0: the weight is inf (the refit then fails with a
        # message), without numpy's divide/overflow warning leaking to the caller.
        with np.errstate(divide="ignore", over="ignore"):
            return 1.0 / np.maximum(np.abs(yhat), 1e-3 * scale) ** 2
    assert counts is not None  # binomial
    n_obj = np.maximum(counts, 1.0)
    p_scale = 100.0 if float(np.max(y)) > 1.0 else 1.0  # percentages vs fractions
    p = np.clip(yhat / p_scale, 0.5 / n_obj, 1.0 - 0.5 / n_obj)
    return n_obj / (p * (1.0 - p))


def _t_crit(confidence: float, dof: int) -> float:
    return float(stats.t.ppf(0.5 + confidence / 2.0, max(dof, 1)))


def _info_criteria(rss: float, n: int, k: int, floor: float, sum_log_w: float = 0.0) -> tuple[float, float]:
    """AICc and BIC from the weighted RSS.

    ``sum_log_w`` is ``sum(log(w))`` of weights that differ between models (relative, binomial): the
    Gaussian likelihood then carries ``-sum(log(w))``, without which models are ranked on RSS of
    differently scaled residuals.
    """
    kk = k + 1  # + residual variance
    log_term = n * math.log(max(rss, floor, _TINY) / n) - sum_log_w
    denom = n - kk - 1
    aicc = log_term + 2 * kk + (2 * kk * (kk + 1)) / denom if denom > 0 else math.inf
    bic = log_term + kk * math.log(n)
    return aicc, bic


def _runs_p(x: np.ndarray, resid: np.ndarray, scale: float) -> float:
    """One-sided runs test (too few sign runs) on residuals averaged per x level."""
    _, inverse = np.unique(x, return_inverse=True)
    mean_r = np.bincount(inverse, weights=resid) / np.bincount(inverse)
    signs = mean_r[np.abs(mean_r) > 1e-12 * max(scale, _TINY)] > 0
    n1 = int(np.count_nonzero(signs))
    n2 = int(signs.size - n1)
    if n1 == 0 or n2 == 0:
        return math.nan
    runs = 1 + int(np.count_nonzero(signs[1:] != signs[:-1]))
    n = n1 + n2
    if n <= _RUNS_EXACT_MAX:
        total = math.comb(n, n1)
        acc = 0
        for rr in range(2, runs + 1):
            if rr % 2 == 0:
                k = rr // 2
                acc += 2 * math.comb(n1 - 1, k - 1) * math.comb(n2 - 1, k - 1)
            else:
                k = (rr - 1) // 2
                acc += math.comb(n1 - 1, k) * math.comb(n2 - 1, k - 1) + math.comb(n1 - 1, k - 1) * math.comb(n2 - 1, k)
        return min(acc / total, 1.0)
    mu = 2.0 * n1 * n2 / n + 1.0
    var = 2.0 * n1 * n2 * (2.0 * n1 * n2 - n) / (n * n * (n - 1.0))
    return float(stats.norm.cdf((runs + 0.5 - mu) / math.sqrt(var))) if var > 0 else math.nan


def _f_test(rss_simple: float, dof_simple: int, rss_complex: float, dof_complex: int) -> tuple[float, float]:
    df_num = dof_simple - dof_complex
    if df_num <= 0 or dof_complex <= 0:
        return math.nan, math.nan
    if rss_complex <= 0:
        return (math.inf, 0.0) if rss_simple > 0 else (math.nan, math.nan)
    f_stat = max((rss_simple - rss_complex) / df_num, 0.0) / (rss_complex / dof_complex)
    return float(f_stat), float(stats.f.sf(f_stat, df_num, dof_complex))


def _numeric_grad(fun: Callable[[np.ndarray], Any], p: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Central-difference gradient (or Jacobian, for vector ``fun``) at ``p``.

    Non-finite entries (an ill-determined parameter stepping into overflow)
    are returned as-is for the caller to reject.
    """
    cols = []
    with np.errstate(all="ignore"):
        for j in range(p.size):
            step = 6e-6 * max(abs(float(p[j])), float(scales[j]), 1e-12)
            dp = np.zeros_like(p)
            dp[j] = step
            cols.append((np.asarray(fun(p + dp), float) - np.asarray(fun(p - dp), float)) / (2.0 * step))
    return np.stack(cols, axis=-1)


def _param_scales(p: np.ndarray, pcov: np.ndarray) -> np.ndarray:
    diag = np.diag(pcov) if pcov.size else np.zeros(0)
    sd = np.sqrt(np.where(np.isfinite(diag) & (diag > 0), diag, 0.0))
    return np.where(sd > 0, sd, np.maximum(np.abs(p), 1.0))


def _domain_masks(
    spec: CurveModel, x: np.ndarray, finite: np.ndarray, include_zero_dose: bool
) -> tuple[np.ndarray, int, int]:
    """Returns (used mask, n points outside the domain, n zero doses dropped)."""
    if spec.x_domain == "any":
        return finite, 0, 0
    negative = finite & (x < 0)
    used = finite & ~negative
    zero = used & (x == 0)
    drop_zero = spec.x_domain == "positive" or (spec.zero_dose_asymptote and not include_zero_dose)
    if drop_zero:
        used = used & ~zero
    return used, int(np.count_nonzero(negative)), int(np.count_nonzero(zero)) if drop_zero else 0


def fit_curve(
    model: str,
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    weights: Sequence[float] | np.ndarray | None = None,
    options: FitOptions | None = None,
) -> CurveFit:
    """Fit one registry model to ``(x, y)``.

    Never raises for data problems (too few points, no convergence, flat data):
    those come back as ``ok=False`` with a message naming the model, the count
    and a remedy, or as ``ok=True`` with flags. Raises ``ValueError`` only for
    invalid arguments (unknown model, mismatched lengths, weights that the
    chosen weighting does not use or needs).
    """
    options = options or FitOptions()
    spec = _model(model)
    xa = np.asarray(x, dtype=float).ravel()
    ya = np.asarray(y, dtype=float).ravel()
    if xa.size != ya.size:
        raise ValueError(f"x and y must have the same length; got {xa.size} and {ya.size}.")
    wa = _check_weights(weights, options.weighting, xa.size)
    if spec.name == "lowess":
        return lowess_curve(xa, ya, n_out=options.n_curve)

    fit = CurveFit(model=spec.name, confidence=options.confidence)
    finite = np.isfinite(xa) & np.isfinite(ya)
    if wa is not None:
        finite &= np.isfinite(wa) & (wa > 0)
    used, n_out_of_domain, n_zero_dropped = _domain_masks(spec, xa, finite, options.include_zero_dose)
    if n_out_of_domain:
        fit.flags.append(f"x_out_of_domain:{n_out_of_domain}")
    if n_zero_dropped:
        fit.flags.append("zero_dose_excluded")
    if spec.zero_dose_asymptote and options.include_zero_dose and np.any(used & (xa == 0)):
        fit.flags.append("zero_dose_used_as_asymptote")

    fixed = {p: float(v) for p, v in options.fixed.items() if p in spec.params}
    k = len(spec.params) - len(fixed)
    domain_note = {"any": "", "nonnegative": " with x >= 0", "positive": " with x > 0"}[spec.x_domain]
    _set_used(fit, xa, ya, used)
    if k == 0:
        fit.message = (
            f"{spec.label}: every parameter is fixed, so there is nothing to fit. Free at least one parameter."
        )
        return fit
    if fit.n < k + 1:
        fit.message = (
            f"{spec.label} needs at least {k + 1} points{domain_note} and finite x and y; got {fit.n}. "
            "Add points or choose a model with fewer parameters."
        )
        return fit
    if fit.n_distinct_x < k:
        fit.message = (
            f"{spec.label} needs at least {k} distinct x values{domain_note}; got {fit.n_distinct_x}. "
            "Add more doses/time points or choose a model with fewer parameters."
        )
        return fit
    if options.weighting == "binomial" and not _binomial_range_ok(ya[used]):
        lo, hi = float(np.min(ya[used])), float(np.max(ya[used]))
        fit.message = (
            f"{spec.label}: binomial weighting needs y as a fraction (0-1) or a percentage (0-100); "
            f"y ranges {lo:.4g} to {hi:.4g}. Use weighting 'none' for this readout."
        )
        return fit
    too_large = _too_large_message(spec.label, xa[used], ya[used])
    if too_large:
        fit.message = too_large
        return fit

    try:
        _fit_problem(fit, spec, xa, ya, wa, used, fixed, options)
    except _GuessError as exc:
        fit.ok = False
        fit.message = f"{spec.label} {exc}."
    return fit


def _check_weights(weights: Sequence[float] | np.ndarray | None, weighting: Weighting, n: int) -> np.ndarray | None:
    needs = weighting in ("inverse_variance", "binomial")
    if weights is None:
        if needs:
            what = "1/variance" if weighting == "inverse_variance" else "the number of objects"
            raise ValueError(f"weighting={weighting!r} needs per-point weights ({what}); pass weights= or use 'none'.")
        return None
    if not needs:
        raise ValueError(
            f"weights were given but weighting={weighting!r} does not use them; "
            "choose 'inverse_variance' or 'binomial', or drop the weights."
        )
    wa = np.asarray(weights, dtype=float).ravel()
    if wa.size != n:
        raise ValueError(f"weights must have one value per point; got {wa.size} for {n} points.")
    return wa


def _binomial_range_ok(y: np.ndarray) -> bool:
    return bool(np.min(y) >= 0 and np.max(y) <= 100.0)


def _too_large_message(label: str, x: np.ndarray, y: np.ndarray) -> str:
    """Squared residuals of values beyond ~1e100 overflow float64; refuse instead of fitting noise."""
    largest = max(float(np.max(np.abs(x))), float(np.max(np.abs(y))))
    if largest <= _MAX_ABS:
        return ""
    return (
        f"{label}: x or y values up to {largest:.3g} are too large to fit reliably. "
        "Rescale the column first (e.g. divide by 1e6)."
    )


def _negligible(scale: float, y: np.ndarray, sw: np.ndarray) -> bool:
    """True when a residual scale is round-off relative to the data (the fit is exact)."""
    return scale <= 1e-12 * float(np.max(np.abs(y * sw)))


def _set_used(fit: CurveFit, x: np.ndarray, y: np.ndarray, used: np.ndarray) -> None:
    fit.excluded = np.flatnonzero(~used).tolist()
    fit.n = int(np.count_nonzero(used))
    fit.n_distinct_x = int(np.unique(x[used]).size)
    fit.x_used = x[used].tolist()
    fit.y_used = y[used].tolist()


def _fit_problem(
    fit: CurveFit,
    spec: CurveModel,
    xa: np.ndarray,
    ya: np.ndarray,
    wa: np.ndarray | None,
    used: np.ndarray,
    fixed: dict[str, float],
    options: FitOptions,
) -> None:
    x, y = xa[used], ya[used]
    counts = wa[used] if wa is not None else None
    sw = np.sqrt(counts) if options.weighting == "inverse_variance" and counts is not None else np.ones(x.size)

    # hill3 with a fixed plateau cannot flip orientation, so try both slopes.
    signs = [1.0, -1.0] if spec.name == "hill3" and ("bottom" in fixed or "top" in fixed) else [1.0]
    problem: _Problem | None = None
    sol: _Solution | None = None
    for sign in signs:
        candidate = _make_problem(spec, x, y, fixed, sign)
        cand_sol = _solve_starts(candidate, x, y, sw, candidate.starts, candidate.lower, candidate.upper)
        if sol is None or (cand_sol.success and (not sol.success or cand_sol.cost < sol.cost)):
            problem, sol = candidate, cand_sol
    assert problem is not None and sol is not None
    if not sol.success:
        _fail(fit, spec, sol.message)
        return

    if options.weighting in ("relative", "binomial"):
        sw = np.sqrt(_weights_from_fit(options.weighting, y, problem(x, *sol.p), counts))
        sol = _solve(problem, x, y, sw, sol.p, problem.lower, problem.upper)
        if not sol.success:
            _fail(fit, spec, sol.message)
            return

    if options.exclude_outliers:
        x, y, sw, sol, n_out = _exclude_outliers(fit, problem, xa, ya, used, x, y, sw, sol)
        if not sol.success:
            _fail(fit, spec, sol.message)
            return
        if n_out:
            fit.flags.append(f"outliers_excluded:{n_out}")

    loss, f_scale = "linear", 1.0
    scale = _robust_scale((problem(x, *sol.p) - y) * sw)
    if options.robust and not _negligible(scale, y, sw):
        loss, f_scale = "soft_l1", scale
        robust_sol = _solve(problem, x, y, sw, sol.p, problem.lower, problem.upper, loss=loss, f_scale=f_scale)
        if not robust_sol.success:
            _fail(fit, spec, robust_sol.message)
            return
        sol = robust_sol

    _summarize(fit, problem, x, y, sw, sol, options, loss, f_scale)


def _fail(fit: CurveFit, spec: CurveModel, reason: str) -> None:
    fit.ok = False
    fit.flags.append("did_not_converge")
    fit.message = f"{spec.label} did not converge ({reason}). {spec.remedy}"


def _exclude_outliers(
    fit: CurveFit,
    problem: _Problem,
    xa: np.ndarray,
    ya: np.ndarray,
    used: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    sw: np.ndarray,
    sol: _Solution,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, _Solution, int]:
    """Robust fit, drop points with |robust z| > 3, refit the rest."""
    scale = _robust_scale((problem(x, *sol.p) - y) * sw)
    if _negligible(scale, y, sw):
        return x, y, sw, sol, 0
    robust = _solve(problem, x, y, sw, sol.p, problem.lower, problem.upper, loss="soft_l1", f_scale=scale)
    if not robust.success:
        return x, y, sw, sol, 0
    r = (problem(x, *robust.p) - y) * sw
    z = (r - np.median(r)) / (_robust_scale(r) or scale)
    keep = np.abs(z) <= _OUTLIER_Z
    n_out = int(np.count_nonzero(~keep))
    k = len(problem.free)
    if n_out == 0 or np.count_nonzero(keep) < k + 1 or np.unique(x[keep]).size < k:
        return x, y, sw, sol, 0
    new_used = used.copy()
    new_used[np.flatnonzero(used)[~keep]] = False
    _set_used(fit, xa, ya, new_used)
    x, y, sw = x[keep], y[keep], sw[keep]
    refit = _solve(problem, x, y, sw, robust.p, problem.lower, problem.upper)
    return x, y, sw, refit, n_out


def _summarize(
    fit: CurveFit,
    problem: _Problem,
    x: np.ndarray,
    y: np.ndarray,
    sw: np.ndarray,
    sol: _Solution,
    options: FitOptions,
    loss: str,
    f_scale: float,
) -> None:
    spec = problem.spec
    k = len(problem.free)
    n = x.size
    dof = n - k
    p = sol.p
    yhat = problem(x, *p)
    resid = y - yhat
    wresid = resid * sw
    rss = float(np.sum(wresid**2))
    w = sw**2
    y_bar = float(np.sum(w * y) / np.sum(w))
    tss = float(np.sum(w * (y - y_bar) ** 2))
    scale = max(float(np.max(np.abs(y * sw))), _TINY)
    if not (math.isfinite(rss) and math.isfinite(tss)):
        fit.ok = False
        fit.message = (
            f"{spec.label}: with these weights the weighted sums of squares overflow float64 (y times the square "
            f"root of its weight reaches {scale:.3g}), so no statistic of the fit can be computed. Rescale the "
            "weights or the column first: inverse-variance weights act only relative to each other, so dividing "
            "them all by the largest fits the same curve."
        )
        return
    # One factor at a time, as the solver's cost: a Python float power past float range raises OverflowError
    # where a product is inf.
    robust_scale = _robust_scale(wresid)
    s2 = robust_scale * robust_scale if loss != "linear" else rss / dof
    pcov = _covariance(sol.jac, s2, k, problem.scale)
    se = np.sqrt(np.clip(np.diag(pcov), 0.0, np.inf)) if np.all(np.isfinite(pcov)) else np.full(k, np.inf)
    t_crit = _t_crit(options.confidence, dof)

    round_off = 1e-12 * scale
    # The round-off level of a sum of squares of these y. inf past float range, where every finite tss is below
    # the true floor, so the comparisons below still hold.
    floor = n * (round_off * round_off)
    # y that does not vary beyond round-off: there is no effect to detect, and an F-test
    # or R2 of round-off against round-off is noise (p = 2e-11 for a line through 3.3s).
    flat = tss <= floor
    fit.ok = True
    fit.message = ""
    fit.dof = int(dof)
    fit.rss = rss
    fit.r2 = (1.0 if rss <= floor else 0.0) if flat else 1.0 - rss / tss
    fit.adj_r2 = 1.0 - (1.0 - fit.r2) * (n - 1) / dof if dof > 0 else math.nan
    fit.rmse = math.sqrt(float(np.mean(resid**2)))
    # Relative and binomial weights come from each model's own fit; inverse-variance ones are the same for all.
    sum_log_w = float(np.sum(np.log(w))) if options.weighting in ("relative", "binomial") else 0.0
    fit.aicc, fit.bic = _info_criteria(rss, n, k, floor, sum_log_w)
    if spec.name != "constant":
        fit.p_vs_constant = 1.0 if flat else _f_test(tss, n - 1, rss, dof)[1]
    fit.runs_p = _runs_p(x, resid, scale)
    fit.residuals = resid.tolist()

    # Curve and delta-method confidence band, from the optimizer's own parameters.
    x_lo, x_hi = float(np.min(x)), float(np.max(x))
    if spec.log_x_curve and np.any(x > 0):
        x_lo = float(np.min(x[x > 0]))
        xc = np.logspace(math.log10(x_lo), math.log10(x_hi), options.n_curve)
    else:
        xc = np.linspace(x_lo, x_hi, options.n_curve)
    with np.errstate(all="ignore"):
        yc = problem(xc, *p)
    fit.x_curve, fit.y_curve = xc.tolist(), yc.tolist()
    if np.all(np.isfinite(pcov)):
        jac = _numeric_grad(lambda q: problem(xc, *q), p, _param_scales(p, pcov))
        with np.errstate(all="ignore"):
            half = t_crit * np.sqrt(np.clip(np.einsum("ij,jk,ik->i", jac, pcov, jac), 0.0, np.inf))
        if np.all(np.isfinite(half)):  # otherwise the band stays empty (hidden in the UI)
            fit.band_low, fit.band_high = (yc - half).tolist(), (yc + half).tolist()

    lo_ci, hi_ci = p - t_crit * se, p + t_crit * se
    if options.ci_method == "bootstrap":
        boot = _bootstrap(problem, x, y, sw, yhat, p, options, loss, f_scale)
        if boot.shape[0] >= _BOOTSTRAP_MIN_SUCCESS * options.n_bootstrap:
            alpha = 1.0 - options.confidence
            lo_ci = np.percentile(boot, 100 * alpha / 2, axis=0)
            hi_ci = np.percentile(boot, 100 * (1 - alpha / 2), axis=0)
        else:
            fit.flags.append(f"bootstrap_unstable:{boot.shape[0]}")
        fit.derived["bootstrap_success"] = boot.shape[0] / options.n_bootstrap

    fit.fixed = dict(problem.fixed)
    fit.params = {}
    fit.se, fit.ci_low, fit.ci_high = {}, {}, {}
    free_index = {name: i for i, name in enumerate(problem.free)}
    for name in spec.params:
        if name in free_index:
            i = free_index[name]
            fit.params[name], fit.se[name] = float(p[i]), float(se[i])
            fit.ci_low[name], fit.ci_high[name] = float(lo_ci[i]), float(hi_ci[i])
        else:
            value = problem.fixed[name]
            fit.params[name], fit.se[name], fit.ci_low[name], fit.ci_high[name] = value, 0.0, value, value
    fit.cov = {a: {b: float(pcov[i, j]) for j, b in enumerate(problem.free)} for i, a in enumerate(problem.free)}

    _flag_bounds(fit, problem, sol, pcov)
    if spec.name == "hill3":
        fit.derived["hill"] = problem.hill_sign
    _canonicalize(fit, problem)
    if spec.anchored:
        fit.derived["x0"] = problem.x0
    if spec.name != "constant" and fit.p_vs_constant > 1.0 - options.confidence:
        fit.flags.append("no_dose_effect")
    if fit.runs_p < 1.0 - options.confidence:
        fit.flags.append("nonrandom_residuals")
    _flag_eligibility(fit, spec, k)
    _flag_plateaus(fit, problem, x, p)
    if spec.zero_dose_asymptote:
        _hill_derived(fit, spec, x, options)
    else:
        _other_derived(fit, spec, x)


def _near_bound(value: float, bound: float) -> bool:
    return math.isfinite(bound) and abs(value - bound) <= 1e-6 * max(abs(bound), 1.0)


def _flag_bounds(fit: CurveFit, problem: _Problem, sol: _Solution, pcov: np.ndarray) -> None:
    for i, name in enumerate(problem.free):
        # In the parameter's own unit and from its own origin: _near_bound's floor of 1.0 is a trillion
        # times a 1e-12 plateau, and its relative tolerance on a baseline of 1e10 is wider than the curve.
        unit, origin = float(problem.scale[i]), float(problem.offset[i])
        value = (float(sol.p[i]) - origin) / unit
        lower, upper = (float(problem.lower[i]) - origin) / unit, (float(problem.upper[i]) - origin) / unit
        active = sol.active.size > i and sol.active[i] != 0
        if active or _near_bound(value, lower) or _near_bound(value, upper):
            fit.flags.append(f"param_at_bound:{name}")
    if not np.all(np.isfinite(pcov)):
        fit.flags.append("unidentifiable")


def _swap_cov(cov: dict[str, dict[str, float]], a: str, b: str, negate: str | None) -> dict[str, dict[str, float]]:
    rename = {a: b, b: a}
    out = {rename.get(r, r): {rename.get(c, c): v for c, v in row.items()} for r, row in cov.items()}
    if negate and negate in out:
        for r, row in out.items():
            for c in row:
                if (r == negate) != (c == negate):
                    row[c] = -row[c]
    return out


_SLOPE_PARAM = {"hill4": "hill", "boltzmann": "slope"}


def _can_reorient(problem: _Problem) -> bool:
    """bottom/top can swap (with the slope sign) without changing the curve.

    True for hill3/hill4/Boltzmann when both plateaus and the slope are free;
    hill3's +-1 slope is not a parameter, so its flip is recorded in
    ``derived["hill"]``. Not exact for 5PL, so hill5 is never reoriented.
    """
    name = problem.spec.name
    free = set(problem.free)
    slope = _SLOPE_PARAM.get(name)
    return name in ("hill3", *_SLOPE_PARAM) and {"bottom", "top"} <= free and (slope is None or slope in free)


def _canonicalize(fit: CurveFit, problem: _Problem) -> None:
    """Report sigmoids with bottom <= top; the slope sign flips to keep the same curve."""
    if not _can_reorient(problem) or fit.params["bottom"] <= fit.params["top"]:
        return
    slope = _SLOPE_PARAM.get(problem.spec.name)
    for d in (fit.params, fit.se, fit.ci_low, fit.ci_high):
        d["bottom"], d["top"] = d["top"], d["bottom"]
    if slope is not None:
        value, lo, hi = fit.params[slope], fit.ci_low[slope], fit.ci_high[slope]
        fit.params[slope], fit.ci_low[slope], fit.ci_high[slope] = -value, -hi, -lo
    else:
        fit.derived["hill"] = -fit.derived["hill"]
    fit.cov = _swap_cov(fit.cov, "bottom", "top", slope)
    fit.flags.append("orientation_swapped")


def _flag_eligibility(fit: CurveFit, spec: CurveModel, k: int) -> None:
    if fit.n_distinct_x < k + 1 + spec.extra_distinct_x:
        fit.flags.append("too_few_doses")
    if fit.n < k + 3:  # AICc needs n - K - 1 > 0 with K = k + 1 (the residual variance)
        fit.flags.append("too_few_points")


def _flag_plateaus(fit: CurveFit, problem: _Problem, x: np.ndarray, p: np.ndarray) -> None:
    """Flag fits whose asymptote lies beyond the observed x range (< 90% reached)."""
    spec = problem.spec
    prm = fit.params
    x_hi = float(np.max(x))
    with np.errstate(all="ignore"):
        y_hi = float(problem(np.array([x_hi]), *p)[0])
        if spec.zero_dose_asymptote:
            hill = prm.get("hill", fit.derived.get("hill", 1.0))
            start, end = (prm["bottom"], prm["top"]) if hill > 0 else (prm["top"], prm["bottom"])
            positive = x[x > 0]
            low_reached = bool(np.any(x == 0)) or positive.size == 0
            ends = [(y_hi - start) / (end - start)] if end != start else []
            if not low_reached and end != start:
                y_lo = float(problem(np.array([positive.min()]), *p)[0])
                ends.append(1.0 - (y_lo - start) / (end - start))
        elif spec.name == "boltzmann":
            start, end = (prm["bottom"], prm["top"]) if prm["slope"] > 0 else (prm["top"], prm["bottom"])
            y_lo = float(problem(np.array([float(np.min(x))]), *p)[0])
            ends = [(y_hi - start) / (end - start), 1.0 - (y_lo - start) / (end - start)] if end != start else []
        elif spec.name == "logistic_growth":
            ends = [(y_hi - prm["n0"]) / (prm["K"] - prm["n0"])] if prm["K"] != prm["n0"] else []
        elif spec.name == "gompertz":
            ends = [y_hi / prm["A"]]
        elif spec.name == "exp_plateau":
            ends = [(y_hi - prm["y0"]) / (prm["plateau"] - prm["y0"])] if prm["plateau"] != prm["y0"] else []
        elif spec.name == "michaelis_menten":
            ends = [y_hi / prm["vmax"]] if prm["vmax"] != 0 else []
        else:
            ends = []
    if any(not math.isfinite(e) or e < _PLATEAU_FRACTION for e in ends):
        fit.flags.append("plateau_not_reached")


def _rate_to_time(rate: float, lo: float, hi: float) -> tuple[float, float, float]:
    """ln2/rate for a positive rate, with the interval mapped through the transform."""
    if not rate > 0:
        return math.nan, math.nan, math.nan
    # An upper rate of inf maps to time 0; a lower rate <= 0 means the time is unbounded.
    return LN2 / rate, LN2 / hi if hi > 0 else math.nan, LN2 / lo if lo > 0 else math.inf


def _other_derived(fit: CurveFit, spec: CurveModel, x: np.ndarray) -> None:
    prm, lo, hi = fit.params, fit.ci_low, fit.ci_high
    if spec.name == "exponential":
        k = prm["k"]
        if k > 0:
            t, t_lo, t_hi = _rate_to_time(k, lo["k"], hi["k"])
            fit.derived.update(doubling_time=t, doubling_time_ci_low=t_lo, doubling_time_ci_high=t_hi)
        elif k < 0:
            t, t_lo, t_hi = _rate_to_time(-k, -hi["k"], -lo["k"])
            fit.derived.update(half_time=t, half_time_ci_low=t_lo, half_time_ci_high=t_hi)
    elif spec.name == "exp_plateau":
        t, t_lo, t_hi = _rate_to_time(prm["k"], lo["k"], hi["k"])
        fit.derived.update(half_time=t, half_time_ci_low=t_lo, half_time_ci_high=t_hi)
    elif spec.name == "logistic_growth":
        t, t_lo, t_hi = _rate_to_time(prm["r"], lo["r"], hi["r"])
        fit.derived.update(doubling_time=t, doubling_time_ci_low=t_lo, doubling_time_ci_high=t_hi)
    elif spec.name == "log_linear":
        fit.derived.update(
            change_per_decade=prm["b"], change_per_decade_ci_low=lo["b"], change_per_decade_ci_high=hi["b"]
        )
    elif spec.name == "poly2" and prm["c2"] != 0:
        vx = -prm["c1"] / (2.0 * prm["c2"])
        fit.derived.update(vertex_x=vx, vertex_y=float(_poly2(np.array(vx), prm["c0"], prm["c1"], prm["c2"])))
    elif spec.name == "boltzmann":
        positive = x[x > 0]
        if positive.size == x.size and _is_log_spaced(positive):
            fit.flags.append("log_spaced_x")


def _spacing_cv(d: np.ndarray) -> float:
    mean = float(np.mean(d))
    return float(np.std(d)) / mean if mean > 0 else math.inf


def _is_log_spaced(x: np.ndarray) -> bool:
    """Even steps in log x but very uneven steps in x (a dilution series)."""
    levels = np.unique(x)
    if levels.size < 4:
        return False
    return _spacing_cv(np.diff(np.log(levels))) < 0.1 and _spacing_cv(np.diff(levels)) > 0.5


def _hill_derived(fit: CurveFit, spec: CurveModel, x: np.ndarray, options: FitOptions) -> None:
    prm = fit.params
    positive = x[x > 0]
    l_min, l_max = math.log10(float(positive.min())), math.log10(float(positive.max()))
    hill = prm.get("hill", fit.derived.get("hill", 1.0))
    if abs(hill) > _STEP_LIKE_HILL:
        fit.flags.append("step_like_hill")
    if spec.name == "hill5":  # log_ec50 is the inflection, not the half-maximal dose
        log_ec50, half = _log_ecx_ci(fit, 50.0)
        log_lo, log_hi = log_ec50 - half, log_ec50 + half
    else:
        log_ec50, log_lo, log_hi = prm["log_ec50"], fit.ci_low["log_ec50"], fit.ci_high["log_ec50"]
    if not l_min <= log_ec50 <= l_max:
        fit.flags.append("ec50_extrapolated")
    width = log_hi - log_lo
    if not math.isfinite(width) or width > (l_max - l_min):
        fit.flags.append("ec50_ambiguous")
    fit.derived["span"] = prm["top"] - prm["bottom"]
    keys = ["ec50", "ec50_ci_low", "ec50_ci_high", "ec10", "ec80", "ec90"]
    if options.dose_unit is not None:
        keys += ["pec50", "pec50_ci_low", "pec50_ci_high"]
    if "no_dose_effect" in fit.flags:
        fit.derived.update(dict.fromkeys(keys, math.nan))
        return
    with np.errstate(over="ignore"):
        ec50, ec50_lo, ec50_hi = (float(np.power(10.0, v)) for v in (log_ec50, log_lo, log_hi))
    fit.derived.update(ec50=ec50, ec50_ci_low=ec50_lo, ec50_ci_high=ec50_hi)
    for pct in (10, 80, 90):
        fit.derived[f"ec{pct}"] = ec_x(fit, pct)[0]
    if options.dose_unit is not None:
        shift = math.log10(DOSE_UNITS[options.dose_unit])
        fit.derived["pec50"] = -(log_ec50 + shift)
        fit.derived["pec50_ci_low"] = -(log_hi + shift)
        fit.derived["pec50_ci_high"] = -(log_lo + shift)


def _bootstrap(
    problem: _Problem,
    x: np.ndarray,
    y: np.ndarray,
    sw: np.ndarray,
    yhat: np.ndarray,
    p: np.ndarray,
    options: FitOptions,
    loss: str,
    f_scale: float,
) -> np.ndarray:
    """Bootstrap parameter samples (rows = converged replicates).

    With replicated x levels the points (wells) are resampled within each level,
    which keeps the dose design; otherwise standardized residuals are resampled.
    hill3/hill4/Boltzmann replicates are put in the same orientation as the fit.
    """
    rng = np.random.default_rng(options.seed)
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    stratified = bool(np.all(counts >= 2))
    groups = [np.flatnonzero(inverse == g) for g in range(counts.size)] if stratified else []
    std_resid = (y - yhat) * sw
    samples = []
    for _ in range(options.n_bootstrap):
        if stratified:
            idx = np.concatenate([rng.choice(g, g.size) for g in groups])
            xb, yb, swb = x[idx], y[idx], sw[idx]
        else:
            xb, swb = x, sw
            yb = yhat + rng.choice(std_resid, std_resid.size) / sw
        sol = _solve(problem, xb, yb, swb, p, problem.lower, problem.upper, loss=loss, f_scale=f_scale)
        if sol.success:
            samples.append(_oriented_like(problem, sol.p, p))
    return np.asarray(samples, dtype=float).reshape(-1, p.size)


def _oriented_like(problem: _Problem, q: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """``q`` re-expressed in the bottom/top orientation of ``reference`` (same curve)."""
    slope = _SLOPE_PARAM.get(problem.spec.name)
    if slope is None or not _can_reorient(problem):
        return q
    b, t = problem.free.index("bottom"), problem.free.index("top")
    if (q[b] <= q[t]) == (reference[b] <= reference[t]):
        return q
    out = q.copy()
    out[b], out[t] = q[t], q[b]
    out[problem.free.index(slope)] *= -1.0
    return out


# --------------------------------------------------------------------------
# ECx
# --------------------------------------------------------------------------


def _log10_ecx(params: Mapping[str, float], hill: float, fraction: float) -> float:
    """log10 of the dose giving ``fraction`` of the effect from the zero-dose plateau."""
    s = params.get("s", 1.0)
    if hill == 0 or not 0 < fraction < 1:
        return math.nan
    g = fraction ** (1.0 / s) if hill > 0 else (1.0 - fraction) ** (1.0 / s)
    u = 1.0 / g - 1.0
    if u <= 0:
        return math.nan
    return params["log_ec50"] - math.log10(u) / hill


def _log_ecx_ci(fit: CurveFit, pct: float) -> tuple[float, float]:
    """log10 ECx and the half-width of its delta-method interval on the log10 scale."""
    if fit.model not in ("hill3", "hill4", "hill5"):
        raise ValueError(f"ec_x needs a hill3, hill4 or hill5 fit; got {fit.model!r}.")
    if not 0 < pct < 100:
        raise ValueError(f"pct={pct!r} must be between 0 and 100 (exclusive), e.g. 50 for EC50.")
    if not fit.ok:
        return math.nan, math.nan
    fraction = pct / 100.0
    free = list(fit.cov)
    fixed_hill = fit.derived.get("hill", 1.0)

    def log_ecx(q: np.ndarray) -> float:
        params = dict(fit.params)
        params.update(zip(free, map(float, q), strict=True))
        return _log10_ecx(params, params.get("hill", fixed_hill), fraction)

    p = np.array([fit.params[name] for name in free], dtype=float)
    pcov = np.array([[fit.cov[a][b] for b in free] for a in free], dtype=float)
    centre = log_ecx(p)
    if not math.isfinite(centre):
        return math.nan, math.nan
    if not np.all(np.isfinite(pcov)):
        return centre, math.inf
    grad = _numeric_grad(log_ecx, p, _param_scales(p, pcov))
    return centre, _t_crit(fit.confidence, fit.dof) * math.sqrt(max(float(grad @ pcov @ grad), 0.0))


def ec_x(fit: CurveFit, pct: float) -> tuple[float, tuple[float, float]]:
    """Dose giving ``pct`` % of the effect, with a delta-method CI on log dose.

    ``ECx = EC50 * (x / (100 - x)) ** (1 / |hill|)`` for 3PL/4PL (the effect is
    measured from the zero-dose plateau, so it holds for rising and falling
    curves alike); 5PL uses the asymmetric equivalent. Returns NaN when the fit
    failed or showed no effect (``no_dose_effect``), since an EC value of a
    flat response is meaningless.
    """
    centre, half = _log_ecx_ci(fit, pct)
    if "no_dose_effect" in fit.flags:
        return math.nan, (math.nan, math.nan)
    with np.errstate(over="ignore"):
        value, lo, hi = (float(np.power(10.0, v)) for v in (centre, centre - half, centre + half))
    return value, (lo, hi)


# --------------------------------------------------------------------------
# Several models, several groups
# --------------------------------------------------------------------------


def fit_models(
    models: Sequence[str],
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    weights: Sequence[float] | np.ndarray | None = None,
    options: FitOptions | None = None,
    criterion: Criterion = "aicc",
) -> list[CurveFit]:
    """Fit each model and rank the eligible ones.

    A fit is ranked only when it converged, has ``n >= k + 3`` points and
    ``n_distinct_x >= k + 1`` x levels (``too_few_points``/``too_few_doses``
    otherwise) and was fitted on the same points as the other ranked models
    (``different_points`` otherwise; AICc of different data is not comparable).
    ``delta_aicc`` and ``akaike_weight`` are AICc-based; ``best`` uses
    ``criterion`` and prefers the model with fewer parameters when the
    difference is below 2 (flag ``indistinguishable``). When both hill3 and
    hill4 are ranked and hill4 has the free Hill slope, ``hill4.derived["p_vs_hill3"]``
    holds the nested F-test.
    """
    criterion = as_literal(criterion, CRITERIA, field="criterion")
    names = list(dict.fromkeys(models))
    for name in names:
        _model(name)
    fits = [fit_curve(name, x, y, weights=weights, options=options) for name in names]
    _rank(fits, criterion)
    return fits


def _rank(fits: list[CurveFit], criterion: Criterion) -> None:
    ineligible = ("too_few_doses", "too_few_points")
    candidates = [
        f
        for f in fits
        if f.ok and f.model != "lowess" and math.isfinite(f.aicc) and not any(flag in f.flags for flag in ineligible)
    ]
    if not candidates:
        return
    signatures: dict[tuple[int, ...], list[CurveFit]] = {}
    for f in candidates:
        signatures.setdefault(tuple(f.excluded), []).append(f)
    key = max(signatures, key=lambda s: (len(signatures[s]), -len(s)))
    for sig, group in signatures.items():
        if sig != key:
            for f in group:
                f.flags.append("different_points")
    ranked = signatures[key]
    best_aicc = min(f.aicc for f in ranked)
    raw = [math.exp(-0.5 * (f.aicc - best_aicc)) for f in ranked]
    total = sum(raw)
    for f, w in zip(ranked, raw, strict=True):
        f.delta_aicc = f.aicc - best_aicc
        f.akaike_weight = w / total
    score = {id(f): (f.aicc if criterion == "aicc" else f.bic) for f in ranked}
    low = min(score.values())
    close = [f for f in ranked if score[id(f)] - low < 2.0]
    best = min(close, key=lambda f: (f.n_free, score[id(f)]))
    best.best = True
    if len(close) > 1:
        best.flags.append("indistinguishable")
    by_model = {f.model: f for f in ranked}
    # A fixed Hill slope leaves hill4 with hill3's parameters, so it nests nothing.
    if "hill3" in by_model and "hill4" in by_model and by_model["hill3"].dof > by_model["hill4"].dof:
        by_model["hill4"].derived["p_vs_hill3"] = compare_nested(by_model["hill3"], by_model["hill4"])[1]


def fit_groups(
    frame: pd.DataFrame,
    x: str,
    y: str,
    group: str | None,
    models: Sequence[str],
    *,
    weight_col: str | None = None,
    options: FitOptions | None = None,
    criterion: Criterion = "aicc",
) -> list[CurveFit]:
    """:func:`fit_models` per value of ``group`` (one group when ``None``).

    ``x``/``y``/``weight_col`` are coerced to numbers (unparseable cells become
    NaN and are excluded). Each fit's ``group`` is the group value as text
    (``"(missing)"`` for a missing value) and its ``excluded`` positions refer
    to rows of ``frame`` (``iloc`` positions).
    """
    columns = [c for c in (x, y, group, weight_col) if c is not None]
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(
            f"fit_groups: column(s) {missing} not found. Available columns: {', '.join(map(str, frame.columns))}."
        )

    def numeric(col: str) -> np.ndarray:
        return pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)

    xv, yv = numeric(x), numeric(y)
    wv = numeric(weight_col) if weight_col is not None else None
    if group is None:
        parts: list[tuple[str | None, np.ndarray]] = [(None, np.arange(len(frame)))]
    else:
        indices = frame.groupby(group, sort=True, dropna=False, observed=True).indices
        parts = [("(missing)" if pd.isna(key) else str(key), np.asarray(pos)) for key, pos in indices.items()]
    out: list[CurveFit] = []
    for label, pos in parts:
        fits = fit_models(
            models, xv[pos], yv[pos], weights=wv[pos] if wv is not None else None, options=options, criterion=criterion
        )
        for f in fits:
            f.group = label
            f.excluded = [int(pos[i]) for i in f.excluded]
        out.extend(fits)
    return out


def compare_nested(simple: CurveFit, complex_: CurveFit) -> tuple[float, float]:
    """Extra-sum-of-squares F-test of ``simple`` nested in ``complex_``.

    Returns ``(F, p)``; ``(nan, nan)`` when either fit failed. Both fits must
    be on the same points, and ``simple`` must have more residual degrees of
    freedom (fewer parameters).
    """
    if not (simple.ok and complex_.ok):
        return math.nan, math.nan
    if simple.n != complex_.n:
        raise ValueError(
            f"compare_nested needs both fits on the same points; got n={simple.n} ({simple.model}) "
            f"and n={complex_.n} ({complex_.model})."
        )
    if simple.dof <= complex_.dof:
        raise ValueError(
            f"compare_nested: {simple.model!r} (dof {simple.dof}) must have fewer parameters than "
            f"{complex_.model!r} (dof {complex_.dof}); swap the arguments."
        )
    return _f_test(simple.rss, simple.dof, complex_.rss, complex_.dof)


# --------------------------------------------------------------------------
# LOWESS
# --------------------------------------------------------------------------


def _lowess_at(xs: np.ndarray, ys: np.ndarray, rw: np.ndarray, points: np.ndarray, r: int) -> np.ndarray:
    """Local-linear tricube fit at ``points`` using the ``r`` nearest of sorted ``xs``.

    The r nearest neighbours of a point form a contiguous window of the sorted
    data, found by a vectorized binary search, so the work is O(points * r)
    and is processed in chunks to bound memory.
    """
    n = xs.size
    out = np.empty(points.size)
    chunk = max(1, _LOWESS_CHUNK_ELEMENTS // r)
    offsets = np.arange(r)
    for begin in range(0, points.size, chunk):
        x0 = points[begin : begin + chunk]
        lo = np.zeros(x0.size, dtype=np.int64)
        hi = np.full(x0.size, n - r, dtype=np.int64)
        while np.any(lo < hi):  # smallest start s with x0 - xs[s] <= xs[s + r] - x0
            mid = (lo + hi) // 2
            right = xs[np.minimum(mid + r, n - 1)]
            go_right = (x0 - xs[mid]) > (right - x0)
            go_right &= mid + r < n
            lo = np.where(go_right & (lo < hi), mid + 1, lo)
            hi = np.where(~go_right & (lo < hi), mid, hi)
        idx = lo[:, None] + offsets
        dx = xs[idx] - x0[:, None]
        # The window is contiguous in sorted x, so its farthest point is an end.
        h = np.maximum(np.abs(dx[:, 0]), np.abs(dx[:, -1]))
        u = np.abs(dx)
        u /= np.where(h > 0, h, 1.0)[:, None]
        tricube = (1.0 - u**3) ** 3
        w = tricube * rw[idx]
        dead = w.sum(axis=1) <= 0  # every robust weight zero: fall back to tricube only
        if np.any(dead):
            w[dead] = tricube[dead]
        dead = w.sum(axis=1) <= 0  # every point tied at the window edge: equal weights
        if np.any(dead):
            w[dead] = 1.0
        yw = ys[idx]
        s0 = w.sum(axis=1)
        s1 = np.einsum("ij,ij->i", w, dx)
        s2 = np.einsum("ij,ij,ij->i", w, dx, dx)
        t0 = np.einsum("ij,ij->i", w, yw)
        t1 = np.einsum("ij,ij,ij->i", w, dx, yw)
        det = s0 * s2 - s1 * s1
        with np.errstate(divide="ignore", invalid="ignore"):
            local_linear = (s2 * t0 - s1 * t1) / det
        # Local-linear estimate at x0; the weighted mean when every x in the window is equal.
        out[begin : begin + chunk] = np.where(det > 1e-12 * s0 * s2, local_linear, t0 / s0)
    return out


def lowess_curve(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    frac: float = 0.3,
    iterations: int = 2,
    n_out: int = 200,
) -> CurveFit:
    """Robust LOWESS (Cleveland) smoother as a :class:`CurveFit` (no AIC; never ranked).

    ``frac`` of the points are used for each local-linear tricube fit and
    ``iterations`` bisquare robustness passes follow the first. Up to 2000
    points the smoother is evaluated at every point; above that it is evaluated
    on a 500-point grid and interpolated, which keeps 100k points to seconds.
    """
    if not 0 < frac <= 1:
        raise ValueError(f"frac={frac!r} must be in (0, 1]; it is the share of points in each local fit.")
    if iterations < 0:
        raise ValueError(f"iterations={iterations!r} must be >= 0.")
    xa = np.asarray(x, dtype=float).ravel()
    ya = np.asarray(y, dtype=float).ravel()
    if xa.size != ya.size:
        raise ValueError(f"x and y must have the same length; got {xa.size} and {ya.size}.")
    fit = CurveFit(model="lowess")
    finite = np.isfinite(xa) & np.isfinite(ya)
    _set_used(fit, xa, ya, finite)
    if fit.n < 3 or fit.n_distinct_x < 2:
        fit.message = f"LOWESS smoother needs at least 3 points with 2 distinct x values; got {fit.n} points."
        return fit
    too_large = _too_large_message("LOWESS smoother", xa[finite], ya[finite])
    if too_large:
        fit.message = too_large
        return fit
    order = np.argsort(xa[finite], kind="stable")
    xs, ys = xa[finite][order], ya[finite][order]
    r = min(max(math.ceil(frac * xs.size), 2), xs.size)
    exact = xs.size <= _LOWESS_EXACT_MAX
    grid = xs if exact else np.linspace(xs[0], xs[-1], _LOWESS_GRID)
    rw = np.ones(xs.size)
    fitted = np.empty(xs.size)
    for step in range(iterations + 1):
        at_grid = _lowess_at(xs, ys, rw, grid, r)
        fitted = at_grid if exact else np.interp(xs, grid, at_grid)
        if step == iterations:
            break
        resid = ys - fitted
        s = float(np.median(np.abs(resid)))
        if s <= 0:
            break
        rw = np.clip(1.0 - (resid / (6.0 * s)) ** 2, 0.0, 1.0) ** 2
    xo = np.linspace(xs[0], xs[-1], n_out)
    yo = _lowess_at(xs, ys, rw, xo, r)
    resid_sorted = ys - fitted
    resid = np.empty_like(resid_sorted)
    resid[order] = resid_sorted
    fit.ok = True
    fit.residuals = resid.tolist()
    fit.x_curve, fit.y_curve = xo.tolist(), yo.tolist()
    rss = float(np.sum(resid**2))
    tss = float(np.sum((ys - ys.mean()) ** 2))
    fit.rss = rss
    fit.r2 = 1.0 - rss / tss if tss > 0 else math.nan
    fit.rmse = math.sqrt(rss / xs.size)
    fit.derived = {"frac": float(frac), "iterations": float(iterations)}
    return fit


# --------------------------------------------------------------------------
# Tables and explanations
# --------------------------------------------------------------------------

_FRAME_BASE = (
    "group",
    "model",
    "label",
    "ok",
    "best",
    "message",
    "n",
    "n_distinct_x",
    "dof",
    "rss",
    "r2",
    "adj_r2",
    "rmse",
    "aicc",
    "bic",
    "delta_aicc",
    "akaike_weight",
    "p_vs_constant",
    "runs_p",
    "flags",
)


def fits_to_frame(fits: Sequence[CurveFit]) -> pd.DataFrame:
    """One row per fit (group x model) with every parameter, its SE and CI, and derived values.

    Parameter columns are ``<p>``, ``<p>_se``, ``<p>_ci_low``, ``<p>_ci_high``;
    derived values keep their own names (``ec50``, ``ec50_ci_low``, ...);
    ``flags`` is ``;``-joined.
    """
    rows: list[dict[str, Any]] = []
    param_cols: dict[str, None] = {}
    derived_cols: dict[str, None] = {}
    for f in fits:
        row: dict[str, Any] = {
            "group": f.group,
            "model": f.model,
            "label": f.label,
            "ok": f.ok,
            "best": f.best,
            "message": f.message,
            "n": f.n,
            "n_distinct_x": f.n_distinct_x,
            "dof": f.dof,
            "rss": f.rss,
            "r2": f.r2,
            "adj_r2": f.adj_r2,
            "rmse": f.rmse,
            "aicc": f.aicc,
            "bic": f.bic,
            "delta_aicc": f.delta_aicc,
            "akaike_weight": f.akaike_weight,
            "p_vs_constant": f.p_vs_constant,
            "runs_p": f.runs_p,
            "flags": ";".join(f.flags),
        }
        for name, value in f.params.items():
            cols = (name, f"{name}_se", f"{name}_ci_low", f"{name}_ci_high")
            row.update(zip(cols, (value, f.se.get(name), f.ci_low.get(name), f.ci_high.get(name)), strict=True))
            param_cols.update(dict.fromkeys(cols))
        for name, value in f.derived.items():
            row[name] = value
            if name not in param_cols:
                derived_cols[name] = None
        rows.append(row)
    columns = list(_FRAME_BASE) + list(param_cols) + [c for c in derived_cols if c not in param_cols]
    return pd.DataFrame(rows, columns=columns)


def _fmt(value: float) -> str:
    return f"{value:.3g}" if math.isfinite(value) else "n/a"


def explain_flags(fit: CurveFit) -> list[str]:
    """One plain-language sentence per flag (UI tooltip and assistant text)."""
    spec = MODELS.get(fit.model)
    label = fit.label
    k = fit.n_free
    alpha = 1.0 - fit.confidence
    sentences: list[str] = []
    for flag in fit.flags:
        code, _, detail = flag.partition(":")
        if code == "zero_dose_used_as_asymptote":
            text = "Vehicle (dose 0) points were used as the zero-dose plateau of the curve."
        elif code == "zero_dose_excluded":
            reason = (
                f"{label} is defined only for x > 0"
                if spec is not None and spec.x_domain == "positive"
                else "'vehicle as zero-dose asymptote' is switched off"
            )
            text = f"Points at dose 0 (vehicle) were left out of the fit because {reason}."
        elif code == "x_out_of_domain":
            needs = "x > 0" if spec is not None and spec.x_domain == "positive" else "x >= 0"
            text = f"{detail} point(s) with negative x were left out: {label} needs {needs}."
        elif code == "ec50_extrapolated":
            text = "The EC50 lies outside the tested dose range, so it is extrapolated; extend the dose range to confirm it."
        elif code == "ec50_ambiguous":
            text = (
                "The EC50 is poorly determined: its confidence interval is wider than the tested dose range "
                "or could not be estimated."
            )
        elif code == "param_at_bound":
            text = f"Parameter '{detail}' stopped at the edge of its allowed range, so the data do not pin it down."
        elif code == "plateau_not_reached":
            text = (
                "The data do not reach the fitted plateau (less than 90% of the way), so the asymptote is extrapolated."
            )
        elif code == "step_like_hill":
            text = (
                f"The Hill slope is steeper than ±{_STEP_LIKE_HILL:g}, so the response looks like a step; this often "
                "means too few doses near the EC50 or a batch difference between doses."
            )
        elif code == "too_few_doses":
            needed = k + 1 + (spec.extra_distinct_x if spec is not None else 0)
            text = (
                f"Only {fit.n_distinct_x} distinct x values (doses): {label} needs at least {needed} to be "
                "compared with other models, so it was not ranked (with as many doses as parameters it overfits)."
            )
        elif code == "too_few_points":
            text = f"Only {fit.n} points: {label} needs at least {k + 3} to be ranked against other models."
        elif code == "no_dose_effect":
            text = (
                f"The curve is not significantly better than a flat line (p = {_fmt(fit.p_vs_constant)} > "
                f"{alpha:.2g}): there is no detectable effect of x, so EC values are not reported."
            )
        elif code == "nonrandom_residuals":
            text = (
                f"The points are not scattered randomly around the curve (runs test p = {_fmt(fit.runs_p)}); "
                "the model shape may be wrong."
            )
        elif code == "outliers_excluded":
            text = f"{detail} outlier point(s) (|robust z| > {_OUTLIER_Z:g}) were excluded and the curve refitted."
        elif code == "orientation_swapped":
            text = (
                "Bottom and top were swapped so that bottom <= top, and the slope sign was flipped to describe "
                "the same curve (a falling response has a negative Hill slope)."
            )
        elif code == "confounded_with_batch":
            text = (
                "Each dose comes from a single plate, batch or session, so a dose effect cannot be separated "
                "from a batch effect."
            )
        elif code == "did_not_converge":
            text = fit.message or f"{label} did not converge."
        elif code == "unidentifiable":
            text = "The parameters could not all be estimated from these data, so their standard errors are infinite."
        elif code == "log_spaced_x":
            text = (
                "x looks log-spaced (like a dilution series); a Hill (4PL) model on log dose usually describes "
                "such data better than a Boltzmann sigmoid on linear x."
            )
        elif code == "indistinguishable":
            text = "Other models fit about as well (difference below 2); the one with the fewest parameters was chosen."
        elif code == "different_points":
            text = (
                f"{label} was fitted on a different set of points ({fit.n}) than the other models, so it "
                "was not ranked against them."
            )
        elif code == "bootstrap_unstable":
            text = (
                f"Only {detail} bootstrap resamples converged (fewer than {_BOOTSTRAP_MIN_SUCCESS:.0%}), "
                "so the Wald intervals are shown instead."
            )
        else:
            text = f"Unrecognised flag '{flag}'."
        sentences.append(text)
    return sentences
