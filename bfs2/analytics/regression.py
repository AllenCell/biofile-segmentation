"""
Dependency-light curve fitting for the interactive Data Viewer (F10).

When the user box-selects points on a track, the Data Viewer offers "Fit
linear" / "Fit exponential". These helpers fit the selected ``(x, y)`` points
with pure NumPy (no SciPy), returning a result dict suitable for overlaying a
fit curve and populating a results panel: ``coeffs`` (named), ``equation`` (a
human-readable string), ``r2`` (coefficient of determination on the *original*
y scale), ``rmse``, ``n``, and ``y_fit`` (predictions on a sorted x grid for
the overlay trace, with the matching ``x_fit`` grid).

Degenerate inputs never raise: fewer than two points, an all-equal x (no
slope is identifiable), or — for the exponential — non-positive y (``log`` is
undefined) yield ``{"error": "..."}`` instead.

All functions are pure (no Dash/server state) so they unit-test directly.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "fit_exponential",
    "fit_linear",
]


def _clean_xy(x, y) -> tuple[np.ndarray, np.ndarray]:
    """Return finite, float, paired (x, y) arrays (NaN/inf dropped)."""
    xa = np.asarray(x, dtype=float).ravel()
    ya = np.asarray(y, dtype=float).ravel()
    n = min(xa.size, ya.size)
    xa, ya = xa[:n], ya[:n]
    finite = np.isfinite(xa) & np.isfinite(ya)
    return xa[finite], ya[finite]


def _sorted_grid(x: np.ndarray) -> np.ndarray:
    """Unique, sorted x grid used to align fit predictions for the overlay."""
    return np.unique(x)


def _r2(y: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination of ``y_pred`` against ``y``."""
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    if ss_tot == 0.0:
        # No variance in y: a perfect-constant fit explains everything, else nothing.
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot


def _rmse(y: np.ndarray, y_pred: np.ndarray) -> float:
    """Root-mean-square error of ``y_pred`` against ``y``."""
    return float(np.sqrt(np.mean((y - y_pred) ** 2)))


def _slope_unit(x_unit: str | None, y_unit: str | None) -> str | None:
    """Physical unit of a slope (rate) ``y_unit / x_unit``.

    Returns ``"<y_unit>/<x_unit>"`` when both labels are given (e.g.
    ``"um^3/min"`` for a volume-vs-time fit), the bare ``y_unit`` when only y is
    labelled, ``"1/<x_unit>"`` when only x is labelled, and ``None`` when both
    are absent (dimensionless — back-compatible with the original behavior).
    """
    if x_unit and y_unit:
        return f"{y_unit}/{x_unit}"
    if y_unit:
        return y_unit
    if x_unit:
        return f"1/{x_unit}"
    return None


def fit_linear(x, y, *, x_unit: str | None = None, y_unit: str | None = None) -> dict:
    """Fit ``y = slope * x + intercept`` via ordinary least squares.

    Parameters
    ----------
    x, y :
        Sequences (array-like) of the selected points' x and y values.
    x_unit, y_unit :
        Optional physical-unit labels for the X and Y axes (e.g. ``"min"`` and
        ``"um^3"``). When given, the slope is reported in physical units
        (``"<y_unit>/<x_unit>"``, e.g. ``"um^3/min"``) via ``coeff_units`` and
        the equation. Both default to ``None`` (dimensionless — the original,
        back-compatible behavior).

    Returns
    -------
    dict
        On success::

            {
                "model": "linear",
                "coeffs": {"slope": float, "intercept": float},
                "coeff_units": {"slope": str | None, "intercept": str | None},
                "equation": "y = <slope> * x + <intercept>",
                "r2": float,        # on the original y scale
                "rmse": float,
                "n": int,           # number of finite points fitted
                "x_fit": list[float],   # sorted unique x grid
                "y_fit": list[float],   # predictions aligned to x_fit
            }

        On degenerate input (fewer than two finite points, or all-equal x)::

            {"model": "linear", "error": "<reason>"}
    """
    xa, ya = _clean_xy(x, y)
    n = int(xa.size)
    if n < 2:
        return {"model": "linear", "error": "Need at least 2 points to fit a line."}
    if float(np.ptp(xa)) == 0.0:
        return {
            "model": "linear",
            "error": "All x values are equal; slope is undefined.",
        }

    slope, intercept = np.polyfit(xa, ya, 1)
    slope = float(slope)
    intercept = float(intercept)

    grid = _sorted_grid(xa)
    y_fit = slope * grid + intercept
    y_pred = slope * xa + intercept

    # Slope is a rate (y per x); the intercept carries the y unit.
    slope_unit = _slope_unit(x_unit, y_unit)
    equation = f"y = {slope:.4g} * x + {intercept:.4g}"
    if slope_unit:
        equation += f"  [slope: {slope_unit}]"

    return {
        "model": "linear",
        "coeffs": {"slope": slope, "intercept": intercept},
        "coeff_units": {"slope": slope_unit, "intercept": y_unit},
        "equation": equation,
        "r2": _r2(ya, y_pred),
        "rmse": _rmse(ya, y_pred),
        "n": n,
        "x_fit": grid.tolist(),
        "y_fit": y_fit.tolist(),
    }


def fit_exponential(x, y, *, x_unit: str | None = None, y_unit: str | None = None) -> dict:
    """Fit ``y = a * exp(b * x)`` via a log-linear least squares on positive y.

    The fit linearizes ``log(y) = log(a) + b * x`` and recovers ``a`` and
    ``b`` from an OLS line, but ``r2`` and ``rmse`` are reported on the
    *original* (non-log) y scale so they're comparable to :func:`fit_linear`.

    Parameters
    ----------
    x, y :
        Sequences (array-like) of the selected points' x and y values.
    x_unit, y_unit :
        Optional physical-unit labels. The amplitude ``a`` carries the Y unit;
        the growth rate ``b`` is reported as ``"1/<x_unit>"`` (e.g. ``"1/min"``)
        via ``coeff_units`` and the equation. Both default to ``None``
        (dimensionless — back-compatible).

    Returns
    -------
    dict
        On success::

            {
                "model": "exponential",
                "coeffs": {"a": float, "b": float},
                "coeff_units": {"a": str | None, "b": str | None},
                "equation": "y = <a> * exp(<b> * x)",
                "r2": float,        # on the original y scale
                "rmse": float,
                "n": int,           # number of finite, positive points fitted
                "x_fit": list[float],
                "y_fit": list[float],
            }

        On degenerate input (fewer than two finite positive points, or
        all-equal x)::

            {"model": "exponential", "error": "<reason>"}
    """
    xa, ya = _clean_xy(x, y)
    positive = ya > 0
    xa, ya = xa[positive], ya[positive]
    n = int(xa.size)
    if n < 2:
        return {
            "model": "exponential",
            "error": "Need at least 2 points with positive y to fit an exponential.",
        }
    if float(np.ptp(xa)) == 0.0:
        return {
            "model": "exponential",
            "error": "All x values are equal; growth rate is undefined.",
        }

    b, log_a = np.polyfit(xa, np.log(ya), 1)
    b = float(b)
    a = float(np.exp(log_a))

    grid = _sorted_grid(xa)
    y_fit = a * np.exp(b * grid)
    y_pred = a * np.exp(b * xa)

    # Amplitude a carries the Y unit; growth rate b is a reciprocal-x rate.
    b_unit = f"1/{x_unit}" if x_unit else None
    equation = f"y = {a:.4g} * exp({b:.4g} * x)"
    if b_unit:
        equation += f"  [rate: {b_unit}]"

    return {
        "model": "exponential",
        "coeffs": {"a": a, "b": b},
        "coeff_units": {"a": y_unit, "b": b_unit},
        "equation": equation,
        "r2": _r2(ya, y_pred),
        "rmse": _rmse(ya, y_pred),
        "n": n,
        "x_fit": grid.tolist(),
        "y_fit": y_fit.tolist(),
    }
