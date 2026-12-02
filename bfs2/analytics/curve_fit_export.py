"""
Curve-fit results as files people keep: a results table, CSVs, a Prism XY table and a zip bundle.

Pure functions over :class:`~bfs2.analytics.curve_fits.CurveFit` lists, from
:func:`~bfs2.analytics.curve_fits.fit_groups` / :func:`~bfs2.analytics.curve_fits.fit_models` or a
:class:`~bfs2.types.results.DoseResponseResult`. Nothing here touches Dash or the store, so the
viewer, the assistant and a headless caller export the same files:

- :func:`results_table` / :func:`results_csv`: one row per group x model with every parameter and
  its confidence interval, EC50/IC50 with CI, pEC50, Hill slope, R2, AICc, Akaike weight, the
  F-test against no effect, one boolean column per headline flag and plain-language flag notes;
- :func:`points_table`: the points each group was fitted on, with the selected model's fitted
  value and residual and the ``excluded`` mark (the per-well data of a dose-response run);
- :func:`prism_xy_table` / :func:`prism_xy_csv`: a GraphPad Prism XY table, x values as rows and
  one block of replicate Y columns per group;
- :func:`curves_table`: the fitted curve of every converged model with its confidence band;
- :func:`figures_html`: plotly figures in one self-contained HTML page (plotly.js inline once);
- :func:`build_fit_export` / :func:`dose_response_export`: all of the above plus ``settings.json``
  and a ``README.txt`` with methods, results and provenance, as a :class:`FitExport` that gives
  zip bytes (``dcc.send_bytes``) or writes the same files into a folder.

Usage::

    from bfs2.analytics.curve_fit_export import dose_response_export
    from bfs2.analytics.figure_export import default_export_dir

    export = dose_response_export(result, request, figures={"Dose-response": fig})
    export.write(default_export_dir(project_root) / export.name)
    zip_payload = export.zip_bytes()  # saved as f"{export.name}.zip"

Every text file is UTF-8 with LF line endings. plotly is imported only by :func:`figures_html`.
"""

from __future__ import annotations

import csv
import html
import importlib.metadata
import io
import json
import logging
import math
import platform
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime
from pathlib import Path, PurePath
from typing import Any, Literal

import numpy as np
import pandas as pd

from bfs2 import __version__
from bfs2.analytics.curve_fits import MODELS, CurveFit, explain_flags, fits_to_frame
from bfs2.types.results import DoseResponseResult
from bfs2.utils.context import context_scope
from bfs2.utils.path_utils import win_safe_path

__all__ = [
    "FLAG_COLUMNS",
    "RESULT_LEAD_COLUMNS",
    "FitExport",
    "build_fit_export",
    "curves_table",
    "dose_response_export",
    "export_provenance",
    "figures_html",
    "points_table",
    "prism_xy_csv",
    "prism_xy_table",
    "results_csv",
    "results_table",
    "settings_from_request",
]

logger = logging.getLogger(__name__)

README_FILE = "README.txt"
RESULTS_FILE = "fits.csv"
WELLS_FILE = "wells.csv"
POINTS_FILE = "points.csv"
PRISM_FILE = "prism_xy.csv"
CURVES_FILE = "curves.csv"
SETTINGS_FILE = "settings.json"
FIGURES_FILE = "figures.html"
EXPORT_PREFIX = "curve_fits"

#: Flag codes that also get a boolean column of their own in :func:`results_table`.
FLAG_COLUMNS: tuple[str, ...] = (
    "no_dose_effect",
    "ec50_extrapolated",
    "ec50_ambiguous",
    "plateau_not_reached",
    "confounded_with_batch",
)

#: Leading columns of :func:`results_table`, in order; the ones no fit carries are left out, and every
#: other parameter (``<p>``, ``<p>_se``, ``<p>_ci_low``, ``<p>_ci_high``) and derived value follows.
RESULT_LEAD_COLUMNS: tuple[str, ...] = (
    "group",
    "model",
    "label",
    "best",
    "ok",
    "n",
    "n_distinct_x",
    "n_excluded",
    "ec50_kind",
    "ec50",
    "ec50_ci_low",
    "ec50_ci_high",
    "pec50",
    "pec50_ci_low",
    "pec50_ci_high",
    "dose_unit",
    "hill",
    "hill_ci_low",
    "hill_ci_high",
    "bottom",
    "bottom_ci_low",
    "bottom_ci_high",
    "top",
    "top_ci_low",
    "top_ci_high",
    "r2",
    "adj_r2",
    "rmse",
    "aicc",
    "delta_aicc",
    "akaike_weight",
    "bic",
    "p_vs_constant",
    "runs_p",
    *FLAG_COLUMNS,
    "flags",
    "flag_notes",
    "message",
    "confidence",
)

_MISSING_GROUP = "(missing)"  # fit_groups' label for a missing group value
_X_KEY_DIGITS = 12  # x values equal to 12 significant digits share a Prism row ("10 uM" vs "10000 nM")
_PROVENANCE_PACKAGES = ("numpy", "scipy", "pandas", "plotly")
_FIGURE_HEIGHT = "480px"  # figures without a layout height of their own

_NORMALIZATION_TEXT = {
    "percent_of_vehicle": "100 x value / median of the vehicle wells",
    "percent_inhibition": (
        "100 x (vehicle median - value) / (vehicle median - positive-control median), so vehicle wells sit at "
        "0% and positive controls at 100%"
    ),
    "robust_z_vehicle": "(value - vehicle median) / (1.4826 x MAD of the vehicle wells)",
}
_WEIGHTING_TEXT = {
    "inverse_variance": "inverse-variance weights (1/variance of each point)",
    "relative": "relative weights (1/fitted value squared)",
    "binomial": "binomial weights (n/(p(1-p)) from the object count of each point)",
}


# --------------------------------------------------------------------------
# Results table
# --------------------------------------------------------------------------


def _has_flag(fit: CurveFit, code: str) -> bool:
    return any(flag.partition(":")[0] == code for flag in fit.flags)


def _hill(fit: CurveFit) -> float:
    """The Hill slope: a parameter of hill4/hill5, the fixed sign of hill3 (``derived``), else NaN."""
    return float(fit.params.get("hill", fit.derived.get("hill", math.nan)))


def _ec50_kind(fit: CurveFit) -> str:
    """``IC50`` when the fitted response falls with dose, ``EC50`` when it rises.

    The direction is the sign of ``hill * (top - bottom)``: a fit that could not be put in the
    bottom <= top orientation (a fixed Hill slope or plateau, or 5PL) falls with a positive slope.
    Empty for models without an EC50 and for fits whose EC50 is not reported (``no_dose_effect``).
    """
    spec = MODELS.get(fit.model)
    ec50 = fit.derived.get("ec50", math.nan)
    if spec is None or not spec.zero_dose_asymptote or not math.isfinite(ec50):
        return ""
    span = fit.params.get("top", math.nan) - fit.params.get("bottom", math.nan)
    return "IC50" if _hill(fit) * span < 0 else "EC50"


def results_table(fits: Sequence[CurveFit], *, dose_unit: str | None = None) -> pd.DataFrame:
    """One row per fit (group x model) for people: headline columns first, then every parameter.

    Builds on :func:`~bfs2.analytics.curve_fits.fits_to_frame` and adds ``n_excluded`` (points of the
    group the fit did not use), ``confidence`` (the CI level), ``dose_unit`` (when given, the unit of
    EC values), ``ec50_kind`` (``IC50`` for a falling response, ``EC50`` for a rising one), one boolean
    column per code in :data:`FLAG_COLUMNS` and ``flag_notes`` (the ``explain_flags`` sentences joined
    with `` | ``). hill3 rows carry their fixed slope in ``hill`` with a zero-width interval. Columns
    are ordered by :data:`RESULT_LEAD_COLUMNS`; rows keep the order of ``fits``.
    """
    frame = fits_to_frame(fits)
    frame["n_excluded"] = [len(f.excluded) for f in fits]
    frame["confidence"] = [f.confidence for f in fits]
    if dose_unit is not None:
        frame["dose_unit"] = dose_unit
    for i, fit in enumerate(fits):
        if "hill" in fit.params or "hill" not in fit.derived:
            continue
        slope = fit.derived["hill"]  # hill3: the slope is fixed at +/-1
        for column, value in (("hill_se", 0.0), ("hill_ci_low", slope), ("hill_ci_high", slope)):
            if column not in frame.columns:
                frame[column] = np.nan
            frame.loc[i, column] = value
    if "ec50" in frame.columns:
        frame["ec50_kind"] = [_ec50_kind(f) for f in fits]
    for code in FLAG_COLUMNS:
        frame[code] = [_has_flag(f, code) for f in fits]
    frame["flag_notes"] = [" | ".join(explain_flags(f)) for f in fits]
    lead = [c for c in RESULT_LEAD_COLUMNS if c in frame.columns]
    return frame[lead + [c for c in frame.columns if c not in lead]]


def _csv_text(frame: pd.DataFrame) -> str:
    return frame.to_csv(index=False, lineterminator="\n")


def results_csv(fits: Sequence[CurveFit], *, dose_unit: str | None = None) -> str:
    """:func:`results_table` as CSV text (LF line endings, empty cells for missing values)."""
    return _csv_text(results_table(fits, dose_unit=dose_unit))


# --------------------------------------------------------------------------
# Fitted points
# --------------------------------------------------------------------------


def _shown_fit(fits: Sequence[CurveFit]) -> CurveFit | None:
    """The fit a group is reported with: the selected (best) one, else the first that converged."""
    return next((f for f in fits if f.best), next((f for f in fits if f.ok), None))


def _by_group(fits: Sequence[CurveFit]) -> dict[str | None, list[CurveFit]]:
    groups: dict[str | None, list[CurveFit]] = {}
    for fit in fits:
        groups.setdefault(fit.group, []).append(fit)
    return groups


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _flags_of(series: pd.Series) -> np.ndarray:
    """A boolean column as a bool array, missing values False."""
    return np.array([not _is_missing(v) and bool(v) for v in series.to_numpy(dtype=object)], dtype=bool)


def _group_labels(frame: pd.DataFrame, group: str | None) -> np.ndarray | None:
    """Each row's group as ``fit_groups`` labels it (text; ``(missing)`` for a missing value)."""
    if group is None or group not in frame.columns:
        return None
    values = frame[group].to_numpy(dtype=object)
    return np.array([_MISSING_GROUP if _is_missing(v) else str(v) for v in values], dtype=object)


def _numeric(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame.columns:
        raise ValueError(
            f"Column {column!r} not found in the fitted points. Available columns: {', '.join(map(str, frame.columns))}."
        )
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _points_from_fits(fits: Sequence[CurveFit], x: str, y: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for group, group_fits in _by_group(fits).items():
        shown = _shown_fit(group_fits)
        if shown is None:
            logger.info("Curve-fit export: no model converged for group %s, so it has no fitted points", group)
            continue
        for xv, yv, rv in zip(shown.x_used, shown.y_used, shown.residuals, strict=True):
            rows.append({"group": group, "fit_model": shown.model, x: xv, y: yv, "fitted": yv - rv, "residual": rv})
    return pd.DataFrame(rows, columns=["group", "fit_model", x, y, "fitted", "residual"])


def points_table(
    fits: Sequence[CurveFit],
    wells: pd.DataFrame | None = None,
    *,
    x: str = "dose",
    y: str = "response",
    group: str | None = "fit_group",
) -> pd.DataFrame:
    """The fitted points with the selected model's ``fitted`` value and ``residual``.

    ``wells`` is the frame the fits were fitted on: ``DoseResponseResult.wells``, or the frame given
    to ``fit_groups(frame, x, y, group, ...)``, whose ``CurveFit.excluded`` positions are row positions
    of that frame. The result is that frame (fresh index) plus ``excluded`` (True: not used by the
    group's selected model), ``fit_model``, ``fitted`` and ``residual``. A group whose points no longer
    match its fit (the frame was reordered or filtered) keeps its rows without fitted values, and
    the reason is logged. Without ``wells`` the table is built from the fits themselves: ``group``,
    ``fit_model``, ``x``, ``y``, ``fitted`` and ``residual`` for each fitted point.

    Raises ``ValueError`` when a column is missing, or the fits are grouped and ``group`` is not a
    column of ``wells``.
    """
    if wells is None:
        return _points_from_fits(fits, x, y)
    out = wells.reset_index(drop=True).copy()
    n = len(out)
    xs, ys = _numeric(out, x), _numeric(out, y)
    labels = _group_labels(out, group)
    if labels is None and any(f.group is not None for f in fits):
        raise ValueError(
            f"The fits are grouped, but group column {group!r} is not in the fitted points. Pass the group "
            f"column the fits were made with; available columns: {', '.join(map(str, out.columns))}."
        )
    excluded = _flags_of(out["excluded"]) if "excluded" in out.columns else np.zeros(n, dtype=bool)
    fit_model = np.full(n, None, dtype=object)
    fitted = np.full(n, np.nan)
    residual = np.full(n, np.nan)
    for label, group_fits in _by_group(fits).items():
        rows = np.arange(n) if label is None or labels is None else np.flatnonzero(labels == label)
        shown = _shown_fit(group_fits)
        if shown is None:
            logger.info("Curve-fit export: no model converged for group %s, so its points carry no fitted value", label)
            continue
        dropped = np.intersect1d(rows, np.asarray(shown.excluded, dtype=int))
        used = np.setdiff1d(rows, dropped)
        x_used = np.asarray(shown.x_used, dtype=float)
        y_used = np.asarray(shown.y_used, dtype=float)
        matches = (
            used.size == x_used.size == len(shown.residuals)
            and np.allclose(xs[used], x_used, rtol=1e-9, atol=0.0)
            and np.allclose(ys[used], y_used, rtol=1e-9, atol=0.0)
        )
        if not matches:
            logger.warning(
                "Curve-fit export: the %d point(s) of group %s are not the %d the %s fit used (was the frame "
                "reordered or filtered after fitting?); its rows are exported without fitted values",
                used.size,
                label,
                x_used.size,
                shown.model,
            )
            continue
        excluded[rows] = False
        excluded[dropped] = True
        fit_model[rows] = shown.model
        resid = np.asarray(shown.residuals, dtype=float)
        fitted[used] = y_used - resid
        residual[used] = resid
    out["excluded"] = excluded
    out["fit_model"] = fit_model
    out["fitted"] = fitted
    out["residual"] = residual
    return out


# --------------------------------------------------------------------------
# GraphPad Prism XY table
# --------------------------------------------------------------------------


def prism_xy_table(
    points: pd.DataFrame,
    *,
    x: str = "dose",
    y: str = "response",
    group: str | None = "fit_group",
    x_label: str | None = None,
    y_label: str | None = None,
    include_excluded: bool = False,
) -> pd.DataFrame:
    """A Prism XY table: one row per x value, one block of replicate Y columns per group.

    Columns are a two-level index ``(data set, subcolumn)``: ``(x_label or x, "X")`` first, then
    ``(<group>, "Y1")``, ``(<group>, "Y2")``... Groups are in sorted order; every group's block is as
    wide as the most replicated x value of any group (a Prism table has one subcolumn count) and
    shorter replicate lists are padded with NaN (blank in Prism). Without a group column (or when
    every group value is missing) there is one data set, titled ``y_label or y``. Rows marked
    ``excluded`` are left out unless ``include_excluded``, and rows whose x or y is not a finite
    number are always left out.
    """
    frame = points
    if not include_excluded and "excluded" in frame.columns:
        frame = frame[~_flags_of(frame["excluded"])]
    xs, ys = _numeric(frame, x), _numeric(frame, y)
    keep = np.isfinite(xs) & np.isfinite(ys)
    labels = _group_labels(frame, group)
    if labels is not None and group is not None and not frame[group].isna().all():
        names = labels[keep]
    else:
        names = np.full(int(keep.sum()), y_label or y, dtype=object)
    xs, ys = xs[keep], ys[keep]
    x_keys = np.array([float(f"{v:.{_X_KEY_DIGITS}g}") for v in xs], dtype=float)
    levels = np.unique(x_keys)
    row_of = {float(v): i for i, v in enumerate(levels)}
    data: dict[tuple[str, str], np.ndarray] = {(x_label or x, "X"): levels}
    blocks: dict[str, list[list[float]]] = {}
    for name in sorted(set(names.tolist())):
        replicates: list[list[float]] = [[] for _ in levels]
        for xv, yv in zip(x_keys[names == name], ys[names == name], strict=True):
            replicates[row_of[float(xv)]].append(float(yv))
        blocks[str(name)] = replicates
    # Prism gives every data set the same number of subcolumns, so a narrower block is padded to it.
    width = max((len(r) for replicates in blocks.values() for r in replicates), default=0)
    for name, replicates in blocks.items():
        for k in range(width):
            data[(name, f"Y{k + 1}")] = np.array([r[k] if k < len(r) else np.nan for r in replicates])
    table = pd.DataFrame(data)
    table.columns = pd.MultiIndex.from_tuples(list(data), names=["data_set", "subcolumn"])
    return table


def _cell(value: float) -> str:
    return repr(float(value)) if math.isfinite(value) else ""


def _prism_text(table: pd.DataFrame) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([str(title) for title, _ in table.columns])
    for row in table.to_numpy(dtype=float):
        writer.writerow([_cell(v) for v in row])
    return buf.getvalue()


def prism_xy_csv(points: pd.DataFrame, **kwargs: Any) -> str:
    """:func:`prism_xy_table` as CSV text for Prism.

    The single header row holds the X title, then each group's title over every one of its replicate
    columns; cells are full-precision numbers, blank where a replicate is missing. Paste or import it
    into an XY table set to "Enter and plot N replicate values in side-by-side subcolumns".
    """
    return _prism_text(prism_xy_table(points, **kwargs))


# --------------------------------------------------------------------------
# Fitted curves
# --------------------------------------------------------------------------


def curves_table(fits: Sequence[CurveFit], *, x: str = "x") -> pd.DataFrame:
    """The drawn curve of every converged fit, one row per curve point.

    Columns: ``group``, ``model``, ``best``, ``x`` (named ``x``), ``fitted``, ``band_low`` and
    ``band_high`` (the confidence band, blank where the fit has none). These are the lines the
    viewer draws, so a figure can be redrawn in another tool without refitting. Fits that did not
    converge, or carry no curve, are left out.
    """
    rows: list[dict[str, Any]] = []
    for fit in fits:
        if not fit.ok or not fit.x_curve:
            continue
        n = len(fit.x_curve)
        lows = fit.band_low if len(fit.band_low) == n else [math.nan] * n
        highs = fit.band_high if len(fit.band_high) == n else [math.nan] * n
        for xv, yv, lo, hi in zip(fit.x_curve, fit.y_curve, lows, highs, strict=True):
            rows.append(
                {
                    "group": fit.group,
                    "model": fit.model,
                    "best": fit.best,
                    x: xv,
                    "fitted": yv,
                    "band_low": lo,
                    "band_high": hi,
                }
            )
    return pd.DataFrame(rows, columns=["group", "model", "best", x, "fitted", "band_low", "band_high"])


# --------------------------------------------------------------------------
# Figures, settings and provenance
# --------------------------------------------------------------------------


def figures_html(
    figures: Mapping[str, Any], *, title: str = "Curve fits", plotlyjs: Literal["inline", "cdn"] = "inline"
) -> str:
    """One standalone HTML page holding every figure, each under its name as a heading.

    ``figures`` maps a heading to a plotly Figure or a figure dict (as Dash hands them around).
    ``plotlyjs="inline"`` (default) embeds plotly.js once (~4.8 MB), so the page works offline and
    from any folder; ``"cdn"`` loads it from cdn.plot.ly instead. Div ids are fixed, so the same
    figures give the same page.
    """
    if plotlyjs not in ("inline", "cdn"):
        raise ValueError(f"Unsupported plotlyjs mode {plotlyjs!r}. Use 'inline' (offline-safe) or 'cdn'.")
    if not figures:
        raise ValueError("figures is empty; pass at least one figure, e.g. {'Dose-response': fig}.")
    import plotly.graph_objects as go

    sections: list[str] = []
    for i, (name, figure) in enumerate(figures.items()):
        fig = figure if isinstance(figure, go.Figure) else go.Figure(figure)
        include: bool | str = False
        if i == 0:
            include = True if plotlyjs == "inline" else "cdn"
        # A fixed default height: "100%" of a section with no height of its own collapses the plot.
        body = fig.to_html(
            full_html=False, include_plotlyjs=include, div_id=f"figure-{i + 1}", default_height=_FIGURE_HEIGHT
        )
        sections.append(f"<section>\n<h2>{html.escape(str(name))}</h2>\n{body}\n</section>")
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{html.escape(title)}</title>\n"
        "<style>body{font-family:system-ui,sans-serif;margin:24px;}h2{font-size:1.1em;margin:24px 0 8px;}</style>\n"
        f"</head>\n<body>\n<h1>{html.escape(title)}</h1>\n" + "\n".join(sections) + "\n</body>\n</html>\n"
    )


def _jsonable(value: Any) -> Any:
    """Strict-JSON form: NaN/inf -> None, paths and datetimes -> text, sets sorted, dataclasses -> dicts."""
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, set | frozenset):
        return [_jsonable(v) for v in sorted(value, key=str)]
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        number = float(value)
        return number if math.isfinite(number) else None
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _jsonable(getattr(value, f.name)) for f in fields(value)}
    return str(value)


def settings_from_request(request: Any) -> dict[str, Any]:
    """Every field of a request dataclass (e.g. ``DoseResponseRequest``) as a strict-JSON dict."""
    if not is_dataclass(request) or isinstance(request, type):
        raise TypeError(
            f"settings_from_request needs a request dataclass instance such as DoseResponseRequest; "
            f"got {type(request).__name__}."
        )
    settings = _jsonable(request)
    assert isinstance(settings, dict)
    return settings


def _created(created: datetime | None) -> datetime:
    return created if created is not None else datetime.now().astimezone()


def _dist_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def export_provenance(created: datetime | None = None) -> dict[str, Any]:
    """When and with what an export was made: time, BFS2, Python and the numeric packages' versions."""
    return {
        "created": _created(created).isoformat(timespec="seconds"),
        "bfs2": __version__,
        "python": platform.python_version(),
        "system": platform.system(),
        "packages": {name: _dist_version(name) for name in _PROVENANCE_PACKAGES},
    }


# --------------------------------------------------------------------------
# README
# --------------------------------------------------------------------------


def _num(value: float) -> str:
    return f"{value:.4g}" if math.isfinite(value) else "n/a"


def _interval(fit: CurveFit, name: str) -> str:
    lo, hi = fit.ci_low.get(name, math.nan), fit.ci_high.get(name, math.nan)
    return f"{name} {_num(fit.params[name])} [{_num(lo)}, {_num(hi)}]"


def _fit_summary(group: str | None, group_fits: Sequence[CurveFit], dose_unit: str | None) -> list[str]:
    name = group if group is not None else "All points"
    shown = _shown_fit(group_fits)
    if shown is None:
        reasons = "; ".join(dict.fromkeys(f.message for f in group_fits if f.message)) or "no model ran"
        return [f"- {name}: no model converged ({reasons})."]
    status = "selected" if shown.best else "not ranked against other models"
    parts = [f"{shown.model} = {shown.label}, {status}"]
    unit = f" {dose_unit}" if dose_unit else ""
    spec = MODELS.get(shown.model)
    if spec is not None and spec.zero_dose_asymptote:
        ec50 = shown.derived.get("ec50", math.nan)
        if math.isfinite(ec50):
            kind = _ec50_kind(shown)
            direction = "the response falls with dose" if kind == "IC50" else "the response rises with dose"
            parts.append(
                f"{kind} {_num(ec50)}{unit}, {shown.confidence:.0%} CI {_num(shown.derived.get('ec50_ci_low', math.nan))}"
                f" to {_num(shown.derived.get('ec50_ci_high', math.nan))}{unit} ({direction})"
            )
        else:
            parts.append("no EC50 reported")
    estimates = [_interval(shown, p) for p in shown.params]
    if "hill" not in shown.params and "hill" in shown.derived:
        estimates.append(f"hill {_num(shown.derived['hill'])} (fixed)")
    if estimates:
        parts.append(", ".join(estimates))
    parts.append(f"R2 {_num(shown.r2)}, n = {shown.n} points at {shown.n_distinct_x} x values")
    lines = [f"- {name}: " + "; ".join(parts) + "."]
    if shown.flags:
        lines.append(f"    Flags: {', '.join(shown.flags)}")
        lines.extend(f"    * {sentence}" for sentence in explain_flags(shown))
    return lines


def _methods(fits: Sequence[CurveFit], settings: Mapping[str, Any]) -> list[str]:
    confidence = fits[0].confidence if fits else float(settings.get("confidence", 0.95))
    alpha = 1.0 - confidence
    paragraphs: list[str] = []
    readout = settings.get("readout")
    if readout:
        what = {"count": "object count", "fraction_positive": "fraction of positive objects"}.get(
            readout, f"{readout} of {settings.get('feature') or 'the objects'}"
        )
        level = settings.get("aggregation_level", "well")
        summary = " and the site values summarised per well" if level == "well" else ""
        paragraphs.append(
            f"Readout: the {what} was computed per site (scene){summary}, so each fitted point is one {level}; "
            "fitting individual objects would be pseudoreplication."
        )
    normalization = settings.get("normalization")
    if normalization in _NORMALIZATION_TEXT:
        per_plate = (
            " Each plate was normalised against its own controls." if settings.get("normalize_per_plate") else ""
        )
        paragraphs.append(f"Normalisation ({normalization}): {_NORMALIZATION_TEXT[normalization]}.{per_plate}")

    models = [m for m in dict.fromkeys(f.model for f in fits) if m in MODELS]
    lines = [f"  - {m} = {MODELS[m].label}: {MODELS[m].equation}" for m in models]
    paragraphs.append("Models:\n" + "\n".join(lines) if lines else "Models: none.")
    has_hill = any(MODELS[m].zero_dose_asymptote for m in models)

    fitting = (
        "Fitting: each model was fitted to each group by nonlinear least squares (scipy.optimize.least_squares, "
        "trust-region reflective method within parameter bounds) from data-driven starting values, with several "
        "starts for the sigmoids."
    )
    weighting = settings.get("weighting")
    if weighting in _WEIGHTING_TEXT:
        fitting += f" Points were given {_WEIGHTING_TEXT[weighting]}."
    if settings.get("robust"):
        fitting += " The fit was then refined with a soft-L1 loss scaled by the residuals' robust spread (robust)."
    if settings.get("exclude_outliers"):
        fitting += (
            " Points with |robust z| > 3 after a robust fit were excluded and the model refitted "
            "(flag outliers_excluded)."
        )
    fixed = settings.get("fixed")
    if fixed:
        fitting += f" Fixed parameters: {', '.join(f'{k} = {v}' for k, v in dict(fixed).items())}."
    if has_hill:
        if settings.get("include_zero_dose", True):
            fitting += " The Hill models evaluate dose 0 as the zero-dose plateau, so vehicle wells anchor it."
        else:
            fitting += " Dose-0 (vehicle) points were left out of the Hill fits (flag zero_dose_excluded)."
        fitting += (
            " Hill fits are reported with bottom <= top: a negative Hill slope means the response falls with "
            "dose, and its half-maximal dose is labelled IC50 in ec50_kind (EC50 otherwise)."
        )
    paragraphs.append(fitting)

    if settings.get("ci_method") == "bootstrap":
        uncertainty = (
            f"Uncertainty: {confidence:.0%} confidence intervals are bootstrap percentile intervals over "
            f"{settings.get('n_bootstrap', 200)} resamples (points resampled within each x value when every x is "
            "replicated, residuals otherwise); a fit where fewer than 80% of resamples converged keeps its Wald "
            "intervals (flag bootstrap_unstable)."
        )
    else:
        uncertainty = (
            f"Uncertainty: {confidence:.0%} confidence intervals are Wald intervals, estimate +/- "
            f"t(1 - {alpha:.2g}/2, n - k) x SE, with SE from the covariance at the optimum."
        )
    if has_hill:
        uncertainty += (
            " The EC50 interval is computed for log10(EC50) and back-transformed, so it is asymmetric;"
            " pEC50 = -log10(EC50 in mol/L) when the dose unit is molar."
        )
    paragraphs.append(uncertainty)

    criterion = {"aicc": "AICc", "bic": "BIC"}.get(str(settings.get("criterion", "aicc")), "AICc")
    weights_term, weights_text = "", ""
    if settings.get("weighting") in ("relative", "binomial"):
        weights_term = " - sum(ln w)"
        weights_text = " The weights w come from each model's own fit, so their likelihood term -sum(ln w) is included."
    paragraphs.append(
        f"Model selection: AICc = n ln(RSS/n){weights_term} + 2K + 2K(K+1)/(n - K - 1), with K the number of fitted "
        f"parameters plus one for the residual variance.{weights_text} Only eligible fits were ranked: converged, "
        "with at least k + 3 points and k + 1 distinct x values, and fitted on the same points as the other ranked "
        f"models. The model with the lowest {criterion} was selected (best); when another ranked model was within 2 "
        "units, the one with fewer parameters was selected (flag indistinguishable). delta_aicc and akaike_weight "
        "compare the ranked models."
    )
    paragraphs.append(
        "Effect and shape tests: each model was compared with a constant (no effect) by an extra-sum-of-squares "
        f"F-test (p_vs_constant); when p > {alpha:.2g} the fit is flagged no_dose_effect and its EC values are left "
        f"blank. A runs test on the residual signs per x value flags nonrandom_residuals when p < {alpha:.2g}."
    )
    return paragraphs


def _readme(
    *,
    title: str,
    fits: Sequence[CurveFit],
    files: Mapping[str, str],
    settings: Mapping[str, Any],
    provenance: Mapping[str, Any],
    dose_unit: str | None,
    notes: Sequence[str],
) -> str:
    def heading(text: str, rule: str = "-") -> list[str]:
        return [text, rule * len(text)]

    groups = _by_group(fits)
    n_points = sum(f.n for g in groups.values() if (f := _shown_fit(g)) is not None)
    lines = heading(title, "=")
    lines += [
        "",
        f"Exported {provenance['created']} by BFS2 {provenance['bfs2']}: {len(groups)} group(s), {len(fits)} fit(s) "
        f"({sum(f.ok for f in fits)} converged), {n_points} fitted points in the selected fits.",
        "",
    ]
    lines += heading("Files")
    width = max(len(name) for name in files)
    lines += [f"{name.ljust(width)}  {text}" for name, text in files.items()]
    lines += ["", *heading("Results (selected model per group)")]
    for group, group_fits in groups.items():
        lines += _fit_summary(group, group_fits, dose_unit)
    if not groups:
        lines.append("No fits.")
    lines += ["", *heading("Methods")]
    for paragraph in _methods(fits, settings):
        lines += [paragraph, ""]
    if settings:
        lines += heading("Settings")
        lines += [f"{key}: {json.dumps(value, ensure_ascii=False)}" for key, value in settings.items()]
        lines.append("")
    if notes:
        lines += heading("Notes")
        lines += [f"- {note}" for note in notes]
        lines.append("")
    lines += heading("Provenance")
    packages = "; ".join(f"{name} {version}" for name, version in provenance["packages"].items())
    lines.append(
        f"BFS2 {provenance['bfs2']}; Python {provenance['python']} on {provenance['system']}; {packages}. "
        f"Settings and versions are also in {SETTINGS_FILE}."
    )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Bundle
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FitExport:
    """The files of one curve-fit export, in archive order (name -> bytes).

    ``name`` (``curve_fits_<YYYYmmdd_HHMMSS>``) suits both the zip download (``f"{name}.zip"``) and
    the folder :meth:`write` fills, so the two always match.
    """

    name: str
    created: datetime
    files: dict[str, bytes]

    def zip_bytes(self) -> bytes:
        """A deflated zip of :attr:`files`; the same export always gives the same bytes."""
        stamp = self.created.timetuple()[:6]
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, data in self.files.items():
                info = zipfile.ZipInfo(name, date_time=stamp)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                archive.writestr(info, data)
        return buf.getvalue()

    def write(self, out_dir: str | Path) -> dict[str, Path]:
        """Write every file into ``out_dir`` (created with its parents); returns name -> path."""
        out = Path(out_dir)
        Path(win_safe_path(out)).mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}
        for name, data in self.files.items():
            path = out / name
            Path(win_safe_path(path)).write_bytes(data)
            paths[name] = path
        logger.info("Curve-fit export: wrote %d file(s) to %s", len(paths), out)
        return paths


def build_fit_export(
    fits: Sequence[CurveFit],
    *,
    wells: pd.DataFrame | None = None,
    x: str = "dose",
    y: str = "response",
    group: str | None = "fit_group",
    x_label: str | None = None,
    y_label: str | None = None,
    settings: Mapping[str, Any] | None = None,
    figures: Mapping[str, Any] | None = None,
    dose_unit: str | None = None,
    title: str = "Curve fits",
    notes: Sequence[str] = (),
    created: datetime | None = None,
) -> FitExport:
    """Every export file for a set of fits, built in memory.

    Files: ``README.txt`` (results summary, methods, settings, notes, provenance), ``fits.csv``
    (:func:`results_table`), ``wells.csv`` (:func:`points_table` of ``wells``) or, without ``wells``,
    ``points.csv`` (the fitted points from the fits), ``prism_xy.csv`` (:func:`prism_xy_table` of the
    same points), ``curves.csv`` (:func:`curves_table`, when a fit converged), ``settings.json``
    (``settings``, export details and :func:`export_provenance`) and,
    when ``figures`` are given, ``figures.html`` (:func:`figures_html`). ``x``/``y``/``group`` name
    the columns of ``wells`` the fits were made from (the dose-response defaults); ``settings`` uses
    ``DoseResponseRequest`` field names where it can, which the README's methods read. ``created``
    fixes the timestamp (default now).
    """
    settings = _jsonable(dict(settings or {}))
    assert isinstance(settings, dict)
    stamp = _created(created)
    provenance = export_provenance(stamp)
    name = f"{EXPORT_PREFIX}_{stamp:%Y%m%d_%H%M%S}"
    confidence = fits[0].confidence if fits else 0.95

    if wells is None:
        points_file, points = POINTS_FILE, points_table(fits, x=x, y=y)
        prism_group: str | None = "group"
        points_text = "The fitted points of each group's selected model, with fitted values and residuals."
    else:
        points_file, points = WELLS_FILE, points_table(fits, wells, x=x, y=y, group=group)
        prism_group = group
        points_text = (
            "The points that were fitted, one row per well (or site) and group; vehicle wells repeat in every "
            "group they anchor. excluded marks points the selected model did not use; fit_model, fitted and "
            "residual come from that model."
        )
    table = results_table(fits, dose_unit=dose_unit)
    texts: dict[str, str] = {RESULTS_FILE: _csv_text(table), points_file: _csv_text(points)}
    potency = "EC50 with CI and pEC50 (ec50_kind says IC50 or EC50), Hill slope, " if "ec50" in table.columns else ""
    descriptions: dict[str, str] = {
        README_FILE: "This file: results summary, methods, settings and provenance.",
        RESULTS_FILE: (
            f"One row per group x model: every parameter with its SE and {confidence:.0%} confidence interval "
            f"(<p>, <p>_se, <p>_ci_low, <p>_ci_high), {potency}R2, AICc with delta_aicc and akaike_weight, "
            "p_vs_constant, flag columns and plain-language flag_notes. best marks each group's selected model."
        ),
        points_file: points_text,
    }
    prism = prism_xy_table(points, x=x, y=y, group=prism_group, x_label=x_label, y_label=y_label)
    if len(prism.columns) > 1:
        texts[PRISM_FILE] = _prism_text(prism)
        replicates = max(int(sub[1:]) for _, sub in prism.columns[1:])
        descriptions[PRISM_FILE] = (
            f"GraphPad Prism XY table: column A is X ({prism.columns[0][0]}), then one block of Y replicate "
            "columns per group, titled with the group name, one row per x value. In Prism create an XY table "
            f"with 'Enter and plot {replicates} replicate values in side-by-side subcolumns' and import or paste "
            "this file with its first row as titles. Excluded points are left out."
        )
        if (prism.iloc[:, 0] == 0).any():
            descriptions[PRISM_FILE] += (
                " Vehicle wells sit at X = 0: Prism's log(dose) models need X = log(X), which leaves dose 0 "
                "blank, so Prism drops the vehicle wells that BFS2 used as the zero-dose plateau."
            )
    curves = curves_table(fits, x=x)
    if len(curves):
        texts[CURVES_FILE] = _csv_text(curves)
        descriptions[CURVES_FILE] = (
            f"The fitted curve of every converged model (the lines the viewer draws): {x}, the fitted value and "
            f"its {confidence:.0%} confidence band, one row per curve point; best marks each group's selected model."
        )
    descriptions[SETTINGS_FILE] = "The settings, export details and software versions, machine-readable."
    if figures:
        texts[FIGURES_FILE] = figures_html(figures, title=title)
        descriptions[FIGURES_FILE] = (
            f"Interactive figures ({', '.join(map(str, figures))}); open in a web browser, works offline."
        )
    archive_order = (README_FILE, RESULTS_FILE, points_file, PRISM_FILE, CURVES_FILE, SETTINGS_FILE, FIGURES_FILE)
    order = [key for key in archive_order if key in descriptions]
    payload = {
        "export": {"name": name, "title": title, "files": order},
        "provenance": provenance,
        "settings": settings,
        "notes": list(notes),
    }
    texts[SETTINGS_FILE] = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    texts[README_FILE] = _readme(
        title=title,
        fits=fits,
        files={key: descriptions[key] for key in order},
        settings=settings,
        provenance=provenance,
        dose_unit=dose_unit,
        notes=notes,
    )
    return FitExport(name=name, created=stamp, files={key: texts[key].encode("utf-8") for key in order})


def dose_response_export(
    result: DoseResponseResult,
    request: Any = None,
    *,
    figures: Mapping[str, Any] | None = None,
    title: str | None = None,
    created: datetime | None = None,
) -> FitExport:
    """:func:`build_fit_export` for a :func:`~bfs2.analytics.dose_response.run_dose_response` result.

    ``request`` (the ``DoseResponseRequest`` that produced ``result``) supplies the settings the
    README's methods describe; without it only the run ids are recorded. Raises ``ValueError`` for a
    failed run, which has no fits to export.
    """
    if not result.success:
        raise ValueError(
            f"Cannot export a failed dose-response run: {result.error_message}. Fix the error and rerun first."
        )
    settings = (
        settings_from_request(request)
        if request is not None
        else {"analysis_id": result.analysis_id, "run_id": result.run_id}
    )
    unit = result.dose_unit
    feature = settings.get("feature") or "response"
    with context_scope(analysis_id=result.analysis_id, run_id=result.run_id, stage="curve_fit_export"):
        export = build_fit_export(
            result.fits,
            wells=result.wells,
            x_label=f"Concentration ({unit})" if unit else "Concentration",
            y_label=f"{settings.get('readout', 'value')} {feature}",
            settings=settings,
            figures=figures,
            dose_unit=unit,
            title=title or f"Dose-response: {feature}",
            notes=result.warnings,
            created=created,
        )
        logger.info("Curve-fit export: %d fit(s), %d file(s) in %s", len(result.fits), len(export.files), export.name)
    return export
