"""The curve-fit card under the grid: selection, dose-response and time-course fits.

The engine is :mod:`bfs2.analytics.curve_fits`: every chosen model is fitted and
the eligible ones are ranked by AICc, so the card suggests the best model of each
group. Three modes decide which points are fitted:

- **Selection** fits the box/lasso-selected points of the main chart (``dv-chart``)
  or every object that passes the chart's filters in its scene, optionally reduced
  to a count, median or mean per X value, pooled or one fit per Color-by group.
- **Dose-response** aggregates objects to wells over every scene (fitting single
  objects would be pseudoreplication) and fits constant / 4PL / 3PL per compound
  on a log dose axis with :func:`bfs2.analytics.dose_response.run_dose_response`:
  EC50 or IC50 with its CI, the vehicle wells as the zero-dose asymptote, and the
  flags (no dose effect, extrapolated EC50, dose confounded with a batch).
- **Time course** fits growth models (exponential, logistic, Gompertz, against a
  constant and a line) to the objects per frame or the median Y per frame of each
  group, or one model per track (a slope or growth rate per track, shown as a
  table and a histogram). Rates and doubling times follow the Frames/Minutes/Hours
  toggle.

The overlays (best model solid, other models dashed, LOWESS dotted, confidence
bands in the group's colour), the results table with CIs and flags, the residual
plot, the CSV and the zip/Prism export (:mod:`bfs2.analytics.curve_fit_export`)
all read the same fits. The card's settings (not its results) travel with saved
views (``dv-fit-settings``, the ``fit`` block of a view config).

A fit belongs to the view it was made on (:func:`fit_context`). Changing the
scene, chart type, X, Y, filters, classifier run or, for per-group fits, the
Color by column clears a Selection fit, so a volume fit is never drawn on an
intensity axis. A dose-response fit spans every scene and ignores the chart type;
a time-course fit ignores the chart type too, and each is drawn only on a chart
it fits (a dose_response chart, a chart over time).
"""

from __future__ import annotations

import hashlib
import math
import statistics
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Hashable
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from bfs2.analytics.track_data import FilterSpec
from bfs2.analytics.track_plots import POPULATION_CHART_TYPE
from bfs2.ui.dashboard.chart_spec import chart_interval_min, x_units_scale, x_units_to_chart
from bfs2.ui.dashboard.context import _PALETTE, ViewerContext, _field, make_track_color_map

if TYPE_CHECKING:
    import pandas as pd

    from bfs2.analytics.curve_fit_export import FitExport
    from bfs2.analytics.curve_fits import CurveFit, FitOptions

__all__ = [
    "AGGREGATES",
    "DEFAULT_FIT_MODELS",
    "DOSE_CHART_TYPE",
    "DOSE_FIT_MODELS",
    "DOSE_RESPONSE_MODE",
    "FIT_CHART_TYPES",
    "FIT_CONTROLS",
    "FIT_POINT_TAG",
    "GROWTH_FIT_MODELS",
    "MAX_FIT_GROUPS",
    "SELECTION_MODE",
    "TIME_COURSE_MODE",
    "TRACK_FIT_MODELS",
    "TRACK_PARAMS",
    "aggregate_points",
    "auto_fit_mode",
    "clear_stale_fits",
    "components",
    "dose_columns",
    "dose_fits_for_chart",
    "dose_group_choice",
    "dose_group_columns",
    "dose_group_select_data",
    "dose_request",
    "dose_response_fit",
    "dose_select_data",
    "export_fit_entries",
    "export_fit_results_csv",
    "filter_spec_for_key",
    "fit_context",
    "fit_context_change",
    "fit_controls_from_settings",
    "fit_entries",
    "fit_filter_key",
    "fit_label",
    "fit_mode_options",
    "fit_options",
    "fit_request",
    "fit_row_styles",
    "fit_run",
    "fit_selection_problem",
    "fit_settings",
    "fit_settings_from_controls",
    "fit_status_text",
    "fit_table_rows",
    "fit_view_kind",
    "fit_view_problem",
    "fits_for_context",
    "model_select_data",
    "models_for_mode",
    "param_unit",
    "population_frame",
    "register",
    "register_settings_restore",
    "residual_figure",
    "selection_frame",
    "selection_xy",
    "slope_unit",
    "store_frame",
    "style_fit_entries",
    "time_course_fit",
    "track_fit_rows",
    "track_frame",
    "track_histogram_figure",
    "track_param_values",
    "y_unit_for_column",
]

# Chart types with a numeric X axis on one plot, where a box/lasso selection's (x, y)
# points can be fit. A box/violin/histogram/bar/stacked-area X is categorical or
# binned, scatter3d has no box/lasso selection, and a trellis splits the points into
# panels the overlay cannot tell apart (a curve would land in the first panel).
FIT_CHART_TYPES = ("scatter", "line", "line+markers")

SELECTION_MODE = "selection"
# Doses from a dose column (a Metadata_* column, e.g. from the plate map), per-well
# aggregation over every scene, constant/4PL/3PL per compound.
DOSE_RESPONSE_MODE = "dose_response"
# Growth models on per-frame aggregates, or one model per track.
TIME_COURSE_MODE = "time_course"
FIT_MODES = (SELECTION_MODE, DOSE_RESPONSE_MODE, TIME_COURSE_MODE)
POINT_SOURCES = ("selection", "all")
# How the points are reduced before fitting: none, or one value per (group, x).
AGGREGATES = ("none", "count", "median", "mean")
GROUP_MODES = ("pooled", "color")
CI_METHODS = ("wald", "bootstrap")
DEFAULT_FIT_MODELS = ("linear", "poly2", "lowess")
# The model sets each mode starts from (curve_fits.MODEL_SETS).
DOSE_FIT_MODELS = ("constant", "hill4", "hill3")
GROWTH_FIT_MODELS = ("constant", "linear", "exponential", "logistic_growth", "gompertz")
TRACK_FIT_MODELS = ("linear", "exponential")
MODE_DEFAULT_MODELS = {
    SELECTION_MODE: DEFAULT_FIT_MODELS,
    DOSE_RESPONSE_MODE: DOSE_FIT_MODELS,
    TIME_COURSE_MODE: GROWTH_FIT_MODELS,
}
# The plate_dose package's chart type: a dose fit is drawn there (log dose axis).
DOSE_CHART_TYPE = "dose_response"
# Dose-response readouts, normalisations and the column preferred as the dose.
DOSE_READOUT_CHOICES = ("median", "mean", "count")
DOSE_NORMALIZATION_CHOICES = ("none", "percent_of_vehicle", "percent_inhibition", "robust_z_vehicle")
PREFERRED_DOSE_COLUMN = "Metadata_Concentration"
PREFERRED_DOSE_GROUP = "Metadata_Compound"
# The Group-by choice "one curve for every well" (the rail's "no column" value).
_NONE_GROUP = "(none)"
# Distinct values above which a Metadata column is no dose-response group (a site number).
_MAX_DOSE_GROUPS = 200
# Time course: what is fitted, per frame or per track, and how the frames are grouped.
TC_UNITS = ("frame", "track")
TC_READOUTS = ("count", "median", "mean")
TC_GROUPS = ("none", "color", "scene")
TRACK_MIN_POINTS = 4
# Per-track fits are refused above this many tracks (each is one fit per model), and
# their curves (kept server-side for the export only) are drawn from this many points.
MAX_TRACK_FITS = 5000
TRACK_CURVE_POINTS = 20
# A per-frame time-course fit keeps its points in the store (the overlay draws them)
# up to this many; above it they stay server-side like a selection fit's.
TIME_POINTS_KEEP = 5000
# Charts a time-course fit is drawn on: X is the timepoint.
TIME_CHART_TYPES = ("line", "line+markers", "scatter", POPULATION_CHART_TYPE)
# The per-track histogram's parameter choices: "<model>:<param or derived value>".
TRACK_PARAMS = (
    ("linear:slope", "Linear slope"),
    ("exponential:k", "Exponential rate k"),
    ("exponential:doubling_time", "Doubling time"),
    ("linear:r2", "Linear R²"),
)

# Per-group fits are refused above this many groups (a continuous Color by would
# otherwise start hundreds of fits); 96 groups of 4PL take about 0.4 s.
MAX_FIT_GROUPS = 100
# "All filtered objects" reads at most this many rows of the chart's scene.
ALL_POINTS_LIMIT = 100_000
# Bootstrap CIs refit every model ~200 times; above this many fits the card uses Wald.
BOOTSTRAP_MAX_FITS = 24
# Curves are drawn from this many points; fewer when many fits travel in the store.
CURVE_POINTS = 200
CURVE_POINTS_MANY = 60
MANY_FITS = 20
# Above this many drawn fits the curves leave the legend to the chart (the table names them).
LEGEND_MAX_FITS = 6
# A confidence band is clipped to the fitted data's Y range plus this share of it.
BAND_PAD = 0.1
# The results table shows at most this many rows (the export has them all).
TABLE_MAX_ROWS = 200
# customdata[2] of the fitted-point markers the overlay draws, so a later box/lasso
# that sweeps over them never feeds them back into the next fit.
FIT_POINT_TAG = "__fit_points__"
# Line colours of a pooled fit, one per model (a grouped fit uses the group's colour).
POOLED_COLORS = ("#f5a623", "#4dabf7", "#e599f7", "#69db7c", "#ff8787", "#ffd43b", "#38d9a9", "#9775fa")
_MISSING_GROUP = "(missing)"  # curve_fits.fit_groups' label for a missing group value
_MISSING_COLOR = "#9aa0a8"  # the grey the chart gives unmapped/NULL colour values
_FAMILY_LABELS = {"general": "General", "dose_response": "Dose-response", "growth": "Growth", "smooth": "Smoother"}
_SIG_DIGITS = 6
_HINT = (
    "Box/lasso-select points on a scatter or line chart (or choose All filtered objects), pick models, "
    "then Fit. Per colour group fits one curve per Color-by value."
)
_MODE_HINTS = {
    SELECTION_MODE: _HINT,
    DOSE_RESPONSE_MODE: (
        "Dose-response fits each compound's per-well readout over every scene against its dose (log axis), "
        "with the vehicle wells as the zero-dose plateau. Pick the dose column, then Fit."
    ),
    TIME_COURSE_MODE: (
        "Time course fits growth models to the objects (or median Y) per frame of each group, or one model "
        "per track. Pick Per frame or Per track, then Fit."
    ),
}

# The fields of a fit context, in the order a change is reported.
_FIT_CONTEXT_FIELDS = (
    ("scene", "scene changed"),
    ("chart_type", "chart type changed"),
    ("x", "X changed"),
    ("y", "Y changed"),
    ("filters", "filters changed"),
    ("store_rev", "classifier changed"),
)

# Server-side memory: the FilterSpec behind each chart's filter key (so "All
# filtered objects" re-queries exactly what the chart filtered), and each fit run's
# full CurveFits (the store carries slim copies; residuals and the export need the
# fitted points). Both are small, bounded and per process, like the store itself.
_FILTER_SPECS: OrderedDict[str, FilterSpec] = OrderedDict()
_FILTER_SPECS_MAX = 64
_FIT_RUNS: OrderedDict[str, list] = OrderedDict()
_FIT_RUNS_MAX = 16
# The retained selection a Selection fit run was made on, so a units refit refits those
# points and not a selection made since without pressing Fit.
_FIT_SELECTIONS: OrderedDict[str, dict] = OrderedDict()
# Dose-response runs also keep their DoseResponseResult (the wells) and request, which
# the export writes (wells.csv, the methods in the README).
_DOSE_RUNS: OrderedDict[str, tuple] = OrderedDict()
# The dose columns of a store (dose_columns parses every candidate's distinct values),
# keyed by the backing store, the proxy's swap count and the columns, so a rebuild
# re-reads them.
_DOSE_COLUMNS: OrderedDict[tuple, tuple] = OrderedDict()
_MEMORY_LOCK = threading.Lock()


def _remember(cache: OrderedDict, key: Hashable, value: Any, limit: int) -> None:
    with _MEMORY_LOCK:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > limit:
            cache.popitem(last=False)


def _recall(cache: OrderedDict, key: Hashable | None) -> Any:
    if not key:
        return None
    with _MEMORY_LOCK:
        return cache.get(key)


# --------------------------------------------------------------------------
# Selection payloads
# --------------------------------------------------------------------------


def _selection_points(selected_data: dict | None) -> list[dict]:
    """The selected points :func:`selection_xy` keeps: numeric x and y, not a fit overlay's own markers."""
    if not selected_data:
        return []
    kept = []
    for pt in selected_data.get("points") or []:
        if not isinstance(pt, dict):
            continue
        cd = pt.get("customdata")
        if isinstance(cd, (list, tuple)) and len(cd) > 2 and cd[2] == FIT_POINT_TAG:
            continue
        try:
            float(pt.get("x"))
            float(pt.get("y"))
        except (TypeError, ValueError):
            continue
        kept.append(pt)
    return kept


def _customdata_slot(pt: dict, index: int) -> Any:
    cd = pt.get("customdata")
    return cd[index] if isinstance(cd, (list, tuple)) and len(cd) > index else None


def selection_xy(
    selected_data: dict | None,
    x_field: str | None,
    y_field: str | None,
) -> tuple[list[float], list[float]]:
    """Extract paired ``(x, y)`` arrays from a box/lasso ``selectedData`` payload (pure, F10).

    Each selected Plotly point carries its plotted ``x``/``y`` (and a per-point
    ``customdata`` row). Points missing either coordinate, with non-numeric
    values, or belonging to the fitted-point markers a previous fit drew
    (:data:`FIT_POINT_TAG`) are skipped. ``x_field``/``y_field`` are accepted for
    caller context; the coordinates always come from the point (what the user
    sees). Returns ``([], [])`` for a missing/empty selection.
    """
    points = _selection_points(selected_data)
    return [float(pt["x"]) for pt in points], [float(pt["y"]) for pt in points]


def _selection_frames(selected_data: dict | None) -> list[float | None]:
    """Per-point FRAME (timepoint = ``customdata[1]``) for the SAME points
    :func:`selection_xy` keeps, so the list aligns 1:1 with the fit xs/ys (F75).

    Each entry is the float frame index, or ``None`` when the point lacks a numeric
    ``customdata[1]``. Used to RESCALE a timepoint X selection into the current
    units (frames/minutes/hours) when the fit is redone after a units toggle.
    """
    out: list[float | None] = []
    for pt in _selection_points(selected_data):
        try:
            out.append(float(_customdata_slot(pt, 1)))
        except (TypeError, ValueError):
            out.append(None)
    return out


def _selection_groups(selected_data: dict | None) -> list:
    """Per-point Color-by value (``customdata[2]``) for the points :func:`selection_xy` keeps."""
    return [_customdata_slot(pt, 2) for pt in _selection_points(selected_data)]


def y_unit_for_column(column: str | None) -> str:
    """Derive a physical Y-axis unit label from a feature column name (pure, F32).

    The µm³ volume column (matched by the ``gpu_volume_um3`` substring,
    case-insensitively, regardless of the preprocessing suffix) yields ``"um^3"``,
    and the µm² area a 2-D image reports instead (``gpu_area_um2``) yields
    ``"um^2"``; every other column yields ``""`` (unknown unit).
    """
    if column and "gpu_volume_um3" in str(column).lower():
        return "um^3"
    if column and "gpu_area_um2" in str(column).lower():
        return "um^2"
    return ""


def slope_unit(y_unit: str | None, x_unit: str | None) -> str:
    """Unit of a rate ``dy/dx`` (pure).

    ``"um^3/min"`` when both are known, ``"um^3 per x unit"`` when only Y is (the
    old annotation printed the bare ``um^3``), ``"1/min"`` when only X is, and
    ``""`` when neither is.
    """
    if y_unit and x_unit:
        return f"{y_unit}/{x_unit}"
    if y_unit:
        return f"{y_unit} per x unit"
    if x_unit:
        return f"1/{x_unit}"
    return ""


# Parameters (or derived values) whose unit is X's, Y's, a rate (Y/X) or 1/X.
_X_UNIT_NAMES = frozenset(
    {"x0", "km", "v50", "lag", "vertex_x", "doubling_time", "half_time", "ec50", "ec10", "ec80", "ec90"}
)
_Y_UNIT_NAMES = frozenset(
    {"c", "intercept", "c0", "a", "y0", "plateau", "bottom", "top", "vmax", "n0", "K", "A", "span", "vertex_y"}
)
_RATE_PER_X = frozenset({"k", "r"})


def param_unit(name: str, model: str, y_unit: str | None, x_unit: str | None) -> str:
    """Unit of a fitted parameter or derived value of ``model`` (pure; ``""`` when unknown)."""
    if (model == "linear" and name == "slope") or name == "mu" or (model == "log_linear" and name == "b"):
        return slope_unit(y_unit, x_unit)
    if model == "boltzmann" and name == "slope":
        return x_unit or ""
    if name in _RATE_PER_X:
        return f"1/{x_unit}" if x_unit else ""
    if name in _X_UNIT_NAMES:
        return x_unit or ""
    if name in _Y_UNIT_NAMES or (model == "log_linear" and name == "a"):
        return y_unit or ""
    return ""


# --------------------------------------------------------------------------
# Context guard
# --------------------------------------------------------------------------


def fit_filter_key(filter_spec: FilterSpec | None) -> str:
    """A short stable key for the filters a chart was drawn under, remembered with its spec.

    The track and object selections are left out: a box/lasso selection on the main
    chart sets them to cross-filter the other panels, which must not invalidate the
    very selection the user is about to fit. The spec (without the selections)
    is kept under the key so :func:`filter_spec_for_key` gives "All filtered
    objects" exactly the filters the chart was drawn with.
    """
    if filter_spec is None:
        return ""
    filters = replace(filter_spec, track_ids=(), object_keys=())
    key = hashlib.sha1(repr(filters).encode("utf-8")).hexdigest()[:16]
    _remember(_FILTER_SPECS, key, filters, _FILTER_SPECS_MAX)
    return key


def filter_spec_for_key(key: str | None) -> FilterSpec | None:
    """The FilterSpec :func:`fit_filter_key` last saw under ``key`` (``None`` when unknown)."""
    return _recall(_FILTER_SPECS, key)


def fit_context(
    scene: str | None,
    chart_type: str | None,
    x: str | None,
    y: str | list[str] | None,
    filter_key: str,
    store_rev: int | None = None,
    color_by: str | None = None,
) -> dict:
    """The view a fit or a retained selection belongs to (pure).

    The main chart publishes it with every render; a fit and the selection it
    was fit on carry the context they were made under, so a later change of
    scene, chart type, X, Y, filters or classifier run is detectable
    (:func:`fit_context_change`). ``y`` is stored as a list of feature names and
    ``color`` is the chart's resolved Color-by column (``None`` for none), which a
    per-group fit is grouped by.
    """
    ys = y if isinstance(y, (list, tuple)) else [y]
    return {
        "scene": scene,
        "chart_type": chart_type,
        "x": x,
        "y": [str(v) for v in ys if v],
        "filters": filter_key,
        "store_rev": int(store_rev or 0),
        "color": color_by or None,
    }


def _same_filters(old_key: str | None, new_key: str | None, *, ignore_scene: bool) -> bool:
    """Whether two chart filter keys select the same rows (scene aside when ``ignore_scene``).

    Two keys whose remembered specs are unknown are compared as keys, so a fit is
    rather cleared than drawn under filters nobody can check.
    """
    if old_key == new_key:
        return True
    if not ignore_scene:
        return False
    old, new = filter_spec_for_key(old_key), filter_spec_for_key(new_key)
    if old is None or new is None:
        return False
    return replace(old, scene=None, scenes=()) == replace(new, scene=None, scenes=())


def fit_context_change(old: dict | None, new: dict | None) -> str | None:
    """Why a fit or selection made under ``old`` does not belong to ``new`` (pure).

    Returns the first differing field as a short reason ("Y changed", "filters
    changed", ...), "view changed" when either context is missing, or ``None``
    when they match. A per-group fit (its context names a ``group_by`` column)
    also goes stale when the chart's Color by changes, because its curves are
    coloured and split by that column; a pooled fit does not.

    Dose-response and time-course fits read the store, not the chart's points, so
    a chart type or X change leaves them alone; Y matters only when the readout
    summarises a feature (``uses_y``). A fit that spans every scene
    (``scene_free``: dose-response, or a time course grouped by scene) also
    survives a scene change, and its filters are compared without the scene.
    """
    if not old or not new:
        return "view changed"
    mode = old.get("mode") or SELECTION_MODE
    if mode == SELECTION_MODE:
        for key, reason in _FIT_CONTEXT_FIELDS:
            if old.get(key) != new.get(key):
                return reason
    else:
        scene_free = bool(old.get("scene_free"))
        if not scene_free and old.get("scene") != new.get("scene"):
            return "scene changed"
        if not _same_filters(old.get("filters"), new.get("filters"), ignore_scene=scene_free):
            return "filters changed"
        if old.get("uses_y", True) and old.get("y") != new.get("y"):
            return "Y changed"
        if old.get("store_rev") != new.get("store_rev"):
            return "classifier changed"
    if old.get("group_by") and old.get("group_by") != new.get("color"):
        return "Color by changed"
    return None


def fits_for_context(fits: list[dict] | None, context: dict | None) -> list[dict]:
    """The stored fits that belong to the chart's current ``context`` (pure)."""
    return [f for f in fits or [] if isinstance(f, dict) and fit_context_change(f.get("context"), context) is None]


def clear_stale_fits(fits: list[dict] | None, context: dict | None) -> list[dict] | None:
    """Drop the store entries that no longer belong to the chart's ``context`` (pure).

    A fit (and a fit error message, which carries the context it was raised on)
    is stale once its context differs; a fit with no context at all is stale
    too. Returns ``None`` when nothing is stale, so the store stays as it is.
    Otherwise returns the entries that still belong to the view or, when a fit
    was dropped and none is left, a single notice naming what changed. The
    notice carries ``error`` so the overlay skips it and the status line shows it.
    """
    entries = [f for f in fits or [] if isinstance(f, dict)]
    reasons = [
        fit_context_change(f.get("context"), context) if (not f.get("error") or "context" in f) else None
        for f in entries
    ]
    if not any(reasons):
        return None
    kept = [f for f, reason in zip(entries, reasons, strict=True) if reason is None]
    dropped_fits = [reason for f, reason in zip(entries, reasons, strict=True) if reason and not f.get("error")]
    if dropped_fits and not any(not f.get("error") for f in kept):
        return [{"error": f"Fit cleared: {dropped_fits[0]}. Press Fit to fit this view.", "stale": True}]
    return kept


def fit_view_problem(chart_context: dict | None) -> str | None:
    """Why the main chart's view cannot carry a curve fit, else ``None`` (pure).

    A fit needs one plot with a numeric X axis (:data:`FIT_CHART_TYPES`) and exactly
    one Y feature: with two, the selection mixes both features' points.
    """
    chart_context = chart_context or {}
    if chart_context.get("chart_type") not in FIT_CHART_TYPES:
        return "Curve fits need one plot with a numeric X axis: switch the chart to scatter or line, then fit."
    if len(chart_context.get("y") or []) != 1:
        return "Curve fits use one Y feature: choose a single Y, then fit."
    return None


def fit_selection_problem(chart_context: dict | None, selection: dict | None) -> str | None:
    """Why the retained selection cannot be fit on the current chart, else ``None`` (pure).

    The view must carry a fit (:func:`fit_view_problem`) and the selection must
    have been made on the view the chart shows now. An empty selection is left
    to the caller, which asks the user to select points.
    """
    if (chart_context or {}).get("chart_type") not in FIT_CHART_TYPES:
        return (
            "Curve fits need one plot with a numeric X axis: switch the chart to scatter or line, then select points."
        )
    if not (selection or {}).get("ys"):
        return None
    reason = fit_context_change((selection or {}).get("context"), chart_context)
    if reason:
        return f"The selected points belong to another view ({reason}): select points on this chart, then fit."
    return None


# --------------------------------------------------------------------------
# Settings and points
# --------------------------------------------------------------------------


def model_select_data() -> list[dict]:
    """The model MultiSelect's options: every registry model, grouped by family (pure)."""
    from bfs2.analytics.curve_fits import MODELS

    groups: dict[str, list[dict]] = {family: [] for family in _FAMILY_LABELS}
    for name, model in MODELS.items():
        groups.setdefault(model.family, []).append({"value": name, "label": model.label})
    return [{"group": _FAMILY_LABELS.get(f, f.title()), "items": items} for f, items in groups.items() if items]


def _choice(value: Any, allowed: tuple[str, ...]) -> str:
    return value if value in allowed else allowed[0]


def _column_or_none(value: Any) -> str | None:
    return None if value in (None, "", "(none)") else str(value)


def fit_settings(
    mode: str | None = SELECTION_MODE,
    models: list[str] | None = None,
    points: str | None = "selection",
    aggregate: str | None = "none",
    group: str | None = "pooled",
    robust: bool | None = False,
    exclude_outliers: bool | None = False,
    ci_method: str | None = "wald",
    confidence: float | str | None = 0.95,
    *,
    dose_column: str | None = None,
    dose_group: str | None = None,
    dose_readout: str | None = "median",
    dose_normalization: str | None = "none",
    vehicle_asymptote: bool | None = True,
    tc_unit: str | None = "frame",
    tc_readout: str | None = "count",
    tc_group: str | None = "none",
    tc_min_points: int | float | str | None = TRACK_MIN_POINTS,
) -> dict:
    """The card's controls as one JSON-safe request (pure): unknown values fall back to the defaults.

    The Selection keys come first; ``dose_*`` / ``vehicle_asymptote`` configure
    Dose-response mode and ``tc_*`` Time course mode (``tc_min_points``: the
    fewest timepoints a track needs to be fitted, at least 3).
    """
    from bfs2.analytics.curve_fits import MODELS

    try:
        level = float(confidence) if confidence not in (None, "") else 0.95  # type: ignore[arg-type]
    except (TypeError, ValueError):
        level = 0.95
    if not math.isfinite(level):  # a saved NaN would reach FitOptions, which refuses it
        level = 0.95
    try:
        min_points = int(float(tc_min_points)) if tc_min_points not in (None, "") else TRACK_MIN_POINTS  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):  # OverflowError: int(inf)
        min_points = TRACK_MIN_POINTS
    names = [m for m in models if isinstance(m, str)] if isinstance(models, (list, tuple)) else []
    return {
        "mode": _choice(mode, FIT_MODES),
        "models": [m for m in dict.fromkeys(names) if m in MODELS],
        "points": _choice(points, POINT_SOURCES),
        "aggregate": _choice(aggregate, AGGREGATES),
        "group": _choice(group, GROUP_MODES),
        "robust": bool(robust),
        "exclude_outliers": bool(exclude_outliers),
        "ci_method": _choice(ci_method, CI_METHODS),
        "confidence": min(max(level, 0.5), 0.999),
        "dose_column": _column_or_none(dose_column),
        "dose_group": _column_or_none(dose_group),
        "dose_readout": _choice(dose_readout, DOSE_READOUT_CHOICES),
        "dose_normalization": _choice(dose_normalization, DOSE_NORMALIZATION_CHOICES),
        "vehicle_asymptote": True if vehicle_asymptote is None else bool(vehicle_asymptote),
        "tc_unit": _choice(tc_unit, TC_UNITS),
        "tc_readout": _choice(tc_readout, TC_READOUTS),
        "tc_group": _choice(tc_group, TC_GROUPS),
        "tc_min_points": max(min_points, 3),
    }


# The card's controls in the order of the dv-fit-settings collector's Inputs:
# (settings key, component id, property). The display switches (best_only, bands,
# residuals, track_param) are not part of a fit request but are saved with a view.
FIT_CONTROLS: tuple[tuple[str, str, str], ...] = (
    ("mode", "dv-fit-mode", "value"),
    ("models", "dv-fit-models", "value"),
    ("points", "dv-fit-points", "value"),
    ("aggregate", "dv-fit-aggregate", "value"),
    ("group", "dv-fit-group", "value"),
    ("robust", "dv-fit-robust", "checked"),
    ("exclude_outliers", "dv-fit-outliers", "checked"),
    ("ci_method", "dv-fit-ci", "value"),
    ("confidence", "dv-fit-confidence", "value"),
    ("dose_column", "dv-fit-dose-column", "value"),
    ("dose_group", "dv-fit-dose-group", "value"),
    ("dose_readout", "dv-fit-dose-readout", "value"),
    ("dose_normalization", "dv-fit-dose-norm", "value"),
    ("vehicle_asymptote", "dv-fit-vehicle", "checked"),
    ("tc_unit", "dv-fit-tc-unit", "value"),
    ("tc_readout", "dv-fit-tc-readout", "value"),
    ("tc_group", "dv-fit-tc-group", "value"),
    ("tc_min_points", "dv-fit-tc-min-points", "value"),
    ("best_only", "dv-fit-best", "checked"),
    ("bands", "dv-fit-bands", "checked"),
    ("residuals", "dv-fit-residuals", "checked"),
    ("track_param", "dv-fit-track-param", "value"),
)
_DISPLAY_DEFAULTS = {"best_only": True, "bands": True, "residuals": False, "track_param": TRACK_PARAMS[0][0]}


def fit_settings_from_controls(values: dict) -> dict:
    """The JSON-safe fit settings a saved view keeps: :func:`fit_settings` plus the display switches (pure).

    ``values`` maps :data:`FIT_CONTROLS` keys to the controls' values; missing keys
    take their defaults. Results are never part of it.
    """
    request_keys = {key for key, _cid, _prop in FIT_CONTROLS} - set(_DISPLAY_DEFAULTS)
    settings = fit_settings(**{k: v for k, v in (values or {}).items() if k in request_keys})
    display = {}
    for key, default in _DISPLAY_DEFAULTS.items():
        value = (values or {}).get(key)
        if key == "track_param":
            display[key] = value if isinstance(value, str) and value in dict(TRACK_PARAMS) else default
        else:
            display[key] = default if value is None else bool(value)
    return {**settings, **display}


def fit_controls_from_settings(saved: dict | None) -> list | None:
    """The control values that restore saved fit settings, in :data:`FIT_CONTROLS` order (pure).

    A saved block is normalised through :func:`fit_settings_from_controls` first, so a
    hand-edited or older block cannot set a value a control does not offer. ``None``
    when there is nothing saved. Models a saved block names but this build lacks are
    dropped; an empty model list restores the mode's default models.
    """
    if not isinstance(saved, dict) or not saved:
        return None
    settings = fit_settings_from_controls(saved)
    if not settings["models"]:
        settings["models"] = list(MODE_DEFAULT_MODELS[settings["mode"]])
    if settings["dose_group"] is None:
        settings["dose_group"] = _NONE_GROUP
    return [settings[key] for key, _cid, _prop in FIT_CONTROLS]


def fit_view_kind(chart_type: str | None, x: str | None, dose_cols, timelapse: bool) -> str:
    """What the main chart shows, for the card's default mode (pure).

    ``"dose"`` when the data has a dose column and the chart is a dose_response
    chart or its X is a dose column; ``"time"`` on a timelapse when a line or the
    population chart runs over time; ``"other"`` otherwise.
    """
    dose_cols = list(dose_cols or [])
    if dose_cols and (chart_type == DOSE_CHART_TYPE or (x is not None and x in dose_cols)):
        return "dose"
    if timelapse and x == "timepoint" and chart_type in ("line", "line+markers", "trellis", POPULATION_CHART_TYPE):
        return "time"
    return "other"


_KIND_MODES = {"dose": DOSE_RESPONSE_MODE, "time": TIME_COURSE_MODE, "other": SELECTION_MODE}


def auto_fit_mode(kind: str, current_mode: str | None, auto: dict | None) -> tuple[str | None, dict]:
    """The mode the card switches to when the chart's view kind changes (pure).

    Returns ``(mode, auto_state)``: ``mode`` is the mode to set (``None``: leave the
    card alone) and ``auto_state`` the new ``dv-fit-auto`` value,
    ``{"kind", "mode"}``. Only a change of kind switches the mode: dose views open
    Dose-response, time views Time course, anything else Selection. A mode the user
    picked by hand since the last switch is kept (the card only follows the chart
    while its mode is the one the chart chose); a restored view records its kind,
    so loading a preset never overrides the fit settings it carried.
    """
    previous = auto if isinstance(auto, dict) else {}
    target = _KIND_MODES.get(kind, SELECTION_MODE)
    if previous.get("kind") == kind:
        return None, previous
    followed = previous.get("mode")
    if followed is not None and current_mode != followed:
        return None, {"kind": kind, "mode": current_mode}
    if current_mode == target:
        return None, {"kind": kind, "mode": target}
    return target, {"kind": kind, "mode": target}


def models_for_mode(mode: str | None, models: list[str] | None) -> list[str] | None:
    """The models to show after the mode changes to ``mode``, or ``None`` to keep the current ones (pure).

    A model list the user has not touched (empty, or exactly another mode's default
    set) switches to ``mode``'s default set, so picking Dose-response offers
    constant/4PL/3PL and Time course the growth models; a list the user built by hand
    is kept.
    """
    target = list(MODE_DEFAULT_MODELS.get(str(mode), DEFAULT_FIT_MODELS))
    current = list(models or [])
    if current == target:
        return None
    if not current or any(current == list(defaults) for defaults in MODE_DEFAULT_MODELS.values()):
        return target
    return None


def fit_mode_options(has_dose: bool, timelapse: bool) -> list[dict]:
    """The mode SegmentedControl's options; a mode the data cannot feed is disabled (pure)."""
    return [
        {"value": SELECTION_MODE, "label": "Selection"},
        {"value": DOSE_RESPONSE_MODE, "label": "Dose-response", "disabled": not has_dose},
        {"value": TIME_COURSE_MODE, "label": "Time course", "disabled": not timelapse},
    ]


def fit_options(settings: dict, n_fits: int) -> FitOptions:
    """The :class:`~bfs2.analytics.curve_fits.FitOptions` for a request fitting ``n_fits`` curves (pure).

    Bootstrap CIs fall back to Wald above :data:`BOOTSTRAP_MAX_FITS` fits (each
    bootstrap is ~200 refits), and many fits draw coarser curves so the store
    the chart re-reads on every render stays small.
    """
    from bfs2.analytics.curve_fits import FitOptions

    bootstrap = settings.get("ci_method") == "bootstrap" and n_fits <= BOOTSTRAP_MAX_FITS
    return FitOptions(
        robust=bool(settings.get("robust")),
        exclude_outliers=bool(settings.get("exclude_outliers")),
        ci_method="bootstrap" if bootstrap else "wald",
        confidence=float(settings.get("confidence") or 0.95),
        n_curve=CURVE_POINTS if n_fits <= MANY_FITS else CURVE_POINTS_MANY,
    )


def selection_frame(retained: dict | None, x_field: str | None, scale: float = 1.0) -> pd.DataFrame:
    """The retained box/lasso selection as an ``x``/``y``/``group`` frame (pure).

    For a timepoint X with every point's frame known, ``x`` is the frame scaled
    to the current units, so a selection made in frames fits in minutes after
    the toggle (F75); otherwise it is the plotted x.
    """
    import pandas as pd

    retained = retained or {}
    ys = list(retained.get("ys") or [])
    frames = list(retained.get("frames") or [])
    if x_field == "timepoint" and frames and len(frames) == len(ys) and all(f is not None for f in frames):
        xs = [float(f) * scale for f in frames]
    else:
        xs = list(retained.get("xs") or [])
    groups = list(retained.get("groups") or [])
    if len(groups) != len(ys):
        groups = [None] * len(ys)
    n = min(len(xs), len(ys))
    return pd.DataFrame({"x": xs[:n], "y": ys[:n], "group": groups[:n]})


def store_frame(
    store,
    scene: str | None,
    spec: FilterSpec | None,
    x_field: str,
    y_field: str,
    color_col: str | None,
    scale: float = 1.0,
    limit: int = ALL_POINTS_LIMIT,
) -> tuple[pd.DataFrame, bool]:
    """Every object of ``scene`` that passes ``spec`` as an ``x``/``y``/``group`` frame.

    Unlike the chart's own query this is not capped by "Max tracks", so a count
    per frame counts every object. Returns the frame and whether ``limit``
    truncated it. A timepoint X is scaled to the current units.
    """
    import pandas as pd

    columns = [c for c in dict.fromkeys((x_field, y_field, color_col)) if c]
    rows = store.get_object_rows(columns, scene=scene, spec=spec, limit=limit + 1)
    truncated = len(rows) > limit
    rows = rows.iloc[:limit]
    x = pd.to_numeric(rows[x_field], errors="coerce").astype(float)
    if x_field == "timepoint":
        x = x * scale
    frame = pd.DataFrame(
        {
            "x": x.to_numpy(),
            "y": pd.to_numeric(rows[y_field], errors="coerce").astype(float).to_numpy(),
            # The column's own array: a nullable integer column (track_id with untracked
            # rows) keeps its dtype, so groups read "12" as on a selection, not "12.0".
            "group": rows[color_col].array if color_col else None,
        }
    )
    return frame, truncated


def aggregate_points(frame: pd.DataFrame, aggregate: str) -> pd.DataFrame:
    """Reduce ``frame`` to one point per (group, x): the count, median or mean of y (pure).

    ``"none"`` returns the frame unchanged. Rows with a non-numeric x drop out;
    a count counts rows whatever their y, a median or mean skips missing y.
    """
    import pandas as pd

    if aggregate == "none":
        return frame
    data = frame.assign(x=pd.to_numeric(frame["x"], errors="coerce")).dropna(subset=["x"])
    grouped = data.groupby(["group", "x"], dropna=False, sort=True)["y"]
    if aggregate == "count":
        out = grouped.size()
    elif aggregate == "median":
        out = grouped.median()
    elif aggregate == "mean":
        out = grouped.mean()
    else:
        raise ValueError(f"Unknown aggregate {aggregate!r}; expected one of {', '.join(AGGREGATES)}.")
    return out.rename("y").reset_index()[["x", "y", "group"]]


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------


def _error(message: str, context: dict | None) -> list[dict]:
    return [{"error": message, "context": context}]


# --------------------------------------------------------------------------
# Dose-response mode
# --------------------------------------------------------------------------


def dose_columns(store) -> list[str]:
    """The store's columns whose values parse as doses, best first (``Metadata_Concentration`` leads).

    Only names :func:`~bfs2.analytics.dose_response.dose_column_candidates` would probe
    (``Metadata_*`` or conc/dose in the name) are read, each through the store's cached
    distinct values, and a column qualifies the way
    :func:`~bfs2.analytics.dose_response.detect_dose_columns` decides (every value a
    dose of one unit family, at least two doses).
    """
    from bfs2.analytics.dose_response import detect_dose_columns, dose_column_candidates

    columns = tuple(store.all_columns())
    # The viewer's proxy counts its swaps: a rebuilt store can reuse the freed one's id.
    key = (id(getattr(store, "_store", store)), getattr(store, "generation", None), columns)
    cached = _recall(_DOSE_COLUMNS, key)
    if cached is not None:
        return list(cached)
    candidates = dose_column_candidates(columns)
    found = detect_dose_columns({c: store.category_values(c) for c in candidates})
    found = sorted(found, key=lambda c: c != PREFERRED_DOSE_COLUMN)
    _remember(_DOSE_COLUMNS, key, tuple(found), _FIT_RUNS_MAX)
    return found


def dose_group_columns(store, exclude: tuple[str, ...] = ()) -> list[str]:
    """Columns a dose-response fit can split by: ``Metadata_*`` columns other than the doses and units.

    ``Metadata_Compound`` comes first. A column with more than 200 distinct values
    (a site or object number) is left out.
    """
    from bfs2.io.plate_metadata import METADATA_PREFIX

    out = []
    for column in store.all_columns():
        if not str(column).startswith(METADATA_PREFIX) or column in exclude or "unit" in str(column).lower():
            continue
        if 1 <= len(store.category_values(column)) <= _MAX_DOSE_GROUPS:
            out.append(str(column))
    return sorted(out, key=lambda c: c != PREFERRED_DOSE_GROUP)


def dose_request(settings: dict, chart_context: dict | None, output_dir: str | None):
    """The :class:`~bfs2.types.requests.DoseResponseRequest` a dose-response fit runs (pure).

    The readout summarises the chart's Y per well (median by default; ``count``
    needs no Y), split by ``dose_group`` (``None``: one curve), with the card's
    models and fit options. Nothing is written to disk: the viewer keeps the
    result and the export writes it. Raises ``ValueError`` naming what to change
    (no dose column, no Y for a median, an invalid request), which
    :func:`~bfs2.analytics.dose_response.validate_request` also checks.
    """
    from pathlib import Path

    from bfs2.analytics.dose_response import validate_request
    from bfs2.types.requests import DOSE_NORMALIZATIONS, DOSE_READOUTS, DoseResponseRequest, as_literal

    if not settings.get("dose_column"):
        raise ValueError(
            "Dose-response fits need a dose column (e.g. Metadata_Concentration from the plate map): pick one, "
            "or add doses with the plate-map editor."
        )
    if not settings.get("models"):
        raise ValueError("Pick at least one model (e.g. constant, 4PL, 3PL), then fit.")
    readout = as_literal(str(settings.get("dose_readout") or "median"), DOSE_READOUTS, field="dose_readout")
    ys = list((chart_context or {}).get("y") or [])
    if readout != "count" and len(ys) != 1:
        raise ValueError(
            f"A {readout} readout summarises one Y feature per well: choose a single Y on the chart, "
            "or set the readout to Count."
        )
    group = settings.get("dose_group")
    request = DoseResponseRequest(
        output_dir=Path(output_dir or ".").resolve(),
        feature=ys[0] if ys and readout != "count" else "",
        dose_column=str(settings["dose_column"]),
        group_column=group if group and group != settings["dose_column"] else None,
        readout=readout,
        normalization=as_literal(
            str(settings.get("dose_normalization") or "none"), DOSE_NORMALIZATIONS, field="dose_normalization"
        ),
        models=tuple(settings["models"]),
        robust=bool(settings.get("robust")),
        ci_method=settings.get("ci_method") or "wald",
        confidence=float(settings.get("confidence") or 0.95),
        exclude_outliers=bool(settings.get("exclude_outliers")),
        include_zero_dose=bool(settings.get("vehicle_asymptote", True)),
        write_outputs=False,
    )
    validate_request(request)
    return request


def _dose_y_unit(settings: dict, y_field: str | None) -> str | None:
    norm = settings.get("dose_normalization") or "none"
    if norm in ("percent_of_vehicle", "percent_inhibition"):
        return "%"
    if norm == "robust_z_vehicle":
        return "z"
    if settings.get("dose_readout") == "count":
        return "objects"
    return y_unit_for_column(y_field) or None


def dose_response_fit(
    store,
    color_map_fn,
    settings: dict,
    chart_context: dict | None,
    project_root: str | None = None,
) -> list[dict]:
    """Dose-response mode: per-well readouts over every scene, constant/4PL/3PL per compound.

    Builds and validates a :func:`dose_request`, then runs
    :func:`~bfs2.analytics.dose_response.run_dose_response` on the store under the
    chart's filters (its scene is dropped: each scene is one site of a well). The fits
    are stamped ``mode='dose_response'`` and ``scene_free``, carry the dose unit as
    their X unit (EC50/IC50 read in it) and the result's warnings (wells without a
    dose, dose confounded with a plate) as ``notes``. The full result stays
    server-side for the export. Every refusal is one ``{"error", "context"}`` entry.
    """
    from bfs2.analytics.dose_response import run_dose_response

    chart_context = dict(chart_context or {})
    try:
        request = dose_request(settings, chart_context, project_root)
    except ValueError as exc:
        return _error(str(exc), chart_context)
    spec = filter_spec_for_key(chart_context.get("filters"))
    if spec is None and chart_context.get("filters"):
        return _error("The chart's filters are not known yet: wait for the chart to redraw, then fit.", chart_context)
    t0 = time.perf_counter()
    group = request.group_column
    n_groups = len(store.category_values(group)) if group and group in store.all_columns() else 1
    if request.ci_method == "bootstrap" and len(request.models) * max(n_groups, 1) > BOOTSTRAP_MAX_FITS:
        request = replace(request, ci_method="wald")
    result = run_dose_response(request, store, spec=spec)
    seconds = time.perf_counter() - t0
    if not result.success:
        return _error(f"Dose-response fit failed: {result.error_message}", chart_context)
    fits = list(result.fits)
    run_id = uuid.uuid4().hex[:12]
    _remember(_FIT_RUNS, run_id, fits, _FIT_RUNS_MAX)
    _remember(_DOSE_RUNS, run_id, (result, request), _FIT_RUNS_MAX)
    y_field = request.feature or None
    responses = result.wells["response"].dropna() if result.wells is not None and "response" in result.wells else None
    context = {
        **chart_context,
        "mode": DOSE_RESPONSE_MODE,
        "scene_free": True,
        "uses_y": request.readout != "count",
        "group_by": None,
        "group_column": request.group_column,
        "request": settings,
        "aggregate": "none",
        "source": "wells",
        "n_points": int(result.n_wells),
        "n_groups": int(result.n_groups),
        "truncated": False,
        "seconds": round(seconds, 3),
        "x": request.dose_column,
        "x_unit": result.dose_unit,
        "y_unit": _dose_y_unit(settings, y_field),
        "y_span": [float(responses.min()), float(responses.max())]
        if responses is not None and len(responses)
        else None,
        "notes": list(result.warnings),
        "flags": list(result.flags),
        "bootstrap_capped": settings.get("ci_method") == "bootstrap" and request.ci_method == "wald",
    }
    colors = _fit_colors(fits, _resolve_colors(color_map_fn, request.group_column, fits), list(request.models))
    return fit_entries(fits, context, colors, run_id)


# --------------------------------------------------------------------------
# Time-course mode
# --------------------------------------------------------------------------


def _time_unit(x_units: str | None, interval_min: float | None) -> str:
    """X unit of a time-course fit: ``min`` / ``h`` with a real interval, else ``frame``."""
    unit = x_units_to_chart(x_units)[1]
    return unit if unit and chart_interval_min(x_units, interval_min) else "frame"


def population_frame(
    store,
    spec: FilterSpec,
    readout: str,
    y_field: str | None,
    group_col: str | None,
    scale: float = 1.0,
    max_groups: int = MAX_FIT_GROUPS,
) -> tuple[pd.DataFrame, int]:
    """The per-frame points a time-course fit is made on: ``x``, ``y``, ``group``; and the object count.

    ``x`` is the timepoint in the current units (``scale``), ``y`` the objects per
    frame (``readout='count'``) or the frame's median / mean of ``y_field``, both
    from :func:`~bfs2.analytics.viewer_kpis.population_timecourse` over every object
    ``spec`` keeps (the population line draws the same numbers). Grouped by
    ``scene_key`` in a comparison of projects, whose scene keys repeat, each project's
    scenes are their own ``<dataset>::<scene>`` groups; the rows are still those of
    ONE query over the whole selection, so a QC rule's median spans every project as
    on the chart. Raises ``ValueError`` when ``group_col`` splits the frames into more
    than ``max_groups`` groups.
    """
    import pandas as pd

    from bfs2.analytics.viewer_kpis import population_timecourse
    from bfs2.analytics.workspace import SCENE_SEPARATOR

    y = y_field if readout != "count" else None
    if group_col == "scene_key" and "dataset_id" in store.all_columns():
        rel = store.run_filtered(spec)
        parts = []
        for dataset in spec.datasets or store.category_values("dataset_id"):
            part = population_timecourse(rel.narrowed('"dataset_id" = ?', [dataset]), y, group_col)
            parts.append(part.assign(group=[f"{dataset}{SCENE_SEPARATOR}{g}" for g in part["group"]]))
        data = pd.concat(parts, ignore_index=True)
        n_groups = int(data["group"].nunique())
    else:
        data = population_timecourse(store.run_filtered(spec), y, group_col)
        n_groups = int(data.attrs.get("n_groups") or 0)
    if group_col and n_groups > max_groups:
        raise ValueError(
            f"'{group_col}' splits the frames into {n_groups} groups; time-course fits take at most {max_groups}. "
            "Colour by a class column, filter, or fit without groups."
        )
    value = {"count": "n", "median": "median", "mean": "mean"}[readout]
    frame = pd.DataFrame(
        {
            "x": pd.to_numeric(data["timepoint"], errors="coerce").astype(float).to_numpy() * scale,
            "y": pd.to_numeric(data[value], errors="coerce").astype(float).to_numpy(),
            "group": data["group"].to_numpy() if group_col else None,
        }
    )
    return frame, int(data["n"].sum()) if len(data) else 0


def track_frame(
    store, spec: FilterSpec, y_field: str, scale: float = 1.0, limit: int = ALL_POINTS_LIMIT
) -> tuple[pd.DataFrame, bool]:
    """Every tracked object ``spec`` keeps as ``x`` (time in the current units), ``y`` and ``track``.

    ``track`` is the track id as text, prefixed with the scene (``S0:12``) when the
    spec spans several scenes, since track ids repeat across scenes, and with the
    project too in a comparison (``<dataset>::S0:12``), whose scene keys repeat.
    Untracked rows drop out. Returns the frame and whether ``limit`` rows cut it short.
    """
    import pandas as pd

    from bfs2.analytics.workspace import SCENE_SEPARATOR

    multi = not spec.scene
    projects = multi and "dataset_id" in store.all_columns()
    columns = [
        "track_id",
        "timepoint",
        y_field,
        *(["scene_key"] if multi else []),
        *(["dataset_id"] if projects else []),
    ]
    rows = store.get_table_page(list(dict.fromkeys(columns)), spec=spec, limit=limit + 1, order_by="track_id")
    truncated = len(rows) > limit
    rows = rows.iloc[:limit]
    rows = rows[rows["track_id"].notna()]
    track = rows["track_id"].astype("int64").astype(str)
    if multi:
        scene = rows["scene_key"].astype(str)
        if projects:
            scene = rows["dataset_id"].astype(str) + SCENE_SEPARATOR + scene
        track = scene + ":" + track
    frame = pd.DataFrame(
        {
            "x": pd.to_numeric(rows["timepoint"], errors="coerce").astype(float).to_numpy() * scale,
            "y": pd.to_numeric(rows[y_field], errors="coerce").astype(float).to_numpy(),
            "track": track.to_numpy(),
        }
    )
    return frame, truncated


def _track_summary(fits: list[CurveFit], models: list[str]) -> dict:
    best: dict[str, int] = {}
    for fit in fits:
        if fit.best:
            best[fit.model] = best.get(fit.model, 0) + 1
    medians = {}
    for key, _label in TRACK_PARAMS:
        values = track_param_values(fits, key)
        if values:
            medians[key] = statistics.median(values)
    return {"models": list(models), "best": best, "medians": medians}


def _track_fits(
    store,
    settings: dict,
    chart_context: dict,
    spec: FilterSpec,
    scale: float,
    x_unit: str,
) -> list[dict]:
    """Per-track mode of :func:`time_course_fit`: one fit per model and track; one summary entry."""
    from bfs2.analytics.curve_fits import fit_groups

    ys = list(chart_context.get("y") or [])
    if len(ys) != 1:
        return _error("Per-track fits model one Y feature over time: choose a single Y on the chart.", chart_context)
    y_field = ys[0]
    min_points = int(settings.get("tc_min_points") or TRACK_MIN_POINTS)
    frame, truncated = track_frame(store, spec, y_field, scale)
    if frame.empty:
        return _error(
            "No tracked objects pass the filters here: per-track fits need tracking results. Use Per frame.",
            chart_context,
        )
    finite = frame.dropna(subset=["x", "y"])
    counts = finite.groupby("track").size()
    keep = counts.index[counts >= min_points]
    if len(keep) == 0:
        return _error(
            f"No track has {min_points} or more timepoints with a value of '{y_field}': lower Min points or widen "
            "the timepoint filter.",
            chart_context,
        )
    if len(keep) > MAX_TRACK_FITS:
        return _error(
            f"{len(keep)} tracks qualify; per-track fits take at most {MAX_TRACK_FITS}. Filter by class or timepoint.",
            chart_context,
        )
    data = finite[finite["track"].isin(keep)].reset_index(drop=True)
    models = list(settings["models"])
    options = replace(fit_options(settings, len(keep) * len(models)), n_curve=TRACK_CURVE_POINTS)
    t0 = time.perf_counter()
    fits = fit_groups(data, "x", "y", "track", models, options=options)
    seconds = time.perf_counter() - t0
    run_id = uuid.uuid4().hex[:12]
    _remember(_FIT_RUNS, run_id, fits, _FIT_RUNS_MAX)
    summary = {
        **_track_summary(fits, models),
        "n_tracks": int(len(keep)),
        "n_skipped": int(len(counts) - len(keep)),
        "n_rows": int(len(data)),
        "min_points": min_points,
        "n_ok": sum(1 for f in fits if f.ok),
    }
    context = {
        **chart_context,
        "mode": TIME_COURSE_MODE,
        "unit": "track",
        "scene_free": False,
        "uses_y": True,
        "group_by": None,
        "group_column": "track_id",
        "request": settings,
        "aggregate": "none",
        "source": "tracks",
        "n_points": int(len(keep)),
        "truncated": truncated,
        "seconds": round(seconds, 3),
        "x": "timepoint",
        "x_unit": x_unit,
        "y_unit": y_unit_for_column(y_field) or None,
        "run": run_id,
        "draw": "",
        "bootstrap_capped": settings.get("ci_method") == "bootstrap" and options.ci_method == "wald",
    }
    return [{"track_fits": summary, "context": context}]


def time_course_fit(
    store,
    color_map_fn,
    settings: dict,
    chart_context: dict | None,
    x_units: str | None = None,
    interval_min: float | None = None,
) -> list[dict]:
    """Time-course mode: growth models per group on per-frame aggregates, or one model per track.

    Per frame (``tc_unit='frame'``), the objects per frame or the frame's median /
    mean Y (:func:`population_frame`) of every object the chart's filters keep is
    fitted per group: none, the chart's Color by, or the scene (then over every
    scene). Per track, each track with at least ``tc_min_points`` values of the
    chart's Y is fitted (:func:`track_frame`); the store gets one summary entry and
    the table and histogram read the full fits server-side. X is time in the
    current Frames/Minutes/Hours units, so rates and doubling times read in them.
    """
    from bfs2.analytics.curve_fits import fit_groups

    chart_context = dict(chart_context or {})
    if not settings.get("models"):
        return _error("Pick at least one model (e.g. exponential, logistic), then fit.", chart_context)
    spec = filter_spec_for_key(chart_context.get("filters"))
    if spec is None and chart_context.get("filters"):
        return _error("The chart's filters are not known yet: wait for the chart to redraw, then fit.", chart_context)
    spec = spec if spec is not None else FilterSpec(scene=chart_context.get("scene"))
    scale = x_units_scale(x_units, interval_min)
    x_unit = _time_unit(x_units, interval_min)
    if settings.get("tc_unit") == "track":
        return _track_fits(store, settings, chart_context, spec, scale, x_unit)
    readout = settings.get("tc_readout") or "count"
    ys = list(chart_context.get("y") or [])
    if readout != "count" and len(ys) != 1:
        return _error(
            f"A {readout} per frame summarises one Y feature: choose a single Y on the chart, or count objects.",
            chart_context,
        )
    y_field = ys[0] if readout != "count" else None
    grouping = settings.get("tc_group") or "none"
    group_col: str | None = None
    scene_free = False
    if grouping == "color":
        group_col = chart_context.get("color")
        if not group_col:
            return _error(
                "Per colour group needs a Color by column on the chart: pick one, or fit without groups.", chart_context
            )
        if group_col == "track_id":
            return _error("Coloured by track: use Per track to fit each track.", chart_context)
    elif grouping == "scene":
        group_col, scene_free = "scene_key", True
        spec = replace(spec, scene=None, scenes=())
    try:
        frame, n_objects = population_frame(store, spec, readout, y_field, group_col, scale)
    except ValueError as exc:
        return _error(str(exc), chart_context)
    if frame.empty:
        return _error("No objects in the filtered timepoints: widen the filters, then fit.", chart_context)
    models = list(settings["models"])
    n_groups = int(frame["group"].nunique(dropna=False)) if group_col else 1
    options = fit_options(settings, n_groups * len(models))
    t0 = time.perf_counter()
    fits = fit_groups(frame, "x", "y", "group" if group_col else None, models, options=options)
    seconds = time.perf_counter() - t0
    run_id = uuid.uuid4().hex[:12]
    _remember(_FIT_RUNS, run_id, fits, _FIT_RUNS_MAX)
    y_values = frame["y"].dropna()
    context = {
        **chart_context,
        "mode": TIME_COURSE_MODE,
        "unit": "frame",
        "scene_free": scene_free,
        "uses_y": readout != "count",
        "group_by": group_col if grouping == "color" else None,
        "group_column": group_col,
        "request": settings,
        "aggregate": readout,
        "source": "objects",
        "n_points": n_objects,
        "n_frames": int(frame["x"].nunique()),
        "truncated": False,
        "seconds": round(seconds, 3),
        "x": "timepoint",
        "x_unit": x_unit,
        "y_unit": "objects" if readout == "count" else (y_unit_for_column(y_field) or None),
        "y_span": [float(y_values.min()), float(y_values.max())] if len(y_values) else None,
        "bootstrap_capped": settings.get("ci_method") == "bootstrap" and options.ci_method == "wald",
    }
    colors = _fit_colors(fits, _resolve_colors(color_map_fn, group_col, fits), models)
    return fit_entries(fits, context, colors, run_id, keep_points=len(frame) <= TIME_POINTS_KEEP)


def track_param_values(fits: list[CurveFit] | None, key: str) -> list[float]:
    """The finite values of one :data:`TRACK_PARAMS` key (``<model>:<name>``) over converged per-track fits."""
    model, _, name = key.partition(":")
    out = []
    for fit in fits or []:
        if fit.model != model or not fit.ok:
            continue
        if name in fit.params:
            value = fit.params[name]
        elif name in fit.derived:
            value = fit.derived[name]
        else:
            value = getattr(fit, name, math.nan) if name in ("r2", "adj_r2", "rmse") else math.nan
        if isinstance(value, (int, float)) and math.isfinite(value):
            out.append(float(value))
    return out


def dose_fits_for_chart(fits: list[dict] | None, chart_context: dict | None) -> list[dict]:
    """The stored dose-response fits a dose_response chart draws (pure).

    For a chart builder that draws its own curves (e.g. ``track_plots.build_dose_response``)
    instead of :func:`_overlay_fits`: the converged, current (:func:`fits_for_context`),
    drawn (:func:`style_fit_entries`) dose fits of the chart's dose column and readout
    (:func:`_drawable_on`); ``x_curve`` is in the dose unit on a log grid (positive doses
    only), coloured by ``context['line_color']``.
    """
    if (chart_context or {}).get("chart_type") != DOSE_CHART_TYPE:
        return []
    return [
        f
        for f in fits_for_context(fits, chart_context)
        if not f.get("error")
        and f.get("ok")
        and (f.get("context") or {}).get("mode") == DOSE_RESPONSE_MODE
        and (f.get("context") or {}).get("draw")
        and _drawable_on(f.get("context") or {}, chart_context or {})
    ]


def _sig(value: Any) -> Any:
    if isinstance(value, float) and math.isfinite(value):
        return float(f"{value:.{_SIG_DIGITS}g}")
    return value


def _fit_colors(fits: list[CurveFit], color_map: dict[str, str], models: list[str]) -> list[str]:
    """One line colour per fit: the group's chart colour, or one per model when pooled."""
    order = {name: i for i, name in enumerate(models)}
    spare: dict[str, str] = {}
    colors = []
    for fit in fits:
        if fit.group is None:
            colors.append(POOLED_COLORS[order.get(fit.model, 0) % len(POOLED_COLORS)])
        elif fit.group == _MISSING_GROUP:
            colors.append(color_map.get(fit.group, _MISSING_COLOR))
        elif fit.group in color_map:
            colors.append(color_map[fit.group])
        else:
            colors.append(spare.setdefault(fit.group, _PALETTE[len(spare) % len(_PALETTE)]))
    return colors


def fit_entries(
    fits: list[CurveFit],
    context: dict,
    colors: list[str],
    run_id: str,
    *,
    keep_points: bool = False,
) -> list[dict]:
    """The slim, JSON-safe store entries of a fit run (pure).

    Each entry is ``CurveFit.to_dict()`` without the covariance, the excluded
    positions and (unless ``keep_points``, used for small aggregated fits) the
    fitted points, with curves rounded to 6 significant digits: the chart reads
    the store on every render. ``context`` gets the line colour, the run id and
    the fit's position in the run, which :func:`fit_run` resolves to the full fit.
    """
    out = []
    for i, (fit, color) in enumerate(zip(fits, colors, strict=True)):
        entry = fit.to_dict()
        entry.pop("cov", None)
        entry.pop("excluded", None)
        if not keep_points:
            for key in ("x_used", "y_used", "residuals"):
                entry.pop(key, None)
        for key in ("x_curve", "y_curve", "band_low", "band_high"):
            entry[key] = [_sig(v) for v in entry.get(key) or []]
        entry["context"] = {**context, "line_color": color, "run": run_id, "index": i}
        out.append(entry)
    return out


def fit_run(run_id: str | None) -> list[CurveFit] | None:
    """The full CurveFits of a fit run (fitted points, residuals), or ``None`` once forgotten."""
    return _recall(_FIT_RUNS, run_id)


def _resolve_colors(color_map_fn, color_col: str | None, fits: list[CurveFit]) -> dict[str, str]:
    if not color_col:
        return {}
    if color_col == "track_id":
        ids = []
        for fit in fits:
            try:
                ids.append(int(float(fit.group)))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
        return make_track_color_map(ids)
    return color_map_fn(color_col) if color_map_fn else {}


def fit_request(
    store,
    color_map_fn,
    settings: dict,
    retained: dict | None,
    chart_context: dict | None,
    x_units: str | None = None,
    interval_min: float | None = None,
    project_root: str | None = None,
) -> list[dict]:
    """Run one fit request against the chart's current view; returns store entries.

    Dose-response and Time course requests go to :func:`dose_response_fit` and
    :func:`time_course_fit`. Every refusal comes back as a single
    ``{"error", "context"}`` entry naming what to change: a chart without a
    numeric X, more than one Y, an empty or out-of-date selection, a Color by that
    changed since the selection, no Color by for a per-group fit, too many groups,
    or no model chosen.
    """
    from bfs2.analytics.curve_fits import fit_groups

    settings = dict(settings)
    if settings.get("mode") == DOSE_RESPONSE_MODE:
        return dose_response_fit(store, color_map_fn, settings, chart_context, project_root)
    if settings.get("mode") == TIME_COURSE_MODE:
        return time_course_fit(store, color_map_fn, settings, chart_context, x_units, interval_min)
    if not settings.get("models"):
        return _error("Pick at least one model, then fit.", chart_context)
    if (chart_context or {}).get("chart_type") == POPULATION_CHART_TYPE:
        return _error(
            "On the population chart, fit with Time course mode (objects or median Y per frame).", chart_context
        )
    problem = fit_view_problem(chart_context)
    if problem:
        return _error(problem, chart_context)
    chart_context = dict(chart_context or {})
    x_field, y_field = chart_context.get("x"), chart_context["y"][0]
    grouped = settings.get("group") == "color"
    color_col = chart_context.get("color") if grouped else None
    if grouped and not color_col:
        return _error("Per colour group needs a Color by column on the chart: pick one, or fit Pooled.", chart_context)
    scale = x_units_scale(x_units, interval_min) if x_field == "timepoint" else 1.0
    truncated = False
    if settings.get("points") == "selection":
        problem = fit_selection_problem(chart_context, retained)
        if problem:
            return _error(problem, chart_context)
        if not (retained or {}).get("ys"):
            return _error("Box/lasso-select points first (or choose All filtered objects), then fit.", chart_context)
        selected_color = ((retained or {}).get("context") or {}).get("color")
        if grouped and selected_color != color_col:
            return _error(
                "The selected points were coloured by another column (Color by changed): select them again, then fit.",
                chart_context,
            )
        frame = selection_frame(retained, x_field, scale)
        source = "selected points"
    else:
        spec = filter_spec_for_key(chart_context.get("filters"))
        if spec is None and chart_context.get("filters"):
            return _error(
                "The chart's filters are not known yet: wait for the chart to redraw, then fit.", chart_context
            )
        frame, truncated = store_frame(
            store, chart_context.get("scene"), spec, str(x_field), y_field, color_col, scale, ALL_POINTS_LIMIT
        )
        source = "filtered objects"
    n_points = len(frame)
    if not grouped:
        frame = frame.assign(group=None)
    aggregate = settings.get("aggregate", "none")
    frame = aggregate_points(frame, aggregate)
    n_groups = int(frame["group"].nunique(dropna=False)) if grouped else 1
    if grouped and n_groups > MAX_FIT_GROUPS:
        return _error(
            f"Color by '{color_col}' splits these points into {n_groups} groups; per-group fits take at most "
            f"{MAX_FIT_GROUPS}. Colour by a class column, filter, or fit Pooled.",
            chart_context,
        )
    models = list(settings["models"])
    options = fit_options(settings, n_groups * len(models))
    t0 = time.perf_counter()
    fits = fit_groups(frame, "x", "y", "group" if grouped else None, models, options=options)
    seconds = time.perf_counter() - t0
    run_id = uuid.uuid4().hex[:12]
    _remember(_FIT_RUNS, run_id, fits, _FIT_RUNS_MAX)
    if retained and settings.get("points") == "selection":
        _remember(_FIT_SELECTIONS, run_id, retained, _FIT_RUNS_MAX)
    x_time_unit = x_units_to_chart(x_units)[1]
    x_unit = x_time_unit if x_field == "timepoint" and chart_interval_min(x_units, interval_min) else None
    y_values = frame["y"].dropna()
    context = {
        **chart_context,
        "group_by": color_col,
        "request": settings,
        "aggregate": aggregate,
        "source": source,
        "n_points": n_points,
        "truncated": truncated,
        "seconds": round(seconds, 3),
        "x_unit": x_unit,
        "y_unit": "objects" if aggregate == "count" else (y_unit_for_column(y_field) or None),
        "y_span": [float(y_values.min()), float(y_values.max())] if len(y_values) else None,
        "bootstrap_capped": settings.get("ci_method") == "bootstrap" and options.ci_method == "wald",
    }
    colors = _fit_colors(fits, _resolve_colors(color_map_fn, color_col, fits), models)
    return fit_entries(fits, context, colors, run_id, keep_points=aggregate != "none")


def style_fit_entries(entries: list[dict] | None, *, best_only: bool = True, bands: bool = True) -> list[dict]:
    """Decide how each fit is drawn: ``context["draw"]`` and ``context["band"]`` (pure).

    The best model of each group by AICc is solid; the other converged models are
    dashed, or hidden when ``best_only`` unless the group has no best fit (e.g. a
    single model on too few points to rank); LOWESS is always dotted. A band is
    drawn for each solid or dashed fit when ``bands`` is on.
    """
    entries = [e for e in entries or [] if isinstance(e, dict)]
    has_best = {e.get("group") for e in entries if e.get("ok") and e.get("best")}
    out = []
    for entry in entries:
        if entry.get("error"):
            out.append(entry)
            continue
        if not entry.get("ok"):
            draw = ""
        elif entry.get("model") == "lowess":
            draw = "dot"
        elif entry.get("best"):
            draw = "solid"
        elif not best_only or entry.get("group") not in has_best:
            draw = "dash"
        else:
            draw = ""
        context = {**(entry.get("context") or {}), "draw": draw, "band": bool(bands) and draw in ("solid", "dash")}
        out.append({**entry, "context": context})
    return out


# --------------------------------------------------------------------------
# Labels, overlay, table, residuals
# --------------------------------------------------------------------------


def _num(value: Any) -> str:
    return f"{value:.3g}" if isinstance(value, (int, float)) and math.isfinite(value) else "—"


def _interval(low: Any, high: Any) -> str:
    if isinstance(low, (int, float)) and isinstance(high, (int, float)) and math.isfinite(low) and math.isfinite(high):
        return f" [{low:.3g}–{high:.3g}]"
    return ""


def _with_unit(text: str, unit: str) -> str:
    return f"{text} {unit}" if unit else text


# The headline value of each model: (where, name, label). "derived" values carry
# their own CI keys (<name>_ci_low/high); parameters use ci_low/ci_high.
_KEY_VALUES: dict[str, tuple[tuple[str, str, str], ...]] = {
    "constant": (("params", "c", "c"),),
    "linear": (("params", "slope", "slope"),),
    "power": (("params", "b", "exponent"),),
    "log_linear": (("params", "b", "per decade"),),
    "exponential": (("derived", "doubling_time", "doubling"), ("derived", "half_time", "half-time")),
    "exp_plateau": (("params", "plateau", "plateau"),),
    "michaelis_menten": (("params", "km", "Km"),),
    "hill4": (("derived", "ec50", "EC50"),),
    "hill3": (("derived", "ec50", "EC50"),),
    "hill5": (("derived", "ec50", "EC50"),),
    "boltzmann": (("params", "v50", "V50"),),
    "logistic_growth": (("derived", "doubling_time", "doubling"),),
    "gompertz": (("params", "mu", "max rate"),),
}


def _key_value(entry: dict) -> str:
    """The model's headline value with its CI, e.g. ``EC50 0.3 [0.24–0.36]`` (``""`` when none)."""
    context = entry.get("context") or {}
    model = str(entry.get("model"))
    for where, name, label in _KEY_VALUES.get(model, ()):
        if label == "EC50":
            from bfs2.analytics.curve_fit_export import _ec50_kind

            # IC50 for a falling response, by the curve's direction (hill x (top - bottom)),
            # exactly as the results table and the report name it.
            fit = _curve_fit({k: entry[k] for k in ("model", "params", "derived") if k in entry})
            label = _ec50_kind(fit) or label
        source = entry.get(where) or {}
        value = source.get(name)
        if where == "derived" and name not in source:
            continue
        if where == "derived":
            low, high = source.get(f"{name}_ci_low"), source.get(f"{name}_ci_high")
        else:
            low, high = (entry.get("ci_low") or {}).get(name), (entry.get("ci_high") or {}).get(name)
        if value is None and "no_dose_effect" in (entry.get("flags") or []):
            return f"{label} — (no effect)"
        unit = param_unit(name, model, context.get("y_unit"), context.get("x_unit"))
        return _with_unit(f"{label} {_num(value)}{_interval(low, high)}", unit)
    return ""


def fit_label(entry: dict) -> str:
    """Full label of a fit: model, group and headline value, e.g. ``4PL (Hill) · G1 · EC50 0.3 [0.24–0.36]``."""
    from bfs2.analytics.curve_fits import MODELS

    model = str(entry.get("model"))
    parts = [MODELS[model].label if model in MODELS else model]
    if entry.get("group") is not None:
        parts.append(str(entry["group"]))
    key = _key_value(entry)
    if key:
        parts.append(key)
    elif isinstance(entry.get("r2"), (int, float)) and math.isfinite(entry["r2"]):
        parts.append(f"R² {entry['r2']:.3f}")
    return " · ".join(parts)


def _legend_name(entry: dict) -> str:
    """Short legend text of a drawn fit (``fit · 4PL · G1``): the chart's own legend shares the space."""
    from bfs2.analytics.curve_fits import MODELS

    model = str(entry.get("model"))
    short = {"poly2": "Poly2", "poly3": "Poly3"}.get(model) or (
        MODELS[model].label.split(" (")[0] if model in MODELS else model
    )
    group = entry.get("group")
    return f"fit · {short}" + (f" · {group}" if group is not None else "")


def _rgba(color: str, alpha: float) -> str:
    """``#rrggbb`` -> ``rgba(r,g,b,alpha)``; any other colour string is returned unchanged."""
    if isinstance(color, str) and len(color) == 7 and color.startswith("#"):
        r, g, b = (int(color[i : i + 2], 16) for i in (1, 3, 5))
        return f"rgba({r},{g},{b},{alpha})"
    return color


def _finite(values: list) -> bool:
    return bool(values) and all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def _band_limits(context: dict) -> tuple[float, float]:
    """The y window a band is clipped to: the fitted data's range plus 10% either side.

    A poorly determined fit (no effect, a plateau never reached) has a band many
    times the data's range; drawn whole it would stretch the chart's Y axis the
    way a stale fit once did. The table still reports the full intervals.
    """
    span = context.get("y_span")
    if not span or not _finite(list(span)):
        return -math.inf, math.inf
    lo, hi = float(span[0]), float(span[1])
    pad = BAND_PAD * ((hi - lo) or abs(hi) or 1.0)
    return lo - pad, hi + pad


def _annotation_text(entries: list[dict]) -> str:
    from bfs2.analytics.curve_fits import MODELS

    blocks = []
    for entry in entries:
        context = entry.get("context") or {}
        model = str(entry.get("model"))
        lines = [f"<b>{fit_label(entry)}</b>"]
        if model in MODELS:
            lines.append(MODELS[model].equation)
        params = [
            _with_unit(f"{name}={_num(value)}", param_unit(name, model, context.get("y_unit"), context.get("x_unit")))
            for name, value in (entry.get("params") or {}).items()
        ]
        if params:
            lines.append(", ".join(params))
        r2 = entry.get("r2")
        if isinstance(r2, (int, float)) and math.isfinite(r2):
            lines.append(f"R²={r2:.4f}  n={entry.get('n')}")
        blocks.append("<br>".join(lines))
    return "<br><br>".join(blocks)


def _dose_readout_is_charted(request: dict | None) -> bool:
    """Whether a dose fit's readout is what the dose_response chart plots: the median Y per well, unnormalised."""
    from bfs2.analytics.dose_response import VIEW_READOUT

    request = request or {}
    normalised = request.get("dose_normalization") not in (None, "none")
    return request.get("dose_readout", VIEW_READOUT) == VIEW_READOUT and not normalised


def _drawable_on(fit_ctx: dict, chart_ctx: dict) -> bool:
    """Whether a current fit can be drawn on the chart: a dose fit only on a dose_response
    chart (log dose axis) of its own dose column and readout (:func:`_dose_readout_is_charted`;
    a percent or count curve on the median axis would be drawn on the wrong scale), a
    time-course fit only on a chart over time, a selection fit always (its context already
    pins the chart)."""
    mode = fit_ctx.get("mode") or SELECTION_MODE
    if mode == DOSE_RESPONSE_MODE:
        return (
            chart_ctx.get("chart_type") == DOSE_CHART_TYPE
            and fit_ctx.get("x") == chart_ctx.get("x")
            and _dose_readout_is_charted(fit_ctx.get("request"))
        )
    if mode == TIME_COURSE_MODE:
        return chart_ctx.get("x") == "timepoint" and chart_ctx.get("chart_type") in TIME_CHART_TYPES
    return True


def _overlay_fits(fig, fits, context) -> None:
    """Draw the stored fits that belong to this chart's ``context`` on ``fig`` in place.

    Each drawn fit (:func:`style_fit_entries`) is one line in its colour (best
    solid, others dashed, LOWESS dotted) with its confidence band at 15% opacity
    behind it. An aggregated fit also draws the points it was fitted on (tagged
    :data:`FIT_POINT_TAG` so a later lasso skips them), and a count per X goes on
    a secondary Y axis, since counts do not share the chart's Y scale. With at
    most two drawn fits their equations and parameters go in one corner box; with
    more, the results table carries them. The overlays carry no track customdata
    and no hover, so clicks, hover metadata and selections are untouched.
    """
    import plotly.graph_objects as go

    drawn = [
        f
        for f in fits_for_context(fits, context)
        if not f.get("error")
        and f.get("ok")
        and (f.get("context") or {}).get("draw")
        and _drawable_on(f.get("context") or {}, context or {})
    ]
    if not drawn:
        return
    secondary = False
    points_done: set[tuple] = set()
    population = (context or {}).get("chart_type") == POPULATION_CHART_TYPE
    # Counts get an axis of their own, read off the figure: the population chart's
    # objects-per-frame axis (y2 beside a median Y, else the left axis), on any other
    # chart y2, or y3 when the chart's second Y feature (a dual-axis chart) holds y2.
    chart_y2 = any(getattr(trace, "yaxis", None) == "y2" for trace in fig.data)
    count_axis = ("y2" if chart_y2 else None) if population else ("y3" if chart_y2 else "y2")
    for entry in drawn:
        ctx_ = entry.get("context") or {}
        color = ctx_.get("line_color") or POOLED_COLORS[0]
        on_count_axis = ctx_.get("aggregate") == "count" and count_axis is not None
        secondary = secondary or on_count_axis
        axis = {"yaxis": count_axis} if on_count_axis else {}
        label = _legend_name(entry)
        xs, ys = entry.get("x_curve") or [], entry.get("y_curve") or []
        low, high = entry.get("band_low") or [], entry.get("band_high") or []
        if ctx_.get("band") and _finite(low) and _finite(high) and len(low) == len(high) == len(xs):
            lo, hi = _band_limits(ctx_)
            fig.add_trace(
                go.Scatter(
                    x=list(xs) + list(xs)[::-1],
                    y=[min(max(v, lo), hi) for v in high] + [min(max(v, lo), hi) for v in low][::-1],
                    fill="toself",
                    fillcolor=_rgba(color, 0.15),
                    line={"width": 0},
                    mode="lines",
                    name=label.replace("fit · ", "fit band · ", 1),
                    hoverinfo="skip",
                    showlegend=False,
                    **axis,
                )
            )
        point_key = (ctx_.get("run"), entry.get("group"))
        # The population chart already draws the per-frame points a time-course fit used.
        own_points = not population or ctx_.get("mode") != TIME_COURSE_MODE
        if (
            own_points
            and ctx_.get("aggregate", "none") != "none"
            and point_key not in points_done
            and entry.get("x_used")
        ):
            points_done.add(point_key)
            n = len(entry["x_used"])
            fig.add_trace(
                go.Scatter(
                    x=entry["x_used"],
                    y=entry.get("y_used") or [],
                    mode="markers",
                    marker={"color": color, "size": 7, "symbol": "diamond", "line": {"width": 1, "color": "#0f1117"}},
                    name=f"fit points · {entry.get('group') or ctx_.get('aggregate')}",
                    customdata=[[None, None, FIT_POINT_TAG, None]] * n,
                    hoverinfo="skip",
                    showlegend=False,
                    **axis,
                )
            )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                name=label,
                line={"color": color, "width": 2.5 if ctx_.get("draw") == "solid" else 2, "dash": ctx_.get("draw")},
                hoverinfo="skip",
                showlegend=len(drawn) <= LEGEND_MAX_FITS,
                **axis,
            )
        )
    if secondary and not population:  # the population chart has its objects-per-frame axis already
        aggregate_x = (drawn[0].get("context") or {}).get("x") or "x"
        count_layout = {
            "title": f"objects per {aggregate_x}",
            "overlaying": "y",
            "side": "right",
            "showgrid": False,
            "automargin": True,
        }
        if count_axis == "y3":  # beside the second Y feature's axis, not on top of it
            count_layout.update(anchor="free", position=1.0)
            fig.update_layout(xaxis={"domain": [0.0, 0.9]})
        fig.update_layout({f"yaxis{str(count_axis)[1:]}": count_layout})
    annotated = [e for e in drawn if e.get("model") != "lowess"]
    if 0 < len(annotated) <= 2:
        fig.add_annotation(
            name="fit-stats",
            text=_annotation_text(annotated),
            xref="paper",
            yref="paper",
            x=0.01,
            y=0.99,
            xanchor="left",
            yanchor="top",
            showarrow=False,
            align="left",
            font={"size": 11},
            bgcolor="rgba(15,17,23,0.75)",
            bordercolor=(annotated[0].get("context") or {}).get("line_color") or POOLED_COLORS[0],
            borderwidth=1,
            borderpad=4,
        )
    # On a WebGL figure an SVG curve would sit under the data canvas.
    from bfs2.analytics.fast_traces import promote_overlays_to_webgl

    promote_overlays_to_webgl(fig)


def _curve_fit(entry: dict) -> CurveFit:
    from bfs2.analytics.curve_fits import CurveFit

    return CurveFit.from_dict(entry)


def fit_table_rows(entries: list[dict] | None) -> list[dict]:
    """One row per fit (group x model) for the results table (pure).

    Each row has the group, model label, n, the headline value, every parameter
    with its CI and unit, R², AICc, ΔAICc, Akaike weight, p(effect), the flags
    with their plain-language explanations, the failure message, ``best`` and
    the line colour.
    """
    from bfs2.analytics.curve_fits import MODELS, explain_flags

    rows = []
    for entry in entries or []:
        if not isinstance(entry, dict) or entry.get("error") or "track_fits" in entry:
            continue
        context = entry.get("context") or {}
        model = str(entry.get("model"))
        low, high = entry.get("ci_low") or {}, entry.get("ci_high") or {}
        params = [
            _with_unit(
                f"{name} {_num(value)}{_interval(low.get(name), high.get(name))}",
                param_unit(name, model, context.get("y_unit"), context.get("x_unit")),
            )
            for name, value in (entry.get("params") or {}).items()
        ]
        flags = list(entry.get("flags") or [])
        sentences = list(zip(flags, explain_flags(_curve_fit(entry)), strict=True)) if flags else []
        rows.append(
            {
                "group": "" if entry.get("group") is None else str(entry["group"]),
                "model": model,
                "label": MODELS[model].label if model in MODELS else model,
                "ok": bool(entry.get("ok")),
                "best": bool(entry.get("best")),
                "n": entry.get("n"),
                "key": _key_value(entry),
                "params": "; ".join(params),
                "r2": entry.get("r2"),
                "aicc": entry.get("aicc"),
                "delta_aicc": entry.get("delta_aicc"),
                "akaike_weight": entry.get("akaike_weight"),
                "p_vs_constant": entry.get("p_vs_constant"),
                "flags": sentences,
                "message": entry.get("message") or "",
                "color": context.get("line_color"),
            }
        )
    return rows


def fit_status_text(entries: list[dict] | None, mode: str | None = SELECTION_MODE) -> str:
    """The one-line status under the fit controls (pure).

    The ``mode``'s hint with no fits, the latest error (plus "the previous fits stay
    drawn" when some are), or a summary: how many models were fitted to how many
    points (wells, frames, tracks) in how many groups and seconds, the best model of
    each group and, for a dose-response run, its warnings (wells without a dose,
    dose confounded with a batch).
    """
    entries = [e for e in entries or [] if isinstance(e, dict)]
    if not entries:
        return _MODE_HINTS.get(str(mode), _HINT)
    fits = [e for e in entries if not e.get("error")]
    errors = [str(e["error"]) for e in entries if e.get("error")]
    if errors and (not fits or entries[-1].get("error")):
        return errors[-1] + (" The previous fits stay drawn." if fits else "")
    context = fits[0].get("context") or {}
    if "track_fits" in fits[0]:
        return _track_status_text(fits[0])
    request = context.get("request") or {}
    models = len(request.get("models") or {e.get("model") for e in fits})
    groups = list(dict.fromkeys(e.get("group") for e in fits))
    aggregate = context.get("aggregate", "none")
    per = "frame" if context.get("mode") == TIME_COURSE_MODE else "X"
    reduced = {"count": f", counted per {per}", "median": f", median per {per}", "mean": f", mean per {per}"}.get(
        aggregate, ""
    )
    grouping = f" in {len(groups)} group(s)" if groups != [None] else ""
    if context.get("mode") == DOSE_RESPONSE_MODE:
        where = f" of every scene (dose: {context.get('x')}{', ' + str(context['x_unit']) if context.get('x_unit') else ''})"
    else:
        where = ""
    text = (
        f"Fitted {models} model(s) to {context.get('n_points', '?')} {context.get('source', 'points')}{where}"
        f"{reduced}{grouping} in {context.get('seconds', 0):.2f} s."
    )
    if context.get("truncated"):
        text += f" Only the first {ALL_POINTS_LIMIT:,} objects were read."
    if context.get("bootstrap_capped"):
        text += f" Wald CIs: bootstrap is limited to {BOOTSTRAP_MAX_FITS} fits."
    best = [e for e in fits if e.get("best")]
    if best:
        from bfs2.analytics.curve_fits import MODELS

        named = [
            (f"{e['group']}: " if e.get("group") is not None else "")
            + (MODELS[e["model"]].label if e.get("model") in MODELS else str(e.get("model")))
            for e in best[:6]
        ]
        more = f" (+{len(best) - 6} more)" if len(best) > 6 else ""
        text += " Best by AICc: " + ", ".join(named) + more + "."
    failed = [e for e in fits if not e.get("ok")]
    if failed:
        text += f" {len(failed)} fit(s) did not converge or had too few points; see the table."
    for note in (context.get("notes") or [])[:3]:
        text += f" {note}"
    if context.get("mode") == DOSE_RESPONSE_MODE and not _dose_readout_is_charted(request):
        text += (
            " The dose_response chart plots the median Y per well, so these curves are not drawn on it; "
            "the table has every fit."
        )
    elif context.get("mode") == DOSE_RESPONSE_MODE and context.get("chart_type") != DOSE_CHART_TYPE:
        text += " The curves are drawn on a dose_response chart; the table has every fit."
    return text


def _track_status_text(entry: dict) -> str:
    """The status line of a per-track run: tracks fitted, skipped, best models and the median parameters."""
    summary = entry.get("track_fits") or {}
    context = entry.get("context") or {}
    best = ", ".join(f"{_model_label(m)} {n}" for m, n in sorted((summary.get("best") or {}).items()))
    text = (
        f"Fitted {len(summary.get('models') or [])} model(s) to {summary.get('n_tracks', 0)} tracks with at least "
        f"{summary.get('min_points')} points ({summary.get('n_skipped', 0)} shorter left out) in "
        f"{context.get('seconds', 0):.2f} s."
    )
    if context.get("truncated"):
        text += f" Only the first {ALL_POINTS_LIMIT:,} objects were read."
    if context.get("bootstrap_capped"):
        text += f" Wald CIs: bootstrap is limited to {BOOTSTRAP_MAX_FITS} fits."
    if best:
        text += f" Best by AICc per track: {best}."
    labels = dict(TRACK_PARAMS)
    medians = [
        _with_unit(
            f"{labels[key]} {_num(value)}",
            param_unit(key.partition(":")[2], key.partition(":")[0], context.get("y_unit"), context.get("x_unit")),
        )
        for key, value in (summary.get("medians") or {}).items()
        if not key.endswith(":r2")
    ]
    if medians:
        text += " Median per track: " + "; ".join(medians) + "."
    return text


def _model_label(model: str) -> str:
    from bfs2.analytics.curve_fits import MODELS

    return MODELS[model].label if model in MODELS else str(model)


def residual_figure(entries: list[dict] | None):
    """Residuals against x for each drawn fit, in its colour, around a zero line."""
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=240,
        margin={"l": 56, "r": 16, "t": 28, "b": 40},
        title={"text": "Residuals (y − fitted)", "font": {"size": 13}},
        showlegend=True,
        legend={"bgcolor": "rgba(0,0,0,0)", "font": {"size": 10}},
    )
    drawn = [
        e
        for e in entries or []
        if isinstance(e, dict) and not e.get("error") and e.get("ok") and (e.get("context") or {}).get("draw")
    ]
    missing = False
    for entry in drawn:
        context = entry.get("context") or {}
        full = fit_run(context.get("run"))
        index = context.get("index")
        fit = full[index] if full is not None and isinstance(index, int) and index < len(full) else None
        if fit is None:
            missing = True
            continue
        trace = go.Scattergl if len(fit.residuals) > 5000 else go.Scatter
        fig.add_trace(
            trace(
                x=fit.x_used,
                y=fit.residuals,
                mode="markers",
                marker={"color": context.get("line_color"), "size": 4, "opacity": 0.7},
                name=fit_label(entry),
            )
        )
    fig.add_hline(y=0, line={"color": "#9aa0a8", "width": 1, "dash": "dot"})
    if drawn:
        fig.update_xaxes(title=(drawn[0].get("context") or {}).get("x") or "x")
    if missing:
        fig.add_annotation(
            text="The fitted points are no longer in memory: press Fit to see residuals.",
            showarrow=False,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
        )
    return fig


def _track_sort_key(fit: CurveFit) -> tuple:
    scene, _, track = str(fit.group).rpartition(":")
    try:
        return scene, int(track), fit.model
    except ValueError:
        return scene, math.inf, str(fit.group), fit.model


def track_fit_rows(fits: list[CurveFit] | None, context: dict | None, limit: int = TABLE_MAX_ROWS) -> list[dict]:
    """One row per track and model of a per-track run, in track order, at most ``limit`` (pure).

    Each row has the track, model label, n, the headline value with its CI and
    unit (slope, doubling or half time), R², AICc, ``best`` and the flags.
    """
    context = context or {}
    units = {"x_unit": context.get("x_unit"), "y_unit": context.get("y_unit")}
    rows = []
    for fit in sorted(fits or [], key=_track_sort_key)[:limit]:
        entry = {
            "model": fit.model,
            "params": fit.params,
            "derived": fit.derived,
            "ci_low": fit.ci_low,
            "ci_high": fit.ci_high,
            "flags": fit.flags,
            "context": units,
        }
        rows.append(
            {
                "track": str(fit.group),
                "model": fit.model,
                "label": _model_label(fit.model),
                "ok": fit.ok,
                "best": fit.best,
                "n": fit.n,
                "key": _key_value(entry) if fit.ok else fit.message,
                "r2": fit.r2,
                "aicc": fit.aicc,
                "flags": list(fit.flags),
            }
        )
    return rows


def track_histogram_figure(fits: list[CurveFit] | None, key: str, context: dict | None = None):
    """Histogram of one per-track parameter (:data:`TRACK_PARAMS` key) with its median marked."""
    import plotly.graph_objects as go

    context = context or {}
    labels = dict(TRACK_PARAMS)
    model, _, name = key.partition(":")
    values = track_param_values(fits, key)
    unit = param_unit(name, model, context.get("y_unit"), context.get("x_unit")) if name != "r2" else ""
    fig = go.Figure()
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=240,
        margin={"l": 56, "r": 16, "t": 32, "b": 40},
        showlegend=False,
        bargap=0.05,
    )
    title = labels.get(key, key)
    if not values:
        fig.add_annotation(
            text=f"No converged {_model_label(model)} fits: add that model, then Fit.",
            showarrow=False,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
        )
        fig.update_layout(title={"text": f"{title} per track", "font": {"size": 13}})
        return fig
    median = statistics.median(values)
    fig.add_trace(go.Histogram(x=values, marker={"color": "#4dabf7"}, name=title))
    fig.add_vline(x=median, line={"color": "#f5a623", "width": 2, "dash": "dash"})
    fig.update_xaxes(title=_with_unit(title, f"({unit})" if unit else ""))
    fig.update_yaxes(title="tracks")
    fig.update_layout(
        title={
            "text": f"{title} per track (n={len(values)}, median {_num(median)}{' ' + unit if unit else ''})",
            "font": {"size": 13},
        }
    )
    return fig


def _track_table(rows: list[dict], total: int):
    """The per-track results as a compact Mantine table (first rows only; Export has them all)."""
    import dash_mantine_components as dmc

    def _fmt(value: Any, spec: str) -> str:
        return format(value, spec) if isinstance(value, (int, float)) and math.isfinite(value) else "—"

    head = dmc.TableThead(
        dmc.TableTr([dmc.TableTh(h) for h in ("Track", "Model", "n", "Headline", "R²", "AICc", "Flags")])
    )
    body = [
        dmc.TableTr(
            [
                dmc.TableTd(row["track"]),
                dmc.TableTd(row["label"] + (" ★" if row["best"] else "")),
                dmc.TableTd(str(row["n"])),
                dmc.TableTd(row["key"]),
                dmc.TableTd(_fmt(row["r2"], ".3f")),
                dmc.TableTd(_fmt(row["aicc"], ".1f")),
                dmc.TableTd(", ".join(f.partition(":")[0] for f in row["flags"])),
            ],
            style={"background": "var(--mantine-color-blue-light)"} if row["best"] else None,
        )
        for row in rows
    ]
    table = dmc.Table([head, dmc.TableTbody(body)], striped=True, highlightOnHover=True, withTableBorder=True, fz="xs")
    note = []
    if total > len(rows):
        note = [
            dmc.Text(f"First {len(rows)} of {total} track fits; Export or CSV has them all.", size="xs", c="dimmed")
        ]
    return [dmc.ScrollArea(table, h=min(60 + 30 * len(body), 320), type="auto"), *note]


def _results_table(rows: list[dict]):
    """The results as a Mantine table (follows the light/dark scheme), best rows highlighted."""
    import dash_mantine_components as dmc
    from dash import html

    def _fmt(value: Any, spec: str = ".4g") -> str:
        return format(value, spec) if isinstance(value, (int, float)) and math.isfinite(value) else "—"

    columns = ("Group", "Model", "n", "Headline", "Parameters (CI)", "R²", "AICc", "ΔAICc", "Weight", "p(effect)")
    head = dmc.TableThead(dmc.TableTr([dmc.TableTh(h) for h in (*columns, "Flags")]))
    body = []
    for row in rows[:TABLE_MAX_ROWS]:
        badges = [
            dmc.Tooltip(
                dmc.Badge(code.partition(":")[0], size="xs", color="yellow", variant="light"),
                label=sentence,
                multiline=True,
                w=320,
            )
            for code, sentence in row["flags"]
        ]
        group_cell = dmc.Group(
            [
                html.Span(
                    style={
                        "display": "inline-block",
                        "width": 10,
                        "height": 10,
                        "borderRadius": 2,
                        "background": row["color"] or POOLED_COLORS[0],
                    }
                ),
                dmc.Text(row["group"] or "(pooled)", size="xs"),
            ],
            gap=6,
            wrap="nowrap",
        )
        detail = row["params"] if row["ok"] else dmc.Text(row["message"], size="xs", c="red")
        body.append(
            dmc.TableTr(
                [
                    dmc.TableTd(group_cell),
                    dmc.TableTd(row["label"] + (" ★" if row["best"] else "")),
                    dmc.TableTd(str(row["n"])),
                    dmc.TableTd(row["key"]),
                    dmc.TableTd(detail),
                    dmc.TableTd(_fmt(row["r2"], ".3f")),
                    dmc.TableTd(_fmt(row["aicc"], ".1f")),
                    dmc.TableTd(_fmt(row["delta_aicc"], ".2f")),
                    dmc.TableTd(_fmt(row["akaike_weight"], ".2f")),
                    dmc.TableTd(_fmt(row["p_vs_constant"], ".2g")),
                    dmc.TableTd(dmc.Group(badges, gap=2) if badges else ""),
                ],
                style={"background": "var(--mantine-color-blue-light)"} if row["best"] else None,
            )
        )
    note = []
    if len(rows) > TABLE_MAX_ROWS:
        note = [dmc.Text(f"First {TABLE_MAX_ROWS} of {len(rows)} fits; Export has them all.", size="xs", c="dimmed")]
    table = dmc.Table(
        [head, dmc.TableTbody(body)],
        striped=True,
        highlightOnHover=True,
        withTableBorder=True,
        fz="xs",
        verticalSpacing=4,
    )
    return [dmc.ScrollArea(table, h=min(60 + 30 * len(body), 320), type="auto"), *note]


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------


def _full_fits(fits_only: list[dict]) -> list[CurveFit] | None:
    """The full CurveFits of the stored run (``None`` once the run left the server-side memory)."""
    return fit_run((fits_only[0].get("context") or {}).get("run")) if fits_only else None


def export_fit_results_csv(entries: list[dict] | None) -> tuple[str, str]:
    """The results table of the stored fits as CSV text, and its file name.

    One row per group (or track) x model with every parameter, its CI, AICc, R2,
    n and the flags (:func:`~bfs2.analytics.curve_fit_export.results_csv`); the
    dose unit is named for a dose-response run. Raises ``ValueError`` when there is
    nothing to export.
    """
    from datetime import datetime

    from bfs2.analytics.curve_fit_export import EXPORT_PREFIX, results_csv

    fits_only = [e for e in entries or [] if isinstance(e, dict) and not e.get("error")]
    if not fits_only:
        raise ValueError("There are no fits to export: fit some points first.")
    full = _full_fits(fits_only)
    if full is None:
        if "track_fits" in fits_only[0]:
            raise ValueError("The per-track fits are no longer in memory: press Fit, then export.")
        full = [_curve_fit({k: v for k, v in e.items() if k != "context"}) for e in fits_only]
    context = fits_only[0].get("context") or {}
    unit = context.get("x_unit") if context.get("mode") == DOSE_RESPONSE_MODE else None
    return results_csv(full, dose_unit=unit), f"{EXPORT_PREFIX}_{datetime.now():%Y%m%d_%H%M%S}_fits.csv"


def export_fit_entries(entries: list[dict] | None, project_root: str | None) -> tuple[FitExport, str]:
    """Build and write the curve-fit export of the stored run; returns it and the folder it went to.

    Files (:func:`~bfs2.analytics.curve_fit_export.build_fit_export`): README,
    fits.csv, points.csv with fitted values and residuals, a Prism XY table and
    settings.json. The full fits come from :func:`fit_run`; once forgotten the
    results are exported from the store alone, without the points. Raises
    ``ValueError`` when there is nothing to export.
    """
    from bfs2.analytics.curve_fit_export import build_fit_export, dose_response_export
    from bfs2.analytics.figure_export import default_export_dir

    fits_only = [e for e in entries or [] if isinstance(e, dict) and not e.get("error")]
    if not fits_only:
        raise ValueError("There are no fits to export: fit some points first.")
    context = fits_only[0].get("context") or {}
    dose_run = _recall(_DOSE_RUNS, context.get("run"))
    if dose_run is not None:
        result, request = dose_run
        export = dose_response_export(result, request)
        out_dir = default_export_dir(project_root or ".") / export.name
        export.write(out_dir)
        return export, str(out_dir)
    full = _full_fits(fits_only)
    notes = []
    if full is None:
        if "track_fits" in fits_only[0]:
            raise ValueError("The per-track fits are no longer in memory: press Fit, then export.")
        full = [_curve_fit({k: v for k, v in e.items() if k != "context"}) for e in fits_only]
        notes.append("The fitted points were no longer in memory, so this export has the results only.")
    x_name = str(context.get("x") or "x")
    y_name = str((context.get("y") or ["y"])[0])
    aggregate = context.get("aggregate", "none")
    if aggregate != "none":
        y_name = "count" if aggregate == "count" else f"{aggregate} {y_name}"
    request = dict(context.get("request") or {})
    if context.get("bootstrap_capped"):  # the README names the CI method that ran, not the one asked for
        request["ci_method"] = "wald"
    settings = {
        **request,
        "x": x_name,
        "y": y_name,
        "scene": context.get("scene"),
        "chart_type": context.get("chart_type"),
        "group_by": context.get("group_by"),
        "source": context.get("source"),
        "x_unit": context.get("x_unit"),
        "y_unit": context.get("y_unit"),
    }
    export = build_fit_export(
        full,
        x="x" if x_name == y_name else x_name,
        y=y_name,
        x_label=_with_unit(x_name, f"({context['x_unit']})" if context.get("x_unit") else ""),
        y_label=y_name,
        settings=settings,
        title=f"Curve fits: {y_name} vs {x_name}",
        notes=notes,
    )
    out_dir = default_export_dir(project_root or ".") / export.name
    export.write(out_dir)
    return export, str(out_dir)


# --------------------------------------------------------------------------
# Layout and callbacks
# --------------------------------------------------------------------------


def dose_select_data(columns: list[str]) -> list[dict]:
    """Select options for the dose column (pure)."""
    return [{"value": c, "label": c} for c in columns]


def dose_group_select_data(columns: list[str]) -> list[dict]:
    """Select options for the dose-response Group by: one curve, then each column (pure)."""
    return [{"value": _NONE_GROUP, "label": "(one curve)"}, *({"value": c, "label": c} for c in columns)]


def dose_group_choice(current: str | None, previous: list[dict] | None, groups: list[str]) -> str:
    """The dose-response Group by after the options are (re)read (pure).

    ``Metadata_Compound`` is chosen when it has just become available (the first
    read, or a plate map that added it), so compounds get a curve each by default;
    otherwise the user's choice is kept while it is still offered, else one curve.
    """
    before = {o.get("value") for o in previous or [] if isinstance(o, dict)}
    if PREFERRED_DOSE_GROUP in groups and PREFERRED_DOSE_GROUP not in before:
        return PREFERRED_DOSE_GROUP
    if current in groups or current == _NONE_GROUP:
        return str(current)
    return _NONE_GROUP


def _pick(current: Any, options: list[str], preferred: str | None) -> str | None:
    """Keep ``current`` when it is still offered, else ``preferred`` when offered, else the first option."""
    if current in options:
        return current
    if preferred in options:
        return preferred
    return options[0] if options else None


def components(vctx: ViewerContext) -> list:
    """The curve-fit card under the grid."""
    import dash_mantine_components as dmc
    from dash import dcc, html
    from dash_iconify import DashIconify

    timelapse = int(getattr(vctx.traits, "max_timepoints", 1) or 1) > 1
    header = dmc.Group(
        [
            dmc.Group(
                [
                    dmc.Text("Curve fit", fw=600),
                    dmc.SegmentedControl(
                        id="dv-fit-mode",
                        value=SELECTION_MODE,
                        size="xs",
                        data=fit_mode_options(False, timelapse),
                    ),
                ],
                gap="sm",
            ),
            dmc.Group(
                [
                    dmc.Button(
                        "Fit",
                        id="dv-fit-run",
                        n_clicks=0,
                        size="xs",
                        leftSection=DashIconify(icon="tabler:chart-dots-3"),
                    ),
                    dmc.Button("Clear fit", id="dv-fit-clear", n_clicks=0, size="xs", variant="subtle", color="gray"),
                    dmc.Button(
                        "CSV",
                        id="dv-fit-export-csv",
                        n_clicks=0,
                        size="xs",
                        variant="light",
                        leftSection=DashIconify(icon="tabler:table-export"),
                    ),
                    dmc.Button(
                        "Export",
                        id="dv-fit-export",
                        n_clicks=0,
                        size="xs",
                        variant="light",
                        leftSection=DashIconify(icon="tabler:file-zip"),
                    ),
                ],
                gap="xs",
            ),
        ],
        justify="space-between",
    )
    selection_fields = html.Div(
        dmc.Group(
            [
                _field(
                    "Points",
                    dmc.SegmentedControl(
                        id="dv-fit-points",
                        value="selection",
                        size="xs",
                        data=[
                            {"value": "selection", "label": "Selected"},
                            {"value": "all", "label": "All filtered objects"},
                        ],
                    ),
                ),
                _field(
                    "Reduce",
                    dmc.Select(
                        id="dv-fit-aggregate",
                        value="none",
                        size="xs",
                        w=150,
                        allowDeselect=False,
                        data=[
                            {"value": "none", "label": "Each point"},
                            {"value": "count", "label": "Count per X"},
                            {"value": "median", "label": "Median Y per X"},
                            {"value": "mean", "label": "Mean Y per X"},
                        ],
                    ),
                ),
                _field(
                    "Groups",
                    dmc.SegmentedControl(
                        id="dv-fit-group",
                        value="pooled",
                        size="xs",
                        data=[{"value": "pooled", "label": "Pooled"}, {"value": "color", "label": "Per colour group"}],
                    ),
                ),
            ],
            gap="md",
            align="flex-end",
        ),
        id="dv-fit-selection-row",
    )
    dose_fields = html.Div(
        dmc.Group(
            [
                _field(
                    "Dose column",
                    dmc.Select(
                        id="dv-fit-dose-column",
                        data=[],
                        value=None,
                        size="xs",
                        w=220,
                        allowDeselect=False,
                        placeholder="No dose column",
                    ),
                ),
                _field(
                    "Group by",
                    dmc.Select(
                        id="dv-fit-dose-group",
                        data=dose_group_select_data([]),
                        value=_NONE_GROUP,
                        size="xs",
                        w=200,
                        allowDeselect=False,
                    ),
                ),
                _field(
                    "Readout per well",
                    dmc.Select(
                        id="dv-fit-dose-readout",
                        value="median",
                        size="xs",
                        w=150,
                        allowDeselect=False,
                        data=[
                            {"value": "median", "label": "Median Y"},
                            {"value": "mean", "label": "Mean Y"},
                            {"value": "count", "label": "Objects"},
                        ],
                    ),
                ),
                _field(
                    "Normalise",
                    dmc.Select(
                        id="dv-fit-dose-norm",
                        value="none",
                        size="xs",
                        w=180,
                        allowDeselect=False,
                        data=[
                            {"value": "none", "label": "None"},
                            {"value": "percent_of_vehicle", "label": "% of vehicle"},
                            {"value": "percent_inhibition", "label": "% inhibition"},
                            {"value": "robust_z_vehicle", "label": "Robust z vs vehicle"},
                        ],
                    ),
                ),
                dmc.Switch(id="dv-fit-vehicle", label="Vehicle as zero-dose plateau", checked=True, size="xs"),
            ],
            gap="md",
            align="flex-end",
        ),
        id="dv-fit-dose-row",
        style={"display": "none"},
    )
    time_fields = html.Div(
        dmc.Group(
            [
                _field(
                    "Fit",
                    dmc.SegmentedControl(
                        id="dv-fit-tc-unit",
                        value="frame",
                        size="xs",
                        data=[{"value": "frame", "label": "Per frame"}, {"value": "track", "label": "Per track"}],
                    ),
                ),
                html.Div(
                    dmc.Group(
                        [
                            _field(
                                "Per frame",
                                dmc.Select(
                                    id="dv-fit-tc-readout",
                                    value="count",
                                    size="xs",
                                    w=150,
                                    allowDeselect=False,
                                    data=[
                                        {"value": "count", "label": "Objects"},
                                        {"value": "median", "label": "Median Y"},
                                        {"value": "mean", "label": "Mean Y"},
                                    ],
                                ),
                            ),
                            _field(
                                "Groups",
                                dmc.Select(
                                    id="dv-fit-tc-group",
                                    value="none",
                                    size="xs",
                                    w=150,
                                    allowDeselect=False,
                                    data=[
                                        {"value": "none", "label": "None"},
                                        {"value": "color", "label": "Color by"},
                                        {"value": "scene", "label": "Scene"},
                                    ],
                                ),
                            ),
                        ],
                        gap="md",
                        align="flex-end",
                    ),
                    id="dv-fit-tc-frame-fields",
                ),
                html.Div(
                    dmc.Group(
                        [
                            _field(
                                "Min points per track",
                                dmc.NumberInput(
                                    id="dv-fit-tc-min-points",
                                    value=TRACK_MIN_POINTS,
                                    min=3,
                                    max=1000,
                                    step=1,
                                    size="xs",
                                    w=120,
                                ),
                            ),
                            _field(
                                "Histogram",
                                dmc.Select(
                                    id="dv-fit-track-param",
                                    value=TRACK_PARAMS[0][0],
                                    size="xs",
                                    w=190,
                                    allowDeselect=False,
                                    data=[{"value": k, "label": label} for k, label in TRACK_PARAMS],
                                ),
                            ),
                        ],
                        gap="md",
                        align="flex-end",
                    ),
                    id="dv-fit-tc-track-fields",
                    style={"display": "none"},
                ),
            ],
            gap="md",
            align="flex-end",
        ),
        id="dv-fit-time-row",
        style={"display": "none"},
    )
    choices = dmc.Group(
        [
            _field(
                "Models",
                dmc.MultiSelect(
                    id="dv-fit-models",
                    data=model_select_data(),
                    value=list(DEFAULT_FIT_MODELS),
                    searchable=True,
                    size="xs",
                    w=380,
                    placeholder="Pick models to compare",
                ),
            ),
            selection_fields,
            dose_fields,
            time_fields,
        ],
        gap="md",
        align="flex-end",
    )
    switches = dmc.Group(
        [
            dmc.Switch(id="dv-fit-best", label="Best by AICc only", checked=True, size="xs"),
            dmc.Switch(id="dv-fit-bands", label="CI bands", checked=True, size="xs"),
            dmc.Switch(id="dv-fit-residuals", label="Residuals", checked=False, size="xs"),
            dmc.Switch(id="dv-fit-robust", label="Robust", checked=False, size="xs"),
            dmc.Switch(id="dv-fit-outliers", label="Exclude outliers", checked=False, size="xs"),
            dmc.Select(
                id="dv-fit-ci",
                value="wald",
                size="xs",
                w=130,
                allowDeselect=False,
                data=[{"value": "wald", "label": "Wald CI"}, {"value": "bootstrap", "label": "Bootstrap CI"}],
            ),
            dmc.NumberInput(
                id="dv-fit-confidence",
                value=0.95,
                min=0.5,
                max=0.999,
                step=0.01,
                decimalScale=3,
                size="xs",
                w=90,
            ),
        ],
        gap="md",
        align="center",
    )
    card = dmc.Card(
        dmc.Stack(
            [
                header,
                choices,
                switches,
                dmc.Text(_HINT, id="dv-fit-status", size="xs", c="dimmed"),
                html.Div(id="dv-fit-results"),
                html.Div(
                    dcc.Graph(
                        id="dv-fit-track-hist",
                        figure=track_histogram_figure([], TRACK_PARAMS[0][0]),
                        config={"displayModeBar": False},
                        style={"height": 240},
                    ),
                    id="dv-fit-track-hist-wrap",
                    style={"display": "none"},
                ),
                html.Div(
                    dcc.Graph(
                        id="dv-fit-residual-graph",
                        figure=residual_figure([]),
                        config={"displayModeBar": False},
                        style={"height": 240},
                    ),
                    id="dv-fit-residual-wrap",
                    style={"display": "none"},
                ),
                dmc.Text("", id="dv-fit-export-status", size="xs", c="dimmed"),
                dcc.Download(id="dv-fit-download"),
                # The card's settings as saved with a view (fit_settings_from_controls),
                # and the view kind the card's mode last followed (auto_fit_mode).
                dcc.Store(id="dv-fit-settings", data=fit_settings_from_controls({"models": list(DEFAULT_FIT_MODELS)})),
                dcc.Store(id="dv-fit-auto", data=None),
            ],
            gap="xs",
        ),
        withBorder=True,
        radius="md",
        p="sm",
    )
    return [card]


def fit_row_styles(mode: str | None, tc_unit: str | None) -> tuple[dict, ...]:
    """Display styles of the Selection / Dose-response / Time course rows and the two time-course groups (pure)."""
    shown, hidden = {"display": "block"}, {"display": "none"}
    mode = mode if mode in FIT_MODES else SELECTION_MODE
    track = tc_unit == "track"
    return (
        shown if mode == SELECTION_MODE else hidden,
        shown if mode == DOSE_RESPONSE_MODE else hidden,
        shown if mode == TIME_COURSE_MODE else hidden,
        hidden if track else shown,
        shown if track else hidden,
    )


def _saved_fit_block(
    presets_root: str, trigger: str | None, selected: str | None, mode_data, launch_mode, applied=None
) -> dict | None:
    """The ``fit`` block of the view a preset load, the launch, a mode switch or the assistant applies
    (``None``: none saved). ``applied`` is the assistant bridge's applied-command store."""
    from bfs2.analytics.presets import load_presets
    from bfs2.ui.dashboard.assistant_bridge import APPLIED_ID
    from bfs2.ui.dashboard.mode_state import mode_from_store
    from bfs2.ui.dashboard.view_config import fit_settings_from_view_config, loaded_view_config

    config = loaded_view_config(
        load_presets(presets_root),
        trigger,
        selected=selected,
        mode=launch_mode if trigger == "dv-bootstrap" else mode_from_store(mode_data, launch_mode),
        applied=applied,
        applied_trigger=APPLIED_ID,
    )
    fit = fit_settings_from_view_config(config)
    if fit is None:
        return None
    filters = (config or {}).get("filters") or {}
    return {**fit, "__chart_type": filters.get("chart_type"), "__x": filters.get("x")}


def register(app, vctx: ViewerContext) -> None:
    """Register the selection, fit, stale-fit, results, export, mode and settings callbacks.

    The preset restore of the settings is :func:`register_settings_restore`, which
    ``view_config.register`` calls after its own view loaders.
    """
    from dash import Input, Output, State, callback, ctx, dcc, no_update

    store = vctx.store
    color_map_fn = vctx.color_map_fn
    project_root = vctx.cfg.project_root
    timelapse = int(getattr(vctx.traits, "max_timepoints", 1) or 1) > 1

    # F33: RETAIN the lasso/box selection the moment it is made, so a fit operates
    # on those points even after the figure re-renders and clears selectedData.
    # The points' frames (F75) and Color-by values (per-group fits) come along, and
    # the selection is stamped with the view it was made on (dv-chart-context).
    @callback(
        Output("dv-fit-selection", "data"),
        Input("dv-chart", "selectedData"),
        State("dv-x", "value"),
        State("dv-y", "value"),
        State("dv-chart-context", "data"),
        prevent_initial_call=True,
    )
    def _retain_fit_selection(selected, x_field, y, chart_ctx):
        primary_y = (y or [None])[0] if isinstance(y, list) else y
        xs, ys = selection_xy(selected, x_field, primary_y)
        # F76: a chart RE-RENDER fires this with empty selectedData; keep the prior
        # selection so Clear fit + Fit reuses the same points (the context guard
        # refuses it once the view changes).
        if not xs:
            return no_update
        return {
            "xs": xs,
            "ys": ys,
            "frames": _selection_frames(selected),
            "groups": _selection_groups(selected),
            "context": chart_ctx,
        }

    # Fit: run the card's request on the current view and replace the stored fits.
    # Clear empties them; the AICc/band switches restyle without refitting; a
    # Frames/Minutes/Hours toggle (or an interval edit in minutes or hours) refits the
    # stored request on the points it was fitted to, so the rates and times are never
    # left in the old units (F75).
    @callback(
        Output("dv-fit-store", "data"),
        Input("dv-fit-run", "n_clicks"),
        Input("dv-fit-clear", "n_clicks"),
        Input("dv-fit-best", "checked"),
        Input("dv-fit-bands", "checked"),
        Input("dv-x-units", "value"),
        Input("dv-interval-min", "value"),
        State("dv-fit-mode", "value"),
        State("dv-fit-models", "value"),
        State("dv-fit-points", "value"),
        State("dv-fit-aggregate", "value"),
        State("dv-fit-group", "value"),
        State("dv-fit-robust", "checked"),
        State("dv-fit-outliers", "checked"),
        State("dv-fit-ci", "value"),
        State("dv-fit-confidence", "value"),
        State("dv-fit-selection", "data"),
        State("dv-fit-store", "data"),
        State("dv-chart-context", "data"),
        State("dv-fit-dose-column", "value"),
        State("dv-fit-dose-group", "value"),
        State("dv-fit-dose-readout", "value"),
        State("dv-fit-dose-norm", "value"),
        State("dv-fit-vehicle", "checked"),
        State("dv-fit-tc-unit", "value"),
        State("dv-fit-tc-readout", "value"),
        State("dv-fit-tc-group", "value"),
        State("dv-fit-tc-min-points", "value"),
        prevent_initial_call=True,
    )
    def _run_fit(
        _run,
        _clear,
        best_only,
        bands,
        x_units,
        interval_min,
        mode,
        models,
        points,
        aggregate,
        group,
        robust,
        outliers,
        ci_method,
        confidence,
        retained,
        fits,
        chart_ctx,
        dose_column=None,
        dose_group=None,
        dose_readout=None,
        dose_norm=None,
        vehicle=None,
        tc_unit=None,
        tc_readout=None,
        tc_group=None,
        tc_min_points=None,
    ):
        trig = ctx.triggered_id
        if trig == "dv-fit-clear":
            return []
        best_only = True if best_only is None else bool(best_only)
        bands = True if bands is None else bool(bands)
        # A "Fit cleared" notice is not a fit; a new fit or error replaces it.
        fits = [f for f in (fits or []) if isinstance(f, dict) and not f.get("stale")]
        live = [f for f in fits if not f.get("error")]
        if trig in ("dv-fit-best", "dv-fit-bands"):
            return style_fit_entries(fits, best_only=best_only, bands=bands) if live else no_update
        refit = trig in ("dv-x-units", "dv-interval-min")
        if refit:
            request = (live[0].get("context") or {}).get("request") if live else None
            over_time = (chart_ctx or {}).get("x") == "timepoint" or (request or {}).get("mode") == TIME_COURSE_MODE
            if not request or not over_time or (request or {}).get("mode") == DOSE_RESPONSE_MODE:
                return no_update
            if trig == "dv-interval-min" and chart_interval_min(x_units, 1.0) is None:
                return no_update  # Frames do not use the interval: the fit would not change.
            settings = request
            if request.get("mode") != TIME_COURSE_MODE and request.get("points") == "selection":
                # Refit the selection that was fitted, never one made since without pressing Fit.
                retained = _recall(_FIT_SELECTIONS, (live[0].get("context") or {}).get("run"))
                if retained is None:
                    return _error(
                        "The selected points of this fit are no longer in memory: press Fit to fit the "
                        "current selection in the new units.",
                        chart_ctx,
                    )
        else:
            settings = fit_settings(
                mode,
                models,
                points,
                aggregate,
                group,
                robust,
                outliers,
                ci_method,
                confidence,
                dose_column=dose_column,
                dose_group=dose_group,
                dose_readout=dose_readout,
                dose_normalization=dose_norm,
                vehicle_asymptote=vehicle,
                tc_unit=tc_unit,
                tc_readout=tc_readout,
                tc_group=tc_group,
                tc_min_points=tc_min_points,
            )
        entries = fit_request(
            store, color_map_fn, settings, retained, chart_ctx, x_units, interval_min, project_root=project_root
        )
        if entries and all(e.get("error") for e in entries):
            # A refused refit drops the old-unit fits; a refused Fit keeps the
            # previous fits drawn and the status line names the refusal.
            return entries if refit else [*live, *entries]
        return style_fit_entries(entries, best_only=best_only, bands=bands)

    # A fit belongs to the view it was made on. When the main chart's view changes
    # (scene, chart type, X, Y, filters, classifier run, or the Color by a
    # per-group fit was split by), its fits are dropped so a volume fit is never
    # left drawn on an intensity axis, and the status line names what changed.
    @callback(
        Output("dv-fit-store", "data", allow_duplicate=True),
        Input("dv-chart-context", "data"),
        State("dv-fit-store", "data"),
        prevent_initial_call=True,
    )
    def _clear_stale_fits(chart_ctx, fits):
        cleared = clear_stale_fits(fits, chart_ctx)
        return no_update if cleared is None else cleared

    @callback(
        Output("dv-fit-status", "children"),
        Output("dv-fit-results", "children"),
        Output("dv-fit-residual-graph", "figure"),
        Output("dv-fit-residual-wrap", "style"),
        Output("dv-fit-track-hist", "figure"),
        Output("dv-fit-track-hist-wrap", "style"),
        Input("dv-fit-store", "data"),
        Input("dv-fit-residuals", "checked"),
        Input("dv-fit-track-param", "value"),
        Input("dv-fit-mode", "value"),
    )
    def _render_fit_results(fits, show_residuals, track_param=None, mode=None):
        hidden = {"display": "none"}
        live = [e for e in fits or [] if isinstance(e, dict) and not e.get("error")]
        if live and "track_fits" in live[0]:
            context = live[0].get("context") or {}
            full = fit_run(context.get("run"))
            total = len(full or [])
            table = _track_table(track_fit_rows(full, context), total) if full else []
            figure = track_histogram_figure(full, track_param or TRACK_PARAMS[0][0], context)
            return fit_status_text(fits, mode), table, no_update, hidden, figure, {"display": "block"}
        rows = fit_table_rows(fits)
        table = _results_table(rows) if rows else []
        shown = bool(rows) and bool(show_residuals)
        figure = residual_figure(fits) if shown else no_update
        return (
            fit_status_text(fits, mode),
            table,
            figure,
            {"display": "block" if shown else "none"},
            no_update,
            hidden,
        )

    # Export: the zip (README, fits.csv, the fitted points or wells, a Prism XY
    # table, settings.json) written under visualizations/exports and downloaded;
    # CSV: the results table alone.
    @callback(
        Output("dv-fit-download", "data"),
        Output("dv-fit-export-status", "children"),
        Input("dv-fit-export", "n_clicks"),
        Input("dv-fit-export-csv", "n_clicks"),
        State("dv-fit-store", "data"),
        prevent_initial_call=True,
    )
    def _export_fits(_n, _n_csv=None, fits=None):
        try:
            if ctx.triggered_id == "dv-fit-export-csv":
                text, filename = export_fit_results_csv(fits)
                return dcc.send_string(text, filename), f"Downloaded {filename}"
            export, out_dir = export_fit_entries(fits, project_root)
        except ValueError as exc:
            return no_update, str(exc)
        except OSError as exc:
            return no_update, f"Could not write the curve-fit export: {exc}. Check that the project folder is writable."
        return dcc.send_bytes(export.zip_bytes(), f"{export.name}.zip"), f"Wrote {len(export.files)} files to {out_dir}"

    # Show the controls of the chosen mode (and of Per frame / Per track).
    @callback(
        Output("dv-fit-selection-row", "style"),
        Output("dv-fit-dose-row", "style"),
        Output("dv-fit-time-row", "style"),
        Output("dv-fit-tc-frame-fields", "style"),
        Output("dv-fit-tc-track-fields", "style"),
        Input("dv-fit-mode", "value"),
        Input("dv-fit-tc-unit", "value"),
    )
    def _fit_mode_rows(mode, tc_unit):
        return fit_row_styles(mode, tc_unit)

    # A mode picked by hand offers that mode's models, unless the list was built by hand.
    @callback(
        Output("dv-fit-models", "value", allow_duplicate=True),
        Input("dv-fit-mode", "value"),
        State("dv-fit-models", "value"),
        prevent_initial_call=True,
    )
    def _mode_models(mode, models):
        chosen = models_for_mode(mode, models)
        return no_update if chosen is None else chosen

    # The dose columns (and the groups to split by) come from the store, so they are
    # re-read whenever it is rebuilt (a plate map saved, a classifier switched), and
    # Dose-response mode is offered only when there is one.
    @callback(
        Output("dv-fit-dose-column", "data"),
        Output("dv-fit-dose-column", "value"),
        Output("dv-fit-dose-group", "data"),
        Output("dv-fit-dose-group", "value"),
        Output("dv-fit-mode", "data"),
        Input("dv-store-rev", "data"),
        State("dv-fit-dose-column", "value"),
        State("dv-fit-dose-group", "value"),
        State("dv-fit-dose-group", "data"),
    )
    def _refresh_dose_options(_store_rev, current_dose, current_group, previous_groups=None):
        doses = dose_columns(store)
        dose = _pick(current_dose, doses, PREFERRED_DOSE_COLUMN)
        groups = dose_group_columns(store, exclude=tuple(doses))
        group = dose_group_choice(current_group, previous_groups, groups)
        return (
            dose_select_data(doses),
            dose,
            dose_group_select_data(groups),
            group,
            fit_mode_options(bool(doses), timelapse),
        )

    # The card's settings, saved with a view (view_config reads this store).
    @callback(
        Output("dv-fit-settings", "data"),
        *(Input(cid, prop) for _key, cid, prop in FIT_CONTROLS),
        prevent_initial_call=True,
    )
    def _collect_fit_settings(*values):
        return fit_settings_from_controls(dict(zip((k for k, _c, _p in FIT_CONTROLS), values, strict=True)))

    # Follow the chart: a dose view opens Dose-response, a view over time opens
    # Time course, anything else Selection, unless the user picked a mode by hand.
    @callback(
        Output("dv-fit-mode", "value", allow_duplicate=True),
        Output("dv-fit-models", "value", allow_duplicate=True),
        Output("dv-fit-auto", "data", allow_duplicate=True),
        Input("dv-chart-context", "data"),
        State("dv-fit-mode", "value"),
        State("dv-fit-auto", "data"),
        prevent_initial_call=True,
    )
    def _follow_chart(chart_ctx, mode, auto):
        chart_ctx = chart_ctx or {}
        kind = fit_view_kind(chart_ctx.get("chart_type"), chart_ctx.get("x"), dose_columns(store), timelapse)
        target, state = auto_fit_mode(kind, mode, auto)
        if target is None:
            return no_update, no_update, state if state != auto else no_update
        return target, list(MODE_DEFAULT_MODELS[target]), state


def register_settings_restore(vctx: ViewerContext) -> None:
    """Register the callback that restores the card's settings from a loaded view.

    A loaded preset, the launch default, a view-mode default and a view the assistant
    applies (the bridge's applied-command store) restore the fit settings they were
    saved with (a view saved without any keeps the card as is).
    The restored view's kind is recorded so the chart it draws does not switch the
    mode back (:func:`auto_fit_mode`). :func:`bfs2.ui.dashboard.view_config.register`
    calls this after registering its own view loaders, which share these Inputs.
    """
    from dash import Input, Output, State, callback, ctx, no_update

    from bfs2.ui.dashboard.assistant_bridge import APPLIED_ID

    store = vctx.store
    timelapse = int(getattr(vctx.traits, "max_timepoints", 1) or 1) > 1
    launch_mode = vctx.view_mode.mode

    @callback(
        *(Output(cid, prop, allow_duplicate=True) for _key, cid, prop in FIT_CONTROLS),
        Output("dv-fit-auto", "data", allow_duplicate=True),
        Input("dv-preset-load", "n_clicks"),
        Input("dv-bootstrap", "n_intervals"),
        Input("dv-mode-resolved", "data"),
        Input(APPLIED_ID, "data"),
        State("dv-preset-select", "value"),
        prevent_initial_call=True,
    )
    def _restore_fit_settings(_load, _boot, mode_data, applied, selected):
        skip = (no_update,) * (len(FIT_CONTROLS) + 1)
        block = _saved_fit_block(vctx.presets_root, ctx.triggered_id, selected, mode_data, launch_mode, applied)
        values = fit_controls_from_settings(block)
        if values is None or block is None:
            return skip
        kind = fit_view_kind(block.get("__chart_type"), block.get("__x"), dose_columns(store), timelapse)
        return (*values, {"kind": kind, "mode": values[0]})
