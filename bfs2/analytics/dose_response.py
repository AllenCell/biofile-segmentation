"""
Dose-response analysis for plates: dose parsing, per-well readouts, normalisation and fitting.

Fitting a curve to individual objects is pseudoreplication: every object of a well shares the
well's dose, so the unit of replication is the well. This module therefore

1. parses the dose column once per *distinct* value (:func:`parse_concentration`,
   :func:`parse_dose_column`): ``"10 uM"``, ``"10 µM"``/``"10 μM"`` (both mu characters),
   ``"1e-6 M"``, ``"100nM"``, mass units (``"5 mg/mL"``) and ``%`` are separate unit families,
   and vehicle names (``"DMSO"``) are dose 0;
2. aggregates objects -> sites (``scene_id``) -> wells (:func:`aggregate_wells`) with the median,
   mean, sum, object count or fraction of positive objects (:class:`Readout`,
   :class:`PositiveRule`), so every site weighs the same in its well whatever its cell count;
3. normalises each readout against the vehicle (dose 0 or ``negcon``) and positive-control wells,
   per plate (:func:`normalize`);
4. checks that dose is not confounded with plate, batch or project (:func:`confounding_check`)
   and fits every group with :func:`bfs2.analytics.curve_fits.fit_groups`, the vehicle wells
   serving as each compound's zero-dose asymptote.

:func:`run_dose_response` runs all of it for a :class:`~bfs2.types.requests.DoseResponseRequest`,
either from the Data Viewer's store (``store.group_summary``) or headless from the feature table
plus a plate map. :func:`dose_axis` lays out the log dose axis with a ``vehicle`` tick.
"""

from __future__ import annotations

import logging
import math
import numbers
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, NamedTuple, Protocol

import numpy as np
import pandas as pd

from bfs2.analytics.curve_fits import DOSE_UNITS, MODELS, FitOptions, fit_groups, fits_to_frame
from bfs2.analytics.track_data import FilterSpec, _resolve_features
from bfs2.io.plate_metadata import METADATA_PREFIX, metadata_csv_dtypes
from bfs2.types.requests import (
    DOSE_AGGREGATION_LEVELS,
    DOSE_NORMALIZATIONS,
    DOSE_READOUTS,
    POSITIVE_KINDS,
    DoseAggregationLevel,
    DoseNormalization,
    DoseReadout,
    DoseResponseRequest,
    PositiveKind,
    as_literal,
)
from bfs2.types.results import DoseResponseResult
from bfs2.utils.context import context_scope
from bfs2.utils.path_utils import win_safe_path

__all__ = [
    "FAMILY_DEFAULT_UNITS",
    "VEHICLE_NAMES",
    "VIEW_READOUT",
    "Concentration",
    "ConcentrationUnit",
    "DoseAxis",
    "DoseChartData",
    "DoseValues",
    "PositiveRule",
    "PreparedWells",
    "Readout",
    "WellSummaryStore",
    "aggregate_wells",
    "concentration_unit",
    "confounding_check",
    "detect_dose_columns",
    "dose_axis",
    "dose_chart_data",
    "dose_column_candidates",
    "dose_group_column",
    "find_dose_column",
    "fit_options_for",
    "normalize",
    "parse_concentration",
    "parse_dose_column",
    "positive_mask",
    "prepare_wells",
    "readout_for",
    "resolve_positive_rule",
    "run_dose_response",
    "validate_request",
]

logger = logging.getLogger(__name__)

SITE_COLUMN = "scene_id"
PLATE_COLUMN = "Metadata_Plate"
WELL_COLUMN = "Metadata_Well"
OUTPUT_DIRNAME = "dose_response"
# Written by the Data Viewer's plate-map editor; a headless run joins it like the viewer's store does.
PLATE_MAP_RELPATH = Path(".data_viewer") / "plate_map.csv"

ConcentrationFamily = Literal["molar", "mass", "percent"]
FAMILY_DEFAULT_UNITS: dict[str, str] = {"molar": "uM", "mass": "ug/mL", "percent": "%"}

#: Dose-column values that name the vehicle (dose 0), compared case-insensitively.
VEHICLE_NAMES = frozenset(
    {"dmso", "vehicle", "veh", "mock", "untreated", "negcon", "pbs", "medium", "media", "water", "h2o"}
)
_BLANK = frozenset({"", "nan", "na", "n/a", "none", "null", "-"})
_NUMBER = re.compile(r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(.*)$")
_DOSE_NAME = re.compile(r"conc|dose", re.IGNORECASE)
_MAX_DISTINCT_DOSES = 5000  # a 1536-well plate has at most 1536; more means it is not a dose column
_MAX_THRESHOLD_ROWS = 20_000_000
_MAD_SCALE = 1.4826  # MAD -> SD for normal data


# --------------------------------------------------------------------------
# Concentrations
# --------------------------------------------------------------------------


class ConcentrationUnit(NamedTuple):
    family: ConcentrationFamily
    name: str  # canonical spelling: "uM", "ug/mL", "%"
    factor: float  # to the family's base unit (M, g/L, %)


def _build_units() -> dict[str, ConcentrationUnit]:
    units: dict[str, ConcentrationUnit] = {}
    for name, factor in {"M": 1.0, "mM": 1e-3, "uM": 1e-6, "nM": 1e-9, "pM": 1e-12, "fM": 1e-15}.items():
        unit = ConcentrationUnit("molar", name, factor)
        units[name.lower()] = unit
        units[f"{name[:-1].lower()}mol/l"] = unit
    mass = {"g/L": 1.0, "mg/mL": 1.0, "mg/L": 1e-3, "ug/mL": 1e-3, "ug/L": 1e-6, "ng/mL": 1e-6, "ng/L": 1e-9}
    mass["pg/mL"] = 1e-9
    for name, factor in mass.items():
        units[name.lower()] = ConcentrationUnit("mass", name, factor)
    for spelling in ("%", "%v/v", "%w/v", "%w/w", "percent", "pct"):
        units[spelling] = ConcentrationUnit("percent", "%", 1.0)
    return units


_UNITS = _build_units()


def _unit_key(unit: str) -> str:
    # Both mu characters: U+00B5 MICRO SIGN (keyboard) and U+03BC GREEK SMALL LETTER MU (Word, ZEN).
    return re.sub(r"\s+", "", unit).replace("µ", "u").replace("μ", "u").lower()


def concentration_unit(unit: str) -> ConcentrationUnit:
    """The family, canonical name and base-unit factor of a concentration unit (``"µM"`` -> uM)."""
    try:
        return _UNITS[_unit_key(str(unit))]
    except KeyError:
        raise ValueError(
            f"Unknown concentration unit {unit!r}. Use a molar unit (M, mM, uM, nM, pM, fM), a mass unit "
            "(mg/mL, ug/mL, ng/mL, pg/mL, g/L, mg/L, ug/L, ng/L) or %."
        ) from None


class Concentration(NamedTuple):
    """One parsed dose: ``value`` in ``unit`` (None for a bare number), NaN when blank."""

    value: float
    unit: str | None
    family: ConcentrationFamily | None
    vehicle: bool


_BLANK_DOSE = Concentration(math.nan, None, None, False)


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):  # array-like cell
        return False


def parse_concentration(value: object, unit: object = None, to: str | None = None) -> Concentration:
    """Parse one dose cell: ``"10 uM"``, ``"10 µM"``, ``"1e-6 M"``, ``"100nM"``, ``5`` with ``unit="mg/mL"``.

    A unit written in the value wins over ``unit`` (a unit column's cell). The result is converted to
    ``to`` or, when ``to`` is None, to the family's default unit (uM, ug/mL or %). Vehicle names
    (:data:`VEHICLE_NAMES`, e.g. ``"DMSO"``) and 0 are dose 0 with ``vehicle=True``; a blank cell is
    NaN. Raises ``ValueError`` for text that is not a concentration, a negative dose, an unknown unit
    or a ``to`` unit of another family.
    """
    target = concentration_unit(to) if to else None
    if _is_missing(value):
        return _BLANK_DOSE
    if isinstance(value, bool | np.bool_):
        raise ValueError(f"Cannot read {value!r} as a concentration; expected a number with an optional unit.")
    inline = ""
    if isinstance(value, numbers.Number):
        number = float(value)  # type: ignore[arg-type]
    else:
        text = str(value).strip()
        if text.lower() in _BLANK:
            return _BLANK_DOSE
        if text.lower() in VEHICLE_NAMES:
            return Concentration(0.0, None, None, True)
        match = _NUMBER.match(text)
        if not match:
            raise ValueError(
                f"Cannot read {value!r} as a concentration. Write a number with an optional unit "
                "(e.g. '10 uM', '100 nM', '5 ug/mL', '0.1 %') or a vehicle name such as DMSO."
            )
        number, inline = float(match.group(1)), match.group(2).strip()
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"Dose {value!r} is not a finite, non-negative number; fix it in the plate map.")
    unit_text = inline or ("" if _is_missing(unit) else str(unit).strip())
    if not unit_text:
        return Concentration(number, None, None, number == 0.0)
    source = concentration_unit(unit_text)
    out = target or concentration_unit(FAMILY_DEFAULT_UNITS[source.family])
    if out.family != source.family:
        raise ValueError(
            f"Cannot convert {value!r} ({source.family} unit {source.name}) to {out.name} ({out.family}); "
            f"choose a {source.family} display unit."
        )
    # 12 significant digits: "100 nM" and "0.1 uM" must be one dose level, not 0.1 and 0.10000000000000002.
    converted = float(f"{number * source.factor / out.factor:.12g}")
    return Concentration(converted, out.name, source.family, number == 0.0)


class DoseValues(NamedTuple):
    """A parsed dose column: one dose per row (NaN for blank), its unit and unit family."""

    doses: np.ndarray
    unit: str | None
    family: ConcentrationFamily | None


def _cell_key(value: object) -> object:
    return None if _is_missing(value) else value


def _describe(value: object, unit: object) -> str:
    return str(value) if unit is None else f"{value} ({unit})"


def parse_dose_column(
    values: Iterable[object],
    units: Iterable[object] | str | None = None,
    *,
    to: str | None = None,
    column: str | None = None,
) -> DoseValues:
    """Parse a whole dose column, each distinct ``(value, unit)`` once.

    ``units`` is a unit column aligned with ``values`` or one unit for every bare number. Every dose
    must belong to one unit family: mixing molar and mass units, or values with a unit and bare
    nonzero numbers, raises ``ValueError`` naming examples of both, because no conversion between
    them exists. Doses come back in ``to`` (or the family's default unit).
    """
    if column is None:
        column = str(values.name) if isinstance(values, pd.Series) and values.name is not None else "dose"
    cells = values.tolist() if isinstance(values, pd.Series) else list(values)
    if units is None or isinstance(units, str):
        unit_cells: list[object] = [units] * len(cells)
    else:
        unit_cells = units.tolist() if isinstance(units, pd.Series) else list(units)
        if len(unit_cells) != len(cells):
            raise ValueError(f"units must have one value per dose; got {len(unit_cells)} for {len(cells)} doses.")
    keys = [(_cell_key(v), _cell_key(u)) for v, u in zip(cells, unit_cells, strict=True)]
    parsed: dict[tuple[object, object], Concentration] = {}
    for key in dict.fromkeys(keys):
        try:
            parsed[key] = parse_concentration(*key)
        except ValueError as exc:
            raise ValueError(f"Dose column {column!r}: {exc}") from None

    families: dict[str, str] = {}
    bare = ""
    for (value, unit), conc in parsed.items():
        if conc.family is not None:
            families.setdefault(conc.family, _describe(value, unit))
        elif conc.value > 0:
            bare = bare or _describe(value, unit)
    if len(families) > 1:
        examples = ", ".join(f"{example!r} ({family})" for family, example in families.items())
        raise ValueError(
            f"Dose column {column!r} mixes concentration unit families: {examples}. There is no conversion "
            "between molar, mass and % units; write every dose in one family before fitting."
        )
    family: ConcentrationFamily | None = next((conc.family for conc in parsed.values() if conc.family), None)
    if family is not None and bare:
        raise ValueError(
            f"Dose column {column!r} mixes doses with a unit ({next(iter(families.values()))!r}) and bare numbers "
            f"({bare!r}). Add the unit to every dose, fill the unit column, or set dose_unit."
        )
    if family is None:
        if to and bare:
            raise ValueError(
                f"display_unit {to!r} cannot be applied: dose column {column!r} holds bare numbers (e.g. {bare!r}) "
                "with no unit. Set dose_unit to the unit of those numbers as well."
            )
        return DoseValues(np.array([parsed[key].value for key in keys], dtype=float), None, None)
    target = concentration_unit(to) if to else concentration_unit(FAMILY_DEFAULT_UNITS[family])
    if target.family != family:
        raise ValueError(
            f"display_unit {to!r} is a {target.family} unit, but dose column {column!r} holds {family} doses; "
            f"choose a {family} unit."
        )
    if to:
        parsed = {key: parse_concentration(*key, to=target.name) for key in parsed}
    return DoseValues(np.array([parsed[key].value for key in keys], dtype=float), target.name, family)


def dose_column_candidates(columns: Iterable[str]) -> list[str]:
    """Columns worth probing for doses: ``Metadata_*`` or a name with conc/dose, never a unit column."""
    return [
        str(c)
        for c in columns
        if "unit" not in str(c).lower() and (str(c).startswith(METADATA_PREFIX) or _DOSE_NAME.search(str(c)))
    ]


def detect_dose_columns(data: pd.DataFrame | Mapping[str, Iterable[object]]) -> list[str]:
    """Columns whose values all parse as doses, those named like a dose (conc/dose) first.

    ``data`` is a frame or a mapping of column -> values (e.g. the store's distinct values). A column
    qualifies when it is a :func:`dose_column_candidates` name, every non-blank value parses in one
    unit family and it holds at least two distinct doses. A ``Metadata_*`` column whose name does not
    say dose must also carry a unit in at least one value, so plate barcodes and site numbers
    (bare numbers) are not offered as doses.
    """
    items = data.items() if isinstance(data, Mapping) else ((c, data[c]) for c in data.columns)
    named: list[str] = []
    other: list[str] = []
    for column, values in items:
        name = str(column)
        if not dose_column_candidates([name]):
            continue
        distinct = pd.Series(list(values), dtype=object).dropna().unique()
        if distinct.size == 0 or distinct.size > _MAX_DISTINCT_DOSES:
            continue
        try:
            parsed = parse_dose_column(distinct, column=name)
        except ValueError:
            continue
        finite = parsed.doses[np.isfinite(parsed.doses)]
        if np.unique(finite).size < 2:
            continue
        hinted = bool(_DOSE_NAME.search(name))
        if not hinted and parsed.family is None:
            continue
        (named if hinted else other).append(name)
    return named + other


# --------------------------------------------------------------------------
# Readouts and per-well aggregation
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PositiveRule:
    """What makes an object positive for the ``fraction_positive`` readout.

    ``kind="class"``: ``column`` equals the label ``value`` (e.g. ``predicted_class == "mitotic"``).
    ``kind="threshold"``: ``column`` is above (``above=True``) or below the number ``value``.
    ``kind="vehicle_percentile"``: the threshold is the ``value``-th percentile of ``column`` over
    the vehicle objects (95 is the usual high-content screening cut-off); turn it into a threshold
    rule with :func:`resolve_positive_rule` before aggregating.
    """

    column: str
    kind: PositiveKind = "class"
    value: str | float = ""
    above: bool = True

    def __post_init__(self) -> None:
        kind = as_literal(str(self.kind), POSITIVE_KINDS, field="positive_kind")
        object.__setattr__(self, "kind", kind)
        if not self.column:
            raise ValueError(
                "A positive rule needs a column: predicted_class (or another class column) for a class rule, "
                "a feature for a threshold."
            )
        if kind == "class":
            label = "" if _is_missing(self.value) else str(self.value).strip()
            if not label:
                raise ValueError(
                    f"A class rule needs the label that counts as positive in {self.column!r}; set positive_value."
                )
            object.__setattr__(self, "value", label)
            return
        try:
            number = float(self.value)
        except (TypeError, ValueError):
            raise ValueError(f"A {kind} rule needs a number in positive_value; got {self.value!r}.") from None
        if not math.isfinite(number):
            raise ValueError(f"A {kind} rule needs a finite positive_value; got {self.value!r}.")
        if kind == "vehicle_percentile" and not 0.0 < number < 100.0:
            raise ValueError(
                f"positive_value={number:g} must be a percentile between 0 and 100 (95 is the usual cut-off)."
            )
        object.__setattr__(self, "value", number)


@dataclass(frozen=True)
class Readout:
    """The per-well number that is fitted.

    ``median``/``mean``/``sum`` summarise ``feature``; ``count`` is the number of objects (cell number
    for viability); ``fraction_positive`` is the fraction (0-1) of objects that pass ``positive``.
    """

    statistic: DoseReadout = "median"
    feature: str | None = None
    positive: PositiveRule | None = None

    def __post_init__(self) -> None:
        statistic = as_literal(str(self.statistic), DOSE_READOUTS, field="readout")
        object.__setattr__(self, "statistic", statistic)
        if statistic in ("median", "mean", "sum") and not self.feature:
            raise ValueError(
                f"readout={statistic!r} summarises an object feature; set feature (e.g. a volume or intensity column)."
            )
        if statistic == "fraction_positive" and self.positive is None:
            raise ValueError("readout='fraction_positive' needs a positive rule (positive_kind and positive_value).")


def _missing_columns_error(where: str, missing: Mapping[str, str], available: Iterable[str]) -> ValueError:
    named = ", ".join(f"{field}={column!r}" for field, column in missing.items())
    cols = [str(c) for c in available]
    shown = ", ".join(cols[:40]) + (f", ... ({len(cols)} columns)" if len(cols) > 40 else "")
    return ValueError(f"{named} not found in {where}. Available columns: {shown}.")


def _check_columns(available: Iterable[str], needed: Mapping[str, str | None], where: str) -> None:
    present = set(map(str, available))
    missing = {field: column for field, column in needed.items() if column and column not in present}
    if missing:
        raise _missing_columns_error(where, missing, available)


def positive_mask(objects: pd.DataFrame, rule: PositiveRule) -> np.ndarray:
    """1.0 for a positive object, 0.0 for a negative one, NaN where ``rule.column`` is missing."""
    if rule.kind == "vehicle_percentile":
        raise ValueError("A vehicle_percentile rule has no threshold yet; call resolve_positive_rule first.")
    _check_columns(objects.columns, {"positive_column": rule.column}, "the objects")
    column = objects[rule.column]
    if rule.kind == "class":
        missing = column.isna().to_numpy(dtype=bool)
        hit = (column.astype("string").str.strip() == str(rule.value)).fillna(False).to_numpy(dtype=bool)
    else:
        x = pd.to_numeric(column, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        missing = ~np.isfinite(x)
        with np.errstate(invalid="ignore"):
            hit = x > float(rule.value) if rule.above else x < float(rule.value)
    return np.where(missing, np.nan, hit.astype(float))


def resolve_positive_rule(rule: PositiveRule, objects: pd.DataFrame, vehicle: np.ndarray) -> PositiveRule:
    """Turn a ``vehicle_percentile`` rule into a threshold rule from the vehicle objects' values.

    ``vehicle`` marks the rows of ``objects`` in vehicle wells. Any other rule comes back unchanged.
    """
    if rule.kind != "vehicle_percentile":
        return rule
    _check_columns(objects.columns, {"positive_column": rule.column}, "the objects")
    x = pd.to_numeric(objects[rule.column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    values = x[np.asarray(vehicle, dtype=bool) & np.isfinite(x)]
    if values.size == 0:
        raise ValueError(
            f"The vehicle-percentile threshold needs vehicle objects with a value in {rule.column!r}, and there "
            "are none. Mark vehicle wells (dose 0, or the negcon label in the control column) or set a fixed "
            "threshold (positive_kind='threshold')."
        )
    threshold = float(np.percentile(values, float(rule.value)))
    logger.info(
        "Positive threshold %s %s %.6g (%gth percentile of %d vehicle objects)",
        rule.column,
        ">" if rule.above else "<",
        threshold,
        float(rule.value),
        values.size,
    )
    return PositiveRule(rule.column, "threshold", threshold, rule.above)


_VALUE = "__readout_value__"


def _object_values(objects: pd.DataFrame, readout: Readout) -> np.ndarray:
    if readout.statistic == "count":
        return np.ones(len(objects))
    if readout.statistic == "fraction_positive":
        assert readout.positive is not None  # Readout.__post_init__
        return positive_mask(objects, readout.positive)
    assert readout.feature is not None  # Readout.__post_init__
    _check_columns(objects.columns, {"feature": readout.feature}, "the objects")
    return pd.to_numeric(objects[readout.feature], errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _constant_metadata(frame: pd.DataFrame, grouped: Any, keys: Sequence[str]) -> list[str]:
    """``Metadata_*`` columns constant within every group (profiling's rule; a varying one is dropped)."""
    meta = [c for c in frame.columns if str(c).startswith(METADATA_PREFIX) and c not in keys]
    if not meta:
        return []
    constant = grouped[meta].nunique(dropna=False).le(1).all()
    return [c for c in meta if constant[c]]


def _summarize(frame: pd.DataFrame, keys: list[str], statistic: str, *, from_objects: bool) -> pd.DataFrame:
    grouped = frame.groupby(keys, sort=True, dropna=False, observed=True)
    parts: dict[str, pd.Series] = {}
    if from_objects:
        values = grouped[_VALUE]
        n = values.count()  # an object left out of a count (``counted``) holds NaN
        if statistic == "count":
            parts["value"] = n.astype(float)
            parts["sd"] = pd.Series(np.nan, index=n.index)
        else:
            parts["value"] = values.mean() if statistic == "fraction_positive" else getattr(values, statistic)()
            parts["sd"] = values.std(ddof=1)
        parts["n_objects"] = n
        if statistic == "fraction_positive":
            parts["n_positive"] = values.sum()
    else:
        values = grouped["value"]
        if statistic == "fraction_positive":  # pooled over the well's objects
            parts["value"] = grouped["n_positive"].sum() / grouped["n_objects"].sum()
        elif statistic in ("median", "mean"):
            parts["value"] = getattr(values, statistic)()
        else:  # sum, count: the well's total
            parts["value"] = values.sum()
        parts["sd"] = values.std(ddof=1)
        parts["n_objects"] = grouped["n_objects"].sum()
        parts["n_sites"] = grouped.size()
        if statistic == "fraction_positive":
            parts["n_positive"] = grouped["n_positive"].sum()
    meta = _constant_metadata(frame, grouped, keys)
    summary = pd.DataFrame(parts)
    if meta:
        summary = pd.concat([grouped[meta].first(), summary], axis=1)
    return summary.reset_index()


def aggregate_wells(
    objects: pd.DataFrame,
    readout: Readout,
    *,
    keys: Sequence[str] = (),
    level: DoseAggregationLevel = "well",
    site_column: str = SITE_COLUMN,
    well_columns: Sequence[str] = (PLATE_COLUMN, WELL_COLUMN),
    counted: np.ndarray | None = None,
) -> pd.DataFrame:
    """Objects -> sites -> wells (pandas reference of the store's ``group_summary``).

    Sites are ``site_column`` within ``well_columns`` + ``keys``; wells are ``well_columns`` + ``keys``
    (``well_columns[-1]`` is the well id: without it every site is its own well). A site's value is
    the readout over its objects; a well's value is the median (mean) of its site values, the total
    for sum/count, or the pooled fraction for fraction_positive. ``sd`` is the SD of the object values
    within a site, of the site values within a well. ``n_objects`` counts the objects that carried a
    value. ``Metadata_*`` columns constant within every well are kept; one that varies is dropped.
    Group keys keep missing values (a vehicle well with a blank dose is still a well).
    ``counted`` (a boolean per object, ``count`` readout) counts only those objects while every object
    still places its site, so a site with none of them counts 0 rather than vanishing (a class filter).
    """
    level = as_literal(str(level), DOSE_AGGREGATION_LEVELS, field="aggregation_level")
    _check_columns(
        objects.columns, {"site_column": site_column, **{f"keys[{i}]": k for i, k in enumerate(keys)}}, "the objects"
    )
    values = _object_values(objects, readout)
    if counted is not None:
        values = np.where(np.asarray(counted, dtype=bool), values, np.nan)
    frame = objects.assign(**{_VALUE: values})
    if readout.statistic != "count":
        frame = frame[np.isfinite(values)]
    well_id = well_columns[-1] if well_columns else None
    by_well = level == "well" and well_id is not None and well_id in frame.columns
    if level == "well" and not by_well:
        logger.info("No %s column: each site (%s) is fitted as its own well", well_id, site_column)
    if by_well:
        no_well = frame[well_id].isna().to_numpy(dtype=bool)
        if no_well.any():
            logger.warning("%d objects have no %s and are left out of the wells", int(no_well.sum()), well_id)
            frame = frame[~no_well]
    present_wells = [c for c in well_columns if c in frame.columns]
    site_keys = list(dict.fromkeys([*present_wells, *keys, site_column]))
    sites = _summarize(frame, site_keys, readout.statistic, from_objects=True)
    if not by_well:
        sites.insert(sites.columns.get_loc("n_objects") + 1, "n_sites", 1)
        return sites
    well_keys = [k for k in site_keys if k != site_column]
    return _summarize(sites.drop(columns=[site_column]), well_keys, readout.statistic, from_objects=False)


# --------------------------------------------------------------------------
# Controls, normalisation, confounding
# --------------------------------------------------------------------------


def _labels(frame: pd.DataFrame, column: str | None) -> np.ndarray | None:
    if not column or column not in frame.columns:
        return None
    return frame[column].astype("string").str.strip().str.lower().fillna("").to_numpy(dtype=object)


def _unit_column(columns: Iterable[str], request: DoseResponseRequest) -> str | None:
    if request.dose_unit_column:
        return request.dose_unit_column
    candidate = f"{request.dose_column}Unit"
    return candidate if candidate in set(map(str, columns)) else None


def _doses_and_roles(frame: pd.DataFrame, request: DoseResponseRequest) -> tuple[np.ndarray, np.ndarray, DoseValues]:
    """Parsed dose and role (vehicle/poscon/treated/undosed) per row.

    Control rows are not parsed: a ``negcon`` well is dose 0 whatever its dose cell says (often the
    vehicle's own % or blank), and a ``poscon`` well is used for normalisation only.
    """
    n = len(frame)
    control = _labels(frame, request.control_column)
    negcon = np.zeros(n, dtype=bool) if control is None else control == request.negcon_label.strip().lower()
    poscon = np.zeros(n, dtype=bool)
    if control is not None and request.poscon_label:
        poscon = control == request.poscon_label.strip().lower()
    negcon &= ~poscon
    dosed = ~(negcon | poscon)
    unit_col = _unit_column(frame.columns, request)
    units: np.ndarray | str | None = request.dose_unit
    if unit_col is not None:
        cells = frame[unit_col].to_numpy(dtype=object)
        units = np.array([request.dose_unit if _is_missing(u) else u for u in cells], dtype=object)[dosed]
    parsed = parse_dose_column(
        frame[request.dose_column].to_numpy(dtype=object)[dosed],
        units,
        to=request.display_unit,
        column=request.dose_column,
    )
    doses = np.full(n, np.nan)
    doses[dosed] = parsed.doses
    doses[negcon] = 0.0
    with np.errstate(invalid="ignore"):
        roles = np.select(
            [poscon, doses == 0.0, doses > 0.0],
            ["poscon", "vehicle", "treated"],
            default="undosed",
        ).astype(object)
    return doses, roles, parsed


def normalize(
    wells: pd.DataFrame,
    method: DoseNormalization,
    *,
    value: str = "value",
    sd: str = "sd",
    role: str = "role",
    plate: str | None = PLATE_COLUMN,
) -> pd.DataFrame:
    """Add ``response`` and ``response_sd`` (``sd`` on the response scale) to a well table.

    ``percent_of_vehicle``: 100 x value / median(vehicle). ``percent_inhibition``:
    100 x (median(vehicle) - value) / (median(vehicle) - median(poscon)), so vehicle wells sit at 0%
    and positive controls at 100%. ``robust_z_vehicle``: (value - median(vehicle)) / (1.4826 x MAD of
    the vehicle wells). Each plate is normalised against its own controls when ``plate`` is a column;
    ``plate=None`` normalises against every control well. ``role`` holds ``vehicle``/``poscon``.
    Raises ``ValueError`` naming the plate when the controls a method needs are missing.
    """
    method = as_literal(str(method), DOSE_NORMALIZATIONS, field="normalization")
    out = wells.copy()
    v = pd.to_numeric(out[value], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    s = (
        pd.to_numeric(out[sd], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        if sd in out.columns
        else np.full(len(out), np.nan)
    )
    if method == "none":
        out["response"], out["response_sd"] = v, s
        return out
    roles = out[role].to_numpy(dtype=object)
    if plate is not None and plate in out.columns:
        blocks = {k: np.asarray(i) for k, i in out.groupby(plate, sort=True, dropna=False).indices.items()}
    else:
        blocks = {None: np.arange(len(out))}
    response = np.full(len(out), np.nan)
    response_sd = np.full(len(out), np.nan)
    for key, idx in blocks.items():
        where = "" if key is None else f" on plate {key!r}"
        vv, rr = v[idx], roles[idx]
        vehicle = vv[(rr == "vehicle") & np.isfinite(vv)]
        if vehicle.size == 0:
            raise ValueError(
                f"normalization={method!r} needs vehicle wells (dose 0, or the negcon label in the control column)"
                f"{where}, and there are none. Add vehicle wells to the plate map, normalise across plates "
                "(normalize_per_plate off) or use normalization 'none'."
            )
        center = float(np.median(vehicle))
        if method == "percent_of_vehicle":
            if center == 0.0:
                raise ValueError(
                    f"percent_of_vehicle: the vehicle median is 0{where}, so a percentage of it is undefined. "
                    "Use percent_inhibition, robust_z_vehicle or 'none'."
                )
            slope, offset = 100.0 / center, 0.0
        elif method == "percent_inhibition":
            positive = vv[(rr == "poscon") & np.isfinite(vv)]
            if positive.size == 0:
                raise ValueError(
                    f"percent_inhibition needs positive-control wells (the poscon label in the control column)"
                    f"{where}, and there are none. Label them in the plate map or use percent_of_vehicle."
                )
            span = center - float(np.median(positive))
            if span == 0.0:
                raise ValueError(
                    f"percent_inhibition: vehicle and positive-control medians are equal{where}, so the assay "
                    "window is zero. Check the control labels."
                )
            slope, offset = -100.0 / span, 100.0 * center / span
        else:
            mad = _MAD_SCALE * float(np.median(np.abs(vehicle - center)))
            if vehicle.size < 2 or mad == 0.0:
                raise ValueError(
                    f"robust_z_vehicle needs at least two vehicle wells with different values{where} (MAD = 0). "
                    "Use percent_of_vehicle or 'none'."
                )
            slope, offset = 1.0 / mad, -center / mad
        response[idx] = slope * vv + offset
        response_sd[idx] = abs(slope) * s[idx]
    out["response"], out["response_sd"] = response, response_sd
    return out


def confounding_check(
    wells: pd.DataFrame,
    *,
    dose: str = "dose",
    batch_columns: Sequence[str] = ("Metadata_Plate", "Metadata_Batch", "project"),
) -> list[str]:
    """Batch columns confounded with dose: every dosed level comes from a single batch, of two or more.

    Only wells with a dose above 0 are judged (vehicle wells usually sit on every plate and would hide
    the problem). A balanced design, where each dose occurs in several batches, or a group that sits
    in one batch altogether, passes.
    """
    frame = wells.assign(**{dose: pd.to_numeric(wells[dose], errors="coerce")})
    dosed = frame[(frame[dose] > 0).to_numpy(dtype=bool)]
    confounded: list[str] = []
    for column in batch_columns:
        if column not in dosed.columns:
            continue
        sub = dosed[[dose, column]].dropna()
        if sub[column].nunique() < 2:
            continue
        if (sub.groupby(dose)[column].nunique() == 1).all():
            confounded.append(column)
    return confounded


# --------------------------------------------------------------------------
# Dose axis
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DoseAxis:
    """Layout of a log10 dose axis (plotly ``type="log"``: ``range_log10`` is in decades).

    Vehicle wells are drawn at ``vehicle_x``, one dilution step (``step``) below the lowest dose,
    behind an axis-break marker at ``break_x`` and a tick labelled ``vehicle``.
    """

    title: str
    tickvals: list[float]
    ticktext: list[str]
    range_log10: tuple[float, float]
    vehicle_x: float | None
    break_x: float | None
    step: float


def _display_unit(unit: str) -> str:
    return "µ" + unit[1:] if unit.startswith("u") else unit


def dose_axis(doses: Iterable[float], unit: str | None = None, *, label: str = "Concentration") -> DoseAxis:
    """Decade ticks over the doses, plus a ``vehicle`` tick below the lowest dose when any dose is 0.

    The placeholder step is the median ratio between consecutive distinct doses (the dilution
    factor), or one decade when there is a single dose.
    """
    x = np.asarray(list(doses), dtype=float)
    x = x[np.isfinite(x)]
    positive = np.unique(x[x > 0])
    if positive.size == 0:
        raise ValueError("dose_axis needs at least one dose above 0 to lay out a log axis.")
    lo, hi = float(positive[0]), float(positive[-1])
    ratios = positive[1:] / positive[:-1]
    step = float(np.median(ratios)) if ratios.size else 10.0
    step = step if step > 1.0 else 10.0
    has_vehicle = bool(np.any(x == 0))
    vehicle_x = lo / step if has_vehicle else None
    break_x = lo / math.sqrt(step) if has_vehicle else None
    pad = 0.15
    left = math.log10(vehicle_x if vehicle_x is not None else lo) - pad
    right = math.log10(hi) + pad
    floor = break_x if break_x is not None else 10.0**left
    decades = [10.0**k for k in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)]
    decades = [d for d in decades if floor < d <= 10.0**right]
    tickvals = ([vehicle_x] if vehicle_x is not None else []) + decades
    ticktext = (["vehicle"] if vehicle_x is not None else []) + [f"{d:.4g}" for d in decades]
    title = f"{label} ({_display_unit(unit)})" if unit else label
    return DoseAxis(title, tickvals, ticktext, (left, right), vehicle_x, break_x, step)


# --------------------------------------------------------------------------
# Request plumbing
# --------------------------------------------------------------------------


def readout_for(request: DoseResponseRequest) -> Readout:
    """The :class:`Readout` a request describes (positive column defaults: predicted_class / feature)."""
    positive = None
    if request.readout == "fraction_positive":
        column = request.positive_column or ("predicted_class" if request.positive_kind == "class" else request.feature)
        positive = PositiveRule(column, request.positive_kind, request.positive_value, request.positive_above)
    return Readout(request.readout, request.feature or None, positive)


def fit_options_for(request: DoseResponseRequest, dose_unit: str | None = None) -> FitOptions:
    """The curve-fit options of a request; a molar ``dose_unit`` enables pEC50."""
    return FitOptions(
        robust=request.robust,
        weighting=request.weighting,
        fixed=dict(request.fixed),
        include_zero_dose=request.include_zero_dose,
        ci_method=request.ci_method,
        n_bootstrap=request.n_bootstrap,
        seed=request.seed,
        exclude_outliers=request.exclude_outliers,
        confidence=request.confidence,
        dose_unit=dose_unit if dose_unit in DOSE_UNITS else None,
    )


def validate_request(request: DoseResponseRequest) -> None:
    """Checks a request can run: readout rule, fit options, curve models and units (raises ``ValueError``)."""
    readout_for(request)
    fit_options_for(request)
    if not request.models:
        raise ValueError("models is empty; list at least one curve model, e.g. constant,hill4,hill3.")
    unknown = [m for m in request.models if m not in MODELS]
    if unknown:
        raise ValueError(f"Unknown curve model(s) {unknown}. Known models: {', '.join(MODELS)}.")
    for name in ("dose_unit", "display_unit"):
        unit = getattr(request, name)
        if unit:
            try:
                concentration_unit(unit)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from None


class WellSummaryStore(Protocol):
    """What :func:`run_dose_response` needs from the Data Viewer's store.

    ``group_summary`` must return one row per ``keys`` group (plus ``scene_id`` at ``level="site"``)
    with ``value``, ``sd``, ``n_objects`` and ``n_sites``, computed like :func:`aggregate_wells` for
    ``statistic`` (one of the request readouts), with every filter of ``spec`` except the scene.
    ``positive`` is a class or threshold :class:`PositiveRule` for ``fraction_positive``.
    """

    def all_columns(self) -> list[str]: ...

    def group_summary(
        self,
        value_col: str | None,
        keys: Sequence[str],
        statistic: str,
        spec: Any = None,
        positive: PositiveRule | None = None,
        level: str = "well",
    ) -> pd.DataFrame: ...

    def get_table_page(
        self,
        columns: list[str],
        spec: Any = None,
        limit: int = 200,
        offset: int = 0,
        order_by: str | None = None,
        desc: bool = False,
    ) -> pd.DataFrame: ...


def _required_columns(request: DoseResponseRequest, readout: Readout) -> dict[str, str | None]:
    needed: dict[str, str | None] = {"dose_column": request.dose_column, "group_column": request.group_column}
    if readout.statistic in ("median", "mean", "sum"):
        needed["feature"] = readout.feature
    if readout.positive is not None:
        needed["positive_column"] = readout.positive.column
    if request.classes:
        needed["classes_column"] = request.classes_column
    needed["dose_unit_column"] = request.dose_unit_column
    if request.normalization == "percent_inhibition":
        needed["control_column"] = request.control_column
    return needed


def _carried_columns(columns: Iterable[str], request: DoseResponseRequest) -> list[str]:
    """Columns that define a well besides plate/well: dose, unit, group, control and batch columns."""
    present = set(map(str, columns))
    wanted = [
        request.dose_column,
        _unit_column(present, request),
        request.group_column,
        request.control_column,
        *request.batch_columns,
    ]
    return [c for c in dict.fromkeys(w for w in wanted if w) if c in present and c not in (PLATE_COLUMN, WELL_COLUMN)]


_SUMMARY_COLUMNS = frozenset({"value", "sd", "n_objects", "n_sites", "n_positive"})


def _counts_with_empty_sites(
    store: WellSummaryStore, keys: list[str], counted: Any, every: Any, by_well: bool
) -> pd.DataFrame:
    """Objects ``counted`` selects, per site and well, with a site holding none of them at 0.

    The store twin of ``aggregate_wells(counted=...)``: the sites (and so each well's ``n_sites``)
    come from ``every``, the spec without the class filter, and the counts from ``counted``.
    Counting under the class filter alone dropped every row of a site without the classes, so a
    well a drug emptied vanished instead of being fitted at 0.
    """
    sites = store.group_summary(None, keys, "count", spec=every, level="site")
    hits = store.group_summary(None, keys, "count", spec=counted, level="site")
    if not hits["n_objects"].any():
        raise ValueError("No objects left to aggregate; check the feature table and the class filter.")
    on = [c for c in sites.columns if c in hits.columns and c not in _SUMMARY_COLUMNS]
    n = sites[on].merge(hits[[*on, "n_objects"]], on=on, how="left")["n_objects"].fillna(0).to_numpy(dtype="int64")
    sites = sites[on].assign(value=n.astype(float), sd=np.nan, n_objects=n, n_sites=1)
    if not by_well:
        return sites
    well_keys = [c for c in store.group_summary(None, keys, "count", spec=every).columns if c not in _SUMMARY_COLUMNS]
    sites = sites[sites[WELL_COLUMN].notna().to_numpy(dtype=bool)]
    return _summarize(sites[[*well_keys, "value", "n_objects"]], well_keys, "count", from_objects=False)


def _store_wells(
    store: WellSummaryStore, request: DoseResponseRequest, readout: Readout, spec: Any, notes: list[str]
) -> tuple[pd.DataFrame, bool]:
    columns = list(store.all_columns())
    _check_columns(columns, _required_columns(request, readout), "the Data Viewer store")
    # Dose-response pools every scene (each scene is one site of a well), so the scene selectors are dropped:
    # the single scene and a several-scene pick alike.
    spec = replace(spec if spec is not None else FilterSpec(), scene=None, scenes=())
    # A count of the classes keeps the sites of every object, so a well with none of them counts 0.
    every_site = replace(spec, classes=()) if request.classes and readout.statistic == "count" else None
    if request.classes:
        spec = replace(spec, classes=request.classes, classes_column=request.classes_column)
    rule = readout.positive
    if rule is not None and rule.kind == "vehicle_percentile":
        probe = [rule.column, *(c for c in _carried_columns(columns, request) if c != rule.column)]
        rows = store.get_table_page(probe, spec=spec, limit=_MAX_THRESHOLD_ROWS)
        if len(rows) >= _MAX_THRESHOLD_ROWS:
            raise ValueError(
                f"Too many objects ({len(rows)}+) to compute a vehicle-percentile threshold; filter the data or "
                "set a fixed threshold."
            )
        _, roles, _ = _doses_and_roles(rows, request)
        rule = resolve_positive_rule(rule, rows, roles == "vehicle")
    by_well = request.aggregation_level == "well" and WELL_COLUMN in columns
    if request.aggregation_level == "well" and not by_well:
        notes.append(f"No {WELL_COLUMN} column: each site (scene) was fitted as its own well.")
    keys = [c for c in (PLATE_COLUMN, WELL_COLUMN) if c in columns] + _carried_columns(columns, request)
    if every_site is not None:
        wells = _counts_with_empty_sites(store, keys, spec, every_site, by_well)
    else:
        wells = store.group_summary(
            readout.feature, keys, readout.statistic, spec=spec, positive=rule, level="well" if by_well else "site"
        )
    if "value" not in wells.columns:
        source = {"count": "n_objects", "fraction_positive": "fraction_positive"}.get(readout.statistic)
        if source in wells.columns:
            wells = wells.assign(value=wells[source])
    for column, default in (("sd", np.nan), ("n_sites", 1)):
        if column not in wells.columns:
            wells = wells.assign(**{column: default})
    _check_columns(wells.columns, {"value": "value", "n_objects": "n_objects"}, "the store's group_summary result")
    return wells, by_well


def _default_feature_table(root: Path) -> Path:
    """The table the Data Viewer reads (its own discovery), so a headless run fits the same objects."""
    _, _, files = _resolve_features(root)
    if not files:
        raise FileNotFoundError(
            f"No feature table under {root / 'features'} (features.parquet, features.csv or "
            "<source>_features_<timestamp>.csv). Run the features stage first, or set feature_table."
        )
    return files[0] if len(files) == 1 else files[0].parent  # a parquet dataset directory


def _table_columns(path: Path) -> list[str]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        schema_file = next(path.glob("*.parquet"), path) if path.is_dir() else path
        return list(pq.read_schema(schema_file).names)
    if path.suffix == ".csv":
        return [str(c) for c in pd.read_csv(win_safe_path(path), nrows=0).columns]
    raise ValueError(f"Feature table must be .parquet or .csv, got {path.name}.")


def _read_plate_map(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Plate map {path} does not exist; fix plate_map or create it in the Data Viewer.")
    table = pd.read_csv(win_safe_path(path), dtype="string")
    if SITE_COLUMN not in table.columns:
        raise ValueError(f"Plate map {path} has no {SITE_COLUMN!r} column; it needs one row per scene keyed on it.")
    blank = int(table[SITE_COLUMN].isna().sum())
    if blank:
        raise ValueError(f"Plate map {path} has {blank} row(s) with no {SITE_COLUMN}; fill them in or delete them.")
    duplicated = table[SITE_COLUMN].duplicated(keep=False)
    if duplicated.any():
        examples = table.loc[duplicated, SITE_COLUMN].drop_duplicates().head(3).tolist()
        raise ValueError(f"Plate map {path} lists scene(s) {examples} more than once; keep one row per scene.")
    return table


def _load_objects(request: DoseResponseRequest, readout: Readout, notes: list[str]) -> pd.DataFrame:
    path = request.feature_table or _default_feature_table(request.output_dir)
    map_path = request.plate_map
    if map_path is None and (request.output_dir / PLATE_MAP_RELPATH).exists():
        map_path = request.output_dir / PLATE_MAP_RELPATH
    plate_map = _read_plate_map(map_path) if map_path is not None else None
    from_map = set(plate_map.columns) - {SITE_COLUMN} if plate_map is not None else set()
    header = _table_columns(path)
    wanted = {SITE_COLUMN, request.classes_column, *(c for c in _required_columns(request, readout).values() if c)}
    wanted |= set(_carried_columns(header, request))
    keep = [c for c in header if (c in wanted or c.startswith(METADATA_PREFIX)) and c not in from_map]
    if path.suffix == ".parquet":
        objects = pd.read_parquet(path, columns=keep)
    else:
        dtypes = {c: t for c, t in metadata_csv_dtypes(path).items() if c in keep}
        objects = pd.read_csv(win_safe_path(path), usecols=keep, dtype=dtypes)
    if plate_map is None:
        return objects
    _check_columns(objects.columns, {"scene column": SITE_COLUMN}, f"feature table {path}")
    overridden = sorted(from_map & set(header))
    if overridden:
        logger.info("Plate map %s overrides feature-table column(s) %s", map_path, overridden)
    key = "__plate_map_scene__"
    joined = objects.assign(**{key: objects[SITE_COLUMN].astype("string")}).merge(
        plate_map.drop(columns=[SITE_COLUMN]).assign(**{key: plate_map[SITE_COLUMN]}), on=key, how="left"
    )
    matched = joined[key].isin(plate_map[SITE_COLUMN]).fillna(False).to_numpy(dtype=bool)
    if not matched.all():
        n_scenes = joined.loc[~matched, key].nunique(dropna=False)
        notes.append(f"{n_scenes} scene(s) of the feature table are not in the plate map {map_path}.")
    return joined.drop(columns=[key])


def _frame_wells(request: DoseResponseRequest, readout: Readout, notes: list[str]) -> tuple[pd.DataFrame, bool]:
    objects = _load_objects(request, readout, notes)
    _check_columns(objects.columns, {"scene column": SITE_COLUMN, **_required_columns(request, readout)}, "the objects")
    counted = None
    if request.classes:
        keep = objects[request.classes_column].astype("string").isin(request.classes).fillna(False).to_numpy(dtype=bool)
        if readout.statistic == "count":
            counted = keep  # a well with none of the classes counts 0; dropping its rows would drop the well
        else:
            objects = objects[keep]
    if objects.empty or (counted is not None and not counted.any()):
        raise ValueError("No objects left to aggregate; check the feature table and the class filter.")
    rule = readout.positive
    if rule is not None and rule.kind == "vehicle_percentile":
        _, roles, _ = _doses_and_roles(objects, request)
        readout = replace(readout, positive=resolve_positive_rule(rule, objects, roles == "vehicle"))
    by_well = request.aggregation_level == "well" and WELL_COLUMN in objects.columns
    if request.aggregation_level == "well" and not by_well:
        notes.append(f"No {WELL_COLUMN} column: each site (scene) was fitted as its own well.")
    if by_well:
        no_well = int(objects[WELL_COLUMN].isna().sum())
        if no_well:
            notes.append(f"{no_well} objects have no {WELL_COLUMN} and were left out.")
    wells = aggregate_wells(
        objects,
        readout,
        keys=_carried_columns(objects.columns, request),
        level=request.aggregation_level,
        counted=counted,
    )
    return wells, by_well


def _group_label(value: object) -> str:
    return "(missing)" if _is_missing(value) else str(value)


def _fit_frame(
    wells: pd.DataFrame, request: DoseResponseRequest
) -> tuple[pd.DataFrame, list[str | None], dict[str | None, list[str]]]:
    """The points each group is fitted on, vehicle wells repeated in every group they anchor.

    A vehicle well whose group value is a fitted group (a compound's own vehicle) stays there; any other
    vehicle well (``DMSO``, blank) is shared with every group on the same plate(s).
    """
    roles = wells["role"].to_numpy(dtype=object)
    treated, vehicle = roles == "treated", roles == "vehicle"
    if not treated.any():
        raise ValueError(
            f"No well has a dose above 0 in {request.dose_column!r}; set the doses in the plate map or choose "
            "another dose column."
        )
    if request.group_column:
        labels = np.array([_group_label(v) for v in wells[request.group_column].to_numpy(dtype=object)], dtype=object)
        groups: list[str | None] = sorted(set(labels[treated]))
        shared = vehicle & ~np.isin(labels, groups)
    else:
        labels = np.full(len(wells), None, dtype=object)
        groups = [None]
        shared = np.zeros(len(wells), dtype=bool)
    plates = (
        np.array([_group_label(p) for p in wells[PLATE_COLUMN].to_numpy(dtype=object)], dtype=object)
        if PLATE_COLUMN in wells.columns
        else None
    )
    parts: list[pd.DataFrame] = []
    confounded: dict[str | None, list[str]] = {}
    for group in groups:
        own = (treated | vehicle) if group is None else (labels == group) & (treated | vehicle)
        take = own | shared
        if plates is not None and shared.any():
            take = own | (shared & np.isin(plates, list(set(plates[own & treated]))))
        part = wells[take].assign(fit_group=group, __well_row__=np.flatnonzero(take))
        confounded[group] = confounding_check(part, dose="dose", batch_columns=request.batch_columns)
        parts.append(part)
    return pd.concat(parts, ignore_index=True), groups, confounded


def _weight_column(frame: pd.DataFrame, request: DoseResponseRequest, by_well: bool, notes: list[str]) -> str | None:
    """The column of per-point weights the fit reads (``None``: unweighted), added to ``frame``.

    ``inverse_variance`` weights each well by 1/variance of its value, from the spread of its sites. A
    well whose sites all agree (sd 0: a count or a fraction that is 0 at every site, as in the wells a
    drug empties) would weigh infinitely; it gets the median weight of the wells with a spread in its
    fit group instead. A well with no spread at all (one site) cannot be weighted and is left out of
    the fit, unless no well of its fit group has a spread: that group is fitted unweighted. ``notes``
    says how many wells each rule touched.
    """
    if request.weighting == "binomial":
        return "n_objects"
    if request.weighting != "inverse_variance":
        return None
    count = pd.to_numeric(frame["n_sites" if by_well else "n_objects"], errors="coerce").to_numpy(dtype=float)
    sd = frame["response_sd"].to_numpy(dtype=float)
    # A median/mean of m values has variance sd^2/m; a sum/count is their total, with variance m*sd^2.
    total = request.readout in ("sum", "count")
    with np.errstate(divide="ignore", invalid="ignore"):
        weight = np.where(sd > 0, 1.0 / (count * sd**2) if total else count / sd**2, np.nan)
    groups = frame["fit_group"]
    has_spread = (
        pd.Series(sd > 0, index=frame.index)
        .groupby(groups, dropna=False, sort=False)
        .transform("any")
        .to_numpy(dtype=bool)
    )
    agree = (sd == 0) & has_spread
    if agree.any():
        spread = pd.Series(np.where(sd > 0, weight, np.nan), index=frame.index)
        typical = spread.groupby(groups, dropna=False, sort=False).transform("median")
        weight = np.where(agree, typical.to_numpy(dtype=float), weight)
        notes.append(
            f"{frame.loc[agree, '__well_row__'].nunique()} well(s) have the same value at every site (sd 0, e.g. a "
            "count of 0); inverse-variance weighting gives each the median weight of its group's wells instead "
            "of an infinite one."
        )
    # A group where no well has a per-site spread has no inverse variance to give any of its wells (its
    # median weight is NaN); it is fitted unweighted rather than losing every well.
    flat = ~has_spread & np.isfinite(frame["response"].to_numpy(dtype=float))
    if flat.any():
        weight = np.where(flat, 1.0, weight)
        notes.append(
            f"{groups[flat].nunique(dropna=False)} fit group(s) have no well with a per-site spread, so "
            f"inverse-variance weighting cannot apply there; their {frame.loc[flat, '__well_row__'].nunique()} "
            "well(s) are fitted unweighted."
        )
    frame["weight"] = weight
    unweighted = ~np.isfinite(weight) & np.isfinite(frame["response"].to_numpy(dtype=float))
    if unweighted.any():
        notes.append(
            f"{frame.loc[unweighted, '__well_row__'].nunique()} well(s) have no spread to weight by (a single "
            "site, or a readout with no per-site SD); inverse-variance weighting leaves them out of the fit."
        )
    return "weight"


def _order_columns(frame: pd.DataFrame, request: DoseResponseRequest) -> pd.DataFrame:
    front = [
        "fit_group",
        PLATE_COLUMN,
        WELL_COLUMN,
        SITE_COLUMN,
        request.group_column,
        request.dose_column,
        "dose",
        "role",
        "value",
        "sd",
        "n_objects",
        "n_sites",
        "n_positive",
        "response",
        "response_sd",
        "weight",
        "excluded",
    ]
    ordered = [c for c in dict.fromkeys(f for f in front if f) if c in frame.columns]
    return frame[ordered + [c for c in frame.columns if c not in ordered]]


@dataclass(frozen=True)
class PreparedWells:
    """The per-well table a dose-response run fits: readout, parsed dose, role and normalised response.

    ``wells`` has the group keys plus ``value``, ``sd``, ``n_objects``, ``n_sites``, ``dose`` (in
    ``unit``), ``role`` (``treated``/``vehicle``/``poscon``/``undosed``), ``response`` and
    ``response_sd``. ``by_well`` is False when each site (scene) stands for its own well.
    """

    wells: pd.DataFrame
    by_well: bool
    unit: str | None
    notes: tuple[str, ...]


def prepare_wells(
    request: DoseResponseRequest, store: WellSummaryStore | None = None, *, spec: Any = None
) -> PreparedWells:
    """Aggregate, parse and normalise the wells of ``request`` (every step of a run before the fit).

    With ``store`` the wells come from ``store.group_summary`` under ``spec`` (its scene selectors are
    dropped: every scene is a site), else from the feature table plus the plate map. Raises
    ``ValueError`` when no well is left or a dose cannot be parsed.
    """
    readout = readout_for(request)
    notes: list[str] = []
    if store is not None:
        wells, by_well = _store_wells(store, request, readout, spec, notes)
    else:
        wells, by_well = _frame_wells(request, readout, notes)
    if wells.empty:
        raise ValueError("No wells to fit: every object was filtered out or had no readout value.")
    doses, roles, parsed = _doses_and_roles(wells, request)
    wells = wells.assign(dose=doses, role=roles)
    n_undosed = int(np.sum(roles == "undosed"))
    if n_undosed:
        notes.append(f"{n_undosed} well(s) have no dose in {request.dose_column!r} and no control label; not fitted.")
    n_poscon = int(np.sum(roles == "poscon"))
    if n_poscon:
        notes.append(f"{n_poscon} positive-control well(s) are used for normalisation only; not fitted.")
    wells = normalize(wells, request.normalization, plate=PLATE_COLUMN if request.normalize_per_plate else None)
    return PreparedWells(wells, by_well, parsed.unit, tuple(notes))


def _run(request: DoseResponseRequest, store: WellSummaryStore | None, spec: Any) -> DoseResponseResult:
    prepared = prepare_wells(request, store, spec=spec)
    wells, by_well, notes = prepared.wells, prepared.by_well, list(prepared.notes)

    frame, groups, confounded = _fit_frame(wells, request)
    weight_col = _weight_column(frame, request, by_well, notes)
    fits = fit_groups(
        frame,
        "dose",
        "response",
        "fit_group" if request.group_column else None,
        request.models,
        weight_col=weight_col,
        options=fit_options_for(request, prepared.unit),
        criterion=request.criterion,
    )
    frame["excluded"] = False
    for group in groups:
        group_fits = [f for f in fits if f.group == group]
        for fit in group_fits:
            if confounded[group]:
                fit.flags.append("confounded_with_batch")
        shown = next((f for f in group_fits if f.best), next((f for f in group_fits if f.ok), None))
        if shown is None:
            reason = group_fits[0].message if group_fits else "no model ran"
            notes.append(f"{group or 'All wells'}: no model could be fitted ({reason}).")
            continue
        frame.loc[shown.excluded, "excluded"] = True
        if confounded[group]:
            notes.append(
                f"{group or 'All wells'}: every dose comes from a single {', '.join(confounded[group])}, so the dose "
                "effect cannot be separated from a batch effect."
            )
    n_wells = int(frame["__well_row__"].nunique())
    frame = _order_columns(frame.drop(columns=["__well_row__"]), request)
    flags = sorted({flag.partition(":")[0] for f in fits if f.best for flag in f.flags})
    for note in notes:
        logger.info("Dose-response: %s", note)

    result = DoseResponseResult(
        analysis_id=request.analysis_id,
        run_id=request.run_id,
        fits=fits,
        wells=frame,
        n_wells=n_wells,
        n_groups=len(groups),
        dose_unit=prepared.unit,
        flags=flags,
        warnings=notes,
    )
    if request.write_outputs:
        out_dir = request.output_dir / OUTPUT_DIRNAME
        out_dir.mkdir(parents=True, exist_ok=True)
        result.output_dir = out_dir
        result.wells_path = out_dir / "wells.csv"
        result.fits_path = out_dir / "fits.csv"
        frame.to_csv(result.wells_path, index=False, lineterminator="\n")
        fits_to_frame(fits).to_csv(result.fits_path, index=False, lineterminator="\n")
    return result


def run_dose_response(
    request: DoseResponseRequest, store: WellSummaryStore | None = None, *, spec: Any = None
) -> DoseResponseResult:
    """Aggregate, normalise and fit a dose-response request.

    With ``store`` (the Data Viewer's ``TrackDataStore``) the wells come from ``store.group_summary``
    under ``spec`` (its scene is ignored: every scene is a site) plus ``request.classes``; without it
    the feature table is read and the plate map joined on ``scene_id``. One curve set is fitted per
    ``group_column`` value; each fit carries ``confounded_with_batch`` when dose is nested in a batch.
    Data and configuration problems come back as ``success=False`` with an actionable
    ``error_message``; outputs go to ``<output_dir>/dose_response/`` when ``write_outputs`` is on.
    """
    started_at = datetime.now().isoformat()
    start = time.perf_counter()
    with context_scope(analysis_id=request.analysis_id, run_id=request.run_id, stage="dose_response"):
        logger.info(
            "Dose-response: %s of %r by %r per %s, models %s",
            request.readout,
            request.feature,
            request.dose_column,
            request.group_column or "all wells",
            list(request.models),
        )
        try:
            validate_request(request)
            result = _run(request, store, spec)
        except (ValueError, FileNotFoundError) as exc:
            logger.error("Dose-response failed: %s", exc)
            result = DoseResponseResult(
                analysis_id=request.analysis_id, run_id=request.run_id, success=False, error_message=str(exc)
            )
        else:
            logger.info("Dose-response: %d wells, %d group(s), flags %s", result.n_wells, result.n_groups, result.flags)
    result.started_at = started_at
    result.completed_at = datetime.now().isoformat()
    result.duration_seconds = time.perf_counter() - start
    return result


# --------------------------------------------------------------------------
# Data Viewer chart
# --------------------------------------------------------------------------

#: The per-well readout the Data Viewer's ``dose_response`` chart plots: the median of the Y feature.
VIEW_READOUT: DoseReadout = "median"

# Metadata columns that never define a dose-response curve: one curve per well or site is no curve.
_NOT_A_GROUP = frozenset({WELL_COLUMN, "Metadata_Site"})


def find_dose_column(columns: Iterable[str], values: Any) -> str | None:
    """The dose column of a store: the first :func:`detect_dose_columns` hit among its ``Metadata_*`` columns.

    ``values(column)`` returns a column's distinct values (the store's ``category_values``). Columns named
    like a dose (conc/dose) are probed first and the rest only when none of those holds doses, so a plate
    map's ``Metadata_Concentration`` is found with one query.
    """
    candidates = [c for c in dose_column_candidates(columns) if c.startswith(METADATA_PREFIX)]
    named = [c for c in candidates if _DOSE_NAME.search(c)]
    for group in (named, [c for c in candidates if c not in named]):
        found = detect_dose_columns({c: list(values(c)) for c in group})
        if found:
            return found[0]
    return None


def dose_group_column(columns: Iterable[str], color_by: str | None, dose_column: str) -> str | None:
    """The column whose values each get their own curve on the viewer's chart, or ``None`` for one curve.

    The chart's Color-by when it is a ``Metadata_*`` column that can define a curve (not the dose, its
    unit, the well or the site), else ``Metadata_Compound`` when the store has it.
    """
    present = set(map(str, columns))
    excluded = {dose_column, f"{dose_column}Unit", *_NOT_A_GROUP}
    if color_by and color_by in present and color_by.startswith(METADATA_PREFIX) and color_by not in excluded:
        return color_by
    return "Metadata_Compound" if "Metadata_Compound" in present - excluded else None


@dataclass(frozen=True)
class DoseChartData:
    """What the viewer's ``dose_response`` chart draws (see :func:`dose_chart_data`).

    ``wells`` is the :class:`PreparedWells` table; ``axis`` lays out its log dose axis; ``group_column``
    splits the wells into curves (``None``: one curve); ``by_well`` is False when each scene stands for
    its own well (no ``Metadata_Well`` value in the store).
    """

    wells: pd.DataFrame
    axis: DoseAxis
    feature: str
    dose_column: str
    group_column: str | None
    unit: str | None
    by_well: bool
    notes: tuple[str, ...]


def dose_chart_data(
    store: Any,
    spec: Any,
    feature: str | None,
    *,
    color_by: str | None = None,
    dose_column: str | None = None,
    output_dir: str | Path = ".",
) -> DoseChartData:
    """Per-well medians of ``feature`` against dose, for the Data Viewer's ``dose_response`` chart.

    ``store`` is the viewer's store (``all_columns``, ``category_values``, ``group_summary``). The wells
    come from ``store.group_summary`` under ``spec`` with its scene selectors dropped, so the chart covers
    the whole plate whichever scene the rail shows. ``dose_column`` defaults to :func:`find_dose_column`;
    wells are the ``Metadata_Well`` values when the store has any, else one per scene. Raises
    ``ValueError`` saying what to change when there is nothing to plot.
    """
    columns = list(store.all_columns())
    dose_column = dose_column or find_dose_column(columns, store.category_values)
    if dose_column is None:
        raise ValueError(
            "No dose column: a dose-response chart needs a concentration per scene. Add them with "
            "Data > Edit plate map (Metadata_Concentration), or run features with a plate metadata table."
        )
    if not feature or feature not in columns:
        raise ValueError("Pick a numeric Y feature: the chart plots its median per well against dose.")
    has_wells = WELL_COLUMN in columns and bool(store.category_values(WELL_COLUMN))
    request = DoseResponseRequest(
        output_dir=Path(output_dir).resolve(),  # nothing is written (write_outputs=False)
        feature=feature,
        dose_column=dose_column,
        group_column=dose_group_column(columns, color_by, dose_column),
        readout=VIEW_READOUT,
        aggregation_level="well" if has_wells else "site",
        models=("constant",),
        write_outputs=False,
    )
    prepared = prepare_wells(request, store, spec=spec)
    dosed = prepared.wells["role"].isin(("treated", "vehicle")).to_numpy(dtype=bool)
    axis = dose_axis(prepared.wells.loc[dosed, "dose"], prepared.unit, label=dose_column.removeprefix(METADATA_PREFIX))
    return DoseChartData(
        wells=prepared.wells,
        axis=axis,
        feature=feature,
        dose_column=dose_column,
        group_column=request.group_column,
        unit=prepared.unit,
        by_well=prepared.by_well,
        notes=prepared.notes,
    )
