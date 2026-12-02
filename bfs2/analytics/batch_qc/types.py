"""Typed contracts shared by every batch-QC module.

Every result is a frozen dataclass with ``to_dict()``/``from_dict()`` so a
report can be written as JSON, read back by the viewer or the assistant, and
compared for equality in tests. Undefined numbers are ``None``, never NaN or
inf: JSON has no spelling for either, and a NaN that survives into a table
reads as a measurement.

Severity labels are always stored next to the numbers and the rubric that
produced them. :class:`SeverityRubric` holds every threshold in one place, so
a UI or CLI override regrades a report without recomputing a single metric.
"""

from __future__ import annotations

import dataclasses
import math
import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Self

import numpy as np
import pandas as pd

Grade = Literal["none", "mild", "moderate", "severe", "n/a"]
GRADES: tuple[str, ...] = ("none", "mild", "moderate", "severe")
NOT_AVAILABLE: Grade = "n/a"

Attribution = Literal["none", "technical-confirmed", "between-unit", "technical-likely", "unattributable"]
ATTRIBUTIONS: tuple[str, ...] = ("none", "technical-confirmed", "between-unit", "technical-likely", "unattributable")

SCHEMA_VERSION = 1


def _jsonable(value: Any) -> Any:
    """Recursively convert a contract value into plain JSON types."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return value.to_dict() if hasattr(value, "to_dict") else _fields_to_dict(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _fields_to_dict(obj: Any, skip: tuple[str, ...] = ()) -> dict[str, Any]:
    return {f.name: _jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj) if f.name not in skip}


def _convert(hint: Any, value: Any) -> Any:
    """Rebuild ``value`` (from JSON) as the type ``hint`` describes."""
    if value is None:
        return None
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(hint) if a is not type(None)]
        return _convert(args[0], value) if len(args) == 1 else value
    if isinstance(hint, type) and dataclasses.is_dataclass(hint):
        return _from_fields(hint, value)
    if origin is tuple:
        items = typing.get_args(hint)
        if len(items) == 2 and items[1] is Ellipsis:
            return tuple(_convert(items[0], v) for v in value)
        return tuple(_convert(a, v) for a, v in zip(items, value, strict=False))
    if origin is dict:
        _, value_hint = typing.get_args(hint)
        return {k: _convert(value_hint, v) for k, v in value.items()}
    if hint is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


def _from_fields[T](cls: type[T], data: dict[str, Any]) -> T:
    hints = typing.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"{cls.__name__}.from_dict got unknown keys {unknown}. Known keys: {sorted(known)}")
    kwargs = {name: _convert(hints[name], value) for name, value in data.items()}
    return cls(**kwargs)


class _Contract:
    """``to_dict``/``from_dict`` for frozen contract dataclasses.

    ``from_dict`` fills every key it is not given with the field default, so a
    partial dict (a rubric override, say) is enough.
    """

    def to_dict(self) -> dict[str, Any]:
        return _fields_to_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        return _from_fields(cls, dict(data))


def _check_thresholds(name: str, values: tuple[float, float, float]) -> None:
    if len(values) != 3 or not (0 <= values[0] < values[1] < values[2]):
        raise ValueError(
            f"SeverityRubric.{name} must be three increasing non-negative cut-offs (mild, moderate, severe), "
            f"got {values!r}. Example: (0.01, 0.06, 0.14)."
        )


@dataclass(frozen=True)
class SeverityRubric(_Contract):
    """Every threshold that turns a number into a label.

    Grades: ``none < t1 <= mild < t2 <= moderate < t3 <= severe`` (the lower
    bound of each band is inclusive). The defaults follow the eta-squared
    convention (Cohen 1988) for ``eps2`` and were checked against the
    laser-power set; they are defaults, not facts, and are meant to be edited.
    """

    eps2: tuple[float, float, float] = (0.01, 0.06, 0.14)
    unit_omega2: tuple[float, float, float] = (0.10, 0.25, 0.50)
    classifier_skill: tuple[float, float, float] = (0.10, 0.30, 0.60)
    # Cramér's V of batch against a biology column: below `confounding_v_low`
    # a shift without a bridge is "technical-likely"; at or above
    # `confounding_v_high` it is "unattributable".
    confounding_v_low: float = 0.3
    confounding_v_high: float = 0.9
    # Data-completeness flags.
    nan_rate: float = 0.05
    zero_inflation_delta: float = 0.10
    processing_shift_mad: float = 5.0
    unit_count_z: float = 3.5
    multiplicative_corr: float = 0.9
    # Two batches whose numeric channel setting (laser power, exposure) differs
    # by at most this relative amount count as the same setting.
    setting_rel_tolerance: float = 0.05

    def __post_init__(self) -> None:
        for name in ("eps2", "unit_omega2", "classifier_skill"):
            _check_thresholds(name, getattr(self, name))
        if not 0 <= self.confounding_v_low < self.confounding_v_high <= 1:
            raise ValueError(
                "SeverityRubric needs 0 <= confounding_v_low < confounding_v_high <= 1, "
                f"got {self.confounding_v_low!r} and {self.confounding_v_high!r}."
            )
        for name in ("nan_rate", "zero_inflation_delta", "setting_rel_tolerance"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"SeverityRubric.{name} is a fraction in [0, 1], got {getattr(self, name)!r}.")
        for name in ("processing_shift_mad", "unit_count_z"):
            if getattr(self, name) <= 0:
                raise ValueError(f"SeverityRubric.{name} must be positive, got {getattr(self, name)!r}.")
        if not -1 <= self.multiplicative_corr <= 1:
            raise ValueError(f"SeverityRubric.multiplicative_corr is a correlation, got {self.multiplicative_corr!r}.")


@dataclass(frozen=True)
class FeatureStat(_Contract):
    """Cell-level batch statistics for one feature (on the per-batch sample)."""

    feature: str
    group: str
    n: int
    eps2: float | None
    rsmd: float | None
    ks_max: float | None
    log2_median_ratio: float | None
    median_shift_mad: float | None
    scale_ratio: float | None
    multiplicative: bool
    batch_n: dict[str, int] = field(default_factory=dict)
    batch_median: dict[str, float] = field(default_factory=dict)
    batch_mad: dict[str, float] = field(default_factory=dict)
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class UnitStat(_Contract):
    """Unit-level (scene/well median) batch statistics for one feature."""

    feature: str
    group: str
    n_units: int
    omega2: float | None
    units_per_batch: dict[str, int] = field(default_factory=dict)
    covariate_rho: dict[str, float | None] = field(default_factory=dict)


@dataclass(frozen=True)
class CompletenessStat(_Contract):
    """Missing, zero and constant values of one column, per batch (all rows)."""

    feature: str
    nan_rate: dict[str, float]
    zero_rate: dict[str, float]
    constant_in: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()

    @property
    def processing_suspect(self) -> bool:
        """Missing, all-zero or constant in some batch: a pipeline defect, not a batch effect."""
        return any(f.split(":", 1)[0] in ("missing_in", "all_zero_in", "constant_in") for f in self.flags)


@dataclass(frozen=True)
class BridgeUnit(_Contract):
    """A unit (well, control label, stage position) imaged in two or more batches.

    ``plate`` is the ``Metadata_Plate`` the unit is on when the table has that column (every plate has
    an A01); None without one, and for a control unit.
    """

    column: str
    value: str
    batches: tuple[str, ...]
    n_cells: tuple[int, ...]
    plate: str | None = None

    @property
    def label(self) -> str:
        """The unit as a person names it: ``P1 A01`` with a plate, else the bare value."""
        return f"{self.plate} {self.value}" if self.plate else self.value


@dataclass(frozen=True)
class BridgeStat(_Contract):
    """Median eps2 over a group's features between two batches within one bridge unit (``unit``: its label)."""

    group: str
    column: str
    unit: str
    batch_a: str
    batch_b: str
    n_a: int
    n_b: int
    n_features: int
    eps2_median: float | None


@dataclass(frozen=True)
class MixingStat(_Contract):
    """One multivariate batch-mixing metric for one feature group."""

    group: str
    metric: str
    value: float | None
    n_cells: int
    n_features: int
    seconds: float
    details: dict[str, float | None] = field(default_factory=dict)
    note: str = ""


@dataclass(frozen=True)
class ConfoundingStat(_Contract):
    """How strongly batch and one biology column go together."""

    column: str
    cramers_v: float | None
    n_levels: int
    confined_levels: tuple[str, ...] = ()


@dataclass(frozen=True)
class DesignInfo(_Contract):
    """What the plate layout lets the analysis conclude."""

    batch_column: str
    batches: tuple[str, ...]
    bridges: tuple[BridgeUnit, ...] = ()
    confounding: tuple[ConfoundingStat, ...] = ()
    control_column: str | None = None
    control_label: str | None = None
    batches_without_controls: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def max_cramers_v(self) -> float | None:
        values = [c.cramers_v for c in self.confounding if c.cramers_v is not None]
        return max(values) if values else None

    @property
    def controls_in_every_batch(self) -> bool | None:
        if self.control_column is None:
            return None
        return not self.batches_without_controls


@dataclass(frozen=True)
class UnitOutlier(_Contract):
    """A unit whose object count is far from the pooled median (robust z)."""

    batch: str
    unit: str
    n_objects: int
    robust_z: float


@dataclass(frozen=True)
class SegmentationDrift(_Contract):
    """Objects per unit and object size, by batch."""

    unit_column: str
    batch_units: dict[str, int]
    batch_median_count: dict[str, float]
    count_eps2: float | None
    outliers: tuple[UnitOutlier, ...] = ()
    volume_column: str | None = None
    batch_median_volume: dict[str, float | None] = field(default_factory=dict)
    batch_volume_missing_rate: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class GroupStat(_Contract):
    """A feature group's numbers, its grade under a rubric and its attribution."""

    group: str
    kind: str
    channel: str | None
    n_features: int
    features: tuple[str, ...]
    eps2_median: float | None
    rsmd_median: float | None = None
    ks_median: float | None = None
    abs_log2_ratio_median: float | None = None
    unit_omega2_median: float | None = None
    bridge_residual: float | None = None
    bridges: tuple[BridgeStat, ...] = ()
    classifier_skill: float | None = None
    ilisi: float | None = None
    acquisition_sensitive: bool = False
    grade: Grade = NOT_AVAILABLE
    attribution: Attribution = "none"
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class Recommendation(_Contract):
    """One symptom-to-remedy rule that fired, with the numbers that fired it.

    ``action_kind`` is one of "correct" (a feature-level correction),
    "reprocess" (fix upstream: chain, black reference, segmentation),
    "design" (change the plate layout), "none" (no correction warranted).
    """

    id: str
    title: str
    plain_text: str
    action_kind: str
    method: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    cli: str | None = None
    caveats: tuple[str, ...] = ()
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CorrectionOutcome(_Contract):
    """A correction applied to a frame. ``frame`` is neither serialized nor compared."""

    method: str
    batch_column: str
    columns: tuple[str, ...]
    params: dict[str, Any] = field(default_factory=dict)
    per_batch_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    frame: pd.DataFrame | None = field(default=None, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return _fields_to_dict(self, skip=("frame",))


@dataclass(frozen=True)
class BatchQCReport(_Contract):
    """Everything one batch-QC run measured, graded and recommended."""

    batch_column: str
    batches: tuple[str, ...]
    rubric: SeverityRubric
    overall_grade: Grade = NOT_AVAILABLE
    overall_group: str | None = None
    overall_reason: str = ""
    batch_n: dict[str, int] = field(default_factory=dict)
    groups: tuple[GroupStat, ...] = ()
    features: tuple[FeatureStat, ...] = ()
    units: tuple[UnitStat, ...] = ()
    completeness: tuple[CompletenessStat, ...] = ()
    mixing: tuple[MixingStat, ...] = ()
    design: DesignInfo | None = None
    segmentation: SegmentationDrift | None = None
    recommendations: tuple[Recommendation, ...] = ()
    corrections: tuple[CorrectionOutcome, ...] = ()
    dropped_features: dict[str, str] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    schema_version: int = SCHEMA_VERSION


__all__ = [
    "ATTRIBUTIONS",
    "GRADES",
    "NOT_AVAILABLE",
    "SCHEMA_VERSION",
    "Attribution",
    "BatchQCReport",
    "BridgeStat",
    "BridgeUnit",
    "CompletenessStat",
    "ConfoundingStat",
    "CorrectionOutcome",
    "DesignInfo",
    "FeatureStat",
    "Grade",
    "GroupStat",
    "MixingStat",
    "Recommendation",
    "SegmentationDrift",
    "SeverityRubric",
    "UnitOutlier",
    "UnitStat",
]
