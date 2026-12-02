"""The shared filter state every view reads: one ``dv-filter-state`` store (P1-05).

Every view -- the main chart, each extra panel, the KPI cards, each table panel and
the primary lineage -- takes this ONE store as its filter Input. One callback
collects the rail's filter controls into it:

- a rail filter change runs the collector once, then each view exactly once;
- a control that is re-mounted with the same value, or changes to an equivalent
  one (``None`` and an empty selection), writes nothing, so no view re-renders;
- a later filter extends this one model instead of every view's Input list.

:class:`FilterState` (schema version 2) is the typed model of that payload: the
scenes, the track and object selections, the class chips, the timepoint and
confidence windows, the feature filter rows (FilterSpec v2 numeric predicates),
the category filter rows (ANDed with each other and with the class chips) and the
QC rules, each flag a FilterSpec v2 QC predicate. :meth:`FilterState.to_filter_spec`
maps it onto FilterSpec v2 through ``ViewerContext.filter_spec_fn``. A version 1
payload (the rail's v1 slider rows and single category filter) is migrated on read.

The object selection a lasso makes lives in its own store, :data:`OBJECT_KEYS_ID`
(``{"keys": [[scene, timepoint, object_id], ...], "source": ..., "label": ...}`` or
``None``), which this module creates and the collector reads.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

from bfs2.analytics.store_filters import (
    QC_EDGE,
    QC_SHORT_TRACK,
    QC_SIZE_OUTLIER,
    CategoricalPredicate,
    NumericPredicate,
)
from bfs2.ui.dashboard.context import ViewerContext
from bfs2.ui.dashboard.modes import ALL_SCENES

__all__ = [
    "CATEGORICAL_SPEC_ID",
    "FILTER_CONTROLS",
    "FILTER_STATE_ID",
    "FILTER_STATE_VERSION",
    "NUMERIC_SPEC_ID",
    "OBJECT_KEYS_ID",
    "ROWS_PID",
    "CategoryRow",
    "FilterState",
    "NumericRow",
    "category_rows",
    "collect_filter_state",
    "components",
    "filter_rows_wiring",
    "migrate_v1_payload",
    "numeric_rows",
    "register",
]

# The store every view takes as its filter Input.
FILTER_STATE_ID = "dv-filter-state"

# The object selection (contract C1): null, or {"keys": [[scene, timepoint,
# object_id], ...], "source": "<chart|panel-N|embedding>", "label": "<short text>"}.
OBJECT_KEYS_ID = "dv-object-keys"

# Schema version of the payload. 2: feature filter rows as predicates, several
# category filters, scene lists, the object selection and per-flag QC rules.
FILTER_STATE_VERSION = 2

# The rail's filter-rows instance (filter_rows.py) and the stores it publishes.
ROWS_PID = "dvfr"
NUMERIC_SPEC_ID = {"type": "dvfr-spec", "pid": ROWS_PID}
CATEGORICAL_SPEC_ID = {"type": "dvfr-cspec", "pid": ROWS_PID}

# The controls the collector reads, as (payload key, component id, property), in
# the collector's Input order.
FILTER_CONTROLS: tuple[tuple[str, Any, str], ...] = (
    ("scene", "dv-scene", "value"),
    ("tracks", "dv-tracks", "value"),
    ("classes", "dv-class-filter", "value"),
    ("tp_range", "dv-tp-filter", "value"),
    ("conf", "dv-conf-filter", "value"),
    ("numeric", NUMERIC_SPEC_ID, "data"),
    ("categorical", CATEGORICAL_SPEC_ID, "data"),
    ("outlier_factor", "dv-outlier-factor", "value"),
    ("outlier_direction", "dv-outlier-direction", "value"),
    ("min_track_length", "dv-min-track-length", "value"),
    ("qc_edge", "dv-qc-edge", "value"),
    ("qc_mode", "dv-qc-mode", "value"),
    ("object_keys", OBJECT_KEYS_ID, "data"),
    # The Projects section's dataset ids (multi-project viewer only; parked hidden,
    # and empty, for one project).
    ("datasets", "dv-datasets", "value"),
)
_CONTROL_KEYS = tuple(key for key, _cid, _prop in FILTER_CONTROLS)

# The values a picker reports for "nothing picked".
_NONE_VALUES = (None, "", "(none)")
_NO_SCENE = (*_NONE_VALUES, ALL_SCENES)


class NumericRow(NamedTuple):
    """One feature filter row: the FilterSpec v2 ``NumericPredicate`` fields.

    In ``"percentile"`` mode ``lo``/``hi`` are percents of the column over the whole
    project; ``None`` is an open side.
    """

    column: str
    lo: float | None = None
    hi: float | None = None
    mode: str = "value"
    include_missing: bool = False
    invert: bool = False

    def to_dict(self) -> dict[str, Any]:
        return dict(self._asdict())

    def predicate(self) -> NumericPredicate:
        return NumericPredicate(self.column, self.lo, self.hi, self.mode, self.include_missing, self.invert)


class CategoryRow(NamedTuple):
    """One category filter: keep (or, with ``exclude``, drop) the rows whose ``column`` is in ``values``."""

    column: str
    values: tuple[str, ...]
    exclude: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"column": self.column, "values": list(self.values), "exclude": self.exclude}

    def predicate(self) -> CategoricalPredicate:
        return CategoricalPredicate(self.column, self.values, exclude=self.exclude)


def _seq(value: Any) -> tuple:
    """A multi-value control's value as a tuple (``None`` -> empty)."""
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return (value,)


def _pair(value: Any) -> tuple | None:
    """A range control's value as a tuple, or ``None`` when it has none."""
    return tuple(value) if isinstance(value, (list, tuple)) else None


def _plain(value: tuple | None) -> list | None:
    return None if value is None else list(value)


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _version(value: Any) -> int | None:
    """A payload's schema version, or ``None`` when it has none or it is not an integer."""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _scenes(value: Any) -> tuple[str, ...]:
    """The scene picker's value as scenes: one, several, or ``()`` for every scene."""
    values = [value] if isinstance(value, str) or value is None else list(value)
    return tuple(dict.fromkeys(str(v) for v in values if v not in _NO_SCENE))


def numeric_rows(value: Any) -> tuple[NumericRow, ...]:
    """The feature filter rows' predicate dicts (``dvfr-spec``) as :class:`NumericRow`s (pure)."""
    rows = []
    for item in value or []:
        if isinstance(item, NumericRow):
            rows.append(item)
            continue
        if not isinstance(item, Mapping) or not (item.get("column") or item.get("col")):
            continue
        mode = "percentile" if item.get("mode") == "percentile" else "value"
        rows.append(
            NumericRow(
                str(item.get("column") or item.get("col")),
                _number(item.get("lo")),
                _number(item.get("hi")),
                mode,
                bool(item.get("include_missing")),
                bool(item.get("invert")),
            )
        )
    return tuple(rows)


def category_rows(value: Any) -> tuple[CategoryRow, ...]:
    """The category filter rows (``dvfr-cspec``) as :class:`CategoryRow`s; rows without values are dropped."""
    rows = []
    for item in value or []:
        if isinstance(item, CategoryRow):
            row = item
        elif isinstance(item, Mapping):
            row = CategoryRow(
                str(item.get("column") or item.get("col") or ""),
                tuple(str(v) for v in (item.get("values") or [])),
                bool(item.get("exclude")),
            )
        else:
            continue
        if row.column and row.values:
            rows.append(row)
    return tuple(rows)


def _object_keys(value: Any) -> tuple[tuple[tuple[str, int, int], ...], str | None, str | None]:
    """``(keys, source, label)`` of a ``dv-object-keys`` payload; keys sorted and de-duplicated."""
    if not isinstance(value, Mapping):
        return (), None, None
    keys: set[tuple[str, int, int]] = set()
    for key in value.get("keys") or []:
        try:
            scene, timepoint, object_id = key
            keys.add((str(scene), int(timepoint), int(object_id)))
        except (TypeError, ValueError):
            continue
    if not keys:
        return (), None, None
    source, label = value.get("source"), value.get("label")
    return tuple(sorted(keys)), None if source is None else str(source), None if label is None else str(label)


@dataclass(frozen=True)
class FilterState:
    """What the rail's filter controls hold, as one immutable, hashable value.

    ``scenes`` is ``()`` for every scene; :attr:`scene` is the one selected scene
    (``None`` for every scene or several). ``numeric`` and ``categorical`` are the
    feature and category filter rows; the QC fields keep the rail's QC controls,
    which :meth:`qc_flags` turns into per-flag rules.
    """

    scenes: tuple[str, ...] = ()
    tracks: tuple = ()
    classes: tuple = ()
    tp_range: tuple | None = None
    conf: tuple | None = None
    numeric: tuple[NumericRow, ...] = ()
    categorical: tuple[CategoryRow, ...] = ()
    outlier_factor: Any = None
    outlier_direction: Any = None
    min_track_length: Any = None
    qc_edge: Any = None
    qc_mode: Any = None
    object_keys: tuple[tuple[str, int, int], ...] = ()
    selection_source: str | None = None
    selection_label: str | None = None
    datasets: tuple = ()
    version: int = FILTER_STATE_VERSION

    @classmethod
    def from_controls(
        cls,
        scene: Any = None,
        tracks: Any = None,
        classes: Any = None,
        tp_range: Any = None,
        conf: Any = None,
        numeric: Any = None,
        categorical: Any = None,
        outlier_factor: Any = None,
        outlier_direction: Any = None,
        min_track_length: Any = None,
        qc_edge: Any = None,
        qc_mode: Any = None,
        object_keys: Any = None,
        datasets: Any = None,
    ) -> FilterState:
        """Build the state from the control values (the collector's Inputs, in order).

        The scene picker's "All scenes" (:data:`~bfs2.ui.dashboard.modes.ALL_SCENES`),
        ``"(none)"`` and no value are every scene. ``numeric`` / ``categorical`` are the
        filter rows' published predicate lists and ``object_keys`` the
        :data:`OBJECT_KEYS_ID` payload.
        """
        keys, source, label = _object_keys(object_keys)
        return cls(
            scenes=_scenes(scene),
            tracks=_seq(tracks),
            classes=_seq(classes),
            tp_range=_pair(tp_range),
            conf=_pair(conf),
            numeric=numeric_rows(numeric),
            categorical=category_rows(categorical),
            outlier_factor=outlier_factor,
            outlier_direction=outlier_direction,
            min_track_length=min_track_length,
            qc_edge=qc_edge,
            qc_mode=qc_mode,
            object_keys=keys,
            selection_source=source,
            selection_label=label,
            datasets=_seq(datasets),
        )

    @classmethod
    def from_store(cls, data: Any) -> FilterState | None:
        """Read a ``dv-filter-state`` payload (or a saved one); ``None`` before the collector has written one.

        A version 1 payload (no ``version``, or 1) is migrated: its slider rows
        (``num_ids``/``num_vals``) become value rows and its single category filter
        (``cat_col``/``cat_vals``) a category row. A version that is not an integer (a
        hand-edited saved view or filter set) is read as an old one too, never raised.
        """
        if not isinstance(data, Mapping):
            return None
        version = _version(data.get("version"))
        if version is None or version < 2:
            data = migrate_v1_payload(data)
        state = cls.from_controls(**{key: data.get(key) for key in _CONTROL_KEYS})
        return state if version is None or version < 2 else replace(state, version=version)

    def to_store(self) -> dict:
        """The JSON payload, in the collector's key order (the inverse of :meth:`from_store`)."""
        return {
            "scene": self._scene_value(),
            "tracks": list(self.tracks),
            "classes": list(self.classes),
            "tp_range": _plain(self.tp_range),
            "conf": _plain(self.conf),
            "numeric": [row.to_dict() for row in self.numeric],
            "categorical": [row.to_dict() for row in self.categorical],
            "outlier_factor": self.outlier_factor,
            "outlier_direction": self.outlier_direction,
            "min_track_length": self.min_track_length,
            "qc_edge": self.qc_edge,
            "qc_mode": self.qc_mode,
            "object_keys": self.object_keys_payload(),
            "datasets": list(self.datasets),
            "version": self.version,
        }

    @property
    def scene(self) -> str | None:
        """The one selected scene; ``None`` for every scene (or several)."""
        return self.scenes[0] if len(self.scenes) == 1 else None

    @property
    def track_ids(self) -> list[int]:
        """The explicit track selection as ints (empty = every track)."""
        return [int(t) for t in self.tracks]

    def object_keys_payload(self) -> dict | None:
        """The :data:`OBJECT_KEYS_ID` payload of the selection (``None`` without one)."""
        if not self.object_keys:
            return None
        return {
            "keys": [list(key) for key in self.object_keys],
            "source": self.selection_source,
            "label": self.selection_label,
        }

    def qc_flags(self) -> list[tuple[str, str]]:
        """The active QC rules as ``(flag, mode)`` pairs for FilterSpec v2 ``qc``.

        The size rule is on with a direction other than "off", the short-track rule
        with a minimum length over 1 and the edge rule when it is "on"; "Show only
        flagged" makes every active flag an "only" flag (their union), otherwise each
        hides the rows it flags.
        """
        mode = "only" if self.qc_mode == "show_only" else "exclude"
        flags = []
        if self.outlier_direction not in (None, "", "off"):
            flags.append((QC_SIZE_OUTLIER, mode))
        try:
            if self.min_track_length is not None and int(self.min_track_length) > 1:
                flags.append((QC_SHORT_TRACK, mode))
        except (TypeError, ValueError):
            pass
        if self.qc_edge == "on":
            flags.append((QC_EDGE, mode))
        return flags

    def to_filter_spec(self, filter_spec_fn: Callable[..., Any]) -> Any:
        """The shared FilterSpec v2: ``filter_spec_fn`` (``ViewerContext.filter_spec_fn``) over this state."""
        return filter_spec_fn(
            list(self.scenes),
            list(self.tracks),
            list(self.classes),
            _plain(self.tp_range),
            [],
            [],
            _plain(self.conf),
            None,
            [],
            outlier_factor=self.outlier_factor,
            outlier_direction=self.outlier_direction,
            min_track_length=self.min_track_length,
            qc_mode=self.qc_mode,
            numeric_rows=[row.predicate() for row in self.numeric],
            categorical_filters=[row.predicate() for row in self.categorical],
            object_keys=list(self.object_keys),
            qc_flags=self.qc_flags(),
            datasets=list(self.datasets),
        )

    def without(self, key: str) -> FilterState:
        """This state with the clause ``key`` cleared (a chip's ``x``); an unknown key changes nothing.

        Keys are :meth:`~bfs2.analytics.store_filters.StoreFiltersMixin.filter_impacts`'s:
        ``scene``/``scenes``, ``track_ids``, ``classes``, ``timepoint``, ``confidence``,
        ``numeric:<col>``, ``categorical:<col>`` (``#n`` names the n-th row on that
        column), ``object_keys``, ``datasets``, ``qc:<flag>`` and ``qc:only`` (every QC
        rule off).
        """
        base, _, nth = key.partition("#")
        kind, _, column = base.partition(":")
        if base in ("scene", "scenes"):
            return replace(self, scenes=())
        if base == "track_ids":
            return replace(self, tracks=())
        if base == "classes":
            return replace(self, classes=())
        if base == "timepoint":
            return replace(self, tp_range=None)
        if base == "confidence":
            return replace(self, conf=None)
        if base == "object_keys":
            return replace(self, object_keys=(), selection_source=None, selection_label=None)
        if base == "datasets":
            return replace(self, datasets=())
        if kind == "numeric":
            return replace(self, numeric=tuple(r for r in self.numeric if r.column != column))
        if kind == "categorical":
            matches = [i for i, r in enumerate(self.categorical) if r.column == column]
            index = int(nth) - 1 if nth.isdigit() else 0
            if index >= len(matches):
                return self
            drop = matches[index]
            return replace(self, categorical=tuple(r for i, r in enumerate(self.categorical) if i != drop))
        off: dict[str, dict[str, Any]] = {
            "qc:size_outlier": {"outlier_direction": "off"},
            "qc:short_track": {"min_track_length": 1},
            "qc:edge": {"qc_edge": "off"},
        }
        if base in off:
            return replace(self, **off[base])
        if base in ("qc", "qc:only"):
            return replace(self, outlier_direction="off", min_track_length=1, qc_edge="off")
        return self

    def _scene_value(self) -> Any:
        if not self.scenes:
            return None
        return self.scenes[0] if len(self.scenes) == 1 else list(self.scenes)


def migrate_v1_payload(data: Mapping[str, Any]) -> dict[str, Any]:
    """A version 1 ``dv-filter-state`` payload in version 2 shape (pure).

    Version 1 kept each numeric slider row as ``num_ids`` (``{"col": ...}`` ids or
    bare names) beside ``num_vals`` (``[lo, hi]`` windows) and one category filter
    as ``cat_col``/``cat_vals``. A window becomes a value row ``[lo, hi]`` (a window
    at the column's full range was no clause in v1; the spec builder cannot tell it
    apart here, so the caller that knows the column ranges opens such ends) and the
    category filter a category row. Keys v1 did not have keep their defaults.
    """
    out = {key: data.get(key) for key in _CONTROL_KEYS if key in data}
    if "numeric" not in data:
        rows = []
        for cid, window in zip(data.get("num_ids") or [], data.get("num_vals") or [], strict=False):
            column = cid.get("col") if isinstance(cid, Mapping) else cid
            if not column or not isinstance(window, (list, tuple)) or len(window) != 2:
                continue
            rows.append({"column": str(column), "lo": window[0], "hi": window[1], "mode": "value"})
        out["numeric"] = rows
    if "categorical" not in data:
        col, vals = data.get("cat_col"), data.get("cat_vals")
        out["categorical"] = [{"column": col, "values": list(vals)}] if col not in _NONE_VALUES and vals else []
    return out


def collect_filter_state(values: Sequence[Any], current: Any) -> dict | None:
    """The collector's new ``dv-filter-state`` payload, or ``None`` when nothing changed (pure).

    ``values`` are the controls in :data:`FILTER_CONTROLS` order. The payload is the
    normalized :meth:`FilterState.to_store`, so a re-mounted control or a re-built
    filter row that leaves every value as it was compares equal to ``current`` and
    nothing fans out to the views.
    """
    controls = dict(zip(_CONTROL_KEYS, values, strict=True))
    payload = FilterState.from_controls(**controls).to_store()
    return None if payload == current else payload


def filter_rows_wiring(vctx: ViewerContext) -> Any:
    """The context the rail's filter rows (``filter_rows.register``) read the other filters from.

    A row's histogram and counts are taken over the rows every other filter keeps:
    the collected :data:`FILTER_STATE_ID` as the one filter Input, mapped to the
    shared FilterSpec. That state already carries the rows' own predicates, so the
    rows read each other's as a State (``filter_rows_in_context``).
    """
    from types import SimpleNamespace

    from dash import Input

    def spec_fn(values: Mapping[str, Any]) -> Any:
        return vctx.filter_spec(FilterState.from_store(values.get("filter_state")) or FilterState())

    return SimpleNamespace(
        store=vctx.store,
        filter_inputs=(("filter_state", Input(FILTER_STATE_ID, "data")),),
        filter_spec_fn=spec_fn,
        filter_rows_in_context=True,
    )


def components(vctx: ViewerContext) -> list:
    """The ``dv-filter-state`` store, empty until the collector's first run, and the
    ``dv-object-keys`` box/lasso object selection (empty until a selection)."""
    from dash import dcc

    return [dcc.Store(id=FILTER_STATE_ID), dcc.Store(id=OBJECT_KEYS_ID)]


def register(app, vctx: ViewerContext) -> None:
    """Register the one callback that collects the filter controls into ``dv-filter-state``.

    A server callback, not a clientside one: under React 19 (DMC 3) a clientside
    store feeding the views at page load set off a cascade of nested renders
    that React's dev build reports as "Maximum update depth exceeded"; the round
    trip it costs is a few milliseconds.
    """
    from dash import Input, Output, State, callback, no_update

    @callback(
        Output(FILTER_STATE_ID, "data"),
        *[Input(cid, prop) for _key, cid, prop in FILTER_CONTROLS],
        State(FILTER_STATE_ID, "data"),
    )
    def _collect_filter_state(*args):
        *values, current = args
        payload = collect_filter_state(values, current)
        return no_update if payload is None else payload
