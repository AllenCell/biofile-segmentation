"""The shared FilterSpec every view narrows by, built from the rail's filter controls."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from bfs2.analytics.store_filters import (
    QC_SHORT_TRACK,
    QC_SIZE_OUTLIER,
    CategoricalPredicate,
    NumericPredicate,
    QCPredicate,
)
from bfs2.analytics.track_data import VOLUME_SENTINEL, FilterSpec
from bfs2.ui.dashboard.context import _normalize_dropdown
from bfs2.ui.dashboard.modes import ALL_SCENES

__all__ = [
    "build_filter_spec",
    "make_filter_spec_fn",
    "narrowed_datasets",
    "qc_mode_to_invert",
    "slider_bounds",
    "supported_qc_flags",
]


# The QC controls' open/reset values: the size-outlier rule is OFF (direction
# "off"; the factor only applies once a direction is picked), every track length
# passes, the edge rule is off, and the QC mode hides flagged rows. The default
# view shows every object. Its keys are the QC block of a preset (QC_PRESET_KEYS).
QC_FILTER_DEFAULTS = {
    "outlier_factor": 2.5,
    "outlier_direction": "off",
    "min_track_length": 1,
    "qc_edge": "off",
    "qc_mode": "exclude",
}


def slider_bounds(lo: float, hi: float) -> dict:
    """Build well-defined RangeSlider bounds from a raw ``(min, max)`` range.

    Guarantees ``max > min`` (degenerate all-equal columns get a unit span) and
    a sensible step, so the slider is always interactive.
    """
    lo = float(lo)
    hi = float(hi)
    if hi <= lo:
        hi = lo + 1.0
    span = hi - lo
    step = span / 100.0 if span > 0 else 1.0
    return {"min": lo, "max": hi, "step": step, "value": [lo, hi]}


def build_filter_spec(
    scene: str | list | tuple | None,
    tracks: list | None,
    classes: list | None,
    tp_range: list | tuple | None,
    numeric_filters: Iterable | None,
    conf_range: list | tuple | None,
    cat_filter: tuple[str, list | None] | None = None,
    outlier_factor: float | None = None,
    outlier_direction: str = "above",
    outlier_col: str | None = None,
    min_track_length: int | None = None,
    qc_invert: bool = False,
    numeric_bounds: dict[str, tuple[float, float]] | None = None,
    *,
    datasets: Iterable[str] | None = None,
    object_keys: Iterable | None = None,
    categorical_filters: Iterable | None = None,
    qc_flags: Iterable | None = None,
) -> FilterSpec:
    """Assemble a :class:`FilterSpec` from raw control values (pure).

    Folds the navbar's filter controls into the declarative ``FilterSpec`` the
    store applies uniformly across the chart, KPI cards, table, and napari push.

    Parameters
    ----------
    scene : str | list | tuple | None
        Selected scene key, or several. ``None``/empty, ``"(none)"`` and
        :data:`~bfs2.ui.dashboard.modes.ALL_SCENES` mean every scene. One scene
        sets :attr:`FilterSpec.scene` (which the per-scene views read); two or
        more set :attr:`FilterSpec.scenes`.
    tracks : list | None
        Selected track ids (empty/``None`` = all tracks).
    classes : list | None
        Included ``predicted_class`` values (empty/``None`` = all classes).
    tp_range : list | tuple | None
        ``[lo, hi]`` timepoint window, or ``None`` for the full range.
    numeric_filters : Iterable | None
        Per-feature filter rows (ANDed). A ``(column, lo, hi)`` triple is a value
        window (:attr:`FilterSpec.numeric_ranges`). A :class:`NumericPredicate`, or
        a mapping with ``column`` (or ``col``), ``lo``, ``hi`` and optionally
        ``mode`` (``"value"``/``"percentile"``), ``include_missing`` and
        ``invert``, becomes a :attr:`FilterSpec.numeric` predicate. The "merged
        object" filter (F1) is just one of these whose column name contains
        ``merge``. A bound at its column's end (see ``numeric_bounds``; 0 or 100
        in percentile mode) is an open side, and a row open on both sides adds no
        clause, so rows missing that feature are kept until the row is narrowed.
    conf_range : list | tuple | None
        ``[lo, hi]`` confidence window, applied as
        :attr:`FilterSpec.confidence_range` (both bounds) unless it spans the
        whole ``[0, 1]``.
    cat_filter : tuple[str, list | None] | None
        An optional ``(column, values)`` include-filter on ANY categorical column
        (F1/F3). It becomes a :attr:`FilterSpec.categorical` predicate, ANDed
        with the ``classes`` chips (it used to be dropped whenever a chip was
        selected).
    outlier_factor : float | None
        Median-size outlier multiplier ``N`` (F14). When given (and positive)
        and ``outlier_direction`` is not ``"off"``, the outlier rule flags
        ``col > N*median`` / ``col < median/N`` per ``outlier_direction``.
        ``None`` (or non-positive) leaves the rule off.
    outlier_direction : str
        ``"off"`` / ``"above"`` / ``"below"`` / ``"both"`` for the outlier rule
        (F14); ``"off"`` (the rail's default) disables it whatever the factor.
    outlier_col : str | None
        Discriminator column for the outlier rule; defaults to the object size
        (µm³ volume, or µm² area in 2-D) via the :data:`VOLUME_SENTINEL` when
        ``None`` and the rule is on.
    min_track_length : int | None
        Minimum track length in timepoints (F15). ``None`` (or < 1) = no filter.
    qc_invert : bool
        QC mode (F16): ``False`` hides the flagged (outlier + short-track)
        rows; ``True`` shows ONLY them. Applies to the QC predicates only.
    numeric_bounds : dict[str, tuple[float, float]] | None
        ``{column: (min, max)}`` of each numeric filter's column. A value bound
        within half a slider step of its end (the :func:`slider_bounds` the row
        was built from) is the untouched slider. A column with no known bounds
        always applies its window.
    datasets : Iterable[str] | None
        Dataset ids of a multi-project store (:attr:`FilterSpec.datasets`).
    object_keys : Iterable | None
        Selected objects as ``(scene, timepoint, object_id)`` triples or mappings
        with those keys (``scene_key`` is accepted for ``scene``).
    categorical_filters : Iterable | None
        More category filters, each a :class:`CategoricalPredicate`, a
        ``(column, values[, exclude[, include_missing]])`` tuple, or a mapping
        with ``column`` (or ``col``), ``values``, ``exclude``, ``include_missing``.
    qc_flags : Iterable | None
        Per-flag QC (:attr:`FilterSpec.qc`): each a :class:`QCPredicate`, a
        ``(flag, mode)`` pair or a mapping with ``flag``/``mode`` and optional
        rule parameters. When given, it replaces the combined rule built from
        ``qc_invert``: ``outlier_factor``/``outlier_direction``/``outlier_col``
        and ``min_track_length`` then only supply the size-outlier and
        short-track parameters a pair does not carry. A flag's mode is its switch
        (``"include"`` drops it), so a direction of ``"off"`` counts as
        ``"above"``; a ``"size_outlier"`` flag with no positive factor and a
        ``"short_track"`` flag with a minimum of 1 flag nothing and are dropped.
    """
    scene_one, scenes = _scene_fields(scene)
    track_ids = tuple(int(t) for t in (tracks or []))
    class_vals = tuple(str(c) for c in (classes or []))
    categorical: list[CategoricalPredicate] = []
    for item in [*([cat_filter] if cat_filter is not None else []), *(categorical_filters or [])]:
        cat = _categorical_predicate(item)
        if cat is not None:
            categorical.append(cat)
    tp = None
    if tp_range and len(tp_range) == 2 and tp_range[0] is not None and tp_range[1] is not None:
        tp = (float(tp_range[0]), float(tp_range[1]))
    numeric_list: list[tuple[str, float, float]] = []
    numeric_preds: list[NumericPredicate] = []
    for row in numeric_filters or []:
        if isinstance(row, (list, tuple)) and len(row) == 3:
            col, lo, hi = row
            bounds = (numeric_bounds or {}).get(str(col))
            if bounds is not None and _at_bounds(float(lo), float(hi), bounds):
                continue
            numeric_list.append((str(col), float(lo), float(hi)))
            continue
        pred = _numeric_predicate(row, numeric_bounds or {})
        if pred is not None:
            numeric_preds.append(pred)
    numeric = tuple(numeric_list)
    conf: tuple[float, float] | None = None
    if conf_range and len(conf_range) == 2:
        conf_lo = 0.0 if conf_range[0] is None else float(conf_range[0])
        conf_hi = 1.0 if conf_range[1] is None else float(conf_range[1])
        if conf_lo > 0.0 or conf_hi < 1.0:
            conf = (conf_lo, conf_hi)
    # F14: the outlier rule is active only for a direction other than "off" and a
    # positive factor; default the discriminator column to the size sentinel so the
    # store resolves the volume (or 2-D area) column for us.
    out_factor: float | None = None
    out_col: str | None = None
    if outlier_direction != "off" and outlier_factor is not None and float(outlier_factor) > 0.0:
        out_factor = float(outlier_factor)
        out_col = outlier_col or VOLUME_SENTINEL
    # F15: only a length >= 1 is a real filter (1 keeps every track).
    min_len: int | None = None
    if min_track_length is not None and int(min_track_length) > 1:
        min_len = int(min_track_length)
    qc: tuple[QCPredicate, ...] = ()
    if qc_flags is not None:
        qc = _qc_predicates(qc_flags, outlier_factor, outlier_direction, outlier_col, min_track_length)
        # The per-flag predicates replace the combined rule.
        out_factor, out_col, min_len = None, None, None
    return FilterSpec(
        scene=scene_one,
        track_ids=track_ids,
        classes=class_vals,
        timepoint_range=tp,
        numeric_ranges=numeric,
        confidence_range=conf,
        outlier_col=out_col,
        outlier_factor=out_factor,
        # An inactive rule normalizes to the dataclass default, so a rule-off spec
        # equals FilterSpec() and shares its memoized queries.
        outlier_direction=(outlier_direction or "above") if out_factor is not None else "above",
        min_track_length=min_len,
        qc_invert=bool(qc_invert) if qc_flags is None else False,
        scenes=scenes,
        datasets=tuple(sorted({str(d) for d in (datasets or []) if d})),
        object_keys=_object_keys(object_keys),
        numeric=tuple(numeric_preds),
        categorical=tuple(categorical),
        qc=qc,
    )


def _scene_fields(scene: str | list | tuple | None) -> tuple[str | None, tuple[str, ...]]:
    """``(FilterSpec.scene, FilterSpec.scenes)`` for one scene, several, or every scene."""
    values = [scene] if isinstance(scene, str) or scene is None else list(scene)
    picked = [str(v) for v in values if _normalize_dropdown(v) is not None and v != ALL_SCENES]
    picked = list(dict.fromkeys(picked))
    if len(picked) == 1:
        return picked[0], ()
    return None, tuple(picked)


def _at_bounds(lo: float, hi: float, bounds: tuple[float, float]) -> bool:
    """True when ``[lo, hi]`` is the untouched slider: within half a step of both ends."""
    b = slider_bounds(*bounds)
    half_step = b["step"] / 2.0
    return lo <= b["min"] + half_step and hi >= b["max"] - half_step


def _numeric_predicate(row: Any, bounds_by_col: dict[str, tuple[float, float]]) -> NumericPredicate | None:
    """A rich numeric row as a :class:`NumericPredicate`, with untouched ends opened (``None`` = no clause)."""
    if isinstance(row, NumericPredicate):
        pred = row
    elif isinstance(row, Mapping):
        pred = NumericPredicate(
            column=str(row.get("column") or row.get("col")),
            lo=None if row.get("lo") is None else float(row["lo"]),
            hi=None if row.get("hi") is None else float(row["hi"]),
            mode=str(row.get("mode") or "value"),
            include_missing=bool(row.get("include_missing", False)),
            invert=bool(row.get("invert", False)),
        )
    else:
        raise ValueError(
            f"A numeric filter row must be (column, lo, hi), a mapping or a NumericPredicate, got {row!r}."
        )
    lo, hi = pred.lo, pred.hi
    if pred.mode == "percentile":
        lo = None if lo is None or lo <= 0.0 else lo
        hi = None if hi is None or hi >= 100.0 else hi
    else:
        bounds = bounds_by_col.get(pred.column)
        if bounds is not None:
            b = slider_bounds(*bounds)
            half_step = b["step"] / 2.0
            lo = None if lo is None or lo <= b["min"] + half_step else lo
            hi = None if hi is None or hi >= b["max"] - half_step else hi
    if lo is None and hi is None:
        return None
    return NumericPredicate(pred.column, lo, hi, pred.mode, pred.include_missing, pred.invert)


def _categorical_predicate(item: Any) -> CategoricalPredicate | None:
    """One category filter as a :class:`CategoricalPredicate`, or ``None`` when it has no column or values."""
    if isinstance(item, CategoricalPredicate):
        pred = item
    elif isinstance(item, Mapping):
        pred = CategoricalPredicate(
            column=str(item.get("column") or item.get("col") or ""),
            values=tuple(str(v) for v in (item.get("values") or [])),
            exclude=bool(item.get("exclude", False)),
            include_missing=bool(item.get("include_missing", False)),
        )
    else:
        col, vals, *flags = item
        pred = CategoricalPredicate(
            column=str(_normalize_dropdown(col) or ""),
            values=tuple(str(v) for v in (vals or [])),
            exclude=bool(flags[0]) if flags else False,
            include_missing=bool(flags[1]) if len(flags) > 1 else False,
        )
    if not pred.column or not pred.values:
        return None
    return pred


def _qc_predicates(
    flags: Iterable,
    factor: float | None,
    direction: str | None,
    size_col: str | None,
    min_length: int | None,
) -> tuple[QCPredicate, ...]:
    """The active per-flag QC predicates; missing rule parameters come from the rail's QC controls.

    The mode is the switch here: a direction of ``"off"`` (the rail's rule-off value)
    falls back to ``"above"``. A size flag with no positive factor and a short-track
    flag with a minimum of 1 or less can flag nothing and are dropped.
    """
    out: list[QCPredicate] = []
    for item in flags:
        if isinstance(item, QCPredicate):
            flag, mode = item.flag, item.mode
            given: Mapping[str, Any] = {
                "factor": item.factor,
                "direction": item.direction,
                "column": item.column,
                "min_length": item.min_length,
            }
        elif isinstance(item, Mapping):
            flag, mode, given = str(item.get("flag")), str(item.get("mode") or "exclude"), item
        else:
            flag, mode = item
            given = {}
        if mode == "include":
            continue
        if flag == QC_SIZE_OUTLIER:
            n = given.get("factor") if given.get("factor") is not None else factor
            if n is None or not float(n) > 0.0:
                continue
            way = given.get("direction") or direction
            out.append(
                QCPredicate(
                    flag,
                    mode,
                    factor=float(n),
                    direction="above" if way in (None, "off") else str(way),
                    column=given.get("column") or size_col or VOLUME_SENTINEL,
                )
            )
        elif flag == QC_SHORT_TRACK:
            n = given.get("min_length") if given.get("min_length") is not None else min_length
            if n is None or int(n) <= 1:
                continue
            out.append(QCPredicate(flag, mode, min_length=int(n)))
        else:
            out.append(QCPredicate(str(flag), str(mode), column=given.get("column")))
    return tuple(out)


def _object_keys(keys: Iterable | None) -> tuple[tuple[str, int, int], ...]:
    """Selected objects as sorted, de-duplicated ``(scene, timepoint, object_id)`` triples."""
    out: set[tuple[str, int, int]] = set()
    for key in keys or []:
        if isinstance(key, Mapping):
            scene = key.get("scene", key.get("scene_key"))
            out.add((str(scene), int(key["timepoint"]), int(key["object_id"])))
        else:
            scene, timepoint, object_id = key
            out.add((str(scene), int(timepoint), int(object_id)))
    return tuple(sorted(out))


def qc_mode_to_invert(mode: str | None) -> bool:
    """Map the QC-mode SegmentedControl value to ``FilterSpec.qc_invert`` (pure, F16).

    ``"show_only"`` ("Show only flagged") returns ``True``: the store keeps ONLY
    the rows the outlier / short-track rules flag. Anything else (``"exclude"``,
    "Hide flagged", the default, or ``None``) returns ``False``: the flagged rows
    are dropped. Returns the boolean fed to :func:`build_filter_spec`'s
    ``qc_invert``.
    """
    return str(mode) == "show_only"


def _collect_numeric_filters(num_cols, num_vals):
    """Zip pattern-matching numeric-filter ids+values into (col, lo, hi)."""
    out: list[tuple[str, float, float]] = []
    for cid, val in zip(num_cols or [], num_vals or [], strict=False):
        if not val or len(val) != 2:
            continue
        out.append((cid["col"], val[0], val[1]))
    return out


def _available_qc_flags(store) -> frozenset[str] | None:
    """The QC flags ``store`` can judge, or ``None`` when it cannot say (then no flag is dropped)."""
    flags = getattr(store, "available_qc_flags", None)
    return frozenset(flags()) if callable(flags) else None


def supported_qc_flags(qc_flags: Iterable | None, available: frozenset[str] | None) -> list | None:
    """``qc_flags`` without the flags the store cannot judge (pure); ``None`` stays ``None``.

    The edge flag needs bounding-box columns: a project without them would otherwise
    have every row unflagged anyway, so dropping it keeps its spec equal to one with
    the rule off (and their memoized queries shared).
    """
    if qc_flags is None or available is None:
        return None if qc_flags is None else list(qc_flags)
    out = []
    for item in qc_flags:
        if isinstance(item, QCPredicate):
            flag = item.flag
        elif isinstance(item, Mapping):
            flag = str(item.get("flag"))
        else:
            flag = str(item[0])
        if flag in available:
            out.append(item)
    return out


def narrowed_datasets(selected: Iterable[str] | None, available: Iterable[str]) -> tuple[str, ...]:
    """The Projects selection as ``FilterSpec.datasets``: ``()`` (no clause) unless it leaves a project out (pure).

    An empty selection and one holding every project both mean every project, so
    the default view (all projects ticked) builds the same spec, and shares the
    same cached queries, as an unfiltered one.
    """
    picked = tuple(dict.fromkeys(str(d) for d in (selected or []) if d))
    every = {str(d) for d in available}
    if not picked or (every and every <= set(picked)):
        return ()
    return picked


def _store_datasets(store) -> list[str]:
    """The multi-project store's dataset ids; ``[]`` for a single-project store."""
    datasets = getattr(store, "datasets", None)
    return list(datasets()) if callable(datasets) else []


def make_filter_spec_fn(store, has_confidence: bool, size_col: str | None):
    """Return the closure every view callback builds its FilterSpec with (``ViewerContext.filter_spec_fn``)."""
    # The QC flags the store can judge, read once per store: the viewer's store proxy
    # counts its in-place swaps in ``generation`` (a classifier or "Compare projects"
    # change can add or drop the bounding-box columns the edge flag needs).
    qc_available: list[tuple[Any, frozenset[str] | None]] = []

    def _qc_available() -> frozenset[str] | None:
        generation = getattr(store, "generation", None)
        cached = qc_available[0] if qc_available else None
        if cached is None or cached[0] != generation:
            cached = (generation, _available_qc_flags(store))
            qc_available[:] = [cached]
        return cached[1]

    def _filter_spec(
        scene,
        tracks,
        classes,
        tp_range,
        num_ids,
        num_vals,
        conf,
        cat_col,
        cat_vals,
        outlier_factor=None,
        outlier_direction="above",
        min_track_length=None,
        qc_mode="exclude",
        *,
        numeric_rows=None,
        **v2,
    ):
        """Build the shared FilterSpec from every navbar filter control.

        Threads the generalized categorical include-filter (F1/F3), the merge
        numeric filter (F1), and the QC controls — the median-volume outlier rule
        (F14), the min-track-length filter (F15), and the QC exclude/show-only mode
        (F16) — so the chart, KPI cards, table, and napari push all narrow
        identically. ``numeric_rows`` adds rich filter rows (mappings or
        :class:`NumericPredicate`) beside the ``num_ids``/``num_vals`` sliders, and
        the other keyword arguments (``datasets``, ``object_keys``,
        ``categorical_filters``, ``qc_flags``) pass straight to
        :func:`build_filter_spec`. A rich row's typed bounds are taken as given (only
        the v1 sliders' untouched ends are opened), and a QC flag the store cannot
        judge (the edge flag without bounding boxes) is dropped.
        """
        track_ids = [int(t) for t in (tracks or [])]
        cat = (_normalize_dropdown(cat_col), cat_vals)
        sliders = _collect_numeric_filters(num_ids, num_vals)
        numeric = [*sliders, *(numeric_rows or [])]
        if "qc_flags" in v2:
            v2["qc_flags"] = supported_qc_flags(v2["qc_flags"], _qc_available())
        if "datasets" in v2:
            v2["datasets"] = narrowed_datasets(v2["datasets"], _store_datasets(store))
        return build_filter_spec(
            scene,
            track_ids or None,
            classes,
            tp_range,
            numeric,
            conf if has_confidence else None,
            cat_filter=cat if cat[0] else None,
            outlier_factor=outlier_factor if size_col else None,
            outlier_direction=outlier_direction,
            min_track_length=min_track_length,
            qc_invert=qc_mode_to_invert(qc_mode),
            # The slider bounds each v1 slider row was built from (memoized), so an
            # untouched slider adds no clause and keeps rows missing that feature.
            numeric_bounds={str(col): store.column_range(col) for col in {c for c, _lo, _hi in sliders}},
            **v2,
        )

    return _filter_spec
