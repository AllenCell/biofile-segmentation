"""The Data Viewer's filter: :class:`FilterSpec` and the WHERE it compiles to over ``merged``.

:class:`~bfs2.analytics.track_data.TrackDataStore` inherits :class:`StoreFiltersMixin`, so
the WHERE builder lives here with the spec it reads. The store reads a spec's fields only
through this module (:func:`_merge_spec`, :func:`spec_scene`, :func:`without_track_ids`,
:func:`outlier_rows_spec`), so a change to the filter fields edits this file and not
``track_data.py``.

Every active filter is one AND clause, and every clause is NULL-safe: a row whose value a
clause cannot judge (a NULL feature, an object with no bounding box, an untracked row for a
track-length rule) is dropped only where the clause says so, never by a NULL comparison.
:meth:`StoreFiltersMixin.filter_impacts` counts what each clause removes, and
:meth:`StoreFiltersMixin.column_facts` describes a column for the filter widgets.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

__all__ = [
    "PERCENTILES",
    "QC_EDGE",
    "QC_FLAGS",
    "QC_MODES",
    "QC_SHORT_TRACK",
    "QC_SIZE_OUTLIER",
    "TRACK_SCOPE_COLUMNS",
    "CategoricalPredicate",
    "ColumnFacts",
    "FilterSpec",
    "NumericPredicate",
    "QCPredicate",
    "StoreFiltersMixin",
    "outlier_rows_spec",
    "relation_column",
    "require_columns",
    "spec_scene",
    "without_track_ids",
]

# QC flags a QCPredicate can name, and what it does with the rows a flag marks.
QC_SIZE_OUTLIER = "size_outlier"
QC_SHORT_TRACK = "short_track"
QC_EDGE = "edge"
QC_FLAGS = (QC_SIZE_OUTLIER, QC_SHORT_TRACK, QC_EDGE)
# "include" adds no clause, "exclude" hides the flagged rows, "only" keeps only them.
QC_MODES = ("include", "exclude", "only")
_NUMERIC_MODES = ("value", "percentile")

#: The columns that, beside ``track_id``, name one track when rows span several scenes:
#: each scene's tracker numbers its tracks from 1, and projects repeat scene keys.
TRACK_SCOPE_COLUMNS: tuple[str, ...] = ("dataset_id", "scene_key")

# Percentiles column_facts reports for every numeric column (0-100 scale).
PERCENTILES = (1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0)
# Columns per SELECT in column_facts / expressions per SELECT in filter_impacts. One
# 639-column count(DISTINCT ...) crashed DuckDB with a Windows stack overflow.
_MAX_EXPRS_PER_SELECT = 50
# Columns the WHERE names without quotes; every other column it reads is quoted.
_UNQUOTED_FILTER_COLUMNS = frozenset({"scene_key", "track_id", "timepoint", "object_id", "confidence", "dataset_id"})
# A quoted identifier as :func:`_q` writes it (a ``"`` inside the name is doubled).
_QUOTED_RE = re.compile(r'"((?:[^"]|"")+)"')

# ``gpu_bbox_<axis><min|max>[_um]_C<n>_<compartment>[_<image chain>]`` (bfs2/features/gpu_features.py:
# inclusive voxel indices, scaled to µm by the batch processor).
_BBOX_RE = re.compile(
    r"^gpu_bbox_(?P<axis>[xyz])(?P<end>min|max)(?P<um>_um)?_(?P<ch>C\d+)_(?P<comp>[A-Za-z0-9]+)(?P<chain>_.*)?$"
)


@dataclass(frozen=True)
class NumericPredicate:
    """One feature filter row: keep the rows whose ``column`` lies in ``[lo, hi]``.

    ``lo``/``hi`` are inclusive; ``None`` leaves that side open, and a row with both open
    adds no clause. In ``"percentile"`` mode they are percentiles (0-100) of the column
    over the WHOLE project, not the filtered rows, so the bounds do not move when another
    filter changes; ``lo <= 0`` and ``hi >= 100`` are open sides. ``invert`` keeps the rows
    OUTSIDE the range. A missing value (NULL or NaN) is neither inside nor outside: it is
    kept only with ``include_missing``.
    """

    column: str
    lo: float | None = None
    hi: float | None = None
    mode: str = "value"
    include_missing: bool = False
    invert: bool = False


@dataclass(frozen=True)
class CategoricalPredicate:
    """Keep the rows whose ``column`` is one of ``values`` (``exclude``: is none of them).

    Values compare as text, so a numeric ``Metadata_*`` column matches ``"1"``. A row with
    no value is kept only with ``include_missing``, in both modes. No values = no clause.
    """

    column: str
    values: tuple[str, ...] = ()
    exclude: bool = False
    include_missing: bool = False


@dataclass(frozen=True)
class QCPredicate:
    """One QC flag and what to do with the rows it marks (``mode`` in :data:`QC_MODES`).

    Flags (:data:`QC_FLAGS`), each FALSE for a row it cannot judge:

    - ``"size_outlier"``: ``column`` (default: the store's size column, µm³ volume or a 2-D
      table's µm² area) is above ``factor`` x its median (``direction`` ``"above"``), below
      median / ``factor`` (``"below"``), or either (``"both"``). The median is taken over
      the rows the ordinary filters keep.
    - ``"short_track"``: the row belongs to a tracked track with fewer than ``min_length``
      distinct timepoints among the rows the ordinary filters keep. A track is its id
      within its scene (and project): each scene's tracker numbers its tracks from 1.
    - ``"edge"``: the object's bounding box (``gpu_bbox_*``) touches the image border. The
      features table does not record the image size, so the border is taken as 0 and the
      largest box coordinate any object in the project (per dataset in a multi-project
      store) reaches on that axis; an axis on which no object starts at 0 is a cropped
      volume with a margin and flags nothing. ``column`` may name one bbox column to pick
      its compartment and image chain; the default is the nuclei boxes.

    ``"exclude"`` predicates hide each flagged set; the ``"only"`` predicates together keep
    the rows ANY of them flags, so "only outliers + only edge" shows the union.
    """

    flag: str
    mode: str = "exclude"
    factor: float | None = None
    direction: str = "above"
    column: str | None = None
    min_length: int | None = None


@dataclass(frozen=True)
class FilterSpec:
    """Declarative, composable filter applied across every Data Viewer query.

    All fields are optional; an empty ``FilterSpec`` selects everything. Each
    active field contributes one AND clause to the WHERE built by
    :meth:`TrackDataStore._where`. User values are always passed as bound
    parameters; only validated column names are interpolated into SQL.
    """

    scene: str | None = None
    track_ids: tuple[int, ...] = ()
    classes: tuple[str, ...] = ()
    classes_column: str = "predicted_class"
    timepoint_range: tuple[float, float] | None = None
    numeric_ranges: tuple[tuple[str, float, float], ...] = ()
    # ``(lo, hi)`` inclusive confidence window; rows with no confidence drop out.
    confidence_range: tuple[float, float] | None = None
    # --- QC / outlier filtering (F14-F16) -------------------------------
    # Both QC rules FLAG rows; ``qc_invert`` picks whether the flagged rows are
    # hidden or are the only ones shown.
    # Median-size outlier rule (F14). ``outlier_col`` is the discriminator
    # column; the sentinel ``"__volume__"`` resolves to
    # :meth:`TrackDataStore.size_column` (the µm³ volume, or a 2-D table's µm²
    # area). ``outlier_factor`` (N) multiplies the median; ``outlier_direction``
    # is "above" (col > N*median), "below" (col < median/N), or "both". A NULL
    # size is never an outlier.
    outlier_col: str | None = None
    outlier_factor: float | None = None
    outlier_direction: str = "above"
    # Minimum track length in timepoints (F15): flags the rows of tracks with
    # fewer than N distinct timepoints. Untracked rows (NULL track_id) are never
    # flagged.
    min_track_length: int | None = None
    # QC mode (F16): ``False`` hides the flagged rows, ``True`` shows ONLY them.
    # Applies to the outlier + min_track_length predicates only, never to the
    # ordinary filters.
    qc_invert: bool = False
    # --- v2 fields (each defaults to "no clause") ------------------------
    # Several scenes at once; () is every scene. A ``<dataset_id>::<scene>`` entry
    # (multi_store.encode_scene) matches that scene of that dataset only.
    scenes: tuple[str, ...] = ()
    # ``dataset_id IN (...)`` in a multi-project store; () is every dataset.
    datasets: tuple[str, ...] = ()
    # ``(scene, timepoint, object_id)`` of selected objects (a lasso on untracked data);
    # the scene may be a composite ``<dataset_id>::<scene>``.
    object_keys: tuple[tuple[str, int, int], ...] = ()
    # Feature rows with percentile / include-missing / invert (ANDed).
    numeric: tuple[NumericPredicate, ...] = ()
    # Category filters, ANDed with each other and with ``classes``.
    categorical: tuple[CategoricalPredicate, ...] = ()
    # Per-flag QC (edge-touching, size outlier, short track).
    qc: tuple[QCPredicate, ...] = ()


@dataclass(frozen=True)
class ColumnFacts:
    """What a filter widget needs to know about one column (:meth:`StoreFiltersMixin.column_facts`).

    Counts cover the whole table. ``n_missing`` counts NULL and NaN; the value statistics
    use the finite values only. ``percentiles`` pairs each of :data:`PERCENTILES` with its
    value. ``hist_edges`` has one more entry than ``hist_counts`` (equal-width bins over
    ``[min, max]``; the last bin includes ``max``). Non-numeric columns carry counts only.
    """

    column: str
    dtype: str
    numeric: bool
    n_rows: int
    n_missing: int
    n_distinct: int
    min: float | None = None
    max: float | None = None
    percentiles: tuple[tuple[float, float | None], ...] = ()
    hist_edges: tuple[float, ...] = ()
    hist_counts: tuple[int, ...] = ()


def _merge_spec(
    spec: FilterSpec | None,
    *,
    scene: str | None = None,
    track_ids: list[int] | None = None,
) -> FilterSpec:
    """Fold back-compat ``scene``/``track_ids`` kwargs into a ``FilterSpec``.

    Keeps the existing keyword-argument call sites working: an explicit ``scene``
    or ``track_ids`` overrides the corresponding field of ``spec`` (or seeds a
    fresh spec when ``spec`` is ``None``).
    """
    base = spec or FilterSpec()
    # dict[str, Any], not object: this is splatted into dataclasses.replace,
    # whose parameters are all differently typed.
    overrides: dict[str, Any] = {}
    if scene is not None:
        overrides["scene"] = scene
    if track_ids is not None:
        overrides["track_ids"] = tuple(int(t) for t in track_ids)
    if not overrides:
        return base
    return replace(base, **overrides)


def spec_scene(spec: FilterSpec) -> str | None:
    """The one scene ``spec`` narrows to, as given (not normalized), or ``None``/``""`` for several or every scene.

    A ``scenes`` tuple holding a single scene counts as that scene.
    """
    if spec.scene:
        return spec.scene
    if len(spec.scenes) == 1:
        return spec.scenes[0]
    return spec.scene


def without_track_ids(spec: FilterSpec) -> FilterSpec:
    """``spec`` with its track-id filter dropped and every other filter kept."""
    return replace(spec, track_ids=())


def outlier_rows_spec(
    outlier_col: str, factor: float, direction: str = "above", scene: str | None = None
) -> FilterSpec:
    """The spec that keeps ONLY the rows the median-size outlier rule flags (``qc_invert``).

    ``outlier_col`` may be the ``"__volume__"`` sentinel; ``scene`` optionally scopes
    both the rows and the median to one scene.
    """
    return FilterSpec(
        scene=scene,
        outlier_col=outlier_col,
        outlier_factor=factor,
        outlier_direction=direction,
        qc_invert=True,
    )


def _q(col: str) -> str:
    """``col`` as a DuckDB quoted identifier: any text, each ``"`` doubled.

    Quoting is what keeps a name from reaching SQL as anything but one identifier;
    :func:`require_columns` is what refuses a name the table does not have. Column
    names are not limited to a character class: a plate-map header such as
    ``Compound Name`` reaches the table as ``Metadata_Compound Name``.
    """
    if not isinstance(col, str) or not col or "\x00" in col:
        raise ValueError(f"Invalid column name {col!r}: expected a non-empty string.")
    return '"' + col.replace('"', '""') + '"'


def require_columns(columns: Iterable[str], available: Iterable[str], relation: str = "merged") -> None:
    """Raise ``ValueError`` naming each of ``columns`` that is not one of ``available`` (the relation's columns)."""
    have = set(available)
    unknown = [c for c in dict.fromkeys(columns) if c not in have]
    if unknown:
        raise ValueError(
            f"Invalid column name(s) {unknown[:10]}: not in the {relation} table ({len(have)} columns). "
            "Pick a column the viewer lists."
        )


def relation_column(con: Any, column: str, relation: str = "merged") -> str:
    """``column`` quoted for SQL over ``relation``, once ``con``'s catalog shows ``relation`` has it (else ``ValueError``).

    The catalog lookup binds the relation as a parameter and costs less than a ``DESCRIBE``
    (2.1 ms against 4.8 on a 659-column table, 3.1 against 8.7 on a two-project comparison view).
    """
    rows = con.execute("SELECT column_name FROM duckdb_columns() WHERE table_name = ?", [relation]).fetchall()
    require_columns([column], (str(r[0]) for r in rows), relation)
    return _q(column)


def _bound(value: float | None) -> float | None:
    """A finite float, or ``None`` for an open side (``None`` or NaN)."""
    if value is None:
        return None
    out = float(value)
    return None if math.isnan(out) else out


def _missing_sql(q: str) -> str:
    """TRUE when the quoted column ``q`` is NULL or NaN (never NULL itself)."""
    return f"({q} IS NULL OR isnan({q}))"


def _numeric_part(
    pred: NumericPredicate, quantile: Callable[[str, float], float | None]
) -> tuple[str, list[object]] | None:
    """The clause of one :class:`NumericPredicate`, or ``None`` when it adds none.

    ``quantile(column, fraction)`` resolves a percentile bound to its project-wide value.
    """
    if pred.mode not in _NUMERIC_MODES:
        raise ValueError(f"Invalid NumericPredicate.mode: {pred.mode!r}. Use 'value' or 'percentile'.")
    q = _q(pred.column)
    lo, hi = _bound(pred.lo), _bound(pred.hi)
    if pred.mode == "percentile":
        lo = None if lo is None or lo <= 0.0 else lo
        hi = None if hi is None or hi >= 100.0 else hi
    if lo is None and hi is None:
        return None
    tests: list[str] = []
    params: list[object] = []
    for op, value in ((">=", lo), ("<=", hi)):
        if value is None:
            continue
        tests.append(f"{q} {op} ?")
        # An all-missing column has no quantile: the NULL bound keeps no value.
        params.append(quantile(pred.column, value / 100.0) if pred.mode == "percentile" else value)
    in_range = " AND ".join(tests)
    keep = f"NOT ({in_range})" if pred.invert else f"({in_range})"
    missing = _missing_sql(q)
    if pred.include_missing:
        return f"({missing} OR {keep})", params
    return f"(NOT {missing} AND {keep})", params


def _categorical_part(pred: CategoricalPredicate) -> tuple[str, list[object]] | None:
    """The clause of one :class:`CategoricalPredicate`, or ``None`` when it has no values."""
    values = tuple(dict.fromkeys(str(v) for v in pred.values))
    if not values:
        return None
    q = _q(pred.column)
    placeholders = ", ".join("?" for _ in values)
    test = f"CAST({q} AS VARCHAR) {'NOT IN' if pred.exclude else 'IN'} ({placeholders})"
    if pred.include_missing:
        return f"({q} IS NULL OR {test})", list(values)
    return f"({q} IS NOT NULL AND {test})", list(values)


def _unique_keys(parts: list[tuple[str, str, list[object]]]) -> list[tuple[str, str, list[object]]]:
    """Suffix a repeated clause key with ``#2``, ``#3``... so every key names one clause."""
    seen: dict[str, int] = {}
    out = []
    for key, sql, params in parts:
        seen[key] = seen.get(key, 0) + 1
        out.append((key if seen[key] == 1 else f"{key}#{seen[key]}", sql, params))
    return out


def _chunks(items: list, size: int) -> list[list]:
    return [items[i : i + size] for i in range(0, len(items), size)]


class StoreFiltersMixin:
    """Compiles a :class:`FilterSpec` into a parametrized WHERE over the store's ``merged`` table.

    The host class (``TrackDataStore``) provides :meth:`_resolve_outlier_col`, which
    resolves the volume sentinel against its schema, :meth:`all_columns` (the short-track
    rule keys a track on its scene and project), and, for the v2 clauses and the filter
    facts, its connection (``_con``), :meth:`_merged_types` and the per-instance query
    memo ``_query_cache``.
    """

    if TYPE_CHECKING:
        _con: Any
        _query_cache: dict

        def _resolve_outlier_col(self, col: str | None) -> str | None: ...

        def all_columns(self) -> list[str]: ...

        def _merged_types(self) -> dict[str, str]: ...

    # ------------------------------------------------------------- the WHERE
    def _where(self, spec: FilterSpec) -> tuple[str, list[object]]:
        """Build a parametrized WHERE body (no leading ``WHERE``) from a spec.

        Returns ``(sql_fragment, params)`` where every active filter is ANDed.
        An empty/all-default spec returns ``("", [])``. SECURITY: every column
        name a spec names must be a column of the table (:meth:`_require_columns`)
        and is interpolated quoted (:func:`_q`); all user values are bound parameters.
        """
        parts = self._filter_parts(spec)
        params: list[object] = []
        for _, _, part_params in parts:
            params.extend(part_params)
        return " AND ".join(sql for _, sql, _ in parts), params

    def _filter_parts(
        self, spec: FilterSpec, omit: str | None = None, track_lengths: str | None = None
    ) -> list[tuple[str, str, list[object]]]:
        """``(key, sql, params)`` of every active clause, in WHERE order, minus the clause keyed ``omit``.

        The QC rules' medians and track lengths are computed over the rows the ordinary
        clauses keep, so leaving an ordinary clause out widens their scope too.
        ``track_lengths`` names a precomputed column of ``__dv_track_lengths`` for this
        scope (:meth:`filter_impacts`); without it the short-track rule is a subquery.
        """
        ordinary, scope_sql, scope_params = self._scope(spec, omit)
        qc = _unique_keys(self._qc_parts(spec, scope_sql, scope_params, track_lengths))
        return ordinary + [p for p in qc if p[0] != omit]

    def _scope(
        self, spec: FilterSpec, omit: str | None
    ) -> tuple[list[tuple[str, str, list[object]]], str, list[object]]:
        """The ordinary clauses minus ``omit``, and their AND-ed SQL and parameters."""
        ordinary = [p for p in _unique_keys(self._ordinary_parts(spec)) if p[0] != omit]
        return ordinary, " AND ".join(sql for _, sql, _ in ordinary), [v for _, _, ps in ordinary for v in ps]

    def _ordinary_parts(self, spec: FilterSpec) -> list[tuple[str, str, list[object]]]:
        """Every non-QC clause: scope, selection, categories, ranges."""
        # track_data imports this module, so its scene normalizer is imported at call time.
        from .track_data import norm_scene_value

        parts: list[tuple[str, str, list[object]]] = []
        if spec.scene:
            parts.append(("scene", "scene_key = ?", [norm_scene_value(spec.scene)]))

        if spec.track_ids:
            placeholders = ", ".join("?" for _ in spec.track_ids)
            parts.append(("track_ids", f"track_id IN ({placeholders})", [int(t) for t in spec.track_ids]))

        self._require_columns(
            [
                *([spec.classes_column or "predicted_class"] if spec.classes else []),
                *(col for col, _, _ in spec.numeric_ranges),
                *(cat.column for cat in spec.categorical),
                *(num.column for num in spec.numeric),
            ]
        )
        if spec.classes:
            # Categorical include-filter on ANY low-cardinality string column,
            # not just predicted_class. The column must be one of the table's and is
            # interpolated quoted; values stay bound params.
            col = spec.classes_column or "predicted_class"
            placeholders = ", ".join("?" for _ in spec.classes)
            parts.append(("classes", f"{_q(col)} IN ({placeholders})", [str(c) for c in spec.classes]))

        if spec.timepoint_range is not None:
            lo, hi = spec.timepoint_range
            parts.append(("timepoint", "timepoint BETWEEN ? AND ?", [lo, hi]))

        for col, lo, hi in spec.numeric_ranges:
            parts.append((f"numeric:{col}", f"{_q(col)} BETWEEN ? AND ?", [lo, hi]))

        if spec.confidence_range is not None:
            lo, hi = spec.confidence_range
            parts.append(("confidence", "confidence BETWEEN ? AND ?", [lo, hi]))

        if spec.scenes:
            parts.append(("scenes", *self._scenes_part(spec.scenes)))
        if spec.datasets:
            from .multi_store import dataset_clause

            self._require_dataset_column("FilterSpec.datasets")
            sql, params = dataset_clause(spec.datasets)
            parts.append(("datasets", sql, params))
        if spec.object_keys:
            parts.append(("object_keys", *self._object_keys_part(spec.object_keys)))
        for cat in spec.categorical:
            built = _categorical_part(cat)
            if built is not None:
                parts.append((f"categorical:{cat.column}", *built))
        for num in spec.numeric:
            built = _numeric_part(num, self._project_quantile)
            if built is not None:
                parts.append((f"numeric:{num.column}", *built))
        return parts

    def _qc_parts(
        self, spec: FilterSpec, scope_sql: str, scope_params: list[object], track_lengths: str | None = None
    ) -> list[tuple[str, str, list[object]]]:
        """The QC clauses: the legacy combined rule (key ``qc``), then one per v2 flag.

        A v2 ``"exclude"`` flag is its own clause (``qc:<flag>``); the ``"only"`` flags
        form one OR group (``qc:only``).
        """
        parts: list[tuple[str, str, list[object]]] = []
        # Each QC predicate is a FLAG wrapped in COALESCE(..., FALSE): a comparison
        # against a NULL size (or a NULL track_id) is NULL, and both NULL and
        # NOT(NULL) drop the row, so without it rows the rule cannot judge vanish
        # in either mode. The legacy flags are ORed: "hide" drops a row flagged by
        # either rule and "show only" returns the union.
        flags: list[str] = []
        qc_params: list[object] = []
        out_col = self._resolve_outlier_col(spec.outlier_col)
        if out_col and spec.outlier_factor is not None:
            sql, params = self._size_flag(out_col, spec.outlier_factor, spec.outlier_direction, scope_sql, scope_params)
            flags.append(sql)
            qc_params.extend(params)
        if spec.min_track_length is not None:
            sql, params = self._short_track_flag(spec.min_track_length, scope_sql, scope_params, track_lengths)
            flags.append(sql)
            qc_params.extend(params)
        if flags:
            flagged = " OR ".join(flags)
            parts.append(("qc", f"({flagged})" if spec.qc_invert else f"NOT ({flagged})", qc_params))

        only: list[tuple[str, list[object]]] = []
        for pred in spec.qc:
            if pred.flag not in QC_FLAGS:
                raise ValueError(f"Invalid QCPredicate.flag: {pred.flag!r}. Use one of {', '.join(QC_FLAGS)}.")
            if pred.mode not in QC_MODES:
                raise ValueError(f"Invalid QCPredicate.mode: {pred.mode!r}. Use one of {', '.join(QC_MODES)}.")
            if pred.mode == "include":
                continue
            flag = self._qc_flag(pred, scope_sql, scope_params, track_lengths)
            if pred.mode == "only":
                # A flag the store cannot judge marks nothing, so "only" it keeps no row.
                only.append(flag or ("FALSE", []))
            elif flag is not None:
                parts.append((f"qc:{pred.flag}", f"NOT {flag[0]}", flag[1]))
        if only:
            parts.append(("qc:only", f"({' OR '.join(sql for sql, _ in only)})", [v for _, ps in only for v in ps]))
        return parts

    def _qc_flag(
        self, pred: QCPredicate, scope_sql: str, scope_params: list[object], track_lengths: str | None = None
    ) -> tuple[str, list[object]] | None:
        """The NULL-safe flag expression of one v2 predicate, or ``None`` when the store cannot judge it."""
        if pred.flag == QC_SIZE_OUTLIER:
            from .track_data import VOLUME_SENTINEL

            if pred.factor is None or not float(pred.factor) > 0.0:
                raise ValueError(f"The size_outlier flag needs a positive factor, got {pred.factor!r}.")
            col = self._resolve_outlier_col(pred.column or VOLUME_SENTINEL)
            if not col:
                return None
            return self._size_flag(col, pred.factor, pred.direction, scope_sql, scope_params)
        if pred.flag == QC_SHORT_TRACK:
            if pred.min_length is None:
                raise ValueError("The short_track flag needs min_length (the minimum track length in timepoints).")
            return self._short_track_flag(pred.min_length, scope_sql, scope_params, track_lengths)
        return self._edge_flag(pred.column)

    @staticmethod
    def _size_flag(
        col: str, factor: float, direction: str | None, scope_sql: str, scope_params: list[object]
    ) -> tuple[str, list[object]]:
        """``size > N * median`` / ``< median / N`` / either, over the ordinary-filtered rows."""
        q = _q(col)
        factor = float(factor)
        scope = f" WHERE {scope_sql}" if scope_sql else ""
        # A NaN size is missing, like a NULL one: DuckDB orders NaN above every value, so it
        # would compare as an "above" outlier and pull the median up.
        median_sub = f"(SELECT median({q}) FILTER (WHERE NOT isnan({q})) FROM merged{scope})"
        direction = direction or "above"
        above = f"{q} > ? * {median_sub}"
        below = f"{q} < {median_sub} / ?"
        judged = f"NOT isnan({q})"
        if direction == "above":
            return f"COALESCE({judged} AND {above}, FALSE)", [factor, *scope_params]
        if direction == "below":
            return f"COALESCE({judged} AND {below}, FALSE)", [*scope_params, factor]
        if direction == "both":
            return f"COALESCE({judged} AND ({above} OR {below}), FALSE)", [factor, *scope_params, *scope_params, factor]
        raise ValueError(f"Invalid outlier_direction: {direction!r}. Use 'above', 'below', or 'both'.")

    def _track_key(self) -> str:
        """The columns naming one track: a track id repeats across scenes (and across projects)."""
        columns = self.all_columns()
        return ", ".join([*(c for c in TRACK_SCOPE_COLUMNS if c in columns), "track_id"])

    def _short_track_flag(
        self, min_length: int, scope_sql: str, scope_params: list[object], track_lengths: str | None = None
    ) -> tuple[str, list[object]]:
        """Rows of tracked tracks with fewer than ``min_length`` distinct timepoints in scope."""
        if track_lengths is not None:
            # A column joined onto each row: its track's timepoints in this scope (0 = none,
            # NULL = untracked).
            return f"COALESCE({track_lengths} BETWEEN 1 AND ?, FALSE)", [int(min_length) - 1]
        # A short track is a TRACKED track with fewer than N timepoints in the
        # filtered set. Untracked rows are kept out of the subquery so their NULL
        # group is never counted as a track. COUNT(DISTINCT timepoint): the
        # predictions LEFT JOIN can fan out a (object_id, timepoint) row if the
        # predictions CSV duplicates a key, which would inflate COUNT(*). Tracks are
        # grouped by scene (and project) too: each scene's tracker numbers from 1.
        key = self._track_key()
        tracked = f" WHERE {scope_sql} AND track_id IS NOT NULL" if scope_sql else " WHERE track_id IS NOT NULL"
        sql = (
            f"COALESCE(({key}) IN (SELECT {key} FROM merged{tracked} "
            f"GROUP BY {key} HAVING COUNT(DISTINCT timepoint) < ?), FALSE)"
        )
        return sql, [*scope_params, int(min_length)]

    def _edge_flag(self, column: str | None) -> tuple[str, list[object]] | None:
        """Objects whose bounding box touches the image border (see :class:`QCPredicate`)."""
        axes = self.edge_bbox_axes(column)
        if not axes:
            return None
        far = self._edge_far_sides(axes)
        terms: list[str] = []
        params: list[object] = []
        for axis, (lo, hi) in axes.items():
            terms.append(f"{lo} <= 0")
            ends = far[axis]
            if None in ends:  # one project: a single far edge
                terms.append(f"{hi} >= ?")
                params.append(ends[None])
            elif ends:
                terms.append(f"{hi} >= CASE dataset_id {' '.join('WHEN ? THEN ?' for _ in ends)} END")
                params.extend(v for item in ends.items() for v in item)
        return f"COALESCE({' OR '.join(terms)}, FALSE)", params

    def _edge_far_sides(self, axes: dict[str, tuple[str, str]]) -> dict[str, dict[str | None, float]]:
        """``{axis: {dataset_id or None: far edge}}``, only where some object starts at 0 (memoized).

        One project has a single far edge per axis (key ``None``); a multi-project store
        has one per dataset, since its projects can differ in image size.
        """
        key = ("__edge_far_sides__", tuple(sorted(axes.items())))
        cached = self._facts_cache_get(key)
        if cached is not None:
            return cached
        per_dataset = "dataset_id" in self.all_columns()
        aggs = ", ".join(f"MIN({lo}), MAX({hi})" for lo, hi in axes.values())
        if per_dataset:
            rows = self._con.execute(f"SELECT dataset_id, {aggs} FROM merged GROUP BY dataset_id").fetchall()
        else:
            rows = [(None, *self._con.execute(f"SELECT {aggs} FROM merged").fetchone())]
        out: dict[str, dict[str | None, float]] = {axis: {} for axis in axes}
        for dataset, *extents in rows:
            for i, axis in enumerate(axes):
                lo, hi = extents[2 * i], extents[2 * i + 1]
                if lo is not None and hi is not None and float(lo) <= 0.0:
                    out[axis][None if dataset is None else str(dataset)] = float(hi)
        self._facts_cache_put(key, out)
        return out

    def _project_quantile(self, column: str, fraction: float) -> float | None:
        """The ``fraction`` quantile of ``column`` over the whole table, NaN left out (memoized)."""
        key = ("__project_quantile__", column, float(fraction))
        cached = self._facts_cache_get(key)
        if cached is not None:
            return cached[0]
        q = _q(column)
        row = self._con.execute(
            f"SELECT quantile_cont({q}, ?) FILTER (WHERE NOT isnan({q})) FROM merged", [fraction]
        ).fetchone()
        value = None if row is None or row[0] is None else float(row[0])
        self._facts_cache_put(key, (value,))
        return value

    def edge_bbox_axes(self, column: str | None = None) -> dict[str, tuple[str, str]]:
        """``{axis: (min_sql, max_sql)}`` the edge flag judges, or ``{}`` without ``gpu_bbox_*`` columns.

        Each side is a SQL expression COALESCEing that side over every channel of one
        compartment and image chain (all channels share the compartment's mask, so a
        row missing one channel's measurement still has a box). ``column`` (any one bbox
        column) picks that compartment and chain; the default prefers ``nuclei``.
        """
        groups: dict[tuple[str, str, str], dict[tuple[str, str], list[tuple[int, str]]]] = {}
        for col in self.all_columns():
            m = _BBOX_RE.match(col)
            if m is None:
                continue
            key = (m["comp"], m["chain"] or "", m["um"] or "")
            side = (m["axis"], m["end"])
            groups.setdefault(key, {}).setdefault(side, []).append((int(m["ch"][1:]), col))
        if column is not None:
            m = _BBOX_RE.match(column)
            if m is None:
                raise ValueError(f"{column!r} is not a gpu_bbox_* column; the edge flag needs one to pick its boxes.")
            chosen: tuple[str, str, str] | None = (m["comp"], m["chain"] or "", m["um"] or "")
        else:
            chosen = min(groups, key=lambda k: (k[0] != "nuclei", k), default=None)
        sides = groups.get(chosen, {}) if chosen is not None else {}

        def side_sql(axis: str, end: str) -> str:
            return f"COALESCE({', '.join(_q(c) for _, c in sorted(sides[(axis, end)]))})"

        return {
            axis: (side_sql(axis, "min"), side_sql(axis, "max"))
            for axis in "xyz"
            if (axis, "min") in sides and (axis, "max") in sides
        }

    def _scenes_part(self, scenes: Sequence[str]) -> tuple[str, list[object]]:
        """``scene_key IN (...)``, plus ``(dataset_id = ? AND scene_key = ?)`` per composite scene."""
        from .multi_store import decode_scene
        from .track_data import norm_scene_value

        plain: list[str] = []
        composite: list[tuple[str, str]] = []
        for value in dict.fromkeys(str(s) for s in scenes):
            dataset, scene = decode_scene(value)
            if dataset is None:
                plain.append(norm_scene_value(scene))
            else:
                composite.append((dataset, norm_scene_value(scene)))
        terms: list[str] = []
        params: list[object] = []
        if plain:
            terms.append(f"scene_key IN ({', '.join('?' for _ in plain)})")
            params.extend(plain)
        if composite:
            self._require_dataset_column("A '<dataset>::<scene>' scene")
            for dataset, scene in composite:
                terms.append("(dataset_id = ? AND scene_key = ?)")
                params.extend([dataset, scene])
        return f"({' OR '.join(terms)})", params

    def _object_keys_part(self, keys: Sequence[tuple[str, int, int]]) -> tuple[str, list[object]]:
        """Semi-join on the selected ``(scene_key, timepoint, object_id)`` keys (three list parameters)."""
        from .multi_store import decode_scene
        from .track_data import norm_scene_value

        plain: list[tuple[str, int, int]] = []
        composite: list[tuple[str, str, int, int]] = []
        for scene_value, timepoint, object_id in keys:
            dataset, scene = decode_scene(str(scene_value))
            if dataset is None:
                plain.append((norm_scene_value(scene), int(timepoint), int(object_id)))
            else:
                composite.append((dataset, norm_scene_value(scene), int(timepoint), int(object_id)))
        terms: list[str] = []
        params: list[object] = []
        # One list parameter per key column, unnested side by side: a lasso of 20k
        # objects binds three lists, not 60k scalars.
        if plain:
            terms.append(
                "(scene_key, timepoint, object_id) IN "
                "(SELECT unnest(?::VARCHAR[]), unnest(?::BIGINT[]), unnest(?::BIGINT[]))"
            )
            params.extend(list(column) for column in zip(*plain, strict=True))
        if composite:
            self._require_dataset_column("A '<dataset>::<scene>' object key")
            terms.append(
                "(dataset_id, scene_key, timepoint, object_id) IN "
                "(SELECT unnest(?::VARCHAR[]), unnest(?::VARCHAR[]), unnest(?::BIGINT[]), unnest(?::BIGINT[]))"
            )
            params.extend(list(column) for column in zip(*composite, strict=True))
        return f"({' OR '.join(terms)})", params

    def _require_columns(self, columns: Iterable[str]) -> None:
        """Raise ``ValueError`` for any of ``columns`` that ``merged`` does not have (see :func:`require_columns`)."""
        names = list(columns)
        if names:
            require_columns(names, self.all_columns())

    def _require_dataset_column(self, what: str) -> None:
        if "dataset_id" not in self.all_columns():
            raise ValueError(
                f"{what} needs a multi-project store, but this store has no dataset_id column. "
                "Leave datasets empty and use plain scene names for a single project."
            )

    # ------------------------------------------------------- filter facts
    def available_qc_flags(self) -> tuple[str, ...]:
        """The :data:`QC_FLAGS` this store can judge: a size column, tracked rows, bounding boxes."""
        from .track_data import VOLUME_SENTINEL

        flags = []
        if self._resolve_outlier_col(VOLUME_SENTINEL):
            flags.append(QC_SIZE_OUTLIER)
        if self._con.execute("SELECT 1 FROM merged WHERE track_id IS NOT NULL LIMIT 1").fetchone() is not None:
            flags.append(QC_SHORT_TRACK)
        if self.edge_bbox_axes():
            flags.append(QC_EDGE)
        return tuple(flags)

    def filter_impacts(self, spec: FilterSpec, keys: Sequence[str] | None = None) -> dict[str, int]:
        """Rows each active clause removes, given every other clause (leave-one-out).

        Keys name the clauses in WHERE order: ``scene``, ``track_ids``, ``classes``,
        ``timepoint``, ``numeric:<col>``, ``confidence``, ``scenes``, ``datasets``,
        ``object_keys``, ``categorical:<col>``, ``qc`` (the legacy combined rule),
        ``qc:<flag>`` per excluded flag and ``qc:only`` for the "only" flags; a repeated
        key gets ``#2``.... Each value is ``rows kept without that clause - rows kept
        with all of them``. ``keys`` limits the work to those clauses (lazy impacts, e.g.
        one chip on hover); unknown or inactive keys are ignored. An empty spec returns
        ``{}``.

        All counts come from ``COUNT(*) FILTER (...)`` over one scan per
        :data:`_MAX_EXPRS_PER_SELECT` clauses. The scan reads a MATERIALIZED copy of just
        the referenced columns (a CTE named ``merged`` shadows the table), so the QC
        rules' subqueries, repeated in every leave-one-out expression, do not each
        re-read a wide parquet cache. Measured on a 123k-row, 1,960-column store: 8
        clauses 0.78 -> 0.29 s with that and the precomputed track lengths below; 4
        clauses 0.06 s.
        """
        active = [key for key, _, _ in self._filter_parts(spec)]
        wanted = active if keys is None else [k for k in active if k in set(keys)]
        if not wanted:
            return {}
        cache_key = ("filter_impacts", spec, tuple(wanted))
        cached = self._facts_cache_get(cache_key)
        if cached is not None:
            return dict(cached)
        # The short-track rule's GROUP BY subquery, repeated in every leave-one-out
        # expression, cost 0.2 s of 0.46 on the 1,960-column store. Instead each scope's
        # per-track timepoint count is computed once (scope i -> column __dv_n<i>, by a
        # two-level GROUP BY: COUNT(DISTINCT) with FILTERs took twice as long) and joined
        # onto the rows, so each flag is a column comparison.
        ordinary_keys = {key for key, _, _ in self._scope(spec, None)[0]}
        scopes: list[str | None] = [None, *(k for k in wanted if k in ordinary_keys)]
        needs_lengths = spec.min_track_length is not None or any(
            p.flag == QC_SHORT_TRACK and p.mode != "include" for p in spec.qc
        )
        prefix_sql = ""
        prefix_params: list[object] = []
        source_from = "merged"
        if needs_lengths:
            in_scope: list[str] = []
            for i, omit in enumerate(scopes):
                _, scope_sql, scope_params = self._scope(spec, omit)
                in_scope.append(f"bool_or({scope_sql or 'TRUE'}) AS __dv_s{i}")
                prefix_params.extend(scope_params)
            lengths = ", ".join(f"COUNT(*) FILTER (WHERE __dv_s{i}) AS __dv_n{i}" for i in range(len(scopes)))
            key = self._track_key()
            prefix_sql = (
                f", __dv_track_lengths AS MATERIALIZED (SELECT {key}, {lengths} FROM "
                f"(SELECT {key}, timepoint, {', '.join(in_scope)} FROM merged "
                f"WHERE track_id IS NOT NULL AND timepoint IS NOT NULL GROUP BY {key}, timepoint) "
                f"GROUP BY {key})"
            )
            source_from = f"merged LEFT JOIN __dv_track_lengths USING ({key})"

        def where_for(omit: str | None) -> tuple[str, list[object]]:
            lengths = f"__dv_n{scopes.index(omit if omit in ordinary_keys else None)}" if needs_lengths else None
            parts = self._filter_parts(spec, omit=omit, track_lengths=lengths)
            return " AND ".join(sql for _, sql, _ in parts), [v for _, _, ps in parts for v in ps]

        wheres = [where_for(None), *(where_for(key) for key in wanted)]
        sql_text = " ".join(sql for sql, _ in wheres) + prefix_sql
        referenced = {name.replace('""', '"') for name in _QUOTED_RE.findall(sql_text)}
        columns = [c for c in self.all_columns() if c in referenced or c in _UNQUOTED_FILTER_COLUMNS]
        source = f"WITH merged AS MATERIALIZED (SELECT {', '.join(_q(c) for c in columns)} FROM merged){prefix_sql} "
        counts: list[int] = []
        for chunk in _chunks(wheres, _MAX_EXPRS_PER_SELECT):
            exprs = [f"COUNT(*) FILTER (WHERE {sql})" if sql else "COUNT(*)" for sql, _ in chunk]
            params = [*prefix_params, *(v for _, ps in chunk for v in ps)]
            row = self._con.execute(f"{source}SELECT {', '.join(exprs)} FROM {source_from}", params).fetchone()
            counts.extend(int(c or 0) for c in row)
        kept = counts[0]
        out = {key: counts[i + 1] - kept for i, key in enumerate(wanted)}
        self._facts_cache_put(cache_key, out)
        return dict(out)

    def column_facts(self, columns: str | Sequence[str], bins: int = 30) -> dict[str, ColumnFacts]:
        """:class:`ColumnFacts` of each column over the whole table, keyed by column.

        Statistics are batched at :data:`_MAX_EXPRS_PER_SELECT` columns per SELECT (one
        scan each), then the histograms (``bins`` equal-width bins; ``0`` skips them) in
        the same batches. Results are memoized for the life of the store. Raises
        ``ValueError`` for a column the table does not have.
        """
        names = [columns] if isinstance(columns, str) else list(dict.fromkeys(columns))
        types = self._merged_types()
        unknown = [c for c in names if c not in types]
        if unknown:
            raise ValueError(f"Unknown column(s) {unknown}; the merged table has {len(types)} columns.")
        bins = max(int(bins), 0)
        out: dict[str, ColumnFacts] = {}
        todo: list[str] = []
        for col in names:
            hit = self._facts_cache_get(("column_facts", col, bins))
            if hit is not None:
                out[col] = hit
            else:
                todo.append(col)
        for chunk in _chunks(todo, _MAX_EXPRS_PER_SELECT):
            for facts in self._column_facts_batch(chunk, types, bins):
                self._facts_cache_put(("column_facts", facts.column, bins), facts)
                out[facts.column] = facts
        return {col: out[col] for col in names}

    def _column_facts_batch(self, cols: list[str], types: dict[str, str], bins: int) -> list[ColumnFacts]:
        from .track_data import _is_numeric_type

        numeric = {c: _is_numeric_type(types[c]) for c in cols}
        n_rows, stats = self._column_stats(cols, numeric, finite_only=False)
        # Plain MIN/MAX/quantiles come from parquet statistics or one pass, where the
        # isfinite() FILTER forces a full scan (10x on the lattice). DuckDB sorts NaN above
        # every value, so a NaN or an infinity shows up as a non-finite MIN or MAX; only
        # those columns are recomputed over their finite values.
        dirty = [c for c in cols if any(v is not None and not math.isfinite(v) for v in stats[c][2:4])]
        if dirty:
            stats.update(self._column_stats(dirty, numeric, finite_only=True)[1])
        facts: list[ColumnFacts] = []
        hist_cols: list[tuple[str, float, float, bool]] = []
        for col in cols:
            n_present, n_distinct, lo, hi, qs = stats[col]
            pct: tuple[tuple[float, float | None], ...] = ()
            if numeric[col]:
                values = list(qs) if qs is not None else [None] * len(PERCENTILES)
                pct = tuple((p, None if v is None else float(v)) for p, v in zip(PERCENTILES, values, strict=True))
                if bins and lo is not None and hi is not None:
                    hist_cols.append((col, lo, hi, col in dirty))
            facts.append(
                ColumnFacts(
                    column=col,
                    dtype=types[col],
                    numeric=numeric[col],
                    n_rows=n_rows,
                    n_missing=n_rows - n_present,
                    n_distinct=n_distinct,
                    min=lo,
                    max=hi,
                    percentiles=pct,
                )
            )
        if hist_cols:
            hists = self._histograms(hist_cols, bins)
            facts = [
                replace(f, hist_edges=hists[f.column][0], hist_counts=hists[f.column][1]) if f.column in hists else f
                for f in facts
            ]
        return facts

    def _column_stats(
        self, cols: list[str], numeric: dict[str, bool], *, finite_only: bool
    ) -> tuple[int, dict[str, tuple[int, int, float | None, float | None, Any]]]:
        """``(n_rows, {col: (n_present, n_distinct, min, max, quantiles)})`` in one scan.

        ``finite_only`` counts NaN as missing and takes min/max/quantiles over the finite
        values only; text columns get counts only.
        """
        fractions = [p / 100.0 for p in PERCENTILES]
        exprs = ["COUNT(*)"]
        for col in cols:
            q = _q(col)
            if not numeric[col]:
                exprs += [f"COUNT({q})", f"COUNT(DISTINCT {q})", "NULL", "NULL", "NULL"]
            elif finite_only:
                finite = f"FILTER (WHERE isfinite({q}))"
                exprs += [
                    f"COUNT(*) FILTER (WHERE NOT {_missing_sql(q)})",
                    f"COUNT(DISTINCT {q}) FILTER (WHERE NOT isnan({q}))",
                    f"MIN({q}) {finite}",
                    f"MAX({q}) {finite}",
                    f"quantile_cont({q}, {fractions}) {finite}",
                ]
            else:
                exprs += [
                    f"COUNT({q})",
                    f"COUNT(DISTINCT {q})",
                    f"MIN({q})",
                    f"MAX({q})",
                    f"quantile_cont({q}, {fractions})",
                ]
        row = self._con.execute(f"SELECT {', '.join(exprs)} FROM merged").fetchone()
        stats = {}
        for i, col in enumerate(cols):
            n_present, n_distinct, lo, hi, qs = row[1 + 5 * i : 6 + 5 * i]
            stats[col] = (
                int(n_present or 0),
                int(n_distinct or 0),
                None if lo is None else float(lo),
                None if hi is None else float(hi),
                qs,
            )
        return int(row[0] or 0), stats

    def _histograms(
        self, cols: list[tuple[str, float, float, bool]], bins: int
    ) -> dict[str, tuple[tuple[float, ...], tuple[int, ...]]]:
        """Equal-width histograms of the finite values of each ``(column, min, max, has_nonfinite)``, in one scan."""
        exprs: list[str] = []
        params: list[object] = []
        n_bins: dict[str, int] = {}
        for col, lo, hi, nonfinite in cols:
            q = _q(col)
            n = bins if hi > lo else 1
            width = (hi - lo) / n if hi > lo else 1.0
            n_bins[col] = n
            # A NULL value gives a NULL bin, which histogram() skips; the maximum lands in
            # bin n and is folded into the last bin below (not LEAST(): it ignores NULLs).
            index = f"CAST(floor(({q} - ?) / ?) AS BIGINT)"
            # CASE, not FILTER: DuckDB evaluates an aggregate's argument before its FILTER,
            # and casting NaN to BIGINT raises.
            exprs.append(f"histogram(CASE WHEN isfinite({q}) THEN {index} END)" if nonfinite else f"histogram({index})")
            params += [lo, width]
        row = self._con.execute(f"SELECT {', '.join(exprs)} FROM merged", params).fetchone()
        out: dict[str, tuple[tuple[float, ...], tuple[int, ...]]] = {}
        for (col, lo, hi, _), counts_map in zip(cols, row, strict=True):
            n = n_bins[col]
            counts = [0] * n
            for idx, count in dict(counts_map or {}).items():
                counts[min(max(int(idx), 0), n - 1)] += int(count)
            if hi > lo:
                edges = tuple(lo + (hi - lo) * i / n for i in range(n)) + (hi,)
            else:
                edges = (lo, hi)
            out[col] = (edges, tuple(counts))
        return out

    def _facts_cache_get(self, key: tuple) -> Any:
        cache = getattr(self, "_query_cache", None)
        try:
            return None if cache is None else cache.get(key)
        except TypeError:  # an unhashable spec value (a list) runs uncached
            return None

    def _facts_cache_put(self, key: tuple, value: Any) -> None:
        cache = getattr(self, "_query_cache", None)
        if cache is None:
            return
        try:
            cache[key] = value
        except TypeError:
            pass
