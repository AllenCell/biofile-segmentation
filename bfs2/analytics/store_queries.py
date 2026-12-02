"""Data Viewer store queries that summarize the merged table (traits, scenes, groups, KPI relations).

:class:`~bfs2.analytics.track_data.TrackDataStore` inherits :class:`StoreQueriesMixin`, so a
query method added here is a store method (and is locked by the viewer's store proxy like
the rest) without editing ``track_data.py``:

- :meth:`~StoreQueriesMixin.dataset_traits`: the :class:`~bfs2.analytics.dataset_traits.DatasetTraits`
  that decide the view mode, counted over every scene in one ``GROUP BY scene_key`` pass;
- :meth:`~StoreQueriesMixin.run_filtered`: the rows a filter selects, as the
  :class:`~bfs2.analytics.viewer_kpis.FilteredRelation` the KPI engine takes;
- :meth:`~StoreQueriesMixin.group_summary`: the two-level (object -> site -> well) aggregation
  of :func:`bfs2.analytics.viewer_kpis.group_summary` over the store, for the plate map and
  dose-response fits;
- :meth:`~StoreQueriesMixin.metadata_columns` and :meth:`~StoreQueriesMixin.scene_index`: the
  per-scene annotation columns and the naturally ordered scenes with their object counts.

The per-object size column is :meth:`TrackDataStore.size_column` (the µm³ volume, else a 2-D
table's µm² area); :meth:`dataset_traits` reports the same column.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

from .dataset_traits import (
    SCENE_KEY_COLUMN,
    DatasetTraits,
    SceneSummary,
    build_dataset_traits,
    well_column_from_schema,
)
from .store_filters import FilterSpec
from .workspace import SCENE_SEPARATOR

if TYPE_CHECKING:
    import pandas as pd

    from .viewer_kpis import FilteredRelation

__all__ = ["SceneIndexEntry", "StoreQueriesMixin"]

# The multi-project store's project column: scene and track ids repeat across projects.
_DATASET_COLUMN = "dataset_id"
_METADATA_PREFIX = "metadata_"
_PLATE_COLUMN = "metadata_plate"
# COUNT(DISTINCT ...) terms per SELECT: one SELECT over 639 of them overflowed DuckDB's stack on Windows.
_MAX_DISTINCT_PER_SELECT = 50


def _memoized[F: Callable[..., Any]](method: F) -> F:
    """``track_data._memoize_query`` for a mixin method, applied on its first call.

    ``track_data`` imports this module before it defines the decorator, so the decorator
    cannot be imported when this class body runs. The cache, its key normalization and the
    copy-on-return are the store's own.
    """
    memo: Callable[..., Any] | None = None

    @functools.wraps(method)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal memo
        if memo is None:
            from .track_data import _memoize_query

            memo = _memoize_query(method)
        return memo(self, *args, **kwargs)

    return cast(F, wrapper)


def _ident(name: str) -> str:
    """Quote a schema column name as a DuckDB identifier (harvested ``Metadata_*`` names may hold any text)."""
    return '"' + name.replace('"', '""') + '"'


def _raw_scene_column(columns: Sequence[str]) -> str | None:
    """The features table's own scene column (``scene_id``, ``scene`` or ``position``), or ``None``."""
    from .track_data import _SCENE_COLUMNS

    return next((c for c in _SCENE_COLUMNS if c in columns), None)


def _is_metadata_column(column: str) -> bool:
    return column.lower().startswith(_METADATA_PREFIX)


def _single_value(lo: object, hi: object) -> str | None:
    """The one value a scene holds (``MIN == MAX``), or ``None`` when it holds none or several."""
    return None if lo is None or lo != hi else str(lo)


@dataclass(frozen=True)
class SceneIndexEntry:
    """One scene of the merged table, as the scene picker and plate views list it.

    ``scene`` is the normalized ``scene_key`` (the value ``FilterSpec.scene`` takes);
    ``scene_ids`` holds the raw scene names that normalize to it (more than one when
    files share an ``S<n>`` token). ``plate`` / ``well`` are the scene's
    ``Metadata_Plate`` / ``Metadata_Well`` when it holds exactly one value. ``label``
    names the scene for display: ``B04 · S3``, prefixed with the plate when the table
    holds several plates, else the scene key alone.
    """

    scene: str
    n_objects: int
    label: str
    scene_ids: tuple[str, ...] = ()
    plate: str | None = None
    well: str | None = None


def _scene_label(entry: SceneIndexEntry, *, with_plate: bool) -> str:
    """``B04 · S3`` (``P2 B04 · S3`` with the plate), or the scene key when the well is unknown."""
    if not entry.well:
        return entry.scene
    where = f"{entry.plate} {entry.well}" if with_plate and entry.plate else entry.well
    return f"{where} · {entry.scene}"


class StoreQueriesMixin:
    """Summary queries over the store's ``merged`` table.

    The host class (``TrackDataStore``) provides the connection, the schema, the
    ``has_predictions`` fact and the WHERE builder (``StoreFiltersMixin._where``).
    """

    if TYPE_CHECKING:
        _con: Any

        @property
        def has_predictions(self) -> bool: ...

        def _merged_types(self) -> dict[str, str]: ...

        def all_columns(self) -> list[str]: ...

        def _where(self, spec: FilterSpec) -> tuple[str, list[object]]: ...

    @_memoized
    def dataset_traits(self) -> DatasetTraits:
        """The facts that decide the view mode, counted over EVERY scene.

        One ``GROUP BY scene_key`` pass gives each scene's objects, distinct
        timepoints and distinct tracks, plus whether any object has a parent
        (lineage) or a classifier confidence. When the table has ``Metadata_*``
        columns, a second pass counts their distinct values so a column holding one
        value (a single-plate ``Metadata_Plate``) is not offered as the first
        grouping. Scenes are keyed per project when a ``dataset_id`` column is
        present, since scene and track ids repeat across projects.
        """
        types = self._merged_types()
        columns = list(types)
        multi = _DATASET_COLUMN in types
        keys = [_DATASET_COLUMN, SCENE_KEY_COLUMN] if multi else [SCENE_KEY_COLUMN]
        key_sql = ", ".join(keys)
        rows = self._con.execute(
            f"SELECT {key_sql}, COUNT(*), COUNT(DISTINCT timepoint), COUNT(DISTINCT track_id), "
            "COALESCE(bool_or(parent_id >= 0), FALSE), COUNT(confidence) "
            f"FROM merged GROUP BY {key_sql}"
        ).fetchall()
        n_keys = len(keys)
        scenes = [
            SceneSummary(
                scene=SCENE_SEPARATOR.join(str(v) for v in row[:n_keys]),
                n_objects=int(row[n_keys]),
                n_timepoints=int(row[n_keys + 1]),
                n_tracks=int(row[n_keys + 2]),
            )
            for row in rows
        ]
        distinct = {SCENE_KEY_COLUMN: len({row[n_keys - 1] for row in rows if row[n_keys - 1] is not None})}
        distinct.update(self._distinct_counts([c for c in columns if _is_metadata_column(c)]))
        return build_dataset_traits(
            columns,
            scenes,
            column_types=types,
            distinct_counts=distinct,
            has_lineage=any(bool(row[n_keys + 3]) for row in rows),
            has_predictions=self.has_predictions,
            has_confidence=any(int(row[n_keys + 4]) > 0 for row in rows),
            n_datasets=len({row[0] for row in rows}) if multi else 1,
        )

    def _distinct_counts(self, columns: Sequence[str]) -> dict[str, int]:
        """Non-NULL distinct values of each column, at most ``_MAX_DISTINCT_PER_SELECT`` per SELECT."""
        out: dict[str, int] = {}
        for start in range(0, len(columns), _MAX_DISTINCT_PER_SELECT):
            chunk = list(columns[start : start + _MAX_DISTINCT_PER_SELECT])
            terms = ", ".join(f"COUNT(DISTINCT {_ident(c)})" for c in chunk)
            row = self._con.execute(f"SELECT {terms} FROM merged").fetchone()
            out.update(zip(chunk, (int(v) for v in row), strict=True))
        return out

    def run_filtered(self, spec: FilterSpec | None = None) -> FilteredRelation:
        """The rows ``spec`` selects, as the KPI engine's :class:`~bfs2.analytics.viewer_kpis.FilteredRelation`.

        The relation also carries the WHERE of the unfiltered scope (the spec's
        scene) and of the scope with every filter but the QC rules, so the KPI cards
        can say how many objects the filters and the QC rules each hide.

        Its connection is a cursor of its own: the KPI engine runs its queries after
        the viewer's store lock is released, and DuckDB refuses (or returns empty
        results to) a second thread on a busy connection. Closing the store closes
        the cursor too.
        """
        from .viewer_kpis import relation_for_spec

        return relation_for_spec(self._con.cursor(), spec if spec is not None else FilterSpec(), self._where)

    def group_summary(
        self,
        value_col: str | None,
        keys: Sequence[str] = (),
        statistic: str = "median",
        spec: FilterSpec | None = None,
        positive: Any = None,
        level: str = "well",
        *,
        site_col: str | None = None,
        well_cols: Sequence[str] = ("Metadata_Plate", "Metadata_Well"),
    ) -> pd.DataFrame:
        """Objects -> sites -> wells over every scene (:func:`bfs2.analytics.viewer_kpis.group_summary`).

        Every filter of ``spec`` applies except its scene(s): each scene is one site of
        a well, so a plate map or a dose-response fit always spans the plate.
        ``site_col`` defaults to the raw scene column (``scene_id``), which keeps two
        files' ``S0`` scenes apart where ``scene_key`` would merge them; pass
        ``site_col="scene_key"`` for site rows keyed like the scene picker. In a
        multi-project store sites and wells are also keyed by ``dataset_id``: scene,
        plate and well names repeat across projects. See the engine function for
        ``statistic``, ``positive``, ``level`` and the columns returned (``value``,
        ``sd``, ``n_objects``, ``n_sites``, ``n_positive``).
        """
        spec = replace(spec if spec is not None else FilterSpec(), scene=None, scenes=())
        columns = self.all_columns()
        site = site_col or _raw_scene_column(columns) or SCENE_KEY_COLUMN
        if _DATASET_COLUMN in columns and _DATASET_COLUMN not in well_cols:
            if well_cols:
                well_cols = (_DATASET_COLUMN, *well_cols)
            elif _DATASET_COLUMN not in keys:
                # No well columns means every site is its own row; as the last well column dataset_id would
                # become the well id and pool each project's sites into one row.
                keys = (_DATASET_COLUMN, *keys)
        return self._group_summary(value_col, tuple(keys), statistic, spec, positive, level, site, tuple(well_cols))

    @_memoized
    def _group_summary(
        self,
        value_col: str | None,
        keys: tuple[str, ...],
        statistic: str,
        spec: FilterSpec,
        positive: Any,
        level: str,
        site_col: str,
        well_cols: tuple[str, ...],
    ) -> pd.DataFrame:
        from .viewer_kpis import group_summary

        return group_summary(
            self.run_filtered(spec),
            value_col,
            keys,
            statistic,
            positive=positive,
            level=level,
            site_col=site_col,
            well_cols=well_cols,
        )

    def metadata_columns(self) -> list[str]:
        """Per-scene annotation columns: the raw scene column, then every ``Metadata_*`` column.

        Columns of any type are listed (a numeric ``Metadata_Site`` or dose is still
        an annotation, never a measurement), in schema order.
        """
        columns = self.all_columns()
        raw = _raw_scene_column(columns)
        return [*([raw] if raw else []), *(c for c in columns if _is_metadata_column(c))]

    @_memoized
    def scene_index(self) -> list[SceneIndexEntry]:
        """Every scene in natural order (``S0, S1, S2, ..., S10``, as :meth:`scenes`) with its object count.

        Each entry carries the raw scene names behind the key and, when the table
        has them, the scene's plate and well, which also label it.
        """
        from .track_data import _natural_key

        columns = self.all_columns()
        raw = _raw_scene_column(columns)
        plate = next((c for c in columns if c.lower() == _PLATE_COLUMN), None)
        well = well_column_from_schema(columns)
        terms = ["scene_key", "COUNT(*)"]
        if raw:
            terms.append(f"list(DISTINCT CAST({_ident(raw)} AS VARCHAR)) FILTER (WHERE {_ident(raw)} IS NOT NULL)")
        for col in (plate, well):
            if col:
                text = f"CAST({_ident(col)} AS VARCHAR)"
                terms += [f"MIN({text})", f"MAX({text})"]
        rows = self._con.execute(
            f"SELECT {', '.join(terms)} FROM merged WHERE scene_key IS NOT NULL AND scene_key <> '' GROUP BY scene_key"
        ).fetchall()
        entries = []
        for scene, n, *rest in rows:
            ids = rest.pop(0) if raw else None
            scene_plate = _single_value(rest.pop(0), rest.pop(0)) if plate else None
            scene_well = _single_value(rest.pop(0), rest.pop(0)) if well else None
            scene_ids = tuple(sorted(ids or (), key=_natural_key))
            entries.append(SceneIndexEntry(str(scene), int(n), str(scene), scene_ids, scene_plate, scene_well))
        several_plates = len({e.plate for e in entries if e.plate is not None}) > 1
        entries.sort(key=lambda e: _natural_key(e.scene))
        return [replace(e, label=_scene_label(e, with_plate=several_plates)) for e in entries]
