"""Data Viewer store queries that feed the embedding panel (feature matrix, sampling, key joins).

:class:`~bfs2.analytics.track_data.TrackDataStore` inherits :class:`StoreEmbeddingMixin`, so a
query method added here is a store method (and is locked by the viewer's store proxy like
the rest) without editing ``track_data.py``.

- :meth:`StoreEmbeddingMixin.embedding_frame` returns the rows an embedding is computed from:
  one row per object (de-duplicated, so a join that fans an object out can never weight it
  twice), per track (feature medians) or per site (scene medians), optionally sampled in SQL
  with a per-stratum quota (:func:`bfs2.analytics.embedding.stratified_quota`) and a seeded
  hash order.
- :meth:`StoreEmbeddingMixin.embedding_frame_for` adapts it to
  :class:`~bfs2.analytics.embedding_jobs.EmbeddingJobManager`'s ``frame_supplier``.
- :meth:`StoreEmbeddingMixin.object_rows_for_keys` joins an embedding's key columns back to the
  merged table: the colour column and whether each row passes the viewer's filter, in the
  keys' order.
- :meth:`StoreEmbeddingMixin.embedding_signature` is the input part of a map's cache key: the
  files its rows and features come from, so a classifier switch or a plate-map save keeps a
  computed map.

Every interpolated column name is validated; values are bound parameters.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .store_filters import FilterSpec, _merge_spec, _q

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["EMBEDDING_UNIT_KEYS", "StoreEmbeddingMixin", "is_prediction_column"]

#: Columns identifying one embedded row per unit (those present in the table are used).
EMBEDDING_UNIT_KEYS: dict[str, tuple[str, ...]] = {
    "object": ("dataset_id", "scene_key", "timepoint", "object_id"),
    "track": ("dataset_id", "scene_key", "track_id"),
    "site": ("dataset_id", "scene_key"),
}
# How a key column is compared in a join: integers as BIGINT, the timepoint as DOUBLE (a
# table may store it as a float), everything else as text.
_KEY_CASTS = {"object_id": "BIGINT", "track_id": "BIGINT", "timepoint": "DOUBLE"}
_DUCKDB_NUMERIC = (
    "TINYINT",
    "SMALLINT",
    "INTEGER",
    "BIGINT",
    "HUGEINT",
    "UTINYINT",
    "USMALLINT",
    "UINTEGER",
    "UBIGINT",
    "FLOAT",
    "DOUBLE",
    "REAL",
    "DECIMAL",
)
_QUOTA_RELATION = "__bfs_embedding_quota"
_KEYS_RELATION = "__bfs_embedding_keys"


def _aggregate(column: str, types: dict[str, str]) -> str:
    """Median of a numeric column, else its most common value, named like the column."""
    numeric = types.get(column, "").upper().startswith(_DUCKDB_NUMERIC)
    return f"{'median' if numeric else 'mode'}({_q(column)}) AS {_q(column)}"


def _unit(unit: str) -> str:
    if unit not in EMBEDDING_UNIT_KEYS:
        raise ValueError(f"Unknown embedding unit {unit!r}. Use one of {', '.join(EMBEDDING_UNIT_KEYS)}.")
    return unit


def is_prediction_column(column: str) -> bool:
    """True for a column the classifier prediction files add to ``merged``: ``predicted_class``,
    ``confidence`` and a compared run's ``class__<run>`` / ``conf__<run>``."""
    # track_data imports this module, so its constants are read at call time.
    from .track_data import PER_RUN_CLASS_PREFIX, PER_RUN_CONF_PREFIX

    return column in ("predicted_class", "confidence") or column.startswith((PER_RUN_CLASS_PREFIX, PER_RUN_CONF_PREFIX))


def _is_metadata_column(column: str) -> bool:
    return column.startswith("Metadata_")


def _config_reads(config: Any, predicate: Callable[[str], bool]) -> bool:
    """True when the rows ``config`` embeds may depend on a column ``predicate`` accepts: an
    "embed filtered objects only" map (its filter can name any column), or such a column as a
    stratum or the batch column. ``None`` (no config) reads everything."""
    if config is None or config.filtered_only:
        return True
    return any(predicate(str(c)) for c in (*config.stratify_by, config.batch_column) if c)


def _signature_files(signature: Sequence[tuple[str, int]], sources: Any, config: Any) -> list[Any]:
    """``signature``'s ``(path, mtime)`` entries less the prediction and metadata files ``config`` does not read.

    The prediction files add only :func:`is_prediction_column` columns and the metadata files
    only ``Metadata_*`` columns, without adding or removing a row, and neither kind is ever an
    embedding feature, so a map that reads neither does not depend on those files.

    With compared runs merged, the sorted files no longer say which run fills
    ``predicted_class`` (swapping the primary and a compared run lists the same files), so a
    ``config`` that reads predictions also gets ``["predictions", primary run, [[suffix, run], ...]]``.
    """
    unread: set[Path] = set()
    reads_predictions = _config_reads(config, is_prediction_column)
    if not reads_predictions:
        unread.update(Path(p) for p in sources.predictions_globs)
        unread.update(Path(g) for source in sources.extra_predictions for g in source.globs)
    if not _config_reads(config, _is_metadata_column):
        unread.update(Path(p) for p in sources.metadata_files)
    files: list[Any] = [(str(path), int(mtime)) for path, mtime in signature if Path(path) not in unread]
    if reads_predictions and sources.extra_predictions:
        compared = [[s.suffix, s.name] for s in sources.extra_predictions]
        files.append(["predictions", sources.predictions_name, compared])
    return files


def _built_metadata_signature(sources: Any) -> list[tuple[str, int]]:
    """The ``(path, mtime)`` entries of ``sources``' metadata files as ``discover_sources`` stamped them.

    ``discover_sources`` stamps them before the store is built, and the build reads them once: the
    rows keep the values read then, so those stamps name the rows. The files' current mtimes would
    name an on-disk edit the rows do not carry until the store is rebuilt.
    """
    metadata = {Path(p) for p in sources.metadata_files}
    return [(str(path), int(mtime)) for path, mtime in sources.mtime_signature if Path(path) in metadata]


def _frame_digest(frame: pd.DataFrame) -> str:
    """sha256 (hex) of ``frame``'s columns and values, the same for an equal frame built again."""
    import hashlib

    import pandas as pd

    digest = hashlib.sha256(repr(list(frame.columns)).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    return digest.hexdigest()


class StoreEmbeddingMixin:
    """Embedding queries over the store's ``merged`` table."""

    if TYPE_CHECKING:
        _con: Any
        sources: Any

        def _where(self, spec: FilterSpec) -> tuple[str, list[object]]: ...
        def _merged_types(self) -> dict[str, str]: ...
        def numeric_feature_columns(self) -> list[str]: ...

    # ------------------------------------------------------------------ helpers
    def _embedding_types(self) -> dict[str, str]:
        return self._merged_types()

    def embedding_unit_keys(self, unit: str = "object") -> list[str]:
        """The key columns of ``unit`` that the merged table carries (``scene_key`` always)."""
        types = self._embedding_types()
        return [c for c in EMBEDDING_UNIT_KEYS[_unit(unit)] if c in types]

    def embedding_signature(self, config: Any = None) -> list[Any]:
        """The input part of an embedding's cache key: the ``(path, mtime)`` of each file its rows
        and features come from.

        A map's coordinates depend on the feature values and on which rows it embeds, so the
        classifier prediction files and the per-scene metadata files (plate map, overrides,
        batch metadata, file lists) are left out unless ``config`` reads their columns (see
        :func:`_signature_files`): switching the classifier or saving a plate map keeps the
        computed map, which the panel recolours from the rebuilt store. ``config`` is an
        ``EmbeddingConfig`` or anything :func:`~bfs2.analytics.embedding.as_config` accepts;
        ``None`` keeps every file. A comparison store lists each project as
        ``[dataset_id, files]``, so two comparisons that share their first project never share
        a map, and adds a digest of the metadata frame it joins on top when ``config`` reads it.
        """
        from .embedding import as_config

        cfg = as_config(config) if config is not None else None
        # A multi_store.MultiProjectDataStore carries one ResolvedProject per project; its
        # ``sources`` describe the first project only.
        projects = getattr(self, "projects", None)
        if not projects:
            return _signature_files(self.sources.mtime_signature, self.sources, cfg)
        # A project's own signature lists no metadata file, although its rows carry them inline,
        # as the build read them: the stamps are the build's, not the files' current mtimes.
        signature: list[Any] = []
        for p in projects:
            files = [*p.signature, *_built_metadata_signature(p.sources)]
            signature.append([str(p.entry.dataset_id), _signature_files(files, p.sources, cfg)])
        frame = getattr(self, "metadata_frame", None)
        if frame is not None:
            # set_metadata joins any column name, not only Metadata_* ones.
            joined = {str(c) for c in frame.columns} - {"dataset_id", "scene_id", "scene_key"}
            if _config_reads(cfg, lambda c: _is_metadata_column(c) or c in joined):
                signature.append(["metadata_frame", _frame_digest(frame)])
        return signature

    def _checked_columns(self, columns: Sequence[str]) -> list[str]:
        wanted = list(dict.fromkeys(str(c) for c in columns))
        types = self._embedding_types()
        missing = [c for c in wanted if c not in types]
        if missing:
            raise ValueError(
                f"Column(s) {missing[:10]} are not in the merged table ({len(types)} columns). "
                f"Pick features the viewer lists for this project."
            )
        return wanted

    def _unit_relation(
        self, unit: str, columns: Sequence[str], spec: FilterSpec
    ) -> tuple[str, list[object], list[str]]:
        """SQL for one row per ``unit`` with its key columns and ``columns``; (sql, params, keys)."""
        keys = self.embedding_unit_keys(unit)
        values = [c for c in columns if c not in keys]
        where, params = self._where(spec)
        if unit == "object":
            select = ", ".join(_q(c) for c in [*keys, *values])
            sql = f"SELECT {select} FROM merged"
            if where:
                sql += f" WHERE {where}"
            # One row per object, whatever a join fanned out: the tracked row first. The window
            # partitions over real columns only (never a SELECT alias; see the DuckDB 2.0 note in
            # CLAUDE.md).
            if "object_id" in keys:
                order = "track_id NULLS LAST" if "track_id" in self._embedding_types() else "object_id"
                sql += (
                    f" QUALIFY ROW_NUMBER() OVER (PARTITION BY {', '.join(_q(c) for c in keys)} ORDER BY {order}) = 1"
                )
            return sql, list(params), keys
        tracked = "track_id IS NOT NULL" if unit == "track" else ""
        clauses = [c for c in (tracked, where) if c]
        types = self._embedding_types()
        aggregates = [_aggregate(c, types) for c in values]
        # A track's first timepoint, so napari can open it there.
        if unit == "track" and "timepoint" in types and "timepoint" not in values:
            aggregates.insert(0, "MIN(timepoint) AS timepoint")
        group = ", ".join(_q(c) for c in keys)
        sql = f"SELECT {', '.join([group, *aggregates])} FROM merged"
        if clauses:
            sql += " WHERE " + " AND ".join(f"({c})" for c in clauses)
        sql += f" GROUP BY {group}"
        return sql, list(params), keys

    # ------------------------------------------------------------------ frames
    def embedding_frame(
        self,
        columns: Sequence[str] | None = None,
        *,
        unit: str = "object",
        scene: str | None = None,
        spec: FilterSpec | None = None,
        cap: int | None = None,
        strata: Sequence[str] = ("scene_key",),
        seed: int = 0,
        floor: int | None = None,
        extra_columns: Sequence[str] = (),
    ) -> tuple[pd.DataFrame, int]:
        """The rows an embedding is computed from, and how many were available before sampling.

        ``unit`` is ``object`` (one row per ``(dataset_id, scene_key, timepoint, object_id)``; the
        tracked row wins when a join repeated an object), ``track`` (feature medians per
        ``(scene_key, track_id)`` over tracked rows, plus the track's first ``timepoint``) or
        ``site`` (medians per ``scene_key``). An object row also carries its ``track_id``.
        Non-numeric ``extra_columns`` (a batch column) take their most common value per track
        or site.

        ``columns`` defaults to :meth:`numeric_feature_columns`. ``scene`` and ``spec`` narrow the
        rows (the scene overrides ``spec.scene``). With ``cap``, at most ``cap`` rows come back:
        each ``strata`` group keeps the quota :func:`~bfs2.analytics.embedding.stratified_quota`
        gives it (``floor`` rows at least, when it has them), chosen by a hash of the row keys and
        ``seed``, so the same seed gives the same sample. Rows come back ordered by their keys.

        Raises ``ValueError`` for an unknown or unsafe column, and for ``unit="track"`` on a
        table with no tracked rows.
        """
        from .embedding import STRATUM_FLOOR, stratified_quota

        unit = _unit(unit)
        feature_cols = list(columns) if columns is not None else self.numeric_feature_columns()
        keys = self.embedding_unit_keys(unit)
        types = self._embedding_types()
        strata_cols = [c for c in dict.fromkeys(strata) if c in types]
        if unit != "object":
            strata_cols = [c for c in strata_cols if c in keys]
        # An object's track rides along (never a feature), so a selection on the map knows it.
        passengers = ["track_id"] if unit == "object" and "track_id" in types else []
        wanted = self._checked_columns([*keys, *passengers, *strata_cols, *extra_columns, *feature_cols])
        merged_spec = _merge_spec(spec, scene=scene)
        relation, params, keys = self._unit_relation(unit, wanted, merged_spec)

        if unit == "track":
            row = self._con.execute("SELECT 1 FROM merged WHERE track_id IS NOT NULL LIMIT 1").fetchone()
            if row is None:
                raise ValueError(
                    "This project has no tracked objects (no tracking run was found), so there are no tracks to "
                    "embed. Use the object unit instead."
                )

        order = ", ".join(_q(c) for c in keys)
        count = self._con.execute(f"SELECT COUNT(*) FROM ({relation})", params).fetchone()
        n_total = int(count[0]) if count else 0
        if cap is None or n_total <= int(cap):
            frame = self._con.execute(f"SELECT * FROM ({relation}) ORDER BY {order}", params).fetch_df()
            return frame, n_total

        cap = max(int(cap), 0)
        hashed = f"hash({order}, ?::BIGINT), {order}"
        if not strata_cols:
            sql = f"SELECT * FROM ({relation}) ORDER BY {hashed} LIMIT ?"
            frame = self._con.execute(sql, [*params, int(seed), cap]).fetch_df()
            return frame.sort_values(keys, kind="stable").reset_index(drop=True), n_total

        import pandas as pd

        group = ", ".join(_q(c) for c in strata_cols)
        # Ordered: stratified_quota breaks a tie in its remainders by the order it is handed the
        # strata, and a GROUP BY returns them in the table's row order.
        counts = self._con.execute(
            f"SELECT {group}, COUNT(*) AS __n FROM ({relation}) GROUP BY {group} ORDER BY {group}", params
        )
        count_frame = counts.fetch_df()
        stratum_keys = list(count_frame[strata_cols].itertuples(index=False, name=None))
        quota = stratified_quota(
            dict(zip(stratum_keys, count_frame["__n"].astype(int).tolist(), strict=True)),
            cap,
            STRATUM_FLOOR if floor is None else int(floor),
        )
        quota_frame = count_frame[strata_cols].copy()
        quota_frame["__quota"] = [int(quota[k]) for k in stratum_keys]
        quota_frame = quota_frame.astype(dict.fromkeys(strata_cols, object))
        quota_frame = quota_frame.where(pd.notna(quota_frame), None)
        match = " AND ".join(f"r.{_q(c)} IS NOT DISTINCT FROM q.{_q(c)}" for c in strata_cols)
        sql = (
            f"SELECT r.* EXCLUDE (__rk) FROM ("
            f"SELECT *, ROW_NUMBER() OVER (PARTITION BY {group} ORDER BY {hashed}) AS __rk FROM ({relation})"
            f") r JOIN {_QUOTA_RELATION} q ON {match} WHERE r.__rk <= q.__quota ORDER BY {order}"
        )
        cursor = self._con.cursor()
        try:
            cursor.register(_QUOTA_RELATION, quota_frame)
            frame = cursor.execute(sql, [int(seed), *params]).fetch_df()
        finally:
            cursor.close()
        return frame, n_total

    def embedding_frame_for(self, config: Any, columns: Sequence[str] | None = None) -> tuple[pd.DataFrame, int]:
        """:meth:`embedding_frame` for an ``EmbeddingConfig`` / ``EmbeddingRequest`` (the job manager's
        ``frame_supplier``).

        Pulls only the candidates (``columns``, default :meth:`numeric_feature_columns`) that
        :func:`~bfs2.analytics.embedding.select_embedding_columns` keeps for ``config``, plus the
        key, strata and batch columns, capped at the method's object cap. The filters narrow
        the rows only when ``config.filtered_only`` is set.
        """
        from .embedding import as_config, object_cap, select_embedding_columns

        cfg = as_config(config)
        candidates = list(columns) if columns is not None else self.numeric_feature_columns()
        types = self._embedding_types()
        kept, _ = select_embedding_columns([c for c in candidates if c in types], cfg)
        return self.embedding_frame(
            kept,
            unit=cfg.unit,
            scene=cfg.scene,
            spec=cfg.filter_spec if cfg.filtered_only else None,
            cap=object_cap(cfg),
            strata=cfg.stratify_by,
            seed=cfg.seed,
            extra_columns=[cfg.batch_column] if cfg.batch_column else [],
        )

    # ---------------------------------------------------------------- key join
    def object_rows_for_keys(
        self,
        keys: pd.DataFrame,
        columns: Sequence[str],
        spec: FilterSpec | None = None,
        *,
        unit: str = "object",
    ) -> pd.DataFrame:
        """``columns`` for each row of ``keys`` (an embedding's key columns), in the keys' order.

        Adds ``__in_filter``: True when the object passes ``spec`` (for a track or site, when any
        of its objects does; every row passes when ``spec`` is None or empty). A key the table
        no longer holds comes back with NULLs and ``__in_filter`` False. For a track or site the
        columns are aggregated like :meth:`embedding_frame` does (median, or the most common
        value). Objects are de-duplicated first, so a fanned-out join cannot double a row.
        """
        import numpy as np
        import pandas as pd

        unit = _unit(unit)
        wanted = self._checked_columns(columns) if columns else []
        join_keys = [c for c in self.embedding_unit_keys(unit) if c in keys.columns]
        if not join_keys:
            raise ValueError(
                f"The keys carry none of the {unit} key columns {list(EMBEDDING_UNIT_KEYS[unit])}; pass the "
                f"embedding's coordinates frame (it keeps them)."
            )
        where, where_params = self._where(spec or FilterSpec())
        in_filter = f"CASE WHEN {where} THEN TRUE ELSE FALSE END" if where else "TRUE"

        key_frame = pd.DataFrame({"__pos": np.arange(len(keys), dtype=np.int64)})
        for c in join_keys:
            values = keys[c]
            if _KEY_CASTS.get(c) == "BIGINT":
                key_frame[f"__k_{c}"] = pd.to_numeric(values, errors="coerce").astype("Int64").to_numpy()
            elif _KEY_CASTS.get(c) == "DOUBLE":
                key_frame[f"__k_{c}"] = pd.to_numeric(values, errors="coerce").astype("float64").to_numpy()
            else:
                key_frame[f"__k_{c}"] = [None if pd.isna(v) else str(v) for v in values.tolist()]

        def cast(c: str) -> str:
            kind = _KEY_CASTS.get(c, "VARCHAR")
            return f"TRY_CAST({_q(c)} AS {kind}) AS {_q('__k_' + c)}"

        keyed = [cast(c) for c in join_keys]
        if unit == "object":
            values_sql = [_q(c) for c in wanted]
            dedup = self.embedding_unit_keys("object")
            inner = f"SELECT {', '.join([*keyed, *values_sql, f'{in_filter} AS __in_filter'])} FROM merged"
            if "object_id" in dedup:
                order = "track_id NULLS LAST" if "track_id" in self._embedding_types() else "object_id"
                inner += (
                    f" QUALIFY ROW_NUMBER() OVER (PARTITION BY {', '.join(_q(c) for c in dedup)} ORDER BY {order}) = 1"
                )
        else:
            group_cols = self.embedding_unit_keys(unit)
            types = self._embedding_types()
            aggregates = [_aggregate(c, types) for c in wanted]
            # Grouped by the raw key columns; the cast key is any one of the group's (all equal).
            keyed = [
                f"any_value(TRY_CAST({_q(c)} AS {_KEY_CASTS.get(c, 'VARCHAR')})) AS {_q('__k_' + c)}" for c in join_keys
            ]
            tracked = " WHERE track_id IS NOT NULL" if unit == "track" else ""
            inner = (
                f"SELECT {', '.join([*keyed, *aggregates, f'bool_or({in_filter}) AS __in_filter'])} FROM merged"
                f"{tracked} GROUP BY {', '.join(_q(c) for c in group_cols)}"
            )
        match = " AND ".join(f"k.{_q('__k_' + c)} = m.{_q('__k_' + c)}" for c in join_keys)
        out_cols = [f"m.{_q(c)}" for c in wanted]
        sql = (
            f"WITH m AS ({inner}) "
            f"SELECT {', '.join(['k.__pos', *out_cols, 'COALESCE(m.__in_filter, FALSE) AS __in_filter'])} "
            f"FROM {_KEYS_RELATION} k LEFT JOIN m ON {match} ORDER BY k.__pos"
        )
        cursor = self._con.cursor()
        try:
            cursor.register(_KEYS_RELATION, key_frame)
            frame = cursor.execute(sql, list(where_params)).fetch_df()
        finally:
            cursor.close()
        if len(frame) != len(keys):
            raise ValueError(
                f"The merged table holds {len(frame) - len(keys)} extra row(s) for these keys; the {unit} keys "
                f"{join_keys} do not identify one row each."
            )
        frame = frame.drop(columns="__pos")
        frame["__in_filter"] = frame["__in_filter"].astype(bool)
        return frame.reset_index(drop=True)
