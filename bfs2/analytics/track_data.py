"""
Track data merge layer for the interactive Data Viewer.

Merges the three per-object result artifacts a BFS2 project produces into a
single queryable table using DuckDB:

- **features** (``features/features.parquet`` or ``features.csv``): per-object,
  per-timepoint morphology/intensity/texture measurements.
- **tracking LUT** (``tracked/<scene>/object_id_to_track_id.csv``): maps
  ``(scene_id, timepoint, object_id) -> track_id`` (plus ``parent_id``).
- **classification predictions** (``*predictions*.csv``): per-object
  ``predicted_class`` (+ ``confidence``).

The merge is a LEFT JOIN of features against the LUT and predictions. The
join key is ``(scene_id, object_id, timepoint)``. ``timepoint`` MUST be part
of the key: ``object_id`` is the per-frame segmented label id and repeats at
every timepoint, so ``(scene_id, object_id)`` alone fans out across frames.

Scene names differ by source (OME-Zarr positions are ``Position_S<N>`` while
tables often use ``S<N>``), so scene columns are normalized with a shared
``S<number>`` extraction before joining.

This layer is source-agnostic (TIF vs OME-Zarr): the result tables are written
at the project level for both, so only the scene-name mapping differs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .query import _validate_column_names

__all__ = [
    "DataSources",
    "TrackDataStore",
    "discover_sources",
    "norm_scene_value",
    "scene_to_napari_position",
]

# Column names that come from the join, not the feature table itself.
_RESERVED_FEATURE_COLS = {"track_id", "predicted_class", "parent_id", "confidence"}

# DuckDB type prefixes considered numeric for feature/axis classification.
_NUMERIC_TYPE_PREFIXES = (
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

_SCENE_RE = re.compile(r"S\d+")
_MAX_CATEGORY_CARDINALITY = 50


def norm_scene_value(value: str | None) -> str:
    """Normalize a scene/position name to its ``S<number>`` token.

    ``Position_S0`` -> ``S0``; ``S3`` -> ``S3``. Falls back to the raw value
    when no ``S<number>`` token is present (so non-standard scene names still
    join to themselves rather than collapsing to a shared empty key).
    """
    if value is None:
        return ""
    match = _SCENE_RE.search(str(value))
    return match.group(0) if match else str(value)


def scene_to_napari_position(scene_key: str, source_type: str) -> str:
    """Map a normalized scene key back to what the napari loaders expect.

    Zarr loaders enumerate positions as ``Position_S<N>``; the TIF loaders use
    the bare scene token. ``scene_key`` is a normalized value such as ``S0``.
    """
    token = norm_scene_value(scene_key)
    if source_type == "zarr":
        return token if token.startswith("Position_") else f"Position_{token}"
    return token


def _norm_scene_sql(col: str) -> str:
    """SQL expression normalizing a scene column to its ``S<number>`` token.

    Mirrors :func:`norm_scene_value`: use the ``S<number>`` token when present,
    otherwise the raw column value (so unusual scene names join to themselves).
    """
    return f"COALESCE(NULLIF(regexp_extract({col}, 'S[0-9]+'), ''), CAST({col} AS VARCHAR))"


def _is_numeric_type(duckdb_type: str) -> bool:
    upper = duckdb_type.upper()
    return any(upper.startswith(prefix) for prefix in _NUMERIC_TYPE_PREFIXES)


def _glob_signature(paths: list[Path]) -> tuple[tuple[str, int], ...]:
    """Return a sorted (path, mtime_ns) signature for change detection."""
    sig: list[tuple[str, int]] = []
    for p in sorted(paths):
        try:
            sig.append((str(p), p.stat().st_mtime_ns))
        except OSError:
            sig.append((str(p), 0))
    return tuple(sig)


@dataclass(frozen=True)
class DataSources:
    """Resolved file locations for the three result artifacts.

    ``features_glob`` is a concrete DuckDB-readable path/glob. ``lut_globs`` and
    ``predictions_globs`` are lists of concrete file paths (may be empty when an
    artifact is absent — the merge LEFT JOINs, so missing artifacts yield NULLs).
    """

    features_glob: str
    features_is_parquet: bool
    lut_globs: list[str] = field(default_factory=list)
    predictions_globs: list[str] = field(default_factory=list)
    mtime_signature: tuple[tuple[str, int], ...] = ()
    project_root: str = ""

    @property
    def has_features(self) -> bool:
        return bool(self.features_glob)


def _resolve_features(project_root: Path) -> tuple[str, bool, list[Path]]:
    """Locate the features table; prefer parquet, fall back to CSV."""
    parquet = project_root / "features" / "features.parquet"
    if parquet.exists():
        if parquet.is_dir():
            files = sorted(parquet.glob("*.parquet"))
            return f"{parquet.as_posix()}/*.parquet", True, files
        return parquet.as_posix(), True, [parquet]
    csv = project_root / "features" / "features.csv"
    if csv.exists():
        return csv.as_posix(), False, [csv]
    return "", True, []


def _resolve_predictions(project_root: Path) -> list[Path]:
    """Pick a single deterministic predictions source.

    Finds the newest ``*predictions*.csv`` and unions only the prediction CSVs
    in *its directory* (one model's outputs), avoiding double-counting across
    models or aggregate-vs-per-scene files.
    """
    skip = {".git", "__pycache__", ".mypy_cache", ".ruff_cache", "node_modules", ".tox", ".venv", "venv"}
    candidates = [p for p in project_root.rglob("*predictions*.csv") if not any(part in skip for part in p.parts)]
    if not candidates:
        return []
    newest = max(candidates, key=lambda p: p.stat().st_mtime)
    return sorted(p for p in candidates if p.parent == newest.parent)


def discover_sources(project_root: str | Path) -> DataSources:
    """Discover the features/tracking/classification artifacts under a project.

    Works identically for TIF and OME-Zarr projects: postprocessing does not
    copy the result tables into ``ZarrOut/``, so they are always discovered at
    the project level.
    """
    root = Path(project_root)
    features_glob, is_parquet, feature_files = _resolve_features(root)
    lut_files = sorted((root / "tracked").glob("*/object_id_to_track_id.csv")) if (root / "tracked").exists() else []
    pred_files = _resolve_predictions(root)

    sig = _glob_signature([*feature_files, *lut_files, *pred_files])
    return DataSources(
        features_glob=features_glob,
        features_is_parquet=is_parquet,
        lut_globs=[p.as_posix() for p in lut_files],
        predictions_globs=[p.as_posix() for p in pred_files],
        mtime_signature=sig,
        project_root=root.as_posix(),
    )


def _read_expr(glob: str, is_parquet: bool) -> str:
    """DuckDB scan expression for a single glob (parquet or csv)."""
    safe = glob.replace("'", "''")
    if is_parquet:
        return f"read_parquet('{safe}', union_by_name=true)"
    return f"read_csv_auto('{safe}', union_by_name=true)"


def _read_csv_list(globs: list[str]) -> str:
    """DuckDB scan expression for a list of CSV files (union by name)."""
    safe = ", ".join("'" + g.replace("'", "''") + "'" for g in globs)
    return f"read_csv_auto([{safe}], union_by_name=true)"


class TrackDataStore:
    """DuckDB-backed merged view of features + tracking + classification.

    A single ``merged`` VIEW is created on construction; query methods select
    filtered slices (never the full table). Holds one connection for the
    lifetime of the store (the Dash subprocess keeps it as a module global).
    """

    def __init__(self, sources: DataSources) -> None:
        try:
            import duckdb
        except ImportError as exc:  # pragma: no cover - import guard
            raise ImportError("DuckDB required for the Data Viewer. Install with: pip install duckdb") from exc
        if not sources.has_features:
            raise FileNotFoundError(
                "No features table found. Run feature extraction first "
                "(expected features/features.parquet or features/features.csv)."
            )
        self.sources = sources
        self._con = duckdb.connect()
        self._scene_col = ""
        self._feature_cols: list[str] = []
        self._build_view()

    # ------------------------------------------------------------------ build
    def _features_columns(self) -> dict[str, str]:
        rows = self._con.execute(
            f"DESCRIBE SELECT * FROM {_read_expr(self.sources.features_glob, self.sources.features_is_parquet)}"
        ).fetchall()
        return {r[0]: r[1] for r in rows}

    def _expr_columns(self, expr: str) -> list[str]:
        """Column names of an arbitrary DuckDB scan expression."""
        return [r[0] for r in self._con.execute(f"DESCRIBE SELECT * FROM {expr}").fetchall()]

    def _build_view(self) -> None:
        cols = self._features_columns()
        # Scene column may be named scene_id, scene, or position depending on stage.
        self._scene_col = next((c for c in ("scene_id", "scene", "position") if c in cols), "")
        self._feature_cols = [c for c in cols if c not in _RESERVED_FEATURE_COLS]

        features_expr = _read_expr(self.sources.features_glob, self.sources.features_is_parquet)
        select_cols = ", ".join(f'f."{c}"' for c in self._feature_cols)
        f_scene_ref = f'f."{self._scene_col}"' if self._scene_col else ""
        scene_select = f"{_norm_scene_sql(f_scene_ref)} AS scene_key" if self._scene_col else "'' AS scene_key"

        join_clauses = ""
        track_select = "CAST(NULL AS BIGINT) AS track_id, CAST(NULL AS BIGINT) AS parent_id"
        class_select = "CAST(NULL AS VARCHAR) AS predicted_class, CAST(NULL AS DOUBLE) AS confidence"

        if self.sources.lut_globs:
            lut_expr = _read_csv_list(self.sources.lut_globs)
            scene_join = (
                f"AND {_norm_scene_sql(f_scene_ref)} = {_norm_scene_sql('l.scene_id')}" if self._scene_col else ""
            )
            join_clauses += (
                f" LEFT JOIN {lut_expr} l "
                f"ON TRY_CAST(f.object_id AS BIGINT) = TRY_CAST(l.object_id AS BIGINT) "
                f"AND f.timepoint = l.timepoint {scene_join}"
            )
            track_select = "TRY_CAST(l.track_id AS BIGINT) AS track_id, TRY_CAST(l.parent_id AS BIGINT) AS parent_id"

        if self.sources.predictions_globs:
            pred_expr = _read_csv_list(self.sources.predictions_globs)
            # Predictions are keyed by (object_id, timepoint), but those repeat
            # across scenes. Add a normalized scene-key match when BOTH sides
            # carry a scene column, otherwise identical (object_id, timepoint)
            # pairs from different scenes contaminate each other's class labels.
            pred_cols = self._expr_columns(pred_expr)
            pred_scene_col = next((c for c in ("scene_id", "scene", "position") if c in pred_cols), "")
            pred_scene_join = ""
            if self._scene_col and pred_scene_col:
                p_scene_ref = f'p."{pred_scene_col}"'
                pred_scene_join = f"AND {_norm_scene_sql(f_scene_ref)} = {_norm_scene_sql(p_scene_ref)}"
            join_clauses += (
                f" LEFT JOIN {pred_expr} p "
                f"ON TRY_CAST(f.object_id AS BIGINT) = TRY_CAST(p.object_id AS BIGINT) "
                f"AND TRY_CAST(f.timepoint AS BIGINT) = TRY_CAST(p.timepoint AS BIGINT) {pred_scene_join}"
            )
            class_select = "p.predicted_class AS predicted_class, TRY_CAST(p.confidence AS DOUBLE) AS confidence"

        self._con.execute(
            f"CREATE OR REPLACE VIEW merged AS "
            f"SELECT {select_cols}, {scene_select}, {track_select}, {class_select} "
            f"FROM {features_expr} f{join_clauses}"
        )

    # ---------------------------------------------------------------- schema
    def _merged_types(self) -> dict[str, str]:
        return {r[0]: r[1] for r in self._con.execute("DESCRIBE merged").fetchall()}

    def all_columns(self) -> list[str]:
        """All columns available for free X/Y axis selection."""
        return list(self._merged_types().keys())

    def numeric_feature_columns(self) -> list[str]:
        """Numeric feature columns (excludes id/scene metadata)."""
        skip = {"object_id", "timepoint", "track_id", "parent_id", "scene_key", "label_id"}
        return [c for c, t in self._merged_types().items() if c not in skip and _is_numeric_type(t)]

    def categorical_columns(self) -> list[str]:
        """Low-cardinality string columns usable for color/group, plus predicted_class."""
        out: list[str] = []
        for col, dtype in self._merged_types().items():
            if dtype.upper().startswith("VARCHAR"):
                n = self._con.execute(f'SELECT COUNT(DISTINCT "{col}") FROM merged').fetchone()
                if n and n[0] <= _MAX_CATEGORY_CARDINALITY:
                    out.append(col)
        return out

    def scenes(self) -> list[str]:
        rows = self._con.execute("SELECT DISTINCT scene_key FROM merged ORDER BY scene_key").fetchall()
        return [r[0] for r in rows if r[0]]

    def track_ids(self, scene: str | None = None) -> list[int]:
        sql = "SELECT DISTINCT track_id FROM merged WHERE track_id IS NOT NULL"
        params: list[object] = []
        if scene:
            sql += " AND scene_key = ?"
            params.append(norm_scene_value(scene))
        sql += " ORDER BY track_id"
        return [int(r[0]) for r in self._con.execute(sql, params).fetchall()]

    def category_values(self, column: str) -> list[str]:
        """Distinct values of a categorical column (stable color mapping source)."""
        _validate_column_names([column])
        rows = self._con.execute(
            f'SELECT DISTINCT "{column}" FROM merged WHERE "{column}" IS NOT NULL ORDER BY "{column}"'
        ).fetchall()
        return [str(r[0]) for r in rows]

    # ---------------------------------------------------------------- queries
    def get_track_timeseries(self, track_ids: list[int], columns: list[str], scene: str | None = None):
        """Return selected columns for the given tracks (always track-filtered).

        Always pulls ``track_id``/``timepoint`` plus the requested columns; never
        scans the full table.
        """
        if not track_ids:
            import pandas as pd

            return pd.DataFrame(columns=["track_id", "timepoint", *columns])
        wanted = ["track_id", "timepoint", *[c for c in columns if c not in ("track_id", "timepoint")]]
        _validate_column_names(wanted)
        select = ", ".join(f'"{c}"' for c in wanted)
        placeholders = ", ".join("?" for _ in track_ids)
        sql = f"SELECT {select} FROM merged WHERE track_id IN ({placeholders})"
        params: list[object] = [int(t) for t in track_ids]
        if scene:
            sql += " AND scene_key = ?"
            params.append(norm_scene_value(scene))
        sql += " ORDER BY track_id, timepoint"
        return self._con.execute(sql, params).fetch_df()

    def get_feature_distribution(self, feature: str, scene: str | None = None, track_ids: list[int] | None = None):
        """Return one feature column (+ predicted_class for grouping) for histogram/box/violin."""
        _validate_column_names([feature])
        sql = f'SELECT "{feature}", predicted_class, track_id FROM merged WHERE "{feature}" IS NOT NULL'
        params: list[object] = []
        if scene:
            sql += " AND scene_key = ?"
            params.append(norm_scene_value(scene))
        if track_ids:
            placeholders = ", ".join("?" for _ in track_ids)
            sql += f" AND track_id IN ({placeholders})"
            params.extend(int(t) for t in track_ids)
        return self._con.execute(sql, params).fetch_df()

    def get_class_proportions(self, class_col: str = "predicted_class", x: str = "timepoint", scene: str | None = None):
        """Return per-X class fractions for the stacked-area plot.

        Columns: ``x``, ``class_col``, ``count``, ``fraction`` (fraction sums to
        ~1.0 within each X value).
        """
        _validate_column_names([class_col, x])
        sql = (
            f'SELECT "{x}" AS x, "{class_col}" AS category, COUNT(*) AS count, '
            f'COUNT(*) * 1.0 / SUM(COUNT(*)) OVER (PARTITION BY "{x}") AS fraction '
            f'FROM merged WHERE "{class_col}" IS NOT NULL'
        )
        params: list[object] = []
        if scene:
            sql += " AND scene_key = ?"
            params.append(norm_scene_value(scene))
        sql += f' GROUP BY "{x}", "{class_col}" ORDER BY "{x}", "{class_col}"'
        return self._con.execute(sql, params).fetch_df()

    def get_track_centroids(self, track_id: int, scene: str | None = None):
        """Return centroid columns over time for one track (for the track movie)."""
        centroid_cols = [c for c in self.all_columns() if "centroid" in c.lower()]
        wanted = ["timepoint", "object_id", *centroid_cols]
        _validate_column_names(wanted)
        select = ", ".join(f'"{c}"' for c in wanted)
        sql = f"SELECT {select} FROM merged WHERE track_id = ?"
        params: list[object] = [int(track_id)]
        if scene:
            sql += " AND scene_key = ?"
            params.append(norm_scene_value(scene))
        sql += " ORDER BY timepoint"
        return self._con.execute(sql, params).fetch_df()

    def is_stale(self) -> bool:
        """True if on-disk artifacts changed since this store was built."""
        return discover_sources_signature(self.sources) != self.sources.mtime_signature

    def close(self) -> None:
        self._con.close()


def discover_sources_signature(sources: DataSources) -> tuple[tuple[str, int], ...]:
    """Recompute the mtime signature for an existing DataSources' files.

    When the originating project root is known, re-run discovery so that files
    added *after* construction (e.g. a new ``tracked/<scene>/`` LUT or a fresh
    predictions CSV) are detected, not just mtime changes to known files.
    """
    if sources.project_root:
        return discover_sources(sources.project_root).mtime_signature
    paths = [
        *(Path(p) for p in sources.lut_globs),
        *(Path(p) for p in sources.predictions_globs),
    ]
    feat = sources.features_glob
    if feat and "*" not in feat:
        paths.append(Path(feat))
    elif feat:
        paths.extend(Path(feat).parent.glob("*.parquet"))
    return _glob_signature(paths)
