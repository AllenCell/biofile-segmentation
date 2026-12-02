"""
Track data merge layer for the interactive Data Viewer.

Merges the per-object result artifacts a BFS2 project produces into a
single queryable table using DuckDB:

- **features** (``features/features.parquet`` or ``features.csv``): per-object,
  per-timepoint morphology/intensity/texture measurements.
- **tracking LUT** (``tracked/<scene>/object_id_to_track_id.csv``): maps
  ``(scene_id, timepoint, object_id) -> track_id`` (plus ``parent_id``).
- **tracking statistics** (``tracked/<run>/<scene>/tracking_statistics.csv``):
  per-(track, timepoint) tracking features (``displacement``,
  ``integrated_distance``, ``distance_traveled``, ``linearity``, ``lifetime``,
  ``final_age``, ``trajectory_x/y/z``, ``area``, ``volume_ratio_to_median``,
  ``parent_object_number``). Joined like the LUT/predictions, but its feature
  columns are exposed with a ``trk_`` prefix (see below).
- **classification predictions** (``*predictions*.csv``): per-object
  ``predicted_class`` (+ ``confidence``).

The merge is a LEFT JOIN of features against the LUT, tracking stats, and
predictions. The join key is ``(scene_id, object_id, timepoint)``.
``timepoint`` MUST be part of the key: ``object_id`` is the per-frame
segmented label id and repeats at every timepoint, so ``(scene_id,
object_id)`` alone fans out across frames.

Tracking-stat columns are prefixed ``trk_`` (e.g. ``trk_displacement``,
``trk_area``) when merged. The prefix avoids collisions with the feature
table's own ``area``/``centroid_*`` columns and the LUT-derived
``track_id``/``parent_id``, and keeps the tracking features individually
selectable in the X/Y/color/filter dropdowns alongside ``gpu_*``/``cp_*``.

Scene names differ by source (OME-Zarr positions are ``Position_S<N>`` while
tables often use ``S<N>``), so scene columns are normalized with a shared
``S<number>`` extraction before joining.

This layer is source-agnostic (TIF vs OME-Zarr): the result tables are written
at the project level for both, so only the scene-name mapping differs.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from bfs2.segmentation.structure_segmentation import is_structure_tracked_path
from bfs2.utils.folder_naming import prefer_main_features_tables

from .query import _validate_column_names

# PERF: cap on the per-store query result cache (cleared wholesale when full). The
# Data Viewer re-fires every panel's figure callback on a panel add / filter change,
# and they re-query the SAME scene/filter data — caching the result makes the 2nd..Nth
# call instant. The cache lives on the store INSTANCE, and a classifier change builds
# a FRESH store, so it never serves stale data across a re-merge.
_QUERY_CACHE_MAX = 512


def _freeze(obj):
    """Recursively turn an argument into a hashable key (list/dict/set → tuple)."""
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze(x) for x in obj)
    if isinstance(obj, dict):
        return tuple(sorted((k, _freeze(v)) for k, v in obj.items()))
    if isinstance(obj, set):
        return tuple(sorted(_freeze(x) for x in obj))
    return obj


def _copy_result(val):
    """Return a shallow COPY of a mutable result so a caller can't corrupt the cache."""
    if isinstance(val, dict):
        return dict(val)
    if isinstance(val, list):
        return list(val)
    if hasattr(val, "copy") and hasattr(val, "columns"):  # pandas DataFrame (lazy import)
        return val.copy()
    return val


def _memoize_query(method):
    """Memoize a READ-ONLY store query on the instance's ``_query_cache`` (see above).

    The key is the method name + frozen args/kwargs (``FilterSpec`` is a frozen
    dataclass, so it hashes directly); unhashable args fall back to an uncached call.
    The cached value is COPY-returned so mutation by a figure builder can't poison it.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        try:
            key = (method.__name__, _freeze(args), _freeze(tuple(sorted(kwargs.items()))))
        except TypeError:
            return method(self, *args, **kwargs)
        cache = self._query_cache
        if key not in cache:
            if len(cache) >= _QUERY_CACHE_MAX:
                cache.clear()
            cache[key] = method(self, *args, **kwargs)
        return _copy_result(cache[key])

    return wrapper


__all__ = [
    "TRACKING_STAT_PREFIX",
    "VOLUME_SENTINEL",
    "DataSources",
    "FilterSpec",
    "PredictionSource",
    "TrackDataStore",
    "discover_sources",
    "list_prediction_sources",
    "norm_scene_value",
    "sanitize_run_suffix",
    "scene_to_napari_position",
]

# Column names that come from the join, not the feature table itself.
_RESERVED_FEATURE_COLS = {"track_id", "predicted_class", "parent_id", "confidence"}

# Per-run classifier-comparison column prefixes (F40). When MULTIPLE prediction
# sources are merged, the PRIMARY source still drives ``predicted_class``/
# ``confidence``; each ADDITIONAL source ``<run>`` is exposed as
# ``class__<suffix>`` (VARCHAR) / ``conf__<suffix>`` (DOUBLE) where ``<suffix>``
# is the sanitized run-dir name (see :func:`sanitize_run_suffix`).
PER_RUN_CLASS_PREFIX = "class__"
PER_RUN_CONF_PREFIX = "conf__"

# Directory names classification writes prediction CSVs into. A "prediction
# source" is one such run directory (its name is the source name).
_PREDICTION_DIRS = ("classifier_predictions", "classification", "predictions")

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

# Sentinel for FilterSpec.outlier_col meaning "use the volume column" (F14).
VOLUME_SENTINEL = "__volume__"
# Substring identifying the µm³ volume discriminator column (F14).
_VOLUME_SUBSTR = "gpu_volume_um3"

# Prefix applied to tracking_statistics.csv feature columns when merged (F22).
# Keeps them distinct from the feature table's own ``area``/``centroid_*`` and
# the LUT-derived ``track_id``/``parent_id`` while making each individually
# plottable/filterable in the Data Viewer.
TRACKING_STAT_PREFIX = "trk_"
# Per-(track, timepoint) tracking feature columns exposed from
# tracking_statistics.csv. ``object_id``/``timepoint``/``position`` are JOIN keys
# (not exposed); ``track_id``/``parent_id`` already come from the LUT; the
# raw ``centroid_*`` are dropped in favour of the feature table's µm centroids.
_TRACKING_STAT_FEATURE_COLS = (
    "displacement",
    "integrated_distance",
    "distance_traveled",
    "linearity",
    "lifetime",
    "final_age",
    "trajectory_x",
    "trajectory_y",
    "trajectory_z",
    "area",
    "volume_ratio_to_median",
    "parent_object_number",
)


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


def sanitize_run_suffix(run_name: str) -> str:
    """Sanitize a classifier run-dir name into a safe SQL column suffix (F40).

    Per-run comparison columns are ``class__<suffix>``/``conf__<suffix>`` and are
    interpolated into SQL, so the suffix MUST be a valid SQL identifier fragment:
    every non-``[A-Za-z0-9_]`` character is replaced with ``_`` and a leading
    digit is prefixed with ``_`` (so e.g. ``random_forest_classifier_20260613``
    -> ``random_forest_classifier_20260613`` and ``2025-run`` -> ``_2025_run``).
    An empty/all-symbol name falls back to ``"run"``.
    """
    cleaned = re.sub(r"[^0-9A-Za-z_]", "_", run_name).strip("_")
    if not cleaned:
        cleaned = "run"
    if cleaned[0].isdigit():
        cleaned = f"_{cleaned}"
    return cleaned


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


def _is_id_like_column(col: str) -> bool:
    """True for tracking-stat identifier columns (e.g. ``trk_parent_object_number``).

    ``trk_*_number`` columns are object/image identifiers, not measurements, so
    they should not clutter the plottable feature pickers (LOW6).
    """
    return col.startswith(TRACKING_STAT_PREFIX) and col.endswith("_number")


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
class PredictionSource:
    """One selectable classifier prediction run (F39/F40).

    ``name`` is the run-directory name shown in the picker; ``suffix`` is the
    sanitized, SQL-safe form used to build the per-run ``class__<suffix>``/
    ``conf__<suffix>`` comparison columns; ``globs`` are the concrete prediction
    CSV paths that make up the run (one model's outputs).
    """

    name: str
    suffix: str
    globs: tuple[str, ...]


@dataclass(frozen=True)
class DataSources:
    """Resolved file locations for the three result artifacts.

    ``features_glob`` is a concrete DuckDB-readable path/glob. ``lut_globs`` and
    ``predictions_globs`` are lists of concrete file paths (may be empty when an
    artifact is absent — the merge LEFT JOINs, so missing artifacts yield NULLs).

    ``predictions_globs`` is the PRIMARY (selected) prediction source — the one
    that drives ``predicted_class``/``confidence``. ``predictions_name`` records
    which run that is (``None`` when none / no predictions). ``extra_predictions``
    are ADDITIONAL selected runs merged as per-run ``class__<suffix>``/
    ``conf__<suffix>`` comparison columns (F40); the primary run is never
    duplicated there.
    """

    features_glob: str
    features_is_parquet: bool
    lut_globs: list[str] = field(default_factory=list)
    tracking_stats_globs: list[str] = field(default_factory=list)
    predictions_globs: list[str] = field(default_factory=list)
    predictions_name: str | None = None
    extra_predictions: tuple[PredictionSource, ...] = ()
    mtime_signature: tuple[tuple[str, int], ...] = ()
    project_root: str = ""

    @property
    def has_features(self) -> bool:
        return bool(self.features_glob)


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
    min_confidence: float | None = None
    # --- QC / outlier filtering (F14-F16) -------------------------------
    # Median-volume outlier rule (F14). ``outlier_col`` is the discriminator
    # column; the sentinel ``"__volume__"`` resolves to the gpu_volume_um3
    # column. ``outlier_factor`` (N) multiplies the median; ``outlier_direction``
    # is "above" (col > N*median), "below" (col < median/N), or "both".
    outlier_col: str | None = None
    outlier_factor: float | None = None
    outlier_direction: str = "above"
    # Minimum track length in timepoints (F15): keep only tracks with COUNT(*) >= N.
    min_track_length: int | None = None
    # Invert the QC predicates (F16): show ONLY the flagged rows instead of
    # excluding them. Applies to the outlier + min_track_length predicates only,
    # never to the ordinary filters.
    qc_invert: bool = False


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


def _resolve_features(project_root: Path) -> tuple[str, bool, list[Path]]:
    """Locate the features table; prefer parquet, fall back to CSV.

    Matches the literal ``features.parquet``/``features.csv`` first, then the
    real batch-output name ``<source>_features[_<timestamp>].csv`` written by
    ``batch_processor`` (newest match wins). Excludes ``cp_features_*`` per-scene
    cp_measure outputs, which live in the same ``features/`` directory.
    """
    fdir = project_root / "features"

    parquet = fdir / "features.parquet"
    if parquet.exists():
        if parquet.is_dir():
            files = sorted(parquet.glob("*.parquet"))
            return f"{parquet.as_posix()}/*.parquet", True, files
        return parquet.as_posix(), True, [parquet]
    csv = fdir / "features.csv"
    if csv.exists():
        return csv.as_posix(), False, [csv]

    if fdir.exists():
        # Prefer the main table: the structure / Nellie / compartment tables written after it
        # also contain "features" and would win on mtime.
        pq = prefer_main_features_tables(
            [p for p in fdir.glob("*features*.parquet") if not p.name.startswith("cp_features")]
        )
        if pq:
            newest = max(pq, key=lambda p: p.stat().st_mtime)
            return newest.as_posix(), True, [newest]
        cs = prefer_main_features_tables(
            [p for p in fdir.glob("*features*.csv") if not p.name.startswith("cp_features")]
        )
        if cs:
            newest = max(cs, key=lambda p: p.stat().st_mtime)
            return newest.as_posix(), False, [newest]

    return "", True, []


def _prediction_csv_candidates(project_root: Path) -> list[Path]:
    """All prediction CSVs under the directories classification writes to.

    Search is scoped to the directories classification actually writes to
    (``classifier_predictions/``, ``classification/``, ``predictions/``) plus the
    project root itself — never a whole-project ``rglob``, which on a large
    results tree (segmented/, ZarrOut/, ...) on a slow/mapped drive made
    discovery take tens of seconds on every Streamlit rerun.
    """
    skip = {".git", "__pycache__", ".mypy_cache", ".ruff_cache", "node_modules", ".tox", ".venv", "venv"}
    candidates: list[Path] = list(project_root.glob("*predictions*.csv"))
    for name in _PREDICTION_DIRS:
        d = project_root / name
        if d.is_dir():
            candidates.extend(d.rglob("*predictions*.csv"))
    return [p for p in candidates if not any(part in skip for part in p.parts)]


def _source_name(project_root: Path, pred_dir: Path) -> str:
    """Name a prediction source by its run directory (relative to project root).

    Uses the run dir's path relative to the project root (e.g.
    ``classifier_predictions/random_forest_classifier_20260613``) so distinct
    runs that share a leaf dir name stay distinguishable; falls back to the leaf
    name when the dir is not under the project root.
    """
    try:
        return pred_dir.relative_to(project_root).as_posix()
    except ValueError:
        return pred_dir.name


def list_prediction_sources(project_root: str | Path) -> list[tuple[str, str]]:
    """List every selectable classifier prediction run, newest first (F39).

    A "prediction source" is one run directory containing prediction CSVs; its
    *name* is the run dir's path relative to the project root. Returns an ordered
    list of ``(name, path)`` where ``path`` is that run directory, sorted newest
    first by the directory's most-recent prediction-CSV mtime (ties broken by
    name for determinism). The newest is what :func:`discover_sources` selects by
    default.
    """
    root = Path(project_root)
    candidates = _prediction_csv_candidates(root)
    by_dir: dict[Path, float] = {}
    for p in candidates:
        try:
            mtime = p.stat().st_mtime
        except OSError:
            mtime = 0.0
        if p.parent not in by_dir or mtime > by_dir[p.parent]:
            by_dir[p.parent] = mtime
    ordered = sorted(by_dir.items(), key=lambda kv: (-kv[1], _source_name(root, kv[0])))
    return [(_source_name(root, d), d.as_posix()) for d, _ in ordered]


def _prediction_source_for_dir(project_root: Path, pred_dir: Path) -> PredictionSource:
    """Build a :class:`PredictionSource` (name + suffix + CSV globs) for a run dir."""
    name = _source_name(project_root, pred_dir)
    globs = sorted(p.as_posix() for p in pred_dir.glob("*predictions*.csv"))
    return PredictionSource(name=name, suffix=sanitize_run_suffix(name), globs=tuple(globs))


def _resolve_predictions(project_root: Path, predictions_name: str | None = None) -> tuple[list[Path], str | None]:
    """Resolve the PRIMARY predictions source as ``(csv_paths, source_name)``.

    Defaults to the newest run (first entry of :func:`list_prediction_sources`).
    When ``predictions_name`` is given, selects that run BY NAME instead; an
    unknown name falls back to the newest run. Unions only the prediction CSVs in
    the selected run's directory (one model's outputs), avoiding double-counting
    across models or aggregate-vs-per-scene files. Returns ``([], None)`` when no
    predictions exist.
    """
    sources = list_prediction_sources(project_root)
    if not sources:
        return [], None
    chosen_name, chosen_path = sources[0]
    if predictions_name is not None:
        match = next((s for s in sources if s[0] == predictions_name), None)
        if match is not None:
            chosen_name, chosen_path = match
    src = _prediction_source_for_dir(project_root, Path(chosen_path))
    return [Path(g) for g in src.globs], chosen_name


def discover_sources(
    project_root: str | Path,
    *,
    predictions_name: str | None = None,
    extra_predictions_names: list[str] | tuple[str, ...] | None = None,
) -> DataSources:
    """Discover the features/tracking/classification artifacts under a project.

    Works identically for TIF and OME-Zarr projects: postprocessing does not
    copy the result tables into ``ZarrOut/``, so they are always discovered at
    the project level.

    ``predictions_name`` selects which classifier run drives ``predicted_class``/
    ``confidence`` (F39); ``None`` defaults to the newest run (see
    :func:`list_prediction_sources`). ``extra_predictions_names`` selects
    ADDITIONAL runs to merge as per-run ``class__<suffix>``/``conf__<suffix>``
    comparison columns (F40); the primary run is never duplicated among them and
    unknown names are ignored.
    """
    root = Path(project_root)
    features_glob, is_parquet, feature_files = _resolve_features(root)
    # LUTs and tracking_statistics.csv both live under tracked/ but the nesting
    # varies: tracked/<scene>/ for some runs, tracked/<tracking_run>/<scene>/ for
    # 3d-flow tracking. The same scoped rglob (tracked/ only, never a whole-project
    # rglob) covers both layouts so neither artifact is silently missed (F22).
    tracked_dir = root / "tracked"
    tracked_exists = tracked_dir.exists()
    # Structure (organelle) tracking writes the same LUT file under tracked/ with the same
    # (scene_id, timepoint, object_id) keys; unioned in, it would give nuclei rows
    # organelle track ids.
    lut_files = (
        sorted(p for p in tracked_dir.rglob("object_id_to_track_id.csv") if not is_structure_tracked_path(p))
        if tracked_exists
        else []
    )
    trk_stat_files = (
        sorted(p for p in tracked_dir.rglob("tracking_statistics.csv") if not is_structure_tracked_path(p))
        if tracked_exists
        else []
    )
    pred_files, primary_name = _resolve_predictions(root, predictions_name)

    extra = _resolve_extra_predictions(root, primary_name, extra_predictions_names)
    extra_files = [Path(g) for src in extra for g in src.globs]

    sig = _glob_signature([*feature_files, *lut_files, *trk_stat_files, *pred_files, *extra_files])
    return DataSources(
        features_glob=features_glob,
        features_is_parquet=is_parquet,
        lut_globs=[p.as_posix() for p in lut_files],
        tracking_stats_globs=[p.as_posix() for p in trk_stat_files],
        predictions_globs=[p.as_posix() for p in pred_files],
        predictions_name=primary_name,
        extra_predictions=extra,
        mtime_signature=sig,
        project_root=root.as_posix(),
    )


def _resolve_extra_predictions(
    project_root: Path,
    primary_name: str | None,
    extra_predictions_names: list[str] | tuple[str, ...] | None,
) -> tuple[PredictionSource, ...]:
    """Build the additional per-run prediction sources for F40.

    Maps each requested run name to its :class:`PredictionSource` (skipping the
    primary run and unknown names), de-duplicating sanitized suffixes so two runs
    that sanitize to the same column suffix don't clobber each other.
    """
    if not extra_predictions_names:
        return ()
    available = dict(list_prediction_sources(project_root))
    out: list[PredictionSource] = []
    seen_suffixes: set[str] = set()
    for name in extra_predictions_names:
        if name == primary_name or name not in available:
            continue
        src = _prediction_source_for_dir(project_root, Path(available[name]))
        if not src.globs or src.suffix in seen_suffixes:
            continue
        seen_suffixes.add(src.suffix)
        out.append(src)
    return tuple(out)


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
                "(expected features/features.parquet, features/features.csv, or a "
                "features/<source>_features[_<timestamp>].csv output)."
            )
        self.sources = sources
        self._con = duckdb.connect()
        self._scene_col = ""
        self._feature_cols: list[str] = []
        self._last_trk_join = ""
        # PERF: per-instance cache of read-only query results (see _memoize_query).
        self._query_cache: dict = {}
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
        trk_select = ""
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

        if self.sources.tracking_stats_globs:
            trk_select = self._tracking_stats_join(f_scene_ref)
            if trk_select:
                join_clauses += self._last_trk_join

        if self.sources.predictions_globs:
            pred_expr = _read_csv_list(self.sources.predictions_globs)
            # Predictions are keyed by (object_id, timepoint), but those repeat
            # across scenes. Add a normalized scene-key match when BOTH sides
            # carry a scene column, otherwise identical (object_id, timepoint)
            # pairs from different scenes contaminate each other's class labels.
            pred_cols = self._expr_columns(pred_expr)
            # Skip the join entirely when the source has no predicted_class column
            # (else the SELECT below would fail the CREATE TABLE); class stays NULL.
            if "predicted_class" in pred_cols:
                pred_scene_col = next((c for c in ("scene_id", "scene", "position") if c in pred_cols), "")
                sub_scene = _norm_scene_sql(f'"{pred_scene_col}"') if pred_scene_col else "CAST(NULL AS VARCHAR)"
                conf_select = "TRY_CAST(confidence AS DOUBLE)" if "confidence" in pred_cols else "CAST(NULL AS DOUBLE)"
                # Deduplicate to at most one row per (scene_key, object_id, timepoint)
                # so the LEFT JOIN can't fan out the feature rows when the selected
                # run carries duplicate keys (mirrors the extra-source joins, F40).
                pred_dedup = (
                    f"SELECT * FROM (SELECT predicted_class, {conf_select} AS confidence, "
                    f"{sub_scene} AS __scene_key, "
                    f"TRY_CAST(object_id AS BIGINT) AS __object_id, "
                    f"TRY_CAST(timepoint AS BIGINT) AS __timepoint "
                    f"FROM {pred_expr}) "
                    f"QUALIFY ROW_NUMBER() OVER ("
                    f"PARTITION BY __scene_key, __object_id, __timepoint "
                    f"ORDER BY confidence DESC NULLS LAST) = 1"
                )
                pred_scene_join = ""
                if self._scene_col and pred_scene_col:
                    pred_scene_join = f"AND {_norm_scene_sql(f_scene_ref)} = p.__scene_key"
                join_clauses += (
                    f" LEFT JOIN ({pred_dedup}) p "
                    f"ON TRY_CAST(f.object_id AS BIGINT) = p.__object_id "
                    f"AND TRY_CAST(f.timepoint AS BIGINT) = p.__timepoint {pred_scene_join}"
                )
                class_select = "p.predicted_class AS predicted_class, p.confidence AS confidence"

        extra_select, extra_join = self._extra_prediction_joins(f_scene_ref)

        trk_select_sql = f", {trk_select}" if trk_select else ""
        extra_select_sql = f", {extra_select}" if extra_select else ""
        join_clauses += extra_join
        # Materialize as a TABLE, not a VIEW: a VIEW over read_csv_auto re-parses
        # the (wide) features CSV and re-runs the joins on *every* query, so each
        # dashboard interaction took ~25s on a real dataset. A TABLE pays that
        # cost once at build time; subsequent queries are fast.
        self._con.execute(
            f"CREATE OR REPLACE TABLE merged AS "
            f"SELECT {select_cols}, {scene_select}, {track_select}, {class_select}"
            f"{trk_select_sql}{extra_select_sql} "
            f"FROM {features_expr} f{join_clauses}"
        )

    def _extra_prediction_joins(self, f_scene_ref: str) -> tuple[str, str]:
        """Per-run classifier-comparison joins for F40.

        For each additional selected prediction source, builds a LEFT JOIN that
        exposes ``class__<suffix>`` (VARCHAR) and ``conf__<suffix>`` (DOUBLE) on
        the SAME ``(scene, object_id, timepoint)`` key as the primary
        predictions join. To guarantee NO row fan-out (an additional CSV may
        carry duplicate keys), each source is wrapped in a deduplicating subquery
        that keeps the highest-confidence row per normalized
        ``(scene_key, object_id, timepoint)`` key. Returns
        ``(comma_separated_select_terms, join_sql)`` (both ``""`` when there are
        no additional sources). Suffixes are pre-sanitized to safe SQL identifier
        fragments by :func:`sanitize_run_suffix`.
        """
        select_terms: list[str] = []
        joins = ""
        for i, src in enumerate(self.sources.extra_predictions):
            if not src.globs:
                continue
            alias = f"pe{i}"
            expr = _read_csv_list(list(src.globs))
            cols = self._expr_columns(expr)
            # Skip a source with no predicted_class column — its dedup subquery
            # selects predicted_class and would otherwise fail the CREATE TABLE.
            if "predicted_class" not in cols:
                continue
            scene_col = next((c for c in ("scene_id", "scene", "position") if c in cols), "")
            # Normalized scene key in the deduped subquery (NULL when the source
            # has no scene column), exposed as ``__scene_key`` for the join.
            sub_scene = _norm_scene_sql(f'"{scene_col}"') if scene_col else "CAST(NULL AS VARCHAR)"
            has_conf = "confidence" in cols
            conf_select = "TRY_CAST(confidence AS DOUBLE)" if has_conf else "CAST(NULL AS DOUBLE)"
            # Deduplicate to at most one row per (scene_key, object_id, timepoint)
            # so the LEFT JOIN cannot fan out the feature row count. Highest
            # confidence wins (then arbitrary but deterministic) per key.
            # The aliases are computed in an inner SELECT so the window sees them
            # as columns: DuckDB 2.0 resolves a window's PARTITION BY names
            # against the preceding join items (implicit LATERAL) before the
            # subquery's own SELECT aliases, so `__scene_key` here bound to the
            # primary predictions join's column, every row fell into one
            # partition, and only the run's single highest-confidence row joined.
            dedup = (
                f"SELECT * FROM (SELECT predicted_class, {conf_select} AS confidence, "
                f"{sub_scene} AS __scene_key, "
                f"TRY_CAST(object_id AS BIGINT) AS __object_id, "
                f"TRY_CAST(timepoint AS BIGINT) AS __timepoint "
                f"FROM {expr}) "
                f"QUALIFY ROW_NUMBER() OVER ("
                f"PARTITION BY __scene_key, __object_id, __timepoint "
                f"ORDER BY confidence DESC NULLS LAST) = 1"
            )
            scene_match = ""
            if self._scene_col and scene_col:
                scene_match = f"AND {_norm_scene_sql(f_scene_ref)} = {alias}.__scene_key"
            joins += (
                f" LEFT JOIN ({dedup}) {alias} "
                f"ON TRY_CAST(f.object_id AS BIGINT) = {alias}.__object_id "
                f"AND TRY_CAST(f.timepoint AS BIGINT) = {alias}.__timepoint {scene_match}"
            )
            class_col = f"{PER_RUN_CLASS_PREFIX}{src.suffix}"
            conf_col = f"{PER_RUN_CONF_PREFIX}{src.suffix}"
            select_terms.append(f'{alias}.predicted_class AS "{class_col}"')
            select_terms.append(f'{alias}.confidence AS "{conf_col}"')
        return ", ".join(select_terms), joins

    def _tracking_stats_join(self, f_scene_ref: str) -> str:
        """Build the tracking_statistics.csv LEFT JOIN and its SELECT terms (F22).

        Returns the comma-separated ``trk_*`` SELECT terms (one per exposed
        tracking feature column that actually exists in the CSV) and stores the
        JOIN clause on ``self._last_trk_join``. Returns ``""`` (and leaves the
        join empty) when the CSV carries none of the exposed feature columns.

        Keyed on ``(object_id, timepoint)`` plus a normalized scene match when
        both sides carry a scene column — identical to the predictions join.
        tracking_statistics is per-(track, timepoint), so a feature
        ``(scene, object_id, timepoint)`` row matches at most one stats row and
        the LEFT JOIN does not fan out; the scene match guards against
        cross-scene (object_id, timepoint) collisions just as for predictions.
        """
        self._last_trk_join = ""
        trk_expr = _read_csv_list(self.sources.tracking_stats_globs)
        trk_cols = self._expr_columns(trk_expr)
        present = [c for c in _TRACKING_STAT_FEATURE_COLS if c in trk_cols]
        if not present:
            return ""

        trk_scene_col = next((c for c in ("scene_id", "scene", "position") if c in trk_cols), "")
        trk_scene_join = ""
        if self._scene_col and trk_scene_col:
            t_scene_ref = f't."{trk_scene_col}"'
            trk_scene_join = f"AND {_norm_scene_sql(f_scene_ref)} = {_norm_scene_sql(t_scene_ref)}"
        self._last_trk_join = (
            f" LEFT JOIN {trk_expr} t "
            f"ON TRY_CAST(f.object_id AS BIGINT) = TRY_CAST(t.object_id AS BIGINT) "
            f"AND TRY_CAST(f.timepoint AS BIGINT) = TRY_CAST(t.timepoint AS BIGINT) {trk_scene_join}"
        )
        return ", ".join(f't."{c}" AS {TRACKING_STAT_PREFIX}{c}' for c in present)

    # ---------------------------------------------------------------- schema
    def _merged_types(self) -> dict[str, str]:
        return {r[0]: r[1] for r in self._con.execute("DESCRIBE merged").fetchall()}

    @_memoize_query
    def all_columns(self) -> list[str]:
        """All columns available for free X/Y axis selection."""
        return list(self._merged_types().keys())

    @_memoize_query
    def numeric_feature_columns(self) -> list[str]:
        """Numeric feature columns (excludes id/scene metadata).

        Tracking-stat ``trk_*_number`` columns (e.g. ``trk_parent_object_number``)
        are identifiers, not measurements, so they are skipped to keep them out of
        the plottable X/Y/color/filter feature pickers (LOW6). Plate metadata
        (``Metadata_Site``, a numeric dose) is annotation, not a measurement.
        """
        skip = {"object_id", "timepoint", "track_id", "parent_id", "scene_key", "label_id"}
        return [
            c
            for c, t in self._merged_types().items()
            if c not in skip and not _is_id_like_column(c) and not c.startswith("Metadata_") and _is_numeric_type(t)
        ]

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

    @_memoize_query
    def track_ids(self, scene: str | None = None) -> list[int]:
        sql = "SELECT DISTINCT track_id FROM merged WHERE track_id IS NOT NULL"
        params: list[object] = []
        if scene:
            sql += " AND scene_key = ?"
            params.append(norm_scene_value(scene))
        sql += " ORDER BY track_id"
        return [int(r[0]) for r in self._con.execute(sql, params).fetchall()]

    @_memoize_query
    def category_values(self, column: str) -> list[str]:
        """Distinct values of a categorical column (stable color mapping source)."""
        _validate_column_names([column])
        rows = self._con.execute(
            f'SELECT DISTINCT "{column}" FROM merged WHERE "{column}" IS NOT NULL ORDER BY "{column}"'
        ).fetchall()
        return [str(r[0]) for r in rows]

    # ----------------------------------------------------------------- filter
    def _where(self, spec: FilterSpec) -> tuple[str, list[object]]:
        """Build a parametrized WHERE body (no leading ``WHERE``) from a spec.

        Returns ``(sql_fragment, params)`` where every active filter is ANDed.
        An empty/all-default spec returns ``("", [])``. SECURITY: every column
        name is validated via :func:`_validate_column_names` before being
        interpolated; all user values are bound parameters.
        """
        clauses: list[str] = []
        params: list[object] = []

        if spec.scene:
            clauses.append("scene_key = ?")
            params.append(norm_scene_value(spec.scene))

        if spec.track_ids:
            placeholders = ", ".join("?" for _ in spec.track_ids)
            clauses.append(f"track_id IN ({placeholders})")
            params.extend(int(t) for t in spec.track_ids)

        if spec.classes:
            # Categorical include-filter on ANY low-cardinality string column,
            # not just predicted_class. The column name is validated (only
            # validated identifiers are interpolated); values stay bound params.
            col = spec.classes_column or "predicted_class"
            _validate_column_names([col])
            placeholders = ", ".join("?" for _ in spec.classes)
            clauses.append(f'"{col}" IN ({placeholders})')
            params.extend(str(c) for c in spec.classes)

        if spec.timepoint_range is not None:
            lo, hi = spec.timepoint_range
            clauses.append("timepoint BETWEEN ? AND ?")
            params.extend([lo, hi])

        for col, lo, hi in spec.numeric_ranges:
            _validate_column_names([col])
            clauses.append(f'"{col}" BETWEEN ? AND ?')
            params.extend([lo, hi])

        if spec.min_confidence is not None:
            clauses.append("confidence >= ?")
            params.append(spec.min_confidence)

        # QC predicates (outlier rule + min track length) are collected
        # separately so qc_invert can wrap ONLY them, not the ordinary filters.
        # Their subqueries (median, track-length) must be computed over the SAME
        # ordinary-filtered set as the rows being filtered — class/numeric/
        # timepoint/confidence/scene — not just scene. Otherwise the "× median
        # volume" rule uses a median from outside the on-screen selection. We reuse
        # the ordinary-filter WHERE accumulated so far; the QC predicates are added
        # AFTER this point, so they don't recurse into their own subqueries.
        filt_where = " AND ".join(clauses)
        filt_sub_sql = f" WHERE {filt_where}" if filt_where else ""
        filt_sub_params = list(params)

        qc_clauses: list[str] = []
        qc_params: list[object] = []

        out_col = self._resolve_outlier_col(spec.outlier_col)
        if out_col and spec.outlier_factor is not None:
            _validate_column_names([out_col])
            factor = float(spec.outlier_factor)
            median_sub = f'(SELECT median("{out_col}") FROM merged{filt_sub_sql})'
            direction = spec.outlier_direction or "above"
            above = f'"{out_col}" > ? * {median_sub}'
            below = f'"{out_col}" < {median_sub} / ?'
            if direction == "above":
                qc_clauses.append(above)
                qc_params.extend([factor, *filt_sub_params])
            elif direction == "below":
                qc_clauses.append(below)
                qc_params.extend([*filt_sub_params, factor])
            elif direction == "both":
                qc_clauses.append(f"({above} OR {below})")
                qc_params.extend([factor, *filt_sub_params, *filt_sub_params, factor])
            else:
                raise ValueError(f"Invalid outlier_direction: {direction!r}. Use 'above', 'below', or 'both'.")

        if spec.min_track_length is not None:
            # COUNT(DISTINCT timepoint): the predictions LEFT JOIN can fan out a
            # (object_id, timepoint) row if the predictions CSV duplicates a key,
            # which would inflate a plain COUNT(*) and let short tracks pass.
            qc_clauses.append(
                f"track_id IN (SELECT track_id FROM merged{filt_sub_sql} "
                f"GROUP BY track_id HAVING COUNT(DISTINCT timepoint) >= ?)"
            )
            qc_params.extend([*filt_sub_params, int(spec.min_track_length)])

        if qc_clauses:
            qc_sql = " AND ".join(qc_clauses)
            if spec.qc_invert:
                qc_sql = f"NOT ({qc_sql})"
            clauses.append(qc_sql)
            params.extend(qc_params)

        return " AND ".join(clauses), params

    @_memoize_query
    def column_range(self, col: str) -> tuple[float, float]:
        """Return the ``(min, max)`` of a validated numeric column from merged.

        All-null (or empty) columns return ``(0.0, 0.0)`` so slider bounds stay
        well-defined.
        """
        _validate_column_names([col])
        row = self._con.execute(f'SELECT MIN("{col}"), MAX("{col}") FROM merged').fetchone()
        if not row or row[0] is None or row[1] is None:
            return (0.0, 0.0)
        return (float(row[0]), float(row[1]))

    def volume_column(self) -> str | None:
        """Return the µm³ volume discriminator column, or ``None`` if absent.

        Matches the first column whose name contains ``gpu_volume_um3`` (e.g.
        ``gpu_volume_um3_C1_nuclei_FixedOffsetCorrected_Denoised_Crop``), so the
        outlier rule works regardless of the preprocessing suffix. A 2-D table's
        ``gpu_area_um2`` is not a volume: its consumers (the ``volume_um3`` diagnostics
        alias, division volume conservation) stay empty for it.
        """
        return next((c for c in self.all_columns() if _VOLUME_SUBSTR in c.lower()), None)

    def _resolve_outlier_col(self, col: str | None) -> str | None:
        """Resolve the outlier discriminator column, honoring the volume sentinel.

        ``"__volume__"`` resolves to :meth:`volume_column`; any other value is
        returned as-is (validated by the caller before interpolation).
        """
        if col == VOLUME_SENTINEL:
            return self.volume_column()
        return col

    @_memoize_query
    def track_volumes(self, scene: str | None = None, spec: FilterSpec | None = None) -> dict[int, float]:
        """Per-track MEAN of the µm³ volume column (F50).

        Returns ``{track_id: mean_volume}`` over the filtered rows, using the
        :meth:`volume_column` discriminator (``gpu_volume_um3*``). Untracked rows
        (``track_id IS NULL``) are excluded. Returns ``{}`` when no volume column
        exists. Respects ``spec`` (and the back-compat ``scene`` kwarg).
        """
        vol = self.volume_column()
        if vol is None:
            return {}
        _validate_column_names([vol])
        where, params = self._where(_merge_spec(spec, scene=scene))
        clauses = ["track_id IS NOT NULL"]
        if where:
            clauses.append(where)
        where_sql = " AND ".join(clauses)
        rows = self._con.execute(
            f'SELECT track_id, AVG("{vol}") FROM merged WHERE {where_sql} GROUP BY track_id', params
        ).fetchall()
        return {int(r[0]): float(r[1]) for r in rows if r[1] is not None}

    def _dividing_parents(self, graph: dict[int, list[int]]) -> dict[int, set[int]]:
        """Invert ``{child: [parents]}`` to ``{parent: {daughters}}`` for divisions.

        Keeps only the parents that have at least two daughters (a genuine
        division). Returns ``{}`` when no parent divides. Shared by
        :meth:`division_volume_conservation` and :meth:`parent_predivision_volumes`.
        """
        daughters: dict[int, set[int]] = {}
        for child, parents in graph.items():
            for parent in parents:
                daughters.setdefault(int(parent), set()).add(int(child))
        return {p: ds for p, ds in daughters.items() if len(ds) >= 2}

    def _track_first_last_volumes(
        self, scene: str | None = None
    ) -> tuple[dict[int, float | None], dict[int, float | None]]:
        """Per-track µm³ volume at its FIRST and LAST timepoint (F51/F59).

        Returns ``(first_vol, last_vol)`` mapping ``track_id -> volume`` using the
        :meth:`volume_column` discriminator and ``arg_min``/``arg_max`` over the
        (optionally scene-filtered) rows in one pass; values are bound parameters.
        Both maps are empty when no volume column exists.
        """
        vol = self.volume_column()
        if vol is None:
            return {}, {}
        _validate_column_names([vol])
        where, params = self._where(_merge_spec(spec=None, scene=scene))
        clauses = ["track_id IS NOT NULL"]
        if where:
            clauses.append(where)
        where_sql = " AND ".join(clauses)
        # arg_min_NULL / arg_max_NULL, not arg_min / arg_max: the plain forms SKIP
        # rows whose value is NULL, so a track whose FIRST timepoint has no volume
        # returned the nearest interior timepoint's volume presented as the
        # boundary one -- a plausible-looking number that nothing downstream could
        # detect (#701). The _null variants return NULL for that case, which every
        # consumer here already skips.
        rows = self._con.execute(
            f"SELECT track_id, "
            f'arg_min_null("{vol}", timepoint) AS first_vol, '
            f'arg_max_null("{vol}", timepoint) AS last_vol '
            f"FROM merged WHERE {where_sql} GROUP BY track_id",
            params,
        ).fetchall()
        # Coerced here rather than at each of the three call sites: DuckDB hands
        # back untyped rows, and leaving them `object` meant every downstream
        # float() was unverifiable (one of them carried a blanket
        # `# type: ignore[arg-type]`). NULL stays None; volume is numeric by
        # construction, since volume_column() picked it.
        first_vol = {int(r[0]): (None if r[1] is None else float(r[1])) for r in rows}
        last_vol = {int(r[0]): (None if r[2] is None else float(r[2])) for r in rows}
        return first_vol, last_vol

    @_memoize_query
    def track_first_last_volumes(self, scene: str | None = None) -> tuple[dict[int, float], dict[int, float]]:
        """Public ``(first_vol, last_vol)`` float maps per track (lineage QC export).

        Float-coerced wrapper over :meth:`_track_first_last_volumes` dropping
        null-volume tracks, for the pure lineage-QC analyzers
        (:mod:`bfs2.analytics.lineage_qc`). Returns ``({}, {})`` with no volume
        column. The returned dicts are read-only (the analyzers never mutate them).
        """
        first_vol, last_vol = self._track_first_last_volumes(scene=scene)
        return (
            {int(k): float(v) for k, v in first_vol.items() if v is not None},
            {int(k): float(v) for k, v in last_vol.items() if v is not None},
        )

    @_memoize_query
    def division_volume_conservation(self, graph: dict[int, list[int]], scene: str | None = None) -> dict[int, float]:
        """Volume-conservation ratio at each division (F51).

        ``graph`` is the lineage ``{child_track_id: [parent_track_id, ...]}``
        mapping (from :func:`bfs2.analytics.lineage.load_lineage`). It is inverted
        to ``parent -> [daughters]``; for each parent with >=2 daughters the ratio
        is::

            (sum of each daughter's µm³ volume at its FIRST timepoint)
            / (parent's µm³ volume at its LAST timepoint)

        using the :meth:`volume_column` discriminator. Parents with fewer than two
        daughters, or where the parent's last-timepoint volume or any daughter's
        first-timepoint volume is missing, are omitted (a ratio ~1.0 means volume
        is conserved across the division). Returns ``{}`` when no volume column
        exists or no qualifying division is found. Respects the ``scene`` filter.
        """
        if self.volume_column() is None:
            return {}

        dividing = self._dividing_parents(graph)
        if not dividing:
            return {}

        first_vol, last_vol = self._track_first_last_volumes(scene=scene)

        out: dict[int, float] = {}
        for parent, ds in dividing.items():
            parent_last = last_vol.get(parent)
            if parent_last is None or float(parent_last) == 0.0:
                continue
            daughter_firsts = [first_vol.get(d) for d in ds]
            if any(v is None for v in daughter_firsts):
                continue
            # The `is not None` filter is redundant after the guard above, but it
            # is what narrows the element type -- and it replaces a blanket
            # `# type: ignore[arg-type]` that would have hidden a real None.
            out[parent] = sum(float(v) for v in daughter_firsts if v is not None) / float(parent_last)
        return out

    @_memoize_query
    def parent_predivision_volumes(self, graph: dict[int, list[int]], scene: str | None = None) -> dict[int, float]:
        """Per-dividing-parent µm³ volume at its LAST timepoint, just before division (F59).

        ``graph`` is the lineage ``{child_track_id: [parent_track_id, ...]}``
        mapping (from :func:`bfs2.analytics.lineage.load_lineage`). It is inverted
        to ``parent -> [daughters]``; for each parent with >=2 daughters (a genuine
        division) the value is the parent track's µm³ volume at its LAST timepoint
        (the volume just before it divides), via ``arg_max(vol, timepoint)`` over
        the :meth:`volume_column` discriminator. Reuses the same first/last-volume
        pass as :meth:`division_volume_conservation`.

        Non-dividing tracks are omitted, as are dividing parents whose last-frame
        volume is missing. Returns ``{}`` when no volume column exists or no
        qualifying division is found. Respects the ``scene`` filter.
        """
        if self.volume_column() is None:
            return {}

        dividing = self._dividing_parents(graph)
        if not dividing:
            return {}

        _, last_vol = self._track_first_last_volumes(scene=scene)

        out: dict[int, float] = {}
        for parent in dividing:
            parent_last = last_vol.get(parent)
            if parent_last is None:
                continue
            out[parent] = float(parent_last)
        return out

    def column_median(self, col: str, spec: FilterSpec | None = None) -> float | None:
        """Return the median of a validated numeric column over the filtered rows.

        Uses DuckDB ``median()`` and respects ``spec`` (the same WHERE the rest of
        the Data Viewer applies). Returns ``None`` when no non-null values match.
        """
        _validate_column_names([col])
        spec = spec or FilterSpec()
        where, params = self._where(spec)
        clause = f" WHERE {where}" if where else ""
        row = self._con.execute(f'SELECT median("{col}") FROM merged{clause}', params).fetchone()
        if not row or row[0] is None:
            return None
        return float(row[0])

    @_memoize_query
    def summary_stats(self, y: str, spec: FilterSpec | None = None) -> dict:
        """Summary KPIs for column ``y`` over the filtered rows.

        Returns ``n_objects``, ``n_tracks``, ``n_timepoints`` and the ``mean``/
        ``median`` of ``y`` (median via DuckDB ``median``), respecting ``spec``.
        """
        _validate_column_names([y])
        spec = spec or FilterSpec()
        where, params = self._where(spec)
        clause = f" WHERE {where}" if where else ""
        row = self._con.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT track_id), COUNT(DISTINCT timepoint), "
            f'AVG("{y}"), median("{y}") FROM merged{clause}',
            params,
        ).fetchone()
        n_objects, n_tracks, n_timepoints, mean, median = row if row else (0, 0, 0, None, None)
        return {
            "n_objects": int(n_objects or 0),
            "n_tracks": int(n_tracks or 0),
            "n_timepoints": int(n_timepoints or 0),
            "mean": float(mean) if mean is not None else None,
            "median": float(median) if median is not None else None,
        }

    def get_table_page(
        self,
        columns: list[str],
        spec: FilterSpec | None = None,
        limit: int = 200,
        offset: int = 0,
        order_by: str | None = None,
        desc: bool = False,
    ):
        """Return a page of the filtered table for the data grid.

        ``columns`` and ``order_by`` are validated as SQL identifiers; ``limit``
        and ``offset`` are bound parameters. When ``desc`` is True the sort
        direction is applied IN SQL (``ORDER BY "col" DESC``) so the page holds
        the largest rows first — callers must NOT reverse a capped ASC page,
        which would return the smallest rows then reverse them.
        """
        _validate_column_names(columns)
        if order_by is not None:
            _validate_column_names([order_by])
        spec = spec or FilterSpec()
        where, params = self._where(spec)
        select = ", ".join(f'"{c}"' for c in columns)
        sql = f"SELECT {select} FROM merged"
        if where:
            sql += f" WHERE {where}"
        if order_by is not None:
            sql += f' ORDER BY "{order_by}"{" DESC" if desc else ""}'
        sql += " LIMIT ? OFFSET ?"
        params = [*params, int(limit), int(offset)]
        return self._con.execute(sql, params).fetch_df()

    # ---------------------------------------------------------------- queries
    @_memoize_query
    def get_track_timeseries(
        self,
        track_ids: list[int],
        columns: list[str],
        scene: str | None = None,
        spec: FilterSpec | None = None,
    ):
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
        where, params = self._where(_merge_spec(spec, scene=scene, track_ids=track_ids))
        sql = f"SELECT {select} FROM merged WHERE {where} ORDER BY track_id, timepoint"
        return self._con.execute(sql, params).fetch_df()

    @_memoize_query
    def get_object_rows(
        self,
        columns: list[str],
        scene: str | None = None,
        spec: FilterSpec | None = None,
        limit: int = 20_000,
    ):
        """Return selected columns for every filtered OBJECT, tracked or not.

        The untracked counterpart of :meth:`get_track_timeseries`, for projects
        with no tracking LUT (e.g. fixed single-timepoint samples) where
        ``track_id`` is NULL on every row and a track-keyed query returns nothing.
        Always pulls ``track_id``/``timepoint``/``object_id`` plus ``columns``,
        capped at ``limit`` rows.
        """
        identity = ("track_id", "timepoint", "object_id")
        wanted = [*identity, *[c for c in columns if c not in identity]]
        _validate_column_names(wanted)
        select = ", ".join(f'"{c}"' for c in wanted)
        where, params = self._where(_merge_spec(spec, scene=scene))
        sql = f"SELECT {select} FROM merged"
        if where:
            sql += f" WHERE {where}"
        sql += " ORDER BY timepoint, object_id LIMIT ?"
        return self._con.execute(sql, [*params, int(limit)]).fetch_df()

    @_memoize_query
    def get_instance_diagnostics_frame(self, scene: str | None = None):
        """Per-(track, timepoint) frame feeding the lineage-QC instance diagnostics.

        One query on ``merged`` returning, per tracked-object instance, the columns
        :func:`bfs2.analytics.track_diagnostics.build_instance_diagnostics` consumes:
        ``track_id``, ``parent_id``, ``timepoint``, ``object_id``, ``centroid_x/y/z``
        (the auto-detected µm centroid columns, aliased), the µm³ volume column
        aliased ``AS volume_um3``, ``predicted_class``, ``confidence`` and
        ``trk_displacement``. Rows are restricted to ``track_id IS NOT NULL`` and
        ordered by ``track_id, timepoint`` (the per-track time order the diagnostics
        builder relies on).

        Centroid and volume columns are name-detected (see
        :meth:`_centroid_axis_columns` / :meth:`volume_column`) so the frame works
        across preprocessing suffixes; an absent centroid axis / volume column /
        predictions join simply yields ``NULL`` for that aliased column (the
        diagnostics builder treats missing values gracefully). ``scene`` scopes the
        rows to a single normalized scene (bound parameter).
        """
        axis_cols = self._centroid_axis_columns()
        vol = self.volume_column()

        select_terms = [
            "track_id",
            "parent_id",
            "timepoint",
            "object_id",
            "predicted_class",
            "confidence",
        ]
        for axis in ("x", "y", "z"):
            src = axis_cols.get(axis)
            if src is not None:
                _validate_column_names([src])
                select_terms.append(f'"{src}" AS centroid_{axis}')
            else:
                select_terms.append(f"CAST(NULL AS DOUBLE) AS centroid_{axis}")
        if vol is not None:
            _validate_column_names([vol])
            select_terms.append(f'"{vol}" AS volume_um3')
        else:
            select_terms.append("CAST(NULL AS DOUBLE) AS volume_um3")
        # trk_displacement is only present when tracking_statistics.csv merged.
        if f"{TRACKING_STAT_PREFIX}displacement" in self.all_columns():
            select_terms.append(f'"{TRACKING_STAT_PREFIX}displacement" AS trk_displacement')
        else:
            select_terms.append("CAST(NULL AS DOUBLE) AS trk_displacement")

        select_sql = ", ".join(select_terms)
        clauses = ["track_id IS NOT NULL"]
        params: list[object] = []
        if scene:
            clauses.append("scene_key = ?")
            params.append(norm_scene_value(scene))
        where_sql = " AND ".join(clauses)
        sql = f"SELECT {select_sql} FROM merged WHERE {where_sql} ORDER BY track_id, timepoint"
        return self._con.execute(sql, params).fetch_df()

    @_memoize_query
    def get_feature_distribution(
        self,
        feature: str,
        scene: str | None = None,
        track_ids: list[int] | None = None,
        spec: FilterSpec | None = None,
    ):
        """Return one feature column (+ predicted_class for grouping) for histogram/box/violin."""
        _validate_column_names([feature])
        where, params = self._where(_merge_spec(spec, scene=scene, track_ids=track_ids))
        sql = f'SELECT "{feature}", predicted_class, track_id FROM merged WHERE "{feature}" IS NOT NULL'
        if where:
            sql += f" AND {where}"
        return self._con.execute(sql, params).fetch_df()

    @_memoize_query
    def get_class_proportions(
        self,
        class_col: str = "predicted_class",
        x: str = "timepoint",
        scene: str | None = None,
        spec: FilterSpec | None = None,
    ):
        """Return per-X class fractions for the stacked-area plot.

        Columns: ``x``, ``class_col``, ``count``, ``fraction`` (fraction sums to
        ~1.0 within each X value).
        """
        _validate_column_names([class_col, x])
        where, params = self._where(_merge_spec(spec, scene=scene))
        sql = (
            f'SELECT "{x}" AS x, "{class_col}" AS category, COUNT(*) AS count, '
            f'COUNT(*) * 1.0 / SUM(COUNT(*)) OVER (PARTITION BY "{x}") AS fraction '
            f'FROM merged WHERE "{class_col}" IS NOT NULL'
        )
        if where:
            sql += f" AND {where}"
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

    def _centroid_axis_columns(self) -> dict[str, str]:
        """Map ``{'x','y','z'} -> column name`` for the centroid columns.

        Auto-detected by name: a column whose lowercased name contains
        ``centroid`` and a per-axis token (e.g. ``gpu_centroid_z_um_*`` -> ``z``).
        The axis token must be a standalone ``_<axis>_``/``_<axis>`` segment so a
        feature like ``..._zscore_...`` does not get mistaken for the ``z`` axis.
        Only the first match per axis is kept (deterministic by column order).
        """
        out: dict[str, str] = {}
        for col in self.all_columns():
            low = col.lower()
            if "centroid" in low:
                for axis in ("x", "y", "z"):
                    if axis in out:
                        continue
                    if re.search(rf"(?:^|_){axis}(?:_|$)", low):
                        out[axis] = col
        return out

    @_memoize_query
    def get_track_centroids_3d(
        self,
        scene: str | None = None,
        spec: FilterSpec | None = None,
        at_timepoint: int | None = None,
        trajectory: bool = False,
    ):
        """Per-track 3D centroid for the spatial scatter / nearest-neighbour search.

        Returns a DataFrame with columns ``track_id`` plus whichever of
        ``centroid_x``/``centroid_y``/``centroid_z`` were auto-detected (by name:
        contains ``centroid`` and an axis token, e.g. ``gpu_centroid_z_um_*``).

        When classification predictions exist, also returns a ``predicted_class``
        column so the 3D scatter can color by class (the most-common/modal class
        per track in the aggregated modes; the per-row value otherwise).

        Three mutually-exclusive modes select the row granularity:

        - **Mean (default)**: ``at_timepoint=None`` and ``trajectory=False`` —
          ONE row per track, the per-track MEAN centroid across timepoints
          (``GROUP BY track_id``). No ``timepoint`` column.
        - **At-timepoint**: ``at_timepoint`` set — ONE row per track at that
          single timepoint (the raw per-frame centroid). No ``timepoint`` column.
        - **Trajectory (F26)**: ``trajectory=True`` — ONE row per
          ``(track, timepoint)`` (the raw per-frame centroid, no ``GROUP BY`` and
          no single-timepoint restriction), INCLUDING the ``timepoint`` column and
          ordered by ``track_id, timepoint``. This is the frame
          :func:`bfs2.analytics.track_plots.build_scatter3d` needs to connect each
          track's centroids into a continuous path.

        ``track_id`` IS NULL rows (untracked objects) are excluded. Respects
        ``spec`` (and the back-compat ``scene`` kwarg). ``trajectory`` takes
        precedence over ``at_timepoint`` if both are given.
        """
        import pandas as pd

        axis_cols = self._centroid_axis_columns()
        if not axis_cols:
            return pd.DataFrame(columns=["track_id"])

        # Deterministic axis order; build per-axis output column names.
        axes = [a for a in ("x", "y", "z") if a in axis_cols]
        out_names = {a: f"centroid_{a}" for a in axes}

        merged_spec = _merge_spec(spec, scene=scene)
        where, params = self._where(merged_spec)
        clauses = ["track_id IS NOT NULL"]
        if where:
            clauses.append(where)
        if not trajectory and at_timepoint is not None:
            clauses.append("timepoint = ?")
            params = [*params, int(at_timepoint)]
        where_sql = " AND ".join(clauses)

        has_class = bool(self.sources.predictions_globs)
        # Aggregate (mean) only in the default mode; trajectory/at-timepoint
        # modes return raw per-frame rows.
        agg = "AVG" if (not trajectory and at_timepoint is None) else ""
        select_terms = ["track_id"]
        if trajectory:
            # The timepoint column is what lets build_scatter3d connect each
            # track's centroids into a path (one row per (track, timepoint)).
            select_terms.append("timepoint")
        for a in axes:
            src = axis_cols[a]
            _validate_column_names([src])
            if agg:
                select_terms.append(f'{agg}("{src}") AS {out_names[a]}')
            else:
                select_terms.append(f'"{src}" AS {out_names[a]}')
        if has_class:
            # Modal class across the track's timepoints (per-row value when at a
            # single timepoint / trajectory). mode() ignores NULLs, so
            # untracked-but-classified rows don't blank an otherwise-classified track.
            select_terms.append(
                "predicted_class AS predicted_class" if not agg else "mode(predicted_class) AS predicted_class"
            )
        select_sql = ", ".join(select_terms)

        sql = f"SELECT {select_sql} FROM merged WHERE {where_sql}"
        if trajectory:
            sql += " ORDER BY track_id, timepoint"
        elif not agg:
            sql += " ORDER BY track_id"
        else:
            sql += " GROUP BY track_id ORDER BY track_id"
        return self._con.execute(sql, params).fetch_df()

    def get_unselected_centroids_3d(
        self,
        exclude_ids,
        scene: str | None = None,
        spec: FilterSpec | None = None,
        at_timepoint: int | None = None,
        trajectory: bool = False,
    ):
        """3D centroids of the tracks NOT in ``exclude_ids`` (the grey context overlay).

        Same scene / class / numeric / timepoint filters as the selection (so the
        complement is drawn under the SAME constraints), but with the track-id
        filter dropped, then the explicitly-selected ids removed. Returns the same
        column shape as :meth:`get_track_centroids_3d`.
        """
        comp = _merge_spec(spec, scene=scene)
        comp = replace(comp, track_ids=())
        df = self.get_track_centroids_3d(spec=comp, at_timepoint=at_timepoint, trajectory=trajectory)
        if "track_id" not in getattr(df, "columns", []):
            return df
        excl = {int(t) for t in (exclude_ids or [])}
        return df[~df["track_id"].isin(excl)]

    def nearest_neighbor_tracks(
        self,
        track_id: int,
        k: int = 5,
        scene: str | None = None,
    ) -> list[int]:
        """Return the ``k`` spatially-nearest OTHER track ids.

        Distance is Euclidean between per-track MEAN centroids (from
        :meth:`get_track_centroids_3d`). The query track itself is excluded; up
        to ``k`` neighbours are returned, nearest first. Returns ``[]`` when the
        query track has no centroid or no other tracks exist.
        """
        import numpy as np

        df = self.get_track_centroids_3d(scene=scene)
        axis_cols = [c for c in ("centroid_x", "centroid_y", "centroid_z") if c in df.columns]
        if df.empty or not axis_cols:
            return []

        target = df[df["track_id"] == int(track_id)]
        if target.empty:
            return []
        others = df[df["track_id"] != int(track_id)].dropna(subset=axis_cols)
        if others.empty:
            return []

        origin = target[axis_cols].to_numpy(dtype=float)[0]
        coords = others[axis_cols].to_numpy(dtype=float)
        dist = np.sqrt(((coords - origin) ** 2).sum(axis=1))
        order = np.argsort(dist, kind="stable")
        track_ids = others["track_id"].to_numpy()
        return [int(track_ids[i]) for i in order[: max(0, int(k))]]

    def export_outlier_rows(
        self,
        outlier_col: str,
        factor: float,
        direction: str = "above",
        scene: str | None = None,
    ):
        """Return the track/timepoint rows flagged by the outlier rule (F16).

        Builds the same outlier predicate as :meth:`_where` (NOT inverted, so the
        returned rows are the ones flagged by the rule, e.g. ``col > factor *
        median`` for ``direction="above"``) and returns the
        ``track_id``/``timepoint``/``object_id``/``scene_key`` identity columns
        plus the discriminator ``value``. ``outlier_col`` may be the
        ``"__volume__"`` sentinel; it is resolved and validated.
        """
        resolved = self._resolve_outlier_col(outlier_col)
        if resolved is None:
            import pandas as pd

            return pd.DataFrame(columns=["track_id", "timepoint", "object_id", "scene_key", "value"])
        _validate_column_names([resolved])
        spec = FilterSpec(
            scene=scene,
            outlier_col=outlier_col,
            outlier_factor=factor,
            outlier_direction=direction,
        )
        where, params = self._where(spec)
        sql = (
            f'SELECT track_id, timepoint, object_id, scene_key, "{resolved}" AS value '
            f"FROM merged WHERE {where} ORDER BY value DESC"
        )
        return self._con.execute(sql, params).fetch_df()

    def short_tracks(self, min_len: int, scene: str | None = None):
        """Return ``track_id`` + ``length`` for tracks SHORTER than ``min_len`` (F16).

        Length is the timepoint count per track. ``scene`` scopes the count to a
        single scene (bound param). Ordered shortest first.
        """
        sql = "SELECT track_id, COUNT(*) AS length FROM merged WHERE track_id IS NOT NULL"
        params: list[object] = []
        if scene:
            sql += " AND scene_key = ?"
            params.append(norm_scene_value(scene))
        sql += " GROUP BY track_id HAVING COUNT(*) < ? ORDER BY length, track_id"
        params.append(int(min_len))
        return self._con.execute(sql, params).fetch_df()

    def tracks_in_zone(
        self,
        bounds: tuple[float, float, float, float, float, float] | dict,
        scene: str | None = None,
    ) -> list[int]:
        """Return track ids whose per-track MEAN centroid falls within ``bounds`` (F17).

        ``bounds`` is ``(xmin, xmax, ymin, ymax, zmin, zmax)`` (tuple) or a dict
        with those keys. A bound set to ``None`` is treated as unbounded on that
        side. Reuses the centroid-column detection from
        :meth:`get_track_centroids_3d`; tracks missing any present axis are
        excluded.
        """
        if isinstance(bounds, dict):
            keys = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")
            xmin, xmax, ymin, ymax, zmin, zmax = (bounds.get(k) for k in keys)
        else:
            xmin, xmax, ymin, ymax, zmin, zmax = bounds

        df = self.get_track_centroids_3d(scene=scene)
        if df.empty:
            return []

        axis_bounds = {
            "centroid_x": (xmin, xmax),
            "centroid_y": (ymin, ymax),
            "centroid_z": (zmin, zmax),
        }
        mask = None
        for col, (lo, hi) in axis_bounds.items():
            if col not in df.columns:
                continue
            col_mask = df[col].notna()
            if lo is not None:
                col_mask &= df[col] >= lo
            if hi is not None:
                col_mask &= df[col] <= hi
            mask = col_mask if mask is None else (mask & col_mask)
        if mask is None:
            return []
        return [int(t) for t in df.loc[mask, "track_id"].tolist()]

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
        # Re-discover with the SAME prediction selection so the recomputed
        # signature is comparable to this store's (a store built with a
        # non-default primary/extra classifier selection would otherwise always
        # read as stale).
        return discover_sources(
            sources.project_root,
            predictions_name=sources.predictions_name,
            extra_predictions_names=[s.name for s in sources.extra_predictions],
        ).mtime_signature
    paths = [
        *(Path(p) for p in sources.lut_globs),
        *(Path(p) for p in sources.tracking_stats_globs),
        *(Path(p) for p in sources.predictions_globs),
        *(Path(g) for s in sources.extra_predictions for g in s.globs),
    ]
    feat = sources.features_glob
    if feat and "*" not in feat:
        paths.append(Path(feat))
    elif feat:
        paths.extend(Path(feat).parent.glob("*.parquet"))
    return _glob_signature(paths)
