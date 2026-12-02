"""
Track data merge layer for the interactive Data Viewer.

Merges the per-object result artifacts a BFS2 project produces into a
single queryable table using DuckDB:

- **features** (``features/features.parquet`` or ``features.csv``): per-object,
  per-timepoint morphology/intensity/texture measurements.
- **tracking LUT** (``tracked/[<run>/]<scene>/object_id_to_track_id.csv``): maps
  ``(scene_id, timepoint, object_id) -> track_id`` (plus ``parent_id``).
- **tracking statistics** (``tracking_statistics.csv`` in the same run folder):
  per-(track, timepoint) tracking features (``displacement``,
  ``integrated_distance``, ``distance_traveled``, ``linearity``, ``lifetime``,
  ``final_age``, ``trajectory_x/y/z``, ``area``, ``volume_ratio_to_median``,
  ``parent_object_number``). Joined like the LUT/predictions, but its feature
  columns are exposed with a ``trk_`` prefix (see below). Only the joined LUT's
  own run contributes statistics (:func:`_runs_per_scene`).
- **classification predictions** (``*predictions*.csv``): per-object
  ``predicted_class`` (+ ``confidence``).

The merge is a LEFT JOIN of features against the LUT, tracking stats, and
predictions. The join key is ``(scene_id, object_id, timepoint)``.
``timepoint`` MUST be part of the key: ``object_id`` is the per-frame
segmented label id and repeats at every timepoint, so ``(scene_id,
object_id)`` alone fans out across frames. A features table with no
``timepoint`` (a single-timepoint plate) is not joined to tracking, its
predictions join on ``(scene_id, object_id)``, and the merged table carries a
NULL ``timepoint``.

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

import csv
import functools
import inspect
import logging
import os
import re
import threading
import time
import weakref
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path

from bfs2.segmentation.structure_segmentation import is_structure_tracked_path
from bfs2.utils.folder_naming import prefer_main_features_tables

from . import store_cache
from .store_embedding import StoreEmbeddingMixin
from .store_filters import (
    TRACK_SCOPE_COLUMNS,
    FilterSpec,
    StoreFiltersMixin,
    _merge_spec,
    _q,
    outlier_rows_spec,
    spec_scene,
    without_track_ids,
)
from .store_queries import StoreQueriesMixin
from .workspace import SCENE_SEPARATOR

logger = logging.getLogger(__name__)

# PERF: cap on the per-store query result cache (cleared wholesale when full). The
# Data Viewer re-fires every panel's figure callback on a panel add / filter change,
# and they re-query the SAME scene/filter data — caching the result makes the 2nd..Nth
# call instant. The cache lives on the store INSTANCE, and a classifier change builds
# a FRESH store, so it never serves stale data across a re-merge.
_QUERY_CACHE_MAX = 512

# Grouping columns every get_feature_distribution frame carries beside the feature.
DISTRIBUTION_GROUP_COLUMNS = ("predicted_class", "track_id", "scene_key")


def _freeze(obj):
    """Recursively turn an argument into a hashable key (list/dict/set/dataclass → tuple)."""
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze(x) for x in obj)
    if isinstance(obj, dict):
        return tuple(sorted((k, _freeze(v)) for k, v in obj.items()))
    if isinstance(obj, set):
        return tuple(sorted(_freeze(x) for x in obj))
    if is_dataclass(obj) and not isinstance(obj, type):
        return (type(obj).__name__, tuple((f.name, _freeze(getattr(obj, f.name))) for f in fields(obj)))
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


def _normalize_spec(spec: FilterSpec | None) -> FilterSpec:
    """Canonical form of a filter for the query memo key (never passed to a query).

    Specs that :meth:`TrackDataStore._where` turns into the same rows normalize to the
    same value: ``None`` is the empty spec, the scene is reduced to its ``S<number>``
    token (``Position_S0`` == ``S0``, ``""`` == ``None``), and the ``IN``-list fields
    (track ids, classes) and the ANDed numeric ranges become sorted, de-duplicated
    tuples. Raises ``TypeError``/``ValueError`` on a malformed spec; the memo then
    runs the query uncached.
    """
    spec = spec if spec is not None else FilterSpec()
    tp_range = None
    if spec.timepoint_range is not None:
        lo, hi = spec.timepoint_range  # a list (unhashable) becomes a tuple here
        tp_range = (lo, hi)
    conf_range = None
    if spec.confidence_range is not None:
        lo, hi = spec.confidence_range
        conf_range = (lo, hi)
    return replace(
        spec,
        scene=norm_scene_value(spec.scene) if spec.scene else None,
        track_ids=tuple(sorted({int(t) for t in spec.track_ids})),
        classes=tuple(sorted({str(c) for c in spec.classes})),
        numeric_ranges=tuple(sorted(set(spec.numeric_ranges), key=lambda r: (str(r[0]), float(r[1]), float(r[2])))),
        timepoint_range=tp_range,
        confidence_range=conf_range,
    )


def _query_key(sig: inspect.Signature, fold: tuple[str, ...], args: tuple, kwargs: dict) -> tuple:
    """Memo key for one call: arguments bound BY NAME, filters normalized.

    Positional and keyword spellings of a call (and omitted defaults) give the same
    key. ``spec`` goes through :func:`_normalize_spec`; for a method that only ever
    uses ``_merge_spec(spec, scene=scene[, track_ids=track_ids])`` the names in
    ``fold`` are first merged into it, so ``scene="S0"`` and
    ``spec=FilterSpec(scene="S0")`` share an entry. An unfolded ``scene`` is reduced
    to its ``S<number>`` token and unfolded ``track_ids`` to a sorted unique tuple
    (every query using them filters with ``IN`` and orders by ``track_id``).
    """
    bound = sig.bind(None, *args, **kwargs)
    bound.apply_defaults()
    params = dict(bound.arguments)
    params.pop(next(iter(sig.parameters)))  # self
    if "spec" in params:
        folded = {name: params.pop(name) for name in fold}
        params["spec"] = _normalize_spec(_merge_spec(params["spec"], **folded))
    if "scene" in params:
        params["scene"] = norm_scene_value(params["scene"]) if params["scene"] else None
    if params.get("track_ids") is not None:
        params["track_ids"] = tuple(sorted({int(t) for t in params["track_ids"]}))
    return tuple((name, _freeze(value)) for name, value in params.items())


def _memoize_query(method=None, *, fold: tuple[str, ...] = ()):
    """Memoize a READ-ONLY store query on the instance's ``_query_cache`` (see above).

    The key is the method name + the normalized arguments from :func:`_query_key`, so
    the KPI cards, main chart, panels and table share one result for one filter state
    however each call site spells it. ``fold`` names the arguments the method merges
    into its spec (``_merge_spec``); only list a name the method uses for nothing
    else. Unhashable or malformed arguments fall back to an uncached call. The cached
    value is COPY-returned so mutation by a figure builder can't poison it.
    """
    if method is None:
        return functools.partial(_memoize_query, fold=fold)
    sig = inspect.signature(method)
    if fold and not {"spec", *fold} <= set(sig.parameters):
        raise TypeError(
            f"_memoize_query(fold={fold!r}) needs a 'spec' parameter and each folded name on {method.__name__}"
        )

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        try:
            key = (method.__name__, _query_key(sig, fold, args, kwargs))
            hash(key)
        except (TypeError, ValueError):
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
    "TrackingRun",
    "discover_sources",
    "list_prediction_sources",
    "list_tracking_runs",
    "norm_scene_value",
    "sanitize_run_suffix",
    "scene_to_napari_position",
    "tracking_runs_from_files",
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

# A scene token is an ``S<digits>`` run delimited on both sides (start/end of the name
# or a non-alphanumeric character), and the LAST one wins: a stem that carries an
# earlier ``S<digits>`` run (``Lattice_AICS61_H2B_S3``) still maps to its scene, as do
# folder names with a suffix after it (``<stem>_S0_C1``, ``<stem>_S0_BASELINE_r25``).
# A name with no delimited token falls back to its last ``S<digits>`` run anywhere.
_SCENE_TOKEN_RE = re.compile(r"(?:^|[^A-Za-z0-9])(S\d+)(?=$|[^A-Za-z0-9])")
_SCENE_ANY_RE = re.compile(r"S\d+")
# The same two rules for DuckDB (RE2 has no lookbehind; the greedy ``^.*`` makes
# regexp_extract return the LAST match instead of the first).
_SCENE_TOKEN_SQL = "^.*(?:^|[^A-Za-z0-9])(S[0-9]+)(?:[^A-Za-z0-9]|$)"
_SCENE_ANY_SQL = "^.*(S[0-9]+)"
_NATURAL_SPLIT_RE = re.compile(r"(\d+)")
# Cap on distinct values for a string column to be offered as a colour/group
# option. Scene and Metadata_* columns are exempt (see _is_grouping_column): a
# plate's scenes and wells ARE the groups, however many there are.
_MAX_CATEGORY_CARDINALITY = 50
_SCENE_COLUMNS = ("scene_id", "scene", "position")
_LUT_NAME = "object_id_to_track_id.csv"
_TRACKING_STATS_NAME = "tracking_statistics.csv"

# Sentinel for FilterSpec.outlier_col meaning "use the volume column" (F14).
VOLUME_SENTINEL = "__volume__"
# Substring identifying the µm³ volume discriminator column (F14).
_VOLUME_SUBSTR = "gpu_volume_um3"
# Substring identifying a 2-D table's µm² area: the outlier rule's size when there is no volume.
_AREA_SUBSTR = "gpu_area_um2"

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

    ``Position_S0`` -> ``S0``; ``S3`` -> ``S3``; ``Lattice_AICS61_H2B_S3`` -> ``S3``
    (the last delimited token, not the ``S61`` inside ``AICS61``). Falls back to
    the last ``S<number>`` run anywhere, then to the raw value when there is none
    (so non-standard scene names still join to themselves rather than collapsing
    to a shared empty key). :func:`_norm_scene_sql` is the SQL twin.

    A multi-project composite ``<dataset_id>::<scene>`` keeps its dataset
    (``L3::Position_S0`` -> ``L3::S0``): the query memo keys on this value, and
    the same scene of two projects must not share a cached result.
    """
    if value is None:
        return ""
    text = str(value)
    dataset, sep, scene = text.partition("::")
    if sep:
        return f"{dataset}{sep}{norm_scene_value(scene)}"
    tokens = _SCENE_TOKEN_RE.findall(text) or _SCENE_ANY_RE.findall(text)
    return tokens[-1] if tokens else text


def _natural_key(value: str) -> tuple[tuple[int | str, ...], str]:
    """Sort key ordering embedded numbers by value: ``S0, S1, S2, S10`` (not ``S0, S1, S10``).

    ``re.split`` with a capture group alternates text and digit runs, so element
    ``i`` is always text for even ``i`` and a number for odd ``i`` and two keys
    never compare an int with a str. The raw value breaks ties (``S01`` vs ``S1``).
    """
    parts = _NATURAL_SPLIT_RE.split(value)
    return tuple(int(p) if i % 2 else p.lower() for i, p in enumerate(parts)), value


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

    Mirrors :func:`norm_scene_value`: the last delimited ``S<number>`` token, else
    the last ``S<number>`` run, else the raw column value (so unusual scene names
    join to themselves).
    """
    return (
        f"COALESCE(NULLIF(regexp_extract({col}, '{_SCENE_TOKEN_SQL}', 1), ''), "
        f"NULLIF(regexp_extract({col}, '{_SCENE_ANY_SQL}', 1), ''), CAST({col} AS VARCHAR))"
    )


def _is_grouping_column(col: str) -> bool:
    """True for the scene and plate-metadata columns, which are offered uncapped."""
    return col == "scene_key" or col in _SCENE_COLUMNS or col.startswith("Metadata_")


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
class TrackingRun:
    """One tracking output folder under ``tracked/`` (decision D4).

    Tracking writes each position's ``object_id_to_track_id.csv`` and
    ``tracking_statistics.csv`` into a folder named after the position
    (``<stem>_S0``, ``<stem>_S0_C1``), so a re-run, a parameter sweep or a copied
    experiment (``<stem>_S0_BASELINE_r25``, ``sweep/<stem>_S0``) is ANOTHER folder
    for the same scene. ``name`` is the folder relative to ``tracked/`` (what a run
    picker shows and :func:`discover_sources` ``tracking_run`` matches);
    ``scene_key`` is the scene the run describes (:func:`_run_scene_key`: the folder
    name's ``S<n>`` token, else the scene its files name);
    ``lut``/``stats`` are the two files' paths (``None`` when absent); ``mtime`` is
    the LUT's modification time (the stats file's when there is no LUT).
    """

    name: str
    scene_key: str
    lut: str | None
    stats: str | None
    mtime: float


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

    ``lut_globs``/``tracking_stats_globs`` hold ONE tracking run per scene: unioning
    every run's LUT joined each object once per run (the lattice copy merged 645,080
    rows for 80,023 objects). ``tracking_runs`` lists every run found (for a picker)
    and ``tracking_run`` records the selection :func:`discover_sources` was given
    (``None`` = newest run per scene).

    ``plate_map_path`` / ``metadata_overrides_path`` are the project's
    ``.data_viewer/plate_map.csv`` and ``.data_viewer/metadata_overrides.csv`` when
    they exist, ``batch_metadata_path`` the features stage's
    ``features/batch_metadata.csv`` when it exists, and ``metadata_filelists`` the
    ``paths_csv/*.csv`` file lists the metadata harvest reads; the store joins all of
    it as per-scene ``Metadata_*`` columns (:mod:`bfs2.analytics.scene_metadata`).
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
    tracking_run: str | None = None
    tracking_runs: tuple[TrackingRun, ...] = ()
    plate_map_path: str | None = None
    metadata_overrides_path: str | None = None
    metadata_filelists: tuple[str, ...] = ()
    batch_metadata_path: str | None = None

    @property
    def has_features(self) -> bool:
        return bool(self.features_glob)

    @property
    def metadata_files(self) -> tuple[str, ...]:
        """Every per-scene metadata input: plate map, overrides, the features stage's table, then the file lists."""
        named = tuple(p for p in (self.plate_map_path, self.metadata_overrides_path, self.batch_metadata_path) if p)
        return (*named, *self.metadata_filelists)

    @property
    def active_tracking_runs(self) -> tuple[str, ...]:
        """Names of the tracking runs whose LUT the merge joins (one per tracked scene)."""
        selected = set(self.lut_globs)
        return tuple(run.name for run in self.tracking_runs if run.lut in selected)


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


def list_tracking_runs(project_root: str | Path) -> list[TrackingRun]:
    """List every tracking output folder under ``tracked/``, per scene newest first (D4).

    A run is a folder holding ``object_id_to_track_id.csv`` and/or
    ``tracking_statistics.csv`` (see :class:`TrackingRun`). The nesting varies --
    ``tracked/<scene>/``, ``tracked/<chain>_tracked/<scene>/``, a sweep folder one
    level deeper -- so the scan is a scoped rglob of ``tracked/`` (never a
    whole-project rglob). Structure (organelle) tracking folders are skipped: their
    LUTs share the nuclei ``(scene_id, timepoint, object_id)`` keys and would give
    nuclei rows organelle track ids. Sorted by natural scene order, then newest
    first, then name.
    """
    tracked_dir = Path(project_root) / "tracked"
    if not tracked_dir.exists():
        return []
    found = {
        name: [p for p in tracked_dir.rglob(name) if not is_structure_tracked_path(p)]
        for name in (_LUT_NAME, _TRACKING_STATS_NAME)
    }
    return tracking_runs_from_files(found[_LUT_NAME], found[_TRACKING_STATS_NAME], tracked_dir)


def tracking_runs_from_files(
    luts: Sequence[str | Path], stats: Sequence[str | Path], tracked_dir: str | Path | None = None
) -> list[TrackingRun]:
    """Group LUT and tracking-statistics files into one :class:`TrackingRun` per folder (D4).

    A path given as a string is kept verbatim in ``lut``/``stats``; a :class:`~pathlib.Path`
    is stored in its POSIX form. ``name`` is the folder relative to ``tracked_dir``, or the
    folder's full path when it is not under it. Sorted like :func:`list_tracking_runs`.
    """
    folders: dict[Path, dict[str, str]] = {}
    for kind, paths in (("lut", luts), ("stats", stats)):
        for path in paths:
            text = path if isinstance(path, str) else path.as_posix()
            folders.setdefault(Path(text).parent, {})[kind] = text
    base = Path(tracked_dir) if tracked_dir is not None else None
    runs: list[TrackingRun] = []
    for folder, files in folders.items():
        lut, stats_file = files.get("lut"), files.get("stats")
        timed = lut or stats_file
        try:
            mtime = Path(timed).stat().st_mtime if timed is not None else 0.0
        except OSError:
            mtime = 0.0
        name = folder.as_posix()
        if base is not None and folder.is_relative_to(base):
            name = folder.relative_to(base).as_posix()
        runs.append(
            TrackingRun(
                name=name,
                scene_key=_run_scene_key(folder, lut, stats_file),
                lut=lut,
                stats=stats_file,
                mtime=mtime,
            )
        )
    runs.sort(key=lambda r: (_natural_key(r.scene_key), -r.mtime, r.name))
    return runs


def _run_scene_key(folder: Path, lut: str | None, stats: str | None) -> str:
    """The scene a tracking run folder describes: what its files are joined on (D4).

    The folder name's ``S<n>`` token when it has one (``<stem>_S0_C1`` -> ``S0``; the
    files are not opened). Otherwise the name is not a scene: a position with no ``S``
    token is written as ``<pos>_<channel>`` (``Pos1_C1``, ``Pos1_C2``), so the scene is
    the one the LUT names (``Pos1``, the value the store joins it on), else the one
    the statistics file names, else the folder name itself.
    """
    if _SCENE_ANY_RE.search(folder.name):
        return norm_scene_value(folder.name)
    for path in (lut, stats):
        scene = _csv_scene_value(Path(path)) if path else None
        if scene:
            return norm_scene_value(scene)
    return folder.name


def _csv_scene_value(path: Path) -> str | None:
    """The first row's scene (``scene_id``, ``scene`` or ``position``) in a tracking CSV, or ``None``."""
    try:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            row = next(reader, None)
    except (OSError, UnicodeDecodeError, csv.Error):
        return None
    if row is None:
        return None
    column = next((c for c in _SCENE_COLUMNS if c in row), None)
    value = (row.get(column) or "").strip() if column else ""
    return value or None


@dataclass(frozen=True)
class _SceneRuns:
    """The runs one scene takes its tracking from (:func:`_runs_per_scene`).

    ``lut`` is the run whose LUT joins; ``stats`` the run whose statistics join (the
    LUT's own run, or with no LUT anywhere the newest run that has statistics);
    ``refused`` a run whose statistics were passed over because ``lut``'s folder has none.
    """

    lut: TrackingRun | None
    stats: TrackingRun | None
    refused: TrackingRun | None = None


def _runs_per_scene(runs: Sequence[TrackingRun], tracking_run: str | None) -> dict[str, _SceneRuns]:
    """Pick each scene's tracking run (D4), keyed by scene in ``runs``' order.

    ``tracking_run`` narrows each scene's candidates to that folder or the folders
    under it (``Raw_3d_flows_tracked/sweep`` selects ``sweep/<stem>_S0``); a scene
    with no match keeps all of its runs, so an unknown name falls back to the
    newest run, like ``predictions_name``. The LUT comes from the newest candidate
    that has one, and the statistics and lineage only ever from that same folder:
    another run's statistics describe ITS tracks, which share no ids with the joined
    ones. A scene with no LUT in any run takes the newest statistics (one run, so
    nothing to contradict).
    """
    by_scene: dict[str, list[TrackingRun]] = {}
    for run in runs:  # already newest first within a scene
        by_scene.setdefault(run.scene_key, []).append(run)
    picked: dict[str, _SceneRuns] = {}
    for scene, candidates in by_scene.items():
        if tracking_run:
            named = [r for r in candidates if r.name == tracking_run or r.name.startswith(f"{tracking_run}/")]
            candidates = named or candidates
        lut_run = next((r for r in candidates if r.lut), None)
        newest_stats = next((r for r in candidates if r.stats), None)
        if lut_run is None:
            picked[scene] = _SceneRuns(lut=None, stats=newest_stats)
        elif lut_run.stats:
            picked[scene] = _SceneRuns(lut=lut_run, stats=lut_run)
        else:
            picked[scene] = _SceneRuns(lut=lut_run, stats=None, refused=newest_stats)
    return picked


def _select_tracking_runs(runs: Sequence[TrackingRun], tracking_run: str | None) -> tuple[list[str], list[str]]:
    """Pick ONE run per scene (:func:`_runs_per_scene`) and return its ``(lut_paths, stats_paths)``.

    A scene whose LUT folder has no statistics while another run of it does gets no
    statistics, and the reason is logged (its ``trk_*`` columns stay empty).
    """
    luts: list[str] = []
    stats: list[str] = []
    refused: list[str] = []
    for scene, picked in _runs_per_scene(runs, tracking_run).items():
        if picked.lut is not None and picked.lut.lut:
            luts.append(picked.lut.lut)
        if picked.stats is not None and picked.stats.stats:
            stats.append(picked.stats.stats)
        if picked.lut is not None and picked.refused is not None:
            refused.append(f"{scene} joins '{picked.lut.name}', not '{picked.refused.name}'")
    if refused:
        logger.warning(
            "Data Viewer: %d scene(s) join a tracking run that wrote no %s, so their trk_* columns stay empty; "
            "another run's statistics describe that run's tracks, not the joined track ids: %s%s",
            len(refused),
            _TRACKING_STATS_NAME,
            "; ".join(refused[:10]),
            " ..." if len(refused) > 10 else "",
        )
    return sorted(luts), sorted(stats)


# The tracking runs and run selection of the latest store built over each project in this
# process (:func:`store_tracking_runs`), keyed by :func:`_root_key`.
_STORE_TRACKING_RUNS: dict[str, tuple[tuple[TrackingRun, ...], str | None]] = {}


def _root_key(project_root: str | Path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(project_root)))


def _record_store_tracking_runs(sources: DataSources) -> None:
    """Remember the runs a store just built over ``sources.project_root`` joins (see :func:`store_tracking_runs`)."""
    if not sources.project_root:
        return
    key = _root_key(sources.project_root)
    if sources.tracking_runs:
        _STORE_TRACKING_RUNS[key] = (sources.tracking_runs, sources.tracking_run)
    else:
        _STORE_TRACKING_RUNS.pop(key, None)


def store_tracking_runs(project_root: str | Path) -> tuple[tuple[TrackingRun, ...], str | None] | None:
    """The tracking runs and run selection of the latest store built over ``project_root`` in this process.

    ``None`` when no store over it (with any tracking run) was built here. The lineage
    (:func:`bfs2.analytics.lineage.resolve_lineage_json`) and the true-IoU masks follow
    these, so they number the tracks the store joined: the old run until a store is
    rebuilt over a newer one, that run after.
    """
    return _STORE_TRACKING_RUNS.get(_root_key(project_root))


def joined_runs_per_scene(project_root: str | Path) -> dict[str, _SceneRuns]:
    """Each scene's runs (:func:`_runs_per_scene`) as the latest store over ``project_root`` joined them.

    With no such store in this process, the runs on disk with no run selection (what
    :func:`discover_sources` would join).
    """
    recorded = store_tracking_runs(project_root)
    if recorded is None:
        return _runs_per_scene(list_tracking_runs(project_root), None)
    return _runs_per_scene(*recorded)


def discover_sources(
    project_root: str | Path,
    *,
    predictions_name: str | None = None,
    extra_predictions_names: list[str] | tuple[str, ...] | None = None,
    tracking_run: str | None = None,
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

    Tracking contributes ONE run per scene (D4): ``tracking_run`` names a
    :class:`TrackingRun` folder (or a folder above several, see
    :func:`_select_tracking_runs`); ``None`` takes each scene's newest run. Every
    run found is listed in ``DataSources.tracking_runs``.

    The per-scene metadata inputs (plate map, overrides, file lists; see
    :func:`bfs2.analytics.scene_metadata.metadata_inputs`) are part of the mtime
    signature, so editing a plate map makes a built store stale.
    """
    # Imported here: scene_metadata loads pandas, which this module's many
    # norm_scene_value-only importers (napari ipc, zarr loaders) do not need.
    from . import scene_metadata

    root = Path(project_root)
    features_glob, is_parquet, feature_files = _resolve_features(root)
    runs = list_tracking_runs(root)
    lut_globs, trk_stat_globs = _select_tracking_runs(runs, tracking_run)
    pred_files, primary_name = _resolve_predictions(root, predictions_name)

    extra = _resolve_extra_predictions(root, primary_name, extra_predictions_names)
    extra_files = [Path(g) for src in extra for g in src.globs]
    metadata = scene_metadata.metadata_inputs(root)

    tracking_files = [Path(p) for p in (*lut_globs, *trk_stat_globs)]
    sig = _glob_signature([*feature_files, *tracking_files, *pred_files, *extra_files, *metadata.files])
    return DataSources(
        features_glob=features_glob,
        features_is_parquet=is_parquet,
        lut_globs=lut_globs,
        tracking_stats_globs=trk_stat_globs,
        predictions_globs=[p.as_posix() for p in pred_files],
        predictions_name=primary_name,
        extra_predictions=extra,
        mtime_signature=sig,
        project_root=root.as_posix(),
        tracking_run=tracking_run,
        tracking_runs=tuple(runs),
        plate_map_path=metadata.plate_map.as_posix() if metadata.plate_map else None,
        metadata_overrides_path=metadata.overrides.as_posix() if metadata.overrides else None,
        metadata_filelists=tuple(p.as_posix() for p in metadata.filelists),
        batch_metadata_path=metadata.batch_metadata.as_posix() if metadata.batch_metadata else None,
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


def _read_csv_list(globs: list[str], *, filename: str | None = None) -> str:
    """DuckDB scan expression for a list of CSV files (union by name).

    ``filename`` names a column holding each row's file path, exactly as given in ``globs``.
    """
    safe = ", ".join("'" + g.replace("'", "''") + "'" for g in globs)
    file_column = f", filename='{filename}'" if filename else ""
    return f"read_csv_auto([{safe}], union_by_name=true{file_column})"


class TrackDataStore(StoreFiltersMixin, StoreQueriesMixin, StoreEmbeddingMixin):
    """DuckDB-backed merged view of features + tracking + classification.

    A single ``merged`` table is created on construction; query methods select
    filtered slices (never the full table). Holds one connection for the
    lifetime of the store (the Dash subprocess keeps it as a module global).

    With ``use_cache`` (the default) the merged table is persisted under
    ``<project>/.data_viewer/cache/`` and a later store over unchanged inputs makes
    ``merged`` a VIEW over that parquet instead of rebuilding it (see
    :mod:`bfs2.analytics.store_cache`). The first build writes the cache on a
    background thread, so it costs no more than an uncached open.
    """

    def __init__(self, sources: DataSources, *, use_cache: bool = True) -> None:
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
        self._has_timepoint = False
        self._feature_cols: list[str] = []
        self._last_trk_join = ""
        # PERF: per-instance cache of read-only query results (see _memoize_query).
        self._query_cache: dict = {}
        # Persistent merged-table cache. A running background write owns the
        # connection until it finishes, so close() defers to it (_cache_lock).
        self._cache_release: weakref.finalize | None = None
        self._cache_writer: threading.Thread | None = None
        self._cache_lock = threading.Lock()
        self._cache_writing = False
        self._close_requested = False

        t0 = time.perf_counter()
        entry = store_cache.cache_entry(sources, fingerprint=_merge_code_fingerprint()) if use_cache else None
        if entry is not None and store_cache.open_cached(self._con, entry):
            self._cache_release = weakref.finalize(self, store_cache.release, entry.parquet_path)
            logger.info(
                "Data Viewer store opened from cache %s in %.2f s", entry.parquet_path, time.perf_counter() - t0
            )
            _record_store_tracking_runs(sources)
            return
        self._build_view()
        _record_store_tracking_runs(sources)
        build_s = time.perf_counter() - t0
        logger.info("Data Viewer store built in %.2f s (%s)", build_s, sources.project_root or sources.features_glob)
        if entry is None:
            return
        if entry.racy_reason:
            logger.info("Data Viewer store cache not written: %s", entry.racy_reason)
            return
        self._start_cache_write(entry, build_s)

    def _start_cache_write(self, entry: store_cache.CacheEntry, build_seconds: float) -> None:
        """Write the merged table to the persistent cache on a background thread.

        The thread queries through its own cursor and is not a daemon, so a viewer
        closed mid-write still finishes the file (a killed process leaves only a
        temp file, removed by a later write).
        """
        cursor = self._con.cursor()
        self._cache_writing = True

        def _write() -> None:
            try:
                store_cache.write_cache(cursor, entry, build_seconds=build_seconds)
            except Exception:  # pragma: no cover - write_cache logs and swallows expected failures
                logger.exception("Data Viewer store cache write failed")
            finally:
                cursor.close()
                with self._cache_lock:
                    self._cache_writing = False
                    close_now = self._close_requested
                if close_now:
                    self._con.close()

        self._cache_writer = threading.Thread(target=_write, name="bfs-dv-store-cache", daemon=False)
        self._cache_writer.start()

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
        t0 = time.perf_counter()
        cols = self._features_columns()
        t_describe = time.perf_counter() - t0
        # Scene column may be named scene_id, scene, or position depending on stage.
        self._scene_col = next((c for c in ("scene_id", "scene", "position") if c in cols), "")
        # A single-timepoint table (a Cell Painting plate) often has no timepoint column:
        # the predictions then join on scene and object id alone, and merged carries a
        # NULL timepoint (like the track and class placeholders), since every query may
        # name it -- dataset_traits failed without it and the viewer could not open.
        self._has_timepoint = "timepoint" in cols
        self._feature_cols = [c for c in cols if c not in _RESERVED_FEATURE_COLS]

        features_expr = _read_expr(self.sources.features_glob, self.sources.features_is_parquet)
        select_cols = ", ".join(f"f.{_q(c)}" for c in self._feature_cols)
        if not self._has_timepoint:
            select_cols += ", CAST(NULL AS BIGINT) AS timepoint"
        f_scene_ref = f'f."{self._scene_col}"' if self._scene_col else ""
        scene_select = f"{_norm_scene_sql(f_scene_ref)} AS scene_key" if self._scene_col else "'' AS scene_key"

        join_clauses = ""
        track_select = "CAST(NULL AS BIGINT) AS track_id, CAST(NULL AS BIGINT) AS parent_id"
        trk_select = ""
        class_select = "CAST(NULL AS VARCHAR) AS predicted_class, CAST(NULL AS DOUBLE) AS confidence"

        if not self._has_timepoint and (self.sources.lut_globs or self.sources.tracking_stats_globs):
            # Tracking rows are per frame and an object id repeats in every frame, so without
            # a timepoint the join would repeat each feature row once per tracked frame.
            logger.warning(
                "Data Viewer store: the features table has no timepoint column, so the tracking results "
                "(%d LUT and %d tracking-statistics file(s)) are not joined.",
                len(self.sources.lut_globs),
                len(self.sources.tracking_stats_globs),
            )
        elif self.sources.lut_globs:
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

        if self.sources.tracking_stats_globs and self._has_timepoint:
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
                tp_select, tp_match = self._timepoint_key(pred_cols, "p")
                # Deduplicate to at most one row per (scene_key, object_id, timepoint)
                # so the LEFT JOIN can't fan out the feature rows when the selected
                # run carries duplicate keys (mirrors the extra-source joins, F40).
                pred_dedup = (
                    f"SELECT * FROM (SELECT predicted_class, {conf_select} AS confidence, "
                    f"{sub_scene} AS __scene_key, "
                    f"TRY_CAST(object_id AS BIGINT) AS __object_id, "
                    f"{tp_select} AS __timepoint "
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
                    f"ON TRY_CAST(f.object_id AS BIGINT) = p.__object_id {tp_match}{pred_scene_join}"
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
        t1 = time.perf_counter()
        base_select = (
            f"SELECT {select_cols}, {scene_select}, {track_select}, {class_select}"
            f"{trk_select_sql}{extra_select_sql} "
            f"FROM {features_expr} f{join_clauses}"
        )
        self._con.execute(f"CREATE OR REPLACE TABLE merged AS {base_select}")
        logger.info(
            "Data Viewer store build: features DESCRIBE %.2f s (%d columns), join + CREATE TABLE merged %.2f s "
            "(%d LUT, %d tracking-stat, %d prediction file(s), %d extra run(s))",
            t_describe,
            len(cols),
            time.perf_counter() - t1,
            len(self.sources.lut_globs),
            len(self.sources.tracking_stats_globs),
            len(self.sources.predictions_globs),
            len(self.sources.extra_predictions),
        )
        self._join_scene_metadata(base_select, features_expr)

    def _join_scene_metadata(self, base_select: str, features_expr: str) -> None:
        """Join the per-scene metadata (:mod:`bfs2.analytics.scene_metadata`) onto ``merged``.

        ``merged`` has just been created as a TABLE from ``base_select``. Its
        ``Metadata_*`` columns become VARCHAR (decision D6) and the metadata columns are
        added and filled per raw scene, in place: the table keeps its rows, its column
        order and its speed (a view over a wide table costs every query a re-bind).

        :func:`bfs2.analytics.multi_store.project_select_sql` records the CREATE
        statements without running them, so ``merged`` does not exist afterwards. Then
        the scene ids come from the features table itself and the last statement is
        one self-contained SELECT over ``base_select`` with the metadata inline, which
        the multi-project store runs for this project.
        """
        from . import scene_metadata  # see discover_sources

        con = self._con
        created = con.execute("SELECT COUNT(*) FROM duckdb_tables() WHERE table_name = 'merged'").fetchone()
        recorded = not created or not created[0]
        t0 = time.perf_counter()
        source = f"({base_select})" if recorded else "merged"
        types = {str(r[0]): str(r[1]) for r in con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()}
        meta: scene_metadata.SceneMetadata | None = None
        if self._scene_col:
            scene = f'"{self._scene_col}"'
            scenes_from = f"{features_expr} f" if recorded else "merged"
            rows = con.execute(f"SELECT DISTINCT CAST({scene} AS VARCHAR) FROM {scenes_from} WHERE {scene} IS NOT NULL")
            meta = scene_metadata.load_scene_metadata(
                [r[0] for r in rows.fetchall()],
                project_root=self.sources.project_root or None,
                features_file=self.sources.features_glob,
                plate_map=self.sources.plate_map_path,
                overrides=self.sources.metadata_overrides_path,
            )
        metadata_columns = [] if meta is None or meta.empty else meta.columns
        if not metadata_columns and not scene_metadata.needs_text_cast(types):
            return
        if meta is not None:
            variants = scene_metadata.case_variants(metadata_columns, types)
            if variants:
                logger.warning(
                    "Data Viewer store: the features table spells the per-scene metadata column(s) %s otherwise; "
                    "DuckDB column names ignore case, so their values join into the table's own column (a plate "
                    "map or override value replaces it, a harvested one fills its blanks). Rename the column to "
                    "the metadata spelling to keep one name across projects.",
                    [f"{c} as {own}" for c, own in variants.items()],
                )
            replaced = [c for c in metadata_columns if (c in types or c in variants) and bool(meta.stated[c].any())]
            if replaced:
                logger.info(
                    "Data Viewer store: the plate map / metadata overrides replace the features table's %s "
                    "wherever they state a value",
                    replaced,
                )
        if recorded:
            relation = scene_metadata.metadata_values_sql(meta) if meta is not None and metadata_columns else None
            select = scene_metadata.merged_select_sql(
                source,
                list(types),
                metadata_table=relation,
                metadata_columns=metadata_columns,
                scene_column=self._scene_col,
            )
            con.execute(f"CREATE OR REPLACE TABLE merged AS {select}")
            return
        relation = "__dv_scene_metadata" if meta is not None and metadata_columns else None
        if meta is not None and relation:
            con.register("__dv_scene_metadata_df", meta.relation())
            try:
                con.execute(f"CREATE OR REPLACE TEMP TABLE {relation} AS SELECT * FROM __dv_scene_metadata_df")
            finally:
                con.unregister("__dv_scene_metadata_df")
        for statement in scene_metadata.metadata_update_sql(
            "merged", types, metadata_table=relation, metadata_columns=metadata_columns, scene_column=self._scene_col
        ):
            con.execute(statement)
        if relation:
            con.execute(f"DROP TABLE {relation}")
        logger.info(
            "Data Viewer store: per-scene metadata %s for %d scene(s) in %.2f s",
            metadata_columns or "(none; Metadata_* read as text)",
            0 if meta is None else len(meta.frame),
            time.perf_counter() - t0,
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
            tp_select, tp_match = self._timepoint_key(cols, alias)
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
                f"{tp_select} AS __timepoint "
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
                f"ON TRY_CAST(f.object_id AS BIGINT) = {alias}.__object_id {tp_match}{scene_match}"
            )
            class_col = f"{PER_RUN_CLASS_PREFIX}{src.suffix}"
            conf_col = f"{PER_RUN_CONF_PREFIX}{src.suffix}"
            select_terms.append(f'{alias}.predicted_class AS "{class_col}"')
            select_terms.append(f'{alias}.confidence AS "{conf_col}"')
        return ", ".join(select_terms), joins

    def _timepoint_key(self, columns: Sequence[str], alias: str) -> tuple[str, str]:
        """A prediction subquery's ``__timepoint`` term and the ON term matching it on ``alias``.

        The timepoint is part of the key only when the features table AND the
        prediction source (``columns``) both have one. Otherwise ``__timepoint`` is
        NULL, so the subquery keeps one row per ``(scene, object_id)`` and the join
        matches on those alone; a ``timepoint`` the source lacks would otherwise
        bind to the features table's column from inside the subquery.
        """
        if self._has_timepoint and "timepoint" in columns:
            return "TRY_CAST(timepoint AS BIGINT)", f"AND TRY_CAST(f.timepoint AS BIGINT) = {alias}.__timepoint "
        return "CAST(NULL AS BIGINT)", ""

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

        The tracker names a row's scene ``<position>_<channel>``, which for a position
        with no ``S<n>`` token (``Pos1_C1``) never normalizes to the feature scene
        (``Pos1``). So a row whose file belongs to a discovered run takes that run's
        scene (:attr:`TrackingRun.scene_key`, the scene its LUT joins on) when the row
        name starts with it and ``_``; any other row keeps its own scene.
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
            trk_expr, t_scene = self._stats_run_scene(trk_expr, trk_scene_col)
            trk_scene_join = f"AND {_norm_scene_sql(f_scene_ref)} = {t_scene}"
        self._last_trk_join = (
            f" LEFT JOIN {trk_expr} t "
            f"ON TRY_CAST(f.object_id AS BIGINT) = TRY_CAST(t.object_id AS BIGINT) "
            f"AND TRY_CAST(f.timepoint AS BIGINT) = TRY_CAST(t.timepoint AS BIGINT) {trk_scene_join}"
        )
        return ", ".join(f't."{c}" AS {TRACKING_STAT_PREFIX}{c}' for c in present)

    def _stats_run_scene(self, trk_expr: str, scene_col: str) -> tuple[str, str]:
        """The statistics scan the join reads as ``t`` and the scene term it matches on (F22, D4).

        Without a discovered run behind any statistics file, ``trk_expr`` itself and its
        rows' own normalized scene. Otherwise a scan tagging each row with its file's run
        scene, and a term taking that scene for a row whose name starts with it and ``_``
        (``Pos1_C1`` in run ``Pos1``): a row naming another scene keeps its own, so a file
        holding several positions cannot join two rows to one object.
        """
        selected = set(self.sources.tracking_stats_globs)
        run_scenes = {r.stats: r.scene_key for r in self.sources.tracking_runs if r.stats in selected}
        if not run_scenes:
            return trk_expr, _norm_scene_sql(f't."{scene_col}"')
        row_scene = f'CAST(s."{scene_col}" AS VARCHAR)'
        values = ", ".join(
            "('" + path.replace("'", "''") + "', '" + scene.replace("'", "''") + "')"
            for path, scene in run_scenes.items()
        )
        scan = _read_csv_list(self.sources.tracking_stats_globs, filename="__trk_file")
        expr = (
            f"(SELECT s.*, CASE WHEN starts_with({row_scene}, m.run_scene || '_') THEN m.run_scene "
            f"ELSE {_norm_scene_sql(row_scene)} END AS __trk_scene "
            f"FROM {scan} s LEFT JOIN (VALUES {values}) m(run_file, run_scene) ON s.__trk_file = m.run_file)"
        )
        return expr, "t.__trk_scene"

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
        """String columns usable for color/group/facet and the category filter.

        The scene columns and ``Metadata_*`` are always offered, however many values
        they hold (a 90-scene plate must still colour and facet by scene). Any other
        string column is offered when it has between 1 and
        ``_MAX_CATEGORY_CARDINALITY`` distinct values: an all-NULL column, such as
        the ``predicted_class`` placeholder of a project with no classifier, has
        nothing to group by.
        """
        text = [c for c, dtype in self._merged_types().items() if dtype.upper().startswith("VARCHAR")]
        counted = [c for c in text if not _is_grouping_column(c)]
        counts: dict[str, int] = {}
        if counted:
            # ONE pass for every column: a multi-project store's merged is a VIEW over
            # its projects, so a COUNT per column re-read them all (15 columns, 4.4 s of
            # the four laser projects' 11 s app build; this statement 0.8 s). UNPIVOT
            # skips NULLs, so an all-NULL column has no row and counts 0.
            columns = ", ".join(_q(c) for c in counted)
            rows = self._con.execute(
                f"SELECT name, COUNT(DISTINCT value) FROM (UNPIVOT (SELECT {columns} FROM merged) "
                "ON COLUMNS(*) INTO NAME name VALUE value) GROUP BY name"
            ).fetchall()
            counts = {str(name): int(n) for name, n in rows}
        return [c for c in text if _is_grouping_column(c) or 1 <= counts.get(c, 0) <= _MAX_CATEGORY_CARDINALITY]

    @functools.cached_property
    def has_predictions(self) -> bool:
        """True when a classifier run was resolved AND labelled at least one object.

        ``predicted_class`` always exists in ``merged`` (a NULL placeholder when no
        run is selected), so its presence says nothing; a viewer that keyed on it
        defaulted the colour to an all-NULL column and drew an empty bar chart.
        """
        if self.sources.predictions_name is None:
            return False
        row = self._con.execute("SELECT 1 FROM merged WHERE predicted_class IS NOT NULL LIMIT 1").fetchone()
        return row is not None

    def scenes(self) -> list[str]:
        """Distinct scene keys in natural order (``S0, S1, S2, ..., S10``)."""
        rows = self._con.execute("SELECT DISTINCT scene_key FROM merged").fetchall()
        return sorted((r[0] for r in rows if r[0]), key=_natural_key)

    def _scene_clauses(self, scene: str | None) -> tuple[list[str], list[object]]:
        """The WHERE clauses and parameters narrowing a hand-written query to ``scene`` (none for every scene).

        The scene clause of every filtered query (:meth:`_where`), so a multi-project store
        narrows a composite ``<dataset_id>::<scene>`` to that project's scene. A bare
        ``scene_key = ?`` compared the composite value with plain keys and matched no row.
        """
        if not scene:
            return [], []
        where, params = self._where(_merge_spec(spec=None, scene=scene))
        return ([where] if where else []), params

    @_memoize_query
    def track_ids(self, scene: str | None = None) -> list[int]:
        clauses, params = self._scene_clauses(scene)
        where = " AND ".join(["track_id IS NOT NULL", *clauses])
        sql = f"SELECT DISTINCT track_id FROM merged WHERE {where} ORDER BY track_id"
        return [int(r[0]) for r in self._con.execute(sql, params).fetchall()]

    @_memoize_query(fold=("scene",))
    def track_count(self, scene: str | None = None, spec: FilterSpec | None = None) -> int:
        """How many tracks have a row in ``scene`` passing ``spec``.

        In one scene that is the number of ids :meth:`track_ids` lists. Each scene's
        tracker numbers its tracks from 1, so over several scenes a track is its id in
        its own scene (and project, :meth:`_track_scope`): two scenes' track 1 are two
        tracks, as the charts draw them, where :meth:`track_ids` lists the id once.
        """
        merged_spec = _merge_spec(spec, scene=scene)
        where, params = self._where(merged_spec)
        key = ", ".join(_q(c) for c in [*self._track_scope(merged_spec), "track_id"])
        clause = " AND ".join(["track_id IS NOT NULL", *([where] if where else [])])
        row = self._con.execute(
            f"SELECT COUNT(*) FROM (SELECT DISTINCT {key} FROM merged WHERE {clause})", params
        ).fetchone()
        return int(row[0]) if row else 0

    @_memoize_query
    def category_values(self, column: str) -> list[str]:
        """Distinct values of a categorical column (stable color mapping source).

        ``Metadata_*`` values are text, so they sort by :func:`~bfs2.analytics.plate_map.metadata_sort_key`
        (``'3'`` before ``'10'``) rather than as strings.
        """
        self._require_columns([column])
        q = _q(column)
        rows = self._con.execute(f"SELECT DISTINCT {q} FROM merged WHERE {q} IS NOT NULL ORDER BY {q}").fetchall()
        values = [str(r[0]) for r in rows]
        if column.startswith("Metadata_"):
            from .plate_map import metadata_sort_key  # loads pandas; see discover_sources

            values.sort(key=metadata_sort_key)
        return values

    # ----------------------------------------------------------------- filter
    @_memoize_query
    def column_range(self, col: str) -> tuple[float, float]:
        """Return the ``(min, max)`` of a validated numeric column from merged.

        All-null (or empty) columns return ``(0.0, 0.0)`` so slider bounds stay
        well-defined.
        """
        self._require_columns([col])
        row = self._con.execute(f"SELECT MIN({_q(col)}), MAX({_q(col)}) FROM merged").fetchone()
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

    def size_column(self) -> str | None:
        """Return the object-size column the outlier rule judges, or ``None``.

        The µm³ :meth:`volume_column` when present, else a 2-D table's µm²
        ``gpu_area_um2`` column, so the median-size outlier rule also works on 2-D
        data.
        """
        return self.volume_column() or next((c for c in self.all_columns() if _AREA_SUBSTR in c.lower()), None)

    def _resolve_outlier_col(self, col: str | None) -> str | None:
        """Resolve the outlier discriminator column, honoring the volume sentinel.

        ``"__volume__"`` resolves to :meth:`size_column`; any other value must be
        a column of ``merged`` (``ValueError`` otherwise) and is returned as-is.
        """
        if col == VOLUME_SENTINEL:
            return self.size_column()
        if col:
            self._require_columns([col])
        return col

    @_memoize_query(fold=("scene",))
    def track_volumes(self, scene: str | None = None, spec: FilterSpec | None = None) -> dict[int, float]:
        """Per-track MEAN of the µm³ volume column (F50).

        Returns ``{track_id: mean_volume}`` over the filtered rows, using the
        :meth:`volume_column` discriminator (``gpu_volume_um3*``). Untracked rows
        (``track_id IS NULL``) are excluded. Returns ``{}`` when no volume column
        exists. Respects ``spec`` (and the back-compat ``scene`` kwarg).

        Over several scenes (no single scene in ``scene``/``spec``) a track is its id
        within its scene and project (:meth:`_track_scope`); an id that names tracks in
        more than one of them has no single volume and is left out (logged), since the
        result is keyed by the id alone.
        """
        vol = self.volume_column()
        if vol is None:
            return {}
        merged_spec = _merge_spec(spec, scene=scene)
        where, params = self._where(merged_spec)
        clauses = ["track_id IS NOT NULL"]
        if where:
            clauses.append(where)
        where_sql = " AND ".join(clauses)
        key = ", ".join([*self._track_scope(merged_spec), "track_id"])
        rows = self._con.execute(
            f"SELECT track_id, AVG({_q(vol)}) FROM merged WHERE {where_sql} GROUP BY {key}", params
        ).fetchall()
        seen: dict[int, int] = {}
        for r in rows:
            seen[int(r[0])] = seen.get(int(r[0]), 0) + 1
        ambiguous = {t for t, n in seen.items() if n > 1}
        if ambiguous:
            logger.info(
                "track_volumes over several scenes leaves out %d track id(s) that name tracks in more than one "
                "scene (e.g. %s); pass a scene to get their volumes.",
                len(ambiguous),
                sorted(ambiguous)[:5],
            )
        return {int(r[0]): float(r[1]) for r in rows if r[1] is not None and int(r[0]) not in ambiguous}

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

        Over several scenes a track is its id within its scene and project
        (:meth:`_track_scope`), like :meth:`track_volumes`: an id naming tracks in more
        than one of them has no single first or last volume and is left out (logged).
        """
        vol = self.volume_column()
        if vol is None:
            return {}, {}
        spec = _merge_spec(spec=None, scene=scene)
        where, params = self._where(spec)
        clauses = ["track_id IS NOT NULL"]
        if where:
            clauses.append(where)
        where_sql = " AND ".join(clauses)
        key = ", ".join([*self._track_scope(spec), "track_id"])
        # arg_min_NULL / arg_max_NULL, not arg_min / arg_max: the plain forms SKIP
        # rows whose value is NULL, so a track whose FIRST timepoint has no volume
        # returned the nearest interior timepoint's volume presented as the
        # boundary one -- a plausible-looking number that nothing downstream could
        # detect (#701). The _null variants return NULL for that case, which every
        # consumer here already skips.
        rows = self._con.execute(
            f"SELECT track_id, "
            f"arg_min_null({_q(vol)}, timepoint) AS first_vol, "
            f"arg_max_null({_q(vol)}, timepoint) AS last_vol "
            f"FROM merged WHERE {where_sql} GROUP BY {key}",
            params,
        ).fetchall()
        counts = Counter(int(r[0]) for r in rows)
        ambiguous = {t for t, n in counts.items() if n > 1}
        if ambiguous:
            logger.info(
                "First/last track volumes over several scenes leave out %d track id(s) that name tracks in more "
                "than one scene (e.g. %s); pass a scene to get their volumes.",
                len(ambiguous),
                sorted(ambiguous)[:5],
            )
            rows = [r for r in rows if int(r[0]) not in ambiguous]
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
        self._require_columns([col])
        spec = spec or FilterSpec()
        where, params = self._where(spec)
        clause = f" WHERE {where}" if where else ""
        row = self._con.execute(f"SELECT median({_q(col)}) FROM merged{clause}", params).fetchone()
        if not row or row[0] is None:
            return None
        return float(row[0])

    @_memoize_query
    def summary_stats(self, y: str, spec: FilterSpec | None = None) -> dict:
        """Summary KPIs for column ``y`` over the filtered rows.

        Returns ``n_objects``, ``n_tracks``, ``n_timepoints`` and the ``mean``/
        ``median`` of ``y`` (median via DuckDB ``median``), respecting ``spec``.
        """
        self._require_columns([y])
        spec = spec or FilterSpec()
        where, params = self._where(spec)
        clause = f" WHERE {where}" if where else ""
        row = self._con.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT track_id), COUNT(DISTINCT timepoint), "
            f"AVG({_q(y)}), median({_q(y)}) FROM merged{clause}",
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

    @_memoize_query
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

        ``columns`` and ``order_by`` must be columns of ``merged``; ``limit``
        and ``offset`` are bound parameters. When ``desc`` is True the sort
        direction is applied IN SQL (``ORDER BY "col" DESC``) so the page holds
        the largest rows first — callers must NOT reverse a capped ASC page,
        which would return the smallest rows then reverse them.
        """
        self._require_columns([*columns, *([order_by] if order_by is not None else [])])
        spec = spec or FilterSpec()
        where, params = self._where(spec)
        select = ", ".join(_q(c) for c in columns)
        sql = f"SELECT {select} FROM merged"
        if where:
            sql += f" WHERE {where}"
        if order_by is not None:
            sql += f" ORDER BY {_q(order_by)}{' DESC' if desc else ''}"
        sql += " LIMIT ? OFFSET ?"
        params = [*params, int(limit), int(offset)]
        return self._con.execute(sql, params).fetch_df()

    # ---------------------------------------------------------------- queries
    @_memoize_query(fold=("scene",))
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
        self._require_columns(wanted)
        select = ", ".join(_q(c) for c in wanted)
        where, params = self._where(_merge_spec(spec, scene=scene, track_ids=track_ids))
        sql = f"SELECT {select} FROM merged WHERE {where} ORDER BY track_id, timepoint"
        return self._con.execute(sql, params).fetch_df()

    @_memoize_query(fold=("scene",))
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
        self._require_columns(wanted)
        select = ", ".join(_q(c) for c in wanted)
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
                select_terms.append(f"{_q(src)} AS centroid_{axis}")
            else:
                select_terms.append(f"CAST(NULL AS DOUBLE) AS centroid_{axis}")
        if vol is not None:
            select_terms.append(f"{_q(vol)} AS volume_um3")
        else:
            select_terms.append("CAST(NULL AS DOUBLE) AS volume_um3")
        # trk_displacement is only present when tracking_statistics.csv merged.
        if f"{TRACKING_STAT_PREFIX}displacement" in self.all_columns():
            select_terms.append(f'"{TRACKING_STAT_PREFIX}displacement" AS trk_displacement')
        else:
            select_terms.append("CAST(NULL AS DOUBLE) AS trk_displacement")

        select_sql = ", ".join(select_terms)
        clauses, params = self._scene_clauses(scene)
        where_sql = " AND ".join(["track_id IS NOT NULL", *clauses])
        sql = f"SELECT {select_sql} FROM merged WHERE {where_sql} ORDER BY track_id, timepoint"
        return self._con.execute(sql, params).fetch_df()

    @_memoize_query(fold=("scene", "track_ids"))
    def get_feature_distribution(
        self,
        feature: str,
        scene: str | None = None,
        track_ids: list[int] | None = None,
        spec: FilterSpec | None = None,
        extra_cols: Sequence[str | None] = (),
    ):
        """Return one feature column plus its grouping columns for histogram/box/violin.

        Always carries ``predicted_class``, ``track_id`` and ``scene_key``.
        ``extra_cols`` adds the colour / categorical-X columns the chart groups by
        (``scene_id``, a ``Metadata_*`` column, ...): the box and violin builders
        use the colour column as X, so a frame without it raised and the viewer
        answered HTTP 500. ``feature`` must be a merged column (``ValueError``
        otherwise); falsy names and names that are not merged columns are skipped,
        so a stale preset's colour degrades to an uncoloured chart. Names are
        interpolated quoted, so any column name works (``Metadata_Compound Name``).
        """
        wanted = [c for c in extra_cols if c]
        self._require_columns([feature])
        available = set(self.all_columns())
        cols = [feature, *DISTRIBUTION_GROUP_COLUMNS, *(c for c in wanted if c in available)]
        select = ", ".join(_q(c) for c in dict.fromkeys(cols))
        where, params = self._where(_merge_spec(spec, scene=scene, track_ids=track_ids))
        sql = f"SELECT {select} FROM merged WHERE {_q(feature)} IS NOT NULL"
        if where:
            sql += f" AND {where}"
        return self._con.execute(sql, params).fetch_df()

    @_memoize_query(fold=("scene",))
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
        self._require_columns([class_col, x])
        qx, qc = _q(x), _q(class_col)
        where, params = self._where(_merge_spec(spec, scene=scene))
        sql = (
            f"SELECT {qx} AS x, {qc} AS category, COUNT(*) AS count, "
            f"COUNT(*) * 1.0 / SUM(COUNT(*)) OVER (PARTITION BY {qx}) AS fraction "
            f"FROM merged WHERE {qc} IS NOT NULL"
        )
        if where:
            sql += f" AND {where}"
        sql += f" GROUP BY {qx}, {qc} ORDER BY {qx}, {qc}"
        return self._con.execute(sql, params).fetch_df()

    def get_track_centroids(self, track_id: int, scene: str | None = None):
        """Return centroid columns over time for one track (for the track movie)."""
        centroid_cols = [c for c in self.all_columns() if "centroid" in c.lower()]
        wanted = ["timepoint", "object_id", *centroid_cols]
        select = ", ".join(_q(c) for c in wanted)
        clauses, params = self._scene_clauses(scene)
        where = " AND ".join(["track_id = ?", *clauses])
        sql = f"SELECT {select} FROM merged WHERE {where} ORDER BY timepoint"
        return self._con.execute(sql, [int(track_id), *params]).fetch_df()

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

    def _track_scope(self, spec: FilterSpec) -> list[str]:
        """The columns that, beside ``track_id``, name one track in a query over ``spec``.

        No column when ``spec`` narrows to one scene of one project; otherwise
        ``scene_key`` (and ``dataset_id`` in a multi-project store), because each
        scene's tracker numbers its tracks from 1 (the key :meth:`_track_key` gives).
        A plain scene (``S0``) in a multi-project store is that scene of every project
        unless ``spec.datasets`` names one, so it keeps ``dataset_id``.
        """
        columns = self.all_columns()
        scene = spec_scene(spec)
        if scene:
            one_project = SCENE_SEPARATOR in scene or len(spec.datasets) == 1
            return ["dataset_id"] if "dataset_id" in columns and not one_project else []
        return [c for c in TRACK_SCOPE_COLUMNS if c in columns]

    @_memoize_query(fold=("scene",))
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

        Unless ``scene``/``spec`` narrow to one scene, a track is its id within its
        scene (and project): the rows lead with ``scene_key`` (and ``dataset_id`` in a
        multi-project store), the mean is taken per such track, and
        :func:`~bfs2.analytics.track_plots.build_scatter3d` draws each one as its own
        path. Track ids repeat across scenes, so an id alone would average or connect
        two scenes' unrelated tracks.

        On a scene (or project, when no scene is given) with NO tracks at all, the
        trajectory and at-timepoint modes return :meth:`get_object_centroids_3d`
        instead -- one row per object and no ``track_id`` column, which
        :func:`~bfs2.analytics.track_plots.build_scatter3d` draws as markers -- so
        the spatial scatter of a plate or fixed sample is not empty. The mean mode
        stays per-track (a per-track mean, the zone filter and the neighbour search
        have no meaning without tracks).
        """
        import pandas as pd

        axis_cols = self._centroid_axis_columns()
        if not axis_cols:
            return pd.DataFrame(columns=["track_id"])

        merged_spec = _merge_spec(spec, scene=scene)
        if (trajectory or at_timepoint is not None) and not self.track_ids(spec_scene(merged_spec)):
            return self.get_object_centroids_3d(spec=merged_spec, at_timepoint=None if trajectory else at_timepoint)

        # Deterministic axis order; build per-axis output column names.
        axes = [a for a in ("x", "y", "z") if a in axis_cols]
        out_names = {a: f"centroid_{a}" for a in axes}

        where, params = self._where(merged_spec)
        clauses = ["track_id IS NOT NULL"]
        if where:
            clauses.append(where)
        if not trajectory and at_timepoint is not None:
            clauses.append("timepoint = ?")
            params = [*params, int(at_timepoint)]
        where_sql = " AND ".join(clauses)

        has_class = self.has_predictions
        # Aggregate (mean) only in the default mode; trajectory/at-timepoint
        # modes return raw per-frame rows.
        agg = "AVG" if (not trajectory and at_timepoint is None) else ""
        key = [*self._track_scope(merged_spec), "track_id"]
        key_sql = ", ".join(key)
        select_terms = list(key)
        if trajectory:
            # The timepoint column is what lets build_scatter3d connect each
            # track's centroids into a path (one row per (track, timepoint)).
            select_terms.append("timepoint")
        for a in axes:
            src = axis_cols[a]
            if agg:
                select_terms.append(f"{agg}({_q(src)}) AS {out_names[a]}")
            else:
                select_terms.append(f"{_q(src)} AS {out_names[a]}")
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
            sql += f" ORDER BY {key_sql}, timepoint"
        elif not agg:
            sql += f" ORDER BY {key_sql}"
        else:
            sql += f" GROUP BY {key_sql} ORDER BY {key_sql}"
        return self._con.execute(sql, params).fetch_df()

    @_memoize_query
    def get_object_centroids_3d(
        self,
        scene: str | None = None,
        spec: FilterSpec | None = None,
        at_timepoint: int | None = None,
        limit: int = 20_000,
    ):
        """Per-OBJECT 3D centroids, tracked or not, for the spatial scatter.

        One row per filtered object: ``scene_key``, ``object_id``, ``timepoint`` and
        whichever of ``centroid_x``/``centroid_y``/``centroid_z`` were detected (see
        :meth:`_centroid_axis_columns`), plus ``predicted_class`` when
        :attr:`has_predictions` and ``dataset_id`` in a multi-project store (a point's
        customdata names its project's scene). There is deliberately no ``track_id`` column, so
        :func:`~bfs2.analytics.track_plots.build_scatter3d` draws one markers trace
        instead of grouping the rows into tracks. ``at_timepoint`` keeps one frame;
        ``limit`` caps the rows, ordered by scene, timepoint and object id. Respects
        ``spec`` (and the back-compat ``scene`` kwarg).
        """
        import pandas as pd

        identity = ["scene_key", "object_id", "timepoint"]
        axis_cols = self._centroid_axis_columns()
        if not axis_cols:
            return pd.DataFrame(columns=identity)
        select_terms = list(identity)
        for axis in ("x", "y", "z"):
            src = axis_cols.get(axis)
            if src is not None:
                select_terms.append(f"{_q(src)} AS centroid_{axis}")
        if self.has_predictions:
            select_terms.append("predicted_class")
        if "dataset_id" in self.all_columns():
            select_terms.append("dataset_id")

        where, params = self._where(_merge_spec(spec, scene=scene))
        clauses = [where] if where else []
        if at_timepoint is not None:
            clauses.append("timepoint = ?")
            params = [*params, int(at_timepoint)]
        sql = f"SELECT {', '.join(select_terms)} FROM merged"
        if clauses:
            sql += f" WHERE {' AND '.join(clauses)}"
        sql += " ORDER BY scene_key, timepoint, object_id LIMIT ?"
        return self._con.execute(sql, [*params, int(limit)]).fetch_df()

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
        comp = without_track_ids(_merge_spec(spec, scene=scene))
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

        Without a ``scene`` the neighbours of a track are in its own scene (and
        project): another scene is another field of view, so its coordinates say
        nothing about distance. The id can name a track in several scenes; each
        candidate is then measured from the query track of its own scene and an id
        is listed once, at its nearest.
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

        scope = [c for c in TRACK_SCOPE_COLUMNS if c in df.columns]
        if scope:
            origins = target[[*scope, *axis_cols]].rename(columns={c: f"origin_{c}" for c in axis_cols})
            others = others.merge(origins.drop_duplicates(subset=scope), on=scope, how="inner")
            origin = others[[f"origin_{c}" for c in axis_cols]].to_numpy(dtype=float)
        else:
            origin = target[axis_cols].to_numpy(dtype=float)[0]
        coords = others[axis_cols].to_numpy(dtype=float)
        dist = np.sqrt(((coords - origin) ** 2).sum(axis=1))
        order = np.argsort(dist, kind="stable")
        track_ids = others["track_id"].to_numpy()
        nearest = dict.fromkeys(int(track_ids[i]) for i in order)
        return list(nearest)[: max(0, int(k))]

    def export_outlier_rows(
        self,
        outlier_col: str,
        factor: float,
        direction: str = "above",
        scene: str | None = None,
    ):
        """Return the track/timepoint rows flagged by the outlier rule (F16).

        Builds the same outlier predicate as :meth:`_where` in "show only flagged"
        mode (``qc_invert=True``), so the returned rows are the ones the rule flags,
        e.g. ``col > factor * median`` for ``direction="above"``, and never a row
        whose size is NULL. Returns the
        ``track_id``/``timepoint``/``object_id``/``scene_key`` identity columns
        (plus ``dataset_id`` in a multi-project store, whose projects repeat scene
        keys and track ids) and the discriminator ``value``. ``outlier_col`` may be
        the ``"__volume__"`` sentinel; it is resolved and validated.
        """
        identity = ["track_id", "timepoint", "object_id", "scene_key"]
        if "dataset_id" in self.all_columns():
            identity.append("dataset_id")
        resolved = self._resolve_outlier_col(outlier_col)
        if resolved is None:
            import pandas as pd

            return pd.DataFrame(columns=[*identity, "value"])
        where, params = self._where(outlier_rows_spec(outlier_col, factor, direction, scene))
        sql = f"SELECT {', '.join(identity)}, {_q(resolved)} AS value FROM merged WHERE {where} ORDER BY value DESC"
        return self._con.execute(sql, params).fetch_df()

    def short_tracks(self, min_len: int, scene: str | None = None):
        """Return the tracks SHORTER than ``min_len`` with their ``length`` (F16).

        Length is the timepoint count per track. A track is its id within its scene
        (and project): each scene's tracker numbers its tracks from 1, so the rows
        carry ``scene_key`` (and ``dataset_id`` in a multi-project store) beside
        ``track_id``, the key the min-track-length filter uses. ``scene`` scopes the
        count to a single scene (bound param). Ordered shortest first.
        """
        key = self._track_key()
        clauses, params = self._scene_clauses(scene)
        where = " AND ".join(["track_id IS NOT NULL", *clauses])
        sql = (
            f"SELECT {key}, COUNT(*) AS length FROM merged WHERE {where} "
            f"GROUP BY {key} HAVING COUNT(*) < ? ORDER BY length, {key}"
        )
        return self._con.execute(sql, [*params, int(min_len)]).fetch_df()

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
        excluded. Without a ``scene`` each scene's track has its own mean (an id
        repeats across scenes) and an id is listed once when any of them is inside.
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
        return sorted({int(t) for t in df.loc[mask, "track_id"].tolist()})

    def is_stale(self) -> bool:
        """True if on-disk artifacts changed since this store was built."""
        return discover_sources_signature(self.sources) != self.sources.mtime_signature

    def close(self) -> None:
        """Close the connection; a running cache write closes it when it finishes."""
        if self._cache_release is not None:
            self._cache_release()
        with self._cache_lock:
            self._close_requested = True
            if self._cache_writing:
                return
        self._con.close()

    # ------------------------------------------------ aggregated distributions
    @_memoize_query
    def get_distribution_aggregate(
        self,
        feature: str,
        kind: str,
        color_by: str | None = None,
        scene: str | None = None,
        track_ids: list[int] | None = None,
        spec: FilterSpec | None = None,
        nbins: int = 30,
    ):
        """Histogram/box/violin statistics computed in DuckDB (perf item 2).

        Same rows as :meth:`get_feature_distribution` (``feature IS NOT NULL``
        plus the filter), grouped by ``color_by``; returns a
        :class:`bfs2.analytics.dist_agg.DistributionAggregate` that
        :func:`bfs2.analytics.dist_agg.build_distribution_figure` draws as the
        same chart the raw rows give, from KB instead of MB. The result is
        immutable, so the memoized value is shared safely.
        """
        from .dist_agg import aggregate_distribution

        self._require_columns([feature, *([color_by] if color_by else [])])
        merged_spec = _merge_spec(spec, scene=scene, track_ids=track_ids)
        where, params = self._where(merged_spec)
        # Over several scenes a track is its id in its own scene (track_count), so
        # n_tracks counts (scene, track) keys there, not ids.
        scope = self._track_scope(merged_spec)
        track_sql = (
            f"CASE WHEN track_id IS NULL THEN NULL ELSE row({', '.join(_q(c) for c in scope)}, track_id) END"
            if scope
            else "track_id"
        )
        return aggregate_distribution(
            self._con, feature, kind, color_by=color_by, where=where, params=params, nbins=nbins, track_sql=track_sql
        )


@functools.cache
def _merge_code_fingerprint() -> str:
    """Hash of the code that generates the merge SQL (part of the store-cache key).

    The per-scene metadata modules are hashed whole: a change to how a plate map,
    an override or a harvested fact is read changes the joined values.
    """
    from ..io import batch_metadata
    from . import plate_map, scene_metadata

    return store_cache.code_fingerprint(
        TrackDataStore._build_view,
        TrackDataStore._join_scene_metadata,
        TrackDataStore._features_columns,
        TrackDataStore._expr_columns,
        TrackDataStore._extra_prediction_joins,
        TrackDataStore._tracking_stats_join,
        TrackDataStore._stats_run_scene,
        TrackDataStore._timepoint_key,
        _norm_scene_sql,
        _read_expr,
        _read_csv_list,
        scene_metadata,
        plate_map,
        batch_metadata,
        extra=(
            sorted(_RESERVED_FEATURE_COLS),
            _TRACKING_STAT_FEATURE_COLS,
            TRACKING_STAT_PREFIX,
            PER_RUN_CLASS_PREFIX,
            PER_RUN_CONF_PREFIX,
            # _norm_scene_sql interpolates these by name, so its source does not change with them.
            _SCENE_TOKEN_SQL,
            _SCENE_ANY_SQL,
        ),
    )


def discover_sources_signature(sources: DataSources) -> tuple[tuple[str, int], ...]:
    """Recompute the mtime signature for an existing DataSources' files.

    When the originating project root is known, re-run discovery so that files
    added *after* construction (e.g. a new ``tracked/<scene>/`` LUT or a fresh
    predictions CSV) are detected, not just mtime changes to known files.
    """
    if sources.project_root:
        # Re-discover with the SAME prediction and tracking-run selection so the
        # recomputed signature is comparable to this store's (a store built with a
        # non-default classifier or tracking-run selection would otherwise always
        # read as stale).
        return discover_sources(
            sources.project_root,
            predictions_name=sources.predictions_name,
            extra_predictions_names=[s.name for s in sources.extra_predictions],
            tracking_run=sources.tracking_run,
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
