"""Read-only project views for the exploration engine (assistant data tools, CLI, viewer).

A :class:`ProjectView` is one project's merged result table (features, ONE tracking run per
scene, every classifier run) exposed to DuckDB as a relation named ``merged`` on its own
locked connection. The engine modules (``describe``, ``qc``, ``structured_query``,
``groups``) only ever read that relation.

- **One tracking run per scene.** A scene tracked twice (a re-run, a sweep, a copied
  experiment) has two ``object_id_to_track_id.csv`` files; joining both gave the lattice
  copy 645,080 rows for 80,023 objects. :func:`select_one_tracking_run_per_scene` keeps the
  newest run of each scene with the store's own rule (its statistics only from that run's
  folder), and is idempotent on sources that already hold one run per scene.
- **Warm path is a VIEW over parquet.** The merged table is built once with the Data
  Viewer's own :class:`~bfs2.analytics.track_data.TrackDataStore` (so every join matches
  what the viewer shows) and copied to zstd parquet under
  ``<project>/.data_viewer/cache/``, or ``~/.bfs2/cache/data_viewer/<sha1(project)>/``
  when the project is not writable. Never under ``features/``: the store adopts any
  ``*features*.parquet`` there as THE features table. Later opens read the parquet
  through a VIEW, which costs milliseconds and no resident copy of the table. Float NaN is
  stored as NULL, so "missing" means ``IS NULL`` throughout the engine.
- **Cache key.** The path, size and ``mtime_ns`` of every selected input file (the
  plate map and the other per-scene metadata files included) plus the classifier-run
  selection and :data:`ENGINE_CACHE_VERSION`, hashed into the file name and
  checked against the parquet footer's key/value metadata on every hit.
- **Locked connection.** Each view's connection may read only its own cache file
  (``allowed_paths`` + ``enable_external_access=false`` + ``lock_configuration``), so even a
  bug in a SQL builder cannot read or write anything else; queries carry a timeout that
  calls ``interrupt()``.

The column-semantics helpers at the bottom (:func:`classify_column`, :func:`resolve_column`,
:func:`common_suffix`, :func:`scene_name_tokens`, :func:`infer_data_type`) are a minimal local
stand-in for ``bfs2.analytics.feature_semantics``, which is in flight; their names and fields
match that module so the swap is an import change.
"""

from __future__ import annotations

import difflib
import glob
import hashlib
import logging
import math
import os
import re
import threading
import time
import uuid
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from bfs2.analytics.presets import PRESETS_DIRNAME
from bfs2.analytics.track_data import (
    PER_RUN_CLASS_PREFIX,
    PER_RUN_CONF_PREFIX,
    DataSources,
    TrackDataStore,
    _select_tracking_runs,
    discover_sources,
    list_prediction_sources,
    tracking_runs_from_files,
)

if TYPE_CHECKING:
    import duckdb

logger = logging.getLogger(__name__)

__all__ = [
    "ENGINE_CACHE_VERSION",
    "MERGED",
    "ClassifierRun",
    "ColumnInfo",
    "ColumnResolutionError",
    "ExploreError",
    "ProjectView",
    "QueryTimeout",
    "ViewCache",
    "ViewLimits",
    "candidate_cache_dirs",
    "classify_column",
    "common_suffix",
    "default_limits",
    "infer_data_type",
    "open_view",
    "quote_ident",
    "resolve_column",
    "round_sig",
    "scene_name_tokens",
    "select_one_tracking_run_per_scene",
]

# Bump when what the merged cache holds changes (store joins, prediction-run selection):
# every existing entry then misses and is rebuilt.
ENGINE_CACHE_VERSION = 1
MERGED = "merged"
CACHE_DIRNAME = "cache"
USER_CACHE_HOME = Path.home() / ".bfs2" / "cache" / "data_viewer"

_CACHE_PREFIX = "explore_merged."
_FEATURES_DIRNAME = "features"
_KV_VERSION = "bfs2_explore_version"
_KV_KEY = "bfs2_explore_key"
_STALE_TMP_SECONDS = 6 * 3600
_REPLACE_ATTEMPTS = 5
_FLOAT_TYPES = ("DOUBLE", "FLOAT", "REAL")
_NUMERIC_TYPES = (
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

CacheState = Literal["hit", "built"]

# One build per cache file per process: concurrent MCP worker threads asking for the same
# cold project wait for the first build instead of materializing the table twice. Separate
# processes stay safe through unique temp files and an atomic replace.
_BUILD_LOCKS: dict[str, threading.Lock] = {}
_BUILD_LOCKS_GUARD = threading.Lock()


class ExploreError(ValueError):
    """A request the engine refuses, with a message that says how to fix it."""


class QueryTimeout(RuntimeError):
    """A query ran past :attr:`ViewLimits.timeout_s` and was interrupted."""


@dataclass(frozen=True)
class ViewLimits:
    """DuckDB resource limits for one view's connection."""

    memory_limit_mb: int
    threads: int
    timeout_s: float = 60.0


def default_limits() -> ViewLimits:
    """``min(4 GB, 25% of RAM)`` and ``max(2, cpu_count // 2)`` threads, 60 s per query."""
    import psutil

    total_mb = int(psutil.virtual_memory().total // (1024 * 1024))
    return ViewLimits(memory_limit_mb=max(256, min(4096, total_mb // 4)), threads=max(2, (os.cpu_count() or 2) // 2))


@dataclass(frozen=True)
class ClassifierRun:
    """One classifier run as columns of ``merged``.

    The primary (newest) run drives ``predicted_class``/``confidence``; every other run is a
    ``class__<suffix>``/``conf__<suffix>`` pair. ``confidence_column`` is ``None`` when the run
    wrote no confidence.
    """

    name: str
    class_column: str
    confidence_column: str | None
    primary: bool


@dataclass(eq=False)
class ProjectView:
    """One project's merged table on a locked DuckDB connection; see the module docstring.

    ``columns`` maps every column of ``merged`` to its DuckDB type, in table order.
    ``tracking_runs`` are the run folders (relative to ``tracked/``) whose LUT is joined.
    Thread-safe: :meth:`execute` serializes queries on the view's lock.
    """

    project_root: Path
    label: str
    sources: DataSources
    cache_path: Path
    cache_state: CacheState
    open_seconds: float
    columns: dict[str, str]
    classifier_runs: tuple[ClassifierRun, ...]
    tracking_runs: tuple[str, ...]
    limits: ViewLimits
    key: str
    con: duckdb.DuckDBPyConnection = field(repr=False)
    last_used: float = field(default_factory=time.monotonic)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _closed: bool = field(default=False, repr=False)

    @property
    def features_file(self) -> str:
        """The features table, relative to the project root when it is inside it."""
        path = Path(self.sources.features_glob)
        try:
            return path.relative_to(self.project_root).as_posix()
        except ValueError:
            return path.as_posix()

    @property
    def features_format(self) -> str:
        return "parquet" if self.sources.features_is_parquet else "csv"

    @property
    def closed(self) -> bool:
        return self._closed

    def is_numeric(self, column: str) -> bool:
        return self.columns.get(column, "").upper().startswith(_NUMERIC_TYPES)

    def numeric_columns(self) -> list[str]:
        return [c for c in self.columns if self.is_numeric(c)]

    def missing_expr(self, column: str) -> str:
        """SQL predicate true where ``column`` holds no value (NaN was stored as NULL by the cache build)."""
        return f"({quote_ident(column)} IS NULL)"

    def execute(self, sql: str, params: Sequence[object] = ()) -> list[tuple[Any, ...]]:
        """Run one read-only query on ``merged`` and return all rows.

        Raises:
            QueryTimeout: the query ran past ``limits.timeout_s``.
            ExploreError: the view was closed (evicted from its cache).
        """
        import duckdb

        with self._lock:
            if self._closed:
                raise ExploreError(f"The view of {self.label} was closed; open the project again.")
            timer = threading.Timer(self.limits.timeout_s, self.con.interrupt)
            timer.daemon = True
            timer.start()
            try:
                return self.con.execute(sql, list(params)).fetchall()
            except duckdb.InterruptException as exc:
                raise QueryTimeout(
                    f"A query on {self.label} ran longer than {self.limits.timeout_s:g} s and was stopped. "
                    "Narrow it with a where condition, fewer measures or columns, or a sample."
                ) from exc
            finally:
                timer.cancel()
                self.last_used = time.monotonic()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self.con.close()


def quote_ident(column: str) -> str:
    """Double-quote a column name for SQL. Only ever called on names that are columns of ``merged``."""
    return '"' + column.replace('"', '""') + '"'


def round_sig(value: Any, digits: int = 4) -> Any:
    """Round a float to ``digits`` significant digits (the form the assistant quotes); pass others through.

    NaN and infinities become ``None`` so results stay valid JSON.
    """
    if isinstance(value, bool) or not isinstance(value, float | Decimal):
        return value
    x = float(value)
    if not math.isfinite(x):
        return None
    if x == 0.0:
        return 0.0
    return round(x, digits - 1 - math.floor(math.log10(abs(x))))


# --------------------------------------------------------------------------- sources


def select_one_tracking_run_per_scene(sources: DataSources) -> tuple[DataSources, tuple[str, ...]]:
    """Keep ONE tracking run per scene in ``sources`` (the newest LUT), never a union of runs.

    The Data Viewer store's rule (``track_data._runs_per_scene``): a run is the folder holding
    ``object_id_to_track_id.csv``; its scene is the folder name's last delimited ``S<n>`` token,
    else the scene its LUT names (``Pos1_C1`` and ``Pos1_C2`` are both ``Pos1``). The
    tracking-statistics file comes only from that same folder: a scene whose LUT folder has
    none gets none rather than another run's (logged). Returns the narrowed sources and the
    selected run folders relative to ``<project>/tracked``. Idempotent.
    """
    tracked = Path(sources.project_root) / "tracked" if sources.project_root else None
    runs = tracking_runs_from_files(sources.lut_globs, sources.tracking_stats_globs, tracked)
    luts, stats = _select_tracking_runs(runs, None)
    names = {run.lut: run.name for run in runs if run.lut}
    narrowed = replace(sources, lut_globs=luts, tracking_stats_globs=stats)
    return narrowed, tuple(names[lut] for lut in luts)


def _discover(root: Path) -> tuple[DataSources, tuple[str, ...]]:
    """Sources with every classifier run (newest primary) and one tracking run per scene."""
    runs = [name for name, _ in list_prediction_sources(root)]
    sources = discover_sources(root, extra_predictions_names=runs[1:])
    if not sources.has_features:
        raise FileNotFoundError(
            f"No features table under {root / _FEATURES_DIRNAME}. Run feature extraction first, "
            "or pass the project folder that holds features/."
        )
    return select_one_tracking_run_per_scene(sources)


def _feature_files(sources: DataSources) -> list[Path]:
    pattern = sources.features_glob
    if any(ch in pattern for ch in "*?["):
        return sorted(Path(p) for p in glob.glob(pattern))
    return [Path(pattern)]


def _file_key(path: Path) -> str:
    try:
        st = path.stat()
        return f"{os.path.normcase(os.path.abspath(path))}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        return f"{os.path.normcase(os.path.abspath(path))}|missing"


def _cache_key(sources: DataSources) -> str:
    """Hash of everything the merged table is built from (see the module docstring)."""
    parts = [f"v{ENGINE_CACHE_VERSION}", f"primary={sources.predictions_name}"]
    parts += [f"extra={s.name}" for s in sources.extra_predictions]
    files = [
        *_feature_files(sources),
        *map(Path, sources.lut_globs),
        *map(Path, sources.tracking_stats_globs),
        *map(Path, sources.predictions_globs),
        *(Path(g) for s in sources.extra_predictions for g in s.globs),
        *map(Path, sources.metadata_files),
    ]
    parts += sorted(_file_key(p) for p in files)
    return hashlib.sha1("\n".join(parts).encode("utf-8"), usedforsecurity=False).hexdigest()


# --------------------------------------------------------------------------- cache


def _norm(path: Path) -> str:
    return os.path.normcase(os.path.abspath(path))


def candidate_cache_dirs(project_root: str | os.PathLike[str], cache_root: str | os.PathLike[str] | None) -> list[Path]:
    """Where a project's merged cache may live, first writable one wins.

    A ``cache_root`` gets one folder per project, like the per-user fallback: a build prunes
    the other caches in its folder, so projects sharing one would delete each other's.

    Raises:
        ExploreError: ``cache_root`` is inside the project's ``features/`` directory.
    """
    root = Path(project_root)
    digest = hashlib.sha1(_norm(root).encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
    if cache_root is not None:
        dirs = [Path(cache_root) / digest]
    else:
        dirs = [root / PRESETS_DIRNAME / CACHE_DIRNAME, USER_CACHE_HOME / digest]
    features_dir = Path(_norm(root / _FEATURES_DIRNAME))
    for d in dirs:
        if Path(_norm(d)).is_relative_to(features_dir):
            raise ExploreError(
                f"Refusing to cache in {d}: the Data Viewer adopts any *features*.parquet inside "
                f"{root / _FEATURES_DIRNAME} as the project's features table. Pass a cache_root outside it."
            )
    return dirs


def _sql_str(value: str | Path) -> str:
    text = value.as_posix() if isinstance(value, Path) else value
    return text.replace("'", "''")


def _footer_key(con: duckdb.DuckDBPyConnection, path: Path) -> tuple[str | None, int]:
    """``(key, num_rows)`` from a cache file's footer; ``(None, 0)`` when unreadable or foreign."""
    import duckdb

    p = _sql_str(path)
    try:
        rows = con.execute(f"SELECT num_rows FROM parquet_file_metadata('{p}')").fetchone()
        kv = con.execute(f"SELECT key, value FROM parquet_kv_metadata('{p}')").fetchall()
    except duckdb.Error as exc:
        logger.debug("Explore cache %s is unreadable: %s", path, exc)
        return None, 0
    found = {bytes(k).decode("utf-8", "replace"): bytes(v).decode("utf-8", "replace") for k, v in kv}
    if rows is None or found.get(_KV_VERSION) != str(ENGINE_CACHE_VERSION):
        return None, 0
    return found.get(_KV_KEY), int(rows[0])


def _find_cached(dirs: list[Path], name: str, key: str) -> Path | None:
    import duckdb

    con = duckdb.connect()
    try:
        for d in dirs:
            hit = d / name
            if not hit.is_file():
                continue
            found, _ = _footer_key(con, hit)
            if found == key:
                return hit
            logger.warning("Discarding unreadable explore cache %s; it will be rebuilt", hit)
            _unlink_quietly(hit)
    finally:
        con.close()
    return None


def _reserve_tmp(dirs: list[Path], name: str) -> Path:
    tried: list[str] = []
    for d in dirs:
        probe = d
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        if not os.access(probe, os.W_OK):
            tried.append(f"{d} (not writable)")
            continue
        tmp = d / f"{name}.{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp"
        try:
            d.mkdir(parents=True, exist_ok=True)
            tmp.open("xb").close()
        except OSError as exc:
            tried.append(f"{d} ({exc})")
            continue
        return tmp
    raise PermissionError(
        "No writable directory for the exploration cache; tried: " + "; ".join(tried) + ". Pass cache_root=<dir>."
    )


def _open_store(sources: DataSources) -> TrackDataStore:
    """The viewer's store over ``sources``; the cache is copied out of its ``merged`` relation."""
    return TrackDataStore(sources)


def _copy_store_to_parquet(sources: DataSources, dest: Path, key: str) -> int:
    """Build the store and COPY its ``merged`` table to ``dest``; return the rows copied.

    Float NaN is written as NULL, so "missing" is one predicate (``IS NULL``) everywhere in the
    engine and every aggregate skips it. A missing-count query over the plate's 654 columns
    took 2.52 s with ``IS NULL OR isnan(x)`` filters and 0.14 s as ``COUNT(*) - COUNT(x)``.
    """
    store = _open_store(sources)
    try:
        # TrackDataStore exposes no public connection; COPY needs the one holding ``merged``.
        con = store._con
        types = {r[0]: r[1] for r in con.execute(f"DESCRIBE {MERGED}").fetchall()}
        floats = [c for c, t in types.items() if t.upper().startswith(_FLOAT_TYPES)]
        swap = ", ".join(f"NULLIF({quote_ident(c)}, CAST('NaN' AS {types[c]})) AS {quote_ident(c)}" for c in floats)
        select = f"SELECT * REPLACE ({swap}) FROM {MERGED}" if floats else f"SELECT * FROM {MERGED}"
        kv = f"{_KV_VERSION}: '{ENGINE_CACHE_VERSION}', {_KV_KEY}: '{key}'"
        row = con.execute(
            f"COPY ({select}) TO '{_sql_str(dest)}' (FORMAT parquet, COMPRESSION zstd, KV_METADATA {{{kv}}})"
        ).fetchone()
        return int(row[0]) if row else 0
    finally:
        store.close()


def _replace_into_place(tmp: Path, final: Path) -> None:
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(tmp, final)
            return
        except PermissionError:
            if attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(0.1 * 2**attempt)


def _build_cache(sources: DataSources, dirs: list[Path], name: str, key: str) -> Path:
    import duckdb

    tmp = _reserve_tmp(dirs, name)
    final = tmp.parent / name
    try:
        rows = _copy_store_to_parquet(sources, tmp, key)
        con = duckdb.connect()
        try:
            found, written = _footer_key(con, tmp)
        finally:
            con.close()
        if found != key or written != rows:
            raise RuntimeError(
                f"The exploration cache for {sources.project_root} held {written} rows, not the {rows} copied; "
                "it was deleted. Retry, or check the disk the project is on."
            )
        _replace_into_place(tmp, final)
    finally:
        _unlink_quietly(tmp)
    _prune(final)
    return final


def _prune(keep: Path) -> None:
    """Delete older merged caches next to ``keep`` and temp files of dead builds."""
    now = time.time()
    for p in keep.parent.glob(glob.escape(_CACHE_PREFIX) + "*"):
        if p == keep:
            continue
        try:
            stale_tmp = p.suffix == ".tmp" and now - p.stat().st_mtime > _STALE_TMP_SECONDS
        except OSError:
            continue
        if p.suffix == ".parquet" or stale_tmp:
            _unlink_quietly(p)


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:  # Windows: still open elsewhere; the next prune retries.
        logger.debug("Could not delete %s: %s", path, exc)


def _build_lock(path: Path) -> threading.Lock:
    with _BUILD_LOCKS_GUARD:
        return _BUILD_LOCKS.setdefault(_norm(path), threading.Lock())


def _connect_locked(path: Path, limits: ViewLimits) -> duckdb.DuckDBPyConnection:
    """A connection whose only readable file is ``path``, exposed as the ``merged`` VIEW."""
    import duckdb

    con = duckdb.connect(config={"memory_limit": f"{limits.memory_limit_mb}MB", "threads": limits.threads})
    p = _sql_str(path)
    try:
        con.execute(f"CREATE VIEW {MERGED} AS SELECT * FROM read_parquet('{p}')")
        con.execute(f"SET allowed_paths=['{p}']")
        con.execute("SET enable_external_access=false")
        con.execute("SET lock_configuration=true")
    except duckdb.Error:
        con.close()
        raise
    return con


def _classifier_runs(sources: DataSources, columns: dict[str, str]) -> tuple[ClassifierRun, ...]:
    runs: list[ClassifierRun] = []
    if sources.predictions_name is not None and "predicted_class" in columns:
        conf = "confidence" if "confidence" in columns else None
        runs.append(ClassifierRun(sources.predictions_name, "predicted_class", conf, True))
    for src in sources.extra_predictions:
        cls = f"{PER_RUN_CLASS_PREFIX}{src.suffix}"
        conf_col = f"{PER_RUN_CONF_PREFIX}{src.suffix}"
        if cls in columns:
            runs.append(ClassifierRun(src.name, cls, conf_col if conf_col in columns else None, False))
    return tuple(runs)


def open_view(
    project_root: str | os.PathLike[str],
    *,
    label: str | None = None,
    cache_root: str | os.PathLike[str] | None = None,
    limits: ViewLimits | None = None,
) -> ProjectView:
    """Open one project's merged table, building its parquet cache when needed.

    Args:
        project_root: Project folder (the one holding ``features/``).
        label: Short name used in results; defaults to the folder name.
        cache_root: Where to keep the cache (in a per-project folder under it); ``None`` uses
            ``<project>/.data_viewer/cache/`` or the per-user fallback.
        limits: DuckDB limits; ``None`` uses :func:`default_limits`.

    Raises:
        FileNotFoundError: the project has no features table.
        ExploreError: ``cache_root`` is inside ``features/``.
        PermissionError: no candidate cache directory is writable.
    """
    root = Path(project_root)
    t0 = time.perf_counter()
    sources, tracking_runs = _discover(root)
    key = _cache_key(sources)
    dirs = candidate_cache_dirs(root, cache_root)
    name = f"{_CACHE_PREFIX}{key[:16]}.parquet"
    state: CacheState = "hit"
    with _build_lock(dirs[0] / name):
        path = _find_cached(dirs, name, key)
        if path is None:
            state = "built"
            path = _build_cache(sources, dirs, name, key)
    lim = limits or default_limits()
    con = _connect_locked(path, lim)
    columns = {r[0]: r[1] for r in con.execute(f"DESCRIBE {MERGED}").fetchall()}
    view = ProjectView(
        project_root=root,
        label=label or root.name,
        sources=sources,
        cache_path=path,
        cache_state=state,
        open_seconds=time.perf_counter() - t0,
        columns=columns,
        classifier_runs=_classifier_runs(sources, columns),
        tracking_runs=tracking_runs,
        limits=lim,
        key=key,
        con=con,
    )
    logger.info(
        "Explore view of %s: %s cache %s (%d columns) in %.2f s",
        view.label,
        state,
        path,
        len(columns),
        view.open_seconds,
    )
    return view


class ViewCache:
    """An LRU of open :class:`ProjectView` objects, one per project folder.

    ``get`` returns the cached view while the project's inputs are unchanged and reopens it
    when they changed (or its cache file is gone). At most ``max_views`` stay open; a view
    unused for ``idle_seconds`` is closed on the next call. Thread-safe.
    """

    def __init__(
        self,
        *,
        max_views: int = 4,
        idle_seconds: float = 900.0,
        cache_root: str | os.PathLike[str] | None = None,
        limits: ViewLimits | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_views < 1:
            raise ValueError(f"max_views must be at least 1, got {max_views}.")
        self.max_views = max_views
        self.idle_seconds = idle_seconds
        self.cache_root = cache_root
        self.limits = limits
        self._clock = clock
        self._views: OrderedDict[str, ProjectView] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._views)

    def get(self, project_root: str | os.PathLike[str], *, label: str | None = None) -> ProjectView:
        """The open view of ``project_root``, opening or reopening it as needed."""
        k = _norm(Path(project_root))
        with self._lock:
            self._evict_idle_locked()
            view = self._views.get(k)
            if view is not None and self._is_current(view):
                self._views.move_to_end(k)
                view.last_used = self._clock()
                if label:
                    view.label = label
                return view
            if view is not None:
                self._views.pop(k).close()
            view = open_view(project_root, label=label, cache_root=self.cache_root, limits=self.limits)
            view.last_used = self._clock()
            self._views[k] = view
            while len(self._views) > self.max_views:
                _, oldest = self._views.popitem(last=False)
                oldest.close()
            return view

    def evict_idle(self) -> list[str]:
        """Close views idle for longer than ``idle_seconds``; return their labels."""
        with self._lock:
            return self._evict_idle_locked()

    def close(self) -> None:
        with self._lock:
            for view in self._views.values():
                view.close()
            self._views.clear()

    def _evict_idle_locked(self) -> list[str]:
        now = self._clock()
        gone = [k for k, v in self._views.items() if now - v.last_used > self.idle_seconds]
        labels = []
        for k in gone:
            view = self._views.pop(k)
            labels.append(view.label)
            view.close()
        return labels

    @staticmethod
    def _is_current(view: ProjectView) -> bool:
        if view.closed or not view.cache_path.is_file():
            return False
        try:
            sources, _ = _discover(view.project_root)
        except FileNotFoundError:
            return False
        return _cache_key(sources) == view.key


# --------------------------------------------------------------------------- column semantics
# Local stand-in for bfs2.analytics.feature_semantics (in flight): same names, a subset of fields.

Family = Literal[
    "morphology",
    "intensity",
    "texture",
    "location",
    "neighbors",
    "tracking",
    "classifier",
    "embedding",
    "id",
    "metadata",
    "other",
]
Source = Literal["gpu", "cp", "emb", "other"]
DataType = Literal[
    "timelapse_tracked",
    "timelapse_untracked",
    "plate",
    "single_timepoint_multiscene",
    "single_timepoint",
]

_ID_COLUMNS = frozenset(
    {"scene_id", "scene_key", "scene", "position", "object_id", "timepoint", "track_id", "parent_id", "label_id"}
)
_CLASSIFIER_COLUMNS = frozenset({"predicted_class", "predicted_class_id", "confidence"})
_CHANNEL_GRAMMAR = re.compile(
    r"^(?P<source>gpu|cp)_(?P<measure>.+?)_C(?P<ch>\d+)(?:xC(?P<ch2>\d+))?"
    r"(?:_(?P<comp>[A-Za-z][A-Za-z0-9]*)(?:_(?P<chain>.+))?)?$"
)
_GPU_LOCATION = re.compile(r"^(?:centroid|bbox)_")
_GPU_INTENSITY = re.compile(r"^(?:int_|min$|max$)")
_CP_TEXTURE = re.compile(
    r"^(?:Texture_.+|Granularity_\d+|"
    r"(?:AngularSecondMoment|Contrast|Correlation|Variance|InverseDifferenceMoment|SumAverage|SumVariance"
    r"|SumEntropy|Entropy|DifferenceVariance|DifferenceEntropy|InfoMeas[12])_\d+_\d+(?:_\d+)?)$"
)
_CP_LOCATION = re.compile(r"^(?:Location_.+|Center_[XYZ]|BoundingBox(?:Minimum|Maximum)_[XYZ])$")
_CP_INTENSITY = re.compile(r"^(?:Intensity_.+|RadialDistribution_.+|Correlation_.+)$")
_CP_NEIGHBORS = re.compile(
    r"^(?:Neighbors_.+|NumberOfNeighbors|PercentTouching|FirstClosestDistance|SecondClosestDistance"
    r"|AngleBetweenNeighbors|NeighborLabelIDs)$"
)
_CP_ID = re.compile(r"ObjectNumber|^Number_Object")
_BARCODE = re.compile(r"^\d{10}$")
_DATE = re.compile(r"^\d{8}$")
_INSTRUMENT = re.compile(r"^[A-Za-z]{2,}\d+$")
_NOT_INSTRUMENT = re.compile(r"^(?:tp|TP|Tp)\d+$")


class ColumnResolutionError(ExploreError):
    """A column name that matches no column, or several; carries the candidates or suggestions."""

    def __init__(self, message: str, *, candidates: Sequence[str] = (), suggestions: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.candidates = list(candidates)
        self.suggestions = list(suggestions)


@dataclass(frozen=True)
class ColumnInfo:
    """What a column is, parsed from its name: family, source, channel, compartment, stem."""

    column: str
    source: Source
    family: Family
    channel: str | None
    compartment: str | None
    image_chain: str | None
    stem: str


def classify_column(name: object) -> ColumnInfo:
    """Classify one column of a BFS feature table by its name (see feature_semantics)."""
    col = str(name)
    if col in _ID_COLUMNS:
        return ColumnInfo(col, "other", "id", None, None, None, col)
    if col in _CLASSIFIER_COLUMNS or col.startswith((PER_RUN_CLASS_PREFIX, PER_RUN_CONF_PREFIX)):
        return ColumnInfo(col, "other", "classifier", None, None, None, col)
    if col.startswith("Metadata_") or col in {"dataset_id", "project"}:
        return ColumnInfo(col, "other", "metadata", None, None, None, col)
    if col.startswith("trk_"):
        return ColumnInfo(col, "other", "tracking", None, None, None, col)
    if col.startswith("emb_"):
        return ColumnInfo(col, "emb", "embedding", None, None, None, col)
    m = _CHANNEL_GRAMMAR.match(col)
    if m is None:
        return ColumnInfo(col, "other", "other", None, None, None, col)
    source: Source = "gpu" if m["source"] == "gpu" else "cp"
    measure = m["measure"]
    channel = f"C{m['ch']}" + (f"xC{m['ch2']}" if m["ch2"] else "")
    chain = m["chain"]
    stem = col[: -(len(chain) + 1)] if chain else col
    family: Family
    if source == "gpu":
        if _GPU_LOCATION.match(measure):
            family = "location"
        elif _GPU_INTENSITY.match(measure):
            family = "intensity"
        else:
            family = "morphology"
    elif _CP_ID.search(measure):
        family = "id"
    elif _CP_TEXTURE.match(measure):
        family = "texture"
    elif _CP_LOCATION.match(measure):
        family = "location"
    elif _CP_INTENSITY.match(measure):
        family = "intensity"
    elif _CP_NEIGHBORS.match(measure):
        family = "neighbors"
    else:
        family = "morphology"
    return ColumnInfo(col, source, family, channel, m["comp"], chain, stem)


def common_suffix(columns: Iterable[object]) -> str:
    """The image-chain suffix most columns repeat (with its leading ``_``), or ``""``."""
    counts = Counter(info.image_chain for info in map(classify_column, columns) if info.image_chain)
    if not counts:
        return ""
    chain, n = counts.most_common(1)[0]
    return f"_{chain}" if n >= 2 else ""


def resolve_column(name: str, columns: Sequence[object]) -> str:
    """The one column ``name`` refers to: exact, or a unique ``_``-bounded prefix (its stem).

    Case is ignored only when the case-sensitive lookup finds nothing.

    Raises:
        ColumnResolutionError: listing the candidates for an ambiguous name, or close-match
            suggestions for an unknown one.
    """
    names = list(dict.fromkeys(str(c) for c in columns))
    query = str(name).strip()
    if query in names:
        return query

    def lookup(fold: bool) -> list[str]:
        q = query.lower() if fold else query
        keyed = [(c.lower() if fold else c, c) for c in names]
        exact = [c for k, c in keyed if k == q]
        return exact or [c for k, c in keyed if k.startswith(q + "_")]

    matches = lookup(fold=False) or lookup(fold=True)
    if len(matches) == 1:
        return matches[0]
    if matches:
        shown = ", ".join(matches[:10]) + (f", ... ({len(matches)} in total)" if len(matches) > 10 else "")
        raise ColumnResolutionError(
            f"Column {query!r} is ambiguous: it matches {len(matches)} columns ({shown}). Pass one of them exactly.",
            candidates=matches,
        )
    pool = list(dict.fromkeys([*names, *(classify_column(c).stem for c in names)]))
    suggestions = difflib.get_close_matches(query, pool, n=5, cutoff=0.6)
    hint = (
        f" Did you mean: {', '.join(suggestions)}?" if suggestions else f" No close match among {len(names)} columns."
    )
    raise ColumnResolutionError(f"Unknown column {query!r}.{hint}", suggestions=suggestions)


def _valid_date(token: str) -> bool:
    if not _DATE.match(token):
        return False
    year, month, day = int(token[:4]), int(token[4:6]), int(token[6:])
    return 1990 <= year < 2100 and 1 <= month <= 12 and 1 <= day <= 31


def scene_name_tokens(scene_id: object) -> dict[str, str | None]:
    """Barcode (10 digits), date (yyyymmdd) and instrument (``Nikon1``) parsed from a scene name.

    Values are parsed from the name, not measured; ``source`` says so.
    """
    tokens = re.split(r"[_\s]+", str(scene_id))
    barcode = next((t for t in tokens if _BARCODE.match(t)), None)
    date = next((t for t in tokens if _valid_date(t)), None)
    instrument = next(
        (t for t in tokens if _INSTRUMENT.match(t) and not _NOT_INSTRUMENT.match(t) and not re.match(r"^S\d+$", t)),
        None,
    )
    return {"barcode": barcode, "date": date, "instrument": instrument, "source": "parsed"}


def infer_data_type(n_timepoints: int, n_tracked_rows: int, n_scenes: int, has_well_ids: bool) -> DataType:
    """Timelapse (tracked or not) when there is more than one timepoint, else plate / multi-scene / single."""
    if n_timepoints > 1:
        return "timelapse_tracked" if n_tracked_rows > 0 else "timelapse_untracked"
    if has_well_ids:
        return "plate"
    return "single_timepoint_multiscene" if n_scenes > 1 else "single_timepoint"
