"""Sidecar parquet cache for CSV feature tables (Data Viewer).

A Data Viewer store over a features CSV re-parses the whole CSV on every
launch: about 29 s for a 3.4 GB, 1943-column table, which loads from the same
data as zstd parquet in about 5 s. :func:`cached_parquet` converts the CSV
once, with DuckDB ``COPY``, and returns the parquet path on every later call.

- **Key.** An entry is keyed on the source's absolute path, size, ``mtime_ns``
  and :data:`CACHE_VERSION`. The key is part of the file name, so a changed
  source maps to a new file and never overwrites a file another viewer may
  have open; it is also embedded in the parquet footer (key/value metadata) and
  checked on every hit, so a truncated or foreign file is deleted and rebuilt.
- **Layout.** DuckDB's default row groups (122,880 rows). Smaller ones read
  far slower for wide tables: 1943 columns x 123k rows load in 4.5 s at the
  default, 18.8 s at 8,192 rows and 64 s at 4,096.
- **Location.** ``<project_root>/.data_viewer/cache/`` (the directory the
  presets already use), falling back to
  ``~/.bfs2/cache/data_viewer/<sha1(project_root)>/`` when the project is not
  writable. Never under ``features/``: ``track_data._resolve_features`` adopts
  any ``*features*.parquet`` there as THE features table.
- **Writes.** To a uniquely named temp file in the cache directory, validated
  (DuckDB's ``COPY`` row count against the written footer), then
  ``os.replace``-d into place. Concurrent builders of the same entry each write
  their own temp file; whoever replaces last wins with identical content. The
  source CSV is only ever read.

The CSV is read with exactly the scan the viewer uses
(``read_csv_auto(..., union_by_name=true)``), so column names, order, types and
row order match a store built from the CSV. Bump :data:`CACHE_VERSION` if that
scan's options ever change.
"""

from __future__ import annotations

import glob
import hashlib
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from .presets import PRESETS_DIRNAME

if TYPE_CHECKING:
    import duckdb

logger = logging.getLogger(__name__)

__all__ = [
    "CACHE_VERSION",
    "CacheState",
    "CacheStatus",
    "cache_status",
    "cached_parquet",
]

# Bump when the conversion changes what a cached file contains (reader options,
# compression, metadata layout): every existing entry then misses and rebuilds.
CACHE_VERSION = 1
CACHE_DIRNAME = "cache"
USER_CACHE_HOME = Path.home() / ".bfs2" / "cache" / "data_viewer"

_FEATURES_DIRNAME = "features"
_KV_VERSION = "bfs2_cache_version"
_KV_PATH = "bfs2_source_path"
_KV_SIZE = "bfs2_source_size"
_KV_MTIME = "bfs2_source_mtime_ns"
# A temp file this old belongs to a conversion that died; a live one is written
# continuously, so its mtime stays recent.
_STALE_TMP_SECONDS = 6 * 3600
# Windows refuses os.replace while anything (a virus scanner, a viewer reading a
# concurrent builder's file) holds the target or the temp file open.
_REPLACE_ATTEMPTS = 5
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")

CacheState = Literal["fresh", "stale", "missing"]


@dataclass(frozen=True)
class CacheStatus:
    """What :func:`cached_parquet` would do for a CSV, without doing it.

    ``state`` is ``"fresh"`` (a valid entry exists at ``cache_path``),
    ``"stale"`` (an entry exists for an older version of the source, or is
    unreadable; the next call rebuilds it) or ``"missing"`` (``cache_path`` is
    where the next call writes first). ``cache_bytes`` and ``rows`` are set only
    when ``state`` is ``"fresh"``.
    """

    source: Path
    cache_path: Path
    state: CacheState
    source_bytes: int
    cache_bytes: int | None = None
    rows: int | None = None


@dataclass(frozen=True)
class _SourceKey:
    path: str
    size: int
    mtime_ns: int

    def metadata(self) -> dict[str, str]:
        return {
            _KV_VERSION: str(CACHE_VERSION),
            _KV_PATH: self.path,
            _KV_SIZE: str(self.size),
            _KV_MTIME: str(self.mtime_ns),
        }


def cached_parquet(csv: str | os.PathLike[str], *, cache_root: str | os.PathLike[str] | None = None) -> Path:
    """Return a parquet copy of the features CSV ``csv``, converting it if needed.

    Args:
        csv: A features CSV, normally ``<project_root>/features/<name>.csv``.
        cache_root: Directory to keep the parquet in. ``None`` uses
            ``<project_root>/.data_viewer/cache/``, or the per-user fallback when
            the project is not writable.

    Returns:
        Path of a zstd parquet file with the same columns, types and rows as
        ``read_csv_auto(csv, union_by_name=true)``.

    Raises:
        FileNotFoundError: ``csv`` does not exist.
        ValueError: ``csv`` is not a ``.csv`` file, or ``cache_root`` is inside
            the project's ``features/`` directory.
        PermissionError: no candidate cache directory is writable.
        RuntimeError: the CSV changed while it was being converted, or the
            written parquet's row count disagreed with the CSV's twice.
        duckdb.Error: DuckDB could not parse the CSV (a store built straight
            from the CSV fails the same way).
    """
    src = _require_csv(csv)
    key = _source_key(src)
    dirs = _candidate_dirs(src, cache_root)
    name = _cache_name(src, key)
    con = _connect()
    try:
        for d in dirs:
            hit = d / name
            if not hit.is_file():
                continue
            if _footer_rows(con, hit, key) is not None:
                logger.debug("Feature cache hit for %s: %s", src, hit)
                return hit
            logger.warning("Discarding unreadable feature cache %s; rebuilding it from %s", hit, src)
            _unlink_quietly(hit)
        return _build(con, src, key, dirs, name)
    finally:
        con.close()


def cache_status(csv: str | os.PathLike[str], *, cache_root: str | os.PathLike[str] | None = None) -> CacheStatus:
    """Report whether :func:`cached_parquet` would hit, rebuild or build for ``csv``.

    Read-only: creates no directory and deletes nothing. Takes the same
    arguments, and raises the same ``FileNotFoundError``/``ValueError``, as
    :func:`cached_parquet`.
    """
    src = _require_csv(csv)
    key = _source_key(src)
    dirs = _candidate_dirs(src, cache_root)
    name = _cache_name(src, key)
    con = _connect()
    try:
        for d in dirs:
            hit = d / name
            if hit.is_file():
                rows = _footer_rows(con, hit, key)
                if rows is not None:
                    return CacheStatus(src, hit, "fresh", key.size, hit.stat().st_size, rows)
    finally:
        con.close()
    prefix = _cache_prefix(src)
    for d in dirs:
        older = sorted(d.glob(glob.escape(prefix) + "*.parquet")) if d.is_dir() else []
        if older:
            return CacheStatus(src, older[0], "stale", key.size)
    return CacheStatus(src, dirs[0] / name, "missing", key.size)


# --------------------------------------------------------------------- helpers
def _require_csv(csv: str | os.PathLike[str]) -> Path:
    src = Path(csv)
    if src.suffix.lower() != ".csv":
        raise ValueError(
            f"Only CSV feature tables are cached, got {src}. A parquet features table is already fast to load; "
            "pass the resolved features CSV (features/<name>.csv)."
        )
    if not src.is_file():
        raise FileNotFoundError(f"Features CSV {src} does not exist. Run feature extraction, or pick another project.")
    return src


def _norm(path: Path) -> str:
    """Absolute, case-normalized path text: the identity of a file in a key."""
    return os.path.normcase(os.path.abspath(path))


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()


def _source_key(src: Path) -> _SourceKey:
    st = src.stat()
    return _SourceKey(_norm(src), st.st_size, st.st_mtime_ns)


def _project_root_for(src: Path) -> Path:
    """``<root>`` for ``<root>/features/<name>.csv``; the CSV's own directory otherwise."""
    parent = src.parent
    return parent.parent if parent.name.lower() == _FEATURES_DIRNAME else parent


def _candidate_dirs(src: Path, cache_root: str | os.PathLike[str] | None) -> list[Path]:
    root = _project_root_for(src)
    if cache_root is not None:
        dirs = [Path(cache_root)]
    else:
        dirs = [root / PRESETS_DIRNAME / CACHE_DIRNAME, USER_CACHE_HOME / _sha1(_norm(root))[:16]]
    features_dir = Path(_norm(root / _FEATURES_DIRNAME))
    for d in dirs:
        if Path(_norm(d)).is_relative_to(features_dir):
            raise ValueError(
                f"Refusing to cache {src.name} in {d}: the Data Viewer adopts any *features*.parquet inside "
                f"{root / _FEATURES_DIRNAME} as the project's features table. Pass a cache_root outside it."
            )
    return dirs


def _cache_prefix(src: Path) -> str:
    """File-name prefix shared by every entry (and temp file) of one source path."""
    stem = _UNSAFE_NAME_CHARS.sub("_", src.stem)[:80]
    return f"{stem}.{_sha1(_norm(src))[:12]}."


def _cache_name(src: Path, key: _SourceKey) -> str:
    version = _sha1(f"{key.path}|{key.size}|{key.mtime_ns}|{CACHE_VERSION}")[:16]
    return f"{_cache_prefix(src)}{version}.parquet"


def _connect() -> duckdb.DuckDBPyConnection:
    try:
        import duckdb
    except ImportError as exc:  # pragma: no cover - import guard
        raise ImportError("DuckDB required for the Data Viewer. Install with: pip install duckdb") from exc
    return duckdb.connect()


def _sql_str(value: str | Path) -> str:
    text = value.as_posix() if isinstance(value, Path) else value
    return text.replace("'", "''")


def _footer_rows(con: duckdb.DuckDBPyConnection, path: Path, key: _SourceKey) -> int | None:
    """Row count of a cache file whose footer carries ``key``; ``None`` if unreadable or foreign."""
    import duckdb

    p = _sql_str(path)
    try:
        row = con.execute(f"SELECT num_rows FROM parquet_file_metadata('{p}')").fetchone()
        kv = con.execute(f"SELECT key, value FROM parquet_kv_metadata('{p}')").fetchall()
    except duckdb.Error as exc:
        logger.debug("Feature cache %s is unreadable: %s", path, exc)
        return None
    found = {bytes(k).decode("utf-8", "replace"): bytes(v).decode("utf-8", "replace") for k, v in kv}
    if row is None or any(found.get(k) != v for k, v in key.metadata().items()):
        return None
    return int(row[0])


def _copy_csv_to_parquet(con: duckdb.DuckDBPyConnection, src: Path, dest: Path, key: _SourceKey) -> int:
    """Write ``src`` to ``dest`` as zstd parquet carrying ``key``; return the rows DuckDB copied."""
    kv = ", ".join(f"{k}: '{_sql_str(v)}'" for k, v in key.metadata().items())
    copied = con.execute(
        f"COPY (SELECT * FROM read_csv_auto('{_sql_str(src)}', union_by_name=true)) "
        f"TO '{_sql_str(dest)}' (FORMAT parquet, COMPRESSION zstd, KV_METADATA {{{kv}}})"
    ).fetchone()[0]
    return int(copied)


def _reserve_tmp(dirs: list[Path], name: str) -> Path:
    """Create an empty, uniquely named temp file in the first writable directory."""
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
        "No writable directory for the features parquet cache; tried: "
        + "; ".join(tried)
        + ". Pass cache_root=<a writable directory>."
    )


def _build(con: duckdb.DuckDBPyConnection, src: Path, key: _SourceKey, dirs: list[Path], name: str) -> Path:
    for _ in range(2):
        tmp = _reserve_tmp(dirs, name)
        final = tmp.parent / name
        t0 = time.perf_counter()
        try:
            rows = _copy_csv_to_parquet(con, src, tmp, key)
            if _source_key(src) != key:
                raise RuntimeError(
                    f"{src} changed while it was being converted to parquet, so the cache was discarded. "
                    "Re-open the Data Viewer once the features stage has finished writing it."
                )
            written = _footer_rows(con, tmp, key)
            if written == rows:
                _commit(con, tmp, final, key)
        finally:
            _unlink_quietly(tmp)  # no-op once it has been replaced into place
        if written == rows:
            logger.info(
                "Cached features CSV %s (%d rows, %.0f MB) as parquet %s (%.0f MB) in %.1f s",
                src,
                rows,
                key.size / 1e6,
                final,
                final.stat().st_size / 1e6,
                time.perf_counter() - t0,
            )
            _prune(final, src)
            return final
        logger.warning("Parquet cache of %s held %s rows, not the %d DuckDB copied; deleted it", src, written, rows)
    raise RuntimeError(
        f"Converting {src} to parquet wrote the wrong number of rows twice, so nothing was cached. "
        "Load the features CSV directly."
    )


def _commit(con: duckdb.DuckDBPyConnection, tmp: Path, final: Path, key: _SourceKey) -> None:
    """``os.replace`` with retries for Windows sharing violations.

    If the target is already a valid entry for ``key`` (a concurrent builder
    won the race and a viewer has its file open), ours is dropped instead.
    """
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(tmp, final)
            return
        except PermissionError:
            if final.is_file() and _footer_rows(con, final, key) is not None:
                _unlink_quietly(tmp)
                return
            if attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(0.1 * 2**attempt)


def _prune(keep: Path, src: Path) -> None:
    """Delete older entries for ``src`` and temp files left by dead conversions."""
    now = time.time()
    for p in keep.parent.glob(glob.escape(_cache_prefix(src)) + "*"):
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
    except OSError as exc:  # Windows: still open in a viewer; the next prune retries.
        logger.debug("Could not delete %s: %s", path, exc)
