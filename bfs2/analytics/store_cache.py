"""Persistent on-disk cache of the Data Viewer's merged table.

:class:`~bfs2.analytics.track_data.TrackDataStore` merges the features table with
the tracking LUTs, the tracking statistics and the classifier predictions into one
``merged`` DuckDB table. Building it parses the (often multi-GB) features CSV and
runs every join again on each open: 8-10 s on a 645k-object lattice series and
~38 s on a 4.3 GB / 1,960-column project. This module persists the merged table as
zstd parquet under ``<project>/.data_viewer/cache/`` so a later open with the same
inputs creates ``merged`` as a VIEW over that file in well under a second.

**Key.** A cache entry is keyed by a SHA-256 over every input the merge reads:
each file's project-relative path, size and ``mtime_ns`` (features, LUTs,
tracking statistics, primary and extra prediction runs, and the per-scene
metadata inputs: ``.data_viewer/plate_map.csv``, ``.data_viewer/metadata_overrides.csv``
and the ``paths_csv/`` file lists), the classifier selection (primary run name,
extra run names/suffixes, file order), the DuckDB version (CSV type sniffing can
change between versions), a fingerprint of the merge-building source code, and
:data:`STORE_CACHE_VERSION`. Any change to any of them is a miss, so the cache can
never serve a merge built from other inputs. One deliberate exception: the
harvested acquisition facts (:mod:`bfs2.analytics.scene_metadata`) also read run
manifests and OME-Zarr provenance, which every pipeline run adds to; they are not
keyed, so such facts refresh when the features table (or anything above) changes.

**Racy inputs.** ``(size, mtime)`` cannot tell two versions of a file apart when
the second write lands in the same timestamp tick as the first. Like git's
"racily clean" index entries, an entry whose inputs were modified within
:data:`RACY_MARGIN_NS` of the moment they were stat'ed is never written: a file
that old can only change again by moving its mtime. Inputs are stat'ed again
after the build and the cache is not published if anything moved meanwhile.

**VIEW, not TABLE.** Measured on the lattice copy (645,080 rows x 404 columns,
machine shared with other jobs): the VIEW opens in 0.01-0.03 s against 1.21 s to
load the parquet into a table, with the same interaction query mix (0.31 s vs
0.37 s). On the 1,960-column project the VIEW opens in 0.05-0.09 s against 5.2 s
(the table misses the 3 s target), at ~35 ms more per query from binding the wide
file, and it does not hold the whole table in RAM. ``parquet_metadata_cache`` is
switched on so each query does not re-parse the footer; entries are immutable
(the name carries the key), so the cached footer cannot go stale.

**Writes** are atomic (temp file in the cache dir, then ``os.replace``) and never
touch the inputs. The written file's schema and row count are checked against the
source table before it is published, and recorded in a JSON manifest that the read
path checks again. Stale entries (inputs changed, other code/DuckDB version) are
deleted when a new entry is written, other valid selections are kept up to
:data:`MAX_CACHE_ENTRIES`, and an entry still open as a VIEW in this process is
never deleted. Every failure (read-only folder, unreadable or mismatched file)
logs one line and falls back to building the table without the cache.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .track_data import DataSources

logger = logging.getLogger(__name__)

__all__ = [
    "MAX_CACHE_ENTRIES",
    "STORE_CACHE_VERSION",
    "CacheEntry",
    "cache_dir",
    "cache_entry",
    "code_fingerprint",
    "open_cached",
    "prune_cache_dir",
    "release",
    "write_cache",
]

# Bump when the cache FORMAT changes (file layout, manifest fields). Changes to the
# merge SQL itself are picked up automatically through the code fingerprint.
STORE_CACHE_VERSION = 1
CACHE_SUBDIR = Path(".data_viewer") / "cache"
# Valid entries kept per project: the current classifier selection plus the
# previous one, so toggling between two selections hits both ways. Each entry is
# a full copy of the merged table (0.5 GB on the lattice series, 1.3 GB on a
# 1,960-column project), so this stays small.
MAX_CACHE_ENTRIES = 2
# An input modified less than this long before it was stat'ed may still change
# without moving its mtime (FAT has 2 s timestamps), so such an entry is not written.
RACY_MARGIN_NS = 2_000_000_000
# A temp file this old belongs to a write that died (a live write keeps touching it).
ABANDONED_TMP_AGE_S = 3600.0

_ENTRY_PREFIX = "merged-"

# Parquet files currently open as a VIEW by a store in THIS process, with a count
# per path; pruning skips them so a store being swapped out keeps working.
_LIVE: dict[str, int] = {}
_LIVE_LOCK = threading.Lock()


@dataclass(frozen=True)
class CacheEntry:
    """One cache slot: where it lives, its key, and the input stats behind it.

    ``inputs`` holds ``(project-relative path, size, mtime_ns)`` per input file and
    ``payload`` everything the key hashes. ``racy_reason`` is set (and the entry is
    read-only) when an input was modified too recently to be trusted, see
    :data:`RACY_MARGIN_NS`.
    """

    project_root: Path
    key: str
    inputs: tuple[tuple[str, int, int], ...]
    payload: dict[str, Any]
    racy_reason: str | None = None

    @property
    def directory(self) -> Path:
        return cache_dir(self.project_root)

    @property
    def stem(self) -> str:
        return f"{_ENTRY_PREFIX}{self.key[:32]}"

    @property
    def parquet_path(self) -> Path:
        return self.directory / f"{self.stem}.parquet"

    @property
    def manifest_path(self) -> Path:
        return self.directory / f"{self.stem}.json"


def cache_dir(project_root: str | os.PathLike[str]) -> Path:
    """``<project_root>/.data_viewer/cache`` (not created here)."""
    return Path(project_root) / CACHE_SUBDIR


def code_fingerprint(*objects: Any, extra: Any = None) -> str:
    """Hash the source of ``objects`` (plus ``repr(extra)``) into a short hex digest.

    The merge SQL is generated by a handful of functions; hashing their source means
    an edit to any of them invalidates every cache without anyone remembering to bump
    :data:`STORE_CACHE_VERSION`. An object whose source is unavailable (a frozen
    build) contributes only its qualified name.
    """
    h = hashlib.sha256()
    for obj in objects:
        try:
            text = inspect.getsource(obj)
        except (OSError, TypeError):
            text = getattr(obj, "__qualname__", repr(obj))
        h.update(text.encode("utf-8"))
        h.update(b"\0")
    h.update(repr(extra).encode("utf-8"))
    return h.hexdigest()[:16]


def _rel(path: str | Path, root: Path) -> str:
    p = Path(path)
    try:
        return p.relative_to(root).as_posix()
    except ValueError:
        return p.as_posix()


def _input_files(sources: DataSources) -> list[Path]:
    """Every file the merge reads, features first (glob expanded, sorted)."""
    feat = sources.features_glob
    if any(ch in feat for ch in "*?["):
        base = Path(feat)
        features = sorted(base.parent.glob(base.name))
    else:
        features = [Path(feat)]
    extra = [Path(g) for src in sources.extra_predictions for g in src.globs]
    return [
        *features,
        *(Path(p) for p in sources.lut_globs),
        *(Path(p) for p in sources.tracking_stats_globs),
        *(Path(p) for p in sources.predictions_globs),
        *extra,
        *(Path(p) for p in sources.metadata_files),
    ]


def _stat_inputs(root: Path, rel_paths: list[str]) -> tuple[tuple[str, int, int], ...]:
    """``(rel path, size, mtime_ns)`` per input; raises ``OSError`` if one is missing."""
    out = []
    for rel in rel_paths:
        p = Path(rel)
        st = (p if p.is_absolute() else root / p).stat()
        out.append((rel, int(st.st_size), int(st.st_mtime_ns)))
    return tuple(out)


def _duckdb_version() -> str:
    try:
        import duckdb

        return str(duckdb.__version__)
    except ImportError:  # pragma: no cover - the store itself requires duckdb
        return "?"


def cache_entry(sources: DataSources, *, fingerprint: str) -> CacheEntry | None:
    """Build the :class:`CacheEntry` for ``sources``, or ``None`` when caching cannot apply.

    ``None`` when the project root is unknown (a hand-built ``DataSources``) or an
    input cannot be stat'ed. ``fingerprint`` is the merge-code hash from
    :func:`code_fingerprint`.
    """
    if not sources.project_root or not sources.features_glob:
        return None
    root = Path(sources.project_root)
    files = _input_files(sources)
    rel_files = list(dict.fromkeys(_rel(p, root) for p in files))
    now_ns = time.time_ns()
    try:
        inputs = _stat_inputs(root, rel_files)
    except OSError as exc:
        logger.info("Data Viewer store cache off: cannot stat an input (%s)", exc)
        return None
    payload: dict[str, Any] = {
        "version": STORE_CACHE_VERSION,
        "duckdb": _duckdb_version(),
        "code": fingerprint,
        "features": [_rel(sources.features_glob, root), bool(sources.features_is_parquet)],
        "lut": [_rel(p, root) for p in sources.lut_globs],
        "tracking_stats": [_rel(p, root) for p in sources.tracking_stats_globs],
        "predictions": [sources.predictions_name, [_rel(p, root) for p in sources.predictions_globs]],
        "extra_predictions": [[s.name, s.suffix, [_rel(g, root) for g in s.globs]] for s in sources.extra_predictions],
        "metadata": [_rel(p, root) for p in sources.metadata_files],
        "inputs": [list(i) for i in inputs],
    }
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    racy = [(rel, mtime) for rel, _size, mtime in inputs if mtime > now_ns - RACY_MARGIN_NS]
    reason = None
    if racy:
        rel, mtime = racy[0]
        when = "has a modification time in the future" if mtime > now_ns else "was modified less than"
        reason = f"{rel} {when}" + (f" {RACY_MARGIN_NS / 1e9:.0f} s ago" if mtime <= now_ns else "")
        reason += f" (and {len(racy) - 1} more)" if len(racy) > 1 else ""
    return CacheEntry(project_root=root, key=key, inputs=inputs, payload=payload, racy_reason=reason)


def _sql_path(path: Path) -> str:
    return path.as_posix().replace("'", "''")


def _describe(con, sql_from: str) -> list[list[str]]:
    return [[str(r[0]), str(r[1])] for r in con.execute(f"DESCRIBE SELECT * FROM {sql_from}").fetchall()]


def _register_live(path: Path) -> None:
    with _LIVE_LOCK:
        _LIVE[str(path)] = _LIVE.get(str(path), 0) + 1


def release(path: str | Path) -> None:
    """Mark one store's VIEW over ``path`` as closed (see :func:`open_cached`)."""
    with _LIVE_LOCK:
        n = _LIVE.get(str(path), 0) - 1
        if n > 0:
            _LIVE[str(path)] = n
        else:
            _LIVE.pop(str(path), None)


def _is_live(path: Path) -> bool:
    with _LIVE_LOCK:
        return str(path) in _LIVE


def _read_manifest(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _unlink(path: Path) -> bool:
    try:
        path.unlink(missing_ok=True)
        return True
    except OSError:
        # Windows refuses to delete a file another process has open; a later
        # write retries.
        return False


def open_cached(con, entry: CacheEntry, *, table: str = "merged") -> bool:
    """Create ``table`` as a VIEW over ``entry``'s parquet; ``False`` on a miss.

    A hit requires the parquet and its manifest, the manifest's key to equal
    ``entry.key``, and the file's schema and row count to equal the ones recorded
    when it was written. An unreadable or mismatched entry is logged, deleted (unless
    a store in this process still has it open) and reported as a miss, so the
    caller builds the table as if there were no cache. On a hit the file is marked
    live until :func:`release`.
    """
    parquet, manifest_path = entry.parquet_path, entry.manifest_path
    if not parquet.is_file() or not manifest_path.is_file():
        logger.info("Data Viewer store cache miss (%s)", entry.stem)
        return False
    manifest = _read_manifest(manifest_path)
    if manifest is None or manifest.get("key") != entry.key:
        logger.info("Data Viewer store cache miss: manifest %s does not match", manifest_path.name)
        return False
    try:
        con.execute("SET parquet_metadata_cache = true")
        con.execute(f"CREATE OR REPLACE VIEW {table} AS SELECT * FROM read_parquet('{_sql_path(parquet)}')")
        schema = _describe(con, table)
        row = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        rows = int(row[0]) if row else -1
        if schema != manifest.get("schema") or rows != manifest.get("rows"):
            raise ValueError(
                f"file has {rows} rows / {len(schema)} columns, manifest records "
                f"{manifest.get('rows')} rows / {len(manifest.get('schema') or [])} columns"
            )
    except Exception as exc:  # noqa: BLE001 - any failure falls back to the uncached build
        logger.warning("Data Viewer store cache %s is unreadable (%s); rebuilding without it", parquet.name, exc)
        try:
            con.execute(f"DROP VIEW IF EXISTS {table}")
        except Exception:  # noqa: BLE001 - best effort; the caller replaces the table
            pass
        if not _is_live(parquet):
            _unlink(parquet)
            _unlink(manifest_path)
        return False
    _register_live(parquet)
    try:
        # Recency for the keep-N policy in prune_cache_dir (read-only folders: skip).
        os.utime(manifest_path)
    except OSError:
        pass
    return True


def write_cache(con, entry: CacheEntry, *, table: str = "merged", build_seconds: float | None = None) -> Path | None:
    """Write ``table`` to ``entry``'s parquet atomically; returns the path, or ``None``.

    ``con`` should be a cursor of its own (the store runs this on a background
    thread). The file is written to a temp name in the cache dir, its schema and row
    count are checked against ``table``, the inputs are stat'ed again, and only then
    is it renamed into place with its manifest. Stale entries are pruned afterwards.
    Never raises for an expected failure (unwritable folder, schema mismatch,
    inputs changed); each logs one line and returns ``None``.
    """
    if entry.racy_reason:
        logger.info("Data Viewer store cache not written: %s", entry.racy_reason)
        return None
    directory = entry.directory
    token = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
    tmp = directory / f"{entry.stem}.{token}.tmp"
    tmp_manifest = directory / f"{entry.stem}.{token}.json.tmp"
    t0 = time.perf_counter()
    try:
        directory.mkdir(parents=True, exist_ok=True)
        con.execute(f"COPY {table} TO '{_sql_path(tmp)}' (FORMAT parquet, COMPRESSION zstd)")
        source_schema = _describe(con, table)
        file_from = f"read_parquet('{_sql_path(tmp)}')"
        file_schema = _describe(con, file_from)
        row = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        rows = int(row[0]) if row else -1
        file_row = con.execute(f"SELECT COUNT(*) FROM {file_from}").fetchone()
        if file_schema != source_schema or (int(file_row[0]) if file_row else -2) != rows:
            changed = [a for a, b in zip(source_schema, file_schema, strict=False) if a != b][:5]
            logger.warning(
                "Data Viewer store cache not written: parquet does not round-trip the merged "
                "table exactly (first differing columns: %s)",
                changed or "row/column count",
            )
            _unlink(tmp)
            return None
        rel_paths = [i[0] for i in entry.inputs]
        if _stat_inputs(entry.project_root, rel_paths) != entry.inputs:
            logger.info("Data Viewer store cache not written: an input changed while the table was built")
            _unlink(tmp)
            return None
        os.replace(tmp, entry.parquet_path)
        manifest = {
            "key": entry.key,
            "payload": entry.payload,
            "rows": rows,
            "schema": source_schema,
            "build_seconds": build_seconds,
            "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with open(tmp_manifest, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(manifest, fh)
        os.replace(tmp_manifest, entry.manifest_path)
    except Exception as exc:  # noqa: BLE001 - a cache write must never break the viewer
        # A parquet already renamed into place without its manifest is never a hit
        # and is removed by the next prune.
        logger.info("Data Viewer store cache not written to %s: %s", directory, exc)
        _unlink(tmp)
        _unlink(tmp_manifest)
        return None
    size_mb = entry.parquet_path.stat().st_size / 1e6
    logger.info(
        "Data Viewer store cache written: %s (%d rows, %.0f MB) in %.2f s",
        entry.parquet_path.name,
        rows,
        size_mb,
        time.perf_counter() - t0,
    )
    prune_cache_dir(entry)
    return entry.parquet_path


def _manifest_is_current(manifest: dict[str, Any] | None, entry: CacheEntry) -> bool:
    """True when another entry could still be hit: same format/code/DuckDB and inputs unchanged."""
    if manifest is None:
        return False
    payload = manifest.get("payload")
    if not isinstance(payload, dict):
        return False
    for field in ("version", "duckdb", "code"):
        if payload.get(field) != entry.payload.get(field):
            return False
    try:
        recorded = tuple((str(r), int(s), int(m)) for r, s, m in payload.get("inputs", []))
        return _stat_inputs(entry.project_root, [r[0] for r in recorded]) == recorded
    except (OSError, TypeError, ValueError):
        return False


def prune_cache_dir(entry: CacheEntry) -> list[Path]:
    """Delete stale entries and abandoned temp files next to ``entry``; returns what went.

    Keeps ``entry`` itself, every file a store in this process has open, and up to
    :data:`MAX_CACHE_ENTRIES` valid entries in total (most recently used first).
    """
    directory = entry.directory
    removed: list[Path] = []
    try:
        children = list(directory.iterdir())
    except OSError:
        return removed
    now = time.time()
    stems: set[str] = set()
    for p in children:
        if p.name.endswith(".tmp"):
            try:
                abandoned = now - p.stat().st_mtime > ABANDONED_TMP_AGE_S
            except OSError:
                continue
            if abandoned and _unlink(p):
                removed.append(p)
        elif p.name.startswith(_ENTRY_PREFIX) and p.suffix in (".parquet", ".json"):
            stems.add(p.stem)
    stems.discard(entry.stem)

    keep: list[tuple[float, str]] = []
    for stem in sorted(stems):
        parquet, manifest_path = directory / f"{stem}.parquet", directory / f"{stem}.json"
        if _is_live(parquet):
            continue
        if parquet.is_file() and _manifest_is_current(_read_manifest(manifest_path), entry):
            try:
                keep.append((manifest_path.stat().st_mtime, stem))
                continue
            except OSError:
                pass
        removed += [p for p in (parquet, manifest_path) if p.exists() and _unlink(p)]
    keep.sort(reverse=True)
    for _mtime, stem in keep[max(0, MAX_CACHE_ENTRIES - 1) :]:
        for p in (directory / f"{stem}.parquet", directory / f"{stem}.json"):
            if p.exists() and _unlink(p):
                removed.append(p)
    if removed:
        logger.info("Data Viewer store cache: removed %d stale file(s) from %s", len(removed), directory)
    return removed
