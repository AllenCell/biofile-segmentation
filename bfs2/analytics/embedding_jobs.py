"""Embedding jobs for the Data Viewer: compute off the Dash callback thread, cache on disk.

:class:`EmbeddingJobManager` is created once per viewer process. ``submit`` returns a cache key
immediately; the panel polls ``status(key)`` from a ``dcc.Interval`` and reads ``result(key)`` once
the state is ``done``.

- **One daemon worker thread, latest wins per slot.** A newer submit for the same slot (a panel id)
  marks that slot's still-queued jobs ``superseded``. A running job cannot be interrupted (UMAP has
  no hook), so it runs to completion and its result is still cached. A thread, not a process pool
  or Dash background callbacks: those pay the 20-28 s numba compile on every job, need diskcache,
  and a Windows spawn re-imports ``__main__``. Running UMAP in a daemon thread stalled other Python
  threads by at most 0.22 s.
- **Data arrives only through ``frame_supplier(config) -> (frame, n_total)``**, which the viewer
  binds to the store (through ``_StoreProxy``'s lock, held only for the pull). The compute never
  touches the store.
- **Stages** (``status["stage"]``): ``loading features``, ``preparing NxD``, ``PCA``, ``compiling
  UMAP (first run this session)`` (only when UMAP has not run in this process), ``layout``,
  ``writing cache``, with elapsed seconds.
- **Cache** under ``<cache_root>/<key16>/``: ``coords.parquet``, ``meta.json`` (written last, so its
  presence means the entry is complete) and ``status.json``. Every file is written to a temp file
  and ``os.replace``-d into place. The key covers the input signature, explicit columns, filters
  (only when the map is restricted to them), every result-changing parameter and the library
  versions, so a cache hit is the same map and survives process restarts. Pruning keeps the newest
  :data:`DEFAULT_MAX_ENTRIES` entries within :data:`DEFAULT_MAX_BYTES`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from bfs2.analytics import embedding as emb

logger = logging.getLogger(__name__)

FrameSupplier = Callable[[emb.EmbeddingConfig], tuple[pd.DataFrame, int]]

COORDS_FILE = "coords.parquet"
META_FILE = "meta.json"
STATUS_FILE = "status.json"
KEY_DIR_CHARS = 16
DEFAULT_MAX_ENTRIES = 30
DEFAULT_MAX_BYTES = 1_000_000_000
#: ``<project_root>/.data_viewer/cache/embeddings`` (next to the features parquet cache).
CACHE_SUBDIR = Path(".data_viewer") / "cache" / "embeddings"
USER_CACHE_HOME = Path.home() / ".bfs2" / "cache" / "data_viewer"
ACTIVE_STATES = ("queued", "running")
_RESULTS_IN_MEMORY = 4
#: Prepared PCA inputs kept for reuse (80k objects x 50 PCs is 16 MB).
_PREPARED_IN_MEMORY = 2
_REPLACE_RETRIES = 10


def default_cache_root(project_root: str | os.PathLike[str]) -> Path:
    """``<project_root>/.data_viewer/cache/embeddings``, or a per-user folder when the project is read-only."""
    root = Path(project_root)
    primary = root / CACHE_SUBDIR
    if _writable(primary):
        return primary
    digest = hashlib.sha1(os.path.normcase(str(root.resolve())).encode("utf-8")).hexdigest()[:16]
    return USER_CACHE_HOME / digest / "embeddings"


def _writable(path: Path) -> bool:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return os.access(probe, os.W_OK)


def _refuse_features_dir(cache_root: Path) -> None:
    if any(part.lower() == "features" for part in cache_root.resolve().parts):
        raise ValueError(
            f"Refusing to cache embeddings in {cache_root}: the Data Viewer reads tables under a project's "
            f"features/ folder as its measurements. Use default_cache_root(project_root) instead."
        )


def _atomic_write(path: Path, write: Callable[[Path], object]) -> None:
    """``write(tmp)`` then ``os.replace(tmp, path)``; retries the replace briefly, because on Windows it
    fails while a reader (or a virus scanner) still holds ``path`` open."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp")
    try:
        write(tmp)
        for attempt in range(_REPLACE_RETRIES):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == _REPLACE_RETRIES - 1:
                    raise
                time.sleep(0.05)
    finally:
        tmp.unlink(missing_ok=True)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=1, default=repr)
    _atomic_write(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


@dataclass
class CachedEmbedding:
    """A finished map read from (or just written to) the cache."""

    key: str
    directory: Path
    coords: pd.DataFrame
    meta: dict[str, Any]

    @property
    def coords_path(self) -> Path:
        return self.directory / COORDS_FILE

    def result_fields(self, *, cache_hit: bool) -> dict[str, Any]:
        """The ``EmbeddingResult`` fields this entry fills (``EmbeddingResult(**fields)``)."""
        report = self.meta.get("report", {})
        return {
            "coords_path": self.coords_path,
            "n_embedded": int(self.meta.get("n_embedded", len(self.coords))),
            "n_total": int(self.meta.get("n_total", len(self.coords))),
            "sampled": bool(self.meta.get("sampled", False)),
            "features_used": list(self.meta.get("features_used", [])),
            "dropped": {k: list(v) for k, v in report.get("dropped", {}).items()},
            "rows_dropped": int(report.get("rows_dropped", 0)),
            "explained_variance_ratio": list(self.meta.get("explained_variance_ratio", [])),
            "cache_key": self.key,
            "cache_hit": cache_hit,
            "timings": dict(self.meta.get("timings", {})),
        }


def read_cached(cache_root: str | os.PathLike[str], key: str) -> CachedEmbedding | None:
    """The complete cache entry for ``key``, or None (absent, incomplete, foreign or unreadable)."""
    directory = Path(cache_root) / key[:KEY_DIR_CHARS]
    meta = _read_json(directory / META_FILE)
    if meta is None or meta.get("key") != key or meta.get("version") != emb.EMBEDDING_CACHE_VERSION:
        return None
    try:
        coords = pd.read_parquet(directory / COORDS_FILE)
    except (OSError, ValueError) as exc:  # a truncated or foreign parquet: recompute, do not fail the panel
        logger.warning(f"Ignoring unreadable embedding cache entry {directory}: {exc}")
        return None
    return CachedEmbedding(key=key, directory=directory, coords=coords, meta=meta)


def write_cache(
    cache_root: str | os.PathLike[str], key: str, outcome: emb.EmbeddingOutcome, **extra: Any
) -> CachedEmbedding:
    """Write ``coords.parquet`` then ``meta.json`` (each atomically) under ``<cache_root>/<key16>/``."""
    directory = Path(cache_root) / key[:KEY_DIR_CHARS]
    _atomic_write(directory / COORDS_FILE, lambda tmp: outcome.coords.to_parquet(tmp, index=False))
    meta = {
        "version": emb.EMBEDDING_CACHE_VERSION,
        "key": key,
        "created_at": time.time(),
        "config": emb.config_to_dict(outcome.config),
        "n_total": outcome.n_total,
        "n_embedded": len(outcome.coords),
        "sampled": outcome.sampled,
        "features_used": outcome.features,
        "categories": outcome.categories,
        "weights": outcome.weights,
        "report": emb.jsonable(outcome.report.to_dict()),
        "explained_variance_ratio": outcome.explained_variance_ratio,
        "components": outcome.components.round(6).tolist(),
        "timings": {k: round(v, 4) for k, v in outcome.timings.items()},
        "params": emb.jsonable(outcome.params),
        "versions": emb.library_versions(outcome.config.method),
        **{k: emb.jsonable(v) for k, v in extra.items()},
    }
    _write_json(directory / META_FILE, meta)
    return CachedEmbedding(key=key, directory=directory, coords=outcome.coords, meta=meta)


@dataclass
class _Job:
    key: str
    config: emb.EmbeddingConfig
    columns: tuple[str, ...] | None
    slot: str
    status: dict[str, Any]
    signature: Any = None
    done: threading.Event = field(default_factory=threading.Event)
    warmup: bool = False


class EmbeddingJobManager:
    """Runs embeddings on one daemon worker thread and caches them under ``cache_root``.

    ``frame_supplier(config) -> (frame, n_total)`` loads the rows (one per object, track or site);
    ``signature_fn(config) -> signature`` returns something that changes whenever the input that
    config's map is computed from changes (the viewer passes the store's
    :meth:`~bfs2.analytics.store_embedding.StoreEmbeddingMixin.embedding_signature`). Both run on the
    worker thread or the caller's, never concurrently with each other for one job.
    """

    def __init__(
        self,
        cache_root: str | os.PathLike[str],
        frame_supplier: FrameSupplier,
        signature_fn: Callable[[emb.EmbeddingConfig], Any] | None = None,
    ) -> None:
        self.cache_root = Path(cache_root)
        _refuse_features_dir(self.cache_root)
        self._supplier = frame_supplier
        self._signature_fn = signature_fn or (lambda config: None)
        self._cv = threading.Condition()
        # Taken around each status snapshot and its write (before _cv), so writes land in snapshot order.
        self._persist_lock = threading.Lock()
        self._queue: deque[_Job] = deque()
        self._jobs: dict[str, _Job] = {}
        self._results: OrderedDict[str, CachedEmbedding] = OrderedDict()
        # Prepared PCA inputs by preparation key; touched only by the worker thread.
        self._prepared: OrderedDict[str, emb.PreparedInput] = OrderedDict()
        self._worker: threading.Thread | None = None
        self._closed = False
        self._instance = uuid.uuid4().hex

    # -- public API ---------------------------------------------------------

    def key_for(self, config: Any, columns: Sequence[str] | None = None) -> str:
        """The cache key ``submit(config, columns=columns)`` would use."""
        cfg = emb.as_config(config)
        return self._key(self._signature_fn(cfg), cfg, columns)

    @staticmethod
    def _key(signature: Any, cfg: emb.EmbeddingConfig, columns: Sequence[str] | None) -> str:
        return emb.embedding_cache_key(signature, cfg, columns=columns, versions=emb.library_versions(cfg.method))

    def submit(self, config: Any, *, columns: Sequence[str] | None = None, slot: str = "default") -> str:
        """Queue an embedding (an ``EmbeddingConfig``, an ``EmbeddingRequest`` or a mapping) and return its key.

        A cached map is ``done`` at once; an identical job already queued or running is reused.
        Older still-queued jobs of the same ``slot`` are superseded.
        """
        cfg = emb.as_config(config)
        cols = tuple(columns) if columns is not None else None
        signature = self._signature_fn(cfg)
        key = self._key(signature, cfg, cols)
        with self._cv:
            if self._closed:
                raise RuntimeError("This EmbeddingJobManager is closed; create a new one.")
            superseded = self._supersede_queued(slot, keep=key)
            existing = self._jobs.get(key)
            reuse = existing is not None and existing.status["state"] in ACTIVE_STATES
        for stale in superseded:
            self._persist(stale)
        if reuse:
            return key
        cached = self.result(key)
        now = time.time()
        status = self._new_status(key, cfg, now)
        job = _Job(key=key, config=cfg, columns=cols, slot=slot, status=status, signature=signature)
        if cached is not None:
            job.status.update(state="done", stage="cached", cache_hit=True, finished_at=now, **self._summary(cached))
            job.done.set()
            with self._cv:
                self._jobs[key] = job
            return key
        with self._cv:
            existing = self._jobs.get(key)
            if existing is not None and existing.status["state"] in ACTIVE_STATES:
                return key
            self._jobs[key] = job
            self._queue.append(job)
            self._ensure_worker()
            self._cv.notify()
        self._persist(job)
        return key

    def warm_up(self, method: str = "umap", deterministic: bool = False) -> str | None:
        """Queue the numba compile for ``method`` (idempotent). Returns the job key, or None when warm."""
        if emb.is_warm(method, deterministic):
            return None
        key = f"warmup:{method}:{int(bool(deterministic))}"
        cfg = emb.EmbeddingConfig(method=method, deterministic=deterministic)  # type: ignore[arg-type]
        with self._cv:
            existing = self._jobs.get(key)
            if existing is not None and existing.status["state"] in ACTIVE_STATES:
                return key
            status = self._new_status(key, cfg, time.time())
            job = _Job(key=key, config=cfg, columns=None, slot="__warmup__", status=status, warmup=True)
            self._jobs[key] = job
            self._queue.append(job)
            self._ensure_worker()
            self._cv.notify()
        return key

    def status(self, key: str) -> dict[str, Any]:
        """``state`` (queued, running, done, error, superseded, interrupted or unknown), ``stage``,
        ``elapsed_s``, ``stage_elapsed_s``, ``message`` and, once done, the map's counts and timings.

        Falls back to the cache and ``status.json``, so a reloaded page or a new process re-attaches.
        """
        with self._cv:
            job = self._jobs.get(key)
            snapshot = dict(job.status) if job is not None else None
        if snapshot is not None:
            return self._with_elapsed(snapshot)
        cached = self.result(key)
        if cached is not None:
            return {"key": key, "state": "done", "stage": "cached", "cache_hit": True, **self._summary(cached)}
        disk = _read_json(self.cache_root / key[:KEY_DIR_CHARS] / STATUS_FILE)
        if disk is None or disk.get("key") != key:
            return {"key": key, "state": "unknown", "stage": "", "message": ""}
        if disk.get("state") in ACTIVE_STATES and disk.get("instance") != self._instance:
            disk.update(
                state="interrupted",
                message="The viewer that was computing this map stopped before it finished; submit it again.",
            )
        return disk

    def result(self, key: str) -> CachedEmbedding | None:
        """The finished map for ``key`` (memory first, then disk), or None."""
        with self._cv:
            hit = self._results.get(key)
            if hit is not None:
                self._results.move_to_end(key)
                return hit
        cached = read_cached(self.cache_root, key)
        if cached is not None:
            self._remember(cached)
        return cached

    def wait(self, key: str, timeout: float | None = None) -> dict[str, Any]:
        """Block until ``key``'s job finishes (or ``timeout`` passes) and return its status."""
        with self._cv:
            job = self._jobs.get(key)
        if job is not None:
            job.done.wait(timeout)
        return self.status(key)

    def prune(self, max_entries: int = DEFAULT_MAX_ENTRIES, max_bytes: float = DEFAULT_MAX_BYTES) -> list[str]:
        """Delete all but the newest ``max_entries`` cache entries, within ``max_bytes`` in total.

        Entries of queued or running jobs are never deleted. Returns the deleted directory names.
        """
        if not self.cache_root.is_dir():
            return []
        with self._cv:
            active = {k[:KEY_DIR_CHARS] for k, j in self._jobs.items() if j.status["state"] in ACTIVE_STATES}
        entries = []
        for directory in self.cache_root.iterdir():
            if not directory.is_dir() or directory.name in active:
                continue
            try:
                stats = [f.stat() for f in directory.iterdir() if f.is_file()]
                newest = max((s.st_mtime for s in stats), default=directory.stat().st_mtime)
            except OSError:
                # A file vanished mid-scan (a concurrent status write's temp file, another viewer's
                # prune): skip the entry this time rather than fail the job that called prune().
                continue
            entries.append((newest, sum(s.st_size for s in stats), directory))
        entries.sort(key=lambda e: e[0], reverse=True)
        removed: list[str] = []
        kept, used = 0, 0
        for _, size, directory in entries:
            if kept < max_entries and used + size <= max_bytes:
                kept += 1
                used += size
                continue
            shutil.rmtree(directory, ignore_errors=True)
            removed.append(directory.name)
        if removed:
            gone = set(removed)
            with self._cv:
                for key in [k for k in self._results if k[:KEY_DIR_CHARS] in gone]:
                    del self._results[key]
                for key in [k for k, j in self._jobs.items() if k[:KEY_DIR_CHARS] in gone]:
                    del self._jobs[key]
        return removed

    def close(self, timeout: float | None = None) -> None:
        """Supersede queued jobs and stop the worker after the running job (joined up to ``timeout``)."""
        with self._cv:
            self._closed = True
            cancelled = list(self._queue)
            self._queue.clear()
            for job in cancelled:
                self._mark_superseded(job, "The viewer closed before this map started.")
            self._cv.notify_all()
            worker = self._worker
        for job in cancelled:
            self._persist(job)
        if worker is not None and timeout != 0:
            worker.join(timeout)

    # -- internals ----------------------------------------------------------

    def _new_status(self, key: str, cfg: emb.EmbeddingConfig, now: float) -> dict[str, Any]:
        return {
            "key": key,
            "state": "queued",
            "stage": "",
            "message": "",
            "method": cfg.method,
            "cache_hit": False,
            "submitted_at": now,
            "started_at": None,
            "stage_started_at": None,
            "finished_at": None,
            "instance": self._instance,
            "pid": os.getpid(),
        }

    @staticmethod
    def _summary(cached: CachedEmbedding) -> dict[str, Any]:
        meta = cached.meta
        return {
            "n_embedded": int(meta.get("n_embedded", len(cached.coords))),
            "n_total": int(meta.get("n_total", len(cached.coords))),
            "sampled": bool(meta.get("sampled", False)),
            "n_features": len(meta.get("features_used", [])),
            "timings": dict(meta.get("timings", {})),
        }

    @staticmethod
    def _with_elapsed(status: dict[str, Any]) -> dict[str, Any]:
        now = time.time()
        start = status.get("started_at")
        end = status.get("finished_at") or now
        status["elapsed_s"] = round(end - start, 2) if start else 0.0
        stage_start = status.get("stage_started_at")
        status["stage_elapsed_s"] = round(end - stage_start, 2) if stage_start else 0.0
        return status

    def _remember(self, cached: CachedEmbedding) -> None:
        with self._cv:
            self._results[cached.key] = cached
            self._results.move_to_end(cached.key)
            while len(self._results) > _RESULTS_IN_MEMORY:
                self._results.popitem(last=False)

    def _supersede_queued(self, slot: str, keep: str) -> list[_Job]:
        """Mark this slot's queued jobs other than ``keep`` superseded (caller holds the lock and
        persists the returned jobs after releasing it)."""
        stale = [j for j in self._queue if j.slot == slot and j.key != keep]
        for job in stale:
            self._queue.remove(job)
            self._mark_superseded(job, "A newer map was requested before this one started.")
        return stale

    @staticmethod
    def _mark_superseded(job: _Job, message: str) -> None:
        job.status.update(state="superseded", message=message, finished_at=time.time())
        job.done.set()

    def _ensure_worker(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._run, name="bfs2-embedding-worker", daemon=True)
            self._worker.start()

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._queue and not self._closed:
                    self._cv.wait()
                if not self._queue:
                    return
                job = self._queue.popleft()
                now = time.time()
                job.status.update(state="running", started_at=now, stage_started_at=now)
            self._execute(job)

    def _set_stage(self, job: _Job, stage: str) -> None:
        with self._cv:
            job.status.update(stage=stage, stage_started_at=time.time())
        logger.info(f"Embedding {job.key[:KEY_DIR_CHARS]} ({job.config.method}): {stage}")
        self._persist(job)

    def _execute(self, job: _Job) -> None:
        try:
            if job.warmup:
                self._set_stage(job, emb.compiling_stage(job.config.method))
                emb.warm_up(job.config.method, job.config.deterministic)
                final: dict[str, Any] = {}
            else:
                final = self._compute(job)
            with self._cv:
                job.status.update(state="done", finished_at=time.time(), **final)
        except Exception as exc:
            logger.exception(f"Embedding {job.key[:KEY_DIR_CHARS]} ({job.config.method}) failed")
            with self._cv:
                job.status.update(state="error", message=f"{type(exc).__name__}: {exc}", finished_at=time.time())
        finally:
            try:
                self._persist(job)  # before done is signalled, so a waiter reads the final status.json
            finally:
                job.done.set()

    def _compute(self, job: _Job) -> dict[str, Any]:
        """Load, prepare and lay out; a previous job with the same rows, features and PCA settings
        (only method or layout parameters differ) hands over its prepared PCA scores instead."""

        def progress(stage: str) -> None:
            self._set_stage(job, stage)

        prep_key = emb.preparation_key(job.signature, job.config, columns=job.columns)
        prepared = self._prepared.get(prep_key)
        if prepared is not None and not emb.prepared_input_fits(prepared, job.config):
            prepared = None
        if prepared is None:
            self._set_stage(job, emb.STAGE_LOADING)
            start = time.perf_counter()
            frame, n_total = self._supplier(job.config)
            loading = time.perf_counter() - start
            prepared = emb.prepare_input(frame, job.config, n_total=n_total, columns=job.columns, progress=progress)
            del frame
            prepared.timings = {"loading": loading, **prepared.timings}
            self._prepared[prep_key] = prepared
            while len(self._prepared) > _PREPARED_IN_MEMORY:
                self._prepared.popitem(last=False)
            reused = False
        else:
            self._prepared.move_to_end(prep_key)
            reused = True
        outcome = emb.embed_prepared(prepared, job.config, progress=progress)
        if reused:
            outcome.timings = {k: v for k, v in outcome.timings.items() if k not in prepared.timings}
        self._set_stage(job, emb.STAGE_WRITING)
        start = time.perf_counter()
        cached = write_cache(self.cache_root, job.key, outcome, columns=job.columns)
        outcome.timings["writing"] = time.perf_counter() - start
        self._remember(cached)
        self.prune()
        summary = self._summary(cached)
        summary["timings"] = {k: round(v, 4) for k, v in outcome.timings.items()}
        summary["reused_input"] = reused
        return summary

    def _persist(self, job: _Job) -> None:
        """Write ``status.json`` (best effort: a status write must never fail the job).

        ``submit`` writes the queued status after the worker can already run the job, so without the lock a
        job that fails at once could have its ``error`` overwritten by that older snapshot.
        """
        if job.warmup:
            return
        with self._persist_lock:
            with self._cv:
                payload = self._with_elapsed(dict(job.status))
            try:
                _write_json(self.cache_root / job.key[:KEY_DIR_CHARS] / STATUS_FILE, payload)
            except OSError as exc:
                logger.warning(f"Could not write embedding status for {job.key[:KEY_DIR_CHARS]}: {exc}")
