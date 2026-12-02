"""
Feature Catalog for BFS2.

This module provides a catalog for tracking and managing feature datasets
across multiple runs. Uses DuckDB for efficient querying.

Features:
- Register/unregister feature datasets
- Query available runs and their metadata
- Unified view across all runs
- Lazy loading of Parquet files
- Tag runs to define training sets

Usage:
    from bfs2.analytics import FeatureCatalog

    # Per-project catalog (legacy)
    catalog = FeatureCatalog("project/")
    catalog.register_run("run_001", "features/run_001")

    # Global catalog shared across projects
    catalog = FeatureCatalog.from_global()
    for run in catalog.list_runs():
        print(run.run_id, run.tags)

    # Pool runs with different schemas
    rel = catalog.get_all_features(["run_a", "run_b"], union_mode="by_name")
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

__all__ = [
    "DatasetInfo",
    "FeatureCatalog",
    "HAS_DUCKDB",
    "resolve_catalog_dir",
    "scan_for_runs",
]

CATALOG_VERSION = "1.1"
DEFAULT_CATALOG_HOME = Path.home() / ".bfs2" / "catalog"
ENV_CATALOG_DIR = "BFS2_CATALOG_DIR"

_RUN_ID_RE = re.compile(r"^[a-zA-Z0-9_\-]+$")
_TAG_RE = re.compile(r"^[a-zA-Z0-9_\-:]+$")

try:
    import duckdb

    HAS_DUCKDB = True
except ImportError:
    duckdb = None  # type: ignore
    HAS_DUCKDB = False


UnionMode = Literal["all", "by_name", "intersect"]


def resolve_catalog_dir(
    explicit: str | Path | None = None,
    config: Any | None = None,
) -> Path:
    """Resolve the global catalog directory.

    Precedence: explicit arg > config.analytics.analytics_catalog_dir
    > BFS2_CATALOG_DIR env var > ~/.bfs2/catalog.
    """
    if explicit:
        return Path(explicit).expanduser()

    if config is not None:
        analytics_cfg = getattr(config, "analytics", None)
        cfg_dir = getattr(analytics_cfg, "analytics_catalog_dir", "") if analytics_cfg else ""
        if cfg_dir:
            return Path(cfg_dir).expanduser()

    env_dir = os.environ.get(ENV_CATALOG_DIR, "").strip()
    if env_dir:
        return Path(env_dir).expanduser()

    return DEFAULT_CATALOG_HOME


@dataclass
class DatasetInfo:
    """Information about a registered dataset."""

    run_id: str
    path: Path
    created_at: datetime
    num_files: int = 0
    total_rows: int = 0
    total_bytes: int = 0
    columns: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)
    """Exact parquet files the run was registered with.

    Empty for a directory registration, whose view globs the directory so
    chunks written after registration are still included.
    """

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "path": str(self.path),
            "created_at": self.created_at.isoformat(),
            "num_files": self.num_files,
            "total_rows": self.total_rows,
            "total_bytes": self.total_bytes,
            "columns": self.columns,
            "metadata": self.metadata,
            "tags": list(self.tags),
            "files": [str(f) for f in self.files],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetInfo:
        return cls(
            run_id=data["run_id"],
            path=Path(data["path"]),
            created_at=datetime.fromisoformat(data["created_at"]),
            num_files=data.get("num_files", 0),
            total_rows=data.get("total_rows", 0),
            total_bytes=data.get("total_bytes", 0),
            columns=data.get("columns", []),
            metadata=data.get("metadata", {}),
            tags=list(data.get("tags", [])),
            files=[Path(f) for f in data.get("files", [])],
        )


def _normalize_tags(tags: str | list[str]) -> list[str]:
    if isinstance(tags, str):
        items = [t.strip() for t in tags.split(",")]
    else:
        items = [t.strip() for t in tags]
    items = [t for t in items if t]
    for t in items:
        if not _TAG_RE.match(t):
            raise ValueError(f"Invalid tag {t!r}. Tags must contain only alphanumeric, underscore, hyphen, or colon.")
    return sorted(set(items))


class FeatureCatalog:
    """Catalog for managing feature datasets.

    Tracks multiple analysis runs and their feature outputs,
    providing a unified interface for querying across runs.
    """

    def __init__(
        self,
        project_dir: str | Path,
        catalog_file: str = "_catalog.json",
    ):
        self.project_dir = Path(project_dir)
        self.catalog_path = self.project_dir / catalog_file
        self._datasets: dict[str, DatasetInfo] = {}
        self._connection: Any | None = None

        self._load_catalog()

    @classmethod
    def from_global(
        cls,
        catalog_dir: str | Path | None = None,
        config: Any | None = None,
        catalog_file: str = "_catalog.json",
    ) -> FeatureCatalog:
        """Open the global catalog shared across projects.

        Uses resolve_catalog_dir() to find the directory. The directory is
        created lazily on first write.
        """
        path = resolve_catalog_dir(catalog_dir, config)
        return cls(path, catalog_file=catalog_file)

    def _load_catalog(self) -> None:
        if self.catalog_path.exists():
            # Build into a temp dict and only assign on full success so partial
            # state from a half-parsed catalog never leaks into self._datasets.
            loaded: dict[str, DatasetInfo] = {}
            try:
                with open(self.catalog_path) as f:
                    data = json.load(f)
                for run_id, info in data.get("datasets", {}).items():
                    if not _RUN_ID_RE.match(run_id):
                        logger.warning(f"Skipping invalid run_id in catalog: {run_id!r}")
                        continue
                    loaded[run_id] = DatasetInfo.from_dict(info)
            except (json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
                # Move the corrupt catalog aside so a subsequent save doesn't
                # silently overwrite recoverable data, then continue with an
                # empty in-memory state.
                backup = self.catalog_path.with_suffix(
                    self.catalog_path.suffix + f".corrupt.{int(datetime.now().timestamp())}"
                )
                try:
                    os.rename(self.catalog_path, backup)
                    logger.error(
                        "Catalog at %s is corrupt (%s). Moved to %s; starting empty. "
                        "Restore from the backup or fix the JSON to recover.",
                        self.catalog_path,
                        e,
                        backup,
                    )
                except OSError:
                    logger.error(
                        "Catalog at %s is corrupt and could not be backed up. Subsequent saves will overwrite it.",
                        self.catalog_path,
                    )
                return
            self._datasets = loaded

    def _save_catalog(self) -> None:
        # NOTE: this performs read-modify-write without a cross-process lock.
        # The atomic write+rename guards against torn writes from a single
        # writer; concurrent writers across processes still use last-writer-wins.
        # File locking (fcntl/portalocker) is intentionally not added because
        # this repo supports Windows where fcntl is unavailable. If concurrent
        # registration becomes common, switch to a portable lock library.
        self.catalog_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": CATALOG_VERSION,
            "updated_at": datetime.now().isoformat(),
            "datasets": {run_id: info.to_dict() for run_id, info in self._datasets.items()},
        }
        fd, tmp_path = tempfile.mkstemp(prefix=".catalog-", suffix=".tmp", dir=str(self.catalog_path.parent))
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp_path, self.catalog_path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    @property
    def connection(self) -> Any:
        if not HAS_DUCKDB:
            raise ImportError("DuckDB required for analytics. Install with: pip install duckdb")

        if self._connection is None:
            self._connection = duckdb.connect()
            self._register_all_datasets()

        return self._connection

    def _register_all_datasets(self) -> None:
        for run_id, info in self._datasets.items():
            self._register_dataset_with_duckdb(run_id, info)

    def _register_dataset_with_duckdb(self, run_id: str, info: DatasetInfo) -> None:
        if self._connection is None:
            return

        if not _RUN_ID_RE.match(run_id):
            raise ValueError(f"Invalid run_id: {run_id}. Must contain only alphanumeric, underscore, or hyphen.")

        if info.files:
            # Scope the view to exactly the registered files; sibling parquet
            # files in the same directory belong to other runs.
            sources = ", ".join("'" + str(f).replace("'", "''") + "'" for f in info.files)
            read_expr = f"read_parquet([{sources}])"
        else:
            safe_pattern = str(info.path / "*.parquet").replace("'", "''")
            read_expr = f"read_parquet('{safe_pattern}')"
        self._connection.execute(f"""
            CREATE OR REPLACE VIEW "{run_id}" AS
            SELECT * FROM {read_expr}
        """)

    def register_run(
        self,
        run_id: str,
        features_path: str | Path,
        metadata: dict[str, Any] | None = None,
        tags: str | list[str] | None = None,
        force: bool = False,
    ) -> DatasetInfo:
        """Register a feature dataset.

        Args:
            run_id: Unique identifier for this run.
            features_path: Path to the parquet directory.
            metadata: Optional metadata dict.
            tags: Optional tags (string or list); validated and deduped.
            force: If True, overwrite an existing registration with a different path.

        Raises:
            FileNotFoundError: If features_path does not exist.
            ValueError: If run_id is already registered with a different path
                and force is False.
        """
        if not _RUN_ID_RE.match(run_id):
            raise ValueError(f"Invalid run_id: {run_id}. Must contain only alphanumeric, underscore, or hyphen.")

        features_path = Path(features_path)
        if not features_path.exists():
            raise FileNotFoundError(
                f"Features path does not exist: {features_path}. "
                "Provide an existing parquet file or a directory containing '*.parquet' chunks."
            )

        # Normalize: accept either a single parquet file or a directory of chunks.
        if features_path.is_file():
            if features_path.suffix.lower() != ".parquet":
                raise ValueError(
                    f"Unsupported features file: {features_path}. "
                    "Use a '.parquet' file or a directory containing parquet chunks."
                )
            parquet_files = [features_path]
            dataset_path = features_path.parent
            scoped_files = [features_path]
        else:
            parquet_files = list(features_path.glob("*.parquet"))
            dataset_path = features_path
            scoped_files = []

        if not parquet_files:
            raise ValueError(
                f"No parquet files found at {features_path}. "
                "Generate feature chunks first (e.g. chunk_*.parquet) before registering."
            )

        existing = self._datasets.get(run_id)
        if existing is not None and not force:
            # A different directory, or a different explicit file scope, is a
            # conflict. An entry without a file scope (a directory registration,
            # or one written before file scopes existed) may be re-registered
            # with the same directory so the view can narrow to its own file.
            same_dir = existing.path.resolve() == dataset_path.resolve()
            same_scope = not existing.files or {f.resolve() for f in existing.files} == {
                f.resolve() for f in scoped_files
            }
            if not (same_dir and same_scope):
                registered = existing.files[0] if len(existing.files) == 1 else existing.path
                raise ValueError(
                    f"run_id {run_id!r} is already registered with {registered}. Pass force=True to overwrite."
                )

        total_bytes = sum(f.stat().st_size for f in parquet_files)
        total_rows = 0
        columns: list[str] = []

        manifest_path = dataset_path / "_manifest.json"
        if manifest_path.exists():
            try:
                with open(manifest_path) as f:
                    manifest = json.load(f)
                    total_rows = manifest.get("total_rows", 0)
                    if manifest.get("chunks"):
                        columns = manifest["chunks"][0].get("columns", [])
            except (json.JSONDecodeError, KeyError):
                pass

        normalized_tags = _normalize_tags(tags) if tags else (list(existing.tags) if existing else [])

        info = DatasetInfo(
            run_id=run_id,
            path=dataset_path,
            created_at=datetime.now(),
            num_files=len(parquet_files),
            total_rows=total_rows,
            total_bytes=total_bytes,
            columns=columns,
            metadata=metadata or {},
            tags=normalized_tags,
            files=scoped_files,
        )

        self._datasets[run_id] = info
        self._save_catalog()

        if self._connection is not None:
            self._register_dataset_with_duckdb(run_id, info)

        return info

    def unregister_run(self, run_id: str) -> bool:
        """Remove a run from the in-memory catalog and DuckDB view.

        Parquet files are not deleted.
        """
        if run_id not in self._datasets:
            return False

        del self._datasets[run_id]
        self._save_catalog()

        if self._connection is not None:
            self._connection.execute(f'DROP VIEW IF EXISTS "{run_id}"')

        return True

    def tag_run(
        self,
        run_id: str,
        tags: str | list[str],
        replace: bool = False,
    ) -> DatasetInfo:
        """Apply tags to a registered run.

        Args:
            run_id: Run to tag.
            tags: Comma-separated string or list of tag strings.
            replace: If True, replace the existing tag set; otherwise union.
        """
        info = self._datasets.get(run_id)
        if info is None:
            raise KeyError(
                f"Unknown run_id {run_id!r}. "
                f"Valid run_ids: {sorted(self._datasets.keys())}. "
                "Use list_runs() to inspect the catalog."
            )

        new_tags = _normalize_tags(tags)
        info.tags = new_tags if replace else _normalize_tags(list(info.tags) + new_tags)
        self._save_catalog()
        return info

    def untag_run(self, run_id: str, tags: str | list[str]) -> DatasetInfo:
        """Remove tags from a registered run."""
        info = self._datasets.get(run_id)
        if info is None:
            raise KeyError(
                f"Unknown run_id {run_id!r}. "
                f"Valid run_ids: {sorted(self._datasets.keys())}. "
                "Use list_runs() to inspect the catalog."
            )

        remove = set(_normalize_tags(tags))
        info.tags = [t for t in info.tags if t not in remove]
        self._save_catalog()
        return info

    def list_tags(self) -> dict[str, list[str]]:
        """Return mapping of tag -> list of run_ids carrying that tag."""
        result: dict[str, list[str]] = {}
        for info in self._datasets.values():
            for tag in info.tags:
                result.setdefault(tag, []).append(info.run_id)
        return result

    def get_training_set(self, tag: str) -> list[DatasetInfo]:
        """Return runs (insertion order) carrying the given tag."""
        return [info for info in self._datasets.values() if tag in info.tags]

    def get_run(self, run_id: str) -> DatasetInfo | None:
        return self._datasets.get(run_id)

    def list_runs(self, tag: str | None = None) -> Iterator[DatasetInfo]:
        """List registered runs, optionally filtered by tag."""
        for info in self._datasets.values():
            if tag is None or tag in info.tags:
                yield info

    def query(self, sql: str, params: dict[str, Any] | None = None) -> Any:
        if params:
            return self.connection.execute(sql, params)
        return self.connection.execute(sql)

    def get_all_features(
        self,
        run_ids: list[str] | None = None,
        union_mode: UnionMode = "by_name",
    ) -> Any:
        """Get a unified DuckDB relation across runs.

        union_mode controls how schema differences are handled:
        - "by_name": UNION ALL BY NAME, missing columns become NULL (default).
        - "intersect": keep only columns present in every selected run.
        - "all": plain UNION ALL; fails on schema mismatch.
        """
        if union_mode not in ("all", "by_name", "intersect"):
            raise ValueError(f"Invalid union_mode {union_mode!r}. Must be 'all', 'by_name', or 'intersect'.")

        if run_ids is None:
            run_ids = list(self._datasets.keys())
        else:
            missing = [r for r in run_ids if r not in self._datasets]
            if missing:
                raise ValueError(f"Unknown run_ids: {missing}. Registered run_ids: {list(self._datasets.keys())}")

        if not run_ids:
            return self.connection.execute("SELECT 1 WHERE FALSE")

        if union_mode == "intersect":
            col_sets = [set(self._datasets[r].columns) for r in run_ids]
            if not all(col_sets):
                # If a manifest lacked column info, fall back to by_name to be safe.
                logger.warning(
                    "intersect mode requested but one or more runs lack column metadata; falling back to by_name."
                )
                union_mode = "by_name"
            else:
                common = sorted(set.intersection(*col_sets))
                if not common:
                    raise ValueError(
                        "No common columns across selected runs for union_mode='intersect'. "
                        f"Selected run_ids: {run_ids}. "
                        "Use union_mode='by_name' to NULL-fill missing columns, or select runs with overlapping schemas."
                    )
                # Escape embedded double-quotes in column identifiers
                col_list = ", ".join('"' + c.replace('"', '""') + '"' for c in common)
                queries = [f"SELECT {col_list}, '{r}' as _run_id FROM \"{r}\"" for r in run_ids]
                return self.connection.execute(" UNION ALL ".join(queries))

        connector = " UNION ALL BY NAME " if union_mode == "by_name" else " UNION ALL "
        queries = [f"SELECT *, '{r}' as _run_id FROM \"{r}\"" for r in run_ids]
        return self.connection.execute(connector.join(queries))

    def get_summary(self) -> dict[str, Any]:
        total_files = sum(d.num_files for d in self._datasets.values())
        total_rows = sum(d.total_rows for d in self._datasets.values())
        total_bytes = sum(d.total_bytes for d in self._datasets.values())

        return {
            "num_runs": len(self._datasets),
            "total_files": total_files,
            "total_rows": total_rows,
            "total_bytes": total_bytes,
            "total_bytes_human": self._format_bytes(total_bytes),
            "runs": [info.to_dict() for info in self._datasets.values()],
        }

    @staticmethod
    def _format_bytes(size: int) -> str:
        for unit in ["B", "KB", "MB", "GB", "TB"]:
            if size < 1024:
                return f"{size:.1f} {unit}"
            size //= 1024
        return f"{size:.1f} PB"

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self) -> FeatureCatalog:
        return self

    def __exit__(self, *args) -> None:
        self.close()


def scan_for_runs(
    project_dir: str | Path,
    features_subdir: str = "features",
) -> list[dict[str, Any]]:
    """Scan project directory for feature runs."""
    project_dir = Path(project_dir)
    features_dir = project_dir / features_subdir

    if not features_dir.exists():
        return []

    runs = []
    for run_dir in features_dir.iterdir():
        if run_dir.is_dir():
            parquet_files = list(run_dir.glob("*.parquet"))
            if parquet_files:
                runs.append(
                    {
                        "run_id": run_dir.name,
                        "path": run_dir,
                        "num_files": len(parquet_files),
                    }
                )

    return runs
