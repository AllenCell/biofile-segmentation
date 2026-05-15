"""
Feature Catalog for BFS2.

This module provides a catalog for tracking and managing feature datasets
across multiple runs. Uses DuckDB for efficient querying.

Features:
- Register/unregister feature datasets
- Query available runs and their metadata
- Unified view across all runs
- Lazy loading of Parquet files

Usage:
    from bfs2.analytics import FeatureCatalog

    catalog = FeatureCatalog("project/")
    catalog.register_run("run_001", "features/run_001")

    # List all runs
    for run in catalog.list_runs():
        print(run.run_id, run.created_at)

    # Get unified view
    all_features = catalog.get_all_features()
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "FeatureCatalog",
    "DatasetInfo",
    "HAS_DUCKDB",
]

# Check for DuckDB
try:
    import duckdb

    HAS_DUCKDB = True
except ImportError:
    duckdb = None  # type: ignore
    HAS_DUCKDB = False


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

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "run_id": self.run_id,
            "path": str(self.path),
            "created_at": self.created_at.isoformat(),
            "num_files": self.num_files,
            "total_rows": self.total_rows,
            "total_bytes": self.total_bytes,
            "columns": self.columns,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetInfo:
        """Create from dictionary."""
        return cls(
            run_id=data["run_id"],
            path=Path(data["path"]),
            created_at=datetime.fromisoformat(data["created_at"]),
            num_files=data.get("num_files", 0),
            total_rows=data.get("total_rows", 0),
            total_bytes=data.get("total_bytes", 0),
            columns=data.get("columns", []),
            metadata=data.get("metadata", {}),
        )


class FeatureCatalog:
    """
    Catalog for managing feature datasets.

    Tracks multiple analysis runs and their feature outputs,
    providing a unified interface for querying across runs.

    Usage:
        catalog = FeatureCatalog("project/")

        # Register a run
        catalog.register_run("run_001", "features/run_001")

        # Query
        df = catalog.query("SELECT * FROM run_001 WHERE area > 100")
    """

    def __init__(
        self,
        project_dir: str | Path,
        catalog_file: str = "_catalog.json",
    ):
        """
        Initialize feature catalog.

        Args:
            project_dir: Project directory for catalog storage
            catalog_file: Name of catalog JSON file
        """
        self.project_dir = Path(project_dir)
        self.catalog_path = self.project_dir / catalog_file
        self._datasets: dict[str, DatasetInfo] = {}
        self._connection: Any | None = None

        # Load existing catalog
        self._load_catalog()

    def _load_catalog(self) -> None:
        """Load catalog from disk."""
        if self.catalog_path.exists():
            try:
                with open(self.catalog_path) as f:
                    data = json.load(f)
                    for run_id, info in data.get("datasets", {}).items():
                        if not re.match(r"^[a-zA-Z0-9_\-]+$", run_id):
                            logger.warning(f"Skipping invalid run_id in catalog: {run_id!r}")
                            continue
                        self._datasets[run_id] = DatasetInfo.from_dict(info)
            except (json.JSONDecodeError, KeyError):
                pass  # Start fresh

    def _save_catalog(self) -> None:
        """Save catalog to disk."""
        self.catalog_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": "1.0",
            "updated_at": datetime.now().isoformat(),
            "datasets": {run_id: info.to_dict() for run_id, info in self._datasets.items()},
        }
        with open(self.catalog_path, "w") as f:
            json.dump(data, f, indent=2)

    @property
    def connection(self) -> Any:
        """Get or create DuckDB connection."""
        if not HAS_DUCKDB:
            raise ImportError("DuckDB required for analytics. Install with: pip install duckdb")

        if self._connection is None:
            self._connection = duckdb.connect()
            self._register_all_datasets()

        return self._connection

    def _register_all_datasets(self) -> None:
        """Register all datasets with DuckDB."""
        for run_id, info in self._datasets.items():
            self._register_dataset_with_duckdb(run_id, info.path)

    def _register_dataset_with_duckdb(
        self,
        run_id: str,
        path: Path,
    ) -> None:
        """Register a dataset with DuckDB as a view."""
        if self._connection is None:
            return

        # Validate run_id to prevent SQL injection (DuckDB doesn't support parameterized identifiers)
        import re

        if not re.match(r"^[a-zA-Z0-9_\-]+$", run_id):
            raise ValueError(f"Invalid run_id: {run_id}. Must contain only alphanumeric, underscore, or hyphen.")

        # Create view for Parquet files
        parquet_pattern = path / "*.parquet"
        # Escape single quotes in path to prevent injection
        safe_pattern = str(parquet_pattern).replace("'", "''")
        self._connection.execute(f"""
            CREATE OR REPLACE VIEW "{run_id}" AS
            SELECT * FROM read_parquet('{safe_pattern}')
        """)

    def register_run(
        self,
        run_id: str,
        features_path: str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> DatasetInfo:
        """
        Register a feature dataset.

        Args:
            run_id: Unique identifier for this run
            features_path: Path to feature files (directory or file)
            metadata: Optional metadata for this run

        Returns:
            DatasetInfo for the registered dataset
        """
        features_path = Path(features_path)

        if not features_path.exists():
            raise FileNotFoundError(f"Path not found: {features_path}")

        # Collect stats
        parquet_files = list(features_path.glob("*.parquet"))
        total_bytes = sum(f.stat().st_size for f in parquet_files)
        total_rows = 0
        columns: list[str] = []

        # Try to get row counts and columns from manifest
        manifest_path = features_path / "_manifest.json"
        if manifest_path.exists():
            try:
                with open(manifest_path) as f:
                    manifest = json.load(f)
                    total_rows = manifest.get("total_rows", 0)
                    if manifest.get("chunks"):
                        columns = manifest["chunks"][0].get("columns", [])
            except (json.JSONDecodeError, KeyError):
                pass

        # Create dataset info
        info = DatasetInfo(
            run_id=run_id,
            path=features_path,
            created_at=datetime.now(),
            num_files=len(parquet_files),
            total_rows=total_rows,
            total_bytes=total_bytes,
            columns=columns,
            metadata=metadata or {},
        )

        self._datasets[run_id] = info
        self._save_catalog()

        # Register with DuckDB if connected
        if self._connection is not None:
            self._register_dataset_with_duckdb(run_id, features_path)

        return info

    def unregister_run(self, run_id: str) -> bool:
        """
        Unregister a feature dataset from the catalog.

        Removes the run from the in-memory catalog and drops the DuckDB view,
        but does NOT delete underlying Parquet files. This is intentional to
        prevent accidental data loss. Delete Parquet files manually if needed.

        Args:
            run_id: Run to unregister

        Returns:
            True if run was found and removed, False if run_id not found

        Note:
            After unregistering, the Parquet files remain at the original path.
            To fully remove a run's data, manually delete the directory returned
            by `get_run(run_id).path` before calling this method.
        """
        if run_id not in self._datasets:
            return False

        del self._datasets[run_id]
        self._save_catalog()

        # Drop view from DuckDB
        if self._connection is not None:
            self._connection.execute(f'DROP VIEW IF EXISTS "{run_id}"')

        return True

    def get_run(self, run_id: str) -> DatasetInfo | None:
        """
        Get info for a specific run.

        Args:
            run_id: Run identifier

        Returns:
            DatasetInfo or None if not found
        """
        return self._datasets.get(run_id)

    def list_runs(self) -> Iterator[DatasetInfo]:
        """
        List all registered runs.

        Yields:
            DatasetInfo for each registered run
        """
        yield from self._datasets.values()

    def query(
        self,
        sql: str,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """
        Execute a SQL query across registered datasets.

        Args:
            sql: SQL query (can reference run_id as table names)
            params: Query parameters

        Returns:
            DuckDB result (can be converted to DataFrame)

        Usage:
            result = catalog.query("SELECT * FROM run_001 WHERE area > 100")
            df = result.df()  # Convert to pandas
        """
        if params:
            return self.connection.execute(sql, params)
        return self.connection.execute(sql)

    def get_all_features(
        self,
        run_ids: list[str] | None = None,
    ) -> Any:
        """
        Get unified view of all features.

        Args:
            run_ids: Specific runs to include (None = all)

        Returns:
            DuckDB relation that can be queried or converted to DataFrame
        """
        if run_ids is None:
            run_ids = list(self._datasets.keys())

        if not run_ids:
            # Return empty result
            return self.connection.execute("SELECT 1 WHERE FALSE")

        # Build UNION ALL query
        queries = []
        for run_id in run_ids:
            if run_id in self._datasets:
                queries.append(f"SELECT *, '{run_id}' as _run_id FROM \"{run_id}\"")

        if not queries:
            return self.connection.execute("SELECT 1 WHERE FALSE")

        union_query = " UNION ALL ".join(queries)
        return self.connection.execute(union_query)

    def get_summary(self) -> dict[str, Any]:
        """
        Get catalog summary statistics.

        Returns:
            Dictionary with summary info
        """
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
        """Format bytes as human readable string."""
        for unit in ["B", "KB", "MB", "GB", "TB"]:
            if size < 1024:
                return f"{size:.1f} {unit}"
            size //= 1024
        return f"{size:.1f} PB"

    def close(self) -> None:
        """Close DuckDB connection."""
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
    """
    Scan project directory for feature runs.

    Args:
        project_dir: Project directory to scan
        features_subdir: Subdirectory containing features

    Returns:
        List of discovered runs with paths
    """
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
