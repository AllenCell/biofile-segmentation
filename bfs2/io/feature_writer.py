"""
Feature Table Writers for BFS2.

This module provides abstractions for writing feature tables in various formats,
with support for streaming writes, atomic operations, and chunk management.

Writers:
- ParquetDatasetWriter: Write to partitioned Parquet dataset (default)
- CsvChunkWriter: Write to CSV file (for compatibility)

Usage:
    from bfs2.io.feature_writer import ParquetDatasetWriter

    writer = ParquetDatasetWriter(Path("features"))

    for chunk in feature_chunks:
        writer.write_chunk(chunk, {"timepoint": t})

    output_path = writer.finalize()
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from bfs2.utils.path_utils import safe_path_exists, win_safe_path

__all__ = [
    "FeatureTableWriter",
    "ParquetDatasetWriter",
    "CsvChunkWriter",
    "create_writer",
]

# Check for PyArrow
try:
    import pyarrow as pa
    import pyarrow.parquet as pq

    HAS_PYARROW = True
except ImportError:
    pa = None
    pq = None
    HAS_PYARROW = False


class FeatureTableWriter(ABC):
    """
    Abstract base class for feature table writers.

    All writers must implement:
    - write_chunk: Write a single chunk of features
    - finalize: Complete writing and return output path
    """

    @abstractmethod
    def write_chunk(
        self,
        df: pd.DataFrame,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """
        Write a chunk of features.

        Args:
            df: DataFrame containing features
            metadata: Optional metadata for this chunk

        Returns:
            Path to written chunk
        """
        pass

    @abstractmethod
    def finalize(self) -> Path:
        """
        Finalize writing and return output path.

        Returns:
            Path to final output (file or directory)
        """
        pass

    @abstractmethod
    def get_stats(self) -> dict[str, Any]:
        """
        Get writing statistics.

        Returns:
            Dictionary with stats (chunks written, rows, bytes, etc.)
        """
        pass


class ParquetDatasetWriter(FeatureTableWriter):
    """
    Write features to a partitioned Parquet dataset.

    Features:
    - Atomic writes (write to temp, then rename)
    - Opt-in key=value partitioning (partition_cols)
    - Manifest tracking
    - Compression support

    Usage:
        writer = ParquetDatasetWriter(
            output_dir=Path("features"),
            partition_cols=["position", "timepoint"],
        )

        for df_chunk in feature_generator():
            writer.write_chunk(df_chunk)

        output_path = writer.finalize()
    """

    def __init__(
        self,
        output_dir: Path,
        partition_cols: list[str] | None = None,
        compression: str = "zstd",
        compression_level: int = 3,
        row_group_size: int = 100000,
    ):
        """
        Initialize Parquet dataset writer.

        Args:
            output_dir: Directory for output files
            partition_cols: Metadata keys that place a chunk in ``key=value/`` directories
                (default: none, every chunk at the top, where the dataset readers glob);
                chunks whose metadata lacks one stay at the top
            compression: Compression codec (zstd, snappy, gzip, none)
            compression_level: Compression level (for zstd)
            row_group_size: Rows per row group
        """
        if not HAS_PYARROW:
            raise ImportError("PyArrow required for Parquet output. Install with: pip install pyarrow")

        self.output_dir = Path(output_dir)
        self.partition_cols = list(partition_cols or [])
        self.compression = compression
        self.compression_level = compression_level
        self.row_group_size = row_group_size

        # State
        self._chunks: list[dict[str, Any]] = []
        self._total_rows = 0
        self._total_bytes = 0

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write_chunk(
        self,
        df: pd.DataFrame,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """
        Write a chunk as a Parquet file.

        Uses atomic write (temp file then rename) to prevent corruption.
        """
        if df.empty:
            return self.output_dir

        chunk_idx = len(self._chunks)
        chunk_name = f"chunk_{chunk_idx:06d}.parquet"
        chunk_dir = self._partition_dir(metadata)
        chunk_path = chunk_dir / chunk_name

        # Convert to Arrow table
        table = pa.Table.from_pandas(df, preserve_index=False)

        # Write to temp file first (atomic)
        temp_fd, temp_path = tempfile.mkstemp(
            suffix=".parquet",
            dir=chunk_dir,
        )
        os.close(temp_fd)

        try:
            # Write with compression
            if self.compression == "zstd":
                pq.write_table(
                    table,
                    temp_path,
                    compression="zstd",
                    compression_level=self.compression_level,
                    row_group_size=self.row_group_size,
                )
            elif self.compression == "none":
                pq.write_table(
                    table,
                    temp_path,
                    compression=None,
                    row_group_size=self.row_group_size,
                )
            else:
                pq.write_table(
                    table,
                    temp_path,
                    compression=self.compression,
                    row_group_size=self.row_group_size,
                )

            # Atomic rename
            os.replace(temp_path, chunk_path)

        except Exception:
            # Clean up temp file on error
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            raise

        # Update stats
        chunk_size = chunk_path.stat().st_size
        self._total_rows += len(df)
        self._total_bytes += chunk_size

        # Record chunk info
        self._chunks.append(
            {
                "path": str(chunk_path),
                "name": chunk_name,
                "rows": len(df),
                "bytes": chunk_size,
                "columns": list(df.columns),
                "metadata": metadata or {},
                "written_at": datetime.now().isoformat(),
            }
        )

        return chunk_path

    def _partition_dir(self, metadata: dict[str, Any] | None) -> Path:
        """``output_dir/<col>=<value>/...`` when ``metadata`` names every partition column.

        Hive-style directories, so DuckDB / pyarrow can read the dataset partitioned
        (``read_parquet('dir/**/*.parquet', hive_partitioning=true)``). Characters that
        cannot appear in a path component are replaced with ``_``.
        """
        if not metadata or not self.partition_cols or any(c not in metadata for c in self.partition_cols):
            return self.output_dir
        unsafe = re.compile(r'[<>:"/\\|?*=]+')
        parts = [f"{c}={unsafe.sub('_', str(metadata[c]))}" for c in self.partition_cols]
        directory = self.output_dir.joinpath(*parts)
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def finalize(self) -> Path:
        """
        Finalize the dataset and write manifest.

        Returns:
            Path to output directory
        """
        # Write manifest
        manifest = {
            "format": "parquet",
            "version": "1.0",
            "created_at": datetime.now().isoformat(),
            "compression": self.compression,
            "total_rows": self._total_rows,
            "total_bytes": self._total_bytes,
            "num_chunks": len(self._chunks),
            "chunks": self._chunks,
        }

        manifest_path = self.output_dir / "_manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

        return self.output_dir

    def get_stats(self) -> dict[str, Any]:
        """Get writing statistics."""
        return {
            "format": "parquet",
            "output_dir": str(self.output_dir),
            "num_chunks": len(self._chunks),
            "total_rows": self._total_rows,
            "total_bytes": self._total_bytes,
            "compression": self.compression,
        }


class CsvChunkWriter(FeatureTableWriter):
    """
    Write features to a single CSV file.

    Supports streaming writes with header on first chunk.
    Primarily for compatibility/export purposes.
    """

    def __init__(
        self,
        output_path: Path,
        compression: str | None = None,
    ):
        """
        Initialize CSV writer.

        Args:
            output_path: Path to output CSV file
            compression: Compression (None, "gzip", "bz2", "xz")
        """
        self.output_path = Path(output_path)
        self.compression = compression

        # State
        self._first_chunk = True
        self._total_rows = 0
        self._columns: list[str] = []
        # Buffer chunks when compression enabled (can't append to compressed files)
        self._chunks: list[pd.DataFrame] = [] if compression else []

        # Create parent directory
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def write_chunk(
        self,
        df: pd.DataFrame,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Write a chunk to the CSV file."""
        if df.empty:
            return self.output_path

        # Track columns from first chunk; later chunks must match it exactly
        incoming = list(df.columns)
        if len(set(incoming)) != len(incoming):
            duplicated = sorted({str(c) for c in incoming if incoming.count(c) > 1})
            raise ValueError(
                f"Duplicate column names {duplicated} in a chunk written to {self.output_path}. "
                f"Columns established by the first chunk: {self._columns}; this chunk has {incoming}. "
                "Duplicated labels cannot be aligned between chunks and expand into a ragged CSV "
                "row; rename the columns so every name is unique before writing."
            )
        if self._first_chunk:
            self._columns = incoming
            self._first_chunk = False
        elif incoming != self._columns:
            missing = [c for c in self._columns if c not in incoming]
            extra = [c for c in incoming if c not in self._columns]
            if missing or extra or len(incoming) != len(self._columns):
                raise ValueError(
                    f"Chunk columns do not match the first chunk written to {self.output_path}. "
                    f"Missing: {missing}; unexpected: {extra}. "
                    f"First chunk had {self._columns}, this chunk has {incoming}. "
                    "Write every chunk with the same columns, or use a separate writer "
                    "for a different schema."
                )
            # Same columns in a different order: reorder so values stay under their header
            df = df[self._columns]

        self._total_rows += len(df)

        # Buffer chunks if compression enabled (can't append to compressed files)
        if self.compression:
            self._chunks.append(df.copy())
            return self.output_path

        # Write directly for uncompressed (supports append mode)
        mode = "w" if not safe_path_exists(self.output_path) else "a"
        header = mode == "w"

        df.to_csv(
            win_safe_path(self.output_path),
            mode=mode,
            header=header,
            index=False,
        )

        return self.output_path

    def finalize(self) -> Path:
        """Finalize and return output path."""
        # Write buffered chunks for compressed output
        if self.compression and self._chunks:
            combined = pd.concat(self._chunks, ignore_index=True)
            combined.to_csv(
                win_safe_path(self.output_path),
                index=False,
                compression=self.compression,  # type: ignore[arg-type]
            )
            self._chunks.clear()

        return self.output_path

    def get_stats(self) -> dict[str, Any]:
        """Get writing statistics."""
        size = self.output_path.stat().st_size if self.output_path.exists() else 0
        return {
            "format": "csv",
            "output_path": str(self.output_path),
            "total_rows": self._total_rows,
            "total_bytes": size,
            "compression": self.compression,
            "columns": self._columns,
        }


def create_writer(
    output_path: Path,
    format: str = "parquet",
    **kwargs,
) -> FeatureTableWriter:
    """
    Create a feature writer for the specified format.

    Args:
        output_path: Output path (directory for parquet, file for csv)
        format: Output format ("parquet" or "csv")
        **kwargs: Additional arguments for the writer

    Returns:
        Configured FeatureTableWriter instance
    """
    format = format.lower()

    if format == "parquet":
        return ParquetDatasetWriter(output_path, **kwargs)
    elif format == "csv":
        return CsvChunkWriter(output_path, **kwargs)
    else:
        raise ValueError(f"Unknown format: {format}. Use 'parquet' or 'csv'.")


def export_parquet_to_csv(
    parquet_dir: Path,
    csv_path: Path,
    columns: list[str] | None = None,
) -> Path:
    """
    Export Parquet dataset to single CSV file.

    Uses DuckDB for efficient conversion if available.

    Args:
        parquet_dir: Directory containing Parquet files
        csv_path: Output CSV path
        columns: Columns to include (None = all)

    Returns:
        Path to exported CSV
    """
    try:
        import duckdb

        con = duckdb.connect()

        if columns:
            col_str = ", ".join('"' + c.replace('"', '""') + '"' for c in columns)
        else:
            col_str = "*"

        safe_pattern = str(Path(parquet_dir) / "*.parquet").replace("'", "''")
        safe_csv_path = str(csv_path).replace("'", "''")

        con.execute(f"""
            COPY (SELECT {col_str} FROM read_parquet('{safe_pattern}'))
            TO '{safe_csv_path}' (HEADER, DELIMITER ',')
        """)

        return csv_path

    except ImportError:
        # Fallback to pandas
        import pandas as pd

        dfs = []
        for parquet_file in parquet_dir.glob("*.parquet"):
            df = pd.read_parquet(parquet_file, columns=columns)
            dfs.append(df)

        if dfs:
            combined = pd.concat(dfs, ignore_index=True)
            combined.to_csv(win_safe_path(csv_path), index=False)

        return csv_path
