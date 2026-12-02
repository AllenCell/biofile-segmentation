"""Tests for feature_writer path-safety wrappers (Windows long-path regression)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bfs2.io.feature_writer import CsvChunkWriter, export_parquet_to_csv


@pytest.mark.unit
def test_csv_chunk_writer_round_trip(tmp_path: Path):
    """CsvChunkWriter.write_chunk + finalize must produce a readable CSV.

    Exercises the win_safe_path wrappers around `df.to_csv` (append + finalize
    paths) and `safe_path_exists` for the mode selection on subsequent writes.
    """
    out_path = tmp_path / "features.csv"
    writer = CsvChunkWriter(out_path)

    chunk1 = pd.DataFrame({"object_id": [1, 2], "value": [0.1, 0.2]})
    chunk2 = pd.DataFrame({"object_id": [3, 4], "value": [0.3, 0.4]})

    writer.write_chunk(chunk1)
    writer.write_chunk(chunk2)
    final_path = writer.finalize()

    assert final_path == out_path
    assert out_path.is_file()
    read_back = pd.read_csv(out_path)
    assert list(read_back["object_id"]) == [1, 2, 3, 4]
    assert list(read_back["value"]) == [0.1, 0.2, 0.3, 0.4]


@pytest.mark.unit
def test_export_parquet_to_csv_apostrophe_in_paths(tmp_path: Path):
    """Apostrophes in the input and output paths must not break the DuckDB export."""
    parquet_dir = tmp_path / "O'Brien"
    parquet_dir.mkdir()
    pd.DataFrame({"object_id": [1, 2], "signal": [0.5, 1.5]}).to_parquet(
        parquet_dir / "chunk_000000.parquet", index=False
    )
    csv_dir = tmp_path / "D'Arcy"
    csv_dir.mkdir()
    csv_path = csv_dir / "out.csv"

    assert export_parquet_to_csv(parquet_dir, csv_path) == csv_path
    read_back = pd.read_csv(csv_path)
    assert list(read_back["object_id"]) == [1, 2]
    assert list(read_back["signal"]) == [0.5, 1.5]


@pytest.mark.unit
def test_export_parquet_to_csv_apostrophe_paths_with_column_subset(tmp_path: Path):
    """Column selection stays a plain column list, quoted as identifiers."""
    parquet_dir = tmp_path / "O'Brien"
    parquet_dir.mkdir()
    pd.DataFrame({"object_id": [1, 2], "signal": [0.5, 1.5], "area mean": [3, 4]}).to_parquet(
        parquet_dir / "chunk_000000.parquet", index=False
    )
    csv_path = tmp_path / "O'Out" / "out.csv"
    csv_path.parent.mkdir()

    export_parquet_to_csv(parquet_dir, csv_path, columns=["area mean", "object_id"])
    read_back = pd.read_csv(csv_path)
    assert list(read_back.columns) == ["area mean", "object_id"]
    assert list(read_back["area mean"]) == [3, 4]
