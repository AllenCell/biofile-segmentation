"""Tests for CsvChunkWriter chunk-to-chunk schema handling."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bfs2.io.feature_writer import CsvChunkWriter


@pytest.mark.unit
def test_write_chunk_reordered_columns_keeps_values_under_their_header(tmp_path: Path):
    """A chunk whose columns are permuted must be reordered, not appended blindly."""
    out_path = tmp_path / "features.csv"
    writer = CsvChunkWriter(out_path)

    writer.write_chunk(pd.DataFrame({"area": [10], "intensity": [20]}))
    writer.write_chunk(pd.DataFrame({"intensity": [40], "area": [30]}))
    writer.finalize()

    assert pd.read_csv(out_path).to_dict("list") == {"area": [10, 30], "intensity": [20, 40]}


@pytest.mark.unit
def test_write_chunk_consistent_columns_round_trip(tmp_path: Path):
    """Stable column order still appends rows unchanged."""
    out_path = tmp_path / "features.csv"
    writer = CsvChunkWriter(out_path)

    writer.write_chunk(pd.DataFrame({"area": [10], "intensity": [20]}))
    writer.write_chunk(pd.DataFrame({"area": [30], "intensity": [40]}))
    writer.finalize()

    assert pd.read_csv(out_path).to_dict("list") == {"area": [10, 30], "intensity": [20, 40]}


@pytest.mark.unit
def test_write_chunk_missing_column_raises(tmp_path: Path):
    """A chunk missing an established column must be rejected, not silently shifted."""
    writer = CsvChunkWriter(tmp_path / "features.csv")
    writer.write_chunk(pd.DataFrame({"area": [10], "intensity": [20]}))

    with pytest.raises(ValueError, match="Missing: \\['intensity'\\]"):
        writer.write_chunk(pd.DataFrame({"area": [30]}))


@pytest.mark.unit
def test_write_chunk_extra_column_raises(tmp_path: Path):
    """A chunk carrying an unexpected column must be rejected."""
    writer = CsvChunkWriter(tmp_path / "features.csv")
    writer.write_chunk(pd.DataFrame({"area": [10], "intensity": [20]}))

    with pytest.raises(ValueError, match="unexpected: \\['texture'\\]"):
        writer.write_chunk(pd.DataFrame({"area": [30], "intensity": [40], "texture": [1]}))


@pytest.mark.unit
def test_write_chunk_duplicate_columns_in_first_chunk_raises(tmp_path: Path):
    """Duplicated labels are rejected before anything is written."""
    out_path = tmp_path / "features.csv"
    writer = CsvChunkWriter(out_path)

    with pytest.raises(ValueError, match="Duplicate column names \\['a'\\]"):
        writer.write_chunk(pd.DataFrame([[1, 2, 3]], columns=["a", "a", "b"]))

    assert not out_path.exists()


@pytest.mark.unit
def test_write_chunk_duplicate_columns_in_later_chunk_raises(tmp_path: Path):
    """A later chunk with duplicated labels must be rejected before the reindex."""
    out_path = tmp_path / "features.csv"
    writer = CsvChunkWriter(out_path)
    writer.write_chunk(pd.DataFrame({"area": [10], "intensity": [20], "texture": [30]}))

    with pytest.raises(ValueError, match="Duplicate column names \\['area'\\]"):
        writer.write_chunk(pd.DataFrame([[40, 50, 60]], columns=["area", "area", "intensity"]))

    assert pd.read_csv(out_path).to_dict("list") == {"area": [10], "intensity": [20], "texture": [30]}


@pytest.mark.unit
def test_write_chunk_reordered_columns_with_compression(tmp_path: Path):
    """The buffered (compressed) path applies the same column ordering."""
    out_path = tmp_path / "features.csv.gz"
    writer = CsvChunkWriter(out_path, compression="gzip")

    writer.write_chunk(pd.DataFrame({"area": [10], "intensity": [20]}))
    writer.write_chunk(pd.DataFrame({"intensity": [40], "area": [30]}))
    writer.finalize()

    read_back = pd.read_csv(out_path, compression="gzip")
    assert list(read_back.columns) == ["area", "intensity"]
    assert read_back.to_dict("list") == {"area": [10, 30], "intensity": [20, 40]}
