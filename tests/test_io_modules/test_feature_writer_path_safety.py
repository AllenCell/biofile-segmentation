"""Tests for feature_writer path-safety wrappers (Windows long-path regression)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bfs2.io.feature_writer import CsvChunkWriter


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
