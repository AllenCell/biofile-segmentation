"""Tests for performance-related helpers added to the classification UI page.

These cover the lazy-load helpers introduced to prevent re-reading large
files on every Streamlit rerun while the user toggles unrelated widgets
on the Classification page (e.g., the Template Source radio).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest


@pytest.mark.unit
def test_file_mtime_returns_stat_mtime_ns(tmp_path: Path):
    from bfs2.ui.streamlit_app.pages.classification import _file_mtime

    f = tmp_path / "x.bin"
    f.write_bytes(b"hello")
    result = _file_mtime(str(f))
    assert isinstance(result, int)
    assert result == f.stat().st_mtime_ns


@pytest.mark.unit
def test_file_mtime_missing_file_returns_zero(tmp_path: Path):
    from bfs2.ui.streamlit_app.pages.classification import _file_mtime

    assert _file_mtime(str(tmp_path / "does_not_exist.bin")) == 0


@pytest.mark.unit
def test_load_features_preview_csv(tmp_path: Path):
    from bfs2.ui.streamlit_app.pages.classification import _file_mtime, _load_features_preview

    df = pd.DataFrame({"a": range(10), "b": range(10, 20)})
    csv_path = tmp_path / "features.csv"
    df.to_csv(csv_path, index=False)

    n_rows, columns, head = _load_features_preview(str(csv_path), _file_mtime(str(csv_path)))
    assert n_rows == 10
    assert columns == ["a", "b"]
    assert len(head) == 3
    assert list(head.columns) == ["a", "b"]


@pytest.mark.unit
def test_load_features_preview_parquet(tmp_path: Path):
    pytest.importorskip("pyarrow")
    from bfs2.ui.streamlit_app.pages.classification import _file_mtime, _load_features_preview

    df = pd.DataFrame({"a": range(7), "b": range(7)})
    pq_path = tmp_path / "features.parquet"
    df.to_parquet(pq_path)

    n_rows, columns, head = _load_features_preview(str(pq_path), _file_mtime(str(pq_path)))
    assert n_rows == 7
    assert set(columns) == {"a", "b"}
    assert len(head) == 3


@pytest.mark.unit
def test_read_model_bytes_returns_file_contents(tmp_path: Path):
    from bfs2.ui.streamlit_app.pages.classification import _file_mtime, _read_model_bytes

    payload = b"\x80\x04fake-pickle-bytes\x00\x01\x02"
    pkl = tmp_path / "model.pkl"
    pkl.write_bytes(payload)

    assert _read_model_bytes(str(pkl), _file_mtime(str(pkl))) == payload
