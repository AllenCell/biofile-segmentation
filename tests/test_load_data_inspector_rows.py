r"""Tests for ``_inspector_rows`` — the Load Data file-inspector row selection.

Regression: a windows/UNC file list (``\\allen\...``) opened where that share
isn't mounted validates every row as invalid (``os.path.exists`` False), which
left ``valid_df`` empty and silently suppressed the ENTIRE Load Data inspector
(crop/channel/metadata/preview widgets) — only the table + Save button showed.
The inspector must fall back to the selected rows so parameters stay editable.
"""

from __future__ import annotations

import pandas as pd
import pytest

from bfs2.ui.streamlit_app.pages.load_data import _inspector_rows

pytestmark = pytest.mark.unit


def test_prefers_valid_rows_when_any_valid():
    df = pd.DataFrame({"path": ["a", "b"], "valid": [False, True], "selected": [True, True]})
    rows, unverified = _inspector_rows(df)
    assert not unverified
    assert rows["path"].tolist() == ["b"]


def test_falls_back_to_selected_when_none_valid():
    # the \\allen\... UNC case: nothing validates, but rows are selected
    df = pd.DataFrame({"path": ["a", "b", "c"], "valid": [False, False, False], "selected": [True, False, True]})
    rows, unverified = _inspector_rows(df)
    assert unverified
    assert rows["path"].tolist() == ["a", "c"]  # selected rows, not the whole table


def test_no_valid_no_selected_returns_empty_not_unverified():
    df = pd.DataFrame({"path": ["a"], "valid": [False], "selected": [False]})
    rows, unverified = _inspector_rows(df)
    assert len(rows) == 0
    assert not unverified  # nothing to show, no warning


def test_missing_valid_column_uses_full_frame():
    df = pd.DataFrame({"path": ["a", "b"], "selected": [True, True]})
    rows, unverified = _inspector_rows(df)
    assert not unverified
    assert len(rows) == 2


def test_scenes_need_metadata_true_when_any_blank():
    from bfs2.ui.streamlit_app.pages.load_data import _scenes_need_metadata

    assert _scenes_need_metadata(pd.Series(["Scene_0", ""])) is True
    assert _scenes_need_metadata(pd.Series(["Scene_0", None])) is True


def test_scenes_need_metadata_false_when_all_populated():
    from bfs2.ui.streamlit_app.pages.load_data import _scenes_need_metadata

    # already-labeled file list -> no metadata read needed (instant load / fast sync)
    assert _scenes_need_metadata(pd.Series(["Scene_0", "Scene_1"])) is False
    assert _scenes_need_metadata(pd.Series([], dtype=object)) is False


def test_read_metadata_concurrent_reads_all_paths(monkeypatch):
    import bfs2.ui.streamlit_app.pages.load_data as m

    seen = []

    def fake(path, mode, sig):
        seen.append(path)
        return {"scene_names": [f"S_{path}"]}

    monkeypatch.setattr(m, "get_cached_metadata", fake)
    out = m._read_metadata_concurrent(["a", "b", "c"], "nd2_direct", "")
    assert set(out) == {"a", "b", "c"}
    assert out["b"] == {"scene_names": ["S_b"]}
    assert set(seen) == {"a", "b", "c"}  # every path read (concurrently)


def test_read_metadata_concurrent_empty_is_noop():
    import bfs2.ui.streamlit_app.pages.load_data as m

    assert m._read_metadata_concurrent([], "nd2_direct", "") == {}


def test_read_metadata_concurrent_one_failure_yields_none(monkeypatch):
    import bfs2.ui.streamlit_app.pages.load_data as m

    def fake(path, mode, sig):
        if path == "bad":
            raise RuntimeError("unreadable")
        return {"ok": True}

    monkeypatch.setattr(m, "get_cached_metadata", fake)
    out = m._read_metadata_concurrent(["good", "bad"], "nd2_direct", "")
    assert out["good"] == {"ok": True}
    assert out["bad"] is None  # failure isolated, not raised
