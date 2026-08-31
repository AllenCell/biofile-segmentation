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
    out = m._read_metadata_concurrent(["a", "b", "c"], "nd2_direct")
    assert set(out) == {"a", "b", "c"}
    assert out["b"] == {"scene_names": ["S_b"]}
    assert set(seen) == {"a", "b", "c"}  # every path read (concurrently)


def test_read_metadata_concurrent_empty_is_noop():
    import bfs2.ui.streamlit_app.pages.load_data as m

    assert m._read_metadata_concurrent([], "nd2_direct") == {}


def test_read_metadata_concurrent_one_failure_yields_none(monkeypatch):
    import bfs2.ui.streamlit_app.pages.load_data as m

    def fake(path, mode, sig):
        if path == "bad":
            raise RuntimeError("unreadable")
        return {"ok": True}

    monkeypatch.setattr(m, "get_cached_metadata", fake)
    out = m._read_metadata_concurrent(["good", "bad"], "nd2_direct")
    assert out["good"] == {"ok": True}
    assert out["bad"] is None  # failure isolated, not raised


# --- metadata cache key must not invalidate itself ---------------------------
#
# get_cached_metadata keyed on a signature that folded in voxel_xy_um/voxel_z_um.
# Loading metadata writes those very params back (sync_metadata_to_params), so
# the key changed after every load and the next rerun missed — a full
# re-extraction per interaction, ~4.6s of subblock-directory re-parse on a
# remote CZI. Only TIFF folders, which have no embedded voxel sizes, may key on
# those params.


def test_layout_sig_is_constant_for_non_tiff_paths(monkeypatch):
    """A CZI/ND2 path must key on a constant so voxel write-backs cannot churn it."""
    import bfs2.ui.streamlit_app.pages.load_data as m

    monkeypatch.setattr(m, "_directory_is_tiff_folder", lambda _p: False)

    # Same path, different voxel params: the key must not move.
    monkeypatch.setattr(m, "get_params", lambda: {"voxel_xy_um": "", "voxel_z_um": ""})
    before = m._current_tiff_layout_sig("s3://bucket/a.czi")
    monkeypatch.setattr(m, "get_params", lambda: {"voxel_xy_um": "0.16", "voxel_z_um": "0.5"})
    after = m._current_tiff_layout_sig("s3://bucket/a.czi")

    assert before == after == ""


def test_layout_sig_still_varies_for_tiff_folders(monkeypatch):
    """TIFF folders have no embedded voxel sizes, so those params are real inputs."""
    import bfs2.ui.streamlit_app.pages.load_data as m

    monkeypatch.setattr(m, "_directory_is_tiff_folder", lambda _p: True)

    monkeypatch.setattr(m, "get_params", lambda: {"voxel_xy_um": "0.10", "voxel_z_um": "0.5"})
    first = m._current_tiff_layout_sig("/data/tiffs")
    monkeypatch.setattr(m, "get_params", lambda: {"voxel_xy_um": "0.16", "voxel_z_um": "0.5"})
    second = m._current_tiff_layout_sig("/data/tiffs")

    assert first and second and first != second


def test_layout_sig_without_a_path_keeps_the_old_behaviour(monkeypatch):
    """Callers that cannot name a path still get a signature, not a crash."""
    import bfs2.ui.streamlit_app.pages.load_data as m

    monkeypatch.setattr(m, "get_params", lambda: {"voxel_xy_um": "0.16", "voxel_z_um": "0.5"})
    assert m._current_tiff_layout_sig() != ""


def test_concurrent_prefetch_keys_match_the_per_row_reads(monkeypatch):
    """The prefetch and the reads that follow it must compute the same key.

    One signature for a whole mixed filelist warmed entries the per-row reads
    then missed, wasting the prefetch entirely.
    """
    import bfs2.ui.streamlit_app.pages.load_data as m

    keys: list[tuple[str, str]] = []

    monkeypatch.setattr(m, "_directory_is_tiff_folder", lambda p: str(p).endswith("_tiffs"))
    monkeypatch.setattr(m, "get_params", lambda: {"voxel_xy_um": "0.16", "voxel_z_um": "0.5"})
    monkeypatch.setattr(m, "get_cached_metadata", lambda p, mode, sig: keys.append((p, sig)) or {"ok": True})

    m._read_metadata_concurrent(["a.czi", "b_tiffs"], "nd2_direct")

    by_path = dict(keys)
    assert by_path["a.czi"] == m._current_tiff_layout_sig("a.czi")
    assert by_path["b_tiffs"] == m._current_tiff_layout_sig("b_tiffs")
    assert by_path["a.czi"] != by_path["b_tiffs"]  # per-path, not one shared signature
