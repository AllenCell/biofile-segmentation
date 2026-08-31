"""Unit tests for Phase 4 / 4B UI performance & memory helpers.

These exercise the *pure* logic extracted from the Streamlit pages (cache
keys / signatures, LRU eviction, debounce hashes, slider bounds, discovery
helpers, stale-index defaults). Full Streamlit rendering is impractical in a
unit test, so the page logic was extracted into
``bfs2.ui.streamlit_app.perf_helpers`` (and ``dask_loaders.create_lazy_array``)
where it can be tested directly.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from bfs2.ui.streamlit_app.perf_helpers import (
    coerce_channel_index,
    dir_mtime_token,
    directory_has_tifs,
    discover_mask_sources,
    export_frame_indices,
    file_table_signature,
    lru_put,
    paginate_dataframe,
    preview_needs_reload,
    preview_param_signature,
    quick_preview_bounds,
    resolve_stale_selection,
    scan_channel_indices,
    tiff_layout_signature,
)

pytestmark = pytest.mark.unit


def _write_tif(path: Path, shape=(3, 8, 8)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(path), np.zeros(shape, dtype=np.uint16))


# --------------------------------------------------------------------------- #
# Discovery helpers (U14 / U15 / U18 / U31)
# --------------------------------------------------------------------------- #
class TestDirectoryHasTifs:
    def test_empty_dir_false(self, tmp_path: Path):
        assert directory_has_tifs(tmp_path) is False

    def test_missing_dir_false(self, tmp_path: Path):
        assert directory_has_tifs(tmp_path / "nope") is False

    def test_flat_tif_true(self, tmp_path: Path):
        _write_tif(tmp_path / "a.tif")
        assert directory_has_tifs(tmp_path) is True

    def test_nested_tif_true(self, tmp_path: Path):
        _write_tif(tmp_path / "sub" / "a.tiff")
        assert directory_has_tifs(tmp_path) is True


class TestScanChannelIndices:
    _RE = re.compile(r"_C(\d+)_")

    def test_collects_channel_indices(self, tmp_path: Path):
        _write_tif(tmp_path / "img_C0_T001.tif")
        _write_tif(tmp_path / "img_C2_T001.tif")
        _write_tif(tmp_path / "sub" / "img_C5_T002.tiff")
        assert scan_channel_indices(tmp_path, self._RE) == {0, 2, 5}

    def test_ignores_non_matching(self, tmp_path: Path):
        _write_tif(tmp_path / "no_channel.tif")
        assert scan_channel_indices(tmp_path, self._RE) == set()

    def test_missing_dir_empty(self, tmp_path: Path):
        assert scan_channel_indices(tmp_path / "missing", self._RE) == set()


class TestDirMtimeToken:
    def test_reflects_child_mtime_changes(self, tmp_path: Path):
        import os

        f = tmp_path / "new.tif"
        _write_tif(f)
        before = dir_mtime_token(tmp_path)
        # Bump the child's mtime by a clear margin (avoids filesystem tick races).
        future = (f.stat().st_mtime_ns + 10_000_000_000) / 1e9
        os.utime(f, (future, future))
        after = dir_mtime_token(tmp_path)
        assert after > before

    def test_missing_dir_zero(self, tmp_path: Path):
        assert dir_mtime_token(tmp_path / "missing") == 0


class TestDiscoverMaskSources:
    def test_sorted_unique(self, tmp_path: Path):
        _write_tif(tmp_path / "b.tif")
        _write_tif(tmp_path / "a.tif")
        _write_tif(tmp_path / "sub" / "c.tiff")
        found = discover_mask_sources(tmp_path)
        assert found == sorted(found)
        assert len(found) == 3

    def test_missing_dir_empty(self, tmp_path: Path):
        assert discover_mask_sources(tmp_path / "missing") == []


# --------------------------------------------------------------------------- #
# Preview debounce signature (U2 / U24)
# --------------------------------------------------------------------------- #
class TestPreviewParamSignature:
    def test_stable_for_same_params(self):
        a = preview_param_signature("f.nd2", 0, [0, 1], -1, 0)
        b = preview_param_signature("f.nd2", 0, [0, 1], -1, 0)
        assert a == b

    def test_channel_order_independent(self):
        a = preview_param_signature("f.nd2", 0, [0, 1], -1, 0)
        b = preview_param_signature("f.nd2", 0, [1, 0], -1, 0)
        assert a == b

    def test_changes_with_timepoint(self):
        a = preview_param_signature("f.nd2", 0, [0], -1, 0)
        b = preview_param_signature("f.nd2", 1, [0], -1, 0)
        assert a != b

    def test_changes_with_scene_and_z(self):
        base = preview_param_signature("f.nd2", 0, [0], -1, 0)
        assert preview_param_signature("f.nd2", 0, [0], 5, 0) != base
        assert preview_param_signature("f.nd2", 0, [0], -1, 1) != base

    def test_needs_reload(self):
        sig = preview_param_signature("f.nd2", 0, [0], -1, 0)
        assert preview_needs_reload(None, sig) is True
        assert preview_needs_reload("stale", sig) is True
        assert preview_needs_reload(sig, sig) is False


# --------------------------------------------------------------------------- #
# File-table signature (U12)
# --------------------------------------------------------------------------- #
class TestFileTableSignature:
    def test_none(self):
        assert file_table_signature(None) == "none"

    def test_stable(self):
        df = pd.DataFrame({"path": ["a", "b"], "scene_index": [0, 1]})
        assert file_table_signature(df) == file_table_signature(df.copy())

    def test_changes_on_edit(self):
        df = pd.DataFrame({"path": ["a", "b"], "channels": ["0", "1"]})
        before = file_table_signature(df)
        df2 = df.copy()
        df2.loc[0, "channels"] = "0,1"
        assert file_table_signature(df2) != before

    def test_changes_on_row_count(self):
        df = pd.DataFrame({"path": ["a"]})
        df2 = pd.DataFrame({"path": ["a", "b"]})
        assert file_table_signature(df) != file_table_signature(df2)


# --------------------------------------------------------------------------- #
# Stale-selection guard (U27)
# --------------------------------------------------------------------------- #
class TestResolveStaleSelection:
    def test_keeps_valid(self):
        assert resolve_stale_selection(2, [1, 2, 3]) == 2

    def test_snaps_to_first_when_stale(self):
        assert resolve_stale_selection(9, [1, 2, 3]) == 1

    def test_none_when_no_options(self):
        assert resolve_stale_selection(1, []) is None


# --------------------------------------------------------------------------- #
# Channel-index coercion (stale formatted label from Streamlit)
# --------------------------------------------------------------------------- #
class TestCoerceChannelIndex:
    def test_int_value_passes_through(self):
        assert coerce_channel_index(2, 0) == 2

    def test_numeric_string_is_parsed(self):
        assert coerce_channel_index("3", 0) == 3

    def test_stale_label_yields_leading_index(self):
        assert coerce_channel_index("0: 488", 7) == 0

    def test_non_numeric_label_falls_back(self):
        assert coerce_channel_index("TL", 5) == 5

    def test_none_falls_back(self):
        assert coerce_channel_index(None, 4) == 4


# --------------------------------------------------------------------------- #
# Bounded LRU (U22)
# --------------------------------------------------------------------------- #
class TestLruPut:
    def test_evicts_oldest(self):
        cache: dict[str, int] = {}
        for i in range(5):
            lru_put(cache, f"k{i}", i, maxsize=3)
        assert list(cache.keys()) == ["k2", "k3", "k4"]

    def test_update_moves_to_recent(self):
        cache: dict[str, int] = {}
        lru_put(cache, "a", 1, 3)
        lru_put(cache, "b", 2, 3)
        lru_put(cache, "c", 3, 3)
        lru_put(cache, "a", 10, 3)  # touch 'a' -> most recent
        lru_put(cache, "d", 4, 3)  # evicts 'b' (now oldest)
        assert "b" not in cache
        assert cache["a"] == 10
        assert set(cache.keys()) == {"a", "c", "d"}

    def test_zero_maxsize_clears(self):
        cache = {"a": 1}
        lru_put(cache, "b", 2, maxsize=0)
        assert cache == {}


# --------------------------------------------------------------------------- #
# Quick-preview bounds (U26)
# --------------------------------------------------------------------------- #
class TestQuickPreviewBounds:
    def test_none(self):
        assert quick_preview_bounds(None) == {"z_max": 0, "c_max": 0, "t_max": 0}

    def test_3d(self):
        assert quick_preview_bounds((40, 100, 100))["z_max"] == 39

    def test_4d(self):
        b = quick_preview_bounds((3, 40, 100, 100))
        assert b["c_max"] == 2
        assert b["z_max"] == 39

    def test_5d(self):
        b = quick_preview_bounds((10, 3, 40, 100, 100))
        assert b["t_max"] == 9
        assert b["c_max"] == 2
        assert b["z_max"] == 39


# --------------------------------------------------------------------------- #
# Export frame bounds (U6) and pagination (U13)
# --------------------------------------------------------------------------- #
class TestExportFrameIndices:
    def test_uncapped(self):
        assert export_frame_indices(5, None) == [0, 1, 2, 3, 4]

    def test_capped(self):
        assert export_frame_indices(100, 3) == [0, 1, 2]

    def test_cap_larger_than_n(self):
        assert export_frame_indices(2, 10) == [0, 1]


class TestPaginateDataframe:
    def test_pages(self):
        df = pd.DataFrame({"x": range(10)})
        page0, n = paginate_dataframe(df, 0, 4)
        assert n == 3
        assert list(page0["x"]) == [0, 1, 2, 3]
        page2, _ = paginate_dataframe(df, 2, 4)
        assert list(page2["x"]) == [8, 9]

    def test_clamps_page(self):
        df = pd.DataFrame({"x": range(10)})
        page, n = paginate_dataframe(df, 99, 4)
        assert list(page["x"]) == [8, 9]

    def test_no_pagination(self):
        df = pd.DataFrame({"x": range(10)})
        page, n = paginate_dataframe(df, 0, 0)
        assert n == 1
        assert len(page) == 10


# --------------------------------------------------------------------------- #
# TIFF layout signature (U30)
# --------------------------------------------------------------------------- #
class TestTiffLayoutSignature:
    def test_stable(self):
        a = tiff_layout_signature("rx", "auto", "0.1", "0.5")
        b = tiff_layout_signature("rx", "auto", "0.1", "0.5")
        assert a == b

    def test_changes_with_regex(self):
        a = tiff_layout_signature("rx", "auto", None, None)
        b = tiff_layout_signature("ry", "auto", None, None)
        assert a != b

    def test_changes_with_voxel(self):
        a = tiff_layout_signature("rx", "auto", "0.1", "0.5")
        b = tiff_layout_signature("rx", "auto", "0.2", "0.5")
        assert a != b


# --------------------------------------------------------------------------- #
# Lazy single-file loading (U5 / U32)
# --------------------------------------------------------------------------- #
class TestCreateLazyArray:
    def test_lazy_matches_eager_3d(self, tmp_path: Path):
        from bfs2.visualization.dask_loaders import create_lazy_array

        vol = np.random.randint(0, 5, (4, 8, 8), dtype=np.uint16)
        p = tmp_path / "m.tif"
        tifffile.imwrite(str(p), vol)

        arr = create_lazy_array(str(p))
        assert arr is not None
        assert arr.shape == (4, 8, 8)
        assert arr.dtype == vol.dtype
        # Computing yields the same data as an eager read.
        np.testing.assert_array_equal(np.asarray(arr.compute()), vol)

    def test_none_for_empty(self):
        from bfs2.visualization.dask_loaders import create_lazy_array

        assert create_lazy_array("") is None
