"""Unit tests for bfs2.utils.scene_selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bfs2.utils.scene_selection import coerce_bool_series, get_selected_scene_keys


@pytest.mark.unit
class TestCoerceBoolSeries:
    def test_native_bool_passthrough(self):
        s = pd.Series([True, False, True], dtype=bool)
        out = coerce_bool_series(s)
        assert out.dtype == bool
        assert out.tolist() == [True, False, True]

    @pytest.mark.parametrize(
        "raw,expected",
        [
            (["True", "False", "True"], [True, False, True]),
            (["TRUE", "FALSE", "TRUE"], [True, False, True]),
            (["true", "false", "true"], [True, False, True]),
            (["yes", "no", "yes"], [True, False, True]),
            (["1", "0", "1"], [True, False, True]),
            (["t", "f", "y"], [True, False, True]),
        ],
    )
    def test_string_variants(self, raw, expected):
        out = coerce_bool_series(pd.Series(raw))
        assert out.dtype == bool
        assert out.tolist() == expected

    def test_nan_and_none_become_false(self):
        out = coerce_bool_series(pd.Series([None, np.nan, "True", "False"]))
        assert out.tolist() == [False, False, True, False]

    def test_numeric_zero_one(self):
        out = coerce_bool_series(pd.Series([1, 0, 1, 0]))
        assert out.tolist() == [True, False, True, False]

    def test_regression_bool_of_false_string(self):
        """Regression for the exact bug we're fixing: ``bool('FALSE')`` is
        True in Python, so the previous ``.fillna(False).astype(bool)``
        idiom marked every row selected."""
        # Native Python: this is the buggy behavior we're guarding against.
        assert bool("FALSE") is True

        # The helper must not have that bug.
        out = coerce_bool_series(pd.Series(["FALSE"]))
        assert out.tolist() == [False]


@pytest.mark.unit
class TestGetSelectedSceneKeys:
    def _df(self, rows):
        return pd.DataFrame(rows)

    def test_none_input(self):
        assert get_selected_scene_keys(None) is None

    def test_empty_df(self):
        assert get_selected_scene_keys(pd.DataFrame()) is None

    def test_missing_required_columns(self):
        df = self._df([{"path": "a.czi", "selected": True}])  # no scene_index
        assert get_selected_scene_keys(df) is None

    def test_multiscene_single_file(self):
        df = self._df(
            [
                {"path": "/data/movie.czi", "scene_index": 0, "selected": False},
                {"path": "/data/movie.czi", "scene_index": 1, "selected": True},
                {"path": "/data/movie.czi", "scene_index": 2, "selected": True},
                {"path": "/data/movie.czi", "scene_index": 3, "selected": False},
            ]
        )
        assert get_selected_scene_keys(df) == {"movie_S1", "movie_S2"}

    def test_single_scene_multi_file(self):
        df = self._df(
            [
                {"path": "/data/A.czi", "scene_index": 0, "selected": True},
                {"path": "/data/B.czi", "scene_index": 0, "selected": False},
                {"path": "/data/C.czi", "scene_index": 0, "selected": True},
            ]
        )
        assert get_selected_scene_keys(df) == {"A_S0", "C_S0"}

    def test_string_true_false_values(self):
        df = self._df(
            [
                {"path": "movie.czi", "scene_index": 0, "selected": "TRUE"},
                {"path": "movie.czi", "scene_index": 1, "selected": "FALSE"},
                {"path": "movie.czi", "scene_index": 2, "selected": "True"},
                {"path": "movie.czi", "scene_index": 3, "selected": "false"},
            ]
        )
        assert get_selected_scene_keys(df) == {"movie_S0", "movie_S2"}

    def test_no_rows_selected_returns_empty_set(self):
        df = self._df(
            [
                {"path": "movie.czi", "scene_index": 0, "selected": False},
                {"path": "movie.czi", "scene_index": 1, "selected": False},
            ]
        )
        result = get_selected_scene_keys(df)
        assert result == set()
        assert result is not None  # explicit "process nothing", not "process all"

    def test_nan_path_or_index_skipped(self):
        df = self._df(
            [
                {"path": "movie.czi", "scene_index": 0, "selected": True},
                {"path": np.nan, "scene_index": 1, "selected": True},
                {"path": "movie.czi", "scene_index": np.nan, "selected": True},
            ]
        )
        assert get_selected_scene_keys(df) == {"movie_S0"}

    def test_path_extension_stripped(self):
        df = self._df(
            [
                {"path": "/long/dir/3500007355_20250509_20X_Timelapse.czi", "scene_index": 8, "selected": True},
            ]
        )
        assert get_selected_scene_keys(df) == {"3500007355_20250509_20X_Timelapse_S8"}

    def test_scene_index_as_string_or_float(self):
        df = self._df(
            [
                {"path": "movie.czi", "scene_index": "5", "selected": True},
                {"path": "movie.czi", "scene_index": 6.0, "selected": True},
            ]
        )
        assert get_selected_scene_keys(df) == {"movie_S5", "movie_S6"}

    def test_ome_zarr_url_strips_infix(self):
        """URL OME-Zarr rows strip '.ome' to match extraction's URL branch."""
        df = self._df(
            [
                {
                    "path": "https://allencell.s3.amazonaws.com/aics/emt/3500006256_19_raw_converted.ome.zarr",
                    "scene_index": 0,
                    "selected": True,
                },
            ]
        )
        assert get_selected_scene_keys(df) == {"3500006256_19_raw_converted_S0"}

    def test_local_ome_zarr_keeps_infix(self):
        """LOCAL OME-Zarr/OME-TIFF rows KEEP '.ome' — preprocessing names the
        scene folder ``fused.ome_S0`` for a local ``fused.ome.zarr`` input, so
        the predicted key must retain the infix or the selected row is dropped."""
        df = self._df(
            [
                {"path": "/proj/fused.ome.zarr", "scene_index": 0, "selected": True},
                {"path": "/data/sample.ome.tiff", "scene_index": 2, "selected": True},
            ]
        )
        assert get_selected_scene_keys(df) == {"fused.ome_S0", "sample.ome_S2"}


@pytest.mark.unit
class TestPersistSelectionToCsv:
    def test_writes_dataframe_with_selection(self, tmp_path):
        from bfs2.utils.scene_selection import persist_selection_to_csv

        csv_path = tmp_path / "filelist.csv"
        df = pd.DataFrame(
            [
                {"path": "movie.czi", "scene_index": 0, "selected": True},
                {"path": "movie.czi", "scene_index": 1, "selected": False},
                {"path": "movie.czi", "scene_index": 2, "selected": True},
            ]
        )
        assert persist_selection_to_csv(df, csv_path) is True

        written = pd.read_csv(csv_path)
        assert get_selected_scene_keys(written) == {"movie_S0", "movie_S2"}

    def test_overwrites_stale_all_selected_csv(self, tmp_path):
        from bfs2.utils.scene_selection import persist_selection_to_csv

        csv_path = tmp_path / "filelist.csv"
        # Stale on-disk CSV: every scene selected.
        pd.DataFrame([{"path": "movie.czi", "scene_index": i, "selected": True} for i in range(3)]).to_csv(
            csv_path, index=False
        )

        # Live selection: only scene 1.
        live = pd.DataFrame([{"path": "movie.czi", "scene_index": i, "selected": (i == 1)} for i in range(3)])
        assert persist_selection_to_csv(live, csv_path) is True
        assert get_selected_scene_keys(pd.read_csv(csv_path)) == {"movie_S1"}

    def test_none_dataframe_returns_false(self, tmp_path):
        from bfs2.utils.scene_selection import persist_selection_to_csv

        csv_path = tmp_path / "filelist.csv"
        assert persist_selection_to_csv(None, csv_path) is False
        assert not csv_path.exists()

    def test_empty_dataframe_returns_false(self, tmp_path):
        from bfs2.utils.scene_selection import persist_selection_to_csv

        assert persist_selection_to_csv(pd.DataFrame(), tmp_path / "f.csv") is False

    def test_missing_required_columns_returns_false(self, tmp_path):
        from bfs2.utils.scene_selection import persist_selection_to_csv

        csv_path = tmp_path / "filelist.csv"
        # Has 'path' but no 'selected' column.
        df = pd.DataFrame([{"path": "movie.czi", "scene_index": 0}])
        assert persist_selection_to_csv(df, csv_path) is False
        assert not csv_path.exists()
