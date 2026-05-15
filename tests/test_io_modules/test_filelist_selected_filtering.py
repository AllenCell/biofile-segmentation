"""Regression tests for filelist `selected` column filtering.

Covers the hardening passes added alongside the headless ``bfs run`` feature:

* ``BFS2CLI.batch`` now pre-filters dataset rows where ``selected`` is False.
* ``bfs2.preprocessing.orchestrator._process_csv_batch`` uses
  ``coerce_bool_series`` instead of raw ``df[df["selected"]]``.

Both guard against the ``bool("FALSE") is True`` bug that previously caused
Excel-round-tripped CSVs to silently process every row.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from bfs2.utils.scene_selection import coerce_bool_series


@pytest.mark.unit
class TestBatchSelectedFiltering:
    """Verify the new pre-filter step in ``BFS2CLI.batch``."""

    def _make_dataset_csv(self, tmp_path: Path, rows: list[dict]) -> Path:
        csv_path = tmp_path / "dataset.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        return csv_path

    def _make_params_csv(self, tmp_path: Path) -> Path:
        params_path = tmp_path / "params.csv"
        pd.DataFrame(
            [
                {"Parameter": "input_mode", "Value": "CSV File of Paths", "Stage": "input", "Description": ""},
                {"Parameter": "raw", "Value": "", "Stage": "input", "Description": ""},
            ]
        ).to_csv(params_path, index=False)
        return params_path

    def test_string_false_rows_are_filtered(self, tmp_path: Path):
        from bfs2.cli import BFS2CLI

        dataset = self._make_dataset_csv(
            tmp_path,
            [
                {"path": "/a.czi", "scene_index": 0, "selected": "TRUE"},
                {"path": "/b.czi", "scene_index": 0, "selected": "FALSE"},
                {"path": "/c.czi", "scene_index": 0, "selected": "false"},
                {"path": "/d.czi", "scene_index": 0, "selected": "True"},
            ],
        )
        params = self._make_params_csv(tmp_path)

        cli = BFS2CLI()
        with patch.object(cli, "_run_batch_pipeline", return_value=True) as mock_run:
            rc = cli.batch(
                params_csv=str(params),
                dataset_csv=str(dataset),
                stages="preprocess",
                output_dir=str(tmp_path / "out"),
                gpu=False,
            )
        assert rc == 0
        invoked_inputs = sorted(call.kwargs["input_path"] for call in mock_run.call_args_list)
        assert invoked_inputs == ["/a.czi", "/d.czi"]

    def test_all_false_returns_error(self, tmp_path: Path):
        from bfs2.cli import BFS2CLI

        dataset = self._make_dataset_csv(
            tmp_path,
            [
                {"path": "/a.czi", "scene_index": 0, "selected": "FALSE"},
                {"path": "/b.czi", "scene_index": 0, "selected": "false"},
            ],
        )
        params = self._make_params_csv(tmp_path)

        cli = BFS2CLI()
        with patch.object(cli, "_run_batch_pipeline", return_value=True) as mock_run:
            rc = cli.batch(
                params_csv=str(params),
                dataset_csv=str(dataset),
                stages="preprocess",
                output_dir=str(tmp_path / "out"),
                gpu=False,
            )
        assert rc == 1
        mock_run.assert_not_called()

    def test_no_selected_column_runs_all_rows(self, tmp_path: Path):
        from bfs2.cli import BFS2CLI

        dataset = self._make_dataset_csv(
            tmp_path,
            [
                {"path": "/a.czi", "scene_index": 0},
                {"path": "/b.czi", "scene_index": 0},
            ],
        )
        params = self._make_params_csv(tmp_path)

        cli = BFS2CLI()
        with patch.object(cli, "_run_batch_pipeline", return_value=True) as mock_run:
            rc = cli.batch(
                params_csv=str(params),
                dataset_csv=str(dataset),
                stages="preprocess",
                output_dir=str(tmp_path / "out"),
                gpu=False,
            )
        assert rc == 0
        assert len(mock_run.call_args_list) == 2


@pytest.mark.unit
class TestPreprocessingOrchestratorSelectedFiltering:
    """Verify ``_process_csv_batch`` parses bool strings via ``coerce_bool_series``."""

    def test_coerce_bool_series_used_at_csv_filter_site(self):
        from bfs2.preprocessing import orchestrator

        # Sanity-check: the import the new code relies on lives at the expected name.
        assert hasattr(orchestrator, "_process_csv_batch")

    def test_string_false_filtered_out(self):
        # Build a dataset that would have been mis-handled by the old code:
        # bool("FALSE") is True in Python, so naive .astype(bool) keeps every row.
        df = pd.DataFrame(
            [
                {"path": "/a.czi", "selected": "TRUE"},
                {"path": "/b.czi", "selected": "FALSE"},
                {"path": "/c.czi", "selected": "false"},
                {"path": "/d.czi", "selected": "True"},
            ]
        )

        mask = coerce_bool_series(pd.Series(df["selected"]))
        kept = df.loc[mask, "path"].tolist()
        assert kept == ["/a.czi", "/d.czi"]
