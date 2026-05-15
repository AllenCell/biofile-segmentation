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

    class _CaptureSentinel(RuntimeError):
        """Raised inside the patched crop pre-calc to short-circuit the function."""

    def _make_csv(self, tmp_path: Path, rows: list[dict]) -> Path:
        csv = tmp_path / "filelist.csv"
        pd.DataFrame(rows).to_csv(csv, index=False)
        return csv

    def _params(self) -> dict:
        # crop_enabled=True puts execution onto the _precalculate_crop_coords branch,
        # which we patch to capture the post-filter dataframe.
        return {"crop_enabled": "true"}

    def _call_with_capture(self, csv_path: Path, captured: list, monkeypatch):
        """Drive ``_process_csv_batch`` until just after the selected-filter step.

        Patches ``_precalculate_crop_coords`` to record the filtered df then raise
        ``_CaptureSentinel`` so we can assert without running the rest of the pipeline.
        """
        from bfs2.preprocessing import orchestrator

        def _capture(df, *_args, **_kwargs):
            captured.append(df.reset_index(drop=True))
            raise self._CaptureSentinel("captured")

        monkeypatch.setattr(orchestrator, "_precalculate_crop_coords", _capture)

        with pytest.raises(self._CaptureSentinel):
            orchestrator._process_csv_batch(
                csv_path=csv_path,
                output_dir=csv_path.parent,
                params=self._params(),
                black_reference=False,
                black_reference_mode="auto",
                black_reference_offset=0,
                black_reference_path=None,
                z_attenuation=False,
                z_attenuation_model="",
                denoise=False,
                denoise_model="",
            )

    def test_process_csv_batch_filters_string_booleans_via_coerce_bool_series(self, tmp_path: Path, monkeypatch):
        """Real call into ``_process_csv_batch`` — only TRUE/True rows reach the post-filter step."""
        csv = self._make_csv(
            tmp_path,
            [
                {"path": "/a.czi", "selected": "TRUE"},
                {"path": "/b.czi", "selected": "FALSE"},
                {"path": "/c.czi", "selected": "false"},
                {"path": "/d.czi", "selected": "True"},
            ],
        )
        captured: list[pd.DataFrame] = []
        self._call_with_capture(csv, captured, monkeypatch)

        assert len(captured) == 1, "patched crop pre-calc should fire exactly once"
        kept = captured[0]["path"].tolist()
        assert kept == ["/a.czi", "/d.czi"], f"got {kept}"

    def test_process_csv_batch_raises_when_all_rows_deselected(self, tmp_path: Path):
        """All ``selected=FALSE`` rows must short-circuit before the crop pre-calc step."""
        from bfs2.preprocessing import orchestrator

        csv = self._make_csv(
            tmp_path,
            [
                {"path": "/a.czi", "selected": "FALSE"},
                {"path": "/b.czi", "selected": "false"},
            ],
        )
        with pytest.raises(ValueError, match="No files selected"):
            orchestrator._process_csv_batch(
                csv_path=csv,
                output_dir=csv.parent,
                params=self._params(),
                black_reference=False,
                black_reference_mode="auto",
                black_reference_offset=0,
                black_reference_path=None,
                z_attenuation=False,
                z_attenuation_model="",
                denoise=False,
                denoise_model="",
            )

    def test_coerce_bool_series_unit_behavior(self):
        """Direct unit check that the helper rejects ``\"FALSE\"`` correctly."""
        df = pd.DataFrame(
            [
                {"path": "/a.czi", "selected": "TRUE"},
                {"path": "/b.czi", "selected": "FALSE"},
                {"path": "/c.czi", "selected": "false"},
                {"path": "/d.czi", "selected": "True"},
            ]
        )
        mask = coerce_bool_series(pd.Series(df["selected"]))
        assert df.loc[mask, "path"].tolist() == ["/a.czi", "/d.czi"]
