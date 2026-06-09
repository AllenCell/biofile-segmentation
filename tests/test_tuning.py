"""Unit tests for the bfs tune grid-search engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import tifffile

from bfs2.tuning.grid import GridSpecError, expand_grid, parse_grid_spec
from bfs2.tuning.metrics import MetricError, score_output
from bfs2.tuning.runner import ComboResult, derive_params_csv, rank_results, run_grid

VALID = {"seg_nuclei_flow_threshold", "seg_nuclei_min_size", "seg_nuclei_cellprob_threshold"}


@pytest.mark.unit
class TestParseGridSpec:
    def test_parse_and_expand(self):
        grid = parse_grid_spec("seg_nuclei_flow_threshold=0,0.4; seg_nuclei_min_size=50,100", valid_params=VALID)
        assert grid == {"seg_nuclei_flow_threshold": ["0", "0.4"], "seg_nuclei_min_size": ["50", "100"]}
        combos = expand_grid(grid)
        assert len(combos) == 4  # 2 x 2 cartesian product
        assert combos[0] == {"seg_nuclei_flow_threshold": "0", "seg_nuclei_min_size": "50"}
        # values stay strings (params CSV is string-valued)
        assert all(isinstance(v, str) for c in combos for v in c.values())

    def test_whitespace_tolerated(self):
        grid = parse_grid_spec("  seg_nuclei_min_size = 50 , 100 ", valid_params=VALID)
        assert grid == {"seg_nuclei_min_size": ["50", "100"]}

    def test_unknown_param_raises(self):
        with pytest.raises(GridSpecError, match="Unknown parameter"):
            parse_grid_spec("not_a_real_param=1,2", valid_params=VALID)

    def test_empty_and_malformed_raise(self):
        with pytest.raises(GridSpecError):
            parse_grid_spec("", valid_params=VALID)
        with pytest.raises(GridSpecError, match="Malformed"):
            parse_grid_spec("seg_nuclei_min_size", valid_params=VALID)
        with pytest.raises(GridSpecError, match="no values"):
            parse_grid_spec("seg_nuclei_min_size=", valid_params=VALID)

    def test_duplicate_param_raises(self):
        with pytest.raises(GridSpecError, match="more than once"):
            parse_grid_spec("seg_nuclei_min_size=1; seg_nuclei_min_size=2", valid_params=VALID)


def _write_mask(output_dir, scene, tp, n_objects):
    d = output_dir / "segmented" / "FixedOffsetCorrected_Denoised_Crop_3d_flows" / scene
    d.mkdir(parents=True, exist_ok=True)
    vol = np.zeros((4, 16, 16), dtype=np.uint16)
    flat = vol.reshape(-1)
    flat[1 : n_objects + 1] = np.arange(1, n_objects + 1, dtype=np.uint16)  # n distinct nonzero labels
    tifffile.imwrite(str(d / f"{scene}_C1_T{tp:04d}_cp_masks.tif"), vol, photometric="minisblack")


@pytest.mark.unit
class TestMetrics:
    def test_segment_counts_labels(self, tmp_path):
        _write_mask(tmp_path, "s_S0", 1, 5)
        _write_mask(tmp_path, "s_S0", 2, 7)
        value, metrics = score_output("segment", tmp_path, "num_objects")
        assert metrics["total_objects"] == 12.0
        assert metrics["num_masks"] == 2.0
        assert value == 6.0  # mean per mask
        assert score_output("segment", tmp_path, "total_objects")[0] == 12.0

    def test_features_counts_rows_cols(self, tmp_path):
        feat = tmp_path / "features"
        feat.mkdir()
        pd.DataFrame({"object_id": [1, 2, 3], "x": [1, 2, 3]}).to_parquet(feat / "x_features.parquet")
        value, metrics = score_output("features", tmp_path, "num_objects")
        assert value == 3.0
        assert metrics["num_features"] == 2.0

    def test_missing_output_raises(self, tmp_path):
        with pytest.raises(MetricError, match="No segmentation masks"):
            score_output("segment", tmp_path)

    def test_unsupported_stage_raises(self, tmp_path):
        with pytest.raises(MetricError, match="not implemented"):
            score_output("track", tmp_path)


@pytest.mark.unit
class TestRunner:
    def test_derive_params_csv_updates_and_appends(self, tmp_path):
        base = tmp_path / "base.csv"
        pd.DataFrame(
            [["seg_nuclei_min_size", "100", "segment", "d"]],
        ).to_csv(base, header=False, index=False)
        out = derive_params_csv(base, {"seg_nuclei_min_size": "50", "new_key": "x"}, tmp_path / "d.csv")
        df = pd.read_csv(out, header=None, names=["Parameter", "Value", "Stage", "Description"], dtype=str)
        vals = dict(zip(df["Parameter"], df["Value"]))
        assert vals["seg_nuclei_min_size"] == "50"  # updated
        assert vals["new_key"] == "x"  # appended

    def test_run_grid_scores_and_ranks(self, tmp_path):
        base = tmp_path / "base.csv"
        pd.DataFrame([["seg_nuclei_min_size", "100", "segment", "d"]]).to_csv(base, header=False, index=False)
        dataset = tmp_path / "ds.csv"
        dataset.write_text("path\n/fake.ome.zarr\n")

        # Mock stage runner: object count = the min_size override (so we can predict ranking).
        def fake_runner(params_csv, dataset_csv, stage, output_dir, gpu):
            from pathlib import Path

            df = pd.read_csv(params_csv, header=None, names=["P", "V", "S", "D"], dtype=str)
            n = int(dict(zip(df["P"], df["V"]))["seg_nuclei_min_size"])
            _write_mask(Path(output_dir), "s_S0", 1, n)
            return True, ""

        combos = expand_grid(parse_grid_spec("seg_nuclei_min_size=3,9,6", valid_params=VALID))
        results = run_grid(
            base_params_csv=base,
            dataset_csv=dataset,
            stage="segment",
            combos=combos,
            metric="num_objects",
            scratch_root=tmp_path / "scratch",
            gpu=False,
            stage_runner=fake_runner,
        )
        assert all(r.ok for r in results)
        ranked = rank_results(results, maximize=True)
        assert [r.metric for r in ranked] == [9.0, 6.0, 3.0]  # best first
        assert ranked[0].overrides == {"seg_nuclei_min_size": "9"}

    def test_run_grid_records_failures_without_aborting(self, tmp_path):
        base = tmp_path / "base.csv"
        pd.DataFrame([["seg_nuclei_min_size", "100", "segment", "d"]]).to_csv(base, header=False, index=False)
        dataset = tmp_path / "ds.csv"
        dataset.write_text("path\n/fake\n")

        def flaky(params_csv, dataset_csv, stage, output_dir, gpu):
            return False, "boom"

        results = run_grid(
            base_params_csv=base,
            dataset_csv=dataset,
            stage="segment",
            combos=[{"seg_nuclei_min_size": "50"}],
            metric="num_objects",
            scratch_root=tmp_path / "s",
            gpu=False,
            stage_runner=flaky,
        )
        assert len(results) == 1 and results[0].ok is False and "boom" in results[0].error

    def test_max_combos_cap(self, tmp_path):
        base = tmp_path / "base.csv"
        pd.DataFrame([["seg_nuclei_min_size", "1", "segment", "d"]]).to_csv(base, header=False, index=False)
        dataset = tmp_path / "ds.csv"
        dataset.write_text("path\n/f\n")
        calls = []

        def counting(params_csv, dataset_csv, stage, output_dir, gpu):
            calls.append(output_dir)
            from pathlib import Path

            _write_mask(Path(output_dir), "s_S0", 1, 1)
            return True, ""

        combos = [{"seg_nuclei_min_size": str(i)} for i in range(5)]
        run_grid(
            base_params_csv=base,
            dataset_csv=dataset,
            stage="segment",
            combos=combos,
            metric="num_objects",
            scratch_root=tmp_path / "s",
            gpu=False,
            max_combos=2,
            stage_runner=counting,
        )
        assert len(calls) == 2  # capped, not all 5


@pytest.mark.unit
class TestRunnerRobustness:
    def test_combo_setup_failure_is_recorded_not_raised(self, tmp_path):
        # A bad base params CSV makes derive_params_csv fail INSIDE the per-combo
        # try, so the sweep records a failure instead of aborting.
        from bfs2.tuning.runner import run_grid

        results = run_grid(
            base_params_csv=tmp_path / "does_not_exist.csv",
            dataset_csv=tmp_path / "ds.csv",
            stage="segment",
            combos=[{"seg_nuclei_min_size": "50"}],
            metric="num_objects",
            scratch_root=tmp_path / "s",
            gpu=False,
            stage_runner=lambda *a: (True, ""),  # never reached; derive fails first
        )
        assert len(results) == 1 and results[0].ok is False
        assert "combo setup/run failed" in results[0].error
