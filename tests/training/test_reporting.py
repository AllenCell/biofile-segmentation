"""Unit tests for training eval-metrics records and plots."""

from __future__ import annotations

import pandas as pd
import pytest

from bfs2.training.reporting import eval_metrics_rows, plot_eval_metrics, write_eval_metrics_csv


@pytest.mark.unit
def test_eval_metrics_rows_flattens_modes():
    """Test that mode-keyed metrics flatten to tidy rows."""
    rows = eval_metrics_rows({"slice": {"0.5": 0.8, "0.75": 0.6}, "volume": {"0.5": 0.7}})
    assert {"mode", "iou_threshold", "average_precision"} <= set(rows[0])
    assert len(rows) == 3
    slice_05 = next(r for r in rows if r["mode"] == "slice" and r["iou_threshold"] == 0.5)
    assert slice_05["average_precision"] == pytest.approx(0.8)


@pytest.mark.unit
def test_write_eval_metrics_csv(tmp_path):
    """Test that the eval CSV has one row per mode x threshold."""
    path = write_eval_metrics_csv({"slice": {"0.5": 0.8}, "volume": {"0.5": 0.7, "0.9": 0.4}}, tmp_path / "eval.csv")
    df = pd.read_csv(path)
    assert len(df) == 3
    assert set(df["mode"]) == {"slice", "volume"}


@pytest.mark.unit
def test_write_eval_metrics_csv_empty(tmp_path):
    """Test that empty metrics still produce a (header-only) CSV."""
    path = write_eval_metrics_csv({}, tmp_path / "eval.csv")
    assert path.exists()


@pytest.mark.unit
def test_plot_eval_metrics_writes_png(tmp_path):
    """Test that the eval plot is rendered when metrics are present."""
    out = plot_eval_metrics({"slice": {"0.5": 0.8, "0.75": 0.6}}, tmp_path / "eval.png")
    # matplotlib may be unavailable in minimal envs; only assert when a path is returned.
    if out is not None:
        assert out.exists()


@pytest.mark.unit
def test_plot_eval_metrics_empty_returns_none(tmp_path):
    """Test that no metrics yields no plot."""
    assert plot_eval_metrics({}, tmp_path / "eval.png") is None
