"""Unit tests for learning-curve sweep helpers (no cellpose/GPU)."""

from __future__ import annotations

import pandas as pd
import pytest

from bfs2.training.sweep import (
    assign_devices,
    compute_sweep_sizes,
    plot_learning_curves,
    summarize_sweep,
    write_sweep_results_csv,
)


@pytest.mark.unit
def test_compute_sweep_sizes_fractions_and_counts():
    """Test that fractions and absolute counts both resolve to clamped counts."""
    assert compute_sweep_sizes(100, [0.1, 0.5, 1.0]) == [10, 50, 100]
    assert compute_sweep_sizes(100, [50, 200]) == [50, 100]  # 200 clamped to total


@pytest.mark.unit
def test_compute_sweep_sizes_dedup_and_sort():
    """Test that duplicate/zero sizes are removed and results sorted."""
    assert compute_sweep_sizes(100, [0.5, 50, 0.0, 1.0, 1.0]) == [50, 100]


@pytest.mark.unit
def test_compute_sweep_sizes_empty_total():
    """Test that a zero pool yields no sizes."""
    assert compute_sweep_sizes(0, [0.5]) == []


@pytest.mark.unit
def test_assign_devices_round_robin():
    """Test that runs are assigned round-robin across devices."""
    assert assign_devices(5, [0, 1, 2]) == [0, 1, 2, 0, 1]


@pytest.mark.unit
def test_assign_devices_no_devices():
    """Test that an empty device list falls back to device 0."""
    assert assign_devices(3, []) == [0, 0, 0]


@pytest.mark.unit
def test_summarize_sweep_sorts_by_size():
    """Test that the results frame is sorted ascending by training size."""
    df = summarize_sweep(
        [
            {"n_train_images": 100, "n_train_objects": 900, "ap_slice": 0.9},
            {"n_train_images": 10, "n_train_objects": 90, "ap_slice": 0.6},
        ]
    )
    assert list(df["n_train_images"]) == [10, 100]


@pytest.mark.unit
def test_summarize_sweep_empty():
    """Test that no records yield an empty frame with the key columns."""
    df = summarize_sweep([])
    assert df.empty
    assert "n_train_images" in df.columns


@pytest.mark.unit
def test_write_sweep_results_csv(tmp_path):
    """Test that the sweep results CSV is written."""
    df = summarize_sweep([{"n_train_images": 10, "n_train_objects": 90, "ap_slice": 0.6}])
    path = write_sweep_results_csv(df, tmp_path / "sweep_results.csv")
    assert pd.read_csv(path).iloc[0]["n_train_images"] == 10


@pytest.mark.unit
def test_plot_learning_curves_handles_missing_metric(tmp_path):
    """Test that a missing metric column produces no plots (no crash)."""
    df = summarize_sweep([{"n_train_images": 10, "n_train_objects": 90}])
    assert plot_learning_curves(df, tmp_path, "ap_volume") == []
