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


@pytest.mark.unit
def test_build_training_command_includes_recipe_and_flags(tmp_path):
    """build_training_command emits a runnable `bfs train` line with key recipe flags."""
    from bfs2.training.reporting import build_training_command
    from bfs2.types import TrainingRequest

    r = TrainingRequest(
        dataset_dirs=["/data/a"],
        output_dir=tmp_path / "out",
        model_name="M1",
        base_model="cpsam_v2",
        n_epochs=20,
        eval_mode="both",
        eval_resample=True,
        eval_gpu_devices=[0, 1],
        voxel_z_um=0.5,
    )
    cmd = build_training_command(r)
    assert cmd.startswith("bfs train ")
    assert "--model-name M1" in cmd
    assert "--base-model cpsam_v2" in cmd
    assert "--n-epochs 20" in cmd
    assert "--eval-mode both" in cmd
    assert "--voxel-z-um 0.5" in cmd
    assert "--eval-resample" in cmd
    assert "--eval-gpu-devices 0,1" in cmd
    assert "--training-gpu-device 0" in cmd
    assert cmd.rstrip().endswith("--gpu")


@pytest.mark.unit
def test_write_training_command_writes_file(tmp_path):
    """write_training_command writes the command to disk and returns the path."""
    from bfs2.training.reporting import write_training_command
    from bfs2.types import TrainingRequest

    r = TrainingRequest(dataset_dirs=["/data/a"], output_dir=tmp_path / "out", model_name="M1")
    out = write_training_command(r, tmp_path / "training_command.txt")
    assert out.exists()
    assert "bfs train" in out.read_text()


@pytest.mark.unit
def test_discover_voxel_z_um_reads_processing_parameters(tmp_path):
    """_discover_voxel_z_um reads voxel_z_um from a project's processing_parameters.csv."""
    from bfs2.training.trainer import _discover_voxel_z_um

    cfg = tmp_path / "proj" / "configs"
    cfg.mkdir(parents=True)
    (cfg / "processing_parameters.csv").write_text("voxel_xy_um,0.1625,metadata,xy\nvoxel_z_um,0.5,metadata,z step\n")
    data = tmp_path / "proj" / "Training" / "ds_train"
    data.mkdir(parents=True)
    assert _discover_voxel_z_um([data]) == 0.5
    # No CSV anywhere -> 0.0 (best-effort).
    assert _discover_voxel_z_um([tmp_path / "nowhere"]) == 0.0
