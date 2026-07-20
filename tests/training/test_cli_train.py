"""Tests for the `bfs train` CLI command (dry-run, no cellpose/GPU)."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

from bfs2.cli import BFS2CLI


def _make_dataset(d, n=2):
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        tifffile.imwrite(str(d / f"v{i}.tif"), np.random.randint(0, 255, (5, 16, 16), dtype=np.uint16))
        mask = np.zeros((5, 16, 16), dtype=np.uint16)
        mask[1:4, 2:8, 2:8] = 1
        mask[1:4, 10:14, 10:14] = 2
        tifffile.imwrite(str(d / f"v{i}_masks.tif"), mask)


@pytest.mark.unit
def test_cli_train_dry_run_returns_success(tmp_path):
    """Test that `bfs train` (dry run) parses args and returns exit code 0."""
    d1 = tmp_path / "p1"
    d2 = tmp_path / "p2"
    _make_dataset(d1)
    _make_dataset(d2)

    rc = BFS2CLI().train(
        dataset_dirs=f"{d1},{d2}",
        output_dir=str(tmp_path / "out"),
        compartment="nuclei",
        planes="YX",
        dry_run=True,
    )
    assert rc == 0


@pytest.mark.unit
def test_cli_train_requires_dataset_dirs(tmp_path):
    """Test that an empty dataset_dirs exits with an error."""
    with pytest.raises(SystemExit):
        BFS2CLI().train(dataset_dirs="", output_dir=str(tmp_path / "out"))


@pytest.mark.unit
def test_cli_train_parses_class_rules(tmp_path):
    """Test that --skip-class/--boost-class comma strings drive class filtering."""
    import pandas as pd

    project = tmp_path / "proj"
    data = project / "data"
    data.mkdir(parents=True)
    cls_dir = project / "classification"
    cls_dir.mkdir()

    img = np.random.randint(0, 255, (3, 64, 64), dtype=np.uint16)
    mask = np.zeros((3, 64, 64), dtype=np.uint16)
    for zi, count in enumerate((1, 5, 10)):
        for j in range(count):
            r, c = divmod(j, 8)
            mask[zi, r * 8 : r * 8 + 4, c * 8 : c * 8 + 4] = j + 1
    tifffile.imwrite(str(data / "T0000.tif"), img, photometric="minisblack")
    tifffile.imwrite(str(data / "T0000_masks.tif"), mask, photometric="minisblack")
    pd.DataFrame(
        {"object_id": list(range(1, 11)), "timepoint": [0] * 10, "predicted_class": ["apoptosis"] * 10}
    ).to_csv(cls_dir / "predictions.csv", index=False)

    rc = BFS2CLI().train(
        dataset_dirs=str(data),
        output_dir=str(tmp_path / "out"),
        compartment="nuclei",
        planes="YX",
        min_objects_per_slice=1,
        skip_class="apoptosis>3",
        test_split=0.0,
        dry_run=True,
    )
    assert rc == 0


@pytest.mark.unit
def test_cli_train_channel_flag_reaches_request(tmp_path, monkeypatch):
    """Test that --channel N is plumbed into TrainingRequest.channel."""
    captured = {}

    def fake_run_training(request, progress_callback=None):
        captured["req"] = request
        raise RuntimeError("stop")

    monkeypatch.setattr("bfs2.cli.run_training", fake_run_training)

    with pytest.raises(RuntimeError, match="stop"):
        BFS2CLI().train(dataset_dirs=str(tmp_path / "d"), channel=2)

    assert captured["req"].channel == 2


@pytest.mark.unit
def test_cli_train_channel_default_is_none(tmp_path, monkeypatch):
    """Test that the default --channel -1 maps to channel=None (auto/no filter)."""
    captured = {}

    def fake_run_training(request, progress_callback=None):
        captured["req"] = request
        raise RuntimeError("stop")

    monkeypatch.setattr("bfs2.cli.run_training", fake_run_training)

    with pytest.raises(RuntimeError, match="stop"):
        BFS2CLI().train(dataset_dirs=str(tmp_path / "d"))

    assert captured["req"].channel is None


@pytest.mark.unit
def test_cli_train_sweep_channel_flag_reaches_request(tmp_path, monkeypatch):
    """Test that --channel N is plumbed into TrainingRequest.channel for train_sweep."""
    captured = {}

    def fake_run_sweep(request, size_list, output_root, gpu_devices=None):
        captured["req"] = request
        raise RuntimeError("stop")

    monkeypatch.setattr("bfs2.training.sweep.run_sweep", fake_run_sweep)

    with pytest.raises(RuntimeError, match="stop"):
        BFS2CLI().train_sweep(dataset_dirs=str(tmp_path / "d"), channel=3)

    assert captured["req"].channel == 3


@pytest.mark.unit
def test_cli_train_sweep_channel_default_is_none(tmp_path, monkeypatch):
    """Test that the default --channel -1 maps to channel=None for train_sweep."""
    captured = {}

    def fake_run_sweep(request, size_list, output_root, gpu_devices=None):
        captured["req"] = request
        raise RuntimeError("stop")

    monkeypatch.setattr("bfs2.training.sweep.run_sweep", fake_run_sweep)

    with pytest.raises(RuntimeError, match="stop"):
        BFS2CLI().train_sweep(dataset_dirs=str(tmp_path / "d"))

    assert captured["req"].channel is None


@pytest.mark.unit
def test_cli_train_num_workers_and_reuse_reach_request(tmp_path, monkeypatch):
    """--num-workers and --reuse-staged are plumbed into TrainingRequest."""
    captured = {}

    def fake_run_training(request, progress_callback=None):
        captured["req"] = request
        raise RuntimeError("stop")

    monkeypatch.setattr("bfs2.cli.run_training", fake_run_training)

    with pytest.raises(RuntimeError, match="stop"):
        BFS2CLI().train(dataset_dirs=str(tmp_path / "d"), num_workers=6, reuse_staged=True)

    assert captured["req"].num_workers == 6
    assert captured["req"].reuse_staged is True


@pytest.mark.unit
def test_cli_train_base_models_routes_to_comparison(tmp_path, monkeypatch):
    """--base-models routes to run_model_comparison with the parsed list and devices."""
    import pandas as pd

    captured = {}

    def fake_cmp(request, models, output_root, gpu_devices=None):
        captured["request"] = request
        captured["models"] = models
        captured["devices"] = gpu_devices
        return pd.DataFrame([{"base_model": m} for m in models])

    monkeypatch.setattr("bfs2.training.sweep.run_model_comparison", fake_cmp)

    rc = BFS2CLI().train(
        dataset_dirs=str(tmp_path / "d"),
        base_models="cpsam,cpsam_v2",
        eval_gpu_devices="0,1",
    )
    assert rc == 0
    assert captured["models"] == ["cpsam", "cpsam_v2"]
    assert captured["devices"] == [0, 1]
    # The shared request carries the first model as its base.
    assert captured["request"].base_model == "cpsam"


@pytest.mark.unit
def test_cli_train_base_models_all_expands(tmp_path, monkeypatch):
    """--base-models all expands to the built-in model names."""
    import pandas as pd

    monkeypatch.setattr(
        "bfs2.training.trainer.builtin_cellpose_model_names",
        lambda: ["m1", "m2", "m3"],
    )
    captured = {}

    def fake_cmp(request, models, output_root, gpu_devices=None):
        captured["models"] = models
        return pd.DataFrame([{"base_model": m} for m in models])

    monkeypatch.setattr("bfs2.training.sweep.run_model_comparison", fake_cmp)

    rc = BFS2CLI().train(dataset_dirs=str(tmp_path / "d"), base_models="all")
    assert rc == 0
    assert captured["models"] == ["m1", "m2", "m3"]


@pytest.mark.unit
def test_cli_train_empty_base_models_uses_single_path(tmp_path, monkeypatch):
    """Empty --base-models keeps the single-model run_training path."""
    called = {}

    def fake_run_training(request, progress_callback=None):
        called["single"] = True
        raise RuntimeError("stop")

    def boom(*args, **kwargs):
        raise AssertionError("comparison path should not run for single-model train")

    monkeypatch.setattr("bfs2.cli.run_training", fake_run_training)
    monkeypatch.setattr("bfs2.training.sweep.run_model_comparison", boom)

    with pytest.raises(RuntimeError, match="stop"):
        BFS2CLI().train(dataset_dirs=str(tmp_path / "d"))

    assert called["single"]


@pytest.mark.unit
def test_cli_train_sweep_num_workers_reaches_request(tmp_path, monkeypatch):
    """--num-workers is plumbed into TrainingRequest for train_sweep."""
    captured = {}

    def fake_run_sweep(request, size_list, output_root, gpu_devices=None):
        captured["req"] = request
        raise RuntimeError("stop")

    monkeypatch.setattr("bfs2.training.sweep.run_sweep", fake_run_sweep)

    with pytest.raises(RuntimeError, match="stop"):
        BFS2CLI().train_sweep(dataset_dirs=str(tmp_path / "d"), num_workers=5)

    assert captured["req"].num_workers == 5
