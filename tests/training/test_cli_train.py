"""Tests for the `bfs train` CLI command (dry-run, no cellpose/GPU)."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import tifffile

from bfs2.cli import BFS2CLI


@pytest.mark.unit
@pytest.mark.parametrize("func_name", ["train_labelfree", "train_labelfree_select"])
def test_cli_labelfree_plateau_recipe_defaults(func_name):
    """Both label-free CLI entrypoints default to early-stop + snapshots + CNR gate ON."""
    defaults = {name: p.default for name, p in inspect.signature(getattr(BFS2CLI, func_name)).parameters.items()}
    assert defaults["early_stop_patience"] == 12
    assert defaults["early_stop_min_delta"] == 1e-4
    assert defaults["snapshot_every_n_epochs"] == 5
    assert defaults["cnr_gate"] is True
    assert defaults["cnr_gate_min"] == 5.0
    assert defaults["cnr_gate_min_good_fraction"] == 0.3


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


def _make_labelfree_dataset(d, n=2):
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        tifffile.imwrite(str(d / f"fov{i}_input.tif"), np.random.randint(0, 255, (5, 16, 16), dtype=np.uint16))
        tifffile.imwrite(str(d / f"fov{i}_target.tif"), np.random.randint(0, 255, (5, 16, 16), dtype=np.uint16))


@pytest.mark.unit
def test_cli_train_labelfree_dry_run_wires_new_flags(tmp_path):
    """`bfs train_labelfree` (dry run) accepts the tiling/schedule/aug flags and returns 0."""
    data = tmp_path / "data"
    _make_labelfree_dataset(data)

    rc = BFS2CLI().train_labelfree(
        dataset_dirs=str(data),
        init="scratch",
        output_dir=str(tmp_path / "out"),
        patch_sampling="random",
        tile_overlap=0.25,
        augment=False,
        aug_gamma="",
        lr_schedule="constant",
        grad_accum_steps=2,
        loss="l1_msssim",
        seg_eval=False,
        dry_run=True,
    )
    assert rc == 0


@pytest.mark.unit
def test_cli_train_labelfree_dry_run_wires_oversample_flags(tmp_path):
    """`bfs train_labelfree` parses the oversample/early-stop/snapshot flags (rules as a string)."""
    data = tmp_path / "data"
    _make_labelfree_dataset(data)

    rc = BFS2CLI().train_labelfree(
        dataset_dirs=str(data),
        init="scratch",
        output_dir=str(tmp_path / "out"),
        oversample_fraction=0.3,
        interphase_class="g1",
        class_fraction_rules="mitotic>=1:0.3;apoptosis>=1:0.1",
        class_min_confidence=0.5,
        early_stop_patience=5,
        snapshot_every_n_epochs=10,
        seg_eval=False,
        dry_run=True,
    )
    assert rc == 0


@pytest.mark.unit
def test_cli_train_labelfree_rejects_bad_class_fraction_rule(tmp_path):
    """A malformed class_fraction_rules string is rejected at request construction."""
    data = tmp_path / "data"
    _make_labelfree_dataset(data)

    with pytest.raises(ValueError, match="class-fraction rule"):
        BFS2CLI().train_labelfree(
            dataset_dirs=str(data),
            init="scratch",
            output_dir=str(tmp_path / "out"),
            class_fraction_rules="mitotic>=1",  # missing :fraction
            seg_eval=False,
            dry_run=True,
        )


@pytest.mark.unit
def test_cli_train_labelfree_rejects_bad_aug_gamma(tmp_path):
    """A single-value aug_gamma is rejected before constructing the request."""
    data = tmp_path / "data"
    _make_labelfree_dataset(data)

    with pytest.raises(SystemExit):
        BFS2CLI().train_labelfree(
            dataset_dirs=str(data),
            init="scratch",
            output_dir=str(tmp_path / "out"),
            aug_gamma="0.9",
            dry_run=True,
        )


@pytest.mark.unit
def test_cli_train_labelfree_accepts_fire_parsed_tuples(tmp_path):
    """A bare ``--aug-gamma 0.9,1.5`` / ``--roi-size 64,160,160`` reaches the command as a tuple.

    Fire literal-parses comma values before the command sees them; the recipe writer emits
    exactly that bare form in run.sh, so it must not be rejected as ``"(0.9"``.
    """
    data = tmp_path / "data"
    _make_labelfree_dataset(data)

    rc = BFS2CLI().train_labelfree(
        dataset_dirs=str(data),
        init="scratch",
        output_dir=str(tmp_path / "out"),
        aug_gamma=(0.9, 1.5),
        roi_size=(16, 64, 64),
        seg_eval=False,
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
def test_cli_train_planes_accepts_fire_tuple(tmp_path, monkeypatch):
    """Fire turns `--planes YX,YZ,XZ` into a tuple before train sees it."""
    captured = {}

    def fake_run_training(request, progress_callback=None):
        captured["req"] = request
        raise RuntimeError("stop")

    monkeypatch.setattr("bfs2.cli.run_training", fake_run_training)

    with pytest.raises(RuntimeError, match="stop"):
        BFS2CLI().train(dataset_dirs=str(tmp_path / "d"), planes=("YX", "YZ", "xz"))

    assert captured["req"].planes == ("YX", "YZ", "XZ")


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
