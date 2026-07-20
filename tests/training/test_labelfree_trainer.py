"""Unit tests for label-free (brightfield -> fluorescence) fine-tuning staging."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

from bfs2.training.labelfree_eval import regression_metrics, write_regression_metrics_csv
from bfs2.training.labelfree_trainer import (
    LFSourcePair,
    _build_loss,
    _build_scheduler,
    _chunk_coords,
    _random_patch,
    _should_early_stop,
    _snapshot_name,
    _split_pairs,
    collect_lf_pairs,
    prepare_lf_staging,
    zscore,
)
from bfs2.types import LabelFreeTrainingRequest


def _write_volume(path, shape=(6, 8, 8), value=1):
    tifffile.imwrite(str(path), np.full(shape, value, dtype=np.uint16))


@pytest.mark.unit
def test_request_requires_base_ckpt(tmp_path):
    """base_ckpt is required and validated at request construction time."""
    with pytest.raises(ValueError, match="base_ckpt is required"):
        LabelFreeTrainingRequest(dataset_dirs=[tmp_path], output_dir=tmp_path / "proj")


@pytest.mark.unit
def test_collect_lf_pairs_matches_input_to_target(tmp_path):
    """Input/target volumes are paired by stem + suffix."""
    _write_volume(tmp_path / "fov1_input.tif")
    _write_volume(tmp_path / "fov1_target.tif")

    pairs = collect_lf_pairs([tmp_path], input_suffix="_input.tif", target_suffix="_target.tif")

    assert len(pairs) == 1
    assert pairs[0].stem == "fov1"
    assert pairs[0].input_path == tmp_path / "fov1_input.tif"
    assert pairs[0].target_path == tmp_path / "fov1_target.tif"


@pytest.mark.unit
def test_collect_lf_pairs_skips_target_without_input(tmp_path):
    """A target lacking its input partner is skipped."""
    _write_volume(tmp_path / "orphan_target.tif")

    pairs = collect_lf_pairs([tmp_path], input_suffix="_input.tif", target_suffix="_target.tif")

    assert pairs == []


@pytest.mark.unit
def test_collect_lf_pairs_empty_dirs_raises():
    """Empty dataset_dirs is a usage error."""
    with pytest.raises(ValueError, match="dataset_dirs is empty"):
        collect_lf_pairs([], input_suffix="_input.tif", target_suffix="_target.tif")


@pytest.mark.unit
def test_split_pairs_holds_out_at_least_one_train():
    """Volume-level split keeps >=1 train volume and is deterministic for a seed."""
    pairs = [LFSourcePair(stem=str(i), input_path=None, target_path=None) for i in range(10)]
    train, test = _split_pairs(pairs, test_split=0.2, seed=0)
    assert len(train) == 8
    assert len(test) == 2
    # Disjoint partition.
    assert {p.stem for p in train}.isdisjoint({p.stem for p in test})
    # Single volume is never fully held out.
    train1, test1 = _split_pairs(pairs[:1], test_split=0.5, seed=0)
    assert len(train1) == 1 and test1 == []


@pytest.mark.unit
def test_zscore_normalizes_to_zero_mean_unit_std():
    """zscore matches the inference NormalizeIntensityd (global mean/std)."""
    vol = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    z = zscore(vol)
    assert abs(float(z.mean())) < 1e-5
    assert abs(float(z.std()) - 1.0) < 1e-4


@pytest.mark.unit
def test_zscore_constant_volume_is_zero():
    """A zero-variance volume normalizes to zeros (no divide-by-zero)."""
    z = zscore(np.full((2, 3, 3), 7.0, dtype=np.float32))
    assert np.all(z == 0.0)


@pytest.mark.unit
def test_random_patch_pads_when_volume_smaller_than_roi():
    """A volume smaller than roi is centered into a zero-padded patch of roi size."""
    vol_in = np.ones((4, 5, 5), dtype=np.float32)
    vol_tgt = vol_in * 2
    rng = np.random.default_rng(0)
    pin, ptgt = _random_patch(vol_in, vol_tgt, (8, 8, 8), rng)
    assert pin.shape == (8, 8, 8)
    assert ptgt.shape == (8, 8, 8)
    # Center region carries the data; corners are padding.
    assert pin.sum() == vol_in.sum()
    assert ptgt.sum() == vol_tgt.sum()


@pytest.mark.unit
def test_random_patch_crops_within_bounds():
    """A larger volume yields an roi-sized crop drawn from valid coordinates."""
    vol = np.arange(10 * 16 * 16, dtype=np.float32).reshape(10, 16, 16)
    rng = np.random.default_rng(1)
    pin, ptgt = _random_patch(vol, vol, (4, 8, 8), rng)
    assert pin.shape == (4, 8, 8)
    assert np.array_equal(pin, ptgt)


@pytest.mark.unit
def test_regression_metrics_identity_is_perfect():
    """Predicting the target exactly gives mse=0, pearson=1, infinite PSNR."""
    target = np.random.default_rng(0).normal(size=(3, 8, 8)).astype(np.float32)
    m = regression_metrics(target, target)
    assert m["mse"] == pytest.approx(0.0, abs=1e-9)
    assert m["pearson"] == pytest.approx(1.0, abs=1e-6)
    assert np.isinf(m["psnr"])


@pytest.mark.unit
def test_regression_metrics_orders_by_error():
    """A worse prediction has higher MSE than a better one."""
    target = np.zeros((4, 4, 4), dtype=np.float32)
    near = regression_metrics(np.full_like(target, 0.1), target)
    far = regression_metrics(np.full_like(target, 1.0), target)
    assert far["mse"] > near["mse"]


@pytest.mark.unit
def test_write_regression_metrics_csv_emits_tidy_rows(tmp_path):
    """Regression metrics are written as mode,metric,value rows (not AP-per-IoU)."""
    out = write_regression_metrics_csv({"volume": {"psnr": 22.5, "pearson": 0.9, "mse": 0.01}}, tmp_path / "eval.csv")
    text = out.read_text()
    assert "mode,metric,value" in text
    assert "volume,psnr,22.5" in text
    assert "volume,pearson,0.9" in text


@pytest.mark.unit
def test_prepare_lf_staging_writes_training_set_csv(tmp_path):
    """Staging collects pairs, splits them, and records a training_set.csv."""
    data = tmp_path / "data"
    data.mkdir()
    for i in range(4):
        _write_volume(data / f"fov{i}_input.tif")
        _write_volume(data / f"fov{i}_target.tif")

    request = LabelFreeTrainingRequest(
        dataset_dirs=[data],
        base_ckpt=tmp_path / "acm_v2.ckpt",
        output_dir=tmp_path / "proj",
        test_split=0.25,
        seed=0,
    )
    out_root = tmp_path / "out"
    staging = prepare_lf_staging(request, out_root)

    assert staging.n_source_volumes == 4
    assert len(staging.train_pairs) == 3
    assert len(staging.test_pairs) == 1
    assert staging.training_set_csv.exists()
    assert "fov" in staging.training_set_csv.read_text()


@pytest.mark.unit
def test_chunk_coords_splits_into_consecutive_batches():
    """Coords are chunked into consecutive batches, last possibly short."""
    coords = [(i,) for i in range(7)]
    chunks = _chunk_coords(coords, 3)
    assert chunks == [[(0,), (1,), (2,)], [(3,), (4,), (5,)], [(6,)]]


@pytest.mark.unit
def test_chunk_coords_floors_batch_size_at_one():
    """A non-positive batch size is floored to 1 (one coord per chunk)."""
    chunks = _chunk_coords([(0,), (1,)], 0)
    assert chunks == [[(0,)], [(1,)]]


@pytest.mark.unit
def test_chunk_coords_empty_is_empty():
    """No coords yields no chunks."""
    assert _chunk_coords([], 4) == []


def _loss_request(loss: str, **kw):
    return LabelFreeTrainingRequest(
        dataset_dirs=["/tmp/lf"], base_ckpt="/tmp/acm_v2.ckpt", output_dir="/tmp/proj", loss=loss, **kw
    )


@pytest.mark.unit
def test_build_loss_selects_module_by_name():
    """l1 -> L1Loss, mse -> MSELoss (l1_msssim falls back to L1 without monai)."""
    torch = pytest.importorskip("torch")
    from torch import nn

    assert isinstance(_build_loss(_loss_request("l1")), nn.L1Loss)
    assert isinstance(_build_loss(_loss_request("mse")), nn.MSELoss)
    msssim = _build_loss(_loss_request("l1_msssim"))
    # Either the composite module (monai present) or the L1 fallback (monai absent).
    # Identical input/target -> ~zero loss (L1=0, SSIM=1 so 1-SSIM=0). Input must be
    # >= the SSIM kernel (11) when monai is installed.
    x = torch.ones(1, 1, 16, 16, 16)
    out = msssim(x, x)
    assert float(out) == pytest.approx(0.0, abs=1e-4)


@pytest.mark.unit
def test_build_loss_msssim_weight_respected_on_zscored_data():
    """l1_msssim is finite/positive on signed (z-scored) data and scales with msssim_weight.

    Guards the data_range calibration fix: the SSIM term is computed after min-max
    normalizing the target to [0, 1] (same affine to pred), so signed inputs don't
    degenerate. With monai absent the build falls back to plain L1 (weight-independent),
    so only assert the weight effect when the composite module is actually constructed.
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("monai")
    gen = torch.Generator().manual_seed(0)
    target = torch.randn(1, 1, 16, 16, 16, generator=gen)  # z-scored-like: signed, std~1
    pred = target + 0.3 * torch.randn(1, 1, 16, 16, 16, generator=gen)

    low = _build_loss(_loss_request("l1_msssim", msssim_weight=0.1))(pred, target)
    high = _build_loss(_loss_request("l1_msssim", msssim_weight=1.0))(pred, target)
    assert torch.isfinite(low) and torch.isfinite(high)
    assert float(low) > 0.0
    assert float(high) > float(low)  # heavier SSIM weight -> larger loss for imperfect pred


@pytest.mark.unit
def test_l1_msssim_weight_warmup_ramps():
    """set_warmup_steps ramps the effective SSIM weight 0 -> target over the warmup window."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("monai")
    from bfs2.training.labelfree_trainer import _make_l1_msssim_loss

    loss = _make_l1_msssim_loss(0.4)
    assert loss.current_weight() == pytest.approx(0.4)  # no warmup -> constant
    loss.set_warmup_steps(4)
    loss.train()
    gen = torch.Generator().manual_seed(0)
    t = torch.randn(1, 1, 16, 16, 16, generator=gen)
    p = t + 0.2 * torch.randn(1, 1, 16, 16, 16, generator=gen)
    weights = [loss.current_weight()]  # step 0 -> 0.0
    for _ in range(4):
        loss(p, t)  # each training forward advances the warmup counter
        weights.append(loss.current_weight())
    assert weights[0] == pytest.approx(0.0)
    assert weights == sorted(weights)  # monotonically increasing
    assert weights[-1] == pytest.approx(0.4)  # reaches target after warmup_steps


@pytest.mark.unit
def test_build_loss_l1_grad_adds_gradient_term():
    """l1_grad = L1 + grad_weight*grad-diff: finite, > plain L1 for an edge-mismatched pred."""
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(0)
    target = torch.randn(1, 1, 8, 16, 16, generator=gen)
    pred = target + 0.3 * torch.randn(1, 1, 8, 16, 16, generator=gen)

    l1 = _build_loss(_loss_request("l1"))(pred, target)
    grad = _build_loss(_loss_request("l1_grad", grad_weight=0.5, grad_z_weight=0.5))(pred, target)
    assert torch.isfinite(grad)
    assert float(grad) > float(l1)  # gradient-difference term adds a positive penalty
    # perfect prediction -> zero loss (both L1 and gradient terms vanish)
    assert float(_build_loss(_loss_request("l1_grad"))(target, target)) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.unit
def test_clip_grad_norm_clips_and_noops():
    """_clip_grad_norm caps the global grad-norm when >0 and is a no-op (returns None) at 0."""
    torch = pytest.importorskip("torch")
    from bfs2.training.labelfree_trainer import _clip_grad_norm

    p = torch.nn.Parameter(torch.zeros(4))
    p.grad = torch.tensor([3.0, 4.0, 0.0, 0.0])  # norm = 5.0
    total = _clip_grad_norm([p], 1.0)
    assert total == pytest.approx(5.0)  # reports pre-clip norm
    assert float(p.grad.norm()) == pytest.approx(1.0, abs=1e-5)  # clipped to max_norm

    p2 = torch.nn.Parameter(torch.zeros(2))
    p2.grad = torch.tensor([6.0, 8.0])  # norm = 10.0
    assert _clip_grad_norm([p2], 0.0) is None  # disabled
    assert float(p2.grad.norm()) == pytest.approx(10.0)  # untouched


@pytest.mark.unit
def test_build_loss_l1_boundary_weighted():
    """l1_boundary = sum(w*|pred-target|)/sum(w): 0 when equal, weights the rim voxels."""
    torch = pytest.importorskip("torch")
    loss = _build_loss(_loss_request("l1_boundary"))
    t = torch.zeros(1, 1, 4, 4, 4)
    w = torch.ones(1, 1, 4, 4, 4)
    assert float(loss(t.clone(), t, w)) == pytest.approx(0.0)
    pred = t.clone()
    pred[0, 0, 0, 0, 0] = 2.0  # one voxel off by 2
    w[0, 0, 0, 0, 0] = 10.0  # heavily weighted
    # num = 10*2 = 20 ; den = 63*1 + 10 = 73
    assert float(loss(pred, t, w)) == pytest.approx(20.0 / 73.0)


@pytest.mark.unit
def test_build_loss_unknown_name_raises():
    """An unrecognized loss name must raise, not silently fall back to L1."""
    pytest.importorskip("torch")  # _build_loss imports torch; skip on the torch-less CI env
    with pytest.raises(ValueError, match="Unknown loss"):
        _build_loss(_loss_request("bogus_loss"))


def _sched_request(schedule: str, **kw):
    return LabelFreeTrainingRequest(
        dataset_dirs=["/tmp/lf"],
        base_ckpt="/tmp/acm_v2.ckpt",
        output_dir="/tmp/proj",
        lr_schedule=schedule,
        **kw,
    )


@pytest.mark.unit
def test_build_scheduler_constant_is_none():
    """constant schedule -> no scheduler, not per-step."""
    pytest.importorskip("torch")
    import torch

    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)
    sched, per_step = _build_scheduler(opt, _sched_request("constant"), steps_per_epoch=10, n_epochs=5)
    assert sched is None and per_step is False


@pytest.mark.unit
def test_build_scheduler_cosine_steps_per_optimizer_step():
    """cosine schedule steps per optimizer step and warms up from below peak."""
    pytest.importorskip("torch")
    import torch

    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=2e-4)
    req = _sched_request("cosine", lr_peak=2e-4, warmup_frac=0.1, min_lr_ratio=0.01)
    sched, per_step = _build_scheduler(opt, req, steps_per_epoch=10, n_epochs=5)
    assert per_step is True and sched is not None
    # Warmup starts the LR below the configured peak.
    assert opt.param_groups[0]["lr"] < 2e-4


@pytest.mark.unit
def test_build_scheduler_exponential_and_plateau_step_per_epoch():
    """exponential and plateau schedules are per-epoch (not per optimizer step)."""
    pytest.importorskip("torch")
    import torch

    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)
    _, exp_per_step = _build_scheduler(opt, _sched_request("exponential"), steps_per_epoch=4, n_epochs=3)
    _, plat_per_step = _build_scheduler(opt, _sched_request("plateau"), steps_per_epoch=4, n_epochs=3)
    assert exp_per_step is False and plat_per_step is False


@pytest.mark.unit
def test_prepare_lf_staging_no_pairs_raises(tmp_path):
    """Staging with no matching pairs gives an actionable error."""
    empty = tmp_path / "empty"
    empty.mkdir()
    request = LabelFreeTrainingRequest(
        dataset_dirs=[empty],
        base_ckpt=tmp_path / "acm_v2.ckpt",
        output_dir=tmp_path / "proj",
    )
    with pytest.raises(ValueError, match="No \\(input, target\\) pairs"):
        prepare_lf_staging(request, tmp_path / "out")


@pytest.mark.unit
def test_should_early_stop_disabled_when_patience_zero():
    """patience<=0 disables early stopping regardless of the loss history."""
    assert _should_early_stop([0.5, 0.6, 0.7, 0.8], patience=0, min_delta=0.0) is False


@pytest.mark.unit
def test_should_early_stop_false_while_improving():
    """A steadily improving test loss never triggers early stop."""
    losses = [1.0, 0.9, 0.8, 0.7, 0.6]
    assert _should_early_stop(losses, patience=2, min_delta=0.0) is False


@pytest.mark.unit
def test_should_early_stop_true_on_plateau():
    """No improvement beyond min_delta for `patience` epochs triggers early stop."""
    # Best-before-window = 0.50; the trailing 2 epochs (0.51, 0.52) don't beat it.
    losses = [0.8, 0.6, 0.5, 0.51, 0.52]
    assert _should_early_stop(losses, patience=2, min_delta=0.0) is True


@pytest.mark.unit
def test_should_early_stop_respects_min_delta():
    """A tiny improvement smaller than min_delta still counts as a plateau."""
    # 0.49 beats prior best 0.50 by only 0.01 < min_delta=0.05 -> plateaued.
    losses = [0.8, 0.6, 0.5, 0.495, 0.49]
    assert _should_early_stop(losses, patience=2, min_delta=0.05) is True
    # With a looser delta the same dip is a real improvement -> keep training.
    assert _should_early_stop(losses, patience=2, min_delta=0.001) is False


@pytest.mark.unit
def test_should_early_stop_needs_more_epochs_than_patience():
    """With <= patience epochs there's no prior baseline; never stops yet."""
    assert _should_early_stop([0.5, 0.6], patience=2, min_delta=0.0) is False


@pytest.mark.unit
def test_snapshot_name_is_zero_padded_and_non_overwriting():
    """Snapshot names embed a 3-digit epoch + the passed timestamp (no clock inside)."""
    assert _snapshot_name(7, "20260626-101530") == "model_epoch007_20260626-101530.ckpt"
    # Distinct epochs/timestamps never collide -> writes never overwrite.
    assert _snapshot_name(7, "a") != _snapshot_name(8, "a")
    assert _snapshot_name(7, "a") != _snapshot_name(7, "b")


@pytest.mark.unit
def test_select_training_devices_cpu_single_multi():
    """Device selection: [] on CPU, single id, deduped multi (primary first)."""
    from bfs2.training.labelfree_trainer import _select_training_devices

    assert _select_training_devices(False, 0, [0, 1]) == []  # CPU wins regardless
    assert _select_training_devices(True, 2, None) == [2]  # single card
    assert _select_training_devices(True, 0, [0, 1]) == [0, 1]  # multi
    assert _select_training_devices(True, 0, [1, 1, 0, 1]) == [1, 0]  # dedup, order preserved


@pytest.mark.unit
def test_primary_output_reduces_tuple_dict_tensor():
    """Backbone forward outputs are reduced to the single prediction tensor (ViT-ready)."""
    from bfs2.training.labelfree_trainer import _primary_output

    assert _primary_output("T") == "T"  # DynUNet: tensor passthrough (stand-in)
    assert _primary_output(("a", "b")) == "a"  # MAE tuple -> first
    assert _primary_output(["x", "y"]) == "x"  # list -> first
    assert _primary_output({"signal": "s", "other": "o"}) == "s"  # dict -> first value
