"""Unit tests for label-free (brightfield -> fluorescence) fine-tuning staging."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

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
    _random_tile_starts,
    _set_msssim_warmup,
    _should_early_stop,
    _snapshot_name,
    _split_pairs,
    _stack_tile_order,
    collect_lf_pairs,
    cosine_lr_factor,
    epoch_step_counts,
    prepare_lf_staging,
    zscore,
)
from bfs2.types import LabelFreeTrainingRequest

# "/tmp/proj" has no drive on Windows, so BaseRequest rejects it as relative; abspath adds one.
_OUT_DIR = os.path.abspath("/tmp/proj")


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
def test_split_pairs_explicit_holdout_pins_test_set():
    """holdout_stems substring-matches the test set and overrides test_split; growing train is fixed."""
    stems = ["s01_A", "s02_A", "s03_B", "s04_B", "s05_C"]
    pairs = [LFSourcePair(stem=s, input_path=None, target_path=None) for s in stems]

    # Pin s03_B and s05_C as test by exact stem; everything else trains, regardless of test_split.
    train, test = _split_pairs(pairs, test_split=0.99, seed=1, holdout_stems=["s03_B", "s05_C"])
    assert {p.stem for p in test} == {"s03_B", "s05_C"}
    assert {p.stem for p in train} == {"s01_A", "s02_A", "s04_B"}

    # Substring match (a scene prefix) selects every pair containing it.
    _, test_b = _split_pairs(pairs, test_split=0.1, seed=1, holdout_stems=["_B"])
    assert {p.stem for p in test_b} == {"s03_B", "s04_B"}

    # The held-out set is identical when the training pool shrinks (learning-curve invariant).
    train_small, test_small = _split_pairs(pairs[:4], test_split=0.1, seed=1, holdout_stems=["s03_B"])
    assert {p.stem for p in test_small} == {"s03_B"}
    assert "s03_B" not in {p.stem for p in train_small}


@pytest.mark.unit
def test_split_pairs_empty_holdout_falls_back_to_fractional():
    """An empty holdout list uses the seeded fractional split (unchanged behaviour)."""
    pairs = [LFSourcePair(stem=str(i), input_path=None, target_path=None) for i in range(10)]
    a = _split_pairs(pairs, test_split=0.2, seed=0)
    b = _split_pairs(pairs, test_split=0.2, seed=0, holdout_stems=[])
    assert {p.stem for p in a[1]} == {p.stem for p in b[1]}


@pytest.mark.unit
def test_labelfree_request_normalizes_blank_stem_tokens(tmp_path):
    """Blank stem tokens are dropped so a stray comma never substring-matches every pair."""
    from bfs2.types.requests import LabelFreeTrainingRequest

    r = LabelFreeTrainingRequest(
        project_dirs=[tmp_path / "x"],
        output_dir=tmp_path / "out",  # tmp_path is absolute on both POSIX and Windows
        from_scratch=True,
        holdout_stems=["003_A", "", "  ", "004_B"],
        include_stems=["", "005_C"],
    )
    assert r.holdout_stems == ["003_A", "004_B"]
    assert r.include_stems == ["005_C"]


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


def _stage_two_pairs(tmp_path):
    """Two suffix-mode (input, target) pairs (fov0, fov1) plus a base request builder."""
    data = tmp_path / "data"
    data.mkdir()
    for i in range(2):
        _write_volume(data / f"fov{i}_input.tif")
        _write_volume(data / f"fov{i}_target.tif")
    return data


@pytest.mark.unit
def test_prepare_lf_staging_cnr_gate_drops_rejected_and_writes_report(tmp_path, monkeypatch):
    """The CNR gate removes rejected crops from the split and always writes crop_cnr_gate.csv."""
    from bfs2.training.labelfree_cnr_gate import CNRGateResult

    data = _stage_two_pairs(tmp_path)

    def fake_gate(pairs, request):
        kept = [p for p in pairs if not p.stem.endswith("1")]
        rejected = [p for p in pairs if p.stem.endswith("1")]
        return CNRGateResult(kept=kept, rejected=rejected, rows=[], n_unevaluable=0)

    monkeypatch.setattr("bfs2.training.labelfree_cnr_gate.apply_cnr_gate", fake_gate)

    request = LabelFreeTrainingRequest(
        dataset_dirs=[data],
        base_ckpt=tmp_path / "acm_v2.ckpt",
        output_dir=tmp_path / "proj",
        cnr_gate=True,
    )
    out_root = tmp_path / "out"
    staging = prepare_lf_staging(request, out_root)

    assert staging.n_rejected_cnr == 1
    assert staging.crop_cnr_gate_csv == out_root / "crop_cnr_gate.csv"
    assert staging.crop_cnr_gate_csv.exists()
    kept_stems = {p.stem for p in staging.train_pairs + staging.test_pairs}
    assert kept_stems == {"fov0"}


@pytest.mark.unit
def test_prepare_lf_staging_cnr_gate_rejecting_all_raises(tmp_path, monkeypatch):
    """A gate that rejects every crop fails with an actionable error instead of an empty loader."""
    from bfs2.training.labelfree_cnr_gate import CNRGateResult

    data = _stage_two_pairs(tmp_path)

    monkeypatch.setattr(
        "bfs2.training.labelfree_cnr_gate.apply_cnr_gate",
        lambda pairs, request: CNRGateResult(kept=[], rejected=list(pairs), rows=[], n_unevaluable=0),
    )

    request = LabelFreeTrainingRequest(
        dataset_dirs=[data],
        base_ckpt=tmp_path / "acm_v2.ckpt",
        output_dir=tmp_path / "proj",
        cnr_gate=True,
    )
    with pytest.raises(ValueError, match="rejected all"):
        prepare_lf_staging(request, tmp_path / "out")


@pytest.mark.unit
def test_finetune_labelfree_threads_timing_into_report():
    """finetune_labelfree measures wall-clock and passes it into the run report.

    Full training needs torch + GPU, so this asserts the wiring in the source: the epoch loop
    accumulates per-epoch seconds + a total and threads both fields into LFRunReport(...).
    """
    import inspect

    from bfs2.training import labelfree_trainer

    src = inspect.getsource(labelfree_trainer.finetune_labelfree)
    assert "time.monotonic()" in src  # measured inside the fn, not at module import
    assert "per_epoch_s.append(" in src  # accumulates one entry per completed epoch
    assert "total_runtime_s = time.monotonic() - _train_start" in src
    assert "total_runtime_s=float(total_runtime_s)" in src  # threaded into LFRunReport(...)
    assert "per_epoch_s=[float(s) for s in per_epoch_s]" in src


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


@pytest.mark.unit
def test_chunk_coords_drop_last_drops_trailing_partial():
    """drop_last drops a short final batch so every batch is a fixed shape (compile stability)."""
    coords = [(i,) for i in range(7)]
    # default keeps the partial [6]; drop_last removes it -> only full batches of 3 remain
    assert _chunk_coords(coords, 3, drop_last=True) == [[(0,), (1,), (2,)], [(3,), (4,), (5,)]]
    # exact multiple: nothing dropped
    assert _chunk_coords([(i,) for i in range(6)], 3, drop_last=True) == [
        [(0,), (1,), (2,)],
        [(3,), (4,), (5,)],
    ]


@pytest.mark.unit
def test_chunk_coords_drop_last_keeps_the_only_partial_batch():
    """A stack with fewer than batch_size tiles must still train -- never drop the only batch."""
    assert _chunk_coords([(0,), (1,)], 8, drop_last=True) == [[(0,), (1,)]]


# --------------------------------------------------------------------------------------
# Per-stack sampling order helpers (shared by the training loop and the run-report count)
# --------------------------------------------------------------------------------------
def _n_trained(order: list, batch_size: int, drop_partial: bool) -> int:
    """Mirror the trainer's per-stack trained-tile count: sum of chunk lengths after drop_partial."""
    return sum(len(c) for c in _chunk_coords(order, batch_size, drop_last=drop_partial))


@pytest.mark.unit
def test_random_tile_starts_count_is_patches_per_volume():
    """Random sampling draws exactly max(1, patches_per_volume) crops (floored at 1)."""
    rng = np.random.default_rng(0)
    assert len(_random_tile_starts((6, 8, 8), (4, 4, 4), 10, rng)) == 10
    assert len(_random_tile_starts((6, 8, 8), (4, 4, 4), 0, rng)) == 1  # floored at 1


@pytest.mark.unit
def test_stack_tile_order_plain_permutation_without_flags():
    """Without oversample flags the order is a permutation: every tile exactly once."""
    coords = [(i,) for i in range(5)]
    order = _stack_tile_order(coords, None, 0.0, np.random.default_rng(0))
    assert sorted(order) == coords  # same multiset, no duplication


@pytest.mark.unit
def test_stack_tile_order_duplicates_oversample_tiles():
    """With flags the order duplicates oversample tiles, so it is longer than the raw tile grid."""
    coords = [(i,) for i in range(4)]
    flags = [False, False, False, True]  # 3 common + 1 oversample
    order = _stack_tile_order(coords, flags, 0.5, np.random.default_rng(0))
    # target 0.5 over a 3-common base solves over_count = round(0.5*3/0.5) = 3 -> len 3 + 3 = 6.
    assert len(order) == 6
    assert order.count((3,)) == 3  # the oversample tile duplicated to hit the fraction


@pytest.mark.unit
def test_n_trained_tiles_matches_random_sampling():
    """n_trained_tiles for random sampling reflects patches_per_volume, honoring drop_partial."""
    rng = np.random.default_rng(0)
    order = _random_tile_starts((6, 8, 8), (4, 4, 4), 10, rng)
    # eager path (drop_partial False) trains every drawn crop; compiled path drops the trailing partial.
    assert _n_trained(order, batch_size=4, drop_partial=False) == 10
    assert _n_trained(order, batch_size=4, drop_partial=True) == 8  # floor(10/4)*4


@pytest.mark.unit
def test_n_trained_tiles_matches_oversampled_sampling():
    """n_trained_tiles for oversampled tile sampling counts the duplicated order, not the raw grid."""
    coords = [(i,) for i in range(4)]
    flags = [False, False, False, True]
    order = _stack_tile_order(coords, flags, 0.5, np.random.default_rng(0))
    assert len(order) == 6 > len(coords)  # duplicated beyond the 4 raw tiles
    assert _n_trained(order, batch_size=2, drop_partial=True) == 6  # exact multiple of 2, nothing dropped


@pytest.mark.unit
def test_n_trained_tiles_small_stack_keeps_its_only_batch():
    """A <1-batch stack still trains its tiles (the only partial batch is never dropped), so its
    trained count equals its tile count -- it is NOT reported as 0 (that would misreport training)."""
    order = [(i,) for i in range(3)]  # 3 tiles, batch_size 8 -> one partial batch
    assert _n_trained(order, batch_size=8, drop_partial=True) == 3  # kept, matches what the loop trains


@pytest.mark.unit
def test_should_early_stop_ignores_skipped_eval_nans():
    """NaN entries (epochs skipped by eval_every_n_epochs) are dropped; patience counts evals."""
    nan = float("nan")
    # evaluated losses [0.5, 0.4, 0.41, 0.42] with NaN gaps: last 2 evals didn't beat 0.4 -> stop
    assert _should_early_stop([0.5, nan, 0.4, nan, 0.41, nan, 0.42], patience=2, min_delta=0.0) is True
    # still improving across evals -> no stop
    assert _should_early_stop([0.5, nan, 0.4, nan, 0.3, nan, 0.2], patience=2, min_delta=0.0) is False


def _loss_request(loss: str, **kw):
    return LabelFreeTrainingRequest(
        dataset_dirs=["/tmp/lf"], base_ckpt="/tmp/acm_v2.ckpt", output_dir=_OUT_DIR, loss=loss, **kw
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
    pytest.importorskip("torch")
    pytest.importorskip("monai")
    from bfs2.training.labelfree_trainer import _make_l1_msssim_loss

    loss = _make_l1_msssim_loss(0.4)
    assert loss.current_weight() == pytest.approx(0.4)  # no warmup -> constant
    loss.set_warmup_steps(4)
    loss.train()
    weights = [loss.current_weight()]  # step 0 -> 0.0
    for _ in range(4):
        loss.advance_warmup()  # the trainer counts each training batch
        weights.append(loss.current_weight())
    assert weights[0] == pytest.approx(0.0)
    assert weights == sorted(weights)  # monotonically increasing
    assert weights[-1] == pytest.approx(0.4)  # reaches target after warmup_steps


@pytest.mark.unit
def test_l1_msssim_scores_evaluation_at_the_full_weight():
    """The warm-up is a training schedule. In eval mode the loss scores with the full SSIM weight, so a held-out loss
    inside the warm-up compares with one after it."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("monai")
    from bfs2.training.labelfree_trainer import _make_l1_msssim_loss

    gen = torch.Generator().manual_seed(0)
    t = torch.randn(1, 1, 16, 16, 16, generator=gen)
    p = t + 0.2 * torch.randn(1, 1, 16, 16, 16, generator=gen)
    full = float(_make_l1_msssim_loss(0.4)(p, t))  # no warm-up: the full weight

    loss = _make_l1_msssim_loss(0.4)
    loss.set_warmup_steps(4)
    loss.train()
    loss(p, t)
    loss.advance_warmup()  # one training batch: a quarter of the way up
    assert loss.current_weight() == pytest.approx(0.1)

    loss.eval()
    assert loss.current_weight() == pytest.approx(0.4)
    assert [float(loss(p, t)) for _ in range(3)] == [pytest.approx(full)] * 3
    loss.train()
    assert loss.current_weight() == pytest.approx(0.1)  # training resumes where it stood


@pytest.mark.unit
def test_l1_msssim_warmup_counts_a_batch_once_however_many_heads_score_it():
    """Deep supervision calls the loss once per output head. Counted per call, a three-head model would finish the
    ramp in a third of the batches it was set to, and the heads of one batch would be scored with different weights."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("monai")
    from bfs2.training.labelfree_trainer import _deep_supervision_loss, _make_l1_msssim_loss

    gen = torch.Generator().manual_seed(0)
    t = torch.randn(1, 1, 16, 16, 16, generator=gen)
    heads = torch.stack([t + s * torch.randn(1, 1, 16, 16, 16, generator=gen) for s in (0.1, 0.2, 0.3)], dim=1)

    loss = _make_l1_msssim_loss(0.4)
    loss.set_warmup_steps(4)
    loss.train()
    for batch in range(4):
        assert loss.current_weight() == pytest.approx(0.1 * batch)
        _deep_supervision_loss(heads, t, None, loss)  # three calls of the loss
        assert loss.current_weight() == pytest.approx(0.1 * batch)  # the same weight for every head
        loss.advance_warmup()
    assert loss.current_weight() == pytest.approx(0.4)


class _CountingLoss:
    """What ``_set_msssim_warmup`` needs of the SSIM loss, without torch (CI installs neither torch nor MONAI)."""

    warmup_steps = 0

    def set_warmup_steps(self, n: int) -> None:
        self.warmup_steps = int(n)


@pytest.mark.unit
def test_set_msssim_warmup_sets_the_length_in_batches_and_returns_the_loss_it_set():
    plain = _CountingLoss()
    assert _set_msssim_warmup(plain, 2.0, 32) is plain
    assert plain.warmup_steps == 64

    wrapper = SimpleNamespace(base=_CountingLoss())  # a footprint term around the SSIM loss
    assert _set_msssim_warmup(wrapper, 1.5, 32) is wrapper.base
    assert wrapper.base.warmup_steps == 48

    for epochs in (0.0, None, -1.0):  # no warm-up asked for: nothing is set
        untouched = _CountingLoss()
        assert _set_msssim_warmup(untouched, epochs, 32) is None
        assert untouched.warmup_steps == 0
    assert _set_msssim_warmup(_CountingLoss(), 0.5, 1) is None  # a warm-up that rounds to no batch
    assert _set_msssim_warmup(object(), 2.0, 32) is None  # a loss without an SSIM term


@pytest.mark.unit
def test_set_msssim_warmup_reaches_the_ssim_loss_inside_a_footprint_term():
    """With dice_weight > 0 the loss is the footprint wrapper around the SSIM loss. The warm-up has to be set on the
    loss inside it; set on the wrapper alone it is silently not applied."""
    pytest.importorskip("torch")
    pytest.importorskip("monai")

    plain = _build_loss(_loss_request("l1_msssim"))
    assert _set_msssim_warmup(plain, 2.0, 32) is plain
    assert plain.warmup_steps == 64

    wrapped = _build_loss(_loss_request("l1_msssim", dice_weight=0.5))
    assert not hasattr(wrapped, "set_warmup_steps")  # the wrapper itself has no warm-up
    assert _set_msssim_warmup(wrapped, 1.5, 32) is wrapped.base
    assert wrapped.base.warmup_steps == 48
    wrapped.eval()  # evaluation mode reaches the SSIM loss through the wrapper
    assert wrapped.base.training is False and wrapped.base.current_weight() == pytest.approx(wrapped.base.ssim_weight)

    assert _set_msssim_warmup(_build_loss(_loss_request("l1_msssim")), 0.0, 32) is None  # no warm-up asked for
    assert _set_msssim_warmup(_build_loss(_loss_request("l1_msssim")), 0.5, 1) is None  # one that rounds to no batch
    assert _set_msssim_warmup(_build_loss(_loss_request("l1")), 2.0, 32) is None  # a loss without an SSIM term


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


@pytest.mark.unit
def test_build_loss_l1grad_boundary_uniform_equals_l1_grad():
    """With a uniform rim weight, l1grad_boundary reduces exactly to l1_grad."""
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(0)
    target = torch.randn(1, 1, 8, 16, 16, generator=gen)
    pred = target + 0.3 * torch.randn(1, 1, 8, 16, 16, generator=gen)
    w = torch.ones_like(target)

    grad = _build_loss(_loss_request("l1_grad", grad_weight=0.5, grad_z_weight=0.5))(pred, target)
    gradb = _build_loss(_loss_request("l1grad_boundary", grad_weight=0.5, grad_z_weight=0.5))(pred, target, w)
    assert float(gradb) == pytest.approx(float(grad), rel=1e-5)


@pytest.mark.unit
def test_build_loss_l1grad_boundary_weights_rim():
    """A rim-weighted voxel error raises l1grad_boundary above its uniform-weight value."""
    torch = pytest.importorskip("torch")
    loss = _build_loss(_loss_request("l1grad_boundary"))
    t = torch.zeros(1, 1, 4, 8, 8)
    pred = t.clone()
    pred[0, 0, 2, 4, 4] = 2.0  # one interior voxel off
    uniform = float(loss(pred, t, torch.ones_like(t)))
    w = torch.ones_like(t)
    w[0, 0, 2, 4, 4] = 10.0  # up-weight that rim voxel
    assert float(loss(pred, t, w)) > uniform


@pytest.mark.unit
def test_build_loss_dice_weight_wraps_base_with_tversky():
    """dice_weight=0 leaves the base loss untouched; >0 adds a positive footprint penalty."""
    torch = pytest.importorskip("torch")
    from bfs2.training.labelfree_trainer import _make_tversky_footprint

    gen = torch.Generator().manual_seed(0)
    target = torch.randn(1, 1, 8, 16, 16, generator=gen)
    pred = target + 0.5 * torch.randn(1, 1, 8, 16, 16, generator=gen)

    base = float(_build_loss(_loss_request("l1", dice_weight=0.0))(pred, target))
    composite = float(_build_loss(_loss_request("l1", dice_weight=0.5))(pred, target))
    assert composite > base  # additive Tversky footprint penalty (> 0)
    fp = _make_tversky_footprint(0.5)(pred, target)
    assert torch.isfinite(fp) and float(fp) >= 0.0


@pytest.mark.unit
def test_tversky_footprint_rewards_better_overlap():
    """A prediction matching the target footprint scores a lower Tversky penalty than a mismatch."""
    torch = pytest.importorskip("torch")
    from bfs2.training.labelfree_trainer import _make_tversky_footprint

    fp = _make_tversky_footprint(1.0, alpha=0.5, beta=0.5, foreground_pctl=50.0)
    target = torch.zeros(1, 1, 4, 8, 8)
    target[0, 0, :, :4, :] = 10.0  # half the volume is foreground
    good = target.clone()  # exact footprint match
    bad = torch.zeros_like(target)  # predicts all background
    assert float(fp(good, target)) < float(fp(bad, target))


@pytest.mark.unit
def test_tversky_footprint_mask_gate_uses_supplied_foreground():
    """With fg supplied, the target foreground comes from the mask, not the target intensity."""
    torch = pytest.importorskip("torch")
    from bfs2.training.labelfree_trainer import _make_tversky_footprint

    fp = _make_tversky_footprint(1.0, alpha=0.5, beta=0.5, foreground_pctl=50.0)
    # Target intensity says the LEFT half is foreground; the gold mask says the RIGHT half is.
    target = torch.zeros(1, 1, 4, 8, 8)
    target[0, 0, :, :, :4] = 10.0
    fg = torch.zeros(1, 1, 4, 8, 8)
    fg[0, 0, :, :, 4:] = 1.0
    pred_right = torch.zeros(1, 1, 4, 8, 8)
    pred_right[0, 0, :, :, 4:] = 10.0  # matches the MASK, not the intensity
    # Against the mask gate, the right-matching prediction beats the intensity-matching target.
    assert float(fp(pred_right, target, fg)) < float(fp(target, target, fg))


@pytest.mark.unit
def test_composite_loss_routes_weight_and_fg():
    """_make_composite_loss sends weight to the base and fg to the footprint."""
    torch = pytest.importorskip("torch")

    from bfs2.training.labelfree_trainer import _make_composite_loss, _make_l1_boundary_loss, _make_tversky_footprint

    base = _make_l1_boundary_loss()  # needs a weight arg
    fp = _make_tversky_footprint(0.5, foreground_pctl=50.0)
    composite = _make_composite_loss(base, fp)
    # Non-degenerate case where the intensity gate and mask gate disagree: target intensity marks
    # the LEFT half as foreground, the gold mask marks the RIGHT half.
    target = torch.zeros(1, 1, 4, 8, 8)
    target[0, 0, :, :, :4] = 10.0
    fg = torch.zeros(1, 1, 4, 8, 8)
    fg[0, 0, :, :, 4:] = 1.0
    pred = torch.zeros(1, 1, 4, 8, 8)
    pred[0, 0, :, :, 4:] = 10.0
    w = torch.ones(1, 1, 4, 8, 8)

    out = composite(pred, target, w, fg)
    assert torch.isfinite(out)
    # The base boundary L1 is identical for both calls (it ignores fg), so any difference is the
    # footprint switching from the mask gate (fg) to the intensity gate (no fg).
    assert float(composite(pred, target, w, fg)) != float(composite(pred, target, w))


@pytest.mark.unit
def test_deep_supervision_weights_normalized_and_decreasing():
    """Weights sum to 1, main head largest, geometric 0.5 decay (4/7, 2/7, 1/7)."""
    from bfs2.training.labelfree_trainer import _deep_supervision_weights

    w = _deep_supervision_weights(3)
    assert sum(w) == pytest.approx(1.0)
    assert w == sorted(w, reverse=True)
    assert w[0] == pytest.approx(4 / 7)
    assert w[1] == pytest.approx(2 / 7)
    assert w[2] == pytest.approx(1 / 7)


@pytest.mark.unit
def test_deep_supervision_weights_invalid_raises():
    """A non-positive head count is rejected."""
    from bfs2.training.labelfree_trainer import _deep_supervision_weights

    with pytest.raises(ValueError, match=">= 1"):
        _deep_supervision_weights(0)


@pytest.mark.unit
def test_deep_supervision_loss_single_head_equals_base_and_weights_multi():
    """A 1-head stack equals the base loss; a 2-head stack is the 2/3,1/3 weighted sum."""
    torch = pytest.importorskip("torch")
    from torch import nn

    from bfs2.training.labelfree_trainer import _deep_supervision_loss

    loss_fn = nn.L1Loss()
    y = torch.zeros(2, 1, 4, 4, 4)
    p0 = torch.full((2, 1, 4, 4, 4), 1.0)
    single = _deep_supervision_loss(torch.stack([p0], dim=1), y, None, loss_fn)
    assert float(single) == pytest.approx(float(loss_fn(p0, y)))
    p1 = torch.full((2, 1, 4, 4, 4), 4.0)
    two = _deep_supervision_loss(torch.stack([p0, p1], dim=1), y, None, loss_fn)
    assert float(two) == pytest.approx((2 / 3) * 1.0 + (1 / 3) * 4.0)


@pytest.mark.unit
def test_deep_supervision_loss_passes_weight_to_boundary_loss():
    """A per-voxel weight flows to a boundary loss_fn at every deep-supervision scale."""
    torch = pytest.importorskip("torch")

    from bfs2.training.labelfree_trainer import _deep_supervision_loss, _make_l1_boundary_loss

    loss_fn = _make_l1_boundary_loss()
    y = torch.zeros(1, 1, 4, 4, 4)
    p = torch.ones(1, 1, 4, 4, 4)
    w = torch.ones(1, 1, 4, 4, 4)
    out = _deep_supervision_loss(torch.stack([p, p], dim=1), y, w, loss_fn)
    assert float(out) == pytest.approx(1.0)  # |1-0| weighted uniformly = 1 at both scales


@pytest.mark.unit
def test_loss_needs_weight_only_boundary_losses():
    """Only the boundary-weighted losses request a per-voxel weight tile."""
    from bfs2.training.labelfree_trainer import _loss_needs_weight

    assert _loss_needs_weight("l1_boundary")
    assert _loss_needs_weight("l1grad_boundary")
    for name in ("l1", "mse", "l1_grad", "l1_msssim"):
        assert not _loss_needs_weight(name)


@pytest.mark.unit
def test_missing_gold_stems_lists_unresolved_pairs():
    """missing_gold_stems returns stems whose resolve(pair) is None (the strict-preflight input)."""
    from pathlib import Path

    from bfs2.training.labelfree_trainer import missing_gold_stems

    pairs = [
        LFSourcePair(stem="A", input_path=Path("/i"), target_path=Path("/a")),
        LFSourcePair(stem="B", input_path=Path("/i"), target_path=Path("/b")),
    ]
    assert missing_gold_stems(pairs, lambda p: Path("/g") if p.stem == "A" else None) == ["B"]
    assert missing_gold_stems(pairs, lambda p: Path("/g")) == []  # all resolve -> none missing


@pytest.mark.unit
def test_gold_target_for_pair_redirects_and_falls_back():
    """gold_target_for_pair returns the gold-source target by (dataset_dir, stem), else the own target."""
    from pathlib import Path

    from bfs2.training.labelfree_trainer import gold_target_for_pair

    proj = Path("/proj")
    p = LFSourcePair(stem="S0_T0", input_path=Path("/raw/bf.tif"), target_path=Path("/raw/fl.tif"), dataset_dir=proj)
    lookup = {(proj, "S0_T0"): Path("/denoised/fl.tif")}
    assert gold_target_for_pair(p, lookup) == Path("/denoised/fl.tif")  # redirected to denoised gold
    assert gold_target_for_pair(p, {}) == Path("/raw/fl.tif")  # no override -> own target
    other = LFSourcePair(stem="S9_T0", input_path=Path("/raw/b.tif"), target_path=Path("/raw/t.tif"), dataset_dir=proj)
    assert gold_target_for_pair(other, lookup) == Path("/raw/t.tif")  # no match -> own target


@pytest.mark.unit
def test_zscore_cache_key_unique_stable_and_content_sensitive(tmp_path):
    """Distinct paths -> distinct keys; deterministic per file; changes when the bytes change."""
    from bfs2.training.labelfree_trainer import _zscore_cache_key

    a = tmp_path / "sub_a" / "fov1.tif"
    b = tmp_path / "sub_b" / "fov1.tif"
    a.parent.mkdir()
    b.parent.mkdir()
    a.write_bytes(b"aaaa")
    b.write_bytes(b"aaaa")

    assert _zscore_cache_key(a) != _zscore_cache_key(b)  # same stem, different path
    assert _zscore_cache_key(a) == _zscore_cache_key(a)  # deterministic for one file
    assert _zscore_cache_key(a).startswith("fov1_")

    before = _zscore_cache_key(a)
    a.write_bytes(b"bbbbbbbb")  # replace in place with different size -> stale cache invalidated
    assert _zscore_cache_key(a) != before


@pytest.mark.unit
def test_save_npy_atomic_roundtrips_and_leaves_no_temp(tmp_path):
    """The array reloads exactly and no .tmp.npy is left beside it."""
    from bfs2.training.labelfree_trainer import _save_npy_atomic

    dest = tmp_path / "vol_abc123.npy"
    arr = np.arange(24, dtype=np.float16).reshape(2, 3, 4)
    _save_npy_atomic(dest, arr)

    assert np.array_equal(np.load(dest), arr)
    assert list(tmp_path.glob("*.tmp.npy")) == []


@pytest.mark.unit
def test_save_npy_atomic_never_publishes_a_partial_file(tmp_path):
    """A failed write leaves no destination file -- readers gate on exists(), so a truncated
    publish would be mmapped as real data by a concurrently training model."""
    from bfs2.training import labelfree_trainer as lft

    dest = tmp_path / "vol_def456.npy"

    def _boom(*_a, **_kw):
        raise OSError("disk full mid-write")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(lft.np, "save", _boom)
        with pytest.raises(OSError):
            lft._save_npy_atomic(dest, np.zeros((2, 2), dtype=np.float16))

    assert not dest.exists()  # never a half-written volume under the real key
    assert list(tmp_path.glob("*.tmp.npy")) == []  # and no stray temp


@pytest.mark.unit
def test_save_npy_atomic_concurrent_writers_yield_a_complete_file(tmp_path):
    """Threads racing on one key (the shared cache case) always leave a fully readable array.

    Losing the rename race is not an error -- the winner published identical bytes -- so no
    writer should raise, and readers must never see a truncated volume.
    """
    import threading

    from bfs2.training.labelfree_trainer import _save_npy_atomic

    dest = tmp_path / "vol_race.npy"
    arr = np.arange(4096, dtype=np.float16)
    errors: list[Exception] = []

    def _writer():
        try:
            _save_npy_atomic(dest, arr)
        except OSError as e:
            errors.append(e)

    threads = [threading.Thread(target=_writer) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert np.array_equal(np.load(dest), arr)  # complete, not truncated
    assert list(tmp_path.glob("*.tmp.npy")) == []
    assert not errors  # a benign lost race must not surface as a write failure


def _sched_request(schedule: str, **kw):
    return LabelFreeTrainingRequest(
        dataset_dirs=["/tmp/lf"],
        base_ckpt="/tmp/acm_v2.ckpt",
        output_dir=_OUT_DIR,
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
def test_cosine_lr_factor_warms_up_decays_and_holds_the_floor():
    """Warmup rises to the peak, the cosine reaches the floor at total_steps, and stays there."""
    total, warm, floor = 100, 10, 0.01
    f = [cosine_lr_factor(i, total, warm, floor) for i in range(0, 2 * total + 1)]
    assert f[0] == pytest.approx(floor)
    assert f[warm] == pytest.approx(1.0)
    assert f[(total + warm) // 2] == pytest.approx(0.5 * (1 + floor), abs=0.02)
    assert f[total] == pytest.approx(floor)
    # The bug: CosineAnnealingLR is periodic and climbs back past T_max. An under-estimated
    # step count must cost an early floor, never a re-warm.
    assert all(x == pytest.approx(floor) for x in f[total:])
    assert all(a >= b for a, b in zip(f[warm:total], f[warm + 1 : total + 1], strict=False))


@pytest.mark.unit
def test_cosine_lr_factor_without_warmup_starts_at_peak():
    """warmup_steps=0 -> the first step is the peak and min_lr_ratio=0 still decays to 0."""
    assert cosine_lr_factor(0, 50, 0, 0.0) == pytest.approx(1.0)
    assert cosine_lr_factor(50, 50, 0, 0.0) == pytest.approx(0.0)
    assert cosine_lr_factor(500, 50, 0, 0.0) == pytest.approx(0.0)


@pytest.mark.unit
def test_build_scheduler_cosine_holds_floor_past_estimated_total():
    """Stepping the built scheduler past steps_per_epoch*n_epochs leaves the LR at the floor."""
    pytest.importorskip("torch")
    import torch

    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=2e-4)
    req = _sched_request("cosine", lr_peak=2e-4, warmup_frac=0.1, min_lr_ratio=0.01)
    sched, _ = _build_scheduler(opt, req, steps_per_epoch=10, n_epochs=5)
    lrs = []
    for _ in range(80):  # 60% more steps than estimated, as an oversampled epoch would run
        opt.step()
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    assert max(lrs) == pytest.approx(2e-4)
    assert lrs[49] == pytest.approx(2e-6)
    assert all(lr == pytest.approx(2e-6) for lr in lrs[49:])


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


@pytest.mark.unit
def test_test_loss_loop_resets_centred_crop_lists_before_iterating_holdout():
    """The holdout loss must tile the holdout GRID, never centred crops.

    ``_iter_stack_tiles`` reads the ``_mit_cents``/``_shal_cents`` closure lists, which the
    training loop rebinds per stack -- so at eval time they still hold the LAST TRAINING
    stack's centroids. With ``mitotic_center_pad`` a foreign centroid can miss the held-out
    volume entirely (S9 coordinates inside S11 -> ``crop start ... misses volume``), and even
    when clamped it makes the "best test loss" checkpoint a comparison of foreign crops. Pin
    the reset to sit between the eval gate and the first held-out loss (the held-out copies and
    the raw weights are scored after it, through the same ``_held_out_loss``).
    """
    import inspect

    from bfs2.training import labelfree_trainer

    src = inspect.getsource(labelfree_trainer.finetune_labelfree)
    gate = src.index("if staging.test_pairs and _do_eval:")
    holdout = src.index("_held_out_loss(", gate)
    reset = src.find("_mit_cents, _shal_cents = [], []", gate, holdout)
    assert reset != -1, "test-loss loop iterates the holdout with the training stack's centroid lists"
    # The loss itself tiles the grid of whatever pairs it is given, and nothing else iterates a held-out set.
    helper = src[src.index("def _held_out_loss(") : gate]
    assert "_iter_stack_tiles(stack_in, stack_tgt)" in helper and "_StackPrefetcher(pairs)" in helper
    assert "_StackPrefetcher(staging.test_pairs)" not in src


@pytest.mark.unit
def test_texture_loss_fields_default_off_and_reach_both_cli_signatures(tmp_path):
    """hf/adv terms must be off by default (byte-identical runs) and reachable from BOTH
    ``train_labelfree`` and ``train_labelfree_select`` -- each builds its own request, so a
    flag added to one silently never reaches the other."""
    import inspect

    from bfs2.cli import BFS2CLI
    from bfs2.types.requests import LabelFreeTrainingRequest

    req = LabelFreeTrainingRequest(project_dirs=[tmp_path / "x"], output_dir=tmp_path / "out", from_scratch=True)
    assert (req.hf_weight, req.adv_weight, req.adv_gate, req.mitotic_weight, req.perceptual_weight) == (
        0.0,
        0.0,
        "none",
        1.0,
        0.0,
    )
    for fn in (BFS2CLI.train_labelfree, BFS2CLI.train_labelfree_select):
        params = inspect.signature(fn).parameters
        src = inspect.getsource(fn)
        for name in (
            "hf_weight",
            "hf_sigma",
            "adv_weight",
            "adv_lr",
            "adv_gate",
            "mitotic_weight",
            "perceptual_weight",
            "perceptual_gate",
        ):
            assert name in params, f"{fn.__qualname__} lacks {name}"
            assert f"{name}={name}," in src, f"{fn.__qualname__} does not forward {name} to the request"


@pytest.mark.unit
def test_epoch_step_counts_keeps_micro_batches_and_optimizer_steps_apart():
    """Optimizer steps are ceil(batches / grad_accum); the micro-batch count is untouched."""
    assert epoch_step_counts([300, 250, 250], 1) == (800, 800)
    assert epoch_step_counts([300, 250, 250], 4) == (800, 200)
    assert epoch_step_counts([301, 250, 250], 4) == (801, 201)
    assert epoch_step_counts([], 4) == (1, 1)


@pytest.mark.unit
def test_split_pairs_holdout_matching_nothing_raises():
    """A pinned holdout that pins nothing must refuse, not silently train on every stack."""
    pairs = [LFSourcePair(stem=s, input_path=None, target_path=None) for s in ["fov01_t0", "fov02_t0", "fov03_t0"]]
    with pytest.raises(ValueError, match="matched none of the 3 discovered pair"):
        _split_pairs(pairs, test_split=0.2, seed=0, holdout_stems=["('fov01'", "'fov02')"])


@pytest.mark.unit
def test_split_pairs_holdout_partly_unmatched_warns(caplog):
    """An entry that matches nothing is named in a warning while the matched ones still hold out."""
    pairs = [LFSourcePair(stem=s, input_path=None, target_path=None) for s in ["fov01_t0", "fov02_t0", "fov03_t0"]]
    with caplog.at_level("WARNING"):
        train, test = _split_pairs(pairs, test_split=0.2, seed=0, holdout_stems=["fov01", "fov99"])
    assert [p.stem for p in test] == ["fov01_t0"]
    assert len(train) == 2
    assert "fov99" in caplog.text


# --- weights the trainer creates follow --seed -----------------------------------------------------------------

_TINY_DYNUNET = {
    "_target_": "monai.networks.nets.DynUNet",
    "spatial_dims": 3,
    "in_channels": 1,
    "out_channels": 1,
    "strides": [1, 2, 2, 2],
    "kernel_size": [3, 3, 3, 3],
    "upsample_kernel_size": [2, 2, 2],
    "filters": [4, 8, 8, 8],
    "dropout": 0.0,
    "res_block": True,
}


def _write_tiny_lf_dataset(root, shape):
    """Four small (input, target) stacks and a base checkpoint for a CPU fine-tune of a few seconds."""
    import torch

    from bfs2.training.labelfree_arch import reconstruct_backbone

    data = root / "data"
    data.mkdir()
    rng = np.random.default_rng(7)
    for i in range(4):
        target = rng.random(shape, dtype=np.float32)
        tifffile.imwrite(str(data / f"v{i}_input.tif"), 0.5 * target + 0.5 * rng.random(shape, dtype=np.float32))
        tifffile.imwrite(str(data / f"v{i}_target.tif"), target)
    gen = torch.Generator().manual_seed(11)
    weights = {
        f"backbone.{k}": 0.05 * torch.randn(v.shape, generator=gen) if v.is_floating_point() else v
        for k, v in reconstruct_backbone(dict(_TINY_DYNUNET)).state_dict().items()
    }
    hyper_parameters = {
        "backbone": dict(_TINY_DYNUNET),
        "inference_args": {"roi_size": [8, 32, 32], "overlap": 0.25, "sw_batch_size": 2, "mode": "gaussian"},
        "task_heads": {},
    }
    torch.save({"state_dict": weights, "hyper_parameters": hyper_parameters}, str(root / "base.ckpt"))
    return data, root / "base.ckpt"


def _tiny_finetune(root, name, data, base_ckpt, monkeypatch, *, seed, **options):
    """Fine-tune on the CPU for one epoch; return the weights the backbone was created with and the weights saved."""
    import torch

    from bfs2.training import labelfree_trainer
    from bfs2.training.labelfree_arch import reconstruct_backbone

    created = {}

    def spy(cfg):
        backbone = reconstruct_backbone(cfg)
        created.update({k: v.detach().clone() for k, v in backbone.state_dict().items()})
        return backbone

    monkeypatch.setattr(labelfree_trainer, "reconstruct_backbone", spy)
    settings = {
        "dataset_dirs": [data],
        "base_ckpt": base_ckpt,
        "output_dir": root / name,
        "n_epochs": 1,
        "batch_size": 2,
        "seed": seed,
        "test_split": 0.25,
        "use_gpu": False,
        "use_amp": False,
        "torch_compile": False,
        "channels_last": False,
        "gpu_resident_stacks": False,
        "prefetch": False,
        "cnr_gate": False,
        "seg_eval": False,
        "eval_every_n_epochs": 1,
        "snapshot_every_n_epochs": 0,
        "early_stop_patience": 0,
    }
    request = LabelFreeTrainingRequest(**{**settings, **options})
    staging = prepare_lf_staging(request, Path(request.output_dir))
    outcome = labelfree_trainer.finetune_labelfree(request, staging, Path(request.output_dir))
    (checkpoint,) = Path(outcome.model_path).glob("*.ckpt")
    saved = torch.load(str(checkpoint), map_location="cpu", weights_only=True)["state_dict"]
    return created, saved


def _same_weights(a, b):
    import torch

    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.unit
def test_seeded_new_weights_repeats_for_a_seed_and_puts_the_global_stream_back():
    """A module created inside the block gets its weights from the seed; draws after the block are as without it."""
    torch = pytest.importorskip("torch")
    from bfs2.training.labelfree_trainer import _seeded_new_weights

    def conv(seed):
        with _seeded_new_weights(seed):
            return torch.nn.Conv3d(1, 2, 3).weight.detach().clone()

    assert torch.equal(conv(5), conv(5))
    assert not torch.equal(conv(5), conv(6))

    state = torch.get_rng_state()
    try:
        torch.manual_seed(1)
        expected = torch.rand(4)
        torch.manual_seed(1)
        conv(5)
        assert torch.equal(torch.rand(4), expected)
        torch.manual_seed(1)
        with pytest.raises(RuntimeError, match="stop"), _seeded_new_weights(5):
            raise RuntimeError("stop")
        assert torch.equal(torch.rand(4), expected)
    finally:
        torch.set_rng_state(state)


@pytest.mark.unit
def test_seeded_new_weights_keeps_a_second_thread_out_until_the_first_is_done():
    """Candidates of `bfs train_labelfree_select` train on threads of one process and share the generator."""
    torch = pytest.importorskip("torch")
    import threading

    from bfs2.training.labelfree_trainer import _seeded_new_weights

    with _seeded_new_weights(5):
        expected = torch.nn.Conv3d(1, 2, 3).weight.detach().clone()
    first_inside, second_inside, first_built = threading.Event(), threading.Event(), threading.Event()

    def second():
        first_inside.wait(5)
        with _seeded_new_weights(6):
            second_inside.set()
            first_built.wait(5)
            torch.nn.Conv3d(1, 2, 3)

    thread = threading.Thread(target=second)
    thread.start()
    with _seeded_new_weights(5):
        first_inside.set()
        second_inside.wait(0.3)  # set at once if the second thread can get in and reseed the generator
        built = torch.nn.Conv3d(1, 2, 3).weight.detach().clone()
        first_built.set()
    thread.join(10)

    assert torch.equal(built, expected)
    assert second_inside.is_set()


@pytest.mark.unit
def test_finetune_labelfree_creates_its_modules_with_the_generator_held():
    """Creating a module draws from the generator the seeded blocks use, so each one is created with it held."""
    import ast
    import inspect
    import textwrap

    from bfs2.training import labelfree_trainer

    tree = ast.parse(textwrap.dedent(inspect.getsource(labelfree_trainer.finetune_labelfree)))
    held = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.With):
            continue
        managers = " ".join(ast.unparse(item.context_expr) for item in node.items)
        if "_seeded_new_weights(" in managers or "_NEW_WEIGHTS_LOCK" in managers:
            held |= {ast.unparse(call.func) for call in ast.walk(node) if isinstance(call, ast.Call)}

    assert {"reconstruct_backbone", "PatchDiscriminator3D", "build_perceptual_loss"} <= held


@pytest.mark.integration
@pytest.mark.parametrize("case", ["deep_supervision", "from_scratch"])
def test_finetune_labelfree_creates_the_same_weights_for_the_same_seed(tmp_path, monkeypatch, case):
    """The weights a run creates and does not load (deep-supervision heads, a from-scratch model) follow --seed.

    They came from PyTorch's process-wide generator, which starts differently in every process: two runs of one
    command began from different weights and ended with different models.
    """
    pytest.importorskip("torch")
    pytest.importorskip("monai")
    pytest.importorskip("hydra")
    data, base_ckpt = _write_tiny_lf_dataset(tmp_path, (16, 48, 48))
    options = {"deep_supervision": True, "deep_supr_num": 2} if case == "deep_supervision" else {"from_scratch": True}

    first, first_saved = _tiny_finetune(tmp_path, "first", data, base_ckpt, monkeypatch, seed=3, **options)
    again, again_saved = _tiny_finetune(tmp_path, "again", data, base_ckpt, monkeypatch, seed=3, **options)
    other, _ = _tiny_finetune(tmp_path, "other", data, base_ckpt, monkeypatch, seed=4, **options)

    not_loaded = [k for k in first if case == "from_scratch" or "deep_supervision_heads" in k]
    assert not_loaded
    assert _same_weights(first, again)
    assert any(not (first[k] == other[k]).all() for k in not_loaded)
    assert _same_weights(first_saved, again_saved)


@pytest.mark.integration
def test_finetune_labelfree_with_a_critic_repeats_from_its_seed(tmp_path, monkeypatch):
    """The texture critic is created on the first batch; its weights follow --seed too."""
    pytest.importorskip("torch")
    pytest.importorskip("monai")
    pytest.importorskip("hydra")
    data, base_ckpt = _write_tiny_lf_dataset(tmp_path, (32, 64, 64))  # the critic needs a 32 x 64 x 64 tile
    options = {"adv_weight": 0.05, "roi_size": (32, 64, 64)}

    _, first_saved = _tiny_finetune(tmp_path, "first", data, base_ckpt, monkeypatch, seed=3, **options)
    _, again_saved = _tiny_finetune(tmp_path, "again", data, base_ckpt, monkeypatch, seed=3, **options)

    assert _same_weights(first_saved, again_saved)


# The keys MONAI gives the two heads of a DynUNet built with deep_supr_num=2: each head is in the list of heads and
# is the super_head of the skip layer it hangs off.
_HEAD_KEYS = (
    "deep_supervision_heads.0.conv.conv.weight",
    "deep_supervision_heads.0.conv.conv.bias",
    "deep_supervision_heads.1.conv.conv.weight",
    "deep_supervision_heads.1.conv.conv.bias",
    "skip_layers.next_layer.super_head.conv.conv.weight",
    "skip_layers.next_layer.super_head.conv.conv.bias",
    "skip_layers.next_layer.next_layer.super_head.conv.conv.weight",
    "skip_layers.next_layer.next_layer.super_head.conv.conv.bias",
)


@pytest.mark.unit
def test_checkpoint_backbone_state_leaves_the_heads_out_under_both_of_their_names():
    """A saved file holds no deep-supervision head: the save dropped one of a head's two names and kept the other."""
    from bfs2.training.labelfree_trainer import checkpoint_backbone_state, is_deep_supervision_head_key

    class _Weights:
        def __init__(self, on_cpu=False):
            self.on_cpu = on_cpu

        def cpu(self):
            return _Weights(on_cpu=True)

    kept = (
        "input_block.conv1.conv.weight",
        "skip_layers.downsample.conv1.conv.weight",
        "skip_layers.next_layer.upsample.transp_conv.conv.weight",
        "output_block.conv.conv.bias",
    )
    backbone = SimpleNamespace(state_dict=lambda: {key: _Weights() for key in (*kept, *_HEAD_KEYS)})

    state = checkpoint_backbone_state(backbone)

    assert set(state) == {f"backbone.{key}" for key in kept}
    assert all(weights.on_cpu for weights in state.values())
    assert all(is_deep_supervision_head_key(key) for key in _HEAD_KEYS)
    assert not any(is_deep_supervision_head_key(key) for key in kept)


@pytest.mark.unit
def test_checkpoint_backbone_state_has_the_keys_of_a_backbone_built_without_heads():
    """Checked against the installed MONAI: what is left is exactly what the inference model has."""
    pytest.importorskip("torch")
    pytest.importorskip("monai")
    pytest.importorskip("hydra")
    from bfs2.training.labelfree_arch import reconstruct_backbone
    from bfs2.training.labelfree_trainer import checkpoint_backbone_state

    plain = reconstruct_backbone(dict(_TINY_DYNUNET))
    with_heads = reconstruct_backbone({**_TINY_DYNUNET, "deep_supervision": True, "deep_supr_num": 2})

    assert set(with_heads.state_dict()) - set(plain.state_dict()) == set(_HEAD_KEYS)
    assert set(checkpoint_backbone_state(with_heads)) == {f"backbone.{key}" for key in plain.state_dict()}


@pytest.mark.integration
def test_finetune_labelfree_with_deep_supervision_saves_no_head(tmp_path, monkeypatch):
    """The checkpoint and the snapshots of a --deep-supervision run hold the keys of the start checkpoint, no more."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("monai")
    pytest.importorskip("hydra")
    data, base_ckpt = _write_tiny_lf_dataset(tmp_path, (16, 48, 48))
    start_keys = set(torch.load(str(base_ckpt), map_location="cpu", weights_only=True)["state_dict"])

    options = {"deep_supervision": True, "deep_supr_num": 2, "snapshot_every_n_epochs": 1}

    created, saved = _tiny_finetune(tmp_path, "run", data, base_ckpt, monkeypatch, seed=3, **options)
    (snapshot,) = (tmp_path / "run" / "snapshots").glob("*.ckpt")

    assert {key for key in created if "super_head" in key}  # the run did train with heads
    assert set(saved) == start_keys
    assert set(torch.load(str(snapshot), map_location="cpu", weights_only=True)) == start_keys


@pytest.mark.integration
def test_finetune_labelfree_snapshot_predicts_beside_the_config_of_its_run(tmp_path, monkeypatch):
    """A one-epoch run's snapshot holds the saved checkpoint's weights, and prediction with either gives one image."""
    pytest.importorskip("torch")
    pytest.importorskip("monai")
    pytest.importorskip("hydra")
    from bfs2.preprocessing.label_free_prediction import LabelFreePredictor

    data, base_ckpt = _write_tiny_lf_dataset(tmp_path, (16, 48, 48))
    _tiny_finetune(tmp_path, "run", data, base_ckpt, monkeypatch, seed=3, snapshot_every_n_epochs=1)
    run = tmp_path / "run"
    (checkpoint,) = run.glob("*.ckpt")
    (snapshot,) = (run / "snapshots").glob("*.ckpt")
    volume = (np.random.default_rng(0).random((16, 48, 48)) * 1000).astype(np.uint16)

    def predict(ckpt_path):
        predictor = LabelFreePredictor(run / "config.yaml", ckpt_path, device="cpu", backend="pytorch")
        return predictor.predict(volume, return_float=True)

    expected = predict(checkpoint)
    assert expected.std() > 0
    np.testing.assert_array_equal(predict(snapshot), expected)
