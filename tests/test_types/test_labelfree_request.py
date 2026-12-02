"""Unit tests for LabelFreeTrainingRequest field defaults and __post_init__ validation."""

from __future__ import annotations

import pytest

from bfs2.types.requests import LabelFreeTrainingRequest


def _request(tmp_path, **overrides):
    """Build a valid project-mode request rooted under tmp_path."""
    kwargs = {
        "project_dirs": [tmp_path / "exp1"],
        "base_ckpt": tmp_path / "acm_v2.ckpt",
        "output_dir": tmp_path / "proj",
    }
    kwargs.update(overrides)
    return LabelFreeTrainingRequest(**kwargs)


@pytest.mark.unit
def test_labelfree_request_new_field_defaults(tmp_path):
    """The high-performance tiled-training fields default per spec."""
    request = _request(tmp_path)

    assert request.patch_sampling == "tile"
    assert request.tile_overlap == 0.5
    assert request.gpu_resident_stacks is True
    assert request.prefetch is True
    assert request.augment is True
    assert request.aug_gamma == (0.9, 1.5)
    assert request.aug_flip is True
    assert request.aug_rot90 is True
    assert request.aug_noise_std == 0.0
    assert request.lr_schedule == "cosine"
    assert request.warmup_frac == 0.04
    assert request.lr_peak == 2e-4
    assert request.min_lr_ratio == 0.005
    assert request.exponential_gamma == 0.995
    assert request.grad_accum_steps == 1


@pytest.mark.unit
def test_labelfree_request_loss_default_is_l1(tmp_path):
    """The loss default changed from mse to l1 (cyto-dl convention)."""
    assert _request(tmp_path).loss == "l1"


@pytest.mark.unit
def test_labelfree_request_use_aligned_default_is_auto(tmp_path):
    """The bead-alignment target gate defaults to 'auto' (train on whatever resolves)."""
    assert _request(tmp_path).use_aligned == "auto"


@pytest.mark.unit
@pytest.mark.parametrize("value", ["auto", "aligned", "unaligned"])
def test_labelfree_request_use_aligned_stores_value(tmp_path, value):
    """Each valid use_aligned selector round-trips onto the request."""
    assert _request(tmp_path, use_aligned=value).use_aligned == value


@pytest.mark.unit
def test_labelfree_request_accepts_l1_msssim_loss(tmp_path):
    """The new l1_msssim loss is a valid choice."""
    assert _request(tmp_path, loss="l1_msssim").loss == "l1_msssim"


@pytest.mark.unit
def test_labelfree_request_accepts_l1grad_boundary_loss(tmp_path):
    """The composable rim-weighted L1+gradient loss is a valid choice."""
    assert _request(tmp_path, loss="l1grad_boundary").loss == "l1grad_boundary"


@pytest.mark.unit
def test_labelfree_request_edge_loss_and_efficiency_defaults(tmp_path):
    """The new footprint / deep-supervision / efficiency fields default per spec."""
    request = _request(tmp_path)

    assert request.dice_weight == 0.0
    # Default alpha<beta tightens the footprint to the gold-mask edge (punishes missed foreground).
    assert request.tversky_alpha == 0.3
    assert request.tversky_beta == 0.7
    assert request.dice_foreground_pctl == 70.0
    assert request.deep_supervision is False
    assert request.deep_supr_num == 2
    assert request.torch_compile is True
    assert request.channels_last is True
    assert request.cache_normalized_stacks is True


@pytest.mark.unit
def test_labelfree_request_bad_dice_weight_raises(tmp_path):
    """A negative dice_weight is rejected."""
    with pytest.raises(ValueError, match="dice_weight"):
        _request(tmp_path, dice_weight=-0.1)


@pytest.mark.unit
@pytest.mark.parametrize("field", ["tversky_alpha", "tversky_beta"])
def test_labelfree_request_bad_tversky_raises(tmp_path, field):
    """Negative Tversky alpha/beta are rejected."""
    with pytest.raises(ValueError, match="tversky_alpha/tversky_beta"):
        _request(tmp_path, **{field: -0.5})


@pytest.mark.unit
@pytest.mark.parametrize("pctl", [0.0, 100.0, 150.0])
def test_labelfree_request_bad_dice_foreground_pctl_raises(tmp_path, pctl):
    """dice_foreground_pctl outside (0, 100) is rejected."""
    with pytest.raises(ValueError, match="dice_foreground_pctl"):
        _request(tmp_path, dice_foreground_pctl=pctl)


@pytest.mark.unit
def test_labelfree_request_bad_deep_supr_num_raises(tmp_path):
    """deep_supr_num below 1 is rejected."""
    with pytest.raises(ValueError, match="deep_supr_num"):
        _request(tmp_path, deep_supr_num=0)


@pytest.mark.unit
@pytest.mark.parametrize("loss", ["l1_boundary", "l1grad_boundary"])
def test_labelfree_request_boundary_loss_with_random_sampling_raises(tmp_path, loss):
    """Boundary losses need rim-weight tiles, which the legacy random sampler cannot produce."""
    with pytest.raises(ValueError, match="requires patch_sampling='tile'"):
        _request(tmp_path, loss=loss, patch_sampling="random")


@pytest.mark.unit
@pytest.mark.parametrize("loss", ["l1_boundary", "l1grad_boundary"])
def test_labelfree_request_boundary_loss_with_tile_sampling_ok(tmp_path, loss):
    """Boundary losses are accepted with the default tile sampler."""
    assert _request(tmp_path, loss=loss, patch_sampling="tile").loss == loss


@pytest.mark.unit
def test_labelfree_request_zero_sum_tversky_with_dice_raises(tmp_path):
    """dice_weight>0 with alpha+beta==0 degenerates Tversky to 1 and is rejected."""
    with pytest.raises(ValueError, match="tversky_alpha \\+ tversky_beta must be > 0"):
        _request(tmp_path, dice_weight=0.5, tversky_alpha=0.0, tversky_beta=0.0)


@pytest.mark.unit
def test_labelfree_request_zero_sum_tversky_without_dice_ok(tmp_path):
    """alpha+beta==0 is harmless when dice_weight is off (term unused)."""
    request = _request(tmp_path, dice_weight=0.0, tversky_alpha=0.0, tversky_beta=0.0)
    assert request.dice_weight == 0.0


@pytest.mark.unit
def test_labelfree_request_tversky_gate_default_and_accepts_mask(tmp_path):
    """tversky_gate defaults to intensity and accepts the mask gate."""
    assert _request(tmp_path).tversky_gate == "intensity"
    assert _request(tmp_path, tversky_gate="mask").tversky_gate == "mask"


@pytest.mark.unit
def test_labelfree_request_bad_tversky_gate_raises(tmp_path):
    """An unknown tversky_gate value is rejected."""
    with pytest.raises(ValueError, match="tversky_gate"):
        _request(tmp_path, tversky_gate="bogus")


@pytest.mark.unit
def test_labelfree_request_gold_fl_source_default_and_set(tmp_path):
    """gold_fl_source defaults to empty (use training target) and accepts an fl_source."""
    assert _request(tmp_path).gold_fl_source == ""
    assert _request(tmp_path, gold_fl_source="preprocessed").gold_fl_source == "preprocessed"


@pytest.mark.unit
def test_labelfree_request_require_gold_masks_default_false(tmp_path):
    """require_gold_masks defaults off (per-stack fallback) and can be turned on."""
    assert _request(tmp_path).require_gold_masks is False
    assert _request(tmp_path, require_gold_masks=True).require_gold_masks is True


@pytest.mark.unit
def test_labelfree_request_bad_patch_sampling_raises(tmp_path):
    """An unknown patch_sampling value is rejected."""
    with pytest.raises(ValueError, match="patch_sampling"):
        _request(tmp_path, patch_sampling="bogus")


@pytest.mark.unit
@pytest.mark.parametrize("overlap", [-0.1, 1.0, 1.5])
def test_labelfree_request_bad_tile_overlap_raises(tmp_path, overlap):
    """tile_overlap outside [0, 1) is rejected."""
    with pytest.raises(ValueError, match="tile_overlap"):
        _request(tmp_path, tile_overlap=overlap)


@pytest.mark.unit
def test_labelfree_request_tile_overlap_zero_ok(tmp_path):
    """tile_overlap=0 is the lower-bound valid value."""
    assert _request(tmp_path, tile_overlap=0.0).tile_overlap == 0.0


@pytest.mark.unit
def test_labelfree_request_bad_lr_schedule_raises(tmp_path):
    """An unknown lr_schedule value is rejected."""
    with pytest.raises(ValueError, match="lr_schedule"):
        _request(tmp_path, lr_schedule="onecycle")


@pytest.mark.unit
@pytest.mark.parametrize("warmup", [-0.01, 1.0, 2.0])
def test_labelfree_request_bad_warmup_frac_raises(tmp_path, warmup):
    """warmup_frac outside [0, 1) is rejected."""
    with pytest.raises(ValueError, match="warmup_frac"):
        _request(tmp_path, warmup_frac=warmup)


@pytest.mark.unit
@pytest.mark.parametrize("ratio", [-0.1, 1.1])
def test_labelfree_request_bad_min_lr_ratio_raises(tmp_path, ratio):
    """min_lr_ratio outside [0, 1] is rejected."""
    with pytest.raises(ValueError, match="min_lr_ratio"):
        _request(tmp_path, min_lr_ratio=ratio)


@pytest.mark.unit
def test_labelfree_request_bad_grad_accum_steps_raises(tmp_path):
    """grad_accum_steps below 1 is rejected."""
    with pytest.raises(ValueError, match="grad_accum_steps"):
        _request(tmp_path, grad_accum_steps=0)


@pytest.mark.unit
def test_labelfree_request_aug_gamma_none_allowed(tmp_path):
    """aug_gamma=None disables gamma augmentation without error."""
    assert _request(tmp_path, aug_gamma=None).aug_gamma is None


@pytest.mark.unit
def test_labelfree_request_aug_gamma_coerced_to_floats(tmp_path):
    """aug_gamma entries are coerced to float."""
    request = _request(tmp_path, aug_gamma=(1, 2))
    assert request.aug_gamma == (1.0, 2.0)
    assert all(isinstance(v, float) for v in request.aug_gamma)


@pytest.mark.unit
def test_labelfree_request_oversample_field_defaults(tmp_path):
    """Phenotype-oversampling defaults off; early-stop + snapshots default ON (plateau recipe)."""
    request = _request(tmp_path)

    assert request.oversample_fraction == 0.0
    assert request.interphase_class == "interphase"
    assert request.class_fraction_rules == []
    assert request.class_min_confidence == 0.0
    assert request.predictions_csv is None
    assert request.early_stop_patience == 12
    assert request.early_stop_min_delta == 1e-4
    assert request.snapshot_every_n_epochs == 5


@pytest.mark.unit
def test_labelfree_request_cnr_gate_defaults_on(tmp_path):
    """The low-CNR crop gate defaults ON with a 0.3 good-slice fraction (0.7 rejected all crops)."""
    request = _request(tmp_path)

    assert request.cnr_gate is True
    assert request.cnr_gate_min == 5.0
    assert request.cnr_gate_min_good_fraction == 0.3


@pytest.mark.unit
@pytest.mark.parametrize(
    "overrides",
    [
        {"early_stop_min_delta": -1e-4},
        {"mitotic_centered_fraction": 1.5},
        {"shallow_centered_fraction": -0.1},
        {"mitotic_centered_fraction": 0.6, "shallow_centered_fraction": 0.6},
        {"mitotic_center_jitter": -1},
        {"mitotic_weight": -1.0},
        {"perceptual_weight": -0.5},
        {"hf_weight": -1.0},
        {"adv_weight": -1.0},
        {"hf_sigma": 0.0},
        {"adv_lr": 0.0},
        {"perceptual_gate": "interphase"},
        {"adv_gate": "all"},
        {"early_stop_min_delta": float("nan")},
        {"mitotic_centered_fraction": float("nan")},
        {"mitotic_weight": float("inf")},
        {"hf_sigma": float("nan")},
        {"adv_lr": float("inf")},
    ],
)
def test_labelfree_request_bad_texture_controls_raise(tmp_path, overrides):
    """Out-of-range centring fractions, negative weights, non-positive sigma/LR and unknown gates are rejected."""
    with pytest.raises(ValueError, match=next(iter(overrides))):
        _request(tmp_path, **overrides)


@pytest.mark.unit
def test_labelfree_request_texture_controls_accept_valid_values(tmp_path):
    """The boundary values every arm actually used construct without error."""
    request = _request(
        tmp_path,
        mitotic_centered_fraction=0.5,
        shallow_centered_fraction=0.5,
        early_stop_min_delta=0.0,
        perceptual_gate="mitotic",
        adv_gate="mitotic",
        hf_sigma=1.0,
    )
    assert request.mitotic_centered_fraction + request.shallow_centered_fraction == 1.0


@pytest.mark.unit
@pytest.mark.parametrize("fraction", [-0.1, 1.1, 2.0])
def test_labelfree_request_bad_oversample_fraction_raises(tmp_path, fraction):
    """oversample_fraction outside [0, 1] is rejected."""
    with pytest.raises(ValueError, match="oversample_fraction"):
        _request(tmp_path, oversample_fraction=fraction)


@pytest.mark.unit
@pytest.mark.parametrize("conf", [-0.1, 1.1])
def test_labelfree_request_bad_class_min_confidence_raises(tmp_path, conf):
    """class_min_confidence outside [0, 1] is rejected."""
    with pytest.raises(ValueError, match="class_min_confidence"):
        _request(tmp_path, class_min_confidence=conf)


@pytest.mark.unit
def test_labelfree_request_bad_early_stop_patience_raises(tmp_path):
    """Negative early_stop_patience is rejected."""
    with pytest.raises(ValueError, match="early_stop_patience"):
        _request(tmp_path, early_stop_patience=-1)


@pytest.mark.unit
def test_labelfree_request_bad_snapshot_every_n_epochs_raises(tmp_path):
    """Negative snapshot_every_n_epochs is rejected."""
    with pytest.raises(ValueError, match="snapshot_every_n_epochs"):
        _request(tmp_path, snapshot_every_n_epochs=-2)


@pytest.mark.unit
def test_labelfree_request_bad_class_fraction_rule_raises(tmp_path):
    """A class-fraction rule that fails parse_class_fraction_rule is rejected."""
    with pytest.raises(ValueError, match="class-fraction rule"):
        _request(tmp_path, class_fraction_rules=["mitotic>=1"])  # missing :fraction


@pytest.mark.unit
def test_labelfree_request_valid_class_fraction_rules_accepted(tmp_path):
    """Well-formed class-fraction rules pass validation and are stored verbatim."""
    rules = ["mitotic>=1:0.3", "apoptosis>=1:0.1"]
    request = _request(tmp_path, class_fraction_rules=rules)
    assert request.class_fraction_rules == rules


@pytest.mark.unit
def test_labelfree_request_predictions_csv_str_coerced_to_path(tmp_path):
    """A string predictions_csv is coerced to a Path."""
    from pathlib import Path

    csv = tmp_path / "predictions.csv"
    request = _request(tmp_path, predictions_csv=str(csv))
    assert isinstance(request.predictions_csv, Path)
    assert request.predictions_csv == csv


@pytest.mark.unit
def test_labelfree_request_has_eval_skip_classes_field(tmp_path):
    """Regression: seg-eval reads request.eval_skip_classes; a missing field silently disabled ALL
    label-free seg-eval (AttributeError swallowed by the eval's try/except). It must exist here,
    default empty, and normalize blank tokens."""
    assert _request(tmp_path).eval_skip_classes == []
    r = _request(tmp_path, eval_skip_classes=["apoptotic", "", "  "])
    assert r.eval_skip_classes == ["apoptotic"]


@pytest.mark.unit
def test_labelfree_request_normalizes_stem_filters(tmp_path):
    """holdout_stems / include_stems drop blank tokens so a stray comma never matches every pair."""
    r = _request(tmp_path, holdout_stems=["003_A", "", " 004_B "], include_stems=["", "005_C"])
    assert r.holdout_stems == ["003_A", "004_B"]
    assert r.include_stems == ["005_C"]


@pytest.mark.unit
def test_labelfree_request_rejects_nonpositive_eval_interval(tmp_path):
    """eval_every_n_epochs must be >= 1; 0/negative is a usage error."""
    assert _request(tmp_path).eval_every_n_epochs == 5  # default
    assert _request(tmp_path, eval_every_n_epochs=5).eval_every_n_epochs == 5
    for bad in (0, -1):
        with pytest.raises(ValueError, match="eval_every_n_epochs must be >= 1"):
            _request(tmp_path, eval_every_n_epochs=bad)
