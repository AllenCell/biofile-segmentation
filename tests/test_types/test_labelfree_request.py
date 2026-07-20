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
def test_labelfree_request_accepts_l1_msssim_loss(tmp_path):
    """The new l1_msssim loss is a valid choice."""
    assert _request(tmp_path, loss="l1_msssim").loss == "l1_msssim"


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
    """Phenotype-oversampling + early-stop + snapshot fields default to off per spec."""
    request = _request(tmp_path)

    assert request.oversample_fraction == 0.0
    assert request.interphase_class == "interphase"
    assert request.class_fraction_rules == []
    assert request.class_min_confidence == 0.0
    assert request.predictions_csv is None
    assert request.early_stop_patience == 0
    assert request.early_stop_min_delta == 0.0
    assert request.snapshot_every_n_epochs == 0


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
