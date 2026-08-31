"""Unit tests for reconstructing a label-free model's architecture from its checkpoint."""

from __future__ import annotations

import pytest

from bfs2.training.labelfree_arch import (
    HEAD_NAME,
    emit_inference_config,
    read_checkpoint_arch,
    reconstruct_backbone,
    resolve_roi_size,
)

# A small monai DynUNet config (fast to build) standing in for the released backbone.
# monai requires len(kernel_size) == len(strides) >= 3, so use a 3-level config
# (downsampling factor = prod(strides) = 1*2*2 = 4).
_SMALL_DYNUNET = {
    "_target_": "monai.networks.nets.DynUNet",
    "spatial_dims": 3,
    "in_channels": 1,
    "out_channels": 1,
    "strides": [1, 2, 2],
    "kernel_size": [3, 3, 3],
    "upsample_kernel_size": [2, 2],
    "res_block": True,
}


def _write_fake_checkpoint(path, backbone_cfg=None, roi=(8, 16, 16)):
    """Save a minimal self-describing checkpoint like the released label-free models."""
    import torch

    torch.save(
        {
            "state_dict": {},
            "hyper_parameters": {
                "backbone": backbone_cfg if backbone_cfg is not None else dict(_SMALL_DYNUNET),
                "inference_args": {"roi_size": list(roi), "overlap": 0.5, "mode": "gaussian"},
                "task_heads": {"seg": {"_target_": "cyto_dl.nn.BaseHead"}},
            },
        },
        str(path),
    )


@pytest.mark.unit
def test_read_checkpoint_arch_extracts_backbone_and_inference_args(tmp_path):
    """The backbone config and inference args are read from hyper_parameters."""
    pytest.importorskip("torch")
    ckpt = tmp_path / "model.ckpt"
    _write_fake_checkpoint(ckpt)
    arch = read_checkpoint_arch(ckpt)
    assert arch.backbone_cfg["_target_"] == "monai.networks.nets.DynUNet"
    assert arch.inference_args["roi_size"] == [8, 16, 16]
    assert "seg" in arch.task_heads_cfg


@pytest.mark.unit
def test_read_checkpoint_arch_missing_backbone_raises(tmp_path):
    """A checkpoint without a backbone config cannot be reconstructed."""
    torch = pytest.importorskip("torch")

    ckpt = tmp_path / "bad.ckpt"
    torch.save({"state_dict": {}, "hyper_parameters": {"inference_args": {}}}, str(ckpt))
    with pytest.raises(ValueError, match="no 'hyper_parameters.backbone'"):
        read_checkpoint_arch(ckpt)


@pytest.mark.unit
def test_reconstruct_backbone_builds_monai_dynunet():
    """A monai DynUNet config rebuilds without cyto_dl installed."""
    pytest.importorskip("monai")
    torch = pytest.importorskip("torch")

    model = reconstruct_backbone(dict(_SMALL_DYNUNET))
    with torch.no_grad():
        out = model(torch.zeros(1, 1, 8, 16, 16))
    assert tuple(out.shape) == (1, 1, 8, 16, 16)


@pytest.mark.unit
def test_reconstruct_backbone_unimportable_target_raises_notimplemented():
    """A custom/unimportable backbone target gives an actionable NotImplementedError."""
    pytest.importorskip("hydra")
    cfg = {"_target_": "cyto_dl.nn.does_not_exist.Foo", "spatial_dims": 3}
    with pytest.raises(NotImplementedError, match="cyto_dl"):
        reconstruct_backbone(cfg)


@pytest.mark.unit
def test_resolve_roi_size_uses_checkpoint_default_when_no_override():
    """With no override, roi_size comes from the checkpoint inference_args."""
    roi = resolve_roi_size(dict(_SMALL_DYNUNET), {"roi_size": [8, 16, 16]}, ())
    assert roi == (8, 16, 16)


@pytest.mark.unit
def test_resolve_roi_size_override_must_be_divisible():
    """An override not divisible by the downsampling factor is rejected."""
    # strides [1, 2, 2] -> factor 4; 15 is not a multiple of 4.
    with pytest.raises(ValueError, match="divisible"):
        resolve_roi_size(dict(_SMALL_DYNUNET), {}, (8, 15, 16))


@pytest.mark.unit
def test_resolve_roi_size_rejects_non_positive_dims():
    """Zero or negative roi dimensions are rejected before the divisibility check."""
    with pytest.raises(ValueError, match="positive"):
        resolve_roi_size(dict(_SMALL_DYNUNET), {}, (0, 128, 128))
    with pytest.raises(ValueError, match="positive"):
        resolve_roi_size(dict(_SMALL_DYNUNET), {}, (16, -128, 128))


@pytest.mark.unit
def test_resolve_roi_size_anisotropic_strides_check_per_axis():
    """Per-dim (anisotropic) strides apply a different factor to each axis."""
    cfg = dict(_SMALL_DYNUNET)
    # Z stride stays 1 each level (factor 1); Y/X downsample by 2 twice (factor 4).
    cfg["strides"] = [1, [1, 2, 2], [1, 2, 2]]
    # Z=15 is fine (factor 1) even though it is not a multiple of 4.
    assert resolve_roi_size(cfg, {}, (15, 64, 64)) == (15, 64, 64)
    # Y=63 violates the Y factor of 4.
    with pytest.raises(ValueError, match="per-axis"):
        resolve_roi_size(cfg, {}, (15, 63, 64))


@pytest.mark.unit
def test_emit_inference_config_is_loadable_and_uses_identity_head(tmp_path):
    """The emitted config reconstructs the backbone with a torch.nn.Identity head."""
    pytest.importorskip("omegaconf")
    from omegaconf import OmegaConf

    out = emit_inference_config(
        dict(_SMALL_DYNUNET),
        tmp_path / "config.yaml",
        roi_size=(8, 16, 16),
        overlap=0.25,
        sw_batch_size=4,
        mode="gaussian",
    )
    cfg = OmegaConf.load(str(out))
    assert cfg.model.backbone._target_ == "monai.networks.nets.DynUNet"
    assert cfg.model.task_heads[HEAD_NAME]._target_ == "torch.nn.Identity"
    assert list(cfg.model.inference_args.roi_size) == [8, 16, 16]


@pytest.mark.unit
def test_trainer_checkpoint_payload_round_trips_through_read_checkpoint_arch(tmp_path):
    """Test that a checkpoint the trainer writes can be read back as a self-describing model.

    Regression: the trainer wrote only ``hyper_parameters.inference_args`` and left the
    architecture in a sibling config.yaml, so ``read_checkpoint_arch`` rejected its own output
    and ``--init <our fine-tuned ckpt>`` failed -- no further fine-tuning, no CLI re-score, and
    a checkpoint copied out on its own was unusable. Nothing caught it: training succeeded and
    the checkpoint loaded fine through LabelFreePredictor, which is handed config.yaml too.
    """
    torch = pytest.importorskip("torch")
    from bfs2.training.labelfree_arch import read_checkpoint_arch
    from bfs2.training.labelfree_trainer import build_checkpoint_payload

    backbone_cfg = {
        "_target_": "monai.networks.nets.DynUNet",
        "spatial_dims": 3,
        "in_channels": 1,
        "out_channels": 1,
        "strides": [1, 2, 2],
        "kernel_size": [3, 3, 3],
        "upsample_kernel_size": [2, 2],
    }
    payload = build_checkpoint_payload(
        {"backbone.weight": torch.zeros(2, 2)},
        backbone_cfg,
        roi=(64, 160, 160),
        overlap=0.25,
        sw_batch_size=4,
        mode="gaussian",
    )
    ckpt = tmp_path / "run_epoch090.ckpt"
    torch.save(payload, ckpt)

    # read_checkpoint_arch loads with weights_only=True, so this also proves the payload holds
    # only primitives -- an OmegaConf node here would be refused at load time.
    arch = read_checkpoint_arch(ckpt)
    assert arch.backbone_cfg == backbone_cfg
    assert arch.inference_args["roi_size"] == [64, 160, 160]
    assert arch.inference_args["mode"] == "gaussian"


@pytest.mark.unit
def test_trainer_checkpoint_payload_keeps_the_weights_it_was_given(tmp_path):
    """Test that adding architecture metadata does not disturb the saved weights."""
    torch = pytest.importorskip("torch")
    from bfs2.training.labelfree_trainer import build_checkpoint_payload

    state = {"backbone.conv.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3)}
    payload = build_checkpoint_payload(
        state, {"_target_": "x"}, roi=(8, 8, 8), overlap=0.1, sw_batch_size=1, mode="constant"
    )
    assert payload["state_dict"] is state
    ckpt = tmp_path / "m.ckpt"
    torch.save(payload, ckpt)
    back = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert torch.equal(back["state_dict"]["backbone.conv.weight"], state["backbone.conv.weight"])
