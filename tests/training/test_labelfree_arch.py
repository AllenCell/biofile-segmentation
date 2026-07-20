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
