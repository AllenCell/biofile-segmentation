"""Perceptual loss: a frozen copy of the base checkpoint's encoder, compared stage by stage."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from bfs2.training import labelfree_arch  # noqa: E402
from bfs2.training.labelfree_arch import CheckpointArch  # noqa: E402
from bfs2.training.labelfree_perceptual import build_perceptual_loss  # noqa: E402


class _TinyDynUNet(nn.Module):
    """Just the attributes the perceptual loss walks: input_block -> downsamples -> bottleneck."""

    def __init__(self) -> None:
        super().__init__()
        self.input_block = nn.Conv3d(1, 4, 3, padding=1)
        self.downsamples = nn.ModuleList([nn.Conv3d(4, 4, 3, stride=2, padding=1)])
        self.bottleneck = nn.Conv3d(4, 4, 3, padding=1)
        self.decoder_head = nn.Conv3d(4, 1, 1)  # not part of the encoder chain


def _write_ckpt(tmp_path, backbone: nn.Module):
    ckpt = tmp_path / "base.ckpt"
    torch.save({"state_dict": {f"backbone.{k}": v for k, v in backbone.state_dict().items()}}, ckpt)
    return ckpt


@pytest.fixture
def base_ckpt(tmp_path, monkeypatch):
    """A saved tiny backbone, with the arch readers pointed at it (no hydra config needed)."""
    torch.manual_seed(0)
    source = _TinyDynUNet()
    ckpt = _write_ckpt(tmp_path, source)
    monkeypatch.setattr(labelfree_arch, "read_checkpoint_arch", lambda _p: CheckpointArch(backbone_cfg={}))
    monkeypatch.setattr(labelfree_arch, "reconstruct_backbone", lambda _cfg: _TinyDynUNet())
    return ckpt, source


@pytest.mark.unit
def test_build_perceptual_loss_loads_encoder_weights_and_stays_frozen(base_ckpt):
    """The encoder stages come from the checkpoint, never train, and take no gradient."""
    ckpt, source = base_ckpt
    loss_fn = build_perceptual_loss(ckpt, torch.device("cpu"))

    # input_block, one downsample, bottleneck -- the decoder head is not walked.
    assert len(loss_fn.blocks) == 3
    assert torch.equal(loss_fn.blocks[0].weight, source.input_block.weight)
    assert torch.equal(loss_fn.blocks[-1].weight, source.bottleneck.weight)
    assert all(not p.requires_grad for p in loss_fn.parameters())
    loss_fn.train()  # the trainer flips modes each epoch; the frozen encoder must stay in eval
    assert not loss_fn.training


@pytest.mark.unit
def test_perceptual_loss_is_zero_on_identity_and_differentiates_the_prediction(base_ckpt):
    """Identical volumes score 0; a blurred prediction scores > 0 and the gradient reaches it."""
    ckpt, _ = base_ckpt
    loss_fn = build_perceptual_loss(ckpt, torch.device("cpu"))
    g = torch.Generator().manual_seed(1)
    target = torch.randn(1, 1, 8, 16, 16, generator=g)

    assert loss_fn(target.clone(), target).item() == pytest.approx(0.0)

    pred = torch.nn.functional.avg_pool3d(target, 3, stride=1, padding=1).requires_grad_(True)
    loss = loss_fn(pred, target)
    assert loss.item() > 0
    loss.backward()
    assert pred.grad is not None and pred.grad.abs().sum() > 0


@pytest.mark.unit
def test_build_perceptual_loss_rejects_non_dynunet_backbone(tmp_path, monkeypatch):
    """A backbone without the DynUNet encoder attributes fails loudly instead of scoring garbage."""

    class _Flat(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Conv3d(1, 1, 1)

    ckpt = _write_ckpt(tmp_path, _Flat())
    monkeypatch.setattr(labelfree_arch, "read_checkpoint_arch", lambda _p: CheckpointArch(backbone_cfg={}))
    monkeypatch.setattr(labelfree_arch, "reconstruct_backbone", lambda _cfg: _Flat())

    with pytest.raises(ValueError, match="DynUNet-style encoders only"):
        build_perceptual_loss(ckpt, torch.device("cpu"))
