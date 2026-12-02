"""Perceptual (feature-space) loss for label-free training, on the pretrained encoder.

WHY THIS EXISTS. L1 optimises toward the per-voxel conditional median, and at a mitotic cell the
median of P(FL | BF) is a smooth interphase-like blob — measured: the model's predictions at
mitotic sites have median elongation 1.51 against gold-mitotic 2.02, i.e. rounder than even
interphase (1.71), and every weighting lever (tile oversampling, Tversky alpha/beta, per-voxel
class weighting) failed to move it because none of them changes what the objective REWARDS.

A feature-space distance does. A blurred single blob and a two-lobed chromatin mass can have
similar voxelwise L1 to a bimodal target, but their ENCODER FEATURES differ — so penalising
feature distance makes the median-blur strategy expensive where penalising pixels did not.
Gradient loss (the one lever that moved anything) is the 1st-order special case of this; encoder
features extend it to learned, multi-scale structure.

THE FEATURE EXTRACTOR is a frozen copy of the pretrained backbone's own encoder (the same
`--init` checkpoint training starts from): 3D filters matched to this modality, no new
dependencies, and no architecture drift — if the checkpoint loads, its encoder loads. Features
are compared after each encoder stage, L1, averaged over stages.

The prediction path keeps gradients (parameters are frozen but activations differentiate); the
target path runs under ``no_grad``. Default-off: ``perceptual_weight == 0`` builds nothing and
changes nothing, which keeps every queued arm byte-identical.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def build_perceptual_loss(base_ckpt: Path, device):  # pragma: no cover - requires torch + ckpt
    """Frozen-encoder feature L1. Returns an ``nn.Module``: ``forward(pred, target) -> scalar``.

    The encoder chain is DynUNet's downsampling path (``input_block`` → ``downsamples`` →
    ``bottleneck``) taken from ``base_ckpt``. Raises if the checkpoint lacks those attributes —
    a perceptual loss silently running on a wrong architecture would be worse than failing.
    """
    import torch
    from torch import nn

    from bfs2.training.labelfree_arch import read_checkpoint_arch, reconstruct_backbone

    arch = read_checkpoint_arch(Path(base_ckpt))
    backbone = reconstruct_backbone(arch.backbone_cfg)
    ckpt = torch.load(str(base_ckpt), map_location="cpu", weights_only=True)
    sd = ckpt.get("state_dict", ckpt)
    bb_sd = {k.split("backbone.", 1)[1]: v for k, v in sd.items() if "backbone." in k}
    missing, _unexpected = backbone.load_state_dict(bb_sd, strict=False)
    encoder_missing = [k for k in missing if k.startswith(("input_block.", "downsamples.", "bottleneck."))]
    if encoder_missing:
        raise ValueError(
            f"Checkpoint {Path(base_ckpt).name} does not contain a complete pretrained encoder: "
            f"{len(encoder_missing)} encoder keys missing (first: {encoder_missing[0]}). "
            f"The perceptual encoder is taken from the --init checkpoint; it must carry full backbone weights."
        )
    if missing:
        logger.warning(
            "Perceptual encoder: %d keys missing from %s (deep-supervision heads are expected).",
            len(missing),
            Path(base_ckpt).name,
        )
    for attr in ("input_block", "downsamples", "bottleneck"):
        if not hasattr(backbone, attr):
            raise ValueError(
                f"Backbone {type(backbone).__name__} has no '{attr}'; the perceptual loss "
                f"supports DynUNet-style encoders only."
            )

    class _PerceptualLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([backbone.input_block, *backbone.downsamples, backbone.bottleneck])
            self.blocks.requires_grad_(False)
            self.blocks.eval()

        def train(self, mode: bool = True):  # noqa: ARG002, D102 - keep the frozen encoder in eval
            super().train(False)
            return self

        def forward(self, pred, target):
            fp, ft = pred, target
            total = pred.new_zeros(())
            for blk in self.blocks:
                fp = blk(fp)
                with torch.no_grad():
                    ft = blk(ft)
                total = total + (fp - ft).abs().mean()
            return total / float(len(self.blocks))

    module = _PerceptualLoss().to(device)
    n_par = sum(p.numel() for p in module.parameters())
    logger.info(
        "Perceptual loss ready: %d frozen encoder stages, %.1fM params, from %s.",
        len(module.blocks),
        n_par / 1e6,
        Path(base_ckpt).name,
    )
    return module
