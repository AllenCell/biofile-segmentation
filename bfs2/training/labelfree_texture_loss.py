"""Texture-recovering terms for label-free regression: a high-pass L1 and a 3D patch critic.

WHY. The measured deficit of the L1-trained regressor is not shape but TEXTURE: on the CAAX
holdout, mitotic objects carry 0.112 high-pass energy (sigma 2 voxels, relative to their mean)
in the fluorescence target and 0.030 in the prediction, a ratio of 0.27; peak contrast
(p95/median) is 1.60 real vs 1.38 predicted. Two properties of the training objective produce
that and neither is "the information is absent":

* L1 (and the gradient term) is dominated by the low-frequency band, where nearly all of a
  nucleus's energy sits. A per-voxel error on chromosome-scale detail is a rounding error in it.
  :func:`highpass_l1` isolates that band and charges for it directly.
* Where the input leaves the exact chromatin arrangement ambiguous, a per-voxel loss converges
  to the conditional median -- the smooth average of the candidates. A critic that scores whole
  patches does not: a blurred blob is easy to tell from any real condensed nucleus, so the
  average stops being the cheapest answer. :class:`PatchDiscriminator3D` + hinge loss is the
  smallest standard form of that (pix2pix-style, conditioned on the brightfield).

Both are additive to whatever base loss the run uses and default off, so an unweighted run is
byte-identical. Pure tensor code; no I/O.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def _gaussian_kernel1d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    t = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum()


def gaussian_blur3d(x: torch.Tensor, sigma_zyx: tuple[float, float, float]) -> torch.Tensor:
    """Separable Gaussian blur of an ``(N, C, Z, Y, X)`` tensor with replicate padding.

    Per-axis sigmas because the label-free volumes are anisotropic (z step ~2x the lateral
    pixel), so a chromosome-scale cutoff is a different number of voxels along z.
    """
    out = x
    for ax, sigma in enumerate(sigma_zyx):
        if sigma <= 0:
            continue
        k = _gaussian_kernel1d(float(sigma), x.device, x.dtype)
        shape = [1, 1, 1, 1, 1]
        shape[2 + ax] = k.numel()
        pad = [0] * 6
        # F.pad pads last dim first: (x_lo, x_hi, y_lo, y_hi, z_lo, z_hi)
        pad[2 * (2 - ax)] = pad[2 * (2 - ax) + 1] = k.numel() // 2
        c = out.shape[1]
        out = F.conv3d(F.pad(out, pad, mode="replicate"), k.view(shape).expand(c, 1, *shape[2:]), groups=c)
    return out


def highpass_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    sigma: float = 2.0,
    z_ratio: float = 0.5,
) -> torch.Tensor:
    """Weighted L1 between the high-pass residuals of ``pred`` and ``target``.

    ``sigma`` is the lateral cutoff in voxels (structure coarser than this is removed before the
    comparison, so the term sees only chromosome-scale detail); the z sigma is ``sigma*z_ratio``.
    ``weight`` is the same per-voxel map the base loss uses (rim and class emphasis), so a
    ``mitotic_weight`` run emphasises mitotic texture as well as mitotic intensity. Inputs are
    ``(N, 1, Z, Y, X)`` or ``(N, Z, Y, X)``.
    """
    if pred.dim() == 4:
        pred, target = pred.unsqueeze(1), target.unsqueeze(1)
        weight = weight.unsqueeze(1) if weight is not None and weight.dim() == 4 else weight
    sig = (sigma * z_ratio, sigma, sigma)
    # The residual is computed in float32: a bf16 blur of a bf16 volume loses the very detail
    # this term exists to score.
    p32, t32 = pred.float(), target.float()
    d = (p32 - gaussian_blur3d(p32, sig)) - (t32 - gaussian_blur3d(t32, sig))
    err = d.abs()
    if weight is None:
        return err.mean()
    w = weight.float()
    return (err * w).sum() / w.sum().clamp_min(1.0)


class PatchDiscriminator3D(nn.Module):
    """Conditional 3D PatchGAN critic: scores overlapping receptive-field patches, not the tile.

    Input is the brightfield crop concatenated with a fluorescence crop (real or predicted), so
    the critic judges "is this the fluorescence OF this brightfield", not "is this fluorescence
    plausible anywhere". Spectral norm on every conv keeps the hinge game stable without a
    gradient penalty. Strides are (1, 2, 2) on the first block because z has a quarter of the
    extent of y/x in the 64x160x160 training crop.
    """

    def __init__(self, in_channels: int = 2, base: int = 32) -> None:
        super().__init__()
        sn = nn.utils.spectral_norm

        def block(cin: int, cout: int, stride: tuple[int, int, int]) -> nn.Sequential:
            return nn.Sequential(sn(nn.Conv3d(cin, cout, 4, stride=stride, padding=1)), nn.LeakyReLU(0.2, inplace=True))

        self.net = nn.Sequential(
            block(in_channels, base, (1, 2, 2)),
            block(base, base * 2, (2, 2, 2)),
            block(base * 2, base * 4, (2, 2, 2)),
            block(base * 4, base * 8, (1, 1, 1)),
            sn(nn.Conv3d(base * 8, 1, 3, stride=1, padding=1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def hinge_d_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    """Critic objective: push real patches above +1 and fake ones below -1."""
    return F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean()


def hinge_g_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    """Generator objective: raise the critic's score of the prediction."""
    return -fake_logits.mean()
