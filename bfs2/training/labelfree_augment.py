"""On-GPU augmentation for label-free tiled training.

Vectorized torch ops on a ``(B, 1, Z, Y, X)`` batch. Spatial augmentations
(flip, in-plane rot90) apply IDENTICALLY to the input ``x`` and the target ``y``
so the regression target stays aligned. Intensity augmentations (gamma, gaussian
noise, intensity shift) apply to ``x`` ONLY -- ``y`` is the clean ground truth.

All ops stay on-device (no host copy) and are deterministic given a
:class:`torch.Generator`.
"""

from __future__ import annotations

import torch
from torch import Tensor


def augment_batch(
    x: Tensor,
    y: Tensor,
    *,
    gen: torch.Generator,
    flip: bool = True,
    rot90: bool = True,
    gamma: tuple[float, float] | None = (0.9, 1.5),
    noise_std: float = 0.0,
    intensity_shift: float = 0.0,
    weight: Tensor | None = None,
    mask: Tensor | None = None,
) -> tuple[Tensor, ...]:
    """Augment a ``(B, 1, Z, Y, X)`` input/target batch on-device.

    Spatial augs (random flips over Z/Y/X, in-plane rot90 over Y,X) apply
    IDENTICALLY to ``x``, ``y`` and (when given) the per-voxel ``weight`` (boundary rim weight)
    and ``mask`` (gold-mask foreground) tiles, so both stay aligned with the target. Intensity
    augs (``gamma``, ``noise_std`` gaussian noise, ``intensity_shift``) apply to ``x`` ONLY.

    Returns ``(x, y)`` when ``weight`` and ``mask`` are both None, ``(x, y, weight)`` when only
    ``weight`` is given, and ``(x, y, weight, mask)`` when ``mask`` is given (``weight`` may be
    None in that 4-tuple).

    Determinism comes entirely from ``gen``; the random draws live on the same
    device as ``x``.

    Gamma on z-scored (signed) data: the batch is z-scored, so values straddle
    zero and a plain ``x ** g`` would produce NaNs for negatives. We apply a
    sign-preserving gamma, ``sign(x) * |x| ** g``, which keeps the zero-mean
    structure (and the sign of every voxel) intact while still compressing /
    expanding contrast.

    Args:
        x: Input batch, shape ``(B, 1, Z, Y, X)``.
        y: Target batch, same shape as ``x``.
        gen: Generator seeding all random draws (deterministic).
        flip: Enable random per-axis flips over Z, Y, X.
        rot90: Enable random in-plane (Y, X) 90-degree rotation.
        gamma: ``(low, high)`` range for the sign-preserving gamma exponent, or
            ``None`` to disable.
        noise_std: Std-dev of additive gaussian noise on ``x`` (0 disables).
        intensity_shift: Max absolute additive shift on ``x``, drawn uniformly
            from ``[-intensity_shift, +intensity_shift]`` (0 disables).

    Returns:
        ``(x_aug, y_aug)`` with shapes preserved.
    """
    device = x.device

    # --- Spatial: flips over Z (dim 2), Y (dim 3), X (dim 4) -- applied to x, y AND weight. ---
    if flip:
        flip_dims = [d for d in (2, 3, 4) if torch.rand((), generator=gen, device=device) < 0.5]
        if flip_dims:
            x = torch.flip(x, dims=flip_dims)
            y = torch.flip(y, dims=flip_dims)
            if weight is not None:
                weight = torch.flip(weight, dims=flip_dims)
            if mask is not None:
                mask = torch.flip(mask, dims=flip_dims)

    # --- Spatial: in-plane rot90 over (Y, X) = dims (3, 4) -- applied to x, y AND weight/mask. ---
    if rot90:
        k = int(torch.randint(0, 4, (), generator=gen, device=device).item())
        if k:
            x = torch.rot90(x, k=k, dims=(3, 4))
            y = torch.rot90(y, k=k, dims=(3, 4))
            if weight is not None:
                weight = torch.rot90(weight, k=k, dims=(3, 4))
            if mask is not None:
                mask = torch.rot90(mask, k=k, dims=(3, 4))

    # --- Intensity: x ONLY (y is clean GT, weight is a geometric mask). ---
    if gamma is not None:
        low, high = gamma
        g = low + (high - low) * torch.rand((), generator=gen, device=device)
        x = torch.sign(x) * x.abs() ** g

    if noise_std > 0.0:
        x = x + torch.randn(x.shape, generator=gen, device=device) * noise_std

    if intensity_shift > 0.0:
        shift = (2.0 * torch.rand((), generator=gen, device=device) - 1.0) * intensity_shift
        x = x + shift

    if mask is not None:
        return x, y, weight, mask
    if weight is None:
        return x, y
    return x, y, weight
