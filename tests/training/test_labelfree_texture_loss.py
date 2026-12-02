"""Texture loss terms: high-pass L1 and the 3D patch critic."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from bfs2.training.labelfree_texture_loss import (  # noqa: E402
    PatchDiscriminator3D,
    gaussian_blur3d,
    highpass_l1,
    hinge_d_loss,
    hinge_g_loss,
)


@pytest.mark.unit
def test_gaussian_blur3d_preserves_mean_and_smooths():
    """A blur is mass-preserving on a constant and reduces variance on noise."""
    const = torch.full((1, 1, 8, 16, 16), 3.0)
    assert torch.allclose(gaussian_blur3d(const, (1.0, 2.0, 2.0)), const, atol=1e-5)
    noise = torch.randn(1, 1, 8, 16, 16)
    assert gaussian_blur3d(noise, (1.0, 2.0, 2.0)).std() < 0.5 * noise.std()


@pytest.mark.unit
def test_highpass_l1_ignores_lowpass_offsets_but_scores_texture():
    """A smooth offset is invisible to the term; a chromosome-scale pattern is not."""
    g = torch.Generator().manual_seed(0)
    target = torch.randn(2, 1, 8, 32, 32, generator=g)
    # Same texture + a smooth ramp: high-pass residuals match -> ~0.
    ramp = torch.linspace(0, 1, 32).view(1, 1, 1, 1, 32).expand_as(target)
    assert highpass_l1(target + 5 * ramp, target, sigma=2.0) < 0.15
    # Blurred prediction (the L1 median failure mode) is charged for the missing detail.
    blurred = gaussian_blur3d(target, (1.0, 2.0, 2.0))
    assert highpass_l1(blurred, target, sigma=2.0) > 0.5


@pytest.mark.unit
def test_highpass_l1_weight_and_4d_inputs():
    """Weights re-normalise the mean and 4-D (N, Z, Y, X) inputs are accepted."""
    pred = torch.zeros(1, 4, 8, 8)
    target = torch.zeros(1, 4, 8, 8)
    target[0, :, 4, 4] = 1.0
    w_uniform = torch.ones_like(target)
    w_spot = torch.ones_like(target)
    w_spot[0, :, 4, 4] = 10.0
    base = highpass_l1(pred, target, w_uniform)
    assert torch.isclose(base, highpass_l1(pred, target))
    assert highpass_l1(pred, target, w_spot) > base  # emphasis on the textured voxel raises the term


@pytest.mark.unit
def test_patch_discriminator_and_hinge_losses():
    """The critic maps a (BF, FL) crop to a patch logit map; hinge losses have the right sign."""
    d = PatchDiscriminator3D(in_channels=2, base=4)
    x = torch.randn(2, 2, 16, 32, 32)
    logits = d(x)
    assert logits.shape[0] == 2 and logits.shape[1] == 1 and logits.dim() == 5
    real = torch.full_like(logits, 2.0)
    fake = torch.full_like(logits, -2.0)
    assert hinge_d_loss(real, fake).item() == pytest.approx(0.0)  # already separated -> no loss
    assert hinge_d_loss(fake, real).item() == pytest.approx(6.0)  # swapped -> penalised
    assert hinge_g_loss(fake) > hinge_g_loss(real)  # generator wants higher critic scores
