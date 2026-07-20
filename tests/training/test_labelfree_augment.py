"""Unit tests for on-GPU label-free augmentation (CPU tensors, fixed Generator)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from bfs2.training.labelfree_augment import augment_batch


def _gen(seed: int = 0) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    return g


@pytest.mark.unit
def test_augment_batch_preserves_shapes() -> None:
    """Test that augment_batch preserves (B,1,Z,Y,X) shapes for x and y."""
    x = torch.randn(2, 1, 4, 6, 6, generator=_gen(1))
    y = torch.randn(2, 1, 4, 6, 6, generator=_gen(2))
    xa, ya = augment_batch(x, y, gen=_gen(3))
    assert xa.shape == x.shape
    assert ya.shape == y.shape


@pytest.mark.unit
def test_augment_batch_spatial_applied_to_both() -> None:
    """Test that spatial flips/rot apply identically to x and y."""
    # x == y so any spatial transform keeps them equal; intensity augs (x-only)
    # are disabled here to isolate the spatial path.
    base = torch.randn(1, 1, 3, 5, 7, generator=_gen(4))
    x = base.clone()
    y = base.clone()
    xa, ya = augment_batch(
        x,
        y,
        gen=_gen(5),
        flip=True,
        rot90=True,
        gamma=None,
        noise_std=0.0,
        intensity_shift=0.0,
    )
    assert torch.equal(xa, ya)


@pytest.mark.unit
def test_augment_batch_weight_tracks_target_spatial() -> None:
    """The weight tile must get the SAME flip/rot90 as y (else l1_boundary is misaligned)."""
    # weight == y so if they receive identical spatial transforms they stay equal; use rrow-ramp
    # values (distinct under flips/rot) and disable intensity augs (x-only).
    y = torch.arange(3 * 5 * 7, dtype=torch.float32).reshape(1, 1, 3, 5, 7)
    x = torch.randn(1, 1, 3, 5, 7, generator=_gen(4))
    w = y.clone()
    out = augment_batch(
        x, y, gen=_gen(11), flip=True, rot90=True, gamma=None, noise_std=0.0, intensity_shift=0.0, weight=w
    )
    assert len(out) == 3
    xa, ya, wa = out
    assert torch.equal(wa, ya)  # weight followed the target's spatial transform exactly
    assert wa.shape == ya.shape


@pytest.mark.unit
def test_augment_batch_mask_tracks_target_spatial() -> None:
    """The gold-mask foreground tile gets the SAME flip/rot90 as y (mask-gate alignment)."""
    y = torch.arange(3 * 5 * 7, dtype=torch.float32).reshape(1, 1, 3, 5, 7)
    x = torch.randn(1, 1, 3, 5, 7, generator=_gen(4))
    m = y.clone()
    out = augment_batch(
        x, y, gen=_gen(11), flip=True, rot90=True, gamma=None, noise_std=0.0, intensity_shift=0.0, mask=m
    )
    assert len(out) == 4  # (x, y, weight=None, mask)
    xa, ya, wa, ma = out
    assert wa is None  # weight was not supplied
    assert torch.equal(ma, ya)  # mask followed the target's spatial transform exactly


@pytest.mark.unit
def test_augment_batch_weight_and_mask_both_returned() -> None:
    """Passing both weight and mask returns a 4-tuple with both spatially aligned to y."""
    y = torch.arange(2 * 4 * 4, dtype=torch.float32).reshape(1, 1, 2, 4, 4)
    x = torch.randn(1, 1, 2, 4, 4, generator=_gen(4))
    out = augment_batch(
        x, y, gen=_gen(7), flip=True, rot90=True, gamma=None, noise_std=0.0, weight=y.clone(), mask=y.clone()
    )
    assert len(out) == 4
    _xa, ya, wa, ma = out
    assert torch.equal(wa, ya) and torch.equal(ma, ya)


@pytest.mark.unit
def test_augment_batch_intensity_leaves_target_unchanged() -> None:
    """Test that intensity augs modify x only and leave y unchanged."""
    base = torch.randn(2, 1, 4, 6, 6, generator=_gen(6))
    x = base.clone()
    y = base.clone()
    # No spatial augs (so y can only change via the forbidden intensity path).
    xa, ya = augment_batch(
        x,
        y,
        gen=_gen(7),
        flip=False,
        rot90=False,
        gamma=(0.9, 1.5),
        noise_std=0.1,
        intensity_shift=0.2,
    )
    assert torch.equal(ya, base)
    assert not torch.equal(xa, base)


@pytest.mark.unit
def test_augment_batch_identity_when_all_off() -> None:
    """Test that augment_batch is identity when every augmentation is disabled."""
    x = torch.randn(2, 1, 4, 6, 6, generator=_gen(8))
    y = torch.randn(2, 1, 4, 6, 6, generator=_gen(9))
    xa, ya = augment_batch(
        x,
        y,
        gen=_gen(10),
        flip=False,
        rot90=False,
        gamma=None,
        noise_std=0.0,
        intensity_shift=0.0,
    )
    assert torch.equal(xa, x)
    assert torch.equal(ya, y)


@pytest.mark.unit
def test_augment_batch_gamma_sign_preserving() -> None:
    """Test that sign-preserving gamma keeps voxel signs and produces no NaNs."""
    x = torch.randn(1, 1, 2, 4, 4, generator=_gen(11))
    y = x.clone()
    xa, _ = augment_batch(
        x,
        y,
        gen=_gen(12),
        flip=False,
        rot90=False,
        gamma=(0.9, 1.5),
        noise_std=0.0,
        intensity_shift=0.0,
    )
    assert not torch.isnan(xa).any()
    assert torch.equal(torch.sign(xa), torch.sign(x))


@pytest.mark.unit
def test_augment_batch_deterministic_with_fixed_generator() -> None:
    """Test that identical seeds produce identical augmented output."""
    x = torch.randn(2, 1, 4, 6, 6, generator=_gen(13))
    y = torch.randn(2, 1, 4, 6, 6, generator=_gen(14))
    xa1, ya1 = augment_batch(x.clone(), y.clone(), gen=_gen(99))
    xa2, ya2 = augment_batch(x.clone(), y.clone(), gen=_gen(99))
    assert torch.equal(xa1, xa2)
    assert torch.equal(ya1, ya2)
