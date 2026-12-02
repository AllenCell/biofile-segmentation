"""Unit tests for neighbour-masked Cellpose training flows (bfs2/training/flows.py)."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from bfs2.training.flows import labels_to_training_flows, masks_to_flows_2d

NITER = 80


def _touching_masks() -> np.ndarray:
    """Tessellated nuclei of mixed size, most sharing an edge with a neighbour, plus one isolated."""
    rng = np.random.default_rng(0)
    L = 64
    seeds = rng.uniform(4, L - 4, size=(12, 2))
    yy, xx = np.mgrid[:L, :L]
    d2 = (yy[..., None] - seeds[:, 0]) ** 2 + (xx[..., None] - seeds[:, 1]) ** 2
    masks = d2.argmin(-1) + 1
    masks[np.sqrt(d2.min(-1)) > 9] = 0
    masks[:2] = masks[-2:] = 0
    masks[:, :2] = masks[:, -2:] = 0
    return masks


def _contact_pixels(masks: np.ndarray) -> np.ndarray:
    """Foreground pixels with a 4-neighbour in a DIFFERENT nucleus."""
    contact = np.zeros(masks.shape, dtype=bool)
    for axis in (0, 1):
        for shift in (1, -1):
            nb = np.roll(masks, shift, axis=axis)
            contact |= (masks > 0) & (nb > 0) & (nb != masks)
    return contact


@pytest.mark.unit
def test_masks_to_flows_2d_touching_nuclei_match_each_nucleus_alone():
    """Test that a nucleus's flows do not depend on the nuclei touching it (cellpose#1486)."""
    masks = _touching_masks()
    assert _contact_pixels(masks).sum() > 50  # the fixture really does have shared edges

    flows = masks_to_flows_2d(masks, niter=NITER)
    for i in range(1, masks.max() + 1):
        alone = masks_to_flows_2d((masks == i).astype(np.int64), niter=NITER)
        np.testing.assert_allclose(flows[:, masks == i], alone[:, masks == i], atol=1e-12)


@pytest.mark.unit
def test_masks_to_flows_2d_unit_vectors_inside_zero_outside():
    """Test that flows are unit length on every mask pixel and zero on background."""
    masks = _touching_masks()
    flows = masks_to_flows_2d(masks)
    norms = np.linalg.norm(flows, axis=0)
    np.testing.assert_allclose(norms[masks > 0], 1.0, atol=1e-9)
    assert not flows[:, masks == 0].any()


@pytest.mark.unit
def test_masks_to_flows_2d_points_toward_the_centre():
    """Test that a disc's flow on its rim points inward, toward its diffusion source."""
    yy, xx = np.mgrid[:31, :31]
    masks = ((yy - 15) ** 2 + (xx - 15) ** 2 <= 100).astype(np.int64)
    flows = masks_to_flows_2d(masks)
    assert flows[0, 6, 15] > 0.9  # top rim flows down (+y)
    assert flows[1, 15, 24] < -0.9  # right rim flows left (-x)


@pytest.mark.unit
def test_masks_to_flows_2d_empty_mask_returns_zeros():
    """Test that an image with no masks gets all-zero flows of the right shape."""
    flows = masks_to_flows_2d(np.zeros((8, 9), dtype=np.uint16))
    assert flows.shape == (2, 8, 9)
    assert not flows.any()


@pytest.mark.unit
def test_masks_to_flows_2d_label_gaps_match_sequential_labels():
    """Test that non-sequential labels ({1, 3}) give the same flows as their renumbered form."""
    masks = np.zeros((20, 20), dtype=np.int64)
    masks[2:8, 2:8] = 1
    masks[10:18, 10:18] = 3
    sequential = np.where(masks == 3, 2, masks)
    np.testing.assert_array_equal(masks_to_flows_2d(masks), masks_to_flows_2d(sequential))


@pytest.mark.unit
def test_labels_to_training_flows_builds_precomputed_layout():
    """Test that each label becomes [labels 1..N, foreground, dy, dx] float32."""
    label = np.zeros((20, 20), dtype=np.uint16)
    label[2:8, 2:8] = 7
    label[10:18, 10:18] = 300
    (out,) = labels_to_training_flows([label])

    assert out.shape == (4, 20, 20)
    assert out.dtype == np.float32
    assert sorted(np.unique(out[0])) == [0, 1, 2]  # renumbered to 1..N, as Cellpose also does
    np.testing.assert_array_equal(out[1], label > 0)
    np.testing.assert_allclose(out[2:], masks_to_flows_2d(out[0].astype(np.int64)), atol=1e-6)


@pytest.mark.unit
def test_labels_to_training_flows_rejects_non_2d_labels():
    """Test that a 3-D label volume is refused with the offending index and shape."""
    with pytest.raises(ValueError, match=r"label 1 has shape \(2, 4, 4\)"):
        labels_to_training_flows([np.zeros((4, 4)), np.zeros((2, 4, 4))])


class _FakeTensor(np.ndarray):
    def to(self, device):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


@pytest.mark.unit
def test_masks_to_flows_2d_device_path_matches_numpy_path(monkeypatch):
    """Test that the torch-device branch builds the same flows as the NumPy branch."""
    fake_torch = types.SimpleNamespace(
        float32=np.float32,
        float64=np.float64,
        zeros=lambda n, dtype, device: np.zeros(n, dtype=dtype).view(_FakeTensor),
        from_numpy=lambda a: a.view(_FakeTensor),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    masks = _touching_masks()
    on_device = masks_to_flows_2d(masks, device=types.SimpleNamespace(type="cuda"), niter=NITER)
    np.testing.assert_allclose(on_device, masks_to_flows_2d(masks, niter=NITER), atol=1e-12)


@pytest.mark.unit
def test_masks_to_flows_2d_real_torch_matches_numpy():
    """Test the real torch path against the NumPy path (skipped where torch is absent, e.g. CI)."""
    torch = pytest.importorskip("torch")
    masks = _touching_masks()
    on_torch = masks_to_flows_2d(masks, device=torch.device("cpu"), niter=NITER)
    np.testing.assert_allclose(on_torch, masks_to_flows_2d(masks, niter=NITER), atol=1e-12)


@pytest.mark.unit
def test_masks_to_flows_2d_matches_cellpose_except_at_contacts():
    """Test parity with Cellpose's own targets away from contacts, and that Cellpose still leaks at them.

    If the second assertion starts failing, the pinned Cellpose has fixed MouseLand/cellpose#1486
    and bfs2/training/flows.py can be deleted in favour of letting train_seg compute flows.
    """
    torch = pytest.importorskip("torch")
    dynamics = pytest.importorskip("cellpose.dynamics")
    masks = _touching_masks()
    ours = masks_to_flows_2d(masks, niter=NITER)
    theirs = dynamics.masks_to_flows_gpu(masks, device=torch.device("cpu"), niter=NITER)[0]

    contact = _contact_pixels(masks)
    np.testing.assert_allclose(ours[:, ~contact], theirs[:, ~contact], atol=1e-9)
    assert np.abs(ours[:, contact] - theirs[:, contact]).max() > 0.5
