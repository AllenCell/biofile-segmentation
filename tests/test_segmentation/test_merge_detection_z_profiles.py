"""Tests for the (label, z) z-profile encoding in merge_detection.

Issue 1: the bincount/reshape used key_base = Z + 1 while reshaping to
(max_label + 1, Z), which raised a ValueError that was swallowed and silently
disabled merge detection. These tests run the GPU function ``_batch_z_profiles``
on a CPU (numpy-backed) cupy shim and assert the reshape succeeds with the
correct shape and values.
"""

import sys
import types

import numpy as np
import pytest
import scipy.ndimage as _scipy_ndimage


def _install_fake_cupy(monkeypatch):
    """Install numpy-backed fakes for ``cupy`` and ``cupyx.scipy.ndimage``.

    ``_batch_z_profiles`` only uses a small subset of the cupy API (ravel,
    nonzero, bincount, reshape, where, astype, dtypes) plus
    ``gaussian_filter1d``, all of which numpy/scipy provide identically.
    """
    fake_cupy = types.ModuleType("cupy")
    for attr in ("int64", "int32", "float32", "ravel", "nonzero", "bincount", "where", "asarray"):
        setattr(fake_cupy, attr, getattr(np, attr))

    fake_ndimage = types.ModuleType("cupyx.scipy.ndimage")
    fake_ndimage.gaussian_filter1d = _scipy_ndimage.gaussian_filter1d

    fake_cupyx = types.ModuleType("cupyx")
    fake_cupyx_scipy = types.ModuleType("cupyx.scipy")

    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    monkeypatch.setitem(sys.modules, "cupyx", fake_cupyx)
    monkeypatch.setitem(sys.modules, "cupyx.scipy", fake_cupyx_scipy)
    monkeypatch.setitem(sys.modules, "cupyx.scipy.ndimage", fake_ndimage)


@pytest.mark.unit
def test_batch_z_profiles_reshape_succeeds_with_correct_shape(monkeypatch):
    """Test that _batch_z_profiles returns profiles shaped (max_label+1, Z)."""
    _install_fake_cupy(monkeypatch)
    from bfs2.segmentation.merge_detection import _batch_z_profiles

    Z, Y, X = 5, 4, 4
    mask = np.zeros((Z, Y, X), dtype=np.int64)
    volume = np.zeros((Z, Y, X), dtype=np.float32)
    # Label 1 present in z=0..2, label 2 present in z=3..4
    mask[0:3, 0:2, 0:2] = 1
    mask[3:5, 2:4, 2:4] = 2
    volume[mask == 1] = 10.0
    volume[mask == 2] = 20.0
    max_label = 2

    z_profiles, z_profiles_smooth = _batch_z_profiles(volume, mask, max_label)

    assert z_profiles.shape == (max_label + 1, Z)
    assert z_profiles_smooth.shape == (max_label + 1, Z)


@pytest.mark.unit
def test_batch_z_profiles_mean_values_match_per_slice(monkeypatch):
    """Test that the per-(label, z) means land in the right Z columns."""
    _install_fake_cupy(monkeypatch)
    from bfs2.segmentation.merge_detection import _batch_z_profiles

    Z, Y, X = 4, 3, 3
    mask = np.zeros((Z, Y, X), dtype=np.int64)
    volume = np.zeros((Z, Y, X), dtype=np.float32)
    # Label 1 only in slice z=1, intensity 7; label 1 only in slice z=2, intensity 3
    mask[1, 0:2, 0:2] = 1
    volume[1, 0:2, 0:2] = 7.0
    mask[2, 0:1, 0:1] = 1
    volume[2, 0:1, 0:1] = 3.0
    max_label = 1

    z_profiles, _ = _batch_z_profiles(volume, mask, max_label)

    # Label 1 mean intensity should be 7 at z=1, 3 at z=2, 0 elsewhere
    assert z_profiles[1, 0] == pytest.approx(0.0)
    assert z_profiles[1, 1] == pytest.approx(7.0)
    assert z_profiles[1, 2] == pytest.approx(3.0)
    assert z_profiles[1, 3] == pytest.approx(0.0)


@pytest.mark.unit
def test_batch_z_profiles_empty_mask_returns_none(monkeypatch):
    """Test that an all-background mask returns (None, None)."""
    _install_fake_cupy(monkeypatch)
    from bfs2.segmentation.merge_detection import _batch_z_profiles

    mask = np.zeros((3, 4, 4), dtype=np.int64)
    volume = np.zeros((3, 4, 4), dtype=np.float32)

    z_profiles, z_profiles_smooth = _batch_z_profiles(volume, mask, max_label=0)

    assert z_profiles is None
    assert z_profiles_smooth is None
