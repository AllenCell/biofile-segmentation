"""N05 — size the black-reference crop from the TIFF header, not a full decode."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

from bfs2.preprocessing.black_reference import _raw_yx_shape

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("shape", [(6, 5), (4, 6, 5), (2, 4, 6, 5), (1, 6, 5)])
def test_raw_yx_shape_matches_a_full_decode(tmp_path, shape):
    """Test that the header shape equals ``imread(...).shape[-2:]`` for every layout."""
    path = tmp_path / "raw.tif"
    tifffile.imwrite(str(path), np.arange(int(np.prod(shape)), dtype=np.uint16).reshape(shape))

    decoded = tifffile.imread(str(path))
    assert _raw_yx_shape(path) == (decoded.shape[-2], decoded.shape[-1])


def test_raw_yx_shape_accepts_a_str_path(tmp_path):
    """Test that the helper takes the str paths the caller actually holds."""
    path = tmp_path / "raw.tif"
    tifffile.imwrite(str(path), np.zeros((3, 7, 9), dtype=np.uint16))

    assert _raw_yx_shape(str(path)) == (7, 9)


def test_raw_yx_shape_does_not_decode_pixels(tmp_path, monkeypatch):
    """Test that no full decode happens — the entire point of the change."""
    import bfs2.preprocessing.black_reference as mod

    path = tmp_path / "raw.tif"
    tifffile.imwrite(str(path), np.zeros((8, 12, 16), dtype=np.uint16))

    def boom(*a, **k):
        raise AssertionError("tifffile.imread must not be called to read a shape")

    monkeypatch.setattr(mod.tifffile, "imread", boom)
    assert _raw_yx_shape(path) == (12, 16)


def test_raw_yx_shape_rejects_a_1d_series(tmp_path):
    """Test that a degenerate file raises an actionable error."""
    path = tmp_path / "flat.tif"
    tifffile.imwrite(str(path), np.zeros((5,), dtype=np.uint16))

    with pytest.raises(ValueError, match="2D image or a"):
        _raw_yx_shape(path)
