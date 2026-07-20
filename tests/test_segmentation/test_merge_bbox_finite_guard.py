"""Phase 1 / Workstream 1A segmentation remediation test.

Covers finding S3: the invalid-bbox guard in ``detect_merged_nuclei_gpu`` cast
bbox bounds to int before comparing against ``np.inf``. Casting ±inf to int
produces a garbage integer, so empty-object sentinels were never skipped. The
fix checks finiteness on the raw float bounds first.

The detection function itself is GPU-only (CuPy); the finiteness guard is
extracted into ``_bbox_z_bounds_finite`` so it can be validated on CPU.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from bfs2.segmentation.merge_detection import _bbox_z_bounds_finite


@pytest.mark.unit
def test_finite_bounds_accepted():
    assert _bbox_z_bounds_finite(np.float32(5.0), np.float32(9.0)) is True


@pytest.mark.unit
def test_infinite_sentinel_bounds_rejected():
    # Empty-object label keeps +inf (z_min) / -inf (z_max).
    assert _bbox_z_bounds_finite(np.float32(np.inf), np.float32(-np.inf)) is False
    assert _bbox_z_bounds_finite(np.float32(np.inf), np.float32(9.0)) is False
    assert _bbox_z_bounds_finite(np.float32(5.0), np.float32(-np.inf)) is False


@pytest.mark.unit
def test_old_int_cast_guard_was_broken():
    """Documents why the cast-then-compare guard failed: the int cast destroys
    the inf sentinel, so the new finiteness check is required."""
    z_min_f = np.array([np.inf, 5.0], dtype=np.float32)
    z_max_f = np.array([-np.inf, 9.0], dtype=np.float32)

    z_min_int = z_min_f.astype(int)
    z_max_int = z_max_f.astype(int)

    # The buggy guard `z_min == np.inf` never fires on the cast value.
    assert not (z_min_int[0] == np.inf)
    assert not (z_max_int[0] == -np.inf)

    # The fixed guard correctly rejects the empty-object label and keeps the
    # valid one.
    assert _bbox_z_bounds_finite(z_min_f[0], z_max_f[0]) is False
    assert _bbox_z_bounds_finite(z_min_f[1], z_max_f[1]) is True
