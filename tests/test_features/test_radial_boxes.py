"""Radial distribution boxes come from one foreground pass, not a full-volume compare per object.

``_radial_distribution_nd`` compared the whole label image with each label and ran
``any()`` over it per object (O(objects x voxels)) just to find the object's box. The
boxes are now computed for every label at once; they must be the boxes the per-object
code found, so every radial feature stays bit-identical.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cp_measure")
from scipy import ndimage  # noqa: E402

import bfs2.features.cp_measure_gpu.measureobjectintensitydistribution as mod  # noqa: E402


def _object_slices_reference(mask, xp):
    """The removed per-object box finder, verbatim."""
    bounds = []
    for axis in range(mask.ndim):
        other = tuple(i for i in range(mask.ndim) if i != axis)
        present = xp.asnumpy(mask.any(axis=other)) if xp is not np else mask.any(axis=other)
        indices = np.flatnonzero(present)
        bounds.append(slice(max(int(indices[0]) - 1, 0), min(int(indices[-1]) + 2, mask.shape[axis])))
    return tuple(bounds)


def _reference_boxes(labels, unique_labels, xp):
    return [_object_slices_reference(labels == lab, xp) for lab in unique_labels]


def _labels(shape, seed, n=30):
    rng = np.random.default_rng(seed)
    lab = np.zeros(shape, dtype=np.int32)
    for k in range(1, n + 1):
        centre = [int(rng.integers(0, s)) for s in shape]
        box = tuple(slice(max(c - 3, 0), c + 3) for c in centre)
        lab[box] = 7 * k  # sparse ids; objects overlap, touch and hit every border
    return lab


SHAPES = {"2D": (40, 44), "3D": (12, 30, 34), "single plane 3D": (1, 30, 34)}


@pytest.mark.unit
@pytest.mark.parametrize("name", list(SHAPES))
def test_label_boxes_equal_the_per_object_boxes(name):
    """Test that every grown, clipped box equals what the per-object scan found."""
    lab = _labels(SHAPES[name], seed=1)
    unique = np.unique(lab)
    unique = unique[unique > 0]
    assert mod._label_boxes(lab, unique, np) == _reference_boxes(lab, unique, np)


@pytest.mark.unit
@pytest.mark.parametrize("name", ["2D", "3D"])
@pytest.mark.parametrize("scaled", [True, False])
def test_radial_features_are_bit_identical(name, scaled, monkeypatch):
    """Test that the radial features equal those computed with the per-object boxes."""
    lab = _labels(SHAPES[name], seed=2, n=12)
    pixels = np.random.default_rng(3).random(lab.shape).astype(np.float32)
    new = mod._radial_distribution_nd(lab, pixels, scaled, 4, 30, np, ndimage)
    monkeypatch.setattr(mod, "_label_boxes", _reference_boxes)
    old = mod._radial_distribution_nd(lab, pixels, scaled, 4, 30, np, ndimage)
    assert list(new) == list(old) and new
    for key in old:
        assert np.array_equal(new[key].view(np.uint64), old[key].view(np.uint64)), key
