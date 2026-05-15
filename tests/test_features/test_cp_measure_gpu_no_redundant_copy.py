"""Regression test: GPU measurement kernels must not allocate a full-volume
copy when input dtype already matches.

The CP wrapper pre-converts masks to int32 and images to float32 before
handing them to the GPU measurement functions. Historically, the intensity
kernel then called ``masks_gpu.ravel().astype(cp.int32)`` (and the same for
pixels as float32), which triggered a full-volume copy on every call — a
~3.5 GB allocation for ~1 G-voxel scenes. On large scenes this caused
``OutOfMemoryError`` at ``measureobjectintensity.py:164``. The fix passes
``copy=False`` so that a no-op cast doesn't allocate.

This test fails if anyone re-introduces an unconditional full-volume copy.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from bfs2.features.cp_measure_gpu import measureobjectintensity as moi


@pytest.mark.gpu
def test_get_intensity_gpu_no_full_volume_astype_when_dtypes_match():
    """When masks are already int32 and pixels float32, the intensity
    kernel must not copy the full volume via .astype()."""
    rng = np.random.default_rng(0)
    shape = (8, 32, 32)
    masks_host = rng.integers(0, 5, size=shape, dtype=np.int32)
    pixels_host = rng.random(shape, dtype=np.float32)

    masks_gpu = cp.asarray(masks_host)
    pixels_gpu = cp.asarray(pixels_host)
    voxel_count = masks_gpu.size

    original_astype = cp.ndarray.astype
    full_volume_calls: list[tuple] = []

    def spy(self, dtype, *args, **kwargs):
        # Run the real call first; a no-op cast (copy=False + matching dtype)
        # returns the same buffer, so pointer equality — not mere invocation —
        # is what actually tells us an allocation happened.
        out = original_astype(self, dtype, *args, **kwargs)
        if self.size == voxel_count and out.size == self.size and out.data.ptr != self.data.ptr:
            full_volume_calls.append((self.shape, str(self.dtype), str(out.dtype), kwargs.get("copy", True)))
        return out

    with patch.object(cp.ndarray, "astype", spy):
        result = moi.get_intensity_gpu(masks_gpu, pixels_gpu, use_gpu=True)

    assert result, "intensity kernel returned no features"
    assert not full_volume_calls, (
        "get_intensity_gpu allocated a full-volume copy via .astype() "
        f"(calls: {full_volume_calls}); this reintroduces the OOM regression."
    )
