"""The feature RAM guard must not undercount what a timepoint's worker really holds.

``process_timepoint`` reduces a timepoint one z-slab at a time, so its host peak scales
with the slab (and the mask's runs and labels), not the volume. ``estimate_tp_bytes``
samples a few slabs of the probe mask -- it must not load a 100 Gvox volume to size it --
and the in-flight cap divides the RAM budget by that estimate.
"""

from __future__ import annotations

import sys
import tracemalloc

import numpy as np
import pytest

pytest.importorskip("pandas")
tifffile = pytest.importorskip("tifffile")

METRICS = ["voxels", "int_mean", "int_std", "min", "max", "centroid", "bbox"]


def _write_timepoint(root, *, fg_fraction, mask_dtype, n_channels, shape=(16, 192, 192)):
    """Scattered foreground (one run per voxel at worst) with labels in blocks of 500."""
    rng = np.random.default_rng(7)
    voxels = int(np.prod(shape))
    flat = np.zeros(voxels, dtype=mask_dtype)
    n_fg = int(fg_fraction * voxels)
    where = np.sort(rng.choice(voxels, n_fg, replace=False))
    flat[where] = (np.arange(n_fg) // 500 + 1).astype(mask_dtype) * 3
    tifffile.imwrite(root / "x_T0000_cp_masks.tif", flat.reshape(shape))
    for c in range(n_channels):
        tifffile.imwrite(root / f"x_C{c}_T0000.tif", rng.integers(0, 4000, shape).astype(np.uint16))
    return voxels


def _measured_peak(root, *, gpu, n_channels, slab_voxels, norm="none"):
    from bfs2.features.measurement_pipeline import process_timepoint

    tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        df = process_timepoint(
            0,
            (str(root), "*.tif", norm, 1.0, 99.0),
            (str(root), "*_cp_masks*.tif"),
            list(range(n_channels)),
            METRICS,
            gpu,
            2,
            None,
            False,
            slab_voxels=slab_voxels,
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert df is not None and len(df) > 0
    return peak


def _stub_device_reductions(monkeypatch):
    """The GPU path's host side: the reduction runs on the device, so it is stubbed out.

    ``cupy`` resolves to NumPy, so the staged upload arrays still exist on the host and
    are counted, as they are in the real GPU path.
    """
    import bfs2.features.measurement_pipeline as mp
    import bfs2.features.slab_reductions as sr

    class DeviceStub(sr.GpuStyleReducer):
        def add_slab(self, *args, **kwargs):
            pass

        def finish(self, gid_of_rank):
            return {"gpu_voxels": np.zeros(len(gid_of_rank), np.int64)}

    monkeypatch.setattr(mp, "_init_cupy", lambda: None)
    monkeypatch.setattr(mp, "_CUPY_AVAILABLE", True)
    monkeypatch.setitem(sys.modules, "cupy", np)
    monkeypatch.setattr(sr, "GpuStyleReducer", DeviceStub)


@pytest.mark.unit
@pytest.mark.parametrize("gpu", [False, True])
@pytest.mark.parametrize(
    ("fg_fraction", "mask_dtype", "n_channels", "slab_planes"),
    [
        (0.3, np.uint16, 1, 4),
        (1.0, np.uint16, 1, 16),
        (0.3, np.uint32, 3, 16),
        (1.0, np.uint32, 3, 4),
    ],
)
def test_estimate_covers_the_measured_worker_peak(
    tmp_path, monkeypatch, gpu, fg_fraction, mask_dtype, n_channels, slab_planes
):
    """Test that the per-timepoint estimate is at least the real peak, and not absurdly above it."""
    from bfs2.features.batch_processor import estimate_tp_bytes

    if gpu:
        _stub_device_reductions(monkeypatch)
    _write_timepoint(tmp_path, fg_fraction=fg_fraction, mask_dtype=mask_dtype, n_channels=n_channels)
    slab_voxels = slab_planes * 192 * 192
    peak = _measured_peak(tmp_path, gpu=gpu, n_channels=n_channels, slab_voxels=slab_voxels)

    estimate = estimate_tp_bytes(
        (str(tmp_path), "*.tif", "none", 1.0, 99.0),
        (str(tmp_path), "*_cp_masks*.tif"),
        0,
        0,
        gpu=gpu,
        n_channels=n_channels,
        slab_voxels=slab_voxels,
    )
    assert estimate >= peak, f"estimate {estimate / 2**20:.1f} MiB < measured peak {peak / 2**20:.1f} MiB"
    assert estimate <= 3 * peak, f"estimate {estimate / 2**20:.1f} MiB > 3x peak {peak / 2**20:.1f} MiB"


@pytest.mark.unit
@pytest.mark.parametrize("norm", ["minmax", "percentile"])
def test_estimate_counts_channels_that_are_held_whole(tmp_path, norm):
    """Test that channels min/max or percentile normalisation loads whole are counted whole, not as slabs."""
    from bfs2.features.batch_processor import estimate_tp_bytes

    _write_timepoint(tmp_path, fg_fraction=0.3, mask_dtype=np.uint16, n_channels=3, shape=(32, 192, 192))
    slab_voxels = 4 * 192 * 192
    peak = _measured_peak(tmp_path, gpu=False, n_channels=3, slab_voxels=slab_voxels, norm=norm)
    estimate = estimate_tp_bytes(
        (str(tmp_path), "*.tif", norm, 1.0, 99.0),
        (str(tmp_path), "*_cp_masks*.tif"),
        0,
        0,
        gpu=False,
        n_channels=3,
        slab_voxels=slab_voxels,
    )
    assert estimate >= peak, f"estimate {estimate / 2**20:.1f} MiB < measured peak {peak / 2**20:.1f} MiB"


@pytest.mark.unit
def test_worker_peak_scales_with_the_slab_not_the_volume(tmp_path):
    """Test that a quarter-volume slab cuts the worker's peak well below the whole-volume peak.

    The whole-volume worker held the mask, its int32 relabel and every float32 channel
    for the full stack at once, which capped a timepoint at roughly 1-2 Gvox.
    """
    _write_timepoint(tmp_path, fg_fraction=0.3, mask_dtype=np.uint16, n_channels=2, shape=(32, 192, 192))
    whole = _measured_peak(tmp_path, gpu=False, n_channels=2, slab_voxels=32 * 192 * 192)
    quarter = _measured_peak(tmp_path, gpu=False, n_channels=2, slab_voxels=8 * 192 * 192)
    assert quarter < 0.4 * whole, f"slab peak {quarter / 2**20:.1f} MiB vs whole {whole / 2**20:.1f} MiB"


@pytest.mark.unit
def test_default_call_covers_the_gpu_worker_peak(tmp_path, monkeypatch):
    """Test that the positional call (GPU, one channel, default slab) is not an undercount."""
    from bfs2.features.batch_processor import estimate_tp_bytes
    from bfs2.features.slab_reductions import DEFAULT_SLAB_VOXELS

    _stub_device_reductions(monkeypatch)
    _write_timepoint(tmp_path, fg_fraction=0.3, mask_dtype=np.uint16, n_channels=1)
    peak = _measured_peak(tmp_path, gpu=True, n_channels=1, slab_voxels=DEFAULT_SLAB_VOXELS)
    estimate = estimate_tp_bytes((str(tmp_path), "*.tif", "none", 1.0, 99.0), (str(tmp_path), "*_cp_masks*.tif"), 0, 0)
    assert estimate >= peak


@pytest.mark.unit
def test_cpu_path_is_sized_above_the_gpu_path():
    """Test that the model charges the CPU path for its per-foreground-voxel temporaries."""
    from bfs2.features.batch_processor import _streamed_host_peak_bytes

    kw = {"mask_itemsize": 2, "fg_fraction": 0.5, "run_fraction": 0.01, "n_channels": 1, "n_labels": 0}
    gpu = _streamed_host_peak_bytes(gpu=True, slab_voxels=1 << 20, **kw)
    cpu = _streamed_host_peak_bytes(gpu=False, slab_voxels=1 << 20, **kw)
    assert cpu > gpu + 10 * (1 << 20)


@pytest.mark.unit
def test_model_grows_with_channels_runs_and_labels():
    """Test that each channel, each run and each label adds host memory."""
    from bfs2.features.batch_processor import _streamed_host_peak_bytes

    def peak(n_channels=1, run_fraction=0.01, n_labels=0):
        return _streamed_host_peak_bytes(
            gpu=True,
            mask_itemsize=2,
            fg_fraction=0.3,
            run_fraction=run_fraction,
            n_channels=n_channels,
            slab_voxels=1 << 20,
            n_labels=n_labels,
        )

    base = peak()
    assert peak(n_channels=3) > base + 15 * (1 << 20)
    assert peak(run_fraction=0.5) > base + 15 * (1 << 20)
    assert peak(n_labels=1_000_000) > base + 200 * 10**6


@pytest.mark.unit
def test_estimate_reads_only_sampled_slabs(tmp_path, monkeypatch):
    """Test that sizing a timepoint never reads the whole mask (it would not fit at 100 Gvox)."""
    from bfs2.features import batch_processor as bp
    from bfs2.features.image_readers import TiffZSlabSource

    _write_timepoint(tmp_path, fg_fraction=0.3, mask_dtype=np.uint16, n_channels=1, shape=(40, 64, 64))
    reads = []
    real_read = TiffZSlabSource.read

    def spy(self, z0, z1):
        reads.append(z1 - z0)
        return real_read(self, z0, z1)

    monkeypatch.setattr(TiffZSlabSource, "read", spy)
    bp.estimate_tp_bytes(
        (str(tmp_path), "*.tif", "none", 1.0, 99.0), (str(tmp_path), "*_cp_masks*.tif"), 0, 0, slab_voxels=64 * 64
    )
    assert len(reads) == 8 and sum(reads) == 8  # 8 of 40 one-plane slabs
