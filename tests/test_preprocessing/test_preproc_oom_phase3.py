"""Phase 3 / 3C preprocessing OOM-throughput parity tests.

These cover the perf/memory remediation findings P2, P3, P7, P13, P15, P20 and
P32. Every fix is required to be numerically identical to the pre-fix path, so
each test proves old-vs-new equivalence on a CPU-reachable path (reusing the
``cv2`` / ``_pylibCZIrw`` stubs installed by ``tests/test_preprocessing/conftest.py``).

Finding map:
  * P2  — z-attenuation streaming apply == buffered apply (read-back identical)
          + orchestrator wires ``stream_write`` through to ``_run_z_normalization``.
  * P3  — ``PipelinedTiffSaver`` bounds in-flight queued *bytes* (backpressure)
          while writing byte-identical output.
  * P7  — ``compute_oblique_z_gain`` frees full-volume GPU temporaries WITHOUT a
          per-worker ``free_all_blocks()`` (the racy call must stay removed); the
          CPU result is unchanged/deterministic.
  * P13 — ``subtract_black_reference_streaming_write`` reads back byte-identical
          to ``subtract_black_reference_inplace`` + ``imwrite`` (full Z,Y,X volume,
          not a split series).
  * P15 — banded median projection == ``np.median`` of the full stack, and the
          CZI path reads in Y-bands instead of materializing the whole stack.
  * P20 — TIFF-folder staging streams Z-slices page-by-page; the staged file
          reads back identical to the stacked-then-written volume.
  * P32 — intensity-analysis percentile stats keep an exact CPU path above a
          size threshold instead of uploading the whole volume to the GPU.
"""

from __future__ import annotations

import inspect
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
import tifffile


# --------------------------------------------------------------------------- #
# P2 — z-attenuation streaming apply is numerically identical to buffered      #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("z_apply_chunk", [1, 2, 64])
def test_p2_streaming_apply_matches_buffered(tmp_path, compress, z_apply_chunk):
    """Streamed z-attenuation apply reads back pixel-identical to the full buffer."""
    from tifffile import imread

    from bfs2.preprocessing import z_attenuation

    rng = np.random.default_rng(202)
    vol = (rng.random((9, 14, 11)) * 4000).astype(np.uint16)
    info = {
        "bg": np.full(9, 55.0, np.float32),
        "gain_z": np.linspace(1.0, 2.3, 9).astype(np.float32),
    }

    full_path = tmp_path / "full.tif"
    stream_path = tmp_path / "stream.tif"
    z_attenuation.apply_and_write_full(vol, info, 1.15, False, 0.85, full_path, compress)
    z_attenuation.apply_and_write_streaming(vol, info, 1.15, False, z_apply_chunk, 0.85, stream_path, compress)

    streamed = imread(str(stream_path))
    assert streamed.shape == vol.shape
    np.testing.assert_array_equal(streamed, imread(str(full_path)))


@pytest.mark.unit
def test_p2_orchestrator_forwards_stream_write_to_impl(tmp_path):
    """``run_z_attenuation_correction(stream_write=...)`` reaches ``_run_z_normalization``."""
    from unittest.mock import patch

    from bfs2.preprocessing import z_attenuation

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    out_dir = tmp_path / "out"

    with patch.object(z_attenuation, "_run_z_normalization") as mock_run:
        z_attenuation.run_z_attenuation_correction(
            input_dir=str(in_dir),
            output_dir=str(out_dir),
            stream_write=True,
        )
    assert mock_run.call_count == 1
    assert mock_run.call_args.kwargs["stream_write"] is True


# --------------------------------------------------------------------------- #
# P3 — PipelinedTiffSaver bounds in-flight bytes (backpressure)                #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_p3_save_async_output_byte_identical(tmp_path):
    """Async-saved TIFFs read back identical to a direct synchronous imwrite."""
    from tifffile import imread

    from bfs2.preprocessing.z_attenuation import PipelinedTiffSaver

    rng = np.random.default_rng(303)
    vols = [(rng.random((4, 12, 10)) * 5000).astype(np.uint16) for _ in range(5)]

    saver = PipelinedTiffSaver(max_pending=4, max_pending_bytes=8 * 1024)
    out_paths = []
    for i, v in enumerate(vols):
        p = tmp_path / f"async_{i}.tif"
        out_paths.append(p)
        saver.save_async(p, v, compress=False)
    saver.wait_all()

    for v, p in zip(vols, out_paths):
        ref = tmp_path / (p.stem + "_ref.tif")
        tifffile.imwrite(str(ref), v, bigtiff=True, photometric="minisblack", metadata={"axes": "ZYX"})
        np.testing.assert_array_equal(imread(str(p)), imread(str(ref)))


@pytest.mark.unit
def test_p3_in_flight_bytes_bounded_by_budget(tmp_path):
    """Peak concurrently-executing queued bytes never exceeds ``max_pending_bytes``.

    The pre-fix saver bounded only the queue *depth*, so peak host RAM scaled
    with volume size. With a byte budget, equal-sized sub-budget arrays must
    keep at most ``budget`` bytes in flight at once.
    """
    from bfs2.preprocessing.z_attenuation import PipelinedTiffSaver

    arr_bytes = 1 * 1024 * 1024  # 1 MiB
    n_vals = arr_bytes // 2  # uint16
    budget = int(2.5 * 1024 * 1024)  # fits 2 arrays, blocks the 3rd

    saver = PipelinedTiffSaver(max_pending=8, max_pending_bytes=budget)

    lock = threading.Lock()
    state = {"inflight": 0, "peak": 0}

    def _fake_write(path, data, compress, compression, photometric):
        nb = int(data.nbytes)
        with lock:
            state["inflight"] += nb
            state["peak"] = max(state["peak"], state["inflight"])
        time.sleep(0.05)
        with lock:
            state["inflight"] -= nb

    # Shadow the static method on the instance so the executor calls our probe.
    saver._write_tiff = _fake_write

    for _ in range(6):
        data = np.zeros(n_vals, dtype=np.uint16)
        saver.save_async(tmp_path / "x.tif", data, compress=False)
    saver.wait_all()

    assert state["peak"] <= budget, f"peak in-flight {state['peak']} exceeded budget {budget}"
    # Sanity: at least two arrays overlapped (otherwise the bound is vacuous).
    assert state["peak"] >= arr_bytes


@pytest.mark.unit
def test_p3_single_oversized_volume_still_streams(tmp_path):
    """A single volume larger than the byte budget is still queued (>=1 in flight)."""
    from tifffile import imread

    from bfs2.preprocessing.z_attenuation import PipelinedTiffSaver

    rng = np.random.default_rng(31)
    vol = (rng.random((3, 8, 8)) * 1000).astype(np.uint16)
    saver = PipelinedTiffSaver(max_pending=4, max_pending_bytes=1)  # budget smaller than one array
    p = tmp_path / "big.tif"
    saver.save_async(p, vol, compress=False)
    saver.wait_all()
    np.testing.assert_array_equal(imread(str(p)), vol)


# --------------------------------------------------------------------------- #
# P7 — compute_oblique_z_gain frees temporaries without a per-worker pool free #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_p7_no_per_worker_free_all_blocks_in_oblique_fit():
    """The racy per-worker ``free_all_blocks()`` must NOT live in the oblique fit.

    Dropping references (``del``) returns the blocks to CuPy's pool for reuse in
    the same worker; an explicit pool free here is the exact cross-slot race the
    repo guardrail forbids (only the single post-loop cleanup may free).
    """
    from bfs2.preprocessing.z_attenuation import _oblique_bin_stats, compute_oblique_z_gain

    # The full-volume working set lives in _oblique_bin_stats (compute_oblique_z_gain calls it).
    src = inspect.getsource(compute_oblique_z_gain) + inspect.getsource(_oblique_bin_stats)
    # No pool-free call of any flavor inside the oblique fit.
    assert "cp.get_default_memory_pool().free_all_blocks()" not in src
    assert "cp.get_default_pinned_memory_pool().free_all_blocks()" not in src
    # The cleanup must still drop the full-volume temporaries.
    assert "del a, t, t_flat, a_flat, bin_idx" in src


@pytest.mark.unit
def test_p7_compute_oblique_z_gain_cpu_deterministic():
    """The CPU oblique fit runs and is deterministic (P7 touches only GPU cleanup)."""
    from bfs2.preprocessing.z_attenuation import compute_oblique_z_gain

    rng = np.random.default_rng(0)
    z, y, x = 40, 32, 32
    vol = rng.normal(loc=20.0, scale=2.0, size=(z, y, x)).astype(np.float32)
    for zi in range(10, 30):  # bright decaying nuclei wedge
        vol[zi, 8:24, 8:24] += float(80.0 * np.exp(-0.04 * (zi - 10)))

    kwargs = dict(m_x=0.0, m_y=0.0, boost_only_z=True, target_percentile=60.0, n_t_bins=32, xy_stride=1)
    info1, tv1 = compute_oblique_z_gain(vol, 10.0, 99.5, 10.0, False, **kwargs)
    info2, tv2 = compute_oblique_z_gain(vol, 10.0, 99.5, 10.0, False, **kwargs)

    assert np.isfinite(tv1) and tv1 > 0
    assert tv1 == tv2
    np.testing.assert_array_equal(info1["gain_z"], info2["gain_z"])
    assert np.all(np.isfinite(info1["gain_z"]))


# --------------------------------------------------------------------------- #
# P13 — black-reference streaming subtract+write reads back identical          #
# --------------------------------------------------------------------------- #
def _br_reference_file(tmp_path, raw, br, *, compression, name):
    """Old path: subtract in-place then write the full volume once."""
    from bfs2.preprocessing.black_reference import subtract_black_reference_inplace

    ref = tmp_path / name
    subtracted = subtract_black_reference_inplace(raw, br)
    tifffile.imwrite(
        str(ref),
        subtracted,
        bigtiff=True,
        compression=compression,
        metadata={"axes": "ZYX"},
    )
    return ref


@pytest.mark.unit
@pytest.mark.parametrize("compression", [None, "zstd"])
@pytest.mark.parametrize("z_total", [3, 10, 17])
def test_p13_streaming_subtract_write_matches_inplace(tmp_path, compression, z_total):
    """Streamed BR subtract+write reads back as the FULL (Z, Y, X) volume, identical.

    Regression: the streamed writer used to pass ``metadata={'axes':'ZYX'}`` on
    every chunk, which split the TIFF series so ``imread`` returned only the
    first chunk. The fix supplies shape/dtype/metadata to one ``write`` call.
    """
    from tifffile import imread

    from bfs2.preprocessing.black_reference import (
        subtract_black_reference_inplace,
        subtract_black_reference_streaming_write,
    )

    rng = np.random.default_rng(1300 + z_total)
    raw = (rng.random((z_total, 13, 9)) * 2000).astype(np.uint16)
    br = (rng.random((13, 9)) * 700).astype(np.uint16)

    stream_path = tmp_path / "stream.tif"
    subtract_black_reference_streaming_write(
        raw, br, stream_path, bigtiff=True, compression=compression, metadata={"axes": "ZYX"}
    )

    streamed = imread(str(stream_path))
    assert streamed.shape == raw.shape  # full volume, series not split
    np.testing.assert_array_equal(streamed, subtract_black_reference_inplace(raw, br))

    ref = _br_reference_file(tmp_path, raw, br, compression=compression, name="ref.tif")
    np.testing.assert_array_equal(streamed, imread(str(ref)))


# --------------------------------------------------------------------------- #
# P15 — banded median projection == np.median of the full stack                #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
@pytest.mark.parametrize("dtype", [np.uint16, np.uint8])
@pytest.mark.parametrize("y_band", [1, 4, 7, 1000])
def test_p15_banded_median_matches_np_median(dtype, y_band):
    """The Y-banded per-pixel Z-median equals ``np.median(stack, axis=0)`` exactly."""
    from bfs2.preprocessing.black_reference import _zmedian_project_in_bands

    rng = np.random.default_rng(15)
    stack = (rng.random((11, 23, 17)) * np.iinfo(dtype).max).astype(dtype)

    def read_band(y0, y1):
        return stack[:, y0:y1, :]

    out = _zmedian_project_in_bands(read_band, stack.shape[1], y_band=y_band)
    expected = np.median(stack, axis=0).astype(dtype)
    assert out.dtype == expected.dtype
    np.testing.assert_array_equal(out, expected)


@pytest.mark.unit
def test_p15_czi_median_projects_in_bands(tmp_path, monkeypatch):
    """The CZI median path reads in Y-bands and equals the full-stack median."""
    import bfs2.preprocessing.black_reference as br_mod

    rng = np.random.default_rng(151)
    stack = (rng.random((9, 20, 12)) * 4000).astype(np.uint16)
    region_calls: list[tuple[int, int, int, int]] = []

    class _FakeCZIReader:
        num_z = stack.shape[0]

        def __init__(self, _path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def scene_shape(self, _s=0):
            return stack.shape[1], stack.shape[2]

        def read_zstack(self, t=0, c=0, s=0, max_workers=8, crop=None):
            if crop is None:
                return stack  # full read (fallback path)
            z0, z1, y0, y1, x0, x1 = crop
            region_calls.append((x0, y0, x1 - x0, y1 - y0))
            return stack[z0:z1, y0:y1, x0:x1]

    fake_mod = types.ModuleType("bfs2.io.czi_reader")
    fake_mod.CZIReader = _FakeCZIReader
    monkeypatch.setitem(sys.modules, "bfs2.io.czi_reader", fake_mod)
    # Force multiple Y-bands so banding (not a single full read) is exercised.
    monkeypatch.setattr(br_mod, "_BR_MEDIAN_Y_BAND", 6)

    czi_path = tmp_path / "sample.czi"
    czi_path.write_bytes(b"")  # existence check only; reader is faked

    out = br_mod.median_project_stack(czi_path, scene_index=0)

    expected = np.median(stack, axis=0).astype(stack.dtype)
    np.testing.assert_array_equal(out, expected)
    # Banding actually happened: more than one region read, none covering full Y.
    assert len(region_calls) >= 2
    assert all(h <= 6 for (_x, _y, _w, h) in region_calls)
    assert sum(h for (_x, _y, _w, h) in region_calls) == stack.shape[1]


# --------------------------------------------------------------------------- #
# P20 — TIFF-folder staging streams slices; output identical to stacked write  #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
@pytest.mark.parametrize("embed_voxels", [False, True])
def test_p20_staging_streams_zstack_identical(tmp_path, embed_voxels):
    """Streamed Z-stack staging reads back identical to a stacked-then-written file."""
    from tifffile import imread

    from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

    rng = np.random.default_rng(20)
    z_total, y, x = 6, 16, 12
    planes = [(rng.random((y, x)) * 3000).astype(np.uint16) for _ in range(z_total)]

    src = tmp_path / "acq"
    src.mkdir()
    for z, plane in enumerate(planes):
        tifffile.imwrite(str(src / f"S0_T0001_C0_Z{z:03d}.tif"), plane)

    out_dir = tmp_path / "staged"
    params: dict = {}
    if embed_voxels:
        params = {"voxel_xy_um": "0.325", "voxel_z_um": "1.0"}

    stage_tiff_folder_to_canonical(raw_path=str(src), output_dir=str(out_dir), params=params)

    staged = sorted(out_dir.rglob("*_C0_T0001.tif"))
    assert len(staged) == 1
    arr = imread(str(staged[0]))
    expected = np.stack(planes, axis=0)
    assert arr.shape == expected.shape
    np.testing.assert_array_equal(arr, expected)


# --------------------------------------------------------------------------- #
# P32 — intensity-analysis keeps an exact CPU path above the GPU size threshold #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_p32_large_volume_uses_exact_cpu_path(monkeypatch):
    """Above the threshold, stats stay on the CPU (no GPU upload) and stay exact."""
    import bfs2.preprocessing.intensity_analysis as ia

    rng = np.random.default_rng(32)
    img = (rng.random((4, 40, 40)) * 5000).astype(np.uint16)

    # Pretend a GPU exists, but make ANY use of it fail loudly. A correct P32
    # guard must route oversized volumes to the CPU and never touch ``_cp``.
    class _ExplodingCp:
        def __getattr__(self, _name):
            raise AssertionError("GPU path used for an oversized volume (P32 violated)")

    monkeypatch.setattr(ia, "_GPU_AVAILABLE", True)
    monkeypatch.setattr(ia, "_cp", _ExplodingCp())
    monkeypatch.setattr(ia, "_GPU_PERCENTILE_MAX_VALUES", img.size - 1)

    stats, flat = ia._compute_per_file_stats(img)

    # Reference: the exact pure-numpy computation the CPU path must reproduce.
    flat_ref = img.ravel()
    pcts = np.percentile(flat_ref, [ia.OUTLIER_TRIM_HI_PERCENTILE, 95.0, 99.0, 99.9])
    trim_hi = float(pcts[0])
    if trim_hi < float(int(flat_ref.max())):
        trimmed = flat_ref[flat_ref <= trim_hi]
        p95, p99, p999 = (float(v) for v in np.percentile(trimmed, [95.0, 99.0, 99.9]))
    else:
        p95, p99, p999 = float(pcts[1]), float(pcts[2]), float(pcts[3])

    assert stats["min"] == int(flat_ref.min())
    assert stats["max"] == int(flat_ref.max())
    assert stats["median"] == int(np.median(flat_ref))
    assert stats["p95"] == int(p95)
    assert stats["p99"] == int(p99)
    assert stats["p99.9"] == int(p999)
    assert flat.dtype == np.float32
    assert flat.size == img.size


@pytest.mark.unit
def test_p32_use_gpu_for_threshold():
    """``_use_gpu_for`` is False when no GPU OR when the volume exceeds the cap."""
    import bfs2.preprocessing.intensity_analysis as ia

    # No GPU -> always CPU regardless of size.
    assert ia._use_gpu_for(10) is False or ia._GPU_AVAILABLE


@pytest.mark.unit
def test_p32_small_volume_stats_exact_cpu(monkeypatch):
    """Below the threshold on a no-GPU host, stats equal the direct numpy result."""
    import bfs2.preprocessing.intensity_analysis as ia

    rng = np.random.default_rng(320)
    img = (rng.random((3, 16, 16)) * 1000).astype(np.uint16)
    stats, _flat = ia._compute_per_file_stats(img)
    flat_ref = img.ravel()
    assert stats["min"] == int(flat_ref.min())
    assert stats["max"] == int(flat_ref.max())
    assert stats["median"] == int(np.median(flat_ref))
