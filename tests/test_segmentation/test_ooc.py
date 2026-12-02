"""seg_memfix ``ooc``: each out-of-core stage gives the in-RAM stage's result, bit for bit (no torch / Cellpose).

The in-RAM functions are the references, called on the same data: numpy / skimage for the ROI threshold
sample, ``detect_roi_smart`` (its GPU path, run on numpy through a CuPy stand-in), ``ndi.label``,
``_load_volume_3d`` + ``resize_volume``, ``gaussian_filter``, ``uncrop_and_upsample_masks`` +
``save_segmentation_results`` and ``harmonize_nuclei_cell_masks_fast``. Small RAM budgets force many slabs,
chunks and cores, so every seam of the streaming is crossed. test_ooc_cellpose.py covers the network, mask
stage and the whole run_segmentation path with torch and Cellpose.
"""

from __future__ import annotations

import io
import os
import sys
import types
import zlib
from pathlib import Path

import numpy as np
import pytest
import tifffile
from scipy import ndimage

from bfs2.segmentation import memfix, ooc, ooc_input, ooc_net, ooc_roi, ooc_store
from bfs2.segmentation import orchestrator as orch  # imported before any test swaps in the CuPy stand-in
from bfs2.segmentation import roi_detection as rd
from bfs2.utils import memory

pytestmark = pytest.mark.unit


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


# --------------------------------------------------------------------------------------------------
# A numpy-backed CuPy, so detect_roi_gpu (the in-RAM reference) runs without a GPU
# --------------------------------------------------------------------------------------------------


class _CpArray(np.ndarray):
    def get(self):
        return np.asarray(self)


def _to_cp(r):
    if isinstance(r, np.ndarray) and not isinstance(r, _CpArray):
        return r.view(_CpArray)
    if isinstance(r, tuple):
        return tuple(_to_cp(x) for x in r)
    return r


def _wrap(fn):
    if not callable(fn) or isinstance(fn, type):
        return fn
    return lambda *a, **k: _to_cp(fn(*a, **k))


class _Pool:
    def free_all_blocks(self):
        pass


class _Stream:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def synchronize(self):
        pass


@pytest.fixture
def cupy_on_numpy(monkeypatch):
    """``cupy`` / ``cupyx.scipy.ndimage`` as numpy / scipy (arrays answer ``.get()``), for this test only."""
    return install_cupy_on_numpy(monkeypatch)


def install_cupy_on_numpy(monkeypatch):
    """Put the numpy-backed ``cupy`` / ``cupyx`` in ``sys.modules`` through ``monkeypatch`` (undone with it)."""
    cupy = types.ModuleType("cupy")
    cupy.__getattr__ = lambda name: _wrap(getattr(np, name))  # type: ignore[attr-defined]
    cupy.asnumpy = lambda x: np.asarray(x)  # type: ignore[attr-defined]
    cupy.get_default_memory_pool = lambda: _Pool()  # type: ignore[attr-defined]
    cupy.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        Stream=_Stream, runtime=types.SimpleNamespace(getDeviceCount=lambda: 0, CUDARuntimeError=RuntimeError)
    )
    nd = types.ModuleType("cupyx.scipy.ndimage")
    nd.__getattr__ = lambda name: _wrap(getattr(ndimage, name))  # type: ignore[attr-defined]
    cupyx = types.ModuleType("cupyx")
    scipy_ = types.ModuleType("cupyx.scipy")
    cupyx.scipy = scipy_  # type: ignore[attr-defined]
    scipy_.ndimage = nd  # type: ignore[attr-defined]
    for name, mod in (("cupy", cupy), ("cupyx", cupyx), ("cupyx.scipy", scipy_), ("cupyx.scipy.ndimage", nd)):
        monkeypatch.setitem(sys.modules, name, mod)
    return cupy


# --------------------------------------------------------------------------------------------------
# The ROI threshold sample as a multiset
# --------------------------------------------------------------------------------------------------


def _samples(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    for t in range(n):
        size = int(rng.integers(1, 400))
        kind = t % 4
        if kind == 0:
            v = rng.integers(0, 65535, size)
        elif kind == 1:
            v = rng.integers(0, 5, size) * 7
        elif kind == 2:
            v = np.full(size, int(rng.integers(0, 100)))
        else:
            v = np.round(rng.normal(400, 20, size)).clip(0)
        yield v.astype(np.float64)


def _ms(v: np.ndarray) -> ooc_roi.Multiset:
    u, c = np.unique(v, return_counts=True)
    return ooc_roi.Multiset(u, c)


@pytest.mark.parametrize("q", [0, 1, 1.0, 2.5, 50, 85.0, 95, 97.0, 99.5, 99.9, 100])
def test_multiset_percentile_equals_np_percentile(q):
    for v in _samples(40):
        assert _same(_ms(v).percentile(q), np.percentile(v, q))


def test_multiset_statistics_equal_numpy_on_the_expanded_sample():
    for v in _samples(60, seed=1):
        ms = _ms(v)
        assert _same(ms.median(), np.median(v))
        assert (ms.min(), ms.max()) == (v.min(), v.max())
        t = float(np.percentile(v, 60)) + 0.5
        assert ms.frac_gt(t) == float((v > t).mean())
        sub = ms.select_le(t)
        assert _same(sub.median(), np.median(v[v <= t])) if (v <= t).any() else len(sub) == 0
        mapped = ms.map(lambda x: np.abs(x - 3.25))
        assert _same(mapped.median(), np.median(np.abs(v - 3.25)))
        for bins, rng_ in ((256, None), (64, None), (256, (float(v.min()), float(v.max()) + 1.5))):
            h1, e1 = ms.histogram(bins, rng_)
            h2, e2 = np.histogram(v, bins=bins, range=rng_)
            assert np.array_equal(h1, h2) and _same(e1, e2)


def test_threshold_otsu_equals_skimage():
    from skimage.filters import threshold_otsu

    for v in _samples(60, seed=2):
        assert _same(ooc_roi.threshold_otsu(_ms(v)), np.float64(threshold_otsu(v)))


def _threshold_volumes(n: int):
    rng = np.random.default_rng(3)
    for t in range(n):
        shape = (int(rng.integers(3, 24)), int(rng.integers(4, 50)), int(rng.integers(4, 50)))
        kind = t % 6
        if kind == 0:
            v = rng.integers(0, 65535, shape)
        elif kind == 1:
            v = rng.normal(400, 30, shape) + (rng.random(shape) < 0.1) * rng.normal(5000, 800, shape)
        elif kind == 2:
            v = np.full(shape, int(rng.integers(0, 1000)))
        elif kind == 3:
            v = rng.integers(0, 3, shape) * int(rng.integers(1, 2000))
        elif kind == 4:
            v = rng.poisson(5, shape) + (rng.random(shape) < 0.02) * 300
        else:
            v = rng.normal(1000, 1, shape) + (rng.random(shape) < 0.05) * 50
        yield np.clip(v, 0, 65535).astype(np.uint16), [None, 85.0, 95.0, 99.9][t % 4]


def test_robust_threshold_twins_equal_the_roi_detection_functions(cupy_on_numpy):
    """_compute_robust_threshold_cp (GPU path) and calculate_robust_threshold (CPU branch's extra channels)."""
    for vol, pct in _threshold_volumes(90):
        ms = ooc_roi.sample_multiset(vol)
        ref, how, _ = rd._compute_robust_threshold_cp(vol, verbose=False, roi_percentile_value=pct)
        got, how2 = ooc_roi.robust_threshold(ms, cpu=False, roi_percentile_value=pct)
        assert (np.float64(got), how2) == (np.float64(ref), how)
        ref, how, _ = rd.calculate_robust_threshold(vol, verbose=False, roi_percentile_value=pct)
        got, how2 = ooc_roi.robust_threshold(ms, cpu=True, roi_percentile_value=pct)
        assert (np.float64(got), how2) == (np.float64(ref), how)


# --------------------------------------------------------------------------------------------------
# ROI detection
# --------------------------------------------------------------------------------------------------


def _blobs(shape, n, r, *, seed, zlo=0.1, zhi=0.9, bg=400, amp=6000):
    g = np.random.default_rng(seed)
    v = g.normal(bg, 40, shape)
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    for _ in range(n):
        c = (g.uniform(shape[0] * zlo, shape[0] * zhi), g.uniform(0, shape[1]), g.uniform(0, shape[2]))
        v += amp * np.exp(-((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2) / (2 * r**2))
    return np.clip(v, 0, 65535).astype(np.uint16)


def _roi_cases():
    rng = np.random.default_rng(1)
    for t in range(24):
        shape = (int(rng.integers(20, 50)), int(rng.integers(40, 120)), int(rng.integers(40, 120)))
        v = _blobs(shape, int(rng.integers(1, 30)), float(rng.uniform(3, 12)), seed=t, zlo=float(rng.uniform(0, 0.3)))
        extra = [_blobs(shape, 10, 4.0, seed=t + 1000)] if t % 3 == 0 else None
        yield v, extra, [(5, 8, 8), (1, 1, 1), (0, 0, 0)][t % 3], [85.0, 95.0, 99.0][t % 3], [5, 2, 0][t % 3]
    for t in range(12):  # dense colonies: the GPU box covers 85-95 % -> the CPU 3-D component branch
        shape = (int(rng.integers(20, 40)), int(rng.integers(60, 140)), int(rng.integers(60, 140)))
        v = _blobs(shape, int(rng.integers(40, 120)), float(rng.uniform(4, 9)), seed=500 + t, zlo=0.02, zhi=0.98)
        extra = [_blobs(shape, 30, 5.0, seed=900 + t)] if t % 2 else None
        yield v, extra, (5, 8, 8), 85.0, 5


def test_detect_roi_equals_detect_roi_smart_gpu_path(cupy_on_numpy, monkeypatch):
    """Same (roi, mask2d) as the in-RAM GPU path, its 85-95 % CPU branch included, under small slab budgets."""
    calls = {"cpu_branch": 0}
    real = rd.detect_roi_connected_components

    def counting(*a, **k):
        calls["cpu_branch"] += 1
        return real(*a, **k)

    monkeypatch.setattr(rd, "detect_roi_connected_components", counting)
    rng = np.random.default_rng(7)
    for vol, extra, pad, pct, margin in _roi_cases():
        kw = {
            "method": "robust",
            "roi_percentile_value": pct,
            "padding": pad,
            "roi_top_z_include_margin": margin,
            "z_extra_volumes": extra,
        }
        ref = rd.detect_roi_smart(vol, gpu_roi_detection=True, return_mask=True, roi_min_component_size=1000, **kw)
        budget = int(rng.integers(1, 9)) * vol.shape[1] * vol.shape[2] * 12
        got = ooc_roi.detect_roi(vol, budget=budget, **kw)
        assert got[0] == ref[0]
        assert (got[1] is None) == (ref[1] is None)
        assert got[1] is None or np.array_equal(got[1], ref[1])
    assert calls["cpu_branch"] >= 1, "a dense colony must take the CPU connected-component branch"


def _dense_colony(monkeypatch):
    """The first _roi_cases volume whose GPU box covers 85-95 %, i.e. that takes the CPU 3-D component branch."""
    real, calls = rd.detect_roi_connected_components, []

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    with monkeypatch.context() as m:
        m.setattr(rd, "detect_roi_connected_components", counting)
        for vol, extra, pad, pct, margin in _roi_cases():
            kw = {"method": "robust", "roi_percentile_value": pct, "padding": pad, "roi_top_z_include_margin": margin}
            kw["z_extra_volumes"] = extra
            rd.detect_roi_smart(vol, gpu_roi_detection=True, roi_min_component_size=1000, **kw)
            if calls:
                return vol, kw
    raise AssertionError("no _roi_cases volume takes the CPU 3-D component branch")


def test_roi_time_budget_skips_the_cpu_branch_in_ram_and_out_of_core(cupy_on_numpy, monkeypatch, caplog):
    """A budget spent during the GPU stages stops both paths before their CPU 3-D components."""
    vol, kw = _dense_colony(monkeypatch)
    now = [0.0]
    monkeypatch.setattr(rd, "time", types.SimpleNamespace(perf_counter=lambda: now[0]))
    real_extend = rd._extend_z_bounds_for_dim_slices

    def slow_extend(*a, **k):  # the GPU stages' last step: the clock passes the budget here
        now[0] += 1000.0
        return real_extend(*a, **k)

    monkeypatch.setattr(rd, "_extend_z_bounds_for_dim_slices", slow_extend)
    caplog.clear()
    with rd.roi_time_budget(300, skip_if_slow=True):
        with pytest.raises(rd.RoiTimeBudgetExceeded, match="took 1000s, past seg_roi_timeout=300s, before the CPU 3D"):
            rd.detect_roi_smart(vol, gpu_roi_detection=True, return_mask=True, roi_min_component_size=1000, **kw)
        now[0] = 0.0
        with pytest.raises(rd.RoiTimeBudgetExceeded, match="took 1000s, past seg_roi_timeout=300s, before the CPU 3D"):
            ooc_roi.detect_roi(vol, **kw)
    # the GPU path's own except must not read the budget as a GPU failure and run the CPU detection instead
    assert "GPU ROI failed" not in caplog.text
    assert rd._ROI_TIME_BUDGET.get() is None, "the budget ends with its block"


def test_roi_time_budget_spent_early_abandons_the_block_not_the_run(cupy_on_numpy, monkeypatch, caplog):
    """A budget already spent stops both GPU paths before their z-projection; roi_time_budget absorbs it."""
    vol, kw = _dense_colony(monkeypatch)
    with rd.roi_time_budget(1e-9, skip_if_slow=True):
        with pytest.raises(rd.RoiTimeBudgetExceeded, match="before the foreground z-projection"):
            rd.detect_roi_smart(vol, gpu_roi_detection=True, return_mask=True, roi_min_component_size=1000, **kw)
    roi = None
    with rd.roi_time_budget(1e-9, skip_if_slow=True):
        roi = ooc_roi.detect_roi(vol, **kw)
    assert roi is None
    assert "before the foreground z-projection; seg_skip_roi_if_slow is on" in caplog.text


def test_roi_time_budget_reaches_the_cpu_fallback_of_a_failed_gpu_path(cupy_on_numpy, monkeypatch):
    """detect_roi_smart's GPU-failure fallback is the CPU detection, so the budget is checked there too."""
    vol, kw = _dense_colony(monkeypatch)

    def gpu_fails(*a, **k):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(rd, "detect_roi_gpu", gpu_fails)
    with rd.roi_time_budget(1e-9, skip_if_slow=True), pytest.raises(rd.RoiTimeBudgetExceeded):
        rd.detect_roi_smart(vol, gpu_roi_detection=True, **kw)


def test_roi_time_budget_off_or_not_skipping_leaves_the_roi_unchanged(cupy_on_numpy, monkeypatch, caplog):
    """seg_roi_timeout=0 is no limit; seg_skip_roi_if_slow off finishes the detection and only warns."""
    vol, kw = _dense_colony(monkeypatch)
    ref = ooc_roi.detect_roi(vol, **kw)
    with rd.roi_time_budget(0, skip_if_slow=True):
        assert rd._ROI_TIME_BUDGET.get() is None
        assert ooc_roi.detect_roi(vol, **kw)[0] == ref[0]
    assert "seg_roi_timeout" not in caplog.text
    with rd.roi_time_budget(1e-9, skip_if_slow=False):
        got = ooc_roi.detect_roi(vol, **kw)
    assert got[0] == ref[0]
    assert "past seg_roi_timeout=1e-09s; set seg_skip_roi_if_slow" in caplog.text


@pytest.mark.parametrize("gpu", [True, False], ids=["gpu", "cpu"])
def test_roi_time_budget_stops_multi_roi_detection(cupy_on_numpy, monkeypatch, gpu):
    """seg_multi_roi_enable runs detect_multi_roi_smart: its GPU path, CPU path and fallbacks honour the budget."""
    vol, kw = _dense_colony(monkeypatch)
    with rd.roi_time_budget(1e-9, skip_if_slow=True), pytest.raises(rd.RoiTimeBudgetExceeded, match="multi-ROI"):
        rd.detect_multi_roi_smart(vol, padding=kw["padding"], method="robust", max_components=4, gpu_roi_detection=gpu)
    assert rd.detect_multi_roi_smart(
        vol, padding=kw["padding"], method="robust", max_components=4, gpu_roi_detection=gpu
    )


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_run_segmentation_refuses_a_non_finite_roi_timeout(value):
    """A non-finite seg_roi_timeout would read as no limit without a word: refuse it before any I/O."""
    with pytest.raises(ValueError, match=f"seg_roi_timeout must be a finite number of seconds .*'{value}'"):
        orch.run_segmentation(
            raw_path="/nonexistent/x.tif", project_root="/nonexistent", params={"seg_roi_timeout": value}
        )


@pytest.mark.parametrize("seed", range(40))
def test_connected_components_equal_ndi_label(seed):
    """Count, the largest (first in raster order on ties) and every component of >= keep voxels, any slab size."""
    rng = np.random.default_rng(seed)
    shape = (int(rng.integers(2, 25)), int(rng.integers(2, 40)), int(rng.integers(2, 40)))
    vol = (rng.random(shape) < float(rng.uniform(0.05, 0.6))).astype(np.uint16) * 10
    lab, n = ndimage.label(vol > 5)
    sizes = np.bincount(lab.ravel())[1:]
    slices = ndimage.find_objects(lab)
    comps = ooc_roi.connected_components(vol, 5.0, planes=int(rng.integers(1, 6)), keep=int(rng.integers(1, 20)))
    assert comps.count == n

    def box(sl):
        return tuple(x for s in sl for x in (s.start, s.stop))

    if n:
        idx, size = sorted(enumerate(sizes), key=lambda x: x[1], reverse=True)[0]
        assert comps.best is not None and (comps.best[0], comps.best[2]) == (int(size), box(slices[idx]))
    expected = sorted((int(s), box(slices[i])) for i, s in enumerate(sizes) if s >= comps.keep)
    assert sorted((s, b) for s, _f, b in comps.kept) == expected


def test_detect_roi_refuses_what_it_does_not_reproduce():
    vol = _blobs((10, 30, 30), 3, 4.0, seed=0)
    with pytest.raises(ooc_roi.ROINotReproduced, match="robust"):
        ooc_roi.detect_roi(vol, padding=(1, 1, 1), method="otsu", roi_percentile_value=95.0, roi_top_z_include_margin=2)
    with pytest.raises(ooc_roi.ROINotReproduced, match="no voxel above"):
        ooc_roi.roi_connected_components(
            np.zeros((4, 8, 8), np.uint16), 1.0, (1, 1, 1), roi_top_z_include_margin=0, min_component_pct=0.5,
            z_extra_volumes=None, planes=2,
        )  # fmt: skip


# --------------------------------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape,dtype,write",
    [
        ((9, 37, 41), np.uint16, {"compression": "zstd", "rowsperstrip": 5}),
        ((8, 64, 30), np.uint16, {"compression": "zstd", "predictor": True, "rowsperstrip": 7}),
        ((7, 33, 33), np.uint8, {"compression": "zlib", "rowsperstrip": 1}),
        ((5, 20, 23), np.uint16, {}),
        ((6, 31, 17), np.uint16, {"compression": "zstd", "tile": (16, 16)}),
    ],
    ids=["zstd", "predictor", "uint8-zlib-1row", "uncompressed", "tiled"],
)
@pytest.mark.parametrize("factor", [1, 2, 3])
def test_read_downsampled_equals_load_and_resize(tmp_path, monkeypatch, shape, dtype, write, factor):
    monkeypatch.setenv(memfix.ENV, "")
    memfix.configure({})
    rng = np.random.default_rng(int(np.prod(shape)) + factor)
    vol = rng.integers(0, np.iinfo(dtype).max, shape, dtype=dtype)
    vol[:, : shape[1] // 3] = 0  # whole zero strips: the reader's empty-strip shortcut
    path = tmp_path / "v.tif"
    tifffile.imwrite(path, vol, photometric="minisblack", **write)
    ref = orch.resize_volume(orch._load_volume_3d(path), factor)
    full, got_dtype = ooc_input.volume_info(path)
    out = np.zeros(ooc_input.downsampled_shape(full, factor), got_dtype)
    info = ooc_input.read_downsampled(path, factor, out, workers=2)
    assert _same(out, ref)
    assert info["planes_read"] == len(range(0, shape[0], factor))


def test_volume_info_refuses_inputs_it_cannot_stream(tmp_path):
    p = tmp_path / "f.tif"
    tifffile.imwrite(p, np.zeros((5, 8, 8), np.float32), photometric="minisblack")
    with pytest.raises(ValueError, match="uint8 or uint16"):
        ooc_input.volume_info(p)
    with pytest.raises(ValueError, match="not a TIFF"):
        ooc_input.volume_info(tmp_path / "x.nd2")
    p2 = tmp_path / "rgb.tif"
    tifffile.imwrite(p2, np.zeros((2, 8, 8, 3), np.uint8), photometric="rgb")
    with pytest.raises(ValueError, match="single-sample"):
        ooc_input.volume_info(p2)


@pytest.mark.parametrize("factor", [1, 2])
def test_read_downsampled_leaves_zeros_where_a_strip_decodes_short(tmp_path, monkeypatch, factor):
    """A strip that decodes to fewer bytes than its rows (a truncated file) leaves zeros there, as decode_planes'
    zeroed page does -- not the rows of the strip decoded before it."""
    import dataclasses

    from bfs2.tracking import file_utils

    vol = np.random.default_rng(3).integers(1, 60000, (4, 40, 24), dtype=np.uint16)  # no zero anywhere
    path = tmp_path / "v.tif"
    tifffile.imwrite(path, vol, photometric="minisblack", compression="zstd", rowsperstrip=8)
    real = file_utils.strip_stack

    def short_stack(p):
        stack = real(p)
        decode = stack.decode_into

        def short_now_and_then(data, out):  # about every other strip decodes only its first half
            full = np.empty_like(out)
            decode(data, full)
            n = out.size // 2 if zlib.crc32(bytes(data)) & 1 else out.size
            out[:n] = full[:n]

        return dataclasses.replace(stack, decode_into=short_now_and_then)

    monkeypatch.setattr(file_utils, "strip_stack", short_stack)
    stack = short_stack(path)
    ref = np.zeros(vol.shape, vol.dtype)
    file_utils.decode_planes(stack, 0, vol.shape[0], ref)
    short = [[not ref[p, s * 8 + 4 : s * 8 + 8].any() for s in range(5)] for p in range(vol.shape[0])]
    # a short strip right after a whole one: the case where a reused buffer would still hold old rows
    assert any(not row[s - 1] and row[s] for row in short for s in range(1, 5))
    out = np.zeros(ooc_input.downsampled_shape(vol.shape, factor), vol.dtype)
    ooc_input.read_downsampled(path, factor, out, workers=2)
    assert _same(out, ref[::factor, ::factor, ::factor])


# --------------------------------------------------------------------------------------------------
# Flow smoothing and the foreground core census
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(24))
def test_smooth_flows_equals_gaussian_filter(seed):
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    shape = tuple(int(n) for n in rng.integers(1, 28, 3))
    dP = rng.standard_normal((3, *shape)).astype(np.float32)
    sigma = [float(rng.choice([0, 0.5, 1.0, 2.0, 3.0])) for _ in range(3)]
    if not any(sigma):
        sigma[0] = 1.0
    ref = gaussian_filter(dP, [0, *sigma])
    yf = np.zeros((*shape, 4), np.float32)
    yf[..., :3] = dP.transpose(1, 2, 3, 0)
    yf[..., 3] = rng.standard_normal(shape)
    cp = yf[..., 3].copy()
    block = tuple(int(b) for b in rng.integers(1, 9, 3))
    fg = ooc_net.ForegroundCores(shape, 0.3, block)
    info = ooc_net.smooth_flows(yf, sigma, budget=int(rng.integers(1, 20)) * shape[0] * shape[2] * 64, foreground=fg)
    assert _same(np.ascontiguousarray(yf[..., :3].transpose(3, 0, 1, 2)), ref)
    assert _same(yf[..., 3], cp)
    direct = ooc_net.foreground_cores(yf, 0.3, block, budget=shape[0] * shape[2] * 24)
    assert np.array_equal(fg.counts, direct.counts)
    expect = np.zeros_like(fg.counts)
    for (z, y, x), v in np.ndenumerate(cp > 0.3):
        expect[z // block[0], y // block[1], x // block[2]] += int(v)
    assert np.array_equal(fg.counts, expect)
    assert info["passes"] == sum(s > 0 for s in sigma)


# --------------------------------------------------------------------------------------------------
# The network input: stretch + Cellpose normalisation constants
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape", [(6, 40, 50), (60, 250, 820)], ids=["whole-channel percentiles", "normalize99 subsample (> 224**3)"]
)
def test_channel_map_equals_stretch_then_normalize99(shape):
    """normalize_then_filter's stretch, then normalize99(downsample=True) in place, as the in-RAM eval does."""
    pytest.importorskip("cellpose")  # without Cellpose normalize_then_filter returns the volume unstretched
    from bfs2.segmentation.percentile_stretch import normalize_then_filter

    rng = np.random.default_rng(len(shape) + shape[0])
    zz, _yy, xx = np.indices(shape, dtype=np.float32)  # a strong trend: a strided subsample sees other percentiles
    raw = (
        (300 + 8000 * (zz / shape[0]) ** 2 * (xx / shape[2]) + rng.normal(0, 40, shape))
        .clip(0, 65535)
        .astype(np.uint16)
    )
    box = (1, shape[0] - 1, 3, shape[1] - 2, 5, shape[2] - 4)
    zs, ys, xs = slice(box[0], box[1]), slice(box[2], box[3]), slice(box[4], box[5])
    lo, hi = 100.0, 20000.0  # no clipping at either end: the percentiles fall inside the data
    stretched = normalize_then_filter(raw, percentile=(1.0, 90.0), percentile_values=(lo, hi))[zs, ys, xs].copy()
    X = stretched  # Cellpose's normalize99(X, copy=False, downsample=True), inlined from transforms.normalize99
    if X.size > 224**3:
        nskip = [max(1, X.shape[i] // 224) for i in range(3)]
        nskip[0] = max(1, X.shape[0] // 50)
        slc = tuple(slice(0, X.shape[i], nskip[i]) for i in range(3))
        x01, x99 = np.percentile(X[slc], 1.0), np.percentile(X[slc], 99.0)
    else:
        x01, x99 = np.percentile(X, 1.0), np.percentile(X, 99.0)
    X -= x01
    X /= x99 - x01
    pre = ooc_net.ChannelMap(ooc_net.Stretch(lo, hi))
    m = pre.then(ooc_net.fit_normalize99(raw, box, pre, budget=shape[1] * shape[2] * 40))
    got = ooc_net.NetInput([raw], [m], box).block(slice(None), slice(None), slice(None))[..., 0]
    assert _same(got, X)


def test_fit_normalize99_zeroes_a_flat_channel():
    raw = np.full((4, 10, 10), 700, np.uint16)
    pre = ooc_net.ChannelMap(ooc_net.Stretch(0.0, 1000.0))
    norm = ooc_net.fit_normalize99(raw, (0, 4, 0, 10, 0, 10), pre, budget=1 << 20)
    assert norm.zero
    assert not norm(np.ones((2, 2), np.float32)).any()


# --------------------------------------------------------------------------------------------------
# Output: OocMasks pages and file == uncrop_and_upsample_masks + save_segmentation_results
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("factor", [1, 2, 3])
@pytest.mark.parametrize("seed", range(4))
def test_ooc_masks_equal_uncrop_upsample_and_the_saved_file_is_identical(tmp_path, factor, seed):
    rng = np.random.default_rng(seed * 10 + factor)
    full = tuple(int(n) for n in rng.integers(5, 40, 3))
    ds = ooc_input.downsampled_shape(full, factor)
    z0, y0, x0 = (int(rng.integers(0, n)) for n in ds)
    box = (
        z0,
        int(rng.integers(z0 + 1, ds[0] + 1)),
        y0,
        int(rng.integers(y0 + 1, ds[1] + 1)),
        x0,
        int(rng.integers(x0 + 1, ds[2] + 1)),
    )
    cshape = (box[1] - box[0], box[3] - box[2], box[5] - box[4])
    dtype = [np.uint16, np.uint32][seed % 2]
    labels = rng.integers(0, 6, cshape).astype(dtype) * (1 if dtype == np.uint16 else 30000)
    ref = orch.uncrop_and_upsample_masks(labels, full, factor, box)
    present = np.unique(ref)
    lut = None
    if seed == 3:  # harmonisation's label maps travel with the masks
        lut = (np.arange(int(labels.max()) + 1) * 3).astype(np.int32)
        ref = lut[ref]
    m = ooc.OocMasks(labels, full_shape=full, factor=factor, box=box, present=present.astype(dtype), lut=lut)
    assert m.shape == ref.shape and _same(np.asarray(m), ref) and m.max() == ref.max()
    orch.save_segmentation_results(ref, None, tmp_path / "ram", nuclei_filename="n")
    orch.save_segmentation_results(m, None, tmp_path / "ooc", nuclei_filename="n")
    assert (tmp_path / "ram" / "n_cp_masks.tif").read_bytes() == (tmp_path / "ooc" / "n_cp_masks.tif").read_bytes()


def test_page_iterator_writes_the_same_bytes_as_imwrite():
    rng = np.random.default_rng(0)
    for shape, dt in [((20, 257, 300), np.uint16), ((5, 64, 70), np.uint32)]:
        m = np.zeros(shape, dt)
        m[:, : shape[1] // 2] = rng.integers(0, 70000 if dt == np.uint32 else 500, (shape[0], shape[1] // 2, shape[2]))
        a, b = io.BytesIO(), io.BytesIO()
        kw = {"compression": "zstd", "compressionargs": {"level": 3}, "predictor": True}
        tifffile.imwrite(a, m, **kw)
        tifffile.imwrite(b, (p for p in m), shape=m.shape, dtype=m.dtype, **kw)
        assert a.getvalue() == b.getvalue()


def _small_ooc_masks(seed: int, covers: bool = False, lut: bool = False):
    rng = np.random.default_rng(seed)
    full, factor = (9, 21, 17), 2
    ds = ooc_input.downsampled_shape(full, factor)
    box = (0, ds[0], 0, ds[1], 0, ds[2]) if covers else (1, ds[0], 2, ds[1] - 1, 0, ds[2] - 2)
    labels = rng.integers(1 if covers else 0, 7, (box[1] - box[0], box[3] - box[2], box[5] - box[4]))
    labels = (labels * 1000).astype(np.uint16)
    present = ooc._present_labels(labels, box, ds, budget=4096)
    table = (np.arange(int(labels.max()) + 1) % 2500).astype(np.int32) if lut else None  # merges some labels
    return ooc.OocMasks(labels, full_shape=full, factor=factor, box=box, present=present, lut=table)


@pytest.mark.parametrize("covers", [False, True])
@pytest.mark.parametrize("lut", [False, True])
def test_ooc_masks_unique_equals_np_unique_of_the_volume(covers, lut):
    m = _small_ooc_masks(7, covers, lut)
    assert _same(m.unique(), np.unique(np.asarray(m)))


def test_ooc_masks_refuse_to_materialise_beyond_half_the_available_ram(monkeypatch):
    import psutil

    m = _small_ooc_masks(1)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available=2 * m.size * 2 - 2))
    with pytest.raises(MemoryError, match=r"pages\(\), unique\(\)"):
        np.asarray(m)


def test_run_segmentation_pipeline_counts_ooc_masks_without_materialising(tmp_path, monkeypatch):
    m = _small_ooc_masks(2, lut=True)
    expected = len(np.unique(np.asarray(m))) - 1

    def refuse(*a, **k):
        raise AssertionError("the full-resolution volume was materialised")

    monkeypatch.setattr(ooc.OocMasks, "__array__", refuse)
    monkeypatch.setattr(orch, "run_segmentation", lambda **kw: (m, None, "img", None))
    monkeypatch.setattr(orch, "save_segmentation_results", lambda **kw: None)
    result = orch.run_segmentation_pipeline(tmp_path / "img.tif", tmp_path / "out", "C1", use_gpu=False)
    assert result["total_objects"] == expected > 0


def test_ooc_write_tiff_takes_zlib_only_when_zstd_cannot_encode(tmp_path, monkeypatch):
    m = _small_ooc_masks(3, lut=True)
    ref = np.asarray(m)
    real = tifffile.imwrite

    def no_zstd(*a, **k):
        if k.get("compression") == "zstd":
            raise ValueError("no zstd codec")
        return real(*a, **k)

    monkeypatch.setattr(tifffile, "imwrite", no_zstd)
    orch.save_segmentation_results(ref, None, tmp_path / "ram", nuclei_filename="n")
    orch.save_segmentation_results(m, None, tmp_path / "ooc", nuclei_filename="n")
    data = (tmp_path / "ooc" / "n_cp_masks.tif").read_bytes()
    assert data == (tmp_path / "ram" / "n_cp_masks.tif").read_bytes()
    with tifffile.TiffFile(tmp_path / "ooc" / "n_cp_masks.tif") as tf:
        assert tf.pages[0].compression == tifffile.COMPRESSION.ADOBE_DEFLATE


@pytest.mark.parametrize("past_the_limit", [False, True])
def test_mask_writers_pick_bigtiff_from_the_uncompressed_size(tmp_path, monkeypatch, past_the_limit):
    """tifffile picks BigTIFF itself only for uncompressed data, so a zstd mask whose file passed 4 GiB raised
    struct.error part-way through the write (a 1.06 Tvox run lost its masks that way). Both writers choose it
    from the uncompressed size; a limit of 0 stands in for a volume past 4 GiB."""
    from bfs2.utils import tiff_writer

    if past_the_limit:
        monkeypatch.setattr(tiff_writer, "BIGTIFF_ABOVE_BYTES", 0)
    m = _small_ooc_masks(4, lut=True)
    ref = np.asarray(m)
    orch.save_segmentation_results(ref, None, tmp_path / "ram", nuclei_filename="n")
    orch.save_segmentation_results(m, None, tmp_path / "ooc", nuclei_filename="n")
    for name in ("ram", "ooc"):
        with tifffile.TiffFile(tmp_path / name / "n_cp_masks.tif") as tf:
            assert tf.is_bigtiff is past_the_limit
            assert np.array_equal(tf.asarray(), ref)
    assert (tmp_path / "ooc" / "n_cp_masks.tif").read_bytes() == (tmp_path / "ram" / "n_cp_masks.tif").read_bytes()


def test_mask_writers_cut_pages_into_strips_of_mask_strip_bytes(tmp_path, monkeypatch):
    """tifffile's ~256 KiB strips are one row each on a wide page (31,040 per page of a 48,672-px uint32 mask),
    which wrote a teravoxel mask ~10x slower and twice as large. Both writers size strips from MASK_STRIP_BYTES;
    four 17-px uint16 rows (136 bytes) stand in for the 4 MiB default."""
    from bfs2.utils import tiff_writer

    monkeypatch.setattr(tiff_writer, "MASK_STRIP_BYTES", 4 * 17 * 2)
    m = _small_ooc_masks(4, lut=True)
    ref = np.asarray(m)
    orch.save_segmentation_results(ref, None, tmp_path / "ram", nuclei_filename="n")
    orch.save_segmentation_results(m, None, tmp_path / "ooc", nuclei_filename="n")
    for name in ("ram", "ooc"):
        with tifffile.TiffFile(tmp_path / name / "n_cp_masks.tif") as tf:
            assert (tf.pages[0].dtype, tf.pages[0].shape, tf.pages[0].rowsperstrip) == (np.uint16, (21, 17), 4)
            assert np.array_equal(tf.asarray(), ref)
    assert (tmp_path / "ooc" / "n_cp_masks.tif").read_bytes() == (tmp_path / "ram" / "n_cp_masks.tif").read_bytes()


def test_ooc_write_tiff_raises_a_scratch_read_error_instead_of_rewriting_with_zlib(tmp_path):
    """A read error while streaming the pages (here a transient one) fails the save; it is not taken for a missing
    zstd codec and the file silently rewritten with zlib."""

    class FlakyScratch:
        dtype = np.dtype(np.uint16)
        reads = 0

        def __getitem__(self, i):
            FlakyScratch.reads += 1
            if FlakyScratch.reads == 1:
                raise OSError("scratch read failed")
            return np.ones((4, 4), np.uint16)

    m = ooc.OocMasks(
        FlakyScratch(), full_shape=(4, 8, 8), factor=2, box=(0, 2, 0, 4, 0, 4), present=np.array([1], np.uint16)
    )
    with pytest.raises(OSError, match="scratch read failed"):
        m.write_tiff(tmp_path / "x.tif")


# --------------------------------------------------------------------------------------------------
# Two compartments: harmonisation label maps from weighted Cellpose-resolution counts
# --------------------------------------------------------------------------------------------------


def _ooc_harmonized(nuc, cell, full, factor, box, *, budget, **kw):
    """ooc.harmonize on the Cellpose-resolution masks, delivered as the full-resolution OocMasks volumes."""
    weights = tuple(ooc._axis_weights(n, factor, lo, hi) for n, lo, hi in zip(full, box[::2], box[1::2], strict=True))
    ds = ooc_input.downsampled_shape(full, factor)
    n_present = ooc._present_labels(nuc, box, ds, budget)
    c_present = ooc._present_labels(cell, box, ds, budget)
    h = ooc.harmonize(
        nuc, cell.copy(), n_present, c_present, weights, budget=budget, box=box, ds_shape=ds,
        new_array=lambda shape, dtype: np.zeros(shape, dtype), **kw,
    )  # fmt: skip
    common = {"full_shape": full, "factor": factor, "box": box}
    nm = ooc.OocMasks(nuc, present=n_present, lut=h.nuc_lut, **common)  # type: ignore[arg-type]
    cm = ooc.OocMasks(h.cells, present=h.cell_present, lut=h.cell_lut, **common)  # type: ignore[arg-type]
    return nm, cm, h


@pytest.mark.parametrize("boundary_mode", ooc.BOUNDARY_MODES)
@pytest.mark.parametrize("keep_unmatched", [True, False])
@pytest.mark.parametrize("ensure_sequential", [True, False])
@pytest.mark.parametrize("dtypes", [(np.uint16, np.uint16), (np.uint32, np.uint16), (np.uint16, np.uint32)])
@pytest.mark.parametrize("seed", range(5))
def test_harmonize_equals_harmonize_nuclei_cell_masks_fast(
    boundary_mode, keep_unmatched, ensure_sequential, dtypes, seed
):
    """Every whitelisted boundary mode through the real in-RAM function on the upsampled masks: the same nuclei and
    cells (values, dtype), the same label sets, and for expand_cells the same audit (counted at full resolution)."""
    rng = np.random.default_rng(seed)
    factor = int(rng.integers(1, 4))
    full = tuple(int(n) for n in rng.integers(6, 30, 3))
    ds = ooc_input.downsampled_shape(full, factor)
    box = (0, ds[0], int(rng.integers(0, 2)), ds[1], 0, ds[2] - int(rng.integers(0, 2)))
    cshape = (box[1] - box[0], box[3] - box[2], box[5] - box[4])
    nuc = ndimage.label(rng.random(cshape) < 0.25)[0].astype(dtypes[0])
    cell = ndimage.label(ndimage.binary_dilation(rng.random(cshape) < 0.2))[0].astype(dtypes[1])
    nuc_full = orch.uncrop_and_upsample_masks(nuc, full, factor, box)
    cell_full = orch.uncrop_and_upsample_masks(cell, full, factor, box)
    ref_n, ref_c = orch.harmonize_nuclei_cell_masks_fast(
        nuc_full, cell_full, relabel_mode="cell_by_nuclei", boundary_mode=boundary_mode,
        keep_unmatched=keep_unmatched, ensure_sequential=ensure_sequential, use_gpu=False,
    )  # fmt: skip
    nm, cm, h = _ooc_harmonized(
        nuc, cell, full, factor, box, budget=int(rng.integers(1, 64)) * 4096, boundary_mode=boundary_mode,
        keep_unmatched=keep_unmatched, ensure_sequential=ensure_sequential,
    )  # fmt: skip
    assert _same(np.asarray(nm), ref_n) and _same(np.asarray(cm), ref_c)
    assert _same(nm.unique(), np.unique(ref_n)) and _same(cm.unique(), np.unique(ref_c))
    if boundary_mode == "expand_cells":
        relabelled = orch.harmonize_nuclei_cell_masks_fast(
            nuc_full, cell_full, relabel_mode="cell_by_nuclei", keep_unmatched=keep_unmatched,
            ensure_sequential=False, use_gpu=False,
        )[1]  # fmt: skip
        assert h.info["expansion"] == orch.expand_cells_to_nuclei(nuc_full, relabelled)[1]


def test_harmonize_expand_cells_takes_neighbour_and_background_voxels_inside_a_partial_box():
    """Nucleus 1 reaches into cell 2 (matched to nucleus 2) and into the only background voxel of the box; the ROI
    box leaves full-resolution voxels outside, so 0 is a value of the cells only through them: the same masks,
    label sets (0 included) and audit as in RAM."""
    full, factor, box = (4, 9, 8), 2, (0, 2, 0, 5, 0, 3)
    nuc = np.zeros((2, 5, 3), np.uint16)
    cell = np.zeros((2, 5, 3), np.uint16)
    cell[:, 0:2, :] = 1
    cell[:, 2:5, :] = 2
    nuc[:, 0:3, 0:2] = 1  # covers cell 1's first two columns, one row of cell 2
    nuc[:, 4, :] = 2  # nucleus 2 on cell 2's last row (multiplicity 1 in y)
    nuc[:, 0, 2] = 1  # nucleus 1 on cell 1
    cell[0, 0, 1] = 0  # background that nucleus 1 covers
    nuc_full = orch.uncrop_and_upsample_masks(nuc, full, factor, box)
    cell_full = orch.uncrop_and_upsample_masks(cell, full, factor, box)
    ref_n, ref_c = orch.harmonize_nuclei_cell_masks_fast(
        nuc_full, cell_full, relabel_mode="cell_by_nuclei", boundary_mode="expand_cells", keep_unmatched=False,
        ensure_sequential=True, use_gpu=False,
    )  # fmt: skip
    relabelled = orch.harmonize_nuclei_cell_masks_fast(
        nuc_full, cell_full, relabel_mode="cell_by_nuclei", keep_unmatched=False, ensure_sequential=False, use_gpu=False
    )[1]
    ref_audit = orch.expand_cells_to_nuclei(nuc_full, relabelled)[1]
    assert ref_audit["added_background_voxels"] > 0 and ref_audit["reassigned_neighbor_voxels"] > 0
    nm, cm, h = _ooc_harmonized(
        nuc, cell, full, factor, box, budget=4096, boundary_mode="expand_cells", keep_unmatched=False,
        ensure_sequential=True,
    )  # fmt: skip
    assert _same(np.asarray(nm), ref_n) and _same(np.asarray(cm), ref_c)
    assert not (np.asarray(h.cells) == 0).any()  # inside the box nothing is left at 0: only the outside gives it
    assert _same(cm.unique(), np.unique(ref_c)) and 0 in cm.unique() and h.info["expansion"] == ref_audit


def test_harmonize_expand_cells_writes_in_place_only_when_the_dtype_is_the_in_ram_one():
    """uint16 nuclei and cells: the expansion overwrites the cell labels (no extra scratch); uint32 nuclei with
    uint16 cells need the wider in-RAM dtype, so it goes to a new array and the cell labels stay as they were."""
    full, factor = (4, 4, 4), 2
    for nuc_dtype, in_place in ((np.uint16, True), (np.uint32, False)):
        nuc = np.ones((2, 2, 2), nuc_dtype)
        cell = np.zeros((2, 2, 2), np.uint16)
        cell[0] = 1
        before = cell.copy()
        made: list = []

        def new_array(shape, dtype, made=made):
            made.append(np.zeros(shape, dtype))
            return made[-1]

        weights = tuple(ooc._axis_weights(n, factor, 0, 2) for n in full)
        h = ooc.harmonize(
            nuc, cell, np.array([1], nuc_dtype), np.array([0, 1], np.uint16), weights,  # type: ignore[arg-type]
            boundary_mode="expand_cells", keep_unmatched=False, ensure_sequential=False, budget=1 << 20,
            new_array=new_array,
        )  # fmt: skip
        assert (h.cells is cell) == in_place and len(made) == (0 if in_place else 1)
        assert h.cells.dtype == np.result_type(nuc_dtype, np.uint16) and np.all(h.cells == 1)
        assert _same(cell, np.ones_like(cell)) if in_place else _same(cell, before)
        assert h.info["expansion"]["added_background_voxels"] == 32  # the 4 empty voxels x 8 full-resolution each


def test_harmonize_refuses_a_boundary_mode_it_does_not_reproduce():
    weights = tuple(np.ones(2, np.int64) for _ in range(3))
    m = np.ones((2, 2, 2), np.uint16)
    with pytest.raises(ooc.OocNotSupported, match="shave"):
        ooc.harmonize(
            m, m, np.array([1], np.uint16), np.array([1], np.uint16), weights,  # type: ignore[arg-type]
            boundary_mode="shave", keep_unmatched=False, ensure_sequential=True, budget=1 << 20,
            new_array=lambda shape, dtype: np.zeros(shape, dtype),
        )  # fmt: skip


def test_harmonize_weighs_each_voxel_by_its_full_resolution_multiplicity():
    """A cell over two nuclei: by Cellpose-resolution voxel counts nucleus 1 overlaps it more, but its voxels sit in
    the volume's odd last plane/row/column, where one downsampled voxel is ONE full-resolution voxel, not eight.
    At full resolution nucleus 2 wins the cell; unweighted counts would give it to nucleus 1."""
    full, factor = (5, 5, 5), 2  # downsampled 3x3x3; index 2 on each axis covers a single full-resolution voxel
    nuc = np.zeros((3, 3, 3), np.uint16)
    cell = np.zeros((3, 3, 3), np.uint16)
    cell[:, :, :] = 1
    nuc[2, 2, 2] = nuc[2, 2, 1] = nuc[2, 1, 2] = 1  # three edge voxels: 1 + 2 + 2 full-resolution voxels
    nuc[0, 0, 0] = 2  # one interior voxel: 8 full-resolution voxels
    nuc_full = orch.uncrop_and_upsample_masks(nuc, full, factor, (0, 3, 0, 3, 0, 3))
    cell_full = orch.uncrop_and_upsample_masks(cell, full, factor, (0, 3, 0, 3, 0, 3))
    assert (nuc == 1).sum() > (nuc == 2).sum() and (nuc_full == 2).sum() > (nuc_full == 1).sum()
    ref_n, ref_c = orch.harmonize_nuclei_cell_masks_fast(
        nuc_full, cell_full, relabel_mode="cell_by_nuclei", keep_unmatched=False, ensure_sequential=False, use_gpu=False
    )
    nm, cm, _ = _ooc_harmonized(
        nuc, cell, full, factor, (0, 3, 0, 3, 0, 3), budget=1 << 20, keep_unmatched=False, ensure_sequential=False
    )
    assert int(ref_c.max()) == 2 and _same(np.asarray(cm), ref_c) and _same(np.asarray(nm), ref_n)


# --------------------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------------------


def _stretch(**kw):
    base = {"enable": True, "method": "percentile", "norm3d": True, "percentile": (1.0, 90.0)}
    return ooc.Stretch(**{**base, **kw})


def _config(**kw):
    comp = ooc.Compartment(
        method="3d_flows", flow_threshold=0.0, cellprob_threshold=0.0, flow3D_smooth=2.0, min_size=15,
        normalize=True, niter=0, stretch=_stretch(),
    )  # fmt: skip
    base = {
        "downsample": 2,
        "anisotropy": 1.0,
        "batch_size": 8,
        "nuclei_stretch": comp.stretch,
        "nuclei": comp,
        "cell": None,
        "roi_enable": True,
        "roi_method": "robust",
        "roi_percentile": 95.0,
        "roi_padding": (1, 1, 1),
        "roi_top_z_include_margin": 2,
        "roi_source": "channel",
        "roi_source_channel_index": 0,
        "roi_viz_every_n": 0,
        "gpu_roi_detection": True,
        "multi_roi_enable": False,
        "relabel_mode": "cell_by_nuclei",
        "boundary_mode": "none",
        "keep_unmatched": False,
        "ensure_sequential": True,
        "filter_cyto_by_nuclei": False,
        "enable_filtering": False,
        "enable_merged": False,
        "fix_fragments_before": False,
        "fix_fragments_after": False,
        "merge_fragments": False,
        "save_preprocess_crops": False,
        "save_preprocess_seg_crops": False,
    }
    return ooc.Config(**{**base, **kw})


_CELL = ooc.Compartment(
    method="3d_flows", flow_threshold=0.0, cellprob_threshold=-6.0, flow3D_smooth=[2.0, 0.0, 0.0], min_size=2000,
    normalize=True, niter=0, stretch=_stretch(percentile=(1.0, 99.0)),
)  # fmt: skip


def test_check_supported_accepts_the_study_configs():
    ooc.check_supported(_config())
    ooc.check_supported(_config(roi_enable=False))
    ooc.check_supported(_config(cell=_CELL, boundary_mode="expand_cells", keep_unmatched=True))
    ooc.check_supported(_config(nuclei=None, cell=_CELL))  # cells only, the nuclei channel through 3d_flows
    ooc.check_supported(_config(merge_fragments=True))  # the fragment merge streams the full-resolution nuclei


@pytest.mark.parametrize(
    "change,needle",
    [
        ({"enable_filtering": True}, "object filtering"),
        ({"enable_merged": True}, "merged-nuclei"),
        ({"fix_fragments_after": True}, "fragment fixing"),
        ({"reject_hot_specks": True}, "hot-speck rejection"),
        ({"fix_plane_bleed": True}, "seg_fix_plane_bleed"),
        ({"mitotic_correction": True}, "seg_mitotic_correction"),
        ({"save_preprocess_crops": True}, "debug crops"),
        ({"multi_roi_enable": True}, "single-ROI"),
        ({"cell": _CELL, "boundary_mode": "shave"}, "boundary mode 'shave'"),
        ({"cell": _CELL, "boundary_mode": "reassign"}, "boundary mode 'reassign'"),
        ({"cell": _CELL, "boundary_mode": "expand_nuclei"}, "boundary mode 'expand_nuclei'"),
        ({"nuclei": None, "cell": _CELL, "nuclei_method": "2d_stitched"}, "nuclei method '2d_stitched'"),
        ({"gpu_roi_detection": False}, "single-ROI"),
        ({"roi_source": "max"}, "max projection"),
        ({"nuclei_stretch": _stretch(noise_floor_enable=True)}, "noise floor"),
        ({"nuclei_stretch": _stretch(method="minmax")}, "stretch method"),
        ({"nuclei_stretch": _stretch(smooth_radius=1.0)}, "smooth / sharpen"),
        ({"nuclei_stretch": _stretch(extra={"tile_norm_blocksize": 64})}, "tile normalisation"),
        ({"nuclei_stretch": _stretch(invert=True)}, "invert"),
    ],
)
def test_check_supported_refuses_each_unreproduced_option(change, needle):
    with pytest.raises(ooc.OocNotSupported, match=needle):
        ooc.check_supported(_config(**change))


def test_ooc_token_and_settings(monkeypatch, tmp_path):
    monkeypatch.delenv(memfix.ENV, raising=False)
    monkeypatch.delenv("BFS_SEG_OOC_RAM_GB", raising=False)
    memfix.configure({"seg_memfix": "ooc", "seg_ooc_ram_gb": "2.5", "seg_ooc_dir": "/scratch"})
    assert memfix.enabled("ooc") and memfix.tokens() == frozenset({"ooc"})
    assert ooc_store.ram_budget() == int(2.5 * 2**30)
    assert memfix.setting("ooc_dir") == "/scratch"
    memfix.configure({"seg_memfix": "ooc"})
    monkeypatch.setattr(memory, "CGROUP_ROOT", tmp_path / "no_cgroup")
    psutil = pytest.importorskip("psutil")
    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available=1000 << 30))
    assert ooc_store.ram_budget() == 250 << 30  # a quarter of the available RAM
    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available=40 << 30))
    assert ooc_store.ram_budget() == int(ooc_store.DEFAULT_RAM_GB * 2**30)  # never below the old fixed default
    monkeypatch.setenv("BFS_SEG_OOC_RAM_GB", "3")
    assert ooc_store.ram_budget() == 3 << 30  # the environment still wins


def _cgroup_tree(root, membership, files):
    """A fake cgroup mount at ``root``: ``files`` maps a path below it to its text; /proc/self/cgroup says
    ``membership``."""
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    root.mkdir(parents=True, exist_ok=True)
    proc = root.parent / "proc_self_cgroup"
    proc.write_text(membership)
    return proc


_G = 1 << 30


@pytest.mark.parametrize(
    ("membership", "files", "budget_gib"),
    [
        # v2 container (cgroup namespace): its limit is on the root
        ("0::/\n", {"memory.max": f"{128 * _G}", "memory.current": "0"}, 32),
        ("0::/\n", {"memory.max": "max\n", "memory.current": "0"}, 250),  # unlimited
        # v2 systemd service below the root: the service's limit, not the root's (which has no memory.max)
        ("0::/system.slice/bfs.service\n", {"system.slice/bfs.service/memory.max": f"{64 * _G}"}, 16),
        # v2: an ancestor's limit is the tighter one
        (
            "0::/a/b\n",
            {"a/memory.max": f"{128 * _G}", "a/b/memory.max": "max", "a/memory.current": "0"},
            32,
        ),
        # v2: headroom, with inactive page cache counted as free
        (
            "0::/\n",
            {
                "memory.max": f"{128 * _G}",
                "memory.current": f"{100 * _G}",
                "memory.stat": f"anon {60 * _G}\ninactive_file {36 * _G}\n",
            },
            16,  # 128 - (100 - 36) = 64 GiB headroom: a quarter is 16
        ),
        ("0::/\n", {"memory.max": f"{8 * _G}", "memory.current": "0"}, 4),  # 8 GiB: the 16 GiB floor would not fit
        # v1
        ("5:memory:/\n", {"memory/memory.limit_in_bytes": f"{128 * _G}", "memory/memory.usage_in_bytes": "0"}, 32),
        ("5:memory:/\n", {"memory/memory.limit_in_bytes": "9223372036854771712"}, 250),  # v1's "unlimited"
        # a membership path not visible here (a container without a cgroup namespace): the mount root
        ("0::/docker/abc\n", {"memory.max": f"{128 * _G}", "memory.current": "0"}, 32),
        ("", {}, 250),  # no cgroup files
    ],
)
def test_ooc_ram_budget_is_capped_by_the_cgroup_headroom(monkeypatch, tmp_path, membership, files, budget_gib):
    psutil = pytest.importorskip("psutil")
    monkeypatch.delenv("BFS_SEG_OOC_RAM_GB", raising=False)
    memfix.configure({"seg_memfix": "ooc"})
    root = tmp_path / "cgroup"
    monkeypatch.setattr(memory, "PROC_SELF_CGROUP", _cgroup_tree(root, membership, files))
    monkeypatch.setattr(memory, "CGROUP_ROOT", root)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available=1000 << 30))
    assert ooc_store.ram_budget() == budget_gib << 30
    memfix.configure({})
    with pytest.raises(ValueError, match="seg_ooc_ram_gb"):
        memfix.configure({"seg_ooc_ram_gb": "-1"})
    memfix.configure({})


def test_scratch_refuses_a_directory_without_room(monkeypatch, tmp_path):
    from bfs2.segmentation import band_run3d

    monkeypatch.setenv("BFS_SEG_OOC_DIR", str(tmp_path))
    monkeypatch.setattr(band_run3d, "_free_bytes", lambda p: 10)
    with pytest.raises(ooc_store.ScratchSpaceError, match="needs"):
        ooc_store.Scratch.for_need(1 << 30)
    monkeypatch.setattr(band_run3d, "_free_bytes", lambda p: 1 << 40)
    sc = ooc_store.Scratch.for_need(1 << 30)
    a = sc.array((3, 4, 5), np.uint16)
    assert isinstance(a, np.memmap) and a.dtype == np.uint16 and not a.any() and sc.allocated == 120
    assert sc.array((0, 4), np.float32).shape == (0, 4)


def test_scratch_default_never_uses_a_slow_mount(monkeypatch, tmp_path):
    from bfs2.segmentation import band_run3d

    monkeypatch.delenv("BFS_SEG_OOC_DIR", raising=False)
    memfix.configure({})
    monkeypatch.setattr(band_run3d, "_platform", lambda: "wsl")
    monkeypatch.setattr(ooc_store, "_local_dirs", lambda: [tmp_path / "a", tmp_path / "b"])
    monkeypatch.setattr(band_run3d, "_fs_type", lambda p: "9p")
    monkeypatch.setattr(band_run3d, "_wsl_drives", lambda: [Path("/mnt/q")])
    monkeypatch.setattr(band_run3d, "_free_bytes", lambda p: 1 << 50)
    choice = ooc_store.choose_scratch_dir(1 << 30)
    assert choice.warn and choice.directory.as_posix().startswith("/mnt/q")  # a WindowsPath when run on Windows
    monkeypatch.setattr(band_run3d, "_wsl_drives", lambda: [])
    with pytest.raises(ooc_store.ScratchSpaceError):
        ooc_store.choose_scratch_dir(1 << 30)


def test_scratch_arrays_are_allocated_up_front_and_a_full_disk_raises(monkeypatch, tmp_path):
    import errno
    import os

    from bfs2.segmentation import band_run3d

    with open(tmp_path / "r", "wb") as f:
        if not band_run3d.reserve_file_space(f.fileno(), 1 << 20):
            pytest.skip("this platform / filesystem does not reserve file space")
        st = os.fstat(f.fileno())
        assert st.st_size == 1 << 20 and st.st_blocks * 512 >= 1 << 20
    sc = ooc_store.Scratch(tmp_path)

    def full(fd, nbytes):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(band_run3d, "reserve_file_space", full)
    with pytest.raises(ooc_store.ScratchSpaceError, match="no room for"):
        sc.array((4, 5, 6), np.float32)
    assert sc.allocated == 0


def test_working_set_trimmer_releases_every_live_scratch_map_and_forgets_dead_ones(tmp_path):
    calls: list[tuple[int, int]] = []
    trimmer = ooc_store.WorkingSetTrimmer(lambda address, nbytes: calls.append((address, nbytes)), interval=3600)
    trimmer._start = lambda: None  # type: ignore[method-assign]  # no thread: its first pass would race these
    sc = ooc_store.Scratch(tmp_path)
    a, b = sc.array((4, 64, 64), np.float32), sc.array((3, 10, 10), np.uint16)
    trimmer.add(a)
    trimmer.add(b)
    view = a[1:3]  # a view keeps the map alive after the array name is gone
    assert trimmer.trim() == 2 and sorted(calls) == sorted([(a.ctypes.data, a.nbytes), (b.ctypes.data, b.nbytes)])
    del a, b
    calls.clear()
    assert trimmer.trim() == 1 and calls[0][1] == 4 * 64 * 64 * 4
    del view
    calls.clear()
    assert trimmer.trim() == 0 and calls == []


def test_working_set_trimmer_writes_before_dropping_and_holds_back_a_writer_that_runs_ahead(tmp_path):
    import threading
    import time

    order: list[str] = []
    disk = threading.Event()  # the first pass's write blocks until the "disk" takes it

    def flush(address, nbytes):
        order.append("flush")
        disk.wait(10)

    trimmer = ooc_store.WorkingSetTrimmer(lambda a, n: order.append("unlock"), flush=flush, interval=0.01, max_lag=0.05)
    trimmer.wait_if_behind()  # no map yet: nothing to wait for
    arr = ooc_store.Scratch(tmp_path).array((2, 8, 8), np.float32)
    trimmer.add(arr)
    time.sleep(0.2)  # the pass is stuck in its write: the last finished pass is now older than max_lag
    writer = threading.Thread(target=trimmer.wait_if_behind)
    writer.start()
    writer.join(0.3)
    assert writer.is_alive(), "the work must wait while the scratch writer is behind"
    disk.set()
    writer.join(10)
    assert not writer.is_alive() and order[:2] == ["flush", "unlock"] and trimmer.waited_s > 0.2
    if os.name != "nt":  # on Windows Scratch.array starts the process-wide trimmer, which reports here
        ooc_store.throttle()  # Linux: no trimmer, returns at once
        assert ooc_store.windows_stats() is None  # Linux: nothing to report


def test_working_set_trimmer_writes_back_exactly_the_released_regions_and_holds_back_past_the_cap(tmp_path):
    import threading
    import time

    calls: list[tuple[str, int, int]] = []
    disk = threading.Event()
    disk.set()

    def flush(address, nbytes):
        disk.wait(10)
        calls.append(("flush", address, nbytes))

    level = {"bytes": 0}
    trimmer = ooc_store.WorkingSetTrimmer(
        lambda a, n: calls.append(("unlock", a, n)), flush=flush, mapped=lambda: level["bytes"], cap=1000,
        interval=0.01,
    )  # fmt: skip
    arr = ooc_store.Scratch(tmp_path).array((4, 5, 6), np.float32)  # rows of 24 B, planes of 120 B
    trimmer.add(arr)
    trimmer.release(arr, (slice(1, 3), 2))  # two 24-byte runs, one plane apart
    for _ in range(200):
        if len(calls) == 4:
            break
        time.sleep(0.01)
    base = arr.ctypes.data
    run1, run2 = (base + 120 + 48, 24), (base + 240 + 48, 24)
    assert calls == [("flush", *run1), ("unlock", *run1), ("flush", *run2), ("unlock", *run2)]
    assert trimmer.pending == 0 and trimmer.passes == 0  # no whole-map pass: the safety net did not fire
    disk.clear()  # the disk stalls: released bytes pile up past the cap and the work waits for them
    writer = threading.Thread(target=lambda: [trimmer.release(arr, (z % 4,)) for z in range(12)])  # 1,440 B
    writer.start()
    writer.join(0.3)
    assert writer.is_alive() and trimmer.pending > 0, "the work must wait while released bytes exceed the cap"
    disk.set()
    writer.join(10)
    assert not writer.is_alive() and trimmer.waited_s > 0.2
    level["bytes"] = 2001  # pages nobody released, past twice the cap: one whole-map pass
    for _ in range(200):
        if trimmer.passes:
            break
        time.sleep(0.01)
    assert trimmer.passes >= 1 and trimmer.peak_mapped == 2001


@pytest.mark.parametrize("seed", range(30))
def test_byte_runs_cover_exactly_the_bytes_of_the_slice(seed):
    rng = np.random.default_rng(seed)
    shape = tuple(int(n) for n in rng.integers(1, 9, int(rng.integers(1, 5))))
    itemsize = int(rng.choice([1, 2, 4, 16]))
    index = []
    for n in shape[: int(rng.integers(0, len(shape) + 1))]:
        if rng.random() < 0.25:
            index.append(int(rng.integers(-n, n)))
        else:
            a = int(rng.integers(0, n + 1))
            index.append(slice(a, int(rng.integers(a, n + 2))))  # may run past the end, may be empty
    gap = int(rng.choice([0, 1, 64]))
    offs, lens = ooc_store.byte_runs(shape, itemsize, tuple(index), gap=gap)
    marks = np.zeros(int(np.prod(shape)) * itemsize, bool)
    view = marks.reshape(*shape, itemsize)
    view[tuple(index)] = True
    covered = np.zeros_like(marks)
    for o, n in zip(offs, lens, strict=True):
        covered[o : o + n] = True
    assert np.all(np.diff(offs) > 0) if offs.size > 1 else True
    assert np.all(covered[marks])  # every byte of the slice is asked for
    if offs.size > 1:
        assert np.all(offs[1:] - (offs[:-1] + lens[:-1]) > gap)  # runs closer than the gap are merged
    if gap == 0:
        assert np.array_equal(covered, marks)  # and nothing else


def test_row_bands_group_boxes_by_their_z_and_y_extent_in_order_of_first_use():
    from bfs2.segmentation import ooc_masks

    boxes = [((0, 0, 0), (4, 4, 4)), ((0, 0, 4), (4, 4, 8)), ((0, 4, 0), (4, 8, 4)), ((4, 0, 0), (8, 4, 4))]
    row_of, bands = ooc_masks._row_bands(boxes + [((0, 0, 8), (4, 4, 9))])
    assert bands == [(0, 4, 0, 4), (0, 4, 4, 8), (4, 8, 0, 4)]
    assert [row_of[b] for b in boxes] == [0, 0, 1, 2] and row_of[((0, 0, 8), (4, 4, 9))] == 0


def test_prefetcher_queues_the_byte_runs_of_scratch_maps_and_drops_when_full(tmp_path):
    import threading

    got: list[tuple[int, list[int], list[int]]] = []
    gate = threading.Event()

    def fetch(base, offs, lens):
        gate.wait(10)
        got.append((base, offs.tolist(), lens.tolist()))

    pf = ooc_store.Prefetcher(fetch, depth=1)
    arr = ooc_store.Scratch(tmp_path).array((4, 8, 16), np.float32)
    pf.request(np.zeros((4, 8)), (slice(0, 2),))  # not a map: ignored
    pf.request(arr, (slice(1, 3),))
    for _ in range(50):  # the thread takes the first request and blocks in fetch; then one more fits the queue
        if pf._queue.empty():
            break
        threading.Event().wait(0.01)
    pf.request(arr, (slice(2, 3), slice(0, 4)))
    pf.request(arr, (slice(0, 1),))  # the queue is full: dropped
    gate.set()
    for _ in range(200):
        if len(got) == 2:
            break
        threading.Event().wait(0.01)
    row = 8 * 16 * 4
    assert got[0] == (arr.ctypes.data, [row], [2 * row]) and got[1] == (arr.ctypes.data, [2 * row], [4 * 16 * 4])
    assert (pf.requested, pf.dropped) == (2, 1)
    ooc_store.prefetch(arr, slice(0, 1))  # Linux: no prefetcher, a no-op


@pytest.mark.skipif(sys.platform == "win32", reason="emulates os.name 'nt' with POSIX paths")
def test_ooc_scratch_on_windows_is_not_short_lived(monkeypatch, tmp_path):
    """FILE_ATTRIBUTE_TEMPORARY (O_SHORT_LIVED) keeps a file's dirty pages in memory: the band path's small yf
    wants it, the out-of-core scratch must not have it (its writes have to reach the disk)."""
    import os
    from pathlib import PosixPath

    from bfs2.segmentation import band_run3d

    seen: list[int] = []

    class Opened(Exception):
        pass

    def fake_open(path, flags, mode=0o777):
        seen.append(flags)
        raise Opened

    for name, value in (("O_SHORT_LIVED", 0x1000), ("O_TEMPORARY", 0x40), ("O_BINARY", 0x8000)):
        monkeypatch.setattr(os, name, value, raising=False)
    monkeypatch.setattr(band_run3d, "Path", PosixPath)  # Path() would build a WindowsPath under os.name "nt"
    monkeypatch.setattr(band_run3d.os, "name", "nt")
    monkeypatch.setattr(band_run3d.os, "open", fake_open)
    for resident in (True, False):
        with pytest.raises(Opened):
            band_run3d.scratch_array((2, 2), tmp_path, cache_resident=resident)
    assert seen[0] & 0x1000 and not seen[1] & 0x1000 and all(f & 0x40 for f in seen)


def test_ooc_run_refuses_roi_detection_without_cupy_or_a_device(monkeypatch, tmp_path):
    """detect_roi_smart leaves its GPU path for the CPU one when CuPy does not import or reaches no device."""
    monkeypatch.setitem(sys.modules, "cupy", None)
    assert "not importable" in (ooc_roi.gpu_roi_unavailable() or "")
    with pytest.raises(ooc.OocNotSupported, match="GPU path only"):
        ooc.run(_config(), nuclei_path=tmp_path / "absent.tif", cyto_path=None, models=None, roi_volume_for=None)
    cp = install_cupy_on_numpy(monkeypatch)
    assert ooc_roi.gpu_roi_unavailable() is None

    def no_device(*a, **k):
        raise RuntimeError("cudaErrorNoDevice: no CUDA-capable device is detected")

    monkeypatch.setattr(cp, "asarray", no_device)
    assert "no CUDA device" in (ooc_roi.gpu_roi_unavailable() or "")
    with pytest.raises(ooc_roi.ROINotReproduced, match="CuPy on a CUDA device"):
        ooc_roi._xp2d()


def test_ooc_run_refuses_cell_and_nuclei_volumes_of_different_shapes(tmp_path):
    nuclei, cells = tmp_path / "n.tif", tmp_path / "c.tif"
    tifffile.imwrite(nuclei, np.zeros((6, 20, 20), np.uint16), photometric="minisblack")
    tifffile.imwrite(cells, np.zeros((6, 24, 20), np.uint16), photometric="minisblack")
    cfg = _config(cell=_CELL, roi_enable=False)
    with pytest.raises(ooc.OocNotSupported, match="differ in shape"):
        ooc.run(cfg, nuclei_path=nuclei, cyto_path=cells, models=None, roi_volume_for=None)


@pytest.mark.parametrize("seed", range(12))
def test_tiled_scratch_reads_back_exactly_what_was_written(tmp_path, seed):
    from bfs2.segmentation import ooc_tiled

    rng = np.random.default_rng(seed)
    shape = tuple(int(n) for n in rng.integers(1, 40, 3)) + (int(rng.choice([1, 4])),)
    tile = tuple(int(t) for t in rng.integers(1, 9, 3))
    ts = ooc_tiled.TiledScratch(shape, np.float32, tmp_path, tile=tile)
    ref = np.zeros(shape, np.float32)
    assert _same(ts.read(), ref)  # a new store reads as zeros, like a new memory map
    for _ in range(25):
        box = []
        for n in shape[:3]:
            a = int(rng.integers(0, n))
            box.append(slice(a, int(rng.integers(a + 1, n + 1))))
        if rng.random() < 0.3 and shape[3] == 4:
            ch = slice(0, 3)
            vals = rng.random((*(s.stop - s.start for s in box), 3)).astype(np.float32)
        else:
            ch = slice(None)
            vals = rng.random((*(s.stop - s.start for s in box), shape[3])).astype(np.float32)
        ts.write(tuple(box), vals, channels=ch)
        ref[(*box, ch)] = vals
        q = []
        for n in shape[:3]:
            a = int(rng.integers(0, n))
            q.append(slice(a, int(rng.integers(a + 1, n + 1))))
        assert _same(ts.read(*q), ref[tuple(q)])
    assert _same(ts.read(), ref) and ts.stride % ooc_tiled.SECTOR == 0
    ts.close()


def test_plane_bands_hold_a_band_until_its_planes_are_done_and_write_it_back_once(tmp_path):
    from bfs2.segmentation import ooc_tiled

    yf = ooc_tiled.TiledScratch((3, 10, 5, 4), np.float32, tmp_path, tile=(1, 4, 8))
    ref = np.zeros(yf.shape, np.float32)
    bands = ooc_tiled.PlaneBands(yf, 1, 4)
    order = [0, 2, 1, 3, 4, 6, 5, 8, 7, 9]  # planes finish out of order by a little, as across a batch
    for y in order:
        bands.plane(y)[...] += y + 1
        ref[:, y] += y + 1
        bands.done(y)
    bands.finish()
    assert _same(yf.read(), ref) and bands.peak_bands <= 2
    fresh = ooc_tiled.PlaneBands(yf, 0, 2, fresh=True)
    for z in range(3):
        fresh.plane(z)[...] = z
        fresh.done(z)
    assert _same(yf.read(), np.broadcast_to(np.arange(3, dtype=np.float32)[:, None, None, None], yf.shape).copy())
    with pytest.raises(AssertionError, match="never finished"):
        b = ooc_tiled.PlaneBands(yf, 0, 2)
        b.plane(0)
        b.finish()


def test_tiled_yf_switch_follows_the_platform_unless_forced(monkeypatch):
    monkeypatch.delenv("BFS_SEG_OOC_TILED", raising=False)
    assert ooc_store.tiled_yf() is (sys.platform == "win32")
    monkeypatch.setenv("BFS_SEG_OOC_TILED", "1")
    assert ooc_store.tiled_yf() is True
    monkeypatch.setenv("BFS_SEG_OOC_TILED", "0")
    assert ooc_store.tiled_yf() is False


def test_working_set_trimmer_always_runs_a_pass_a_waiter_asked_for(tmp_path):
    """The waiter sees the mapped pages over twice the cap and asks for a pass; by the time the trimmer looks they
    have fallen back under it. The pass must still run, or the waiter blocks for good (a 176 Gvox run did)."""
    import threading
    import time

    looks = {"n": 0}

    def mapped():  # over twice the cap on the waiter's look, under it on every later one
        looks["n"] += 1
        return 5000 if looks["n"] == 1 else 0

    trimmer = ooc_store.WorkingSetTrimmer(
        lambda a, n: None, flush=lambda a, n: None, mapped=mapped, cap=1000, interval=0.05
    )
    arr = ooc_store.Scratch(tmp_path).array((2, 4, 4), np.float32)
    looks["n"] = -(10**9)  # the thread starts and looks a few times first: keep those under the cap
    trimmer.add(arr)
    time.sleep(0.2)
    looks["n"] = 0
    waiter = threading.Thread(target=trimmer.wait_if_behind)
    waiter.start()
    waiter.join(5)
    assert not waiter.is_alive() and trimmer.passes >= 1


def test_windows_tile_file_closes_its_handle_once():
    """TiledScratch closes from close() and from __del__: a second CloseHandle could hit a reused handle value."""
    from bfs2.segmentation import ooc_tiled

    closed = []
    f = object.__new__(ooc_tiled._WindowsFile)
    f._k, f.handle = types.SimpleNamespace(CloseHandle=closed.append), 1234
    f.close()
    f.close()
    assert closed == [1234] and f.handle is None
