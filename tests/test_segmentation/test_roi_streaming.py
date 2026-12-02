"""ROI/crop detection on a volume read in z-slabs gives the in-RAM answer, bit for bit.

Every detector runs twice on the same synthetic volumes -- on the array, and on a
ZSlabSource over it that refuses any read of more than a few planes -- and the
results (thresholds and their debug dicts, boxes, crop coordinates) must be equal.
The GPU code paths run on a NumPy-backed stand-in for CuPy, so they execute here;
that proves the slab passes reproduce the in-RAM algorithm step for step. The GPU
validation script repeats the comparison with real CuPy.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("skimage")

import scipy.ndimage as ndi  # noqa: E402

from bfs2.io.zslab_source import ZSlabSource  # noqa: E402
from bfs2.preprocessing import crop  # noqa: E402
from bfs2.segmentation import roi_detection as rd  # noqa: E402
from bfs2.segmentation import roi_streaming as rs  # noqa: E402

SLAB = 3


class _DevArray(np.ndarray):
    def get(self) -> np.ndarray:
        return np.array(self)


def _dev(x):
    if isinstance(x, np.ndarray) and not isinstance(x, _DevArray):
        return x.view(_DevArray)
    if isinstance(x, tuple):
        return tuple(_dev(v) for v in x)
    return x


def _wrapped(fn):
    return lambda *a, **k: _dev(fn(*a, **k))


class _Stream:
    def __init__(self, **_kw) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def synchronize(self) -> None:
        pass


@pytest.fixture
def numpy_cupy(monkeypatch):
    """``cupy``/``cupyx.scipy.ndimage`` backed by NumPy/SciPy (arrays gain ``.get()``)."""
    cp = types.ModuleType("cupy")
    for name in dir(np):
        obj = getattr(np, name)
        if not name.startswith("_"):
            setattr(cp, name, _wrapped(obj) if callable(obj) and not isinstance(obj, type) else obj)
    cp.ndarray = np.ndarray
    cp.asnumpy = np.array
    cp.cuda = types.SimpleNamespace(Stream=_Stream, runtime=types.SimpleNamespace(deviceSynchronize=lambda: None))
    pool = types.SimpleNamespace(free_all_blocks=lambda: None)
    cp.get_default_memory_pool = lambda: pool
    nd = types.ModuleType("cupyx.scipy.ndimage")
    for name in ("binary_opening", "binary_closing", "label", "gaussian_filter"):
        setattr(nd, name, _wrapped(getattr(ndi, name)))
    cupyx_scipy = types.ModuleType("cupyx.scipy")
    cupyx_scipy.ndimage = nd
    cupyx = types.ModuleType("cupyx")
    cupyx.scipy = cupyx_scipy
    for name, module in (("cupy", cp), ("cupyx", cupyx), ("cupyx.scipy", cupyx_scipy), ("cupyx.scipy.ndimage", nd)):
        monkeypatch.setitem(sys.modules, name, module)
    return cp


@pytest.fixture(autouse=True)
def _small_slabs(monkeypatch):
    monkeypatch.setattr(rs, "_ROI_SLAB_PLANES", SLAB)


def _source(vol: np.ndarray) -> ZSlabSource:
    """A source over ``vol`` that fails any read of more than one slab."""

    def read(z0: int, z1: int) -> np.ndarray:
        assert z1 - z0 <= SLAB, f"read of {z1 - z0} planes"
        return vol[z0:z1].copy()

    return ZSlabSource(read, vol.shape, vol.dtype)


def _volume(seed: int, kind: str = "colony", shape=(29, 70, 61)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    if kind == "brsub":  # background subtracted: mostly zeros, dim tissue
        vol = np.clip(rng.normal(0, 3, size=shape), 0, None)
    else:
        vol = rng.normal(400 if kind != "lowcontrast" else 1000, 25 if kind != "lowcontrast" else 4, size=shape)
    gain = {"colony": 2000, "lowcontrast": 40, "brsub": 60}[kind]
    for _ in range(int(rng.integers(2, 6))):
        cz, cy, cx = (int(rng.integers(n // 4, 3 * n // 4)) for n in shape)
        rz, ry, rx = rng.uniform(3, 9), rng.uniform(5, 20), rng.uniform(5, 20)
        vol += (
            gain * rng.uniform(0.4, 1.2) * ((((zz - cz) / rz) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) < 1)
        )
    for _ in range(30):  # compact scatter specks at every depth
        z, y, x = int(rng.integers(0, shape[0])), int(rng.integers(0, shape[1] - 4)), int(rng.integers(0, shape[2] - 4))
        vol[z, y : y + 4, x : x + 4] += gain
    return np.clip(vol, 0, 65535).astype(np.uint16)


def _equal(a, b, path="") -> None:
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for k in a:
            _equal(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), (path, a, b)
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _equal(x, y, f"{path}[{i}]")
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype, path
        np.testing.assert_array_equal(a, b, err_msg=path)
    else:
        assert type(a) is type(b), (path, type(a), type(b))
        assert a == b or (a != a and b != b), (path, a, b)


KINDS = ["colony", "lowcontrast", "brsub"]


@pytest.mark.unit
def test_counted_sample_statistics_equal_the_array_sample():
    """Test each statistic the thresholds take from the sample, on float64 and integer samples."""
    rng = np.random.default_rng(0)
    for trial in range(60):
        vol = _volume(trial, KINDS[trial % 3], shape=(9, 24, 20))
        arr = rd._threshold_sample(vol)
        cnt = rd._threshold_sample(_source(vol))
        assert isinstance(cnt, rd._CountedSample)
        for a, c in ((arr, cnt), (arr.astype(np.float64), cnt.astype(np.float64))):
            assert len(a) == len(c)
            for q in (1, 50, 99.9, 37.5, np.linspace(50, 99, 50)):
                _equal(a.percentile(q), c.percentile(q))
            _equal(a.median(), c.median())
            _equal(a.min(), c.min())
            _equal(a.max(), c.max())
            _equal(a.otsu(), c.otsu())
            t = float(a.percentile(rng.uniform(0, 100)))
            assert a.frac_above(t) == c.frac_above(t)
            for bins, hist_range in ((256, None), (64, (float(a.percentile(1)), float(a.percentile(99.9)) + 1))):
                ha, ea = a.histogram(bins, hist_range)
                hc, ec = c.histogram(bins, hist_range)
                np.testing.assert_array_equal(ha, hc)
                assert ea.tobytes() == ec.tobytes()
            low, low_c = a.at_most(t), c.at_most(t)
            _equal(low.median(), low_c.median())
            m = float(low.median())
            _equal(low.abs_dev(m).median(), low_c.abs_dev(m).median())
            s, s_c = a.astype(np.float64).stretched(m), c.astype(np.float64).stretched(m)
            _equal(s.percentile(99.9), s_c.percentile(99.9))
            _equal(s.otsu(), s_c.otsu())
    one = _source(np.full((4, 8, 8), 7, np.uint16))
    _equal(rd._threshold_sample(one).otsu(), rd._threshold_sample(np.full((4, 8, 8), 7, np.uint16)).otsu())


@pytest.mark.unit
@pytest.mark.parametrize("kind", KINDS)
def test_robust_and_legacy_thresholds_equal_the_in_ram_thresholds(kind, numpy_cupy):
    """Test calculate_robust_threshold (all option paths), calculate_optimal_threshold and the GPU variants."""
    for seed in range(5):
        vol = _volume(seed, kind)
        src = _source(vol)
        for kwargs in (
            {},
            {"br_subtracted": True},
            {"roi_percentile_value": 90.0},
            {"low_contrast_percentiles": False},
            {"modal_stretch_enable": False},
        ):
            _equal(
                rd.calculate_robust_threshold(vol, verbose=False, **kwargs),
                rd.calculate_robust_threshold(src, verbose=False, **kwargs),
            )
        for method in ("robust", "otsu", "percentile", "nonsense"):
            _equal(rd.calculate_optimal_threshold(vol, method), rd.calculate_optimal_threshold(src, method))
        gpu_vol = numpy_cupy.asarray(vol)
        for kwargs in ({}, {"br_subtracted": True}, {"roi_percentile_value": 97.0}):
            _equal(
                rd._compute_robust_threshold_cp(gpu_vol, verbose=False, **kwargs),
                rd._compute_robust_threshold_cp(src, verbose=False, **kwargs),
            )
        _equal(rd._compute_target_threshold_cp(gpu_vol), rd._compute_target_threshold_cp(src))
        _equal(rd._slicewise_threshold_cp(gpu_vol), rd._slicewise_threshold_cp(src))


@pytest.mark.unit
def test_the_cupy_percentile_replica_runs_cupy_percentile_on_order_statistics(numpy_cupy):
    """Test the replica against the backend's own percentile for scalar and array q."""
    rng = np.random.default_rng(3)
    for _ in range(50):
        a = rng.integers(0, int(rng.choice([5, 4000, 65536])), int(rng.integers(1, 3000))).astype(np.uint16)
        ordered = np.sort(a)
        for q in (95, 0.0, 100, 37.25, numpy_cupy.linspace(50, 99, 50)):
            got = rs.cupy_percentile_of_order_statistics(a.size, q, ordered.__getitem__, a.dtype, numpy_cupy)
            ref = numpy_cupy.percentile(a, q)
            assert np.asarray(got).dtype == np.asarray(ref).dtype
            np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


def _components_volume(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vol = rng.random((17, 23, 19)) < rng.uniform(0.05, 0.45)
    vol[2:14, 4, 4:8] = True  # a U spanning slabs: joined only through its bottom
    vol[13, 4:9, 4:8] = True
    vol[2:14, 8, 4:8] = True
    return vol.astype(np.uint16) * 10


@pytest.mark.unit
def test_slab_components_equal_ndi_label_sizes_boxes_and_order():
    """Test 6-connected stats against ndi.label/bincount/find_objects, and the 26-connected count against skimage."""
    from skimage.measure import label

    for seed in range(25):
        vol = _components_volume(seed)
        ref_lab, n = ndi.label(vol > 5)
        got = rs.components(_source(vol), 5, full_connectivity=False, stats=True)
        assert got.n == n
        np.testing.assert_array_equal(got.sizes, np.bincount(ref_lab.ravel())[1:])
        assert got.slices() == ndi.find_objects(ref_lab)
        assert rs.components(_source(vol), 5, full_connectivity=True, stats=False).n == label(vol > 5).max()
    empty = rs.components(_source(np.zeros((5, 4, 4), np.uint16)), 0, full_connectivity=False, stats=True)
    assert empty.n == 0 and empty.slices() == []


@pytest.mark.unit
@pytest.mark.parametrize("kind", KINDS)
def test_connected_components_detector_equals_the_in_ram_detector(kind):
    """Test detect_roi_connected_components for each threshold source, with and without extra channels."""
    for seed in range(4):
        vol, extra = _volume(seed, kind), _volume(seed + 50, kind)
        for kwargs in (
            {"method": "robust"},
            {"method": "otsu"},
            {"method": "percentile", "roi_percentile_value": 97.0},
            {"threshold": float(np.percentile(vol, 90))},
            {"threshold": 1e9},  # nothing above: the 75th-percentile retry
            {"method": "robust", "br_subtracted": True},
        ):
            for extras in ([], [extra]):
                ref = rd.detect_roi_connected_components(vol, z_extra_volumes=extras or None, **kwargs)
                got = rd.detect_roi_connected_components(
                    _source(vol), z_extra_volumes=[_source(e) for e in extras] or None, **kwargs
                )
                _equal(ref, got, f"{kind} {seed} {kwargs} {len(extras)}")


@pytest.mark.unit
@pytest.mark.parametrize("kind", KINDS)
def test_gpu_detector_equals_the_in_ram_gpu_detector(kind, numpy_cupy, monkeypatch):
    """Test detect_roi_gpu on every threshold path, its CPU fallbacks and the returned 2-D mask."""
    fallbacks: list[str] = []
    real_cc = rd.detect_roi_connected_components

    def spy(volume, *a, **k):
        fallbacks.append(type(volume).__name__)
        return real_cc(volume, *a, **k)

    monkeypatch.setattr(rd, "detect_roi_connected_components", spy)
    runs = 0
    for seed in range(4):
        vol, extra = _volume(seed, kind), _volume(seed + 50, kind)
        for kwargs in (
            {"method": "robust"},
            {"method": "otsu"},
            {"threshold": float(np.percentile(vol, 92))},
            {"threshold": 1e9},
            {"method": "robust", "br_subtracted": True},
            {"method": "robust", "return_mask": True, "min_component_pct": 1.0},
        ):
            for extras in ([], [extra]):
                ref = rd.detect_roi_gpu(vol, z_extra_volumes=extras or None, **kwargs)
                got = rd.detect_roi_gpu(_source(vol), z_extra_volumes=[_source(e) for e in extras] or None, **kwargs)
                _equal(ref, got, f"{kind} {seed} {kwargs} {len(extras)}")
                runs += 1
    # Both runs of a case take the same path, so the fallbacks pair up; some cases took one.
    assert fallbacks.count("ZSlabSource") == fallbacks.count("ndarray") > 0
    assert fallbacks.count("ndarray") < runs


@pytest.mark.unit
def test_mip_box_object_count_and_bandpass_extent_equal_the_in_ram_steps():
    """Test detect_xy_bbox_mip_otsu, _object_count_z_bounds (with its stats) and _bandpass_blob_z_bounds."""
    for seed in range(5):
        vol = _volume(seed)
        src = _source(vol)
        _equal(rd.detect_xy_bbox_mip_otsu(vol, use_gpu=False), rd.detect_xy_bbox_mip_otsu(src, use_gpu=False))
        stats_ref: dict = {}
        stats_got: dict = {}
        ref = rd._object_count_z_bounds([vol, vol // 2], 30, 4000, 1, False, 4, min_count_frac=0.1, out_stats=stats_ref)
        got = rd._object_count_z_bounds(
            [src, src.map(lambda p: p // 2)], 30, 4000, 1, False, 4, min_count_frac=0.1, out_stats=stats_got
        )
        _equal(ref, got)
        _equal(stats_ref, stats_got)
        crop_box = (slice(10, 60), slice(5, 55))
        _equal(
            rd._bandpass_blob_z_bounds(
                [vol[:, crop_box[0], crop_box[1]]], False, stats_ref["counts"], stats_ref["level"], min_trim=2
            ),
            rd._bandpass_blob_z_bounds(
                [src.crop_yx(*crop_box)], False, stats_ref["counts"], stats_ref["level"], min_trim=2
            ),
        )


@pytest.mark.unit
def test_gpu_mip_box_equals_the_in_ram_gpu_box(numpy_cupy):
    """Test the GPU branch of detect_xy_bbox_mip_otsu on a slab-built MIP."""
    for seed in range(5):
        vol = _volume(seed)
        _equal(rd.detect_xy_bbox_mip_otsu(vol, use_gpu=True), rd.detect_xy_bbox_mip_otsu(_source(vol), use_gpu=True))


@pytest.mark.unit
@pytest.mark.parametrize("use_gpu", ["true", "false"])
@pytest.mark.parametrize("mode", ["percentile", "auto", "otsu", "manual"])
def test_crop_coordinates_equal_the_in_ram_coordinates(use_gpu, mode, numpy_cupy, monkeypatch):
    """Test calculate_test_crop_coords end to end: BR rescale, modal-stretch threshold, centroid, scatter fallback."""
    called: dict[str, int] = {}
    for name in ("_foreground_centroid_streamed", "_modal_stretch_percentile_streamed", "_rescale_to_uint16"):
        real = getattr(crop, name)

        def counted(*a, _real=real, _name=name, **k):
            called[_name] = called.get(_name, 0) + 1
            return _real(*a, **k)

        monkeypatch.setattr(crop, name, counted)
    real_blob = rd._bandpass_blob_z_bounds

    def blob(volumes, *a, **k):
        called["bandpass_" + type(volumes[0]).__name__] = 1
        return real_blob(volumes, *a, **k)

    monkeypatch.setattr(rd, "_bandpass_blob_z_bounds", blob)
    for seed in range(3):
        vol, extra = _volume(seed), _volume(seed + 20)
        for pct, xy_only, apply_br in (
            (50, False, "true"),
            (100, True, "false"),
            (115, False, "false"),
            (80, True, "true"),
        ):
            params = {
                "crop_threshold_mode": mode,
                "crop_use_gpu": use_gpu,
                "crop_apply_br": apply_br,
                "crop_min_roi_y": "40",
                "crop_min_roi_x": "40",
                "crop_threshold_manual": "900",
                "crop_z_scatter_min_trim": "2",
            }
            for extras in ([], [extra]):
                ref = crop.calculate_test_crop_coords(vol, pct, xy_only, params, z_extra_volumes=extras or None)
                got = crop.calculate_test_crop_coords(
                    _source(vol), pct, xy_only, params, z_extra_volumes=[_source(e) for e in extras] or None
                )
                assert ref == got, (seed, pct, xy_only, apply_br, len(extras))
    assert called.get("_foreground_centroid_streamed") and called.get("_rescale_to_uint16")
    assert called.get("bandpass_ndarray") and called.get("bandpass_ZSlabSource")
    if mode == "percentile":
        assert called.get("_modal_stretch_percentile_streamed")


@pytest.mark.unit
def test_br_subtract_and_crop_subtracts_a_source_plane_by_plane(monkeypatch):
    """Test that the per-channel BR subtraction of a source gives the in-RAM crop and reads only slabs."""
    pytest.importorskip("cv2")
    from bfs2.preprocessing import black_reference as br

    vol, extra = _volume(1), _volume(2)
    refs = {
        0: np.random.default_rng(9).integers(0, 300, vol.shape[1:]).astype(np.uint16),
        1: np.full(vol.shape[1:], 50, np.uint16),
    }
    monkeypatch.setattr(br, "load_br_all_channels", lambda path, cache_dir=None: refs)
    monkeypatch.setattr(br, "get_br_for_channel", lambda br_map, ch, names, shape: br_map[ch])
    params = {"crop_apply_br": "true", "crop_use_gpu": "false", "crop_min_roi_y": "40", "crop_min_roi_x": "40"}
    ref = crop.br_subtract_and_crop(vol.copy(), [extra.copy()], 0, [1], "br.nd2", ["a", "b"], params, 115, False)
    got = crop.br_subtract_and_crop(_source(vol), [_source(extra)], 0, [1], "br.nd2", ["a", "b"], params, 115, False)
    assert ref == got


@pytest.mark.unit
def test_crop_streams_only_stacks_too_large_for_the_budget(monkeypatch):
    """Test the auto decision and the forced modes."""
    monkeypatch.setattr("bfs2.utils.memory.host_ram_budget_bytes", lambda *a, **k: 10 * 20 * 30 * 14 * 2)
    assert not crop.crop_stack_streams((10, 20, 30), 2)
    assert crop.crop_stack_streams((10, 20, 31), 2)
    monkeypatch.setattr(crop, "_CROP_STREAM", "never")
    assert not crop.crop_stack_streams((10**4, 10**4, 10**4))
    monkeypatch.setattr(crop, "_CROP_STREAM", "always")
    assert crop.crop_stack_streams((1, 1, 1))


@pytest.mark.unit
def test_diag_dump_does_not_embed_a_source(tmp_path, monkeypatch):
    """Test that BFS_CROP_DIAG_VOLUMES skips a slab-read volume instead of reading it whole."""
    monkeypatch.setenv("BFS_CROP_DIAG_VOLUMES", "1")
    vol = _volume(0)
    rd._dump_object_count_diag("t", [_source(vol), vol], [1.0, 2.0], np.zeros(3), 0, 3, 30, 4000, str(tmp_path))
    with np.load(tmp_path / "t.npz") as saved:
        assert "vol1" in saved.files and "vol0" not in saved.files
        assert float(saved["thr0"]) == 1.0
