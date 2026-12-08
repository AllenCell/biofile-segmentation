"""seg_memfix ``ooc`` against Cellpose itself: run_3D, _run_net, the 3-D mask stage and run_segmentation.

The network is band_run3d's stand-in (``_TileNet``), including variants whose tile output depends on the
batch size, the slot in the batch, or the batch-mates' values: the out-of-core run_3D batches whole planes
in Cellpose's order, so it must equal ``core.run_3D`` for every one of them. The pipeline tests run
``orchestrator.run_segmentation`` with and without ``ooc`` on zstd TIFFs on disk (ROI detection's GPU path
on numpy) and compare the masks and the written files byte for byte.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

torch = pytest.importorskip("torch")
cellpose_core = pytest.importorskip("cellpose.core")

from cellpose import dynamics  # noqa: E402

from bfs2.segmentation import blockwise_dynamics as bd  # noqa: E402
from bfs2.segmentation import memfix, ooc, ooc_masks, ooc_net, ooc_store  # noqa: E402
from bfs2.segmentation import orchestrator as orch  # noqa: E402
from tests.test_segmentation.test_band_run3d import _model, _TileNet, _volume  # noqa: E402
from tests.test_segmentation.test_blockwise_dynamics import CASES, _case  # noqa: E402
from tests.test_segmentation.test_ooc import cupy_on_numpy  # noqa: E402, F401 - the fixture

pytestmark = pytest.mark.unit


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


@pytest.fixture(autouse=True)
def _one_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.mark.parametrize(
    "shape,batch_size,nchan,extra",
    [
        ((7, 53, 41), 8, 1, None),
        ((20, 70, 33), 3, 2, "size"),
        ((9, 45, 38), 8, 1, "partial_slot"),
        ((3, 97, 64), 5, 2, "slot"),
        ((12, 30, 70), 4, 1, "mates"),
    ],
    ids=["plain", "size", "partial-slot", "slot", "batch-mates"],
)
@pytest.mark.parametrize("budget", [1, 10**9], ids=["one-plane-chunks", "whole"])
def test_run_3d_equals_cellpose_run_3D_for_any_batch_dependence(shape, batch_size, nchan, extra, budget):
    x = _volume(shape, nchan)
    net = _TileNet(extra, full=batch_size)
    ref, _ = cellpose_core.run_3D(net, x, batch_size=batch_size, augment=False, tile_overlap=0.1, bsize=32)
    yf = np.zeros((*shape, 4), np.float32)
    stats = ooc_net.run_3d(net, ooc_net.ArrayInput(x), yf, batch_size=batch_size, bsize=32, budget=budget)
    assert _same(yf, ref)
    assert stats["padding_tiles"] == 0 and stats["tiles"] == stats["cellpose_tiles"]
    for name in ("YX", "ZY", "ZX"):  # where each pass's time went, beside the forwards
        d = stats["pass_detail"][name]
        assert 0 <= d["input_s"] + d["yf_io_s"] <= stats["pass_seconds"][name] + 1e-3


@pytest.mark.parametrize("anisotropy", [1.0, 2.0, 3.09])
@pytest.mark.parametrize("nchan", [1, 2])
def test_resize_run_3d_resample_equal_model_run_net(anisotropy, nchan):
    """The anisotropic input resized per y-band, run_3D, yf resampled per y-band == CellposeModel._run_net."""
    x = _volume((9, 40, 36), nchan)
    model = _model(_TileNet())
    dP, cellprob, _ = model._run_net(
        x, rescale=1.0, resample=True, batch_size=8, bsize=32, anisotropy=anisotropy, do_3D=True
    )
    Lz, Ly, Lx = x.shape[:3]
    Lz_net = int(Lz * anisotropy * 1.0) if anisotropy != 1.0 else Lz
    source: ooc_net.ArrayInput = ooc_net.ArrayInput(x)
    if Lz_net != Lz:
        xr = np.zeros((Lz_net, Ly, Lx, nchan), np.float32)
        ooc_net.resize_input_z(source, Lz_net, xr, budget=Lx * Lz_net * 64)
        source = ooc_net.ArrayInput(xr)
    yf_net = np.zeros((Lz_net, Ly, Lx, 4), np.float32)
    ooc_net.run_3d(model.net, source, yf_net, batch_size=8, bsize=32, budget=1)
    yf = yf_net
    if Lz_net != Lz:
        yf = np.zeros((Lz, Ly, Lx, 4), np.float32)
        ooc_net.resample_yf_z(yf_net, Lz, yf, budget=Lx * Lz_net * 64)
    assert _same(yf[..., :-1].transpose(3, 0, 1, 2), dP) and _same(yf[..., -1], cellprob)


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize(
    "kw",
    [
        {"niter": 100, "cellprob_threshold": 0.0, "min_size": 15},
        {"niter": 60, "cellprob_threshold": -2.0, "min_size": 1000},
        {"niter": 30, "cellprob_threshold": 1.0, "min_size": 0},
    ],
)
@pytest.mark.parametrize("geometry", [((8, 8, 8), 2, 4096), ((16, 12, 10), 1, 1 << 20), ((5, 7, 6), 1, 300)])
def test_compute_masks_equal_resize_and_compute_masks(tmp_path, name, kw, geometry):
    """Out-of-core mask stage (yf on a memory map, destinations spilled, tail on the map) == Cellpose's."""
    dP, cp = _case(name)
    ref = dynamics.resize_and_compute_masks(
        dP, cp, do_3D=True, resize=None, device=torch.device("cpu"), flow_threshold=0.4, max_size_fraction=0.4, **kw
    )
    block, halo, budget = geometry
    sc = ooc_store.Scratch(tmp_path)
    yf = sc.array((*cp.shape, 4), np.float32)
    yf[..., :3] = dP.transpose(1, 2, 3, 0)
    yf[..., 3] = cp
    fg = ooc_net.foreground_cores(yf, kw["cellprob_threshold"], block, budget=1 << 20)
    source = bd.ArrayFlowSource(yf[..., :3].transpose(3, 0, 1, 2), yf[..., 3])
    st: dict = {}
    mine = ooc_masks.compute_masks(
        source, sc, device="cpu", budget=budget, block=block, halo=halo, foreground=fg.mask(), stats=st, **kw
    )
    assert _same(np.asarray(mine), ref)


@pytest.mark.parametrize("seed", range(40))
def test_fill_holes_and_remove_small_masks_equals_cellpose(tmp_path, seed):
    from cellpose import utils

    rng = np.random.default_rng(seed)
    shape = tuple(int(n) for n in rng.integers(2, 18, 3))
    dtype = [np.uint16, np.uint32][seed % 2]
    m = rng.integers(0, 6, shape).astype(dtype) * int(rng.integers(1, 3000))
    if seed % 7 == 0:
        m[m == 0] = 5  # no background: Cellpose's uniq[1:] then skips a real label
    if seed % 5 == 0 and min(shape) > 4:  # a hollow object holding another label: filled over
        m[:] = 0
        m[1:-1, 1:-1, 1:-1] = 3
        m[2:-2, 2:-2, 2:-2] = 0
        m[shape[0] // 2, shape[1] // 2, shape[2] // 2] = 9
    min_size = int(rng.choice([0, 1, 3, 20]))
    ref = utils.fill_holes_and_remove_small_masks(m.copy(), min_size=min_size)
    arr = ooc_store.Scratch(tmp_path).array(shape, dtype)
    arr[...] = m
    boxes = [int(np.prod([s.stop - s.start for s in b])) for b in ndimage.find_objects(m) if b is not None]
    st: dict = {}
    got = ooc_masks.fill_holes_and_remove_small_masks(arr, min_size, budget=int(rng.integers(1, 5000)), stats=st)
    assert _same(np.asarray(got), ref)
    if min_size == 0:  # nothing removed first: the boxes filled are the input's
        assert st["largest_object_box_voxels"] == max(boxes, default=0)


def test_first_appearance_order_and_mask_and_renumber_equal_fastremap(tmp_path):
    import fastremap

    rng = np.random.default_rng(0)
    for t in range(60):
        shape = tuple(int(n) for n in rng.integers(1, 12, 3))
        dtype = [np.uint16, np.uint32][t % 2]
        a = rng.choice(np.array([0, 0, 5, 9, 3, 700, 2, 1, 40000], dtype), size=shape)
        remove = rng.choice(np.array([0, 5, 700, 41]), size=int(rng.integers(0, 3)), replace=False)
        ref = fastremap.mask(a, remove)
        fastremap.renumber(ref, in_place=True)
        arr = ooc_store.Scratch(tmp_path).array(shape, dtype)
        arr[...] = a
        n = ooc_masks.mask_and_renumber(arr, remove, budget=int(rng.integers(1, 200)))
        assert _same(np.asarray(arr), ref) and n == int(ref.max())


def test_cellpose_and_skimage_code_is_the_one_mirrored():
    assert ooc.internals_changed() == []


# --------------------------------------------------------------------------------------------------
# run_segmentation with and without ooc
# --------------------------------------------------------------------------------------------------


def _colony(shape, seed, spacing, amp=9000, fill=0.42):
    """An elliptical tissue footprint (semi-axes ``fill`` x the plane) holding a jittered grid of bright nuclei."""
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.indices(shape, dtype=np.float32)
    v = rng.normal(400, 60, shape).astype(np.float32)
    cy, cx = shape[1] / 2, shape[2] / 2
    ry, rx = shape[1] * fill, shape[2] * fill
    v += 300 * (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1)
    r = spacing / 3.2
    for z0 in np.arange(r, shape[0] - r / 2, max(2 * r / 1.5, 4)):
        for y0 in np.arange(cy - ry, cy + ry, spacing):
            for x0 in np.arange(cx - rx, cx + rx, spacing):
                c = (z0 + rng.uniform(-1, 1), y0 + rng.uniform(-4, 4), x0 + rng.uniform(-4, 4))
                if ((c[1] - cy) / ry) ** 2 + ((c[2] - cx) / rx) ** 2 >= 0.9:
                    continue
                d2 = ((zz - c[0]) * 1.5) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2
                v += amp * rng.uniform(0.6, 1.0) * np.exp(-d2 / (2 * r**2))
    return np.clip(v, 0, 65535).astype(np.uint16)


_BASE = {
    "seg_run_nuclei": "True",
    "seg_run_cyto": "False",
    "seg_nuclei_method": "3d_flows",
    "seg_use_gpu": "False",
    "seg_gpu_roi": "True",
    "seg_roi_enable": "True",
    "seg_roi_viz_every_n": "0",
    "seg_downsample": "2",
    "seg_anisotropy_override": "True",
    "seg_anisotropy_override_value": "1.0",
    "seg_nuclei_flow3d_smooth_z": "1.0",
    "seg_nuclei_flow3d_smooth_xy": "1.0",
    "seg_nuclei_min_size": "20",
    "seg_enable_merged": "False",
    "seg_obj_filtering": "False",
    "seg_batch_size": "8",
    "seg_roi_threshold_method": "robust",
    "seg_roi_percentile_value": "85.0",
    "seg_roi_padding": "2,4,4",
    "seg_tile_grid": "cellpose",  # Cellpose's own grid; the "-anchored" pipelines below switch it
}
_CELLS = {
    "seg_anisotropy_override_value": "2.0",
    "seg_run_cyto": "True",
    "seg_cell_method": "3d_flows",
    "seg_cell_flow3d_smooth_z": "1.0",
    "seg_cell_flow3d_smooth_xy": "0.0",
    "seg_cell_min_size": "30",
    "seg_cell_cellprob_threshold": "-1.0",
    "seg_relabel_mode": "cell_by_nuclei",
    "seg_boundary_mode": "expand_cells",
    "seg_keep_unmatched": "True",
    "seg_ensure_sequential": "True",
    "seg_roi_source_channel_index": "0",
    "seg_cell_flow_percentile_high": "99.0",
}
_PIPELINES = {
    "nuclei-ds2": ((24, 360, 300), {}, False),
    "nuclei-ds2-anisotropy2": (
        (20, 330, 290),
        {"seg_anisotropy_override_value": "2.0", "seg_nuclei_flow3d_smooth_xy": "0.0"},
        False,
    ),
    "nuclei-ds1-no-roi": ((12, 150, 160), {"seg_downsample": "1", "seg_roi_enable": "False"}, False),
    "cells-and-nuclei": ((20, 340, 300), _CELLS, True),
    # stretch values that do not clip: Cellpose's normalisation is then not the identity, so the composite's nuclei
    # channel differs between "normalised in place by the nuclei eval" (run_segmentation's order) and not
    "cells-and-nuclei-unclipped": ((20, 340, 300), {**_CELLS, "seg_flow_percentile_high": "99.99"}, True),
    # nuclei not segmented: the composite's nuclei channel takes the plain crop's stretch values, no harmonisation
    "cells-only": ((20, 340, 300), {**_CELLS, "seg_run_nuclei": "False"}, True),
}
# a blank seg_roi_source_channel_index CSV cell: the in-RAM ROI step int()s it inside its try block, fails, and the
# run proceeds without an ROI
_PIPELINES["nuclei-ds2-blank-roi-channel"] = ((24, 360, 300), {"seg_roi_source_channel_index": ""}, False)
#: colonies filling ~90 % of the volume: detect_roi_gpu's box covers 85-95 %, so the CPU 3-D component branch decides
_FILL = {"nuclei-dense-colony": 0.51}
_PIPELINES["nuclei-dense-colony"] = ((24, 360, 300), {"seg_roi_top_z_include_margin": "5"}, False)
# the same colony with seg_roi_timeout already spent: both paths stop before their CPU 3-D components and segment the
# whole volume (the out-of-core path stops earlier, before its z-projection, and must still give the same masks)
_PIPELINES["nuclei-dense-colony-roi-timeout"] = (
    (24, 360, 300),
    {"seg_roi_top_z_include_margin": "5", "seg_roi_timeout": "1e-9", "seg_skip_roi_if_slow": "True"},
    False,
)
# seg_tile_grid=anchored: both runs tile on the absolute lattice, with full batches, with and without the halo
for _name in ("nuclei-ds2", "nuclei-ds2-anisotropy2", "cells-and-nuclei"):
    _shape, _extra, _two = _PIPELINES[_name]
    _PIPELINES[f"{_name}-anchored"] = (_shape, {**_extra, "seg_tile_grid": "anchored"}, _two)
    _PIPELINES[f"{_name}-anchored-halo"] = (
        _shape, {**_extra, "seg_tile_grid": "anchored", "seg_tile_grid_halo": "True"}, _two
    )  # fmt: skip


def _run(orch, params, out, src, cyto):
    nuclei, cells, _, _ = orch.run_segmentation(
        raw_path=str(src),
        project_root=str(out),
        params=params,
        nuclei_input_override=str(src),
        cyto_input_override=str(cyto) if cyto else None,
        output_dir_override=str(out),
        nuclei_cp_model=_model(),
        cyto_cp_model=_model() if cyto else None,
        nuclei_channel=1,
        cyto_channel=0,
        merge_fragments=params.get("seg_merge_fragments") == "True",
    )
    orch.save_segmentation_results(
        nuclei, cells, out / "masks", nuclei_filename="nuclei", cyto_filename="cell" if cells is not None else None
    )
    return nuclei, cells


@pytest.mark.slow
@pytest.mark.parametrize("name", list(_PIPELINES))
def test_run_segmentation_ooc_equals_the_unswitched_run(tmp_path, monkeypatch, cupy_on_numpy, name):  # noqa: F811
    """run_segmentation with seg_memfix=ooc: the unswitched run's masks and mask files, bit for bit."""
    import tifffile

    shape, extra, two = _PIPELINES[name]
    monkeypatch.setattr(orch, "set_gpu_device", lambda *a, **k: None)
    monkeypatch.delenv(memfix.ENV, raising=False)
    monkeypatch.setenv("BFS_SEG_OOC_DIR", str(tmp_path / "scratch"))
    monkeypatch.setenv("BFS_SEG_OOC_RAM_GB", "0.002")  # ~2 MB: many slabs, chunks and cores
    (tmp_path / "scratch").mkdir()
    src = tmp_path / "in" / "img_S0_C1_T0001.tif"
    src.parent.mkdir()
    vol = _colony(shape, 1, 30, fill=_FILL.get(name.removesuffix("-roi-timeout"), 0.42))
    tifffile.imwrite(src, vol, compression="zstd", rowsperstrip=16, photometric="minisblack")
    branch = {"ram": 0, "ooc": 0}
    from bfs2.segmentation import ooc_roi
    from bfs2.segmentation import roi_detection as rd

    real_ram, real_ooc = rd.detect_roi_connected_components, ooc_roi.roi_connected_components

    def ram_cc(*a, **k):
        branch["ram"] += 1
        return real_ram(*a, **k)

    def ooc_cc(*a, **k):
        branch["ooc"] += 1
        return real_ooc(*a, **k)

    monkeypatch.setattr(rd, "detect_roi_connected_components", ram_cc)
    monkeypatch.setattr(ooc_roi, "roi_connected_components", ooc_cc)
    cyto = None
    if two:
        cyto = tmp_path / "in" / "img_S0_C0_T0001.tif"
        tifffile.imwrite(
            cyto, _colony(shape, 2, 38, amp=5000), compression="zstd", rowsperstrip=7, photometric="minisblack"
        )
    params = {**_BASE, **extra}
    ref_n, ref_c = _run(orch, {**params, "seg_memfix": ""}, tmp_path / "ref", src, cyto)
    got_n, got_c = _run(orch, {**params, "seg_memfix": "ooc"}, tmp_path / "ooc", src, cyto)
    files = []
    if ref_n is None:
        assert got_n is None and params["seg_run_nuclei"] == "False"
    else:
        assert isinstance(got_n, ooc.OocMasks)
        assert _same(np.asarray(got_n), ref_n) and int(got_n.max()) == int(ref_n.max()) >= 10
        files.append("nuclei_cp_masks.tif")
    if two:
        assert isinstance(got_c, ooc.OocMasks)
        assert _same(np.asarray(got_c), ref_c) and int(ref_c.max()) >= 10
        files.append("cell_cp_masks.tif")
    for f in files:
        assert (tmp_path / "ref" / "masks" / f).read_bytes() == (tmp_path / "ooc" / "masks" / f).read_bytes()
    assert (got_n or got_c).info["scratch_allocated_gb"] > 0
    if name.endswith("-roi-timeout"):
        assert got_n.info["roi"] is None
    elif name in _FILL:
        assert branch["ram"] >= 1 and branch["ooc"] >= 1, branch


def test_run_segmentation_ooc_lends_each_model_for_its_own_compartment_only(tmp_path, monkeypatch, cupy_on_numpy):  # noqa: F811
    """With a model pool, each compartment's model is borrowed for its eval and returned before the next one, as
    run_segmentation does -- other workers on the device are not kept waiting through the whole run."""
    import tifffile

    monkeypatch.setattr(orch, "set_gpu_device", lambda *a, **k: None)
    monkeypatch.delenv(memfix.ENV, raising=False)
    monkeypatch.setenv("BFS_SEG_OOC_DIR", str(tmp_path / "scratch"))
    shape = (12, 200, 180)
    src, cyto = tmp_path / "img_S0_C1_T0001.tif", tmp_path / "img_S0_C0_T0001.tif"
    tifffile.imwrite(src, _colony(shape, 1, 30), compression="zstd", photometric="minisblack")
    tifffile.imwrite(cyto, _colony(shape, 2, 38, amp=5000), compression="zstd", photometric="minisblack")
    events: list[tuple[str, str]] = []

    def borrow(cache, device, role):
        events.append(("borrow", role))
        return _model()

    def give_back(cache, device, role, model):
        events.append(("return", role))

    monkeypatch.setattr(orch, "_borrow_model_from_pool", borrow)
    monkeypatch.setattr(orch, "_return_model_to_pool", give_back)
    nuclei, cells, _, _ = orch.run_segmentation(
        raw_path=str(src),
        project_root=str(tmp_path),
        params={**_BASE, **_CELLS, "seg_memfix": "ooc"},
        nuclei_input_override=str(src),
        cyto_input_override=str(cyto),
        output_dir_override=str(tmp_path / "out"),
        model_cache=({}, {}),
        nuclei_channel=1,
        cyto_channel=0,
    )
    assert isinstance(nuclei, ooc.OocMasks) and isinstance(cells, ooc.OocMasks)
    assert events == [("borrow", "nuclei"), ("return", "nuclei"), ("borrow", "cyto"), ("return", "cyto")]


def test_run_segmentation_ooc_reports_each_compartments_network_passes(tmp_path, monkeypatch, cupy_on_numpy):  # noqa: F811
    """A job watching an out-of-core run on the anchored grid (the default) hears each compartment's tiles
    under its own label, to the last tile."""
    import tifffile

    from bfs2.segmentation import network_progress
    from bfs2.segmentation.network_progress import NetworkProgress

    monkeypatch.setattr(orch, "set_gpu_device", lambda *a, **k: None)
    monkeypatch.delenv(memfix.ENV, raising=False)
    monkeypatch.setenv("BFS_SEG_OOC_DIR", str(tmp_path / "scratch"))
    monkeypatch.setattr(network_progress, "NOTIFY_INTERVAL_S", 0.0)
    shape = (12, 200, 180)
    src, cyto = tmp_path / "img_S0_C1_T0001.tif", tmp_path / "img_S0_C0_T0001.tif"
    tifffile.imwrite(src, _colony(shape, 1, 30), compression="zstd", photometric="minisblack")
    tifffile.imwrite(cyto, _colony(shape, 2, 38, amp=5000), compression="zstd", photometric="minisblack")
    heard: dict[object, list[NetworkProgress | None]] = {}

    def listener(key: object, progress: NetworkProgress | None) -> None:
        heard.setdefault(key, []).append(progress)

    network_progress.add_listener(listener)
    try:
        orch.run_segmentation(
            raw_path=str(src),
            project_root=str(tmp_path),
            params={**_BASE, **_CELLS, "seg_memfix": "ooc", "seg_tile_grid": "anchored"},
            nuclei_input_override=str(src),
            cyto_input_override=str(cyto),
            output_dir_override=str(tmp_path / "out"),
            nuclei_cp_model=_model(),
            cyto_cp_model=_model(),
            nuclei_channel=1,
            cyto_channel=0,
        )
    finally:
        network_progress.remove_listener(listener)
    reports = list(heard.values())
    assert [r[0].label for r in reports if r[0] is not None] == ["nuclei", "cells"]
    for compartment in reports:
        assert compartment[-1] is None  # the lease, and with it the scope, ended
        last = compartment[-2]
        assert last is not None and last.done == last.total > 0


def test_run_segmentation_ooc_refuses_an_unreproduced_option(tmp_path, monkeypatch):
    import tifffile

    monkeypatch.setattr(orch, "set_gpu_device", lambda *a, **k: None)
    monkeypatch.delenv(memfix.ENV, raising=False)
    src = tmp_path / "img_C1_T0001.tif"
    tifffile.imwrite(src, np.zeros((6, 40, 40), np.uint16), photometric="minisblack")
    with pytest.raises(ooc.OocNotSupported, match="object filtering"):
        orch.run_segmentation(
            raw_path=str(src),
            project_root=str(tmp_path),
            params={**_BASE, "seg_memfix": "ooc", "seg_obj_filtering": "True"},
            nuclei_input_override=str(src),
            nuclei_cp_model=_model(),
        )


def test_composite_nuclei_channel_is_the_nuclei_input_normalised_in_place():
    """run_segmentation feeds the cell eval the nuclei volume AFTER the nuclei eval's normalize_img changed it in place
    (convert_image returns a view of a float32 input). The out-of-core composite chains the two normalisations; with
    stretch values that do not clip, this differs bit-wise from normalising the stretched nuclei once."""
    from cellpose import transforms

    from bfs2.segmentation.channel_utils import create_composite_image
    from bfs2.segmentation.percentile_stretch import normalize_then_filter

    rng = np.random.default_rng(0)
    shape = (17, 58, 50)  # here normalising the normalised nuclei again moves 65 values by an ulp
    raw_n = rng.gamma(2.0, 900.0, shape).clip(0, 65535).astype(np.uint16)
    raw_c = np.random.default_rng(1).gamma(2.0, 600.0, shape).clip(0, 65535).astype(np.uint16)
    box = (0, 17, 0, 58, 0, 50)
    zs, ys, xs = slice(0, 17), slice(0, 58), slice(0, 50)
    lo, hi = 50.0, 30000.0  # wide enough that nothing clips at 1
    nuc = normalize_then_filter(raw_n, percentile=(1.0, 90.0), percentile_values=(lo, hi))[zs, ys, xs].copy()
    cyto = normalize_then_filter(raw_c, percentile=(1.0, 90.0), percentile_values=(lo, hi))[zs, ys, xs].copy()
    x = transforms.convert_image(nuc, channel_axis=None, z_axis=0, do_3D=True)
    transforms.normalize_img(x, normalize=True, norm3D=True)  # the nuclei eval: in place on nuc
    comp = create_composite_image(nuc, cyto)
    ref = transforms.normalize_img(
        transforms.convert_image(comp, channel_axis=1, z_axis=0, do_3D=True), normalize=True, norm3D=True
    )
    budget = 1 << 20
    n0 = ooc_net.ChannelMap(ooc_net.Stretch(lo, hi))
    c0 = ooc_net.ChannelMap(ooc_net.Stretch(lo, hi))
    n1 = n0.then(ooc_net.fit_normalize99(raw_n, box, n0, budget))
    maps = [
        c0.then(ooc_net.fit_normalize99(raw_c, box, c0, budget)),
        n1.then(ooc_net.fit_normalize99(raw_n, box, n1, budget)),
    ]
    got = ooc_net.NetInput([raw_c, raw_n], maps, box).block(slice(None), slice(None), slice(None))
    assert _same(got, ref)
    once = n0.then(ooc_net.fit_normalize99(raw_n, box, n0, budget))
    other = ooc_net.NetInput([raw_n], [once], box).block(slice(None), slice(None), slice(None))[..., 0]
    assert not _same(other, ref[..., 1]), "the test must tell the two orders apart"


@pytest.mark.slow
@pytest.mark.parametrize("name", ["nuclei-ds2", "nuclei-ds2-anisotropy2", "cells-and-nuclei"])
def test_run_segmentation_ooc_with_tiled_yf_equals_the_unswitched_run(tmp_path, monkeypatch, cupy_on_numpy, name):  # noqa: F811
    """The same pipelines with yf in the tiled band-I/O store (Windows' default) instead of a memory map."""
    monkeypatch.setenv("BFS_SEG_OOC_TILED", "1")
    test_run_segmentation_ooc_equals_the_unswitched_run(tmp_path, monkeypatch, cupy_on_numpy, name)


_MERGE = {
    "seg_merge_fragments": "True",
    "seg_merge_union_max_um3": "25000",
    "seg_merge_min_volume_um3": "2000",
    "seg_merge_rounds": "2",
    "voxel_xy_um": "1.0",
    "voxel_z_um": "1.0",
}


@pytest.mark.slow
@pytest.mark.parametrize("name", ["nuclei-ds2", "cells-and-nuclei"])
def test_run_segmentation_ooc_with_fragment_merge_equals_the_unswitched_run(tmp_path, monkeypatch, cupy_on_numpy, name):  # noqa: F811
    """seg_merge_fragments: the out-of-core run merges its full-resolution nuclei slab by slab (before the
    harmonisation when cells are segmented, as in RAM) and gives the unswitched run's masks and files."""
    from bfs2.segmentation import fragment_merge as fm

    audits: list[dict] = []
    real = fm.merge_oversegmented_nuclei

    def spy(masks, **kw):
        out, audit = real(masks, **{**kw, "use_gpu": False})  # cupy is numpy here; the GPU path has its own tests
        audits.append(audit.as_dict())
        return out, audit

    monkeypatch.setattr(fm, "merge_oversegmented_nuclei", spy)
    shape, extra, two = _PIPELINES[name]
    monkeypatch.setitem(_PIPELINES, name, (shape, {**extra, **_MERGE}, two))
    test_run_segmentation_ooc_equals_the_unswitched_run(tmp_path, monkeypatch, cupy_on_numpy, name)
    assert len(audits) == 2 and audits[0] == audits[1]
    assert audits[0]["labels_out"] < audits[0]["labels_in"], "the merge must change the nuclei"
