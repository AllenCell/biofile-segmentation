"""Band-streamed run_3D must give Cellpose's run_3D / _run_net / eval bit for bit, with RAM bounded by a band.

The network is a small deterministic stand-in whose output for a tile depends on every pixel of the
tile (a tile mean) and on the position inside it (ramps), so a tile cut from the wrong place, padded
differently, averaged over a different set of tiles, or added in a different order changes ``yf``.
``bsize=32`` gives several tiles per plane on small volumes; the end-to-end masks tests use a real
``CellposeModel`` (with the stand-in as its network) and Cellpose's own tile size. CI has neither torch
nor Cellpose: test_band_run3d_ci.py covers the engine there with a fake ``cellpose`` package.
"""

import gc
import shutil
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
cellpose_core = pytest.importorskip("cellpose.core")

from cellpose import models as cellpose_models  # noqa: E402

from bfs2.segmentation import band_run3d  # noqa: E402
from bfs2.segmentation.band_run3d import (  # noqa: E402
    CELLPOSE_VERSION,
    cellpose_batch_of,
    cellpose_internals_changed,
    run_3D_banded,
    run_net_3d,
    scratch_array,
    tile_aligned_bands,
)
from bfs2.segmentation.cellpose_eval import run_cellpose_eval  # noqa: E402

pytestmark = pytest.mark.unit

BSIZE = 32


@pytest.fixture(autouse=True)
def _yf_in_ram(monkeypatch, tmp_path):
    """yf in RAM unless a test sets its own place; anything auto-placed on disk lands under tmp_path."""
    monkeypatch.setenv("BFS_SEG_BAND_DIR", "ram")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


_Module: Any = torch.nn.Module  # importorskip'd: mypy cannot see torch's classes here


class _TileNet(_Module):
    """Flows up the blurred image plus tile-mean x position terms; cellprob from brightness plus the tile mean.

    Every op is per sample with a fixed summation order, so a tile's output does not depend on its
    batch (asserted in ``test_stand_in_is_batch_invariant``). ``extra`` adds the dependences a GPU
    network might have: on the batch size, the slot in the batch, or the batch-mates' values.
    ``partial_slot`` is what TensorRT FP16 showed on the lattice: size-dependent, and slot-dependent
    only in batches smaller than the full ``full``.
    """

    def __init__(self, extra: str | None = None, full: int = 8):
        super().__init__()
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.extra = extra
        self.full = full

    def forward(self, X):
        B, C, h, w = X.shape
        img = (X * torch.arange(1, C + 1, dtype=X.dtype).view(1, C, 1, 1)).sum(dim=1, keepdim=True)
        blur = torch.nn.functional.avg_pool2d(img, 5, stride=1, padding=2)
        gy, gx = torch.gradient(blur, dim=(2, 3))
        tmean = torch.nn.functional.avg_pool2d(img, (h, w))
        ry = torch.linspace(-1.0, 1.0, h).view(1, 1, h, 1)
        rx = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, w)
        prob = 16.0 * (blur - 0.3) + tmean
        if self.extra == "size":
            prob = prob + 1e-3 * B
        elif self.extra == "slot":
            prob = prob + 1e-3 * torch.arange(B, dtype=X.dtype).view(B, 1, 1, 1)
        elif self.extra == "mates":
            prob = prob + 1e-2 * X.mean()
        elif self.extra == "partial_slot":
            prob = prob + 1e-3 * B
            if B < self.full:
                prob = prob + 1e-3 * torch.arange(B, dtype=X.dtype).view(B, 1, 1, 1)
        y = torch.cat([gy * 40.0 + 0.05 * tmean * ry, gx * 40.0 + 0.05 * tmean * rx, prob], dim=1)
        return y, torch.zeros(B, 256)


def _volume(shape, nchan=1, seed=0) -> np.ndarray:
    """(Z, Y, X, nchan) float32: noise plus a few blobs, channel c scaled by (1 + c) / 2."""
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.indices(shape)
    vol = rng.normal(0.05, 0.02, shape)
    for _ in range(6):
        cz, cy, cx = (rng.uniform(0, s) for s in shape)
        vol += np.exp(-(((zz - cz) * 1.5) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 4.0**2))
    vol = vol.astype(np.float32)
    return np.stack([vol * (0.5 + 0.5 * c) for c in range(nchan)], axis=-1)


def _model(net=None, backbone="sam_vitl"):
    model = cellpose_models.CellposeModel.__new__(cellpose_models.CellposeModel)
    model.device = torch.device("cpu")
    model.backbone = backbone
    model.pretrained_model = "tile-stand-in"
    model.net = net or _TileNet()
    return model


def _band_specs(Ly: int):
    """Band configurations: 1 row, sub-tile, about a tile, odd and irregular, tile-aligned, one band."""
    irregular, y = [], 0
    for n in (3, 17, 1, 40, 9):
        if y >= Ly:
            break
        irregular.append((y, min(Ly, y + n)))
        y = irregular[-1][1]
    if y < Ly:
        irregular.append((y, Ly))
    return [
        {"band_rows": 1},
        {"band_rows": 5},
        {"band_rows": 16},
        {"band_rows": BSIZE - 1},
        {"band_rows": BSIZE + 1},
        {"band_rows": 64},
        {},
        {"bands": irregular},
        {"bands": tile_aligned_bands(Ly, 40, BSIZE, 0.1, 1)},
    ]


# --------------------------------------------------------------------------------------------------
# yf vs core.run_3D
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("nchan", [1, 2])
@pytest.mark.parametrize(
    "shape,batch_size",
    [((7, 53, 41), 8), ((20, 70, 33), 3), ((40, 45, 38), 8), ((3, 97, 64), 5)],
    ids=["z<tile", "odd-bs3", "z>y", "thin-z"],
)
def test_run_3D_banded_yf_bit_identical_to_run_3D(shape, batch_size, nchan):
    imgs = _volume(shape, nchan)
    net = _TileNet()
    ref, ref_style = cellpose_core.run_3D(net, imgs.copy(), batch_size=batch_size, tile_overlap=0.1, bsize=BSIZE)
    for spec in _band_specs(shape[1]):
        stats = band_run3d._new_stats()
        yf, style = run_3D_banded(net, imgs, batch_size, False, 0.1, BSIZE, stats=stats, **spec)
        assert _same(yf, ref), f"yf differs for {spec}: max |d| {np.abs(yf - ref).max()}"
        assert _same(style, ref_style)
        assert stats["bands"] >= 1 and stats["tiles"] >= stats["cellpose_tiles"]
    assert _same(imgs, _volume(shape, nchan)), "the input must not be modified"


def _irregular_blocks(Ly: int, Lx: int):
    """Bands of 9, 1, 37 and the rest; each band its own x split, with 1-column and sub-tile blocks."""
    return [
        ((0, 9), [(0, 1), (1, 40), (40, Lx)]),
        ((9, 10), [(0, Lx)]),
        ((10, 47), [(0, 33), (33, 34), (34, Lx)]),
        ((47, Ly), [(0, 13), (13, 64), (64, Lx)]),
    ]


@pytest.mark.parametrize("nchan,batch_size", [(1, 8), (2, 5)])
@pytest.mark.parametrize("shape", [(7, 70, 90), (40, 52, 71)], ids=["z<tile", "z>tile"])
def test_run_3D_banded_2d_blocks_yf_bit_identical_to_run_3D(shape, nchan, batch_size):
    """Blocks in y AND x, narrower than a tile, irregular per band, and tile-aligned in both axes."""
    imgs = _volume(shape, nchan, seed=8)
    net = _TileNet()
    ref, _ = cellpose_core.run_3D(net, imgs, batch_size=batch_size, tile_overlap=0.1, bsize=BSIZE)
    Ly, Lx = shape[1:]
    yx = band_run3d._plane_axes(Ly, Lx, BSIZE, 0.1)
    aligned = [(y, band_run3d._aligned_ranges(yx[1], 1)) for y in band_run3d._aligned_ranges(yx[0], 2)]
    for spec in (
        {"band_rows": 20, "block_cols": 5},
        {"band_rows": 33, "block_cols": BSIZE + 1},
        {"blocks": _irregular_blocks(Ly, Lx)},
        {"blocks": aligned},
    ):
        stats = band_run3d._new_stats()
        yf, _ = run_3D_banded(net, imgs, batch_size, False, 0.1, BSIZE, stats=stats, **spec)
        assert _same(yf, ref), f"yf differs for {spec}: max |d| {np.abs(yf - ref).max()}"
        assert stats["blocks"] > stats["bands"]


@pytest.mark.parametrize("nchan,dtype", [(1, np.float32), (2, np.float32), (4, np.float32), (3, np.uint16)])
def test_x_cut_input_resize_equals_the_whole_volume_resize(nchan, dtype):
    """Every input block of the resized path is the crop of Cellpose's whole-volume resize_image_3d.

    A cv2 call on a column subset is not guaranteed to round like the full row (vector body vs scalar
    tail): resampling yf per x-block instead of per full y-plane gave different bits here.
    """
    from cellpose import transforms

    rng = np.random.default_rng(nchan)
    x = (rng.random((7, 23, 61, nchan)) * (1000 if dtype == np.uint16 else 1)).astype(dtype)
    whole = transforms.resize_image_3d(x, (16, 23, 61), no_channels=False)
    rows = band_run3d._ZResizedRows(x, 16)
    for y in ((0, 23), (3, 4), (5, 19)):
        for xr in ((0, 61), (0, 1), (1, 2), (7, 40), (13, 61), (60, 61), (2, 59)):
            assert _same(rows.block(y, xr), whole[:, y[0] : y[1], xr[0] : xr[1]]), (y, xr)


@pytest.mark.parametrize("anisotropy", [1.0, 2.0, 3.09])
def test_run_net_3d_2d_blocks_equal_model_run_net(anisotropy, tmp_path, monkeypatch):
    """x-blocks with the anisotropy resize: full-width y-plane resizes in, a staged band resampled out."""
    x = _volume((6, 60, 75), 2, seed=9)
    model = _model(backbone="cpdino")
    kw = {"batch_size": 8, "tile_overlap": 0.1, "bsize": BSIZE, "anisotropy": anisotropy}
    ref_dP, ref_cp, _ = model._run_net(x.copy(), rescale=1.0, resample=True, do_3D=True, **kw)
    blocks = _irregular_blocks(60, 75)
    for where in ("ram", tmp_path):
        monkeypatch.setenv("BFS_SEG_BAND_DIR", str(where))  # where yf and the staged band go
        stats = band_run3d._new_stats()
        dP, cp, _ = run_net_3d(model, x, blocks=blocks, stats=stats, **kw)
        assert _same(dP, ref_dP) and _same(cp, ref_cp), (anisotropy, where)
        assert isinstance(dP, np.memmap) == (where != "ram")
        assert stats["blocks"] == 10 and stats["bands"] == 4
        del dP, cp


def test_run_3D_banded_writes_into_a_memory_map(tmp_path):
    imgs = _volume((9, 61, 37), 2)
    net = _TileNet()
    ref, _ = cellpose_core.run_3D(net, imgs, batch_size=8, tile_overlap=0.1, bsize=BSIZE)
    out = scratch_array(ref.shape, tmp_path)
    yf, _ = run_3D_banded(net, imgs, 8, False, 0.1, BSIZE, band_rows=7, out=out)
    assert yf is out and isinstance(yf, np.memmap)
    assert _same(np.asarray(yf), ref)
    del yf, out
    gc.collect()
    assert list(tmp_path.iterdir()) == [], "the scratch file must be gone once the map is released"


def test_stand_in_is_batch_invariant():
    """The CPU stand-in's tile output depends on the tile alone (precondition of the 'pack' policy).

    The same check runs on the GPU network and the TensorRT engine (work/segband/t_bi.py).
    """
    rng = np.random.default_rng(3)
    tiles = rng.normal(size=(9, 2, BSIZE, BSIZE)).astype(np.float32)
    net = _TileNet()
    alone = [cellpose_core._forward(net, tiles[i : i + 1])[0][0] for i in range(9)]
    together, _ = cellpose_core._forward(net, tiles)
    shuffled, _ = cellpose_core._forward(net, tiles[::-1].copy())
    for i in range(9):
        assert _same(together[i], alone[i]) and _same(shuffled[8 - i], alone[i])


@pytest.mark.parametrize(
    "extra,exact",
    [
        (None, {"pack", "same_size", "same_slot"}),
        ("size", {"same_size", "same_slot"}),
        ("partial_slot", {"same_size", "same_slot"}),
        ("slot", {"same_slot"}),
        ("mates", set()),
    ],
)
def test_batch_policies_reproduce_what_they_promise(extra, exact):
    """pack needs batch invariance; same_size tolerates batch-size dependence plus slot dependence in
    smaller-than-full batches; same_slot tolerates slot dependence at every size."""
    imgs = _volume((6, 75, 40), 1, seed=1)
    net = _TileNet(extra)
    ref, _ = cellpose_core.run_3D(net, imgs, batch_size=8, tile_overlap=0.1, bsize=BSIZE)
    for policy in ("pack", "same_size", "same_slot"):
        for layout in ({"band_rows": 11}, {"band_rows": 30, "block_cols": 13}):
            stats = band_run3d._new_stats()
            yf, _ = run_3D_banded(net, imgs, 8, False, 0.1, BSIZE, batch_policy=policy, stats=stats, **layout)
            assert _same(yf, ref) == (policy in exact), f"{policy} {layout} with a {extra}-dependent network"
            if policy == "same_size":  # this volume has smaller-than-full Cellpose batches (plane remainders)
                assert 0 < stats["slotted_forwards"] < stats["forwards"]


def test_cellpose_batch_of_matches_run_net(monkeypatch):
    """Batch sizes and slots predicted per tile equal the batches core.run_net actually forms."""
    seen: list[int] = []
    real = cellpose_core._forward

    def recording(net, x):
        seen.append(x.shape[0])
        return real(net, x)

    monkeypatch.setattr(cellpose_core, "_forward", recording)
    for planes, (a, b), batch_size in [(7, (40, 70), 8), (5, (200, 150), 8), (3, (33, 33), 32)]:
        imgs = np.random.default_rng(0).normal(size=(planes, a, b, 1)).astype(np.float32)
        seen.clear()
        cellpose_core.run_net(_TileNet(), imgs, batch_size=batch_size, tile_overlap=0.1, bsize=BSIZE)
        ya, yb = band_run3d._plane_axes(a, b, BSIZE, 0.1)
        ntiles = len(ya.starts) * len(yb.starts)
        predicted: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for p in range(planes):
            for t in range(ntiles):
                size, slot, bid = cellpose_batch_of(p, t, planes, ntiles, batch_size)
                predicted.setdefault(bid, []).append((size, slot))
        sizes = []
        for members in predicted.values():
            assert len({s for s, _ in members}) == 1
            assert sorted(slot for _, slot in members) == list(range(len(members)))
            sizes.append(members[0][0])
        assert sizes == seen and all(len(m) == m[0][0] for m in predicted.values())


def test_tile_aligned_bands_add_one_tile_row_per_cut():
    Lz, Ly, Lx = 5, 300, 40
    imgs = _volume((Lz, Ly, Lx), 1, seed=2)
    net = _TileNet()
    ref, _ = cellpose_core.run_3D(net, imgs, batch_size=8, tile_overlap=0.1, bsize=BSIZE)
    yx = band_run3d._plane_axes(Ly, Lx, BSIZE, 0.1)
    zy = band_run3d._plane_axes(Lz, Lx, BSIZE, 0.1)
    zx = band_run3d._plane_axes(Lz, Ly, BSIZE, 0.1)
    ny = len(yx[0].starts)
    for k in (1, 2, 3, ny):
        bands = tile_aligned_bands(Ly, Lx, BSIZE, 0.1, k)
        cuts = [b for b, _ in bands[1:]]
        assert [a for a, _ in bands] == [0, *cuts] and bands[-1][1] == Ly
        assert set(cuts) <= {s - yx[0].pad for s in yx[0].starts}
        stats = band_run3d._new_stats()
        yf, _ = run_3D_banded(net, imgs, 8, False, 0.1, BSIZE, bands=bands, stats=stats)
        assert _same(yf, ref)
        rows = ny + len(bands) - 1  # y tile rows run in the YX and ZX passes
        expected = Lz * rows * len(yx[1].starts) + Ly * len(zy[0].starts) * len(zy[1].starts)
        expected += Lx * len(zx[0].starts) * rows
        assert stats["tiles"] == expected


# --------------------------------------------------------------------------------------------------
# dP / cellprob vs CellposeModel._run_net (anisotropy resize in, resample out)
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape,nchan,anisotropy,dtype",
    [
        ((9, 47, 35), 1, 1.0, np.float32),
        ((9, 47, 35), 2, 2.0, np.float32),
        ((7, 66, 30), 1, 3.09, np.float32),
        ((11, 40, 52), 2, 1.5, np.float32),
        ((6, 38, 29), 1, None, np.float32),
        ((10, 41, 33), 1, 1.04, np.float32),  # int(10 * 1.04) == 10: no resize in either direction
        ((8, 45, 31), 1, 2.5, np.uint16),  # normalize=False input: cv2 resizes uint16, tiles cast to float32
    ],
)
def test_run_net_3d_equals_model_run_net(shape, nchan, anisotropy, dtype, tmp_path):
    x = _volume(shape, nchan, seed=4)
    if dtype == np.uint16:
        x = (x * 20000).astype(np.uint16)
    x0 = x.copy()
    model = _model(backbone="cpdino")
    kwargs = {"batch_size": 8, "augment": False, "tile_overlap": 0.1, "bsize": BSIZE, "anisotropy": anisotropy}
    ref_dP, ref_cp, ref_st = model._run_net(x.copy(), rescale=1.0, resample=True, do_3D=True, **kwargs)
    Ly = shape[1]
    for extra in ({"bands": [(0, 4), (4, 5), (5, Ly)]}, {"band_tile_rows": 1}, {"scratch_dir": tmp_path}):
        dP, cp, st = run_net_3d(model, x, **kwargs, **extra)
        assert _same(dP, ref_dP) and _same(cp, ref_cp) and _same(st, ref_st), extra
        assert isinstance(dP, np.memmap) == ("scratch_dir" in extra)
    assert _same(x, x0), "the input must not be modified"


# --------------------------------------------------------------------------------------------------
# masks: run_cellpose_eval with BFS_SEG_MEMFIX=band vs CellposeModel.eval
# --------------------------------------------------------------------------------------------------


@pytest.fixture
def flow_calls(monkeypatch):
    from cellpose import dynamics

    calls = []
    real = dynamics.follow_flows

    def _recording(dP, inds, niter=200, device=None):
        calls.append((np.array(dP), tuple(np.array(i) for i in inds), niter))
        return real(dP, inds, niter=niter, device=device)

    monkeypatch.setattr(dynamics, "follow_flows", _recording)
    return calls


@pytest.fixture
def band_calls(monkeypatch):
    calls = []
    real = band_run3d.run_net_3d

    def _spy(*a, **k):
        stats = k.setdefault("stats", band_run3d._new_stats())
        out = real(*a, **k)
        calls.append({**stats, "memmap": isinstance(out[0], np.memmap)})
        return out

    monkeypatch.setattr(band_run3d, "run_net_3d", _spy)
    return calls


def _eval_volume(shape=(10, 300, 36), channels=None, seed=0):
    """(Z, Y, X) or (Z, C, Y, X) float32 with blobs along y, long enough in y for two 256-tiles."""
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.indices(shape)
    vol = rng.normal(0.05, 0.02, shape)
    for cy in range(15, shape[1], 34):
        cz, cx = rng.uniform(2, shape[0] - 2), rng.uniform(8, shape[2] - 8)
        vol += np.exp(-(((zz - cz) * 1.5) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 4.0**2))
    vol = vol.astype(np.float32)
    if channels:
        vol = np.stack([vol * (0.5 + 0.5 * c) for c in range(channels)], axis=1)
    return vol


_BASE = {"batch_size": 8, "z_axis": 0, "flow_threshold": 0.0, "cellprob_threshold": 0.0, "min_size": 20, "niter": 0}


@pytest.mark.parametrize(
    "extra,env",
    [
        ({"flow3D_smooth": 0, "anisotropy": 1.0, "normalize": True, "channel_axis": None}, {"batch": "pack"}),
        ({"flow3D_smooth": 2.0, "anisotropy": 2.0, "normalize": True, "channel_axis": None}, {}),
        ({"flow3D_smooth": [2.0, 1.0, 1.0], "anisotropy": 1.5, "normalize": True, "channel_axis": 1}, {}),
        ({"flow3D_smooth": 0, "anisotropy": 3.09, "normalize": True, "channel_axis": None}, {"dir": True}),
        ({"flow3D_smooth": 1.0, "anisotropy": 1.0, "normalize": False, "channel_axis": None}, {"batch": "same_slot"}),
    ],
    ids=["no-smooth", "smooth-aniso2", "composite-zsmooth", "aniso3.09-memmap", "same-slot"],
)
def test_run_cellpose_eval_band_masks_equal_model_eval(flow_calls, band_calls, monkeypatch, tmp_path, extra, env):
    kwargs = {**_BASE, **extra}
    volume = _eval_volume(channels=2 if extra["channel_axis"] == 1 else None)
    ref = _model().eval(volume.copy(), do_3D=True, **kwargs)[0]
    ref_calls = list(flow_calls)
    flow_calls.clear()

    monkeypatch.setenv("BFS_SEG_MEMFIX", "band")
    monkeypatch.setenv("BFS_SEG_BAND_TILE_ROWS", "1")
    if env.get("dir"):
        monkeypatch.setenv("BFS_SEG_BAND_DIR", str(tmp_path))
    if env.get("batch"):
        monkeypatch.setenv("BFS_SEG_BAND_BATCH", env["batch"])
    masks = run_cellpose_eval(_model(), volume.copy(), do_3D=True, **kwargs)

    assert _same(masks, ref)
    assert len(np.unique(ref)) >= 4, "the stand-in network must produce several objects"
    assert len(band_calls) == 1 and band_calls[0]["bands"] == 2, "two 256-row tiles in y -> two bands"
    assert band_calls[0]["memmap"] == bool(env.get("dir"))
    assert len(flow_calls) == len(ref_calls) == 1
    (field, inds, niter), (ref_field, ref_inds, ref_niter) = flow_calls[0], ref_calls[0]
    assert _same(field, ref_field) and niter == ref_niter
    assert all(_same(a, b) for a, b in zip(inds, ref_inds, strict=True))


def test_run_cellpose_eval_2d_blocks_masks_equal_model_eval(flow_calls, band_calls, monkeypatch):
    """A RAM budget too small for one tile row at full width: bands cut in x, masks unchanged."""
    kwargs = {**_BASE, "flow3D_smooth": 1.0, "anisotropy": 2.0, "normalize": True, "channel_axis": None}
    volume = _eval_volume(shape=(5, 270, 270), seed=3)
    ref = _model().eval(volume.copy(), do_3D=True, **kwargs)[0]
    ref_calls = list(flow_calls)
    flow_calls.clear()
    monkeypatch.setenv("BFS_SEG_MEMFIX", "band")
    monkeypatch.setenv("BFS_SEG_BAND_RAM_GB", "0.001")
    masks = run_cellpose_eval(_model(), volume.copy(), do_3D=True, **kwargs)
    assert _same(masks, ref) and len(np.unique(ref)) >= 4
    assert band_calls[0]["bands"] == 2 and band_calls[0]["blocks"] == 4, band_calls
    assert len(flow_calls) == 1 and _same(flow_calls[0][0], ref_calls[0][0])


def test_run_cellpose_eval_without_the_flag_uses_cellposes_run_net(band_calls, monkeypatch):
    monkeypatch.delenv("BFS_SEG_MEMFIX", raising=False)
    run_cellpose_eval(
        _model(),
        _eval_volume(shape=(6, 60, 30)),
        do_3D=True,
        anisotropy=1.0,
        normalize=True,
        channel_axis=None,
        **_BASE,
    )
    assert band_calls == []


# --------------------------------------------------------------------------------------------------
# band + block: the whole bounded-memory 3-D path (band-streamed run_3D feeding the block engine)
# vs CellposeModel.eval
# --------------------------------------------------------------------------------------------------

_EVAL_CASES = [
    ({"flow3D_smooth": 0, "anisotropy": 1.0, "normalize": True, "channel_axis": None}, {"batch": "pack"}),
    ({"flow3D_smooth": 2.0, "anisotropy": 2.0, "normalize": True, "channel_axis": None}, {}),
    ({"flow3D_smooth": [2.0, 1.0, 1.0], "anisotropy": 1.5, "normalize": True, "channel_axis": 1}, {}),
    ({"flow3D_smooth": 0, "anisotropy": 3.09, "normalize": True, "channel_axis": None}, {"dir": True}),
    ({"flow3D_smooth": 1.0, "anisotropy": 1.0, "normalize": False, "channel_axis": None}, {"batch": "same_slot"}),
]
_EVAL_IDS = ["no-smooth", "smooth-aniso2", "composite-zsmooth", "aniso3.09-memmap", "same-slot"]


@pytest.fixture
def block_calls(monkeypatch):
    """Each compute_masks_blockwise call: its flow source, kwargs and certificate (stats).

    ``block_calls.small = True`` runs the engine on small cores with a tiny halo, so trajectories leave
    their staged box and the halo doublings and the point-wise fallback run too.
    """
    from bfs2.segmentation import blockwise_dynamics as bd

    real = bd.compute_masks_blockwise

    class _Calls(list):
        small = False

    calls = _Calls()

    def _spy(flows, **kwargs):
        if calls.small:
            kwargs.update(block=(4, 48, 12), halo=2)
        stats = kwargs.setdefault("stats", {})
        out = real(flows, **kwargs)
        calls.append({"source": flows, "kwargs": kwargs, "stats": dict(stats)})
        return out

    monkeypatch.setattr(bd, "compute_masks_blockwise", _spy)
    return calls


def _force_engine(monkeypatch, engine: str) -> None:
    from bfs2.segmentation import blockwise_dynamics as bd

    real = bd._select_engine
    monkeypatch.setattr(bd, "_select_engine", lambda _engine, device: real(engine, device))


@pytest.mark.parametrize("engine", ["block", "global_torch"])
@pytest.mark.parametrize("extra,env", _EVAL_CASES, ids=_EVAL_IDS)
def test_run_cellpose_eval_band_and_block_masks_equal_model_eval(
    flow_calls, band_calls, block_calls, monkeypatch, tmp_path, extra, env, engine
):
    """seg_memfix band,block: band's yf (RAM or memory map) feeds the block engine; masks bitwise model.eval's."""
    from bfs2.segmentation.blockwise_dynamics import ForegroundFlowSource

    kwargs = {**_BASE, **extra}
    volume = _eval_volume(channels=2 if extra["channel_axis"] == 1 else None)
    ref = _model().eval(volume.copy(), do_3D=True, **kwargs)[0]
    flow_calls.clear()

    monkeypatch.setenv("BFS_SEG_MEMFIX", "band,block")
    monkeypatch.setenv("BFS_SEG_BAND_TILE_ROWS", "1")
    if env.get("dir"):
        monkeypatch.setenv("BFS_SEG_BAND_DIR", str(tmp_path))
    if env.get("batch"):
        monkeypatch.setenv("BFS_SEG_BAND_BATCH", env["batch"])
    _force_engine(monkeypatch, engine)
    block_calls.small = engine == "block"
    masks = run_cellpose_eval(_model(), volume.copy(), do_3D=True, **kwargs)

    assert _same(masks, ref)
    assert len(np.unique(ref)) >= 4, "the stand-in network must produce several objects"
    assert len(band_calls) == 1 and band_calls[0]["bands"] == 2
    assert band_calls[0]["memmap"] == bool(env.get("dir"))
    assert flow_calls == [], "the block engine replaces Cellpose's follow_flows"
    (call,) = block_calls
    assert call["stats"]["engine"] == engine and call["stats"]["points"] > 0
    assert isinstance(call["source"], ForegroundFlowSource)
    if env.get("dir") and not extra["flow3D_smooth"]:
        assert isinstance(call["source"].dP, np.memmap), "unsmoothed flows are read from band's memory-mapped yf"
    if engine == "block":
        assert sum(call["stats"]["escaped_per_level"]) > 0, "small cores must exercise the halo resumes"


def test_run_cellpose_eval_2d_blocks_and_block_engine_masks_equal_model_eval(band_calls, block_calls, monkeypatch):
    """A RAM budget below one tile row at full width (bands cut in x) with the block engine: masks unchanged."""
    kwargs = {**_BASE, "flow3D_smooth": 1.0, "anisotropy": 2.0, "normalize": True, "channel_axis": None}
    volume = _eval_volume(shape=(5, 270, 270), seed=3)
    ref = _model().eval(volume.copy(), do_3D=True, **kwargs)[0]
    monkeypatch.setenv("BFS_SEG_MEMFIX", "band,block")
    monkeypatch.setenv("BFS_SEG_BAND_RAM_GB", "0.001")
    block_calls.small = True
    masks = run_cellpose_eval(_model(), volume.copy(), do_3D=True, **kwargs)
    assert _same(masks, ref) and len(np.unique(ref)) >= 4
    assert band_calls[0]["bands"] == 2 and band_calls[0]["blocks"] == 4, band_calls
    assert len(block_calls) == 1 and block_calls[0]["stats"]["engine"] == "block"


def test_run_cellpose_eval_block_without_foreground_returns_cellposes_empty_masks(block_calls, monkeypatch):
    kwargs = {**_BASE, "cellprob_threshold": 50.0, "flow3D_smooth": 2.0, "anisotropy": 1.0, "normalize": True}
    volume = _eval_volume(shape=(6, 60, 30))
    ref = _model().eval(volume.copy(), do_3D=True, channel_axis=None, **kwargs)[0]
    monkeypatch.setenv("BFS_SEG_MEMFIX", "band,block")
    masks = run_cellpose_eval(_model(), volume.copy(), do_3D=True, channel_axis=None, **kwargs)
    assert _same(masks, ref) and not ref.any()
    assert block_calls[0]["stats"]["points"] == 0


@pytest.mark.parametrize("channels", [None, 2], ids=["single", "composite"])
def test_eval_3d_flows_band_and_block_masks_equal_model_eval(
    band_calls, block_calls, flow_calls, monkeypatch, channels
):
    """The pipeline's call site: eval_3d_flows(return_flows=False) with band,block == model.eval's masks."""
    from bfs2.segmentation.cellpose_wrapper import eval_3d_flows

    kwargs = {
        "flow_threshold": 0.0,
        "cellprob_threshold": 0.0,
        "batch_size": 8,
        "anisotropy": 2.0,
        "min_size": 20,
        "flow3D_smooth": [2.0, 1.0, 1.0],
        "channel_axis": 1 if channels else None,
    }
    volume = _eval_volume(channels=channels)
    ref, ref_flows, _ = eval_3d_flows(_model(), volume.copy(), **kwargs)
    assert ref_flows is not None and band_calls == [] and block_calls == []
    flow_calls.clear()
    monkeypatch.setenv("BFS_SEG_MEMFIX", "band,block")
    masks, flows, styles = eval_3d_flows(_model(), volume.copy(), return_flows=False, **kwargs)
    assert _same(masks, ref) and len(np.unique(ref)) >= 4
    assert flows is None and styles is None
    assert len(band_calls) == 1 and len(block_calls) == 1 and flow_calls == []


def test_eval_3d_flows_block_without_lean_uses_model_evals_flows(block_calls, band_calls, monkeypatch):
    """seg_memfix block alone: model.eval(compute_masks=False) then the block engine; same masks, no band."""
    from bfs2.segmentation.cellpose_wrapper import eval_3d_flows

    kwargs = {"flow_threshold": 0.0, "cellprob_threshold": 0.0, "batch_size": 8, "anisotropy": 1.0, "min_size": 20}
    volume = _eval_volume(shape=(8, 120, 40))
    ref = eval_3d_flows(_model(), volume.copy(), **kwargs)[0]
    monkeypatch.setenv("BFS_SEG_MEMFIX", "block")
    masks, flows, _ = eval_3d_flows(_model(), volume.copy(), return_flows=False, **kwargs)
    assert _same(masks, ref) and len(np.unique(ref)) >= 3
    assert flows is not None, "without lean, model.eval's flows come back as before"
    assert band_calls == [] and len(block_calls) == 1


# --------------------------------------------------------------------------------------------------
# the whole pipeline: run_segmentation with every seg_memfix token vs none
# --------------------------------------------------------------------------------------------------


def _pipeline_volume(shape=(16, 600, 96), seed=11, spacing=70) -> np.ndarray:
    """uint16 blobs large enough to survive a 2x downsample, spread along y (two 256-tiles at ds 2).

    The CPU ROI keeps components above the 95th percentile and of at least 1000 voxels, so with an ROI the
    blobs must be few enough (``spacing=140``: four) that each one's share of that 5 % passes 1000 voxels."""
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.indices(shape)
    vol = rng.normal(400, 60, shape)
    for cy in range(spacing // 2 + 5, shape[1] - 20, spacing):
        cz, cx = rng.uniform(5, shape[0] - 5), rng.uniform(25, shape[2] - 25)
        vol += 9000 * np.exp(-(((zz - cz) * 1.2) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 8.0**2))
    return np.clip(vol, 0, 65535).astype(np.uint16)


@pytest.mark.parametrize("roi", ["True", "False"], ids=["roi", "no-roi"])
def test_run_segmentation_with_every_token_equals_the_unswitched_run(
    tmp_path, monkeypatch, band_calls, block_calls, roi
):
    """pct,lean,input,read,alloc,band,block through orchestrator.run_segmentation: the masks of the run with no
    token, bit for bit (CPU, a real CellposeModel with the stand-in network, a zstd TIFF on disk, downsample 2)."""
    import tifffile

    import bfs2.segmentation.orchestrator as orch
    from bfs2.segmentation import memfix
    from bfs2.tracking import file_utils

    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)  # "alloc" sets it; restored afterwards
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.setattr(orch, "set_gpu_device", lambda *a, **k: None)

    used: dict[str, int] = {"pct": 0, "read": 0}
    real_pct, real_read = orch.exact_percentiles, file_utils.read_tiff_volume

    def _pct(*a, **k):
        used["pct"] += 1
        return real_pct(*a, **k)

    def _read(*a, **k):
        used["read"] += 1
        return real_read(*a, **k)

    from bfs2.segmentation import percentile_stretch

    monkeypatch.setattr(orch, "exact_percentiles", _pct)  # the ROI stretch values
    monkeypatch.setattr(percentile_stretch, "exact_percentiles", _pct)  # the stretch without an ROI
    monkeypatch.setattr(file_utils, "read_tiff_volume", _read)
    src = tmp_path / "in" / "img_S0_C1_T0001.tif"
    src.parent.mkdir()
    volume = _pipeline_volume(spacing=140 if roi == "True" else 70)
    tifffile.imwrite(src, volume, compression="zstd", rowsperstrip=16, photometric="minisblack")
    params = {
        "seg_run_nuclei": "True",
        "seg_run_cyto": "False",
        "seg_nuclei_method": "3d_flows",
        "seg_use_gpu": "False",
        "seg_gpu_roi": "False",
        "seg_roi_enable": roi,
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
        "seg_tile_grid": "cellpose",  # the tokens reproduce Cellpose's own grid and eval (anchored: test_tile_grid.py)
    }

    def run(value: str, out: Path) -> np.ndarray:
        nuclei, _, _, _ = orch.run_segmentation(
            raw_path=str(src),
            project_root=str(out),
            params={**params, "seg_memfix": value},
            nuclei_input_override=str(src),
            output_dir_override=str(out),
            nuclei_cp_model=_model(),
        )
        return nuclei

    ref = run("", tmp_path / "off")
    assert memfix.tokens() == frozenset()
    assert (band_calls, block_calls, used) == ([], [], {"pct": 0, "read": 0}), "no token: the unswitched code ran"
    # ooc replaces this whole path (test_ooc*.py compares it with the unswitched run)
    every = ",".join(t for t in memfix.TOKENS if t not in ("block_cuda", "ooc"))
    got = run(every, tmp_path / "on")
    assert memfix.describe()["source"] == "seg_memfix" and "band" in memfix.describe()["tokens"]
    assert len(band_calls) == 1 and len(block_calls) == 1, "band and block must have run"
    assert used["read"] == 1 and used["pct"] >= 1, used
    assert _same(got, ref)
    assert len(np.unique(ref)) >= 4, "the stand-in network must find several nuclei"


# --------------------------------------------------------------------------------------------------
# memory: bounded by the band
# --------------------------------------------------------------------------------------------------


def _traced_peak(fn, *args, **kwargs) -> int:
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        fn(*args, **kwargs)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_band_peak_memory_is_flat_in_volume(tmp_path):
    """Same band, 4x the rows: the band engine's numpy peak stays put while run_3D's grows with the volume.

    ``yf`` goes to a memory map and the input is allocated before tracing, so the traced peak is
    the band engine's own working memory (tracemalloc sees numpy buffers, not torch's).
    """
    net = _TileNet()
    assert cellpose_internals_changed() == []  # warm the guard's cache: parsing Cellpose's modules is not the band
    peaks, cellpose_peaks, yf_bytes = [], [], []
    for Ly in (128, 512):
        imgs = _volume((16, Ly, 64), 1, seed=5)
        out = scratch_array((16, Ly, 64, 4), tmp_path)
        peaks.append(_traced_peak(run_3D_banded, net, imgs, 8, False, 0.1, BSIZE, band_rows=16, out=out))
        cellpose_peaks.append(_traced_peak(cellpose_core.run_3D, net, imgs, 8, False, 0.1, BSIZE))
        yf_bytes.append(out.nbytes)
        del out
    band_bytes = 16 * 16 * 64 * 16  # one band's yf slab: Lz x band_rows x Lx x 4 float32
    assert peaks[1] < 1.2 * peaks[0], f"band peak grew with the volume: {peaks}"
    assert peaks[1] < 3 * band_bytes + 2**18, f"band peak {peaks[1]} not bounded by the band ({band_bytes} B)"
    assert peaks[1] < 0.15 * yf_bytes[1], f"band peak {peaks[1]} not small next to yf {yf_bytes[1]}"
    assert cellpose_peaks[1] > 3.0 * cellpose_peaks[0] and cellpose_peaks[1] > yf_bytes[1], cellpose_peaks


def test_band_peak_memory_is_flat_with_the_per_band_z_resize(tmp_path):
    """The anisotropic path (input resized and yf resampled per band) is bounded by the band too."""
    model = _model(backbone="cpdino")
    assert cellpose_internals_changed() == []
    peaks, cellpose_peaks = [], []
    for Ly in (128, 1024):
        x = _volume((8, Ly, 64), 1, seed=6)
        bands = [(y, min(y + 16, Ly)) for y in range(0, Ly, 16)]
        kw = {"batch_size": 8, "tile_overlap": 0.1, "bsize": BSIZE, "anisotropy": 2.0}
        peaks.append(_traced_peak(run_net_3d, model, x, bands=bands, scratch_dir=tmp_path, **kw))
        cellpose_peaks.append(_traced_peak(model._run_net, x, do_3D=True, **kw))
    yf_bytes = 8 * 1024 * 64 * 16
    assert peaks[1] < 1.2 * peaks[0], f"band peak grew with the volume (8x the rows): {peaks}"
    assert peaks[1] < 0.25 * yf_bytes, f"band peak {peaks[1]} not small next to yf {yf_bytes}"
    assert cellpose_peaks[1] > 5.0 * cellpose_peaks[0] and cellpose_peaks[1] > 2 * yf_bytes, cellpose_peaks


@pytest.mark.parametrize("anisotropy", [1.0, 2.0])
def test_block_peak_memory_stays_within_the_budget_as_the_cross_section_grows(anisotropy, tmp_path):
    """Same budget, 4x the x extent: the planner cuts x and the traced peak stays under the budget.

    yf goes to a memory map; the input is allocated before tracing. Allowed on top of the budget:
    the returned styles (zeros, 1 KiB per x plane, as Cellpose returns them).
    """
    model = _model(backbone="cpdino")
    assert cellpose_internals_changed() == []
    budget = 3 << 20
    peaks, cellpose_peaks, cuts = [], [], []
    for Lx in (96, 384):
        x = _volume((6, 64, Lx), 1, seed=10)
        kw = {"batch_size": 8, "tile_overlap": 0.1, "bsize": BSIZE, "anisotropy": anisotropy}
        stats = band_run3d._new_stats()
        peaks.append(_traced_peak(run_net_3d, model, x, ram_budget=budget, scratch_dir=tmp_path, stats=stats, **kw))
        cuts.append((stats["bands"], stats["blocks"]))
        cellpose_peaks.append(_traced_peak(model._run_net, x, do_3D=True, **kw))
        assert peaks[-1] < budget + Lx * 1024, f"peak {peaks[-1]} over the {budget} B budget at Lx={Lx} ({cuts[-1]})"
    assert cuts[1][1] > cuts[1][0], f"the wide volume must be cut in x: {cuts}"
    assert cellpose_peaks[1] > 3.0 * cellpose_peaks[0] and cellpose_peaks[1] > 2 * budget, cellpose_peaks


# --------------------------------------------------------------------------------------------------
# guard: the Cellpose internals this mirrors
# --------------------------------------------------------------------------------------------------


def test_installed_cellpose_is_the_one_mirrored():
    """Fails when Cellpose changes any function band_run3d mirrors or relies on: re-validate, then re-pin."""
    from importlib.metadata import version

    assert version("cellpose") == CELLPOSE_VERSION
    assert cellpose_internals_changed() == []


def test_a_changed_cellpose_function_is_reported(tmp_path, monkeypatch):
    installed = Path(cellpose_core.__file__).parent
    src = tmp_path / "cellpose"
    src.mkdir()
    for module in ("core", "transforms", "models"):
        shutil.copy(installed / f"{module}.py", src)
    assert cellpose_internals_changed() == []
    monkeypatch.setattr(band_run3d, "_cellpose_dir", lambda: src)
    assert cellpose_internals_changed() == [], "an unchanged copy must hash the same"
    core_py = src / "core.py"
    text = core_py.read_text(encoding="utf-8")
    assert 'yf = np.zeros((*shape, 4), "float32")' in text
    edited = text.replace('yf = np.zeros((*shape, 4), "float32")', 'yf = np.ones((*shape, 4), "float32")')
    core_py.write_text(edited, encoding="utf-8")  # Cellpose's sources hold a (c) sign: never the platform codepage
    assert cellpose_internals_changed() == ["core.run_3D changed"]


def test_changed_internals_fall_back_to_cellpose_with_a_warning(monkeypatch, caplog):
    monkeypatch.setitem(band_run3d.MIRRORED_SOURCES, "core.run_net", "0" * 64)
    imgs = _volume((5, 40, 33), 1)
    net = _TileNet()
    ref, _ = cellpose_core.run_3D(net, imgs, batch_size=8, tile_overlap=0.1, bsize=BSIZE)
    stats = band_run3d._new_stats()
    with caplog.at_level("WARNING", logger="bfs2.segmentation.band_run3d"):
        yf, _ = run_3D_banded(net, imgs, 8, False, 0.1, BSIZE, band_rows=4, stats=stats)
        out = np.full(ref.shape, np.nan, np.float32)
        yf2, _ = run_3D_banded(net, imgs, 8, False, 0.1, BSIZE, band_rows=4, out=out)
        model = _model(backbone="cpdino")
        dP, cp, _ = run_net_3d(model, imgs, batch_size=8, bsize=BSIZE, anisotropy=2.0, band_tile_rows=1)
    assert _same(yf, ref) and yf2 is out and _same(out, ref) and stats["bands"] == 0
    ref_dP, ref_cp, _ = model._run_net(imgs, batch_size=8, bsize=BSIZE, anisotropy=2.0, do_3D=True)
    assert _same(dP, ref_dP) and _same(cp, ref_cp)
    assert sum("core.run_net changed" in r.getMessage() for r in caplog.records) == 3


@pytest.mark.parametrize(
    "kwargs,problem",
    [
        ({"augment": True}, "augment=True"),
        ({"tile_overlap": 0.04}, "tile_overlap=0.04"),
        ({"batch_policy": "x"}, "'x'"),
    ],
)
def test_unreproduced_options_fall_back_to_cellpose(kwargs, problem, caplog):
    imgs = _volume((4, 37, 35), 1)
    net = _TileNet()
    call = {"batch_size": 8, "augment": False, "tile_overlap": 0.1, "bsize": BSIZE, **kwargs}
    ref_kwargs = {k: v for k, v in call.items() if k != "batch_policy"}
    ref, _ = cellpose_core.run_3D(net, imgs, **ref_kwargs)
    with caplog.at_level("WARNING", logger="bfs2.segmentation.band_run3d"):
        yf, _ = run_3D_banded(net, imgs, band_rows=6, **call)
    assert _same(yf, ref)
    assert any(problem in r.getMessage() for r in caplog.records)


# --------------------------------------------------------------------------------------------------
# seg_tile_grid=anchored with Cellpose's own average_tiles / taper / _forward (test_tile_grid.py: the engine on CI)
# --------------------------------------------------------------------------------------------------


def _anchor(x, box, context=True):
    return band_run3d.Anchor((0, 0, 0), box, tuple(x.shape[:3]), context)


@pytest.mark.parametrize(
    "anchored,context",
    [(True, True), (True, False), (False, False)],
    ids=["halo", "base-fails", "cropped-cellpose-fails"],
)
@pytest.mark.parametrize("anisotropy", [1.0, 3.09])
def test_two_crops_get_identical_flows_on_their_overlap_through_cellposes_tiling(anchored, context, anisotropy):
    """Cellpose's own average_tiles / taper / _forward, a batch-size-dependent net: with seg_tile_grid_halo any two
    crops of one volume get bit-identical flows where they overlap (real context, absolute lattice, absolute z grid);
    the base mode (the crop only) and cropping first do not, near the faces."""
    x = _volume((14, 71, 66), 1, seed=7)
    b1, b2 = (2, 11, 4, 50, 9, 44), (5, 14, 20, 69, 0, 37)
    over = tuple(v for k in range(3) for v in (max(b1[2 * k], b2[2 * k]), min(b1[2 * k + 1], b2[2 * k + 1])))
    net = _TileNet("size", full=8)
    model = _model(net, backbone="cpdino")
    outs = []
    for b in (b1, b2):
        if anchored:
            outs.append(
                band_run3d.run_net_3d_anchored(
                    model, x, _anchor(x, b, context), batch_size=8, bsize=BSIZE, anisotropy=anisotropy
                )
            )
        else:
            crop = np.ascontiguousarray(x[b[0] : b[1], b[2] : b[3], b[4] : b[5]])
            dP, cp, _ = run_net_3d(
                model, crop, batch_size=8, bsize=BSIZE, anisotropy=anisotropy, bands=[(0, crop.shape[1])]
            )
            outs.append(np.concatenate([np.moveaxis(dP, 0, -1), cp[..., None]], axis=-1))
    sl = [tuple(slice(over[2 * k] - b[2 * k], over[2 * k + 1] - b[2 * k]) for k in range(3)) for b in (b1, b2)]
    assert _same(outs[0][sl[0]], outs[1][sl[1]]) is context


@pytest.mark.parametrize("context", [False, True], ids=["base", "halo"])
def test_run_cellpose_eval_anchored_masks_equal_in_ram_and_band_streamed(band_calls, monkeypatch, context):
    kwargs = {**_BASE, "flow3D_smooth": 1.0, "anisotropy": 1.0, "normalize": True, "channel_axis": None}
    volume = _eval_volume(shape=(6, 300, 40), seed=4)
    box = (0, 6, 37, 290, 3, 40)
    one = run_cellpose_eval(_model(), volume.copy(), do_3D=True, anchor=_anchor(volume, box, context), **kwargs)
    assert one.shape == (6, 253, 37) and len(np.unique(one)) >= 4
    monkeypatch.setenv("BFS_SEG_MEMFIX", "band,block")
    monkeypatch.setenv("BFS_SEG_BAND_TILE_ROWS", "1")
    banded = run_cellpose_eval(_model(), volume.copy(), do_3D=True, anchor=_anchor(volume, box, context), **kwargs)
    assert _same(banded, one)


@pytest.mark.parametrize(
    "mode,do_3D",
    [("halo", True), ("base", True), ("cellpose", True), ("halo", False)],
    ids=["3d-halo", "3d-base-fails", "3d-cellpose-fails", "2d-stitched-halo"],
)
def test_run_cellpose_eval_two_crops_get_the_same_masks_inside_both(mode, do_3D):
    """The whole evaluation (network, flows, pixel dynamics, masks, 2-D stitching) with seg_tile_grid_halo: two ROI
    crops of one volume give the same partition of the voxels a dynamics halo inside both; the base mode (crops less
    than a tile apart from these voxels see zeros past their faces) and the default 3-D (crop first) do not. (2-D crops
    happen to agree here on Cellpose's grid too; test_tile_grid's 2-D crop test shows the network differs.)"""
    vol = _eval_volume(shape=(8, 300, 60), seed=6)
    kw = {**_BASE, "flow3D_smooth": 0, "anisotropy": 1.0, "normalize": False, "channel_axis": None, "min_size": 5}
    if not do_3D:
        kw = {**kw, "stitch_threshold": 0.5}
    h = band_run3d.DYNAMICS_HALO
    b1, b2 = (0, 8, 0, 300 - 30, 0, 60), (0, 8, 25, 300, 0, 60)
    inner = (0, 8, 25 + h // 2, 300 - 30 - h // 2, 0, 60)  # inside both, away from both faces
    masks = []
    for b in (b1, b2):
        if mode != "cellpose":
            m = run_cellpose_eval(_model(), vol.copy(), do_3D=do_3D, anchor=_anchor(vol, b, mode == "halo"), **kw)
        else:
            crop = np.ascontiguousarray(vol[:, b[2] : b[3]])
            m = run_cellpose_eval(_model(), crop, do_3D=do_3D, **kw)
            m = m.reshape(crop.shape)
        masks.append(m[:, inner[2] - b[2] : inner[3] - b[2]])
    a, c = masks
    pairs = np.unique(np.stack([a.ravel(), c.ravel()]), axis=1)
    same = pairs.shape[1] == np.unique(a).size == np.unique(c).size and len(np.unique(a)) >= 3
    assert same is (mode == "halo")


@pytest.mark.gpu
def test_pixel_cuda_kernel_equals_the_numpy_step_with_escapes():
    """bfs_pixel_follow_block == _pixel_follow: the same displacements and stop steps over a box that points leave."""
    pytest.importorskip("cupy")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from bfs2.segmentation import blockwise_dynamics as bd
    from bfs2.segmentation import cuda_grid_sample
    from tests.test_segmentation.test_tile_grid import _sinks

    dP, prob = _sinks(shape=(20, 40, 36), seed=11, n=6)
    vshape = prob.shape
    lo, hi = (3, 5, 4), (17, 30, 28)
    st = bd._pixel_stage(dP[:, 3:17, 5:30, 4:28], prob[3:17, 5:30, 4:28], lo, 0.0)
    z, y, x = np.nonzero(prob[3:17, 5:30, 4:28] > 0)
    P = bd._pixel_points(z + 3, y + 5, x + 4)
    t0 = np.random.default_rng(0).integers(0, 20, z.size)
    P_np, P_gpu = P.copy(), P.copy()
    t_np = bd._pixel_follow(P_np, t0, 80, st, vshape)
    t_gpu = cuda_grid_sample.pixel_follow_block(P_gpu, t0, 80, st.im, st.lo, st.shape, vshape, 0)
    assert hi and (t_np < 80).any() and (t_np == 80).any(), "the box must stop some points and not others"
    assert np.array_equal(t_np, t_gpu) and np.array_equal(P_np, P_gpu)


@pytest.mark.gpu
def test_pixel_dynamics_on_cuda_equal_numpy():
    cp = pytest.importorskip("cupy")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from bfs2.segmentation import blockwise_dynamics as bd
    from tests.test_segmentation.test_tile_grid import _sinks

    dP, prob = _sinks(shape=(24, 60, 50), seed=9, n=8)
    kw = {"niter": 60, "cellprob_threshold": 0.0, "min_size": 5, "dynamics": "pixel", "block": (12, 20, 20), "halo": 3}
    on_cpu = bd.compute_masks_blockwise((dP, prob), device="cpu", **kw)
    on_gpu = bd.compute_masks_blockwise((dP, prob), device="cuda:0", **kw)
    assert cp is not None and _same(on_cpu, on_gpu) and on_cpu.max() >= 5


def test_eval_3d_flows_anchored_takes_bfss_evaluation_whatever_seg_memfix_says(band_calls, monkeypatch):
    from bfs2.segmentation.cellpose_wrapper import eval_3d_flows

    monkeypatch.delenv("BFS_SEG_MEMFIX", raising=False)
    volume = _eval_volume(shape=(6, 60, 30))
    kw = {"anisotropy": 1.0, "batch_size": 8, "min_size": 20, "flow3D_smooth": 0}
    masks, flows, styles = eval_3d_flows(
        _model(),
        volume,
        return_flows=False,
        anchor=band_run3d.Anchor((0, 0, 0), (0, 6, 4, 50, 9, 30), volume.shape, False),
        **kw,
    )
    assert flows is None and styles is None and masks.shape == (6, 46, 21) and not band_calls
    with pytest.raises(ValueError, match="seg_tile_grid=anchored needs"):
        eval_3d_flows(
            _model(),
            volume,
            return_flows=True,
            anchor=band_run3d.Anchor((0, 0, 0), (0, 6, 0, 60, 0, 30), volume.shape, False),
            **kw,
        )

    class _Wrapped(cellpose_models.CellposeModel):
        def eval(self, *a, **k):  # a wrapper model: lean_eval_supported refuses it
            raise AssertionError("must not run")

    wrapped = _Wrapped.__new__(_Wrapped)
    wrapped.__dict__.update(_model().__dict__)
    with pytest.raises(ValueError, match="plain Cellpose"):
        eval_3d_flows(
            wrapped,
            volume,
            return_flows=False,
            anchor=band_run3d.Anchor((0, 0, 0), (0, 6, 0, 60, 0, 30), volume.shape, False),
            **kw,
        )


@pytest.mark.parametrize("channels", [None, 2], ids=["one-channel", "nuclei+cell"])
@pytest.mark.parametrize("grid", ["anchored", "cellpose"])
def test_run_cellpose_eval_segments_a_single_plane_2d_dataset(grid, channels):
    """A 2-D dataset is a one-slice stack on the 2-D path (do_3D False, no stitching). Cellpose's convert_image
    rejects any z_axis there, so the default anchored grid (and a direct call) raised "2D image processing
    selected, but z_axis is not None" on every 2-D image. Both grids now segment it; Cellpose's own grid gives
    model.eval's masks of the bare plane bit for bit, and a nuclei+cell (Z, C, Y, X) plane keeps its channels."""
    vol = np.ascontiguousarray(_eval_volume(shape=(5, 300, 40), channels=channels, seed=5)[2:3])
    kw = {**_BASE, "flow3D_smooth": 0, "anisotropy": 1.0, "normalize": True, "min_size": 5}
    kw["channel_axis"] = 1 if channels else None
    if grid == "anchored":
        box, zyx = (0, 1, 0, 300, 0, 40), vol[:, 0] if channels else vol  # an anchor's shape is (Z, Y, X)
        masks = run_cellpose_eval(_model(), vol.copy(), do_3D=False, anchor=_anchor(zyx, box, False), **kw)
        assert masks.shape == (1, 300, 40)
    else:
        masks = run_cellpose_eval(_model(), vol.copy(), do_3D=False, **kw)
        ref = _model().eval(
            vol[0].copy(), channel_axis=0 if channels else None, normalize=True, do_3D=False, batch_size=8,
            flow_threshold=0.0, cellprob_threshold=0.0, min_size=5, niter=0,
        )[0]  # fmt: skip
        assert _same(np.asarray(masks).reshape(ref.shape), ref)
    assert len(np.unique(masks)) >= 4, "the plane's blobs are segmented"
