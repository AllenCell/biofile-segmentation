"""band_run3d without torch or Cellpose (CI installs neither), through a fake ``cellpose`` package.

Bit-identity against the real Cellpose is proven in test_band_run3d.py, which CI skips. Here the fake
keeps the structure the band engine relies on: ``average_tiles`` accumulates each pixel over its covering
tiles with a position-dependent weight, ``get_pad_yx`` pads to at least one tile, and ``resize_image_3d``
resizes along z the same way for every y-plane. Any band layout must therefore give the same ``yf`` as one
band, and the guard, fallbacks, batching and memory map run end to end.
"""

import gc
import hashlib
import logging
import sys
import types
from importlib.metadata import PackageNotFoundError
from pathlib import Path, PureWindowsPath

import numpy as np
import pytest

from bfs2.segmentation import band_run3d
from bfs2.segmentation.band_run3d import (
    CELLPOSE_VERSION,
    MIRRORED_SOURCES,
    cellpose_batch_of,
    run_3D_banded,
    run_net_3d,
    scratch_array,
    tile_aligned_bands,
)

pytestmark = pytest.mark.unit

BSIZE = 16


@pytest.fixture(autouse=True)
def _yf_in_ram(monkeypatch, tmp_path):
    """yf in RAM unless a test sets its own place; anything auto-placed on disk lands under tmp_path."""
    monkeypatch.setenv("BFS_SEG_BAND_DIR", "ram")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _get_pad_yx(Ly, Lx, div=16, extra=1, min_size=None):
    def one(n, m):
        p = max(0, m - n - 2 * 8) if n < m else (-n) % div
        return 8 + p // 2, 8 + p - p // 2

    return (*one(Ly, min_size[-2]), *one(Lx, min_size[-1]))


def _average_tiles(y, ysub, xsub, Ly, Lx):
    acc = np.zeros((y.shape[1], Ly, Lx), np.float32)
    weight = np.zeros((Ly, Lx))
    taper = 1.0 + np.arange(y.shape[-1]) / y.shape[-1]
    for j in range(len(ysub)):
        rows, cols = slice(*ysub[j]), slice(*xsub[j])
        acc[:, rows, cols] += y[j] * taper
        weight[rows, cols] += taper
    acc /= weight
    return acc


def _resize_image_3d(img, shape, interpolation=1, no_channels=False):
    return img[np.arange(shape[0]) * img.shape[0] // shape[0]].astype(img.dtype)


class _Net:
    """(B, C, h, w) -> (B, 3, h, w): every output pixel depends on its tile's mean and its position."""

    def __call__(self, x):
        img = x.sum(axis=1)
        tmean = np.stack([t.mean() for t in img])[:, None, None]
        ramp = np.linspace(-1.0, 1.0, x.shape[-1])
        return np.stack([img * 2 + tmean * ramp, img - tmean * ramp[:, None], img + tmean], axis=1).astype(np.float32)


@pytest.fixture
def fake_cellpose(monkeypatch):
    pkg = types.ModuleType("cellpose")
    pkg.__path__ = []
    transforms = types.ModuleType("cellpose.transforms")
    transforms.get_pad_yx = _get_pad_yx
    transforms.average_tiles = _average_tiles
    transforms.resize_image_3d = _resize_image_3d
    core = types.ModuleType("cellpose.core")
    core._forward = lambda net, x: (net(x), np.zeros((x.shape[0], 256), np.float32))
    core.calls = []

    def run_3D(net, imgs, batch_size=8, augment=False, tile_overlap=0.1, bsize=224):
        core.calls.append((batch_size, augment, tile_overlap, bsize))
        return np.full((*imgs.shape[:3], 4), 7.0, np.float32), np.zeros((imgs.shape[2], 256), np.float32)

    core.run_3D = run_3D
    models = types.ModuleType("cellpose.models")
    models.models_logger = logging.getLogger("fake_cellpose")
    for name, mod in (("transforms", transforms), ("core", core), ("models", models)):
        setattr(pkg, name, mod)
        monkeypatch.setitem(sys.modules, f"cellpose.{name}", mod)
    monkeypatch.setitem(sys.modules, "cellpose", pkg)
    monkeypatch.setattr(band_run3d, "cellpose_internals_changed", lambda: [])
    return pkg


def _volume(shape, nchan=1, seed=0):
    return np.random.default_rng(seed).normal(size=(*shape, nchan)).astype(np.float32)


@pytest.mark.parametrize("policy", ["pack", "same_size", "same_slot"])
@pytest.mark.parametrize("shape,nchan", [((5, 61, 23), 1), ((19, 44, 37), 2)])
def test_every_band_layout_gives_the_one_band_yf(fake_cellpose, shape, nchan, policy):
    imgs = _volume(shape, nchan)
    one, style = run_3D_banded(_Net(), imgs, 5, False, 0.1, BSIZE, batch_policy=policy)
    assert style.shape == (shape[2], 256) and one.shape == (*shape, 4)
    Ly = shape[1]
    layouts = [{"band_rows": 1}, {"band_rows": 7}, {"band_rows": BSIZE + 3}]
    layouts.append({"bands": tile_aligned_bands(Ly, shape[2], BSIZE, 0.1, 1)})
    for spec in layouts:
        stats = band_run3d._new_stats()
        yf, _ = run_3D_banded(_Net(), imgs, 5, False, 0.1, BSIZE, batch_policy=policy, stats=stats, **spec)
        assert _same(yf, one), spec
        assert stats["tiles"] >= stats["cellpose_tiles"] and stats["forwards"] > 0
        assert policy != "pack" or stats["padding_tiles"] == 0, "pack never pads a batch"


def test_run_net_3d_resizes_per_band_and_writes_a_memory_map(fake_cellpose, tmp_path):
    x = _volume((6, 50, 21), 1, seed=2)
    model = types.SimpleNamespace(backbone="cpdino", net=_Net())
    kw = {"batch_size": 4, "bsize": BSIZE, "anisotropy": 2.5}
    dP, cp, st = run_net_3d(model, x, bands=[(0, 50)], **kw)
    assert dP.shape == (3, 6, 50, 21) and cp.shape == (6, 50, 21) and st.shape == (21, 256)
    for extra in ({"band_tile_rows": 1}, {"bands": [(0, 3), (3, 4), (4, 50)]}, {"scratch_dir": tmp_path}):
        dP2, cp2, _ = run_net_3d(model, x, **kw, **extra)
        assert _same(dP2, dP) and _same(cp2, cp), extra
        assert isinstance(dP2, np.memmap) == ("scratch_dir" in extra)
    dP3, _, _ = run_net_3d(model, x, batch_size=4, bsize=BSIZE, anisotropy=1.0, band_tile_rows=2)
    assert dP3.shape == (3, 6, 50, 21)


def test_fallbacks_run_cellpose_with_a_warning(fake_cellpose, monkeypatch, caplog):
    monkeypatch.setattr(band_run3d, "cellpose_internals_changed", lambda: ["core.run_3D changed"])
    imgs = _volume((4, 20, 18))
    out = np.zeros((4, 20, 18, 4), np.float32)
    calls = []
    model = types.SimpleNamespace(backbone="cpdino", net=_Net(), _run_net=lambda *a, **k: calls.append(k) or "stock")
    with caplog.at_level("WARNING", logger="bfs2.segmentation.band_run3d"):
        yf, _ = run_3D_banded(_Net(), imgs, 8, False, 0.1, BSIZE, band_rows=3)
        yf2, _ = run_3D_banded(_Net(), imgs, 8, False, 0.1, BSIZE, band_rows=3, out=out)
        assert run_net_3d(model, imgs, batch_size=8, bsize=BSIZE, anisotropy=2.0) == "stock"
    assert (yf == 7).all() and yf2 is out and (out == 7).all()
    assert calls == [{"rescale": 1.0, "resample": True, "augment": False, "batch_size": 8, "tile_overlap": 0.1}
                     | {"bsize": BSIZE, "anisotropy": 2.0, "do_3D": True}]  # fmt: skip
    assert sum("core.run_3D changed" in r.getMessage() for r in caplog.records) == 3


@pytest.mark.parametrize(
    "kwargs,problem",
    [({"augment": True}, "augment=True"), ({"tile_overlap": 0.6}, "tile_overlap=0.6"), ({"batch_policy": "x"}, "'x'")],
)
def test_unreproduced_options_are_named(fake_cellpose, kwargs, problem, caplog):
    call = {"batch_size": 8, "augment": False, "tile_overlap": 0.1, "bsize": BSIZE, **kwargs}
    with caplog.at_level("WARNING", logger="bfs2.segmentation.band_run3d"):
        yf, _ = run_3D_banded(_Net(), _volume((3, 20, 17)), band_rows=4, **call)
    assert (yf == 7).all() and any(problem in r.getMessage() for r in caplog.records)


def test_guard_hashes_the_pinned_functions_and_reports_drift(tmp_path, monkeypatch):
    src = tmp_path / "cellpose"
    src.mkdir()
    for module in ("core", "transforms", "models"):
        names = [n.split(".", 1)[1] for n in MIRRORED_SOURCES if n.startswith(module + ".")]
        body = []
        for name in names:
            if "." in name:
                cls, fn = name.split(".")
                body.append(f"class {cls}:\n    def {fn}(self):\n        return '{name}'\n")
            else:
                body.append(f"def {name}():\n    return '{name}'\n")
        (src / f"{module}.py").write_text("# © fake\n" + "\n".join(body), encoding="utf-8")
    monkeypatch.setattr(band_run3d, "_cellpose_dir", lambda: src)
    monkeypatch.setattr(band_run3d, "_dist_version", lambda name: CELLPOSE_VERSION)
    hashes = band_run3d.cellpose_source_hashes()
    assert set(hashes) == set(MIRRORED_SOURCES)
    expected = hashlib.sha256(b"def run_3D():\n    return 'run_3D'").hexdigest()
    assert hashes["core.run_3D"] == expected
    assert (
        hashes["models.CellposeModel._run_net"]
        == hashlib.sha256(b"    def _run_net(self):\n        return 'CellposeModel._run_net'").hexdigest()
    )
    pinned = {name: hashes[name] for name in MIRRORED_SOURCES}
    monkeypatch.setattr(band_run3d, "MIRRORED_SOURCES", pinned)
    assert band_run3d.cellpose_internals_changed() == []
    (src / "core.py").write_text((src / "core.py").read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    assert band_run3d.cellpose_internals_changed() == [], "a comment outside the pinned functions is not drift"
    text = (src / "core.py").read_text(encoding="utf-8").replace("return 'run_3D'", "return 'run_3D!'")
    (src / "core.py").write_text(text, encoding="utf-8")
    assert band_run3d.cellpose_internals_changed() == ["core.run_3D changed"]
    monkeypatch.setattr(band_run3d, "_dist_version", lambda name: "4.3.0")
    assert band_run3d.cellpose_internals_changed()[0] == f"cellpose 4.3.0 (expected {CELLPOSE_VERSION})"
    (src / "models.py").unlink()
    assert band_run3d.cellpose_internals_changed()[-1].startswith("Cellpose source unreadable (FileNotFoundError")


def test_guard_without_cellpose(monkeypatch):
    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(band_run3d, "_dist_version", missing)
    assert band_run3d.cellpose_internals_changed() == ["cellpose is not installed"]
    monkeypatch.setattr(band_run3d, "_cellpose_dir", lambda: None)
    assert band_run3d.cellpose_source_hashes() == {}


def test_requested_reads_the_memfix_tokens(monkeypatch):
    for value, expected in [
        ("band", True),
        ("block,BAND", True),
        (" block , band ", True),
        ("block", False),
        ("", False),
    ]:
        monkeypatch.setenv("BFS_SEG_MEMFIX", value)
        assert band_run3d.requested() is expected
    monkeypatch.delenv("BFS_SEG_MEMFIX")
    assert band_run3d.requested() is False


@pytest.mark.parametrize(
    "bands", [[(0, 10)], [(1, 40)], [(0, 20), (21, 40)], [(0, 20), (20, 20), (20, 40)], [(0, 25), (20, 40)], []]
)
def test_bands_must_tile_the_rows(bands):
    with pytest.raises(ValueError):
        band_run3d._bands(40, None, bands)


def test_band_rows_split_the_rows():
    assert band_run3d._bands(10, None, None) == ((0, 10),)
    assert band_run3d._bands(10, 4, None) == ((0, 4), (4, 8), (8, 10))
    assert band_run3d._bands(10, 99, None) == ((0, 10),)
    with pytest.raises(ValueError):
        band_run3d._bands(10, 0, None)


@pytest.mark.parametrize("n_planes,ntiles,batch_size", [(7, 3, 8), (5, 12, 8), (3, 9, 32), (4, 1, 1), (2, 70, 32)])
def test_cellpose_batch_of_fills_each_batch_exactly_once(n_planes, ntiles, batch_size):
    batches: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for p in range(n_planes):
        for t in range(ntiles):
            size, slot, bid = cellpose_batch_of(p, t, n_planes, ntiles, batch_size)
            assert 0 <= slot < size <= batch_size
            batches.setdefault(bid, []).append((size, slot))
    for members in batches.values():
        assert sorted(slot for _, slot in members) == list(range(members[0][0]))
    assert sum(len(m) for m in batches.values()) == n_planes * ntiles


def test_tile_aligned_bands_cut_at_tile_starts(fake_cellpose):
    with pytest.raises(ValueError):
        tile_aligned_bands(100, 30, BSIZE, 0.1, 0)
    y_axis, _ = band_run3d._plane_axes(100, 30, BSIZE, 0.1)
    for k in (1, 2, 5, 99):
        bands = tile_aligned_bands(100, 30, BSIZE, 0.1, k)
        assert bands[0][0] == 0 and bands[-1][1] == 100
        assert {b for b, _ in bands[1:]} <= {s - y_axis.pad for s in y_axis.starts}
    assert tile_aligned_bands(100, 30, BSIZE, 0.1, 99) == [(0, 100)]


def test_scratch_array_is_a_zeroed_memory_map(tmp_path):
    arr = scratch_array((3, 4, 5), tmp_path)
    assert isinstance(arr, np.memmap) and arr.dtype == np.float32 and arr.shape == (3, 4, 5)
    assert not arr.any()
    arr[1] = 2.5
    assert arr.sum() == 2.5 * 20


# --------------------------------------------------------------------------------------------------
# 2-D blocks and the RAM-budget planner
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("policy", ["pack", "same_size", "same_slot"])
def test_every_2d_block_layout_gives_the_one_block_yf(fake_cellpose, policy):
    imgs = _volume((7, 40, 53), 2, seed=3)
    one, _ = run_3D_banded(_Net(), imgs, 5, False, 0.1, BSIZE, batch_policy=policy)
    layouts = [
        {"band_rows": 9, "block_cols": 4},
        {"band_rows": 1, "block_cols": BSIZE + 5},
        {"blocks": [((0, 11), [(0, 1), (1, 53)]), ((11, 12), [(0, 53)]), ((12, 40), [(0, 30), (30, 31), (31, 53)])]},
    ]
    for spec in layouts:
        stats = band_run3d._new_stats()
        yf, _ = run_3D_banded(_Net(), imgs, 5, False, 0.1, BSIZE, batch_policy=policy, stats=stats, **spec)
        assert _same(yf, one), spec
        assert stats["blocks"] > stats["bands"]


def test_run_net_3d_2d_blocks_with_the_resize_and_a_staged_band(fake_cellpose, tmp_path, monkeypatch):
    x = _volume((6, 33, 47), 1, seed=4)
    model = types.SimpleNamespace(backbone="cpdino", net=_Net())
    kw = {"batch_size": 4, "bsize": BSIZE, "anisotropy": 2.5}
    dP, cp, _ = run_net_3d(model, x, bands=[(0, 33)], **kw)
    blocks = [((0, 10), [(0, 20), (20, 47)]), ((10, 33), [(0, 1), (1, 47)])]
    for where in ("ram", str(tmp_path)):
        monkeypatch.setenv("BFS_SEG_BAND_DIR", where)
        stats = band_run3d._new_stats()
        dP2, cp2, _ = run_net_3d(model, x, blocks=blocks, stats=stats, **kw)
        assert _same(dP2, dP) and _same(cp2, cp) and stats["blocks"] == 4
        assert isinstance(dP2, np.memmap) == (where != "ram")
        del dP2, cp2


def test_plan_blocks_cuts_y_first_and_x_only_when_one_tile_row_is_too_big(fake_cellpose, caplog):
    shape = (6, 120, 150, 1)
    kw = {"bsize": BSIZE, "tile_overlap": 0.1, "batch_size": 8}
    whole, info = band_run3d.plan_blocks(shape, budget=1 << 40, **kw)
    assert whole == [((0, 120), ((0, 150),))] and info["tile_cols"] > 1
    g = band_run3d._Grids.of(6, 120, 150, BSIZE, 0.1)
    one_row = [(y, ((0, 150),)) for y in band_run3d._aligned_ranges(g.yx[0], 1)]
    row_bytes = max(
        band_run3d._block_bytes(
            y, x, band_run3d._geometry(y, x, g), g, nchan=1, batch_size=8, z_out=None, resized=False
        )
        for y, xs in one_row
        for x in xs
    )
    bands, info = band_run3d.plan_blocks(shape, budget=whole_bytes(shape, kw) // 2, **kw)
    assert len(bands) > 1 and all(xs == ((0, 150),) for _, xs in bands) and info["est_bytes"] <= info["budget"]
    tight, info = band_run3d.plan_blocks(shape, budget=row_bytes - 1, **kw)
    assert info["tile_rows"] == 1 and all(len(xs) > 1 for _, xs in tight) and info["est_bytes"] < row_bytes
    with caplog.at_level("WARNING", logger="bfs2.segmentation.band_run3d"):
        floor, info = band_run3d.plan_blocks(shape, budget=1, **kw)
    assert info["tile_cols"] == 1 and "exceeds" in caplog.text
    ys = band_run3d._aligned_ranges(g.yx[0], 1)
    assert [y for y, _ in floor] == ys and all(xs == tuple(band_run3d._aligned_ranges(g.yx[1], 1)) for _, xs in floor)


def whole_bytes(shape, kw) -> int:
    return band_run3d.plan_blocks(shape, budget=1 << 40, **kw)[1]["est_bytes"]


def test_block_estimate_grows_with_the_block(fake_cellpose):
    g = band_run3d._Grids.of(6, 120, 150, BSIZE, 0.1)

    def est(y, x, **kw):
        args = {"nchan": 1, "batch_size": 8, "z_out": None, "resized": False, **kw}
        return band_run3d._block_bytes(y, x, band_run3d._geometry(y, x, g), g, **args)

    assert est((0, 60), (0, 150)) > est((0, 30), (0, 150)) > est((0, 30), (0, 40))
    assert est((0, 30), (0, 40), resized=True) > est((0, 30), (0, 40))
    assert est((0, 30), (0, 40), z_out=3) > est((0, 30), (0, 40))


def test_band_ram_budget_reads_the_env_or_a_quarter_of_free_ram(monkeypatch):
    monkeypatch.setenv("BFS_SEG_BAND_RAM_GB", "2.5")
    assert band_run3d.band_ram_budget() == int(2.5 * 2**30)
    monkeypatch.delenv("BFS_SEG_BAND_RAM_GB")
    psutil = pytest.importorskip("psutil")
    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available=40 << 30))
    assert band_run3d.band_ram_budget() == 10 << 30
    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available=1 << 30))
    assert band_run3d.band_ram_budget() == band_run3d.MIN_RAM_BUDGET


# --------------------------------------------------------------------------------------------------
# where a disk-backed yf lives
# --------------------------------------------------------------------------------------------------

GIB = 1 << 30
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX paths and /proc mount tables")


def _patch_tempfile(monkeypatch, **overrides):
    """band_run3d's view of ``tempfile`` with some functions replaced; the real module stays untouched."""
    import tempfile

    names = ("TemporaryFile", "mkstemp", "gettempdir")
    current = band_run3d.tempfile
    proxy = types.SimpleNamespace(**{n: overrides.get(n, getattr(current, n, getattr(tempfile, n))) for n in names})
    monkeypatch.setattr(band_run3d, "tempfile", proxy)


@pytest.fixture
def posix_disks(monkeypatch, tmp_path):
    """A Linux / WSL host: a local ext4 cache dir, a temp dir, and Windows drives on 9p."""
    monkeypatch.delenv("BFS_SEG_BAND_DIR", raising=False)
    cache, tmp = tmp_path / "cache" / "bfs2" / "band", tmp_path / "tmp"
    free = {str(cache): 50 * GIB, str(tmp / "bfs2_band"): 10 * GIB, "/mnt/c": 100 * GIB, "/mnt/d": 900 * GIB}
    fs = {"/mnt/c": "9p", "/mnt/d": "9p"}
    monkeypatch.setattr(band_run3d, "_local_cache_dir", lambda: cache)
    _patch_tempfile(monkeypatch, gettempdir=lambda: str(tmp))
    monkeypatch.setattr(band_run3d, "_free_bytes", lambda p: free[str(p).split("/bfs2_scratch")[0]])
    monkeypatch.setattr(
        band_run3d, "_fs_type", lambda p: next((v for k, v in fs.items() if str(p).startswith(k)), "ext4")
    )
    monkeypatch.setattr(band_run3d, "_wsl_drives", lambda: [Path("/mnt/c"), Path("/mnt/d")])
    monkeypatch.setattr(band_run3d, "_platform", lambda: "wsl")
    return types.SimpleNamespace(cache=cache, tmp=tmp, free=free, fs=fs)


@posix_only
def test_chooser_prefers_the_local_linux_disk(posix_disks):
    choice = band_run3d.choose_scratch(10 * GIB, 4 * GIB)
    assert choice.directory == posix_disks.cache and not choice.warn and "ext4" in choice.reason


@posix_only
def test_chooser_never_defaults_to_a_windows_drive_when_local_disk_is_short(posix_disks):
    posix_disks.free[str(posix_disks.cache)] = 1 * GIB
    choice = band_run3d.choose_scratch(5 * GIB, 1 * GIB)  # the temp dir is local too, and big enough
    assert choice.directory == posix_disks.tmp / "bfs2_band"
    posix_disks.free[str(posix_disks.tmp / "bfs2_band")] = 2 * GIB
    choice = band_run3d.choose_scratch(5 * GIB, 8 * GIB)  # no local room, yf fits the RAM budget
    assert choice.directory is None and not choice.warn
    choice = band_run3d.choose_scratch(20 * GIB, 1 * GIB)  # neither: the roomiest Windows drive, warned
    assert choice.directory == Path("/mnt/d/bfs2_scratch/band") and choice.warn
    assert "9p" in choice.reason and "natively on Windows" in choice.reason


@posix_only
def test_chooser_rejects_a_cache_dir_on_a_windows_mount(posix_disks, monkeypatch):
    monkeypatch.setattr(band_run3d, "_local_cache_dir", lambda: Path("/mnt/c/Users/me/.cache/bfs2/band"))
    posix_disks.free["/mnt/c/Users/me/.cache/bfs2/band"] = 999 * GIB
    choice = band_run3d.choose_scratch(5 * GIB, 1 * GIB)
    assert choice.directory == posix_disks.tmp / "bfs2_band" and "9p" in choice.reason


@posix_only
def test_chooser_with_no_room_anywhere_keeps_yf_in_ram_with_a_warning(posix_disks, monkeypatch):
    monkeypatch.setattr(band_run3d, "_platform", lambda: "linux")  # plain Linux: no Windows drives to fall back on
    choice = band_run3d.choose_scratch(60 * GIB, 1 * GIB)
    assert choice.directory is None and choice.warn and "over the budget" in choice.reason


def test_chooser_obeys_the_env(monkeypatch, tmp_path):
    monkeypatch.setenv("BFS_SEG_BAND_DIR", "RAM")
    assert band_run3d.choose_scratch(1, 1).directory is None
    monkeypatch.setenv("BFS_SEG_BAND_DIR", str(tmp_path))
    assert band_run3d.choose_scratch(1 << 50, 1).directory == tmp_path


@pytest.fixture
def windows_disks(monkeypatch):
    monkeypatch.delenv("BFS_SEG_BAND_DIR", raising=False)
    free = {"C:": 30 * GIB, "D:": 4000 * GIB, "E:": 200 * GIB, "F:": 9000 * GIB}
    compressed: set[str] = set()
    monkeypatch.setattr(band_run3d, "_platform", lambda: "win32")
    monkeypatch.setattr(band_run3d, "_windows_drives", lambda: ["C:\\", "D:\\", "E:\\"])  # F: is not fixed NTFS
    _patch_tempfile(monkeypatch, gettempdir=lambda: "C:\\Users\\me\\AppData\\Local\\Temp")
    monkeypatch.setattr(band_run3d, "_free_bytes", lambda p: free[PureWindowsPath(p).drive])
    monkeypatch.setattr(band_run3d, "_is_compressed", lambda p: PureWindowsPath(p).drive in compressed)
    return types.SimpleNamespace(free=free, compressed=compressed)


def test_windows_chooser_defaults_to_the_output_drive(windows_disks):
    choice = band_run3d.choose_scratch(100 * GIB, 8 * GIB, prefer_dir="E:\\project\\S0")
    assert PureWindowsPath(choice.directory).drive == "E:" and str(choice.directory).endswith(".bfs2_band")


def test_windows_chooser_moves_to_the_roomiest_local_drive(windows_disks):
    choice = band_run3d.choose_scratch(500 * GIB, 8 * GIB, prefer_dir="E:\\project")  # E: too small
    assert PureWindowsPath(choice.directory).drive == "D:" and "bfs2_scratch" in str(choice.directory)
    choice = band_run3d.choose_scratch(20 * GIB, 8 * GIB)  # no output dir: the temp drive C:
    assert PureWindowsPath(choice.directory).drive == "C:"


def test_windows_chooser_skips_compressed_and_non_fixed_drives(windows_disks):
    windows_disks.compressed.add("D:")
    choice = band_run3d.choose_scratch(500 * GIB, 8 * GIB, prefer_dir="F:\\data")  # F: not fixed NTFS, D: compressed
    assert choice.directory is None and choice.warn and "compressed" in choice.reason and "fixed NTFS" in choice.reason
    choice = band_run3d.choose_scratch(500 * GIB, 600 * GIB, prefer_dir="F:\\data")
    assert choice.directory is None and not choice.warn  # fits the RAM budget


def test_is_wsl_reads_the_kernel_markers(tmp_path, monkeypatch):
    from bfs2.utils import wsl

    assert band_run3d.is_wsl is wsl.is_wsl, "one shared WSL check"
    rel, ver = tmp_path / "osrelease", tmp_path / "version"
    rel.write_text("6.18.40.1-microsoft-standard-WSL2\n", encoding="utf-8")
    ver.write_text("Linux version 6.8.0 (buildd@lcy02)\n", encoding="utf-8")
    monkeypatch.setattr(wsl, "_WSL_MARKERS", (str(rel), str(ver)))
    assert band_run3d.is_wsl()
    rel.write_text("6.8.0-45-generic\n", encoding="utf-8")
    assert not band_run3d.is_wsl()
    monkeypatch.setattr(wsl, "_WSL_MARKERS", (str(tmp_path / "missing"), str(ver)))
    assert not band_run3d.is_wsl()


@posix_only
def test_fs_type_takes_the_longest_mount_prefix(tmp_path, monkeypatch):
    win = tmp_path / "win"
    (win / "sub").mkdir(parents=True)
    monkeypatch.setattr(band_run3d, "_mounts", lambda: [("/", "ext4"), (str(win.resolve()), "9p")])
    assert band_run3d._fs_type(win / "sub" / "not-yet") == "9p"
    assert band_run3d._fs_type(tmp_path) == "ext4"


@posix_only
def test_mounts_and_drives_parse_the_mount_table(tmp_path, monkeypatch):
    table = (
        "/dev/sdc / ext4 rw 0 0\nC:\\134 /mnt/c 9p rw 0 0\nnone /mnt/wslg tmpfs rw 0 0\nD: /mnt/my\\040disk 9p rw 0 0\n"
    )
    real_read = Path.read_text
    monkeypatch.setattr(
        Path, "read_text", lambda self, *a, **k: table if str(self) == "/proc/self/mounts" else real_read(self, *a, **k)
    )
    assert ("/mnt/my disk", "9p") in band_run3d._mounts()
    assert band_run3d._wsl_drives() == [Path("/mnt/c")]


# --------------------------------------------------------------------------------------------------
# the scratch file never outlives the run
# --------------------------------------------------------------------------------------------------


class _FailingNet(_Net):
    def __init__(self, after: int):
        self.calls, self.after = 0, after

    def __call__(self, x):
        self.calls += 1
        if self.calls > self.after:
            raise RuntimeError("network failed")
        return super().__call__(x)


def _named_files_only(monkeypatch):
    """A filesystem without anonymous temporary files: scratch_array falls back to a named file."""

    def refuse(*a, **k):
        raise OSError("no anonymous temp files here")

    _patch_tempfile(monkeypatch, TemporaryFile=refuse)


def test_scratch_file_is_deleted_when_the_run_fails(fake_cellpose, tmp_path, monkeypatch):
    _named_files_only(monkeypatch)
    model = types.SimpleNamespace(backbone="cpdino", net=_FailingNet(after=5))
    x = _volume((5, 40, 37), 1)
    with pytest.raises(RuntimeError, match="network failed"):
        run_net_3d(model, x, batch_size=4, bsize=BSIZE, band_tile_rows=1, scratch_dir=tmp_path)
    gc.collect()
    assert list(tmp_path.iterdir()) == []


def test_named_scratch_file_lives_as_long_as_the_flows(fake_cellpose, tmp_path, monkeypatch):
    _named_files_only(monkeypatch)
    model = types.SimpleNamespace(backbone="cpdino", net=_Net())
    dP, cp, _ = run_net_3d(model, _volume((5, 40, 37), 1), batch_size=4, bsize=BSIZE, scratch_dir=tmp_path)
    assert isinstance(dP, np.memmap) and len(list(tmp_path.iterdir())) == 1
    del dP
    gc.collect()
    assert len(list(tmp_path.iterdir())) == 1, "cellprob still views the file"
    del cp
    gc.collect()
    assert list(tmp_path.iterdir()) == []


def test_store_logs_where_yf_went(fake_cellpose, tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("BFS_SEG_BAND_DIR", str(tmp_path))
    with caplog.at_level("INFO", logger="bfs2.segmentation.band_run3d"):
        arr = band_run3d._store((2, 3, 4, 4), 1 << 30, None, "yf")
    assert isinstance(arr, np.memmap) and str(tmp_path) in caplog.text and "BFS_SEG_BAND_DIR" in caplog.text


@pytest.mark.skipif(sys.platform == "win32", reason="Windows scratch files are not reserved (no SIGBUS there)")
def test_disk_backed_yf_is_reserved_so_a_full_disk_raises_instead_of_sigbus(fake_cellpose, tmp_path, monkeypatch):
    reserved = []
    monkeypatch.setattr(band_run3d, "reserve_file_space", lambda fd, nbytes: reserved.append(nbytes) or True)
    monkeypatch.setenv("BFS_SEG_BAND_DIR", str(tmp_path))
    band_run3d._store((2, 3, 4, 4), 1 << 30, None, "yf")
    assert reserved == [2 * 3 * 4 * 4 * 4]
    reserved.clear()
    model = types.SimpleNamespace(backbone="cpdino", net=_Net())
    run_net_3d(model, _volume((5, 40, 37), 1), batch_size=4, bsize=BSIZE, scratch_dir=tmp_path)
    assert reserved, "the yf given a scratch_dir is reserved too"
