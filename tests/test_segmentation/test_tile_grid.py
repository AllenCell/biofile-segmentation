"""seg_tile_grid=anchored: a translation-equivariant Cellpose segmentation.

Base anchored: the network tiles the ROI crop on a lattice at absolute coordinates (trimmed to the crop: about
Cellpose's tile count), z is resampled on an absolute grid, every batch is full, flows are followed in pixel units and
every input statistic is of the whole volume. So content that moves with its crop gets the same masks, and two crops
of one volume agree a tile inside both. seg_tile_grid_halo adds the ROI grown by a dynamics halo, every lattice tile
over it reading real context from the whole volume: then any two crops agree wherever they overlap.

The engine tests run band_run3d through the fake ``cellpose`` package of test_band_run3d_ci.py (CI installs neither
torch nor Cellpose): its ``average_tiles`` weights each pixel by its position in the tile and its network output
depends on the whole tile, so a tile placed anywhere else changes ``yf``. Every equivariance test also runs with the
anchored mode switched off and asserts that the property then FAILS: the assertion is not vacuous.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from bfs2.segmentation import band_run3d, ooc
from bfs2.segmentation.band_run3d import (
    Anchor,
    _Grids,
    anchored_axis,
    anchored_box,
    anchored_layout,
    anchored_stride,
    run_3D_banded,
    run_net_2d_anchored,
    run_net_3d_anchored,
    tile_grid_halo_of,
    tile_grid_of,
    z_crop_planes,
    z_taps,
    z_to_input,
    z_to_network,
)
from tests.test_segmentation.test_band_run3d_ci import (  # noqa: F401 - fixtures
    _get_pad_yx,
    _Net,
    _same,
    _yf_in_ram,
    fake_cellpose,
)

pytestmark = pytest.mark.unit

BSIZE = 16
STRIDE = anchored_stride(BSIZE, 0.1)  # 13
BATCH = 5


class _SizeNet(_Net):
    """_Net plus a term in the batch size, as cpsam (PyTorch bf16) and TRT (dynamic profile) showed on the GPU."""

    def __init__(self) -> None:
        self.sizes: list[int] = []

    def __call__(self, x):
        self.sizes.append(x.shape[0])
        return super().__call__(x) + np.float32(1e-3 * x.shape[0])


def _blobs(shape, seed=0) -> np.ndarray:
    """(Z, Y, X, 1) float32 with structure everywhere (noise plus blobs), so any tile misplacement shows."""
    rng = np.random.default_rng(seed)
    return (rng.normal(0.2, 0.05, shape) + rng.uniform(0, 1, shape) ** 4).astype(np.float32)[..., None]


def _model(net=None):
    return SimpleNamespace(backbone="cpdino", net=net or _SizeNet())


def _anchored(x, box, origin=(0, 0, 0), anisotropy=1.0, context=True, **kw) -> np.ndarray:
    anchor = Anchor(origin, box, tuple(x.shape[:3]), context)
    return run_net_3d_anchored(_model(), x, anchor, batch_size=BATCH, bsize=BSIZE, anisotropy=anisotropy, **kw)


def _inter(b1, b2):
    return tuple(
        v
        for a, b in zip(zip(b1[::2], b1[1::2], strict=True), zip(b2[::2], b2[1::2], strict=True), strict=True)
        for v in (max(a[0], b[0]), min(a[1], b[1]))
    )


def _sl(box, rel=(0, 0, 0)):
    return tuple(slice(box[2 * k] - rel[k], box[2 * k + 1] - rel[k]) for k in range(3))


# ------------------------------------------------------------------------------------------- the lattice


def test_anchored_stride_is_cellposes_nominal_overlap_rounded():
    assert anchored_stride(256, 0.1) == 205  # cpsam (sam_vitl): 256 * 0.8 = 204.8
    assert anchored_stride(384, 0.1) == 307
    assert anchored_stride(16, 0.1) == 13
    assert anchored_stride(100, 0.0) == 90  # overlap clamped to [0.05, 0.5] as make_tiles clamps it
    assert anchored_stride(100, 0.9) == 1


@pytest.mark.parametrize("bsize,stride", [(16, 13), (16, 8), (16, 16), (7, 3)])
def test_anchored_axis_is_every_lattice_tile_over_the_cover(bsize, stride):
    for n in (5, bsize, 37):
        for origin in range(-2 * bsize, 2 * bsize, 3):
            for cover in ((0, n), (n // 3, n // 3 + 1), (1, n)):
                ax = anchored_axis(n, origin, bsize, stride, cover)
                base = origin - ax.pad  # absolute coordinate of padded index 0
                assert all((base + s) % stride == 0 for s in ax.starts), "tile starts off the lattice"
                ks = [(base + s) // stride for s in ax.starts]
                lo, hi = origin + cover[0], origin + cover[1]
                assert ks == [k for k in range(-20, 30) if k * stride < hi and k * stride + bsize > lo], (n, origin)
                r0, r1 = ax.data_rows(ax.all)
                assert 0 <= r0 <= cover[0] and cover[1] <= r1 <= n
                shifted = anchored_axis(n, origin + 3 * stride, bsize, stride, cover)
                assert (shifted.pad, shifted.starts) == (ax.pad, ax.starts)


@pytest.mark.parametrize("bsize,stride", [(16, 13), (16, 8), (16, 16), (7, 3)])
def test_trimmed_axis_runs_the_lattice_tiles_from_the_first_rows_to_the_last(bsize, stride):
    """Base anchored: from the lattice tile holding the first data row to the first reaching the last, on the
    absolute lattice (a shift by a stride multiple keeps the layout); never more tiles than the full lattice."""
    for n in (5, bsize, 37, 100):
        for origin in range(-2 * bsize, 3 * bsize, 5):
            ax = anchored_axis(n, origin, bsize, stride, trim=True)
            full = anchored_axis(n, origin, bsize, stride)
            base = origin - ax.pad
            assert all((base + s) % stride == 0 for s in ax.starts)
            assert ax.starts[0] <= ax.pad and ax.starts[-1] + bsize >= ax.pad + n, "the data must be covered"
            assert ax.starts[0] + stride > ax.pad, "the first tile holds the first data row"
            assert len(ax.starts) == 1 or ax.starts[-2] + bsize < ax.pad + n, (
                "the last tile is the first to reach the end"
            )
            assert len(ax.starts) <= len(full.starts)
            shifted = anchored_axis(n, origin + 2 * stride, bsize, stride, trim=True)
            assert (shifted.pad, shifted.starts) == (ax.pad, ax.starts)
    with pytest.raises(ValueError, match="no cover"):
        anchored_axis(10, 0, bsize, stride, (0, 5), trim=True)


def test_z_crop_planes_are_the_network_planes_whose_input_position_is_in_the_crop():
    assert z_crop_planes(0, 10, 1.0) == (0, 10)
    assert z_crop_planes(0, 10, 2.0) == (0, 20)  # plane j at input (j + 1/2) / 2 - 1/2
    lo, hi = z_crop_planes(7, 19, 3.09)
    pos = [float(p) for p in z_to_network(range(lo - 1, hi + 1), 3.09)]
    assert pos[0] < 6.5 <= pos[1] and pos[-2] < 18.5 <= pos[-1]
    # a crop shifted by dz with dz * a an integer: its planes shift by dz * a
    assert z_crop_planes(7 + 100, 19 + 100, 3.09) == (lo + 309, hi + 309)


def test_anchored_axis_rejects_a_bad_stride_or_cover():
    with pytest.raises(ValueError, match="stride"):
        anchored_axis(10, 0, 8, 9)
    with pytest.raises(ValueError, match="cover"):
        anchored_axis(10, 0, 8, 6, (4, 4))
    with pytest.raises(ValueError, match="cover"):
        anchored_axis(10, 0, 8, 6, (2, 11))


def test_cellpose_grid_is_unchanged_without_an_origin(fake_cellpose):
    """The default: exactly make_tiles' starts over get_pad_yx's padding (what band_run3d mirrored before)."""
    g = _Grids.of(9, 45, 38, BSIZE, 0.1)
    for (a, b), (ax_a, ax_b) in zip(((45, 38), (9, 38), (9, 45)), (g.yx, g.zy, g.zx), strict=True):
        pa1, pa2, pb1, pb2 = _get_pad_yx(a, b, min_size=(BSIZE, BSIZE))
        for ax, n, p1, p2 in ((ax_a, a, pa1, pa2), (ax_b, b, pb1, pb2)):
            length = n + p1 + p2
            nt = int(np.ceil(1.2 * length / BSIZE)) if length > BSIZE else 1
            assert ax.pad == p1 and ax.starts == tuple(np.linspace(0, length - BSIZE, nt).astype(int))


def test_anchored_box_grows_the_crop_by_the_halo_clipped_to_the_volume():
    assert anchored_box((10, 20, 30, 40, 50, 60), (100, 100, 100), 1.0, halo=8) == (2, 28, 22, 48, 42, 68)
    assert anchored_box((10, 20, 30, 40, 50, 60), (100, 100, 100), 2.0, halo=8) == (6, 24, 22, 48, 42, 68)
    assert anchored_box((1, 99, 2, 98, 3, 97), (100, 100, 100), None, halo=8) == (0, 100, 0, 100, 0, 100)


def test_z_grid_positions_are_exact_and_absolute():
    j = list(range(0, 40))
    pos = z_to_network(j, 3.09)
    assert pos[0] == pytest.approx(0.5 / 3.09 - 0.5) and all(
        b - a == pos[1] - pos[0] for a, b in zip(pos, pos[1:], strict=False)
    )
    back = z_to_input([0, 1, 7], 2.0)
    assert [float(v) for v in back] == [0.5, 2.5, 14.5]
    i0, i1, w = z_taps(z_to_network(range(5), 2.0), 3)
    assert i0.tolist() == [0, 0, 0, 1, 1] and i1.tolist() == [0, 1, 1, 2, 2]
    assert w.tolist() == [0.75, 0.25, 0.75, 0.25, 0.75]


# ------------------------------------------------------------------------------------------- the network


def _cellpose_crop(x, b, anisotropy=1.0) -> np.ndarray:
    """The default: Cellpose's grid over the crop alone, as yf (z, y, x, 4)."""
    d, c, _ = band_run3d.run_net_3d(
        _model(), np.ascontiguousarray(x[_sl(b)]), batch_size=BATCH, bsize=BSIZE, anisotropy=anisotropy,
        bands=[(0, b[3] - b[2])],
    )  # fmt: skip
    return np.concatenate([np.moveaxis(d, 0, -1), c[..., None]], axis=-1)


def _crops_agree(x, b1, b2, mode, anisotropy, region) -> bool:
    """Do two crops' flows agree bit for bit on ``region`` (inside both)? ``mode``: halo, base or cellpose."""
    if mode == "cellpose":
        y1, y2 = _cellpose_crop(x, b1, anisotropy), _cellpose_crop(x, b2, anisotropy)
    else:
        y1, y2 = (_anchored(x, b, anisotropy=anisotropy, context=mode == "halo") for b in (b1, b2))
    return _same(y1[_sl(region, (b1[0], b1[2], b1[4]))], y2[_sl(region, (b2[0], b2[2], b2[4]))])


@pytest.mark.parametrize("mode", ["halo", "base", "cellpose"], ids=["halo", "base-fails", "cellpose-fails"])
@pytest.mark.parametrize("anisotropy", [1.0, 2.0])
def test_any_two_crops_of_a_volume_agree_where_they_overlap_with_the_halo(fake_cellpose, mode, anisotropy):
    """seg_tile_grid_halo: two ROI crops of the same volume, cut anywhere (not at stride multiples), get bit-identical
    flows on their whole overlap: real context beyond each crop, the absolute lattice and the absolute z grid. The
    base mode (the crop only) and the default (Cellpose's grid over the crop) do not give that near the faces."""
    x = _blobs((20, 61, 57), seed=1)
    b1, b2 = (3, 15, 5, 40, 9, 44), (6, 19, 17, 55, 2, 31)
    assert _crops_agree(x, b1, b2, mode, anisotropy, _inter(b1, b2)) is (mode == "halo")


@pytest.mark.parametrize("mode", ["base", "cellpose"], ids=["base", "cellpose-fails"])
@pytest.mark.parametrize("anisotropy", [1.0, 2.0])
def test_two_crops_agree_a_tile_inside_both_in_base_mode(fake_cellpose, mode, anisotropy):
    """Base anchored: the lattice and the z grid are absolute, so two crops of one volume of different sizes and
    origins get bit-identical flows wherever every tile covering a voxel lies inside both (a tile from the faces).
    Cellpose's grid spreads its tiles over each crop, so they differ there too."""
    x = _blobs((44, 80, 76), seed=12)
    b1, b2 = (2, 40, 3, 70, 9, 68), (5, 44, 10, 78, 2, 61)
    over = _inter(b1, b2)
    hz = BSIZE if anisotropy == 1.0 else int(np.ceil((BSIZE + 2) / anisotropy)) + 2
    inner = (over[0] + hz, over[1] - hz, over[2] + BSIZE, over[3] - BSIZE, over[4] + BSIZE, over[5] - BSIZE)
    assert all(inner[2 * k] < inner[2 * k + 1] for k in range(3))
    assert _crops_agree(x, b1, b2, mode, anisotropy, inner) is (mode == "base")


@pytest.mark.parametrize("anchored", [True, False], ids=["anchored", "cellpose-grid-fails"])
def test_copies_at_stride_offsets_get_identical_flows(fake_cellpose, anchored):
    """2x2x2 copies of a volume at stride-multiple offsets, a tile apart, in one zero canvas: identical flows per
    copy, and the same as the volume alone in a zero frame (the canvas IS a different volume, so only the network
    output is compared: whole-volume statistics legitimately differ)."""
    a = _blobs((7, 11, 9))
    lo = BSIZE + 3
    offs = [
        (z, y, x) for z in (lo, lo + 2 * STRIDE) for y in (lo + 2, lo + 2 + 2 * STRIDE) for x in (lo, lo + 3 * STRIDE)
    ]
    canvas = np.zeros(
        (lo + 2 * STRIDE + 7 + BSIZE, lo + 2 + 2 * STRIDE + 11 + BSIZE, lo + 3 * STRIDE + 9 + BSIZE, 1), np.float32
    )
    for z, y, x in offs:
        canvas[z : z + 7, y : y + 11, x : x + 9] = a
    framed = np.zeros((7 + 2 * BSIZE, 11 + 2 * BSIZE, 9 + 2 * BSIZE, 1), np.float32)
    framed[BSIZE:-BSIZE, BSIZE:-BSIZE, BSIZE:-BSIZE] = a
    inner = (BSIZE, BSIZE + 7, BSIZE, BSIZE + 11, BSIZE, BSIZE + 9)
    got = []
    for z, y, x in offs:
        box = (z, z + 7, y, y + 11, x, x + 9)
        if anchored:
            got.append(_anchored(canvas, box))
        else:
            d, c, _ = band_run3d.run_net_3d(
                _model(), np.ascontiguousarray(canvas[_sl(box)]), batch_size=BATCH, bsize=BSIZE
            )
            got.append(np.concatenate([np.moveaxis(d, 0, -1), c[..., None]], axis=-1))
    alone = _anchored(framed, inner, origin=(offs[0][0] - BSIZE, offs[0][1] - BSIZE, offs[0][2] - BSIZE))
    same = [_same(g, got[0]) for g in got[1:]] + [_same(got[0], alone)]
    if anchored:
        assert all(same)
    else:
        assert not all(same)


@pytest.mark.parametrize("context", [False, True], ids=["base", "halo-sees-the-surroundings"])
@pytest.mark.parametrize("anisotropy", [1.0, 2.0])
def test_base_copies_moving_with_their_crops_get_identical_flows(fake_cellpose, context, anisotropy):
    """Base anchored: a volume copied at stride-multiple offsets (z: ``dz * a`` a stride multiple) into a canvas of
    DIFFERENT surroundings, each copy's crop moving with it, gets bit-identical flows everywhere in the crop: the
    network sees the crop only. With the halo the surroundings are context, so the copies differ near the faces."""
    a = _blobs((9, 23, 21), seed=13)
    zstep = 2 * STRIDE if anisotropy == 1.0 else STRIDE  # 26 input planes = 52 network planes = 4 strides at a=2
    offs = [(3, 5, 4), (3 + zstep, 5 + STRIDE, 4), (3, 5 + 2 * STRIDE, 4 + 3 * STRIDE)]
    canvas = _blobs((3 + zstep + 9 + 4, 5 + 2 * STRIDE + 23 + 4, 4 + 3 * STRIDE + 21 + 4), seed=14)
    for z, y, x in offs:
        canvas[z : z + 9, y : y + 23, x : x + 21] = a
    got = [
        _anchored(canvas, (z, z + 9, y, y + 23, x, x + 21), anisotropy=anisotropy, context=context) for z, y, x in offs
    ]
    assert all(_same(g, got[0]) for g in got[1:]) is (not context)


def test_base_reads_the_box_only_and_ignores_the_rest_of_the_volume(fake_cellpose):
    """Base anchored reads nothing outside the box, so changing the volume there changes nothing; the halo reads a
    tile of context beyond it, which then shows."""
    x = _blobs((12, 60, 58), seed=15)
    box = (3, 9, 14, 41, 12, 44)
    other = _blobs(x.shape[:3], seed=16)
    other[_sl(box)] = x[_sl(box)]
    for context in (False, True):
        reads: list = []

        def read(zs, ys, xs, vol, reads=reads):
            reads.append((zs, ys, xs))
            return vol[zs, ys, xs]

        y1 = _anchored(x, box, context=context, read=lambda zs, ys, xs: read(zs, ys, xs, x))
        y2 = _anchored(other, box, context=context, read=lambda zs, ys, xs: read(zs, ys, xs, other))
        inside = all(box[2 * k] <= sl.start and sl.stop <= box[2 * k + 1] for r in reads for k, sl in enumerate(r))
        assert inside is (not context) and _same(y1, y2) is (not context)


def test_base_runs_the_trimmed_lattice_and_the_halo_every_tile(fake_cellpose):
    """No halo tiles in base mode: the tile count is the trimmed lattice's over the box (planes x tiles per pass),
    fewer than the halo mode's full lattice over the grown box."""
    x = _blobs((10, 70, 64), seed=17)
    box = (2, 8, 11, 52, 9, 47)
    st_base, st_halo = band_run3d._new_stats(), band_run3d._new_stats()
    _anchored(x, box, context=False, stats=st_base)
    _anchored(x, anchored_box(box, x.shape, 1.0, halo=8), context=True, stats=st_halo)
    n = [box[1] - box[0], box[3] - box[2], box[5] - box[4]]
    ax = [anchored_axis(n[k], box[2 * k], BSIZE, STRIDE, trim=True) for k in range(3)]
    t = [len(a.starts) for a in ax]
    expected = n[0] * t[1] * t[2] + n[1] * t[0] * t[2] + n[2] * t[0] * t[1]  # YX, ZY, ZX planes
    assert st_base["tiles"] == expected < st_halo["tiles"]


def test_anchored_runs_every_forward_at_the_full_batch_size(fake_cellpose):
    net = _SizeNet()
    x = _blobs((6, 23, 19))
    run_net_3d_anchored(
        _model(net), x, Anchor((0, 0, 0), (1, 5, 2, 20, 3, 17), x.shape[:3], True), batch_size=BATCH, bsize=BSIZE
    )
    assert set(net.sizes) == {BATCH}


@pytest.mark.parametrize("context", [False, True], ids=["base", "halo"])
def test_full_batches_span_the_three_passes_of_a_block(fake_cellpose, context):
    """One padded tail batch per block, not one per pass: the passes share batches (fewer padding forwards)."""
    x = _blobs((7, 40, 37), seed=18)
    st = band_run3d._new_stats()
    _anchored(x, (1, 6, 3, 35, 4, 33), context=context, stats=st)
    assert st["forwards"] == -(-st["tiles"] // BATCH) and st["padding_tiles"] < BATCH


def test_without_full_batches_a_batch_size_dependent_net_breaks_equivariance(fake_cellpose):
    """Why anchored mode pads every batch: the same grid batched as packed loses it (a batch larger than any pass makes
    each pass one partial batch, of a size that depends on the region)."""
    x = _blobs((6, 40, 44), seed=2)

    def run(box, policy):
        y0, y1, x0, x1 = box[2:]
        out = np.zeros((box[1] - box[0], y1 - y0, x1 - x0, 4), np.float32)
        band_run3d._run_blocks(
            _SizeNet(), band_run3d._ArrayRows(x), batch_size=512, tile_overlap=0.1, bsize=BSIZE,
            plan=[((y0, y1), ((x0, x1),))], z_out=None, out=out, batch_policy=policy, stats=band_run3d._new_stats(),
            stage=lambda s: np.zeros(s, np.float32), origin=(0, 0, 0), region=((box[0], box[1]), (y0, y1), (x0, x1)),
        )  # fmt: skip
        return out

    b1, b2 = (0, 6, 3, 20, 4, 30), (0, 6, 3, 35, 4, 40)
    for policy, equal in (("full", True), ("pack", False)):
        o1, o2 = run(b1, policy), run(b2, policy)
        assert _same(o1, o2[:, : b1[3] - b1[2], : b1[5] - b1[4]]) is equal, policy


@pytest.mark.parametrize(
    "kw",
    [{"band_tile_rows": 1}, {"band_tile_rows": 2, "block_tile_cols": 1}, {"resample_rows": 3}],
    ids=["bands", "bands-and-x-blocks", "resample-in-bands"],
)
@pytest.mark.parametrize("anisotropy", [1.0, 2.5])
def test_anchored_block_layouts_and_scratch_give_the_one_block_yf(fake_cellpose, kw, anisotropy):
    x = _blobs((9, 47, 41), seed=4)
    box = (2, 8, 4, 40, 3, 37)
    one = _anchored(x, box, anisotropy=anisotropy)
    reads = []

    def read(zs, ys, xs):
        reads.append((zs, ys, xs))
        return x[zs, ys, xs]

    got = _anchored(x, box, anisotropy=anisotropy, read=read, new_array=lambda s: np.zeros(s, np.float32), **kw)
    assert _same(got, one) and reads


def test_anchored_layout_reads_a_tile_of_context_and_no_more(fake_cellpose):
    x = _blobs((10, 90, 80))
    lay = anchored_layout(x.shape, Anchor((0, 0, 0), (2, 8, 40, 50, 30, 35), x.shape[:3], True), 1.0, BSIZE, 0.1)
    assert lay.rows[0] >= 40 - BSIZE and lay.rows[1] <= 50 + BSIZE and lay.rows[0] < 40 and lay.rows[1] > 50
    lay2 = anchored_layout(x.shape, Anchor((0, 0, 0), (2, 8, 40, 50, 30, 35), x.shape[:3], True), 3.0, BSIZE, 0.1)
    # input plane i sits at network z (i + 1/2) * 3 - 1/2: planes 2..7 need network planes 7..23
    assert lay2.net_out == (7, 24) and lay2.input_planes[1] <= 10


def test_anchored_refuses_to_fall_back_to_cellposes_grid(fake_cellpose, monkeypatch):
    monkeypatch.setattr(band_run3d, "cellpose_internals_changed", lambda: ["core.run_net changed"])
    x = _blobs((4, 20, 20))
    with pytest.raises(RuntimeError, match="seg_tile_grid=anchored"):
        _anchored(x, (0, 4, 0, 20, 0, 20))
    with pytest.raises(RuntimeError, match="core.run_net changed"):
        run_net_2d_anchored(_model(), x, Anchor((0, 0, 0), (0, 4, 0, 20, 0, 20), x.shape[:3], True), bsize=BSIZE)


def _2d_crops_agree(x, b1, b2, context, region) -> bool:
    outs = []
    for b in (b1, b2):
        dP, cp = run_net_2d_anchored(
            _model(), x, Anchor((0, 0, 0), b, tuple(x.shape[:3]), context), batch_size=BATCH, bsize=BSIZE
        )
        outs.append(np.concatenate([dP, cp[None]]))
    r1, r2 = (outs[k][(slice(None), *_sl(region, (b[0], b[2], b[4])))] for k, b in enumerate((b1, b2)))
    return _same(r1, r2)


@pytest.mark.parametrize("context", [True, False], ids=["halo", "base-fails"])
def test_2d_crops_of_a_plane_agree_where_they_overlap_with_the_halo(fake_cellpose, context):
    """2-D (2d_stitched, single-Z) with seg_tile_grid_halo: anchored tiles per plane over real context, so two crops
    agree on their whole overlap; the base mode (the crop only, zeros beyond it) does not near the faces."""
    x = _blobs((3, 70, 66), seed=7)
    b1, b2 = (0, 3, 5, 41, 7, 50), (1, 3, 20, 66, 0, 39)
    assert _2d_crops_agree(x, b1, b2, context, _inter(b1, b2)) is context


def test_2d_crops_agree_a_tile_inside_both_in_base_mode(fake_cellpose):
    """2-D base anchored: the absolute lattice per plane, so two crops agree a tile inside both; the same crops with
    their own grids (each crop's lattice started at its own corner, Cellpose-like) do not."""
    x = _blobs((2, 90, 84), seed=8)
    b1, b2 = (0, 2, 4, 80, 6, 75), (0, 2, 11, 88, 1, 70)
    over = _inter(b1, b2)
    inner = (0, 2, over[2] + BSIZE, over[3] - BSIZE, over[4] + BSIZE, over[5] - BSIZE)
    assert _2d_crops_agree(x, b1, b2, False, inner)
    crops = [np.ascontiguousarray(x[_sl(b)]) for b in (b1, b2)]  # each crop on a lattice at its own origin
    outs = []
    for c in crops:
        dP, cp = run_net_2d_anchored(
            _model(), c, Anchor((0, 0, 0), (0, 2, 0, c.shape[1], 0, c.shape[2]), c.shape[:3], False),
            batch_size=BATCH, bsize=BSIZE,
        )  # fmt: skip
        outs.append(np.concatenate([dP, cp[None]]))
    r1, r2 = (outs[k][(slice(None), *_sl(inner, (b[0], b[2], b[4])))] for k, b in enumerate((b1, b2)))
    assert not _same(r1, r2)


# ------------------------------------------------------------------------------------------- the parameter


@pytest.mark.parametrize(
    "value,grid", [(None, "anchored"), ("", "anchored"), (" Anchored ", "anchored"), (" Cellpose", "cellpose")]
)
def test_tile_grid_of_reads_the_csv_value(value, grid):
    params = {} if value is None else {"seg_tile_grid": value}
    assert tile_grid_of(params) == grid
    assert tile_grid_of(None) == "anchored"
    assert tile_grid_of({"seg_tile_grid": float("nan")}) == "anchored"  # a blank pandas cell


@pytest.mark.parametrize(
    "value,halo", [(None, False), ("", False), ("False", False), ("0", False), (" True ", True), ("yes", True)]
)
def test_tile_grid_halo_of_reads_the_csv_value(value, halo):
    params = (
        {"seg_tile_grid": "anchored"} if value is None else {"seg_tile_grid": "anchored", "seg_tile_grid_halo": value}
    )
    assert tile_grid_halo_of(params) is halo
    assert tile_grid_halo_of(None) is False
    assert tile_grid_halo_of({"seg_tile_grid_halo": float("nan")}) is False  # a blank pandas cell


def test_tile_grid_halo_of_rejects_a_non_boolean_and_the_default_grid():
    with pytest.raises(ValueError, match="not a boolean"):
        tile_grid_halo_of({"seg_tile_grid": "anchored", "seg_tile_grid_halo": "maybe"})
    with pytest.raises(ValueError, match="needs seg_tile_grid=anchored"):
        tile_grid_halo_of({"seg_tile_grid": "cellpose", "seg_tile_grid_halo": "true"})
    assert tile_grid_halo_of({"seg_tile_grid_halo": "true"}) is True  # anchored is the default
    assert tile_grid_halo_of({"seg_tile_grid_halo": "false"}) is False  # off is fine with either grid


def test_tile_grid_of_rejects_an_unknown_value():
    with pytest.raises(ValueError, match="seg_tile_grid='lattice'"):
        tile_grid_of({"seg_tile_grid": "lattice"})


def test_segmentation_request_validates_the_tile_grid(tmp_path):
    from bfs2.types import SegmentationRequest

    assert SegmentationRequest(output_dir=tmp_path).tile_grid == "anchored"
    assert SegmentationRequest(output_dir=tmp_path, tile_grid="cellpose").tile_grid == "cellpose"
    with pytest.raises(ValueError, match="seg_tile_grid='anchord'"):
        SegmentationRequest(output_dir=tmp_path, tile_grid="anchord")  # type: ignore[arg-type]
    assert SegmentationRequest(output_dir=tmp_path).tile_grid_halo is False
    assert SegmentationRequest(output_dir=tmp_path, tile_grid="anchored", tile_grid_halo=True).tile_grid_halo
    with pytest.raises(ValueError, match="seg_tile_grid_halo=true needs seg_tile_grid=anchored"):
        SegmentationRequest(output_dir=tmp_path, tile_grid="cellpose", tile_grid_halo=True)


def test_anchored_is_the_default_at_every_layer(tmp_path):
    """The default is decided in eight places; an empty CSV cell, a missing row, a bare request, the REST model, the
    out-of-core config, the CLI's and the API's reads and the GUI widget must all land on anchored (halo off), or a
    run's grid depends on its entry point."""
    import ast
    import dataclasses
    from pathlib import Path

    from bfs2.adapters.params_adapter import params_to_segmentation_request
    from bfs2.config._default_params import DEFAULT_PARAMS
    from bfs2.config.parameter_schema import SegmentationParameters
    from bfs2.types import SegmentationRequest
    from bfs2.ui.streamlit_app.pages import segment

    rows = {r["Parameter"]: r["Value"] for r in DEFAULT_PARAMS}
    assert (rows["seg_tile_grid"], rows["seg_tile_grid_halo"]) == ("anchored", "False")
    params = SegmentationParameters()
    assert (params.seg_tile_grid, params.seg_tile_grid_halo) == ("anchored", False)
    req = SegmentationRequest(output_dir=tmp_path)
    assert (req.tile_grid, req.tile_grid_halo) == ("anchored", False)
    for csv in ({}, {"seg_tile_grid": "", "seg_tile_grid_halo": ""}, {"seg_tile_grid": float("nan")}):
        assert (tile_grid_of(csv), tile_grid_halo_of(csv)) == ("anchored", False)  # the CLI's and run's reads
        adapted = params_to_segmentation_request(
            {"voxel_xy_um": "0.145", "voxel_z_um": "0.145", **csv}, tmp_path, tmp_path, "C1"
        )
        assert (adapted.tile_grid, adapted.tile_grid_halo) == ("anchored", False)
    cfg_fields = {f.name: f.default for f in dataclasses.fields(ooc.Config)}
    assert (cfg_fields["tile_grid"], cfg_fields["tile_grid_halo"]) == ("anchored", False)
    app = pytest.importorskip("bfs2.service.app")
    if app.HAS_FASTAPI:
        model = app.SegmentationRequestModel(input_path="x")
        assert (model.tile_grid, model.tile_grid_halo) == ("anchored", False)
    defaults = {}
    for node in ast.walk(ast.parse(Path(segment.__file__).read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
            if node.args[1].value in ("seg_tile_grid", "seg_tile_grid_halo"):
                defaults[node.args[1].value] = next(
                    ast.literal_eval(k.value) for k in node.keywords if k.arg == "default"
                )
    assert defaults == {"seg_tile_grid": "anchored", "seg_tile_grid_halo": False}


def test_a_project_csv_without_the_tile_grid_row_warns_once_naming_the_change(tmp_path, caplog):
    """An existing project CSV has no seg_tile_grid row and now gets anchored: loading it says so once, with the row
    that keeps the earlier masks. A CSV with the row, or with no segmentation rows at all, stays quiet."""
    import logging

    from bfs2.config import params_io

    def write(name, rows):
        path = tmp_path / name
        path.write_text("Parameter,Value,Stage,Description\n" + "".join(f"{k},{v},segment,\n" for k, v in rows))
        return path

    old = write("old.csv", [("seg_run_nuclei", "True")])
    pinned = write("pinned.csv", [("seg_run_nuclei", "True"), ("seg_tile_grid", "cellpose")])
    other = write("other.csv", [("crop_enabled", "True")])
    with caplog.at_level(logging.WARNING, logger="bfs2.config.params_io"):
        for path in (old, old, pinned, other):
            params_io.load_params_csv(path)
    warned = [r.getMessage() for r in caplog.records if "seg_tile_grid" in r.getMessage()]
    assert (
        len(warned) == 1 and "old.csv has no seg_tile_grid row" in warned[0] and "seg_tile_grid=cellpose" in warned[0]
    )
    assert tile_grid_of(params_io.load_params_csv(old)) == "anchored"


def test_gui_clears_a_stale_halo_when_the_grid_is_not_anchored():
    from bfs2.ui.streamlit_app.pages.segment import drop_halo_unless_anchored

    writes: list = []
    state = {"seg_tile_grid": "cellpose", "seg_tile_grid_halo": True}
    assert drop_halo_unless_anchored(state, lambda *a, **k: writes.append(a)) is False
    assert state["seg_tile_grid_halo"] is False and writes == [("seg_tile_grid_halo", "False")]
    state, writes = {"seg_tile_grid": "anchored", "seg_tile_grid_halo": True}, []
    assert drop_halo_unless_anchored(state, lambda *a, **k: writes.append(a)) is True
    assert state["seg_tile_grid_halo"] is True and writes == []  # anchored: the user's choice stands


def test_seg_tile_grid_is_registered_everywhere_a_parameter_must_be():
    from bfs2.config._default_params import DEFAULT_PARAMS
    from bfs2.config.parameter_schema import SegmentationParameters
    from bfs2.ui.streamlit_app import widget_collectors

    row = next(r for r in DEFAULT_PARAMS if r["Parameter"] == "seg_tile_grid")
    assert (row["Value"], row["Stage"]) == ("anchored", "segment")
    halo = next(r for r in DEFAULT_PARAMS if r["Parameter"] == "seg_tile_grid_halo")
    assert (halo["Value"], halo["Stage"]) == ("False", "segment")
    assert SegmentationParameters().seg_tile_grid == "anchored"
    assert SegmentationParameters().seg_tile_grid_halo is False
    from unittest.mock import MagicMock, patch

    session = {"params": {}, "seg_tile_grid": "anchored", "seg_tile_grid_halo": True}
    with patch.object(widget_collectors, "st", MagicMock(session_state=session)):
        got = widget_collectors.collect_segment_widgets()
    assert got["seg_tile_grid"] == "anchored" and str(got["seg_tile_grid_halo"]).lower() == "true"


def test_params_adapter_carries_the_tile_grid(tmp_path):
    from bfs2.adapters.params_adapter import params_to_segmentation_request

    base = {"voxel_xy_um": "0.145", "voxel_z_um": "0.145"}
    req = params_to_segmentation_request({**base, "seg_tile_grid": "anchored"}, tmp_path, tmp_path, "C1")
    assert req.tile_grid == "anchored" and req.tile_grid_halo is False
    plain = params_to_segmentation_request(base, tmp_path, tmp_path, "C1")
    assert plain.tile_grid == "anchored" and plain.tile_grid_halo is False
    halo = {**base, "seg_tile_grid": "anchored", "seg_tile_grid_halo": "True"}
    assert params_to_segmentation_request(halo, tmp_path, tmp_path, "C1").tile_grid_halo is True


def test_service_model_forwards_the_tile_grid():
    app = pytest.importorskip("bfs2.service.app")
    if not app.HAS_FASTAPI:
        pytest.skip("fastapi not installed")
    assert app.SegmentationRequestModel(input_path="x").tile_grid == "anchored"
    assert app.SegmentationRequestModel(input_path="x", tile_grid="cellpose").tile_grid == "cellpose"
    assert app.SegmentationRequestModel(input_path="x").tile_grid_halo is False
    assert app.SegmentationRequestModel(input_path="x", tile_grid_halo=True).tile_grid_halo is True
    with pytest.raises(ValueError):
        app.SegmentationRequestModel(input_path="x", tile_grid="nope")


def test_api_forwards_the_tile_grid_and_records_it(tmp_path):
    from unittest.mock import patch

    from bfs2.api import run_segmentation
    from bfs2.types import SegmentationRequest

    input_dir = tmp_path / "preprocessed"
    input_dir.mkdir()
    (input_dir / "image_t000.tif").touch()
    request = SegmentationRequest(
        input_path=input_dir, output_dir=tmp_path, channel="DAPI", use_gpu=False, tile_grid="anchored",
        tile_grid_halo=True, extra_params={"seg_tile_grid": "cellpose", "seg_tile_grid_halo": "false"},  # field wins
    )  # fmt: skip
    done = {"total_objects": 1, "num_timepoints": 1, "objects_per_timepoint": {0: 1}}
    with patch("bfs2.segmentation.orchestrator.run_segmentation_pipeline", return_value=done) as mock_seg:
        result = run_segmentation(request)
    assert result.success is True
    assert mock_seg.call_args.kwargs["params"]["seg_tile_grid"] == "anchored"
    assert mock_seg.call_args.kwargs["params"]["seg_tile_grid_halo"] == "true"
    assert (
        result.summary_metrics["seg_tile_grid"] == "anchored" and result.summary_metrics["seg_tile_grid_halo"] is True
    )


def test_ooc_config_takes_the_tile_grid(monkeypatch):
    from bfs2.segmentation import orchestrator as orch

    comp = ooc.Compartment(
        method="3d_flows", flow_threshold=0.0, cellprob_threshold=0.0, flow3D_smooth=2.0, min_size=15,
        normalize=True, niter=0,
        stretch=ooc.Stretch(enable=True, method="percentile", norm3d=True, percentile=(1.0, 90.0)),
    )  # fmt: skip
    settings = {
        k: getattr(_FakeCfg, k)
        for k in (
            "downsample", "anisotropy", "batch_size", "roi_enable", "roi_method", "roi_percentile", "roi_padding",
            "roi_top_z_include_margin", "gpu_roi_detection", "multi_roi_enable", "relabel_mode", "boundary_mode",
            "keep_unmatched", "ensure_sequential", "filter_cyto_by_nuclei", "enable_filtering", "enable_merged",
            "fix_fragments_before", "fix_fragments_after", "save_preprocess_crops", "save_preprocess_seg_crops",
        )
    }  # fmt: skip
    cases = (({}, "anchored", False), ({"seg_tile_grid": "cellpose"}, "cellpose", False),
             ({"seg_tile_grid": "anchored", "seg_tile_grid_halo": "true"}, "anchored", True))  # fmt: skip
    for params, grid, halo in cases:
        cfg = orch._ooc_config(
            params, nuclei=comp, run_nuclei=True, cell=None, merge_fragments=False, model_cache=None, gpu_device=None,
            **settings,
        )  # fmt: skip
        assert cfg.tile_grid == grid and cfg.tile_grid_halo is halo


class _FakeCfg:
    downsample = 2
    anisotropy = 1.0
    batch_size = 8
    roi_enable = True
    roi_method = "robust"
    roi_percentile = 95.0
    roi_padding = (1, 1, 1)
    roi_top_z_include_margin = 2
    gpu_roi_detection = True
    multi_roi_enable = False
    relabel_mode = "cell_by_nuclei"
    boundary_mode = "none"
    keep_unmatched = False
    ensure_sequential = True
    filter_cyto_by_nuclei = False
    enable_filtering = False
    enable_merged = False
    fix_fragments_before = False
    fix_fragments_after = False
    save_preprocess_crops = False
    save_preprocess_seg_crops = False


# ------------------------------------------------------------------------------------------- pixel-unit dynamics


def _sinks(shape=(18, 30, 34), seed=0, n=5):
    """Flows that converge on a few sinks (jittered), cellprob positive inside spheres around them."""
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.indices(shape, dtype=np.float32)
    dP = np.zeros((3, *shape), np.float32)
    cp = np.full(shape, -5.0, np.float32)
    best = np.full(shape, np.inf, np.float32)
    for _ in range(n):
        c = [rng.uniform(5, s - 5) for s in shape]
        d = np.sqrt((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2) + np.float32(1e-3)
        near = d < best
        best = np.where(near, d, best)
        for a, g in enumerate((zz, yy, xx)):
            dP[a] = np.where(near, -(g - c[a]) / d * np.float32(5.0), dP[a])
        cp = np.maximum(cp, np.float32(4.5) - d)
    dP += rng.normal(0, 0.4, dP.shape).astype(np.float32)
    return dP, cp


def _M0_and_dests(dP, cp, pixel, block=(64, 64, 64), halo=(8, 8, 8)):
    from bfs2.segmentation import blockwise_dynamics as bd

    source = bd.ArrayFlowSource(dP, cp)
    vshape = source.shape
    cores = bd._grid(vshape, block)
    stats: dict = {"points": 0}
    dests = [np.empty(0, np.int64) for _ in cores]
    ext = bd._axis_extents(vshape)
    for ci, P in bd._follow_blocks(source, cores, 40, 0.0, halo, 1, stats, pixel=pixel):
        dests[ci] = bd._pixel_destinations(P, vshape) if pixel else bd._destinations(P, ext, vshape)
    rank = bd.rank_seeds_stable if pixel else (lambda n: np.argsort(n, kind="stable"))
    M0 = bd._assemble(source, cores, dests, block, 0.0, rank, stats)
    return M0, np.concatenate(dests), stats


def _same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    pairs = np.unique(np.stack([a.ravel(), b.ravel()]), axis=1)
    return pairs.shape[1] == np.unique(a).size == np.unique(b).size


@pytest.mark.parametrize("pixel", [True, False], ids=["pixel", "cellpose-arithmetic-fails"])
def test_pixel_dynamics_follow_translated_flows_to_translated_voxels(pixel):
    """Identical flows at two places in a bigger volume: every point ends at the translated voxel and the masks are
    the same partition -- with Cellpose's normalised arithmetic they are not."""
    dP, cp = _sinks()
    shape = dP.shape[1:]
    offsets = [(3, 0, 7), (5, 41, 50)]
    big = (max(o[0] for o in offsets) + shape[0] + 2, max(o[1] for o in offsets) + shape[1] + 1, 90)
    cdP = np.zeros((3, *big), np.float32)
    ccp = np.full(big, -5.0, np.float32)
    for z, y, x in offsets:
        cdP[:, z : z + shape[0], y : y + shape[1], x : x + shape[2]] = dP
        ccp[z : z + shape[0], y : y + shape[1], x : x + shape[2]] = cp
    M_single, d_single, _ = _M0_and_dests(dP, cp, pixel)
    M_big, d_big, _ = _M0_and_dests(cdP, ccp, pixel)
    zs, ys, xs = np.unravel_index(d_single, shape)
    moved = np.concatenate([np.ravel_multi_index((zs + z, ys + y, xs + x), big) for z, y, x in offsets])
    same_dest = [np.array_equal(np.sort(moved), np.sort(d_big))]  # every point ends at its translated voxel
    same_masks = [
        _same_partition(M_single, M_big[z : z + shape[0], y : y + shape[1], x : x + shape[2]]) for z, y, x in offsets
    ]
    assert int(M_single.max()) >= 3
    if pixel:
        assert all(same_dest) and all(same_masks)
    else:
        assert not all(same_dest)


@pytest.mark.parametrize("block,halo", [((4, 6, 5), (1, 1, 1)), ((9, 30, 12), (2, 3, 2)), ((64, 64, 64), (8, 8, 8))])
def test_pixel_dynamics_any_block_layout_gives_the_same_masks(block, halo):
    """The escape certificate holds for pixel-unit points: staged boxes, halo doublings and re-binning change nothing."""
    dP, cp = _sinks(seed=3)
    ref, d_ref, _ = _M0_and_dests(dP, cp, True)
    got, d_got, stats = _M0_and_dests(dP, cp, True, block=block, halo=halo)
    assert np.array_equal(got, ref) and np.array_equal(np.sort(d_got), np.sort(d_ref))
    if block[0] == 4:
        assert stats["pointwise"] > 0 and stats["rebin_rounds"] >= 1, "the tiny layout must exercise re-binning"


def test_pixel_step_samples_at_the_voxel_and_clamps_to_the_volume():
    from bfs2.segmentation import blockwise_dynamics as bd

    vshape = (3, 4, 5)
    im = np.zeros((3, 60), np.float32)
    im[2, (1 * 4 + 2) * 5 + 3] = 0.75  # x flow at voxel (1, 2, 3)
    im[0, (1 * 4 + 2) * 5 + 4] = -9.0  # z flow at (1, 2, 4): pushes past the volume
    P = bd._pixel_points(np.array([1, 1]), np.array([2, 2]), np.array([3, 4]))
    new, bad = bd._pixel_step(P, im, (0, 0, 0), vshape, vshape)
    assert not bad.any()
    assert new[0, 5] == np.float32(0.75) and new[1, 3] == np.float32(-1.0)  # clamped at z = 0
    assert bd._pixel_voxel(new).tolist() == [[1, 2, 3], [0, 2, 4]]
    staged_lo = (1, 2, 3)  # a box that excludes the point's own voxel is an unstaged read
    _, bad2 = bd._pixel_step(P[:1], im, staged_lo, (2, 2, 2), vshape)
    assert not bad2[0]
    _, bad3 = bd._pixel_step(P[:1], im, (2, 2, 3), (1, 2, 2), vshape)
    assert bad3[0]


def test_pixel_follow_resumes_from_the_step_it_stopped_at():
    """A point stopped by an unstaged read resumes, over a bigger box, to the path one box over everything gives."""
    from bfs2.segmentation import blockwise_dynamics as bd

    dP, cp = _sinks(shape=(12, 16, 16), seed=5, n=2)
    vshape = cp.shape
    z, y, x = np.nonzero(cp > 0)
    whole = bd._pixel_stage(dP, cp, (0, 0, 0), 0.0)
    P_ref = bd._pixel_points(z, y, x)
    assert (bd._pixel_follow(P_ref, np.zeros(z.size, np.int64), 30, whole, vshape) == 30).all()
    small = bd._pixel_stage(dP[:, 2:9, 3:12, 3:12], cp[2:9, 3:12, 3:12], (2, 3, 3), 0.0)
    P = bd._pixel_points(z, y, x)
    t = bd._pixel_follow(P, np.zeros(z.size, np.int64), 30, small, vshape)
    assert (t < 30).any()
    t2 = bd._pixel_follow(P, t, 30, whole, vshape)
    assert (t2 == 30).all() and np.array_equal(P, P_ref)
    assert bd._pixel_follow(P[:0], np.zeros(0, np.int64), 30, whole, vshape).size == 0


def test_pixel_follow_for_a_cpu_device_is_numpy():
    from bfs2.segmentation import blockwise_dynamics as bd

    assert bd.pixel_follow_for(SimpleNamespace(type="cpu", index=None)) is bd._pixel_follow
    assert bd.rank_seeds_stable(np.array([3, 1, 3, 1], np.int32)).tolist() == [1, 3, 0, 2]


# ------------------------------------------------------------------------------------------- the pipeline


def _run(monkeypatch, tmp_path, params, shape=(21, 64, 63), roi=None, volume=None):
    """run_segmentation (nuclei only, CPU, Cellpose stubbed); returns the eval calls and the masks."""
    from bfs2.segmentation import orchestrator as orch

    fake_models = SimpleNamespace(CellposeModel=None)
    monkeypatch.setitem(sys.modules, "cellpose", SimpleNamespace(models=fake_models, transforms=SimpleNamespace()))
    monkeypatch.setitem(sys.modules, "cellpose.models", fake_models)
    for name in ("read_volume_shape", "set_gpu_device", "make_torch_device"):
        monkeypatch.setattr(orch, name, lambda *a, **k: None)
    monkeypatch.setattr(orch, "ensure_expandable_segments", lambda: None, raising=False)
    calls: list[dict] = []
    pct: list = []

    def _load(_path):
        if volume is not None:
            return volume.copy()
        v = np.random.default_rng(0).integers(100, 200, shape).astype(np.uint16)
        v[8:14, 20:44, 30:54] = 3000  # one bright colony, off-centre, for ROI detection
        return v

    def _eval(model, volume, **kwargs):
        calls.append({"shape": volume.shape, **kwargs})
        a = kwargs.get("anchor")
        z0, z1, y0, y1, x0, x1 = (
            a.box if a is not None else (0, volume.shape[0], 0, volume.shape[1], 0, volume.shape[2])
        )
        m = np.zeros((z1 - z0, y1 - y0, x1 - x0), np.uint16)
        m[...] = (np.arange(z0, z1)[:, None, None] % 7 + 1).astype(np.uint16)  # tells the box's planes apart
        return m, None, None

    real_pct = orch._stretch_percentiles

    def _pct(vol, lo, hi, mask=None):
        pct.append((tuple(vol.shape), None if mask is None else tuple(mask.shape)))
        return real_pct(vol, lo, hi, mask)

    monkeypatch.setattr(orch, "_load_volume_3d", _load)
    monkeypatch.setattr(orch, "eval_3d_flows", _eval)
    monkeypatch.setattr(orch, "eval_2d_stitched", _eval)
    monkeypatch.setattr(orch, "_stretch_percentiles", _pct)
    if roi is not None:
        monkeypatch.setattr(orch, "detect_roi_smart", lambda *a, **k: (roi, np.ones(a[0].shape[1:], bool)))
    override = tmp_path / "img_S0_C1_T0001.tif"
    override.write_bytes(b"stub")
    base = {
        "seg_run_nuclei": "True", "seg_run_cyto": "False", "seg_nuclei_method": "3d_flows", "seg_use_gpu": "False",
        "seg_anisotropy_override": "True", "seg_anisotropy_override_value": "1.0", "seg_roi_viz_every_n": "0",
        "seg_gpu_roi": "False", "seg_downsample": "1", "seg_flow_enable_percentile_stretch": "True",
    }  # fmt: skip
    masks, _, _, _ = orch.run_segmentation(
        raw_path=str(override), project_root=str(tmp_path), params={**base, **params},
        nuclei_input_override=str(override), output_dir_override=str(tmp_path), nuclei_cp_model=object(),
    )  # fmt: skip
    return calls, masks, pct


@pytest.mark.parametrize("halo", [True, False], ids=["halo", "base"])
def test_run_segmentation_anchored_segments_the_roi_of_the_whole_volume(monkeypatch, tmp_path, halo):
    """The eval gets the whole volume (whole-volume normalisation) and the anchor names the output region: the ROI
    itself in base mode, the ROI grown by the dynamics halo with seg_tile_grid_halo, which also turns on context."""
    roi = (6, 16, 18, 46, 28, 56)
    params = {"seg_tile_grid": "anchored", "seg_roi_enable": "True", "seg_tile_grid_halo": str(halo)}
    (call,), masks, _ = _run(monkeypatch, tmp_path, params, roi=roi)
    a = call["anchor"]
    assert call["shape"] == (21, 64, 63), "the eval gets the whole volume"
    assert a.box == (anchored_box(roi, (21, 64, 63), 1.0) if halo else roi) and a.context is halo
    assert a.volume_shape == (21, 64, 63) and a.origin == (0, 0, 0)
    # the masks of the grown box come back cut to the ROI, plane for plane
    z0, z1, y0, y1, x0, x1 = roi
    assert masks.shape == (21, 64, 63) and not masks[:z0].any() and not masks[:, :y0].any()
    assert (masks[z0:z1, y0, x0] == np.arange(z0, z1) % 7 + 1).all()


def test_run_segmentation_anchored_big_mask_cut_is_of_the_downsampled_volume(monkeypatch, tmp_path):
    """The 40 % cut's denominator is the volume the masks are computed at (after seg_downsample), not full res."""
    roi = (2, 8, 9, 23, 14, 28)
    params = {"seg_tile_grid": "anchored", "seg_roi_enable": "True", "seg_downsample": "2"}
    (call,), _, _ = _run(monkeypatch, tmp_path, params, roi=roi)
    assert call["shape"] == (11, 32, 32) and call["anchor"].volume_shape == (11, 32, 32)


def test_run_segmentation_refuses_the_halo_without_the_anchored_grid(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="seg_tile_grid_halo=true needs seg_tile_grid=anchored"):
        _run(monkeypatch, tmp_path, {"seg_tile_grid": "cellpose", "seg_tile_grid_halo": "true"})


def test_run_segmentation_default_grid_passes_no_anchor_and_the_cropped_volume(monkeypatch, tmp_path):
    roi = (6, 16, 18, 46, 28, 56)
    (call,), _, _ = _run(monkeypatch, tmp_path, {"seg_tile_grid": "cellpose", "seg_roi_enable": "True"}, roi=roi)
    assert call["anchor"] is None and call["shape"] == (10, 28, 28)


@pytest.mark.parametrize("anchored", [True, False], ids=["anchored", "roi-box-percentiles-fail"])
def test_stretch_percentiles_do_not_depend_on_the_roi_box(monkeypatch, tmp_path, anchored):
    """Gap 4: the BFS stretch's percentile values come from the whole volume (tissue mask over every plane), so two
    ROI boxes over the same volume give the same values; the default takes them from the box."""
    grid = {"seg_tile_grid": "anchored" if anchored else "cellpose"}
    seen = []
    for roi in ((6, 16, 18, 46, 28, 56), (2, 19, 10, 50, 20, 60)):
        _, _, pct = _run(monkeypatch, tmp_path, {**grid, "seg_roi_enable": "True"}, roi=roi)
        seen.append(pct[0])
    if anchored:
        assert seen[0] == seen[1] == ((21, 64, 63), (64, 63))
    else:
        assert seen[0] != seen[1]


@pytest.mark.parametrize("params", [{"seg_nuclei_method": "2d_stitched"}, {}], ids=["2d-stitched", "single-z"])
def test_run_segmentation_anchored_runs_2d_and_single_z_inputs(monkeypatch, tmp_path, params):
    """Gap 7: anchored 2-D (stitched stacks and single planes) instead of a refusal."""
    shape = (1, 64, 63) if not params else (21, 64, 63)
    calls, masks, _ = _run(
        monkeypatch, tmp_path, {"seg_tile_grid": "anchored", "seg_roi_enable": "False", **params}, shape=shape
    )
    assert calls[0]["anchor"] is not None and masks.shape == shape


def test_run_segmentation_anchored_refuses_the_roi_relative_noise_floor(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="noise floor"):
        _run(monkeypatch, tmp_path, {"seg_tile_grid": "anchored", "seg_roi_enable": "True",
                                     "seg_flow_noise_floor_enable": "True"}, roi=(6, 16, 18, 46, 28, 56))  # fmt: skip


def test_big_mask_cut_is_of_the_whole_volume_in_anchored_mode():
    """Gap 5: a mask over 40 % of a small crop but under 40 % of the volume survives the anchored cut."""
    pytest.importorskip("fastremap")  # the mask tail renumbers with it; CI installs no fastremap
    from bfs2.segmentation import blockwise_dynamics as bd

    M0 = np.zeros((4, 10, 10), np.uint16)
    M0[:, :, :6] = 1  # 60 % of this crop
    M0[0, 0, 9] = 2
    crop_cut = bd._get_masks_tail(M0.copy(), M0.shape, 0.4)
    volume_cut = bd._get_masks_tail(
        M0.copy(), M0.shape, 0.4, Anchor((0, 0, 0), (0, 4, 0, 10, 0, 10), (40, 100, 100), False).big_mask_voxels
    )
    assert (crop_cut > 0).sum() == 1 and (volume_cut > 0).sum() == 241  # the 240-voxel mask: cut / kept


def test_merged_nucleus_resegmentation_is_content_relative_for_any_shift(monkeypatch, tmp_path):
    """Gap 6: a merged nucleus is re-segmented on a crop of its own bounding box plus padding, so its crop, the
    (deterministic) evaluation of that crop and the integration of the split move with the content, for ANY shift
    (no stride or ds multiple needed). The orchestrator runs it on the anchored output region, so a crop face no
    longer clips the box. The detector and the network are stubbed; the crop and integration code is BFS's."""
    from bfs2.segmentation import cellpose_wrapper
    from bfs2.segmentation import orchestrator as orch
    from tests.test_segmentation.test_ooc import install_cupy_on_numpy

    install_cupy_on_numpy(monkeypatch)
    rng = np.random.default_rng(3)
    base_vol = rng.normal(100, 5, (12, 30, 34)).astype(np.float32)
    base_masks = np.zeros((12, 30, 34), np.uint16)
    base_masks[3:9, 8:20, 6:26] = 1  # one "merged" object: two lobes
    base_vol[3:9, 8:20, 6:15] += 400
    base_vol[3:9, 8:20, 17:26] += 900

    def detect(volume, mask, **_kw):
        z, y, x = np.nonzero(mask == 1)
        return [{"obj_id": 1, "bbox": (z.min(), y.min(), x.min(), z.max() + 1, y.max() + 1, x.max() + 1)}]

    def split(model, crop, **_kw):  # a deterministic function of the crop: lobes by intensity
        out = np.zeros(crop.shape, np.uint16)
        out[crop > np.percentile(crop, 70)] = 2
        out[(crop > np.percentile(crop, 40)) & (out == 0)] = 1
        return out, None, None

    monkeypatch.setattr("bfs2.segmentation.merge_detection.detect_merged_nuclei_gpu", detect)
    monkeypatch.setattr(cellpose_wrapper, "eval_3d_flows_for_resegmentation", split)
    kw = {
        "model": object(), "model_cache": None, "gpu_device": None, "anisotropy": 1.0, "output_dir": tmp_path,
        "base_name": "x", "merged_volume_threshold": 2.0, "merged_z_peak_threshold": 2, "merged_score_threshold": 0.4,
        "merged_smoothing_sigma": 1.0, "merged_peak_height_ratio": 0.15, "merged_peak_prominence_ratio": 0.1,
        "merged_peak_distance": 4, "merged_padding": (1, 1, 1), "merged_min_overlap_ratio": 0.5, "reseg_batch_size": 4,
        "save_analysis": False, "save_crops": False,
    }  # fmt: skip
    results = []
    for shift in ((0, 0, 0), (1, 3, 7), (2, 5, 1)):
        vol = np.zeros((16, 40, 44), np.float32)
        masks = np.zeros((16, 40, 44), np.uint16)
        sl = tuple(slice(s, s + n) for s, n in zip(shift, base_vol.shape, strict=True))
        vol[sl], masks[sl] = base_vol, base_masks
        out = orch._run_merge_detection_and_resegmentation(masks, vol, **kw)
        results.append(out[sl])
    assert results[0].max() >= 2, "the object must have been split"
    assert all(np.array_equal(r, results[0]) for r in results[1:])
