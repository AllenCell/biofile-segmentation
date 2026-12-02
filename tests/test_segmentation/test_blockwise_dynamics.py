"""Block-wise Cellpose 3D dynamics must equal Cellpose's own whole-volume result, bit for bit.

Two layers of evidence:
- torch-free: the block engine (many small cores, tiny halos that force escapes) equals the same
  engine run as one whole-volume block, and its block-wise mask building equals an independent dense
  transcription of ``get_masks_torch``; working memory is measured with tracemalloc.
- against Cellpose itself (needs torch + cellpose): the sampler vs ``grid_sample``, trajectories vs
  ``steps_interp``, masks vs ``get_masks_torch`` and end to end vs ``resize_and_compute_masks``.
"""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest
from scipy import ndimage

from bfs2.segmentation import blockwise_dynamics as bd

# --------------------------------------------------------------------------------------------------
# Synthetic flow fields
# --------------------------------------------------------------------------------------------------


def _cells(shape, centers, radii, *, noise=0.0, seed=0, flow_gain=(1.0, 1.0, 1.0)):
    """Cellpose-like output: flows of magnitude ~5 toward each ellipsoid's centre, cellprob > 0 inside."""
    rng = np.random.default_rng(seed)
    grid = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    dP = np.zeros((3, *shape), np.float64)
    cellprob = np.full(shape, -4.0)
    best = np.full(shape, np.inf)
    for c, r in zip(centers, radii, strict=True):
        d = np.stack([g - c_ for g, c_ in zip(grid, c, strict=True)]).astype(np.float64)
        rr = np.sqrt(((d / np.asarray(r, float)[:, None, None, None]) ** 2).sum(0))
        inside = (rr < 1.0) & (rr < best)
        best[inside] = rr[inside]
        norm = np.maximum(np.sqrt((d**2).sum(0)), 1e-3)
        for a in range(3):
            dP[a][inside] = (-5.0 * flow_gain[a] * d[a] / norm)[inside]
        cellprob[inside] = 4.0 * (1.0 - rr[inside]) + 0.5
    dP += noise * rng.standard_normal(dP.shape)
    cellprob += noise * rng.standard_normal(shape)
    return dP.astype(np.float32), cellprob.astype(np.float32)


def _smooth_random(shape, seed, gain=40.0, sigma=2.0):
    """Coherent random flows (sinks and saddles) with ~40% foreground."""
    rng = np.random.default_rng(seed)
    dP = np.stack([ndimage.gaussian_filter(rng.standard_normal(shape), sigma) for _ in range(3)]) * gain
    cellprob = ndimage.gaussian_filter(rng.standard_normal(shape), sigma) * 20.0 - 0.3
    return dP.astype(np.float32), cellprob.astype(np.float32)


def _case(name):
    if name == "cells":  # cells crossing 8- and 16-voxel block borders, two touching pairs
        return _cells(
            (20, 30, 34),
            [(8, 8, 8), (8, 8, 17), (12, 21, 16), (15, 16, 27), (4, 24, 29), (16, 6, 5)],
            [(4, 4, 4), (4, 5, 4), (5, 6, 5), (4, 4, 5), (3, 5, 4), (3, 4, 4)],
            noise=0.4,
            seed=1,
        )
    if name == "aniso":  # ellipsoids flattened in z, z-flows weaker (resampled anisotropic output)
        return _cells(
            (12, 40, 38),
            [(6, 12, 12), (5, 16, 26), (7, 29, 16), (6, 30, 30)],
            [(3, 8, 7), (2, 7, 8), (3, 7, 9), (3, 6, 6)],
            noise=0.3,
            seed=2,
            flow_gain=(0.35, 1.0, 1.0),
        )
    if name == "smooth_random":
        return _smooth_random((16, 22, 20), seed=3)
    if name == "sparse":  # one corner occupied, most blocks empty
        return _cells((24, 32, 32), [(5, 6, 6), (6, 6, 14)], [(4, 4, 4), (4, 4, 4)], noise=0.3, seed=4)
    if name == "thin":  # two planes
        return _cells((2, 21, 23), [(0, 8, 8), (1, 13, 15)], [(2, 5, 5), (2, 5, 6)], noise=0.2, seed=5)
    if name == "empty":
        dP, cp = _cells((10, 12, 14), [(5, 6, 7)], [(3, 3, 3)], seed=6)
        return dP, cp - 20.0
    raise KeyError(name)


CASES = ["cells", "aniso", "smooth_random", "sparse", "thin", "empty"]
# (block, halo, max_halo_doublings): tiny halos force escapes, doublings=0 forces the point-wise path
GEOMETRIES = [((8, 8, 8), 2, 1), ((16, 12, 10), 3, 0), ((5, 7, 6), 1, 2)]


def _np_rank(npts):
    return np.argsort(npts, kind="stable")


def _np_rank_reversed_ties(npts):
    """Ascending counts, ties in reverse raster order: a second valid argsort."""
    return np.argsort(-npts, kind="stable")[::-1]


def _follow_finals(src, niter, thr, block, halo, doublings, stats=None):
    """Final normalised positions of every foreground point, in global raster order."""
    st = {"points": 0} if stats is None else stats
    cores = bd._grid(src.shape, block)
    parts = {}
    for ci, P in bd._follow_blocks(src, cores, niter, thr, bd._triple(halo), doublings, st):
        parts[ci] = P
    flat, finals = [], []
    for ci, P in parts.items():
        _, cp = src.read(*bd._slices(*cores[ci]))
        z, y, x = bd._core_points(cp, cores[ci], cores[ci][0], thr)
        flat.append((z * src.shape[1] + y) * src.shape[2] + x)
        finals.append(P)
    if not flat:
        return np.empty((0, 3), np.float32)
    order = np.argsort(np.concatenate(flat))
    return np.concatenate(finals)[order]


# --------------------------------------------------------------------------------------------------
# Independent dense transcription of get_masks_torch (numpy), used as the block builder's reference
# --------------------------------------------------------------------------------------------------


def _dense_get_masks_M0(dest, inds, shape, rank):
    """get_masks_torch up to ``M0[inds] = M1``: dense padded histogram, scipy max filters."""
    R = 20
    pz, rem = np.divmod(dest, shape[1] * shape[2])
    py, px = np.divmod(rem, shape[2])
    h = np.zeros([s + 2 * R for s in shape], np.int32)
    np.add.at(h, (pz + R, py + R, px + R), 1)
    hmax = ndimage.maximum_filter(h, size=5, mode="constant", cval=0)
    seeds = np.argwhere((h == hmax) & (h > 10))
    if len(seeds) == 0:
        return None
    npts = h[tuple(seeds.T)]
    seeds = seeds[rank(npts)]
    off = np.arange(-5, 6)
    box = h[
        seeds[:, 0, None, None, None] + off[None, :, None, None],
        seeds[:, 1, None, None, None] + off[None, None, :, None],
        seeds[:, 2, None, None, None] + off[None, None, None, :],
    ]
    grown = np.zeros(box.shape, bool)
    grown[:, 5, 5, 5] = True
    for _ in range(5):
        grown = ndimage.maximum_filter(grown, size=(1, 3, 3, 3), mode="constant", cval=0) & (box > 2)
    M1 = np.zeros(h.shape, np.int64)
    i, a, b, c = np.nonzero(grown)
    np.maximum.at(M1, (seeds[i, 0] + a - 5, seeds[i, 1] + b - 5, seeds[i, 2] + c - 5), i + 1)
    M0 = np.zeros(shape, "uint16" if len(seeds) < 2**16 else "uint32")
    M0[inds] = M1[pz + R, py + R, px + R]
    return M0


def _dests_per_core(src, cores, thr, dest_by_voxel):
    out = []
    for core in cores:
        _, cp = src.read(*bd._slices(*core))
        z, y, x = bd._core_points(cp, core, core[0], thr)
        out.append(dest_by_voxel[(z * src.shape[1] + y) * src.shape[2] + x])
    return out


def _tie_heavy_points(shape, seed):
    """Destinations clustered so that many seeds share a count and their expansions overlap."""
    rng = np.random.default_rng(seed)
    V = int(np.prod(shape))
    dest = []
    for _ in range(40):
        c = [int(rng.integers(3, s - 3)) for s in shape]
        n = int(rng.choice([11, 12, 12, 12, 13, 15]))  # repeated counts -> argsort ties
        dest += [(c[0] * shape[1] + c[1]) * shape[2] + c[2]] * n
        for _ in range(int(rng.integers(0, 12))):  # shoulders that expansions may claim (> 2 points)
            d = [min(max(c_ + int(rng.integers(-3, 4)), 0), s - 1) for c_, s in zip(c, shape, strict=True)]
            dest += [(d[0] * shape[1] + d[1]) * shape[2] + d[2]] * int(rng.integers(1, 6))
    dest = np.array(dest, np.int64)
    src_flat = np.sort(rng.choice(V, size=dest.size, replace=False))
    return dest[rng.permutation(dest.size)], src_flat


# --------------------------------------------------------------------------------------------------
# Torch-free: block decomposition == whole volume
# --------------------------------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("block,halo,doublings", GEOMETRIES)
def test_block_follow_equals_one_whole_volume_block(name, block, halo, doublings):
    """Trajectories on small cores with escapes are bitwise the single-block trajectories."""
    dP, cp = _case(name)
    src = bd.ArrayFlowSource(dP, cp)
    whole = _follow_finals(src, 60, 0.0, src.shape, 0, 0)
    st = {"points": 0}
    blocks = _follow_finals(src, 60, 0.0, block, halo, doublings, st)
    assert whole.dtype == blocks.dtype == np.float32
    assert np.array_equal(whole.view(np.uint32), blocks.view(np.uint32))
    if name in ("cells", "smooth_random"):
        assert st["escaped_per_level"][0] > 0, "geometry did not exercise the confinement flag"


@pytest.mark.unit
def test_step_chunking_and_pointwise_fallback_are_exact(monkeypatch):
    dP, cp = _case("smooth_random")
    src = bd.ArrayFlowSource(dP, cp)
    whole = _follow_finals(src, 20, 0.0, src.shape, 0, 0)
    monkeypatch.setattr(bd, "_STEP_CHUNK", 37)
    st = {"points": 0}
    blocks = _follow_finals(src, 20, 0.0, (6, 6, 6), 1, 0, st)
    assert st["pointwise"] > 0
    assert np.array_equal(whole.view(np.uint32), blocks.view(np.uint32))


@pytest.mark.unit
@pytest.mark.parametrize("name", ["cells", "smooth_random", "aniso"])
def test_rebinned_fallback_follows_long_paths_over_many_boxes_exactly(name):
    """Paths much longer than the halo leave box after box: each is re-binned where it stopped, round after
    round, and ends where the whole-volume trajectory ends (the fallback that replaced point-by-point stepping)."""
    dP, cp = _case(name)
    src = bd.ArrayFlowSource(dP, cp)
    whole = _follow_finals(src, 80, 0.0, src.shape, 0, 0)
    st = {"points": 0}
    blocks = _follow_finals(src, 80, 0.0, (4, 4, 4), 1, 0, st)
    assert st["pointwise"] > 0 and st["rebin_rounds"] > 2 and st["rebin_boxes"] > st["rebin_rounds"]
    assert st["rebin_boxes"] < st["pointwise"], "the fallback stages boxes of points, not one box per point"
    assert np.array_equal(whole.view(np.uint32), blocks.view(np.uint32))


@pytest.mark.unit
@pytest.mark.parametrize("name", ["cells", "aniso", "smooth_random", "sparse", "thin"])
@pytest.mark.parametrize("mask_block", [(4, 4, 4), (7, 9, 5), (64, 64, 64)])
def test_block_masks_equal_dense_get_masks(name, mask_block):
    """Histogram, seeds (radius 2), reach (5) and expansion (5) on blocks equal the dense algorithm."""
    dP, cp = _case(name)
    src = bd.ArrayFlowSource(dP, cp)
    finals = _follow_finals(src, 80, 0.0, src.shape, 0, 0)
    inds = np.nonzero(cp > 0.0)
    ext = bd._axis_extents(src.shape)
    dest = bd._destinations(finals, ext, src.shape)
    dest_by_voxel = np.full(cp.size, -1, np.int64)
    dest_by_voxel[np.ravel_multi_index(inds, cp.shape)] = dest
    cores = bd._grid(src.shape, (8, 8, 8))
    st = {}
    M0 = bd._assemble(src, cores, _dests_per_core(src, cores, 0.0, dest_by_voxel), mask_block, 0.0, _np_rank, st)
    ref = _dense_get_masks_M0(dest, inds, src.shape, _np_rank)
    assert (M0 is None) == (ref is None)
    if ref is not None:
        assert M0.dtype == ref.dtype and np.array_equal(M0, ref)
        assert M0.max() > 0


@pytest.mark.unit
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_seed_ties_and_overlaps_equal_dense_get_masks(seed):
    """Many equal counts and overlapping expansions: labels follow the injected ranking exactly."""
    shape = (18, 20, 22)
    dest, src_flat = _tie_heavy_points(shape, seed)
    cp = np.full(shape, -1.0, np.float32)
    cp.reshape(-1)[src_flat] = 1.0
    src = bd.ArrayFlowSource(np.zeros((3, *shape), np.float32), cp)
    dest_by_voxel = np.full(cp.size, -1, np.int64)
    dest_by_voxel[src_flat] = dest
    cores = bd._grid(shape, (6, 7, 8))
    dests = _dests_per_core(src, cores, 0.0, dest_by_voxel)
    results = []
    for rank in (_np_rank, _np_rank_reversed_ties):
        M0 = bd._assemble(src, cores, dests, (5, 6, 7), 0.0, rank, {})
        assert np.array_equal(M0, _dense_get_masks_M0(dest, np.unravel_index(src_flat, shape), shape, rank))
        results.append(M0)
    assert not np.array_equal(*results), "the case does not exercise tie-breaking"


@pytest.mark.unit
def test_get_masks_tail_removes_big_masks_and_renumbers():
    pytest.importorskip("fastremap")  # a Cellpose dependency, absent in CI
    M0 = np.zeros((4, 5, 6), np.uint16)
    M0[:3] = 7  # 90 of 120 voxels > 0.4 -> removed
    M0[3, :2, :2] = 3
    out = bd._get_masks_tail(M0.copy(), M0.shape, 0.4)
    assert out.dtype == np.uint16 and set(np.unique(out)) == {0, 1} and (out == 1).sum() == 4
    assert bd._get_masks_tail(None, (2, 3, 4), 0.4).sum() == 0


# --------------------------------------------------------------------------------------------------
# Torch-free: working memory is bounded by the block, not the volume
# --------------------------------------------------------------------------------------------------


def _traced_peak(fn):
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        out = fn()
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    return out, peak


@pytest.mark.unit
def test_working_memory_is_bounded_by_block_size_not_volume_size():
    """Same cells in a volume 8x larger: block working memory is flat, a dense histogram's is not."""
    centers, radii = [(6, 8, 8), (6, 8, 17), (12, 18, 10), (16, 12, 22)], [(4, 4, 4), (4, 5, 4), (4, 4, 5), (3, 4, 4)]
    small, large = (24, 48, 48), (48, 96, 96)
    block, halo = (12, 12, 12), 3
    peaks, dense_peaks = {}, {}
    for shape in (small, large):
        dP, cp = _cells(shape, centers, radii, noise=0.2, seed=7)
        src = bd.ArrayFlowSource(dP, cp)
        M0, peak = _traced_peak(
            lambda src=src: bd._blockwise_M0(
                src,
                niter=60,
                cellprob_threshold=0.0,
                block=block,
                halo=(halo, halo, halo),
                max_halo_doublings=1,
                rank=_np_rank,
                stats={"points": 0},
            )
        )
        peaks[shape] = peak - M0.nbytes
        finals = _follow_finals(src, 60, 0.0, src.shape, 0, 0)
        dest = bd._destinations(finals, bd._axis_extents(shape), shape)
        ref, dense_peak = _traced_peak(
            lambda d=dest, c=cp, s=shape: _dense_get_masks_M0(d, np.nonzero(c > 0), s, _np_rank)
        )
        assert np.array_equal(M0, ref)
        dense_peaks[shape] = dense_peak - ref.nbytes
    grow = int(np.prod(large)) / int(np.prod(small))
    assert grow == 8
    # the measurement sees volume-sized buffers: the dense algorithm's working set grows with V
    assert dense_peaks[large] > 2.5 * dense_peaks[small]
    # the block engine's does not, and stays below one float32 per voxel of the large volume
    assert peaks[large] < 1.25 * peaks[small]
    assert peaks[large] < 4 * int(np.prod(large))
    staged = int(np.prod([b + 4 * halo for b in block]))  # the largest staged box (halo doubled once)
    assert peaks[large] < 64 * staged + (1 << 20)


# --------------------------------------------------------------------------------------------------
# Torch-free: the guard over the mirrored Cellpose internals
# --------------------------------------------------------------------------------------------------


@pytest.mark.unit
def test_mirrored_cellpose_internals_are_unchanged():
    """Fails loudly when Cellpose is upgraded or any mirrored function's source changes."""
    if bd._cellpose_dir() is None:
        pytest.skip("cellpose not installed")
    problems = bd.cellpose_internals_changed()
    assert problems == [], (
        "blockwise_dynamics reproduces cellpose "
        f"{bd.CELLPOSE_VERSION} internals that changed: {problems}. Re-derive the block engine against the "
        "new code (and re-run the Cellpose comparison tests) before updating MIRRORED_SOURCES."
    )
    assert set(bd.cellpose_source_hashes()) == set(bd.MIRRORED_SOURCES)


@pytest.mark.unit
def test_guard_reports_a_changed_function(monkeypatch):
    if bd._cellpose_dir() is None:
        pytest.skip("cellpose not installed")
    monkeypatch.setitem(bd.MIRRORED_SOURCES, "dynamics.get_masks_torch", "0" * 64)
    assert bd.cellpose_internals_changed() == ["dynamics.get_masks_torch changed"]
    with pytest.raises(bd.CellposeInternalsChanged, match="get_masks_torch"):
        bd.compute_masks_blockwise((np.zeros((3, 4, 4, 4), np.float32), np.zeros((4, 4, 4), np.float32)))


@pytest.mark.unit
def test_guard_reports_a_different_version(monkeypatch):
    monkeypatch.setattr(bd, "_dist_version", lambda name: "4.3.0")
    assert "cellpose 4.3.0 (expected 4.2.1.1)" in bd.cellpose_internals_changed()


@pytest.mark.unit
def test_unreadable_cellpose_sources_keep_cellposes_own_masks_with_a_warning(monkeypatch, caplog):
    """A frozen build has no .py sources: the guard refuses the block path instead of raising."""
    monkeypatch.setattr(bd, "_dist_version", lambda name: bd.CELLPOSE_VERSION)

    def missing():
        raise FileNotFoundError("dynamics.py")

    monkeypatch.setattr(bd, "cellpose_source_hashes", missing)
    problems = bd.cellpose_internals_changed()
    assert len(problems) == 1 and "Cellpose source unreadable (FileNotFoundError" in problems[0]
    monkeypatch.setenv(bd.MEMFIX_ENV, "block")
    assert bd.enabled() is False
    assert "source unreadable" in caplog.text


@pytest.mark.unit
@pytest.mark.parametrize(
    "value,expected",
    [("", False), ("block", True), ("pct, BLOCK ,lean", True), ("pct,lean", False), ("block_cuda", True)],
)
def test_requested_reads_the_memfix_env(monkeypatch, value, expected):
    monkeypatch.setenv(bd.MEMFIX_ENV, value)
    assert bd.requested() is expected


@pytest.mark.unit
def test_enabled_refuses_changed_internals_with_a_warning(monkeypatch, caplog):
    monkeypatch.setenv(bd.MEMFIX_ENV, "block")
    monkeypatch.setattr(bd, "cellpose_internals_changed", lambda: ["dynamics.steps_interp changed"])
    assert bd.enabled() is False
    assert "steps_interp changed" in caplog.text
    monkeypatch.setattr(bd, "cellpose_internals_changed", lambda: [])
    assert bd.enabled() is True
    monkeypatch.delenv(bd.MEMFIX_ENV)
    assert bd.enabled() is False


@pytest.mark.unit
def test_flow_source_validation():
    with pytest.raises(ValueError, match="dP"):
        bd.ArrayFlowSource(np.zeros((2, 4, 4, 4), np.float32), np.zeros((4, 4, 4), np.float32))
    with pytest.raises(TypeError):
        bd.as_flow_source(np.zeros((4, 4, 4)))
    with pytest.raises(ValueError):
        bd._triple((1, 2))


# --------------------------------------------------------------------------------------------------
# Against Cellpose itself (torch + cellpose, CPU)
# --------------------------------------------------------------------------------------------------


@pytest.fixture
def cellpose_cpu():
    torch = pytest.importorskip("torch")
    dynamics = pytest.importorskip("cellpose.dynamics")
    torch.set_num_threads(1)
    return torch, dynamics


@pytest.mark.unit
@pytest.mark.parametrize("seed", range(6))
def test_sampler_equals_grid_sample_bitwise(cellpose_cpu, seed):
    """T-S1 on CPU: random fields, random/edge/grid-aligned points, several volume shapes."""
    torch, _ = cellpose_cpu
    rng = np.random.default_rng(seed)
    vshape = [(7, 9, 11), (2, 5, 3), (16, 3, 2), (5, 31, 17), (3, 3, 3), (12, 12, 40)][seed]
    im = (rng.standard_normal((3, *vshape)) * [0.1, 1.0, 30.0][seed % 3]).astype(np.float32)
    P = rng.uniform(-1.1, 1.1, (50000, 3)).astype(np.float32)
    P[:10000] = np.round(P[:10000] * 8) / 8
    P[10000:12000] = np.nextafter(P[10000:12000], np.float32(0))
    np.clip(P, -1, 1, out=P)
    new, bad = bd._step(P, bd._Staged(im.reshape(3, -1), (0, 0, 0), vshape), vshape)
    ref = torch.nn.functional.grid_sample(
        torch.from_numpy(im)[None], torch.from_numpy(P)[None, None, None], align_corners=False
    )[0, :, 0, 0].numpy()
    expect = np.clip(P + ref.T, -1.0, 1.0)
    assert not bad.any()
    assert np.array_equal(new.view(np.uint32), expect.view(np.uint32))
    assert bd.sampler_matches_torch()


def _cellpose_follow(dynamics, dP, cp, niter, thr):
    inds = np.nonzero(cp > thr)
    p = dynamics.steps_interp(dP * (cp > thr) / 5.0, inds, niter)
    return p.numpy() if hasattr(p, "numpy") else p


@pytest.mark.unit
@pytest.mark.parametrize("name", ["cells", "aniso", "smooth_random", "thin"])
def test_trajectories_equal_steps_interp_bitwise(cellpose_cpu, name):
    """Final float positions (before .int()) equal Cellpose's steps_interp, including escapes."""
    _, dynamics = cellpose_cpu
    dP, cp = _case(name)
    src = bd.ArrayFlowSource(dP, cp)
    ref = _cellpose_follow(dynamics, dP, cp, 80, 0.0)  # (3, N) z, y, x
    finals = _follow_finals(src, 80, 0.0, (8, 8, 8), 2, 1)
    pt = finals + np.float32(1)
    pt *= np.float32(0.5)
    ext = bd._axis_extents(src.shape)
    for k in range(3):
        pt[:, k] *= np.float32(ext[k])
    mine = pt[:, [2, 1, 0]].T
    assert np.array_equal(np.ascontiguousarray(mine).view(np.uint32), np.ascontiguousarray(ref).view(np.uint32))


@pytest.mark.unit
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_block_masks_equal_get_masks_torch(cellpose_cpu, seed):
    """T-TIE: tie-heavy destinations; the block builder with Cellpose's own argsort equals get_masks_torch."""
    torch, dynamics = cellpose_cpu
    shape = (18, 20, 22)
    dest, src_flat = _tie_heavy_points(shape, seed)
    cp = np.full(shape, -1.0, np.float32)
    cp.reshape(-1)[src_flat] = 1.0
    src = bd.ArrayFlowSource(np.zeros((3, *shape), np.float32), cp)
    dest_by_voxel = np.full(cp.size, -1, np.int64)
    dest_by_voxel[src_flat] = dest
    cores = bd._grid(shape, (6, 7, 8))
    M0 = bd._assemble(
        src, cores, _dests_per_core(src, cores, 0.0, dest_by_voxel), (5, 6, 7), 0.0, bd.rank_seeds_like_cellpose, {}
    )
    mine = bd._get_masks_tail(M0, shape, 0.4)
    inds = np.unravel_index(src_flat, shape)
    order = np.argsort(src_flat)
    pz, rem = np.divmod(dest[order], shape[1] * shape[2])
    py, px = np.divmod(rem, shape[2])
    p_final = torch.from_numpy(np.stack([pz, py, px]).astype(np.int32))
    ref = dynamics.get_masks_torch(p_final, inds, shape, max_size_fraction=0.4)
    assert mine.dtype == ref.dtype and np.array_equal(mine, ref)


def _cellpose_masks(dynamics, dP, cp, **kw):
    import torch

    return dynamics.resize_and_compute_masks(dP, cp, do_3D=True, resize=None, device=torch.device("cpu"), **kw)


@pytest.mark.unit
@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize(
    "engine,block,halo", [("block", (8, 8, 8), 2), ("block", (16, 12, 10), 1), ("global_torch", (7, 9, 8), 0)]
)
def test_masks_equal_resize_and_compute_masks(cellpose_cpu, monkeypatch, name, engine, block, halo):
    """End to end: identical arrays and dtype to Cellpose's 3D mask stage."""
    _, dynamics = cellpose_cpu
    monkeypatch.setattr(bd, "_TORCH_CHUNK", 500)
    monkeypatch.setattr(bd, "_SLAB", 3)
    dP, cp = _case(name)
    kw = {"niter": 100, "cellprob_threshold": 0.0, "flow_threshold": 0.4, "min_size": 15, "max_size_fraction": 0.4}
    ref = _cellpose_masks(dynamics, dP, cp, **kw)
    st = {}
    mine = bd.compute_masks_blockwise((dP, cp), device="cpu", block=block, halo=halo, engine=engine, stats=st, **kw)
    assert mine.dtype == ref.dtype and mine.shape == ref.shape
    assert np.array_equal(mine, ref)
    if name in ("cells", "aniso", "smooth_random"):
        assert ref.max() > 0


@pytest.mark.unit
@pytest.mark.parametrize("thr,min_size,niter", [(-2.0, 1000, 200), (1.0, 0, 30)])
def test_masks_equal_cellpose_other_parameters(cellpose_cpu, thr, min_size, niter):
    _, dynamics = cellpose_cpu
    dP, cp = _case("cells")
    kw = {
        "niter": niter,
        "cellprob_threshold": thr,
        "flow_threshold": 0.0,
        "min_size": min_size,
        "max_size_fraction": 0.4,
    }
    ref = _cellpose_masks(dynamics, dP, cp, **kw)
    mine = bd.compute_masks_blockwise((dP, cp), device="cpu", block=(10, 10, 10), halo=3, **kw)
    assert np.array_equal(mine, ref) and mine.dtype == ref.dtype


@pytest.mark.unit
def test_blockwise_accepts_a_block_reading_source(cellpose_cpu):
    """A virtual source that serves copies by block (like segscale's TiledSource) gives the same masks."""
    _, dynamics = cellpose_cpu
    dP, cp = _case("cells")

    class Tiled:
        shape = cp.shape

        def read(self, zs, ys, xs):
            return dP[:, zs, ys, xs].copy(), cp[zs, ys, xs].copy()

    ref = _cellpose_masks(dynamics, dP, cp, niter=100, min_size=15)
    assert np.array_equal(bd.compute_masks_blockwise(Tiled(), niter=100, min_size=15, block=9, halo=2), ref)


@pytest.mark.unit
def test_eval_3d_flows_uses_blockwise_masks_behind_the_flag(cellpose_cpu, monkeypatch):
    """The call site: eval(compute_masks=False) flows -> block-wise masks == Cellpose's masks."""
    torch, dynamics = cellpose_cpu
    from bfs2.segmentation import cellpose_wrapper

    dP, cp = _case("aniso")
    ref = _cellpose_masks(dynamics, dP, cp, niter=200, cellprob_threshold=0.0, min_size=20)
    calls = []

    class FakeModel:
        device = torch.device("cpu")

        def eval(self, volume, **kw):
            calls.append(kw)
            masks = np.zeros(0) if not kw.get("compute_masks", True) else ref
            return masks, [None, dP, cp], None

    monkeypatch.setenv(bd.MEMFIX_ENV, "block")
    masks, flows, _ = cellpose_wrapper.eval_3d_flows(
        FakeModel(), np.zeros(cp.shape, np.uint16), anisotropy=1.0, min_size=20, niter=0, flow3D_smooth=0
    )
    assert calls[-1]["compute_masks"] is False
    assert np.array_equal(masks, ref)
    monkeypatch.delenv(bd.MEMFIX_ENV)
    masks, _, _ = cellpose_wrapper.eval_3d_flows(
        FakeModel(), np.zeros(cp.shape, np.uint16), anisotropy=1.0, min_size=20, niter=0, flow3D_smooth=0
    )
    assert calls[-1]["compute_masks"] is True and masks is ref


@pytest.mark.unit
def test_cellpose_whole_volume_numpy_memory_grows_with_volume(cellpose_cpu):
    """Context for the bound above: Cellpose's own host-side numpy temporaries scale with V."""
    _, dynamics = cellpose_cpu
    centers, radii = [(6, 8, 8), (12, 18, 10)], [(4, 4, 4), (4, 4, 5)]
    peaks = []
    for shape in ((24, 32, 32), (48, 64, 64)):
        dP, cp = _cells(shape, centers, radii, noise=0.2, seed=7)
        out, peak = _traced_peak(lambda dP=dP, cp=cp: _cellpose_masks(dynamics, dP, cp, niter=60, min_size=15))
        peaks.append(peak - out.nbytes)
    assert peaks[1] > 6 * peaks[0]
