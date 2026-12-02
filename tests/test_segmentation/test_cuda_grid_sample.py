"""T-S1 on the GPU: the CuPy kernel equals torch's CUDA ``grid_sample`` bit for bit, then the block engine.

Every test here needs a CUDA device, CuPy and torch, and skips without them. The CPU half of the proof
(emulator == kernel source, fma32 exactness, NVRTC compile) is ``test_cuda_grid_sample_emulator.py``.

Run first, on an idle GPU (stops at the first mismatch):

    CUDA_VISIBLE_DEVICES=0 python -m pytest -p no:cacheprovider -o addopts="" -x -q \
        tests/test_segmentation/test_cuda_grid_sample.py -m gpu -k "torch_cuda_grid_sample or emulator"

then the rest of the file (``-m gpu``), and the 1e9-point / int64 runs with ``-m "gpu and slow"``.
Real flows: set ``BFS_SEGCUDA_FLOWS`` to an ``.npz`` holding ``dP`` (3, Z, Y, X) and ``cellprob``.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from bfs2.segmentation import blockwise_dynamics as bd
from bfs2.segmentation import cuda_grid_sample as cgs
from tests.test_segmentation.test_blockwise_dynamics import CASES, _case
from tests.test_segmentation.test_cuda_grid_sample_emulator import (
    _field,
    _finals_raster,
    _points,
    _torch_grid_sample,
    _voxel_points,
)

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def cuda():
    """(torch, device, device index) -- skipped without CUDA; evaluated only when a gpu test is selected."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("cupy")
    pytest.importorskip("cellpose.dynamics")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    index = torch.cuda.current_device()
    return torch, torch.device("cuda", index), index


def _torch_cuda(torch, dev, im, P):
    return (
        torch.nn.functional.grid_sample(
            torch.from_numpy(im)[None].to(dev), torch.from_numpy(P)[None, None, None].to(dev), align_corners=False
        )[0, :, 0, 0]
        .cpu()
        .numpy()
    )


def _all_points(rng, vshape, n):
    """Random, k/8-aligned, nextafter, voxel centres/edges, exactly -1/0/+1 and clamped-from-outside points."""
    special = np.array([[-1, -1, -1], [1, 1, 1], [0, 0, 0], [-1, 1, 0], [1, -1, -0.0]], np.float32)
    return np.concatenate([_points(rng, n), _voxel_points(rng, n // 2, vshape), special])


def _assert_bitwise(mine, ref):
    differ = mine.view(np.uint32) != ref.view(np.uint32)
    assert not differ.any(), (
        f"{int(differ.any(0).sum())} of {differ.shape[1]} points differ; first {np.argwhere(differ)[:5].tolist()}, "
        f"mine {mine[differ][:5]}, torch {ref[differ][:5]}"
    )


@pytest.mark.parametrize(
    "vshape", [(7, 9, 11), (2, 5, 3), (16, 3, 2), (5, 31, 17), (3, 3, 3), (12, 12, 40), (1, 8, 9), (64, 64, 64)]
)
@pytest.mark.parametrize("channels,scale", [(3, 1.0), (3, 0.1), (3, 30.0), (1, 1.0)])
def test_kernel_equals_torch_cuda_grid_sample_bitwise(cuda, vshape, channels, scale):
    """T-S1: random fields (5% exact zeros), 1.5M points per case incl. borders, -1/0/+1 and clamped points."""
    torch, dev, index = cuda
    rng = np.random.default_rng([*vshape, channels, int(scale * 10)])
    im = _field(rng, vshape, scale)[:channels].copy()
    P = _all_points(rng, vshape, 1_000_000)
    mine = cgs.grid_sample_3d(im, P, index).get()
    _assert_bitwise(mine, _torch_cuda(torch, dev, im, P))


def test_emulator_equals_kernel_and_differs_from_torch_cpu(cuda):
    """The CPU emulator predicts the kernel bit for bit; torch's CPU kernel does not (the FMA sites)."""
    torch, _, index = cuda
    rng = np.random.default_rng(7)
    vshape = (9, 13, 11)
    im = _field(rng, vshape, 1.0)
    P = _all_points(rng, vshape, 200_000)
    mine = cgs.grid_sample_3d(im, P, index).get()
    emulated, bad = bd._sample(P, bd._Staged(im.reshape(3, -1), (0, 0, 0), vshape), vshape, fused=True)
    assert not bad.any()
    _assert_bitwise(mine, emulated)
    cpu = _torch_grid_sample(torch, im, P)
    assert (cpu.view(np.uint32) != mine.view(np.uint32)).mean() > 0.2


def test_runtime_self_check_and_auto_engine(cuda, monkeypatch):
    _, dev, index = cuda
    assert cgs.cuda_sampler_matches_torch(index)
    monkeypatch.setattr(bd, "_cuda_sampler_verified", {})
    monkeypatch.setenv(bd.MEMFIX_ENV, "block,block_cuda")
    assert bd._select_engine("auto", dev) == "block_cuda"
    monkeypatch.setenv(bd.MEMFIX_ENV, "block")
    assert bd._select_engine("auto", dev) == "global_torch"


def _cellpose_cuda_finals(dev, dP, cp, niter):
    from cellpose import dynamics

    inds = np.nonzero(cp > 0.0)
    return dynamics.steps_interp(dP * (cp > 0.0) / 5.0, inds, niter, device=dev).cpu().numpy()


@pytest.mark.parametrize("name", ["cells", "aniso", "smooth_random", "thin"])
@pytest.mark.parametrize("block,halo,doublings", [((8, 8, 8), 2, 1), ((5, 7, 6), 1, 0), ((64, 64, 64), 0, 0)])
def test_block_cuda_trajectories_equal_steps_interp_on_cuda(cuda, name, block, halo, doublings):
    """Final float positions (before .int()) equal Cellpose's steps_interp on the same GPU, escapes included."""
    _, dev, index = cuda
    dP, cp = _case(name)
    src = bd.ArrayFlowSource(dP, cp)
    st = {"points": 0}
    pt = _finals_raster(src, 80, block, halo, doublings, True, st, follow=bd._cuda_follow(index)) + np.float32(1)
    pt *= np.float32(0.5)
    ext = bd._axis_extents(src.shape)
    for k in range(3):
        pt[:, k] *= np.float32(ext[k])
    mine = np.ascontiguousarray(pt[:, [2, 1, 0]].T)
    ref = np.ascontiguousarray(_cellpose_cuda_finals(dev, dP, cp, 80))
    assert np.array_equal(mine.view(np.uint32), ref.view(np.uint32))
    if halo:
        assert sum(st["escaped_per_level"]) > 0


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize(
    "engine,block,halo", [("block_cuda", (8, 8, 8), 2), ("block_cuda", (16, 12, 10), 1), ("global_torch", (7, 9, 8), 0)]
)
def test_block_cuda_masks_equal_cellpose_on_cuda(cuda, monkeypatch, name, engine, block, halo):
    """End to end: identical masks and dtype to resize_and_compute_masks(..., device=cuda)."""
    from cellpose import dynamics

    _, dev, _ = cuda
    monkeypatch.setattr(bd, "_TORCH_CHUNK", 500)
    monkeypatch.setattr(bd, "_SLAB", 3)
    dP, cp = _case(name)
    kw = {"niter": 100, "cellprob_threshold": 0.0, "flow_threshold": 0.4, "min_size": 15, "max_size_fraction": 0.4}
    ref = dynamics.resize_and_compute_masks(dP, cp, do_3D=True, resize=None, device=dev, **kw)
    st = {}
    mine = bd.compute_masks_blockwise((dP, cp), device=dev, block=block, halo=halo, engine=engine, stats=st, **kw)
    assert st["engine"] == engine
    assert mine.dtype == ref.dtype and np.array_equal(mine, ref)


@pytest.mark.skipif(not os.environ.get("BFS_SEGCUDA_FLOWS"), reason="set BFS_SEGCUDA_FLOWS to captured flows (.npz)")
@pytest.mark.slow
def test_block_cuda_masks_equal_cellpose_on_real_flows(cuda):
    from cellpose import dynamics

    _, dev, _ = cuda
    with np.load(os.environ["BFS_SEGCUDA_FLOWS"]) as f:
        dP, cp = f["dP"].astype(np.float32), f["cellprob"].astype(np.float32)
    kw = {"niter": 200, "cellprob_threshold": 0.0, "flow_threshold": 0.4, "min_size": 15, "max_size_fraction": 0.4}
    ref = dynamics.resize_and_compute_masks(dP, cp, do_3D=True, resize=None, device=dev, **kw)
    st = {}
    mine = bd.compute_masks_blockwise((dP, cp), device=dev, engine="block_cuda", stats=st, **kw)
    print("escapes per halo level", st["escaped_per_level"], "point-wise", st.get("pointwise"))
    assert mine.dtype == ref.dtype and np.array_equal(mine, ref)


@pytest.mark.slow
def test_kernel_equals_torch_cuda_on_1e9_points(cuda):
    """T-S1 at scale: 1e9 (field, point) pairs, 100 random fields of varying shape and scale."""
    torch, dev, index = cuda
    rng = np.random.default_rng(2026)
    total = 0
    for _ in range(100):
        vshape = tuple(int(v) for v in rng.integers(2, 48, 3))
        im = _field(rng, vshape, float(10.0 ** rng.uniform(-2, 2)))
        P = _all_points(rng, vshape, 6_666_667)
        _assert_bitwise(cgs.grid_sample_3d(im, P, index).get(), _torch_cuda(torch, dev, im, P))
        total += P.shape[0]
    assert total >= 1_000_000_000


@pytest.mark.slow
def test_kernel_equals_torch_cuda_on_the_int64_index_path(cuda):
    """Past 2^31 input elements ATen switches to grid_sampler_3d_kernel<float, int64_t>: same arithmetic."""
    torch, dev, index = cuda
    if torch.cuda.get_device_properties(dev).total_memory < 24 * 2**30:
        pytest.skip("needs ~20 GB of device memory")
    vshape = (700, 1024, 1024)  # 3 * 734M = 2.2e9 elements > 2^31
    rng = np.random.default_rng(11)
    im = torch.empty((1, 3, *vshape), dtype=torch.float32, device=dev)
    for c in range(3):
        im[0, c].normal_(generator=torch.Generator(device=dev).manual_seed(c))
    P = _all_points(rng, vshape, 2_000_000)
    ref = torch.nn.functional.grid_sample(im, torch.from_numpy(P)[None, None, None].to(dev), align_corners=False)
    ref = ref[0, :, 0, 0].cpu().numpy()
    import cupy as cp

    mine = cgs.grid_sample_3d(cp.from_dlpack(im[0].detach()), P, index).get()
    _assert_bitwise(mine, ref)
