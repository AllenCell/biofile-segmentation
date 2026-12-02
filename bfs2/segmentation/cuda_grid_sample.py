"""A CuPy kernel that reproduces ATen's CUDA ``grid_sampler_3d`` bit for bit, as Cellpose 4.2.1.1 calls it.

Cellpose's ``dynamics.steps_interp`` follows flows with
``torch.nn.functional.grid_sample(im, pt, align_corners=False)``: trilinear, zero padding, float32,
input (1, 3, Z, Y, X), points (1, 1, 1, n, 3). ATen runs ``grid_sampler_3d_kernel<float, int>``
(``<float, int64_t>`` past 2^31 elements) from ``aten/src/ATen/native/cuda/GridSampler.cu``. nvcc
compiles it with ``-fmad=true``. Its SASS (``cuobjdump -sass libtorch_cuda.so``, torch 2.12.1+cu132,
both index types, sm_75 to sm_120) fuses exactly two places:

1. Un-normalisation ``((coord + 1.f) * size - 1) / 2``: ``FADD t = coord + 1``,
   ``FFMA u = t * float(size) - 1`` (one rounding), ``FMUL u * 0.5`` (exactly ``/ 2``).
2. Accumulation ``out_acc += v * w``: one ``FFMA`` per in-volume corner, from ``+0``, in the
   order tnw, tne, tsw, tse, bnw, bne, bsw, bse. Out-of-volume corners are skipped.

The corner weights are not fused (6 FADD, 12 FMUL): ``w1 = i - float(i0)``,
``w0 = float(i0 + 1) - i`` per axis, and ``(wx * wy) * wz`` per corner. ATen's CPU kernel rounds every
operation separately, so the CPU and CUDA ``grid_sample`` differ in the last bits.

``steps_interp`` differs between devices in one more place. On CUDA, ``pt[..., k] /= shape[k]``
multiplies by ``float(1.0 / shape[k])``, because ATen's ``div`` by a CPU scalar uses a reciprocal
computed in double. The CPU divides. Every other ``steps_interp`` operation rounds the same way on
both devices: the scaling by a scalar, ``pt += dPt``, the clamp, and the un-normalisation.

The kernel below writes every float operation with an explicit-rounding intrinsic
(``__fadd_rn``, ``__fsub_rn``, ``__fmul_rn``, ``__fmaf_rn``). It is compiled with ``--fmad=false``,
so neither NVRTC nor ptxas can fuse or split anything. ATen's ``/ 2`` is ``FMUL 0.5`` in the SASS and is
exact, so no ``__fdiv_rn`` is needed. ``blockwise_dynamics._sample(..., fused=True)`` with
:func:`fma32` is its exact CPU emulator. The test suite translates the marked device code to Python
and checks the emulator against it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

TORCH_VERSION_DERIVED = "2.12.1+cu132"
COMPILE_OPTIONS = ("--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true")
_THREADS = 256

# The block between the BEGIN/END markers is restricted C: one statement or block opener per logical
# line, no ternaries, no pointer dereference. The tests translate it to Python with exact float32
# arithmetic (tests/test_segmentation/test_cuda_grid_sample_emulator.py).
KERNEL_SOURCE = r"""
// BEGIN TRANSLITERATED
// grid_sampler_compute_source_index(coord, size, Zeros, align_corners=False), as compiled:
// FADD, FFMA(t, size, -1), FMUL 0.5; then safe_downgrade_to_int_range.
__device__ __forceinline__ float bfs_source_index(float coord, int size) {
    float t = __fadd_rn(coord, 1.0f);
    float u = __fmaf_rn(t, __int2float_rn(size), -1.0f);
    float s = __fmul_rn(u, 0.5f);
    if (s > 2147483648.0f || s < -2147483648.0f || !isfinite(s)) {
        s = -100.0f;
    }
    return s;
}

__device__ __forceinline__ int bfs_inside(int i, int n) {
    return i >= 0 && i < n;
}

// One corner of the trilinear sum: out_acc += v * w as FFMA, skipped outside the volume.
__device__ __forceinline__ float bfs_corner(const float* im, long long base, int cz, int cy, int cx,
                                            int D, int H, int W, int lz, int ly, int lx, int bh, int bw,
                                            float w, float acc) {
    if (bfs_inside(cz, D) && bfs_inside(cy, H) && bfs_inside(cx, W)) {
        long long o = base + ((long long)(cz - lz) * bh + (cy - ly)) * bw + (cx - lx);
        acc = __fmaf_rn(im[o], w, acc);
    }
    return acc;
}

// The block engine's certificate: 1 when an in-volume corner lies outside the staged box.
__device__ __forceinline__ int bfs_unstaged(int z0, int y0, int x0, int D, int H, int W,
                                            int lz, int ly, int lx, int bd, int bh, int bw) {
    int bad = 0;
    for (int dz = 0; dz < 2; ++dz) {
        for (int dy = 0; dy < 2; ++dy) {
            for (int dx = 0; dx < 2; ++dx) {
                if (bfs_inside(z0 + dz, D) && bfs_inside(y0 + dy, H) && bfs_inside(x0 + dx, W)) {
                    if (!(bfs_inside(z0 + dz - lz, bd) && bfs_inside(y0 + dy - ly, bh) && bfs_inside(x0 + dx - lx, bw))) {
                        bad = 1;
                    }
                }
            }
        }
    }
    return bad;
}

// grid_sampler_3d_kernel's trilinear branch for one point (gx, gy, gz) of C channels. im holds the
// staged box [lz, lz + bd) x [ly, ly + bh) x [lx, lx + bw) of a (D, H, W) volume, channel stride sc.
// Writes out[c * so]; returns 1 (out untouched) when an in-volume corner is not staged.
__device__ __forceinline__ int bfs_sample(const float* im, long long sc, int C, int D, int H, int W,
                                          int lz, int ly, int lx, int bd, int bh, int bw,
                                          float gx, float gy, float gz, float* out, long long so) {
    float ix = bfs_source_index(gx, W);
    float iy = bfs_source_index(gy, H);
    float iz = bfs_source_index(gz, D);
    int x0 = __float2int_rd(ix);
    int y0 = __float2int_rd(iy);
    int z0 = __float2int_rd(iz);
    if (bfs_unstaged(z0, y0, x0, D, H, W, lz, ly, lx, bd, bh, bw)) {
        return 1;
    }
    float wx1 = __fsub_rn(ix, __int2float_rn(x0));
    float wx0 = __fsub_rn(__int2float_rn(x0 + 1), ix);
    float wy1 = __fsub_rn(iy, __int2float_rn(y0));
    float wy0 = __fsub_rn(__int2float_rn(y0 + 1), iy);
    float wz1 = __fsub_rn(iz, __int2float_rn(z0));
    float wz0 = __fsub_rn(__int2float_rn(z0 + 1), iz);
    float w00 = __fmul_rn(wx0, wy0);
    float w10 = __fmul_rn(wx1, wy0);
    float w01 = __fmul_rn(wx0, wy1);
    float w11 = __fmul_rn(wx1, wy1);
    float tnw = __fmul_rn(w00, wz0);
    float tne = __fmul_rn(w10, wz0);
    float tsw = __fmul_rn(w01, wz0);
    float tse = __fmul_rn(w11, wz0);
    float bnw = __fmul_rn(w00, wz1);
    float bne = __fmul_rn(w10, wz1);
    float bsw = __fmul_rn(w01, wz1);
    float bse = __fmul_rn(w11, wz1);
    for (int c = 0; c < C; ++c) {
        long long base = c * sc;
        float acc = 0.0f;
        acc = bfs_corner(im, base, z0, y0, x0, D, H, W, lz, ly, lx, bh, bw, tnw, acc);
        acc = bfs_corner(im, base, z0, y0, x0 + 1, D, H, W, lz, ly, lx, bh, bw, tne, acc);
        acc = bfs_corner(im, base, z0, y0 + 1, x0, D, H, W, lz, ly, lx, bh, bw, tsw, acc);
        acc = bfs_corner(im, base, z0, y0 + 1, x0 + 1, D, H, W, lz, ly, lx, bh, bw, tse, acc);
        acc = bfs_corner(im, base, z0 + 1, y0, x0, D, H, W, lz, ly, lx, bh, bw, bnw, acc);
        acc = bfs_corner(im, base, z0 + 1, y0, x0 + 1, D, H, W, lz, ly, lx, bh, bw, bne, acc);
        acc = bfs_corner(im, base, z0 + 1, y0 + 1, x0, D, H, W, lz, ly, lx, bh, bw, bsw, acc);
        acc = bfs_corner(im, base, z0 + 1, y0 + 1, x0 + 1, D, H, W, lz, ly, lx, bh, bw, bse, acc);
        out[c * so] = acc;
    }
    return 0;
}

// steps_interp's Euler loop for one point p = (x, y, z) in [-1, 1], from step `start`:
// dPt = grid_sample(im, pt); pt[k] += dPt[k]; clamp_(pt[k], -1, 1) (NaN passes through).
// Returns niter, or the step that would read an unstaged voxel (p is the state before it).
__device__ __forceinline__ int bfs_follow_point(float* p, int start, int niter, const float* im, long long sc,
                                                int D, int H, int W, int lz, int ly, int lx, int bd, int bh, int bw) {
    float d[3];
    for (int s = start; s < niter; ++s) {
        if (bfs_sample(im, sc, 3, D, H, W, lz, ly, lx, bd, bh, bw, p[0], p[1], p[2], d, 1)) {
            return s;
        }
        for (int k = 0; k < 3; ++k) {
            float v = __fadd_rn(p[k], d[k]);
            if (!isnan(v)) {
                v = fminf(fmaxf(v, -1.0f), 1.0f);
            }
            p[k] = v;
        }
    }
    return niter;
}
// END TRANSLITERATED

// torch.nn.functional.grid_sample(im[None], grid[None, None, None], align_corners=False)[0, :, 0, 0]
// for im (C, D, H, W) and grid (n, 3) as (x, y, z); out is (C, n).
extern "C" __global__ void bfs_grid_sample_3d(const float* __restrict__ im, int C, int D, int H, int W,
                                              const float* __restrict__ grid, long long n,
                                              float* __restrict__ out) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    long long sc = (long long)D * H * W;
    bfs_sample(im, sc, C, D, H, W, 0, 0, 0, D, H, W, grid[3 * i], grid[3 * i + 1], grid[3 * i + 2], out + i, n);
}

// The block engine's follow step: P (n, 3) as (x, y, z), t (n,) the start step in and the stop step out.
extern "C" __global__ void bfs_follow_block(float* __restrict__ P, long long* __restrict__ t,
                                            const float* __restrict__ im, long long n, int niter,
                                            int D, int H, int W, int lz, int ly, int lx, int bd, int bh, int bw) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float p[3];
    p[0] = P[3 * i];
    p[1] = P[3 * i + 1];
    p[2] = P[3 * i + 2];
    long long sc = (long long)bd * bh * bw;
    t[i] = bfs_follow_point(p, (int)t[i], niter, im, sc, D, H, W, lz, ly, lx, bd, bh, bw);
    P[3 * i] = p[0];
    P[3 * i + 1] = p[1];
    P[3 * i + 2] = p[2];
}
"""

# The pixel-unit follow step of seg_tile_grid=anchored (blockwise_dynamics ``dynamics="pixel"``), one thread per
# point for all its steps. Every float operation is the numpy reference's (blockwise_dynamics._pixel_step), in its
# order, with an explicit-rounding intrinsic, and max / min are numpy's ``a >= b ? a : b`` / ``a <= b ? a : b``: the
# same values as numpy (a zero's sign aside, which no later operation can turn into a different value).
PIXEL_KERNEL_SOURCE = r"""
extern "C" __global__ void bfs_pixel_follow_block(float* __restrict__ P, long long* __restrict__ t,
                                                  const float* __restrict__ im, long long n, int niter,
                                                  int D, int H, int W, int lz, int ly, int lx,
                                                  int bd, int bh, int bw) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int vs[3] = {D, H, W};
    const int lo[3] = {lz, ly, lx};
    const int bs[3] = {bd, bh, bw};
    const long long sc = (long long)bd * bh * bw;
    float p0[3];
    float d[3];
    for (int k = 0; k < 3; ++k) {
        p0[k] = P[6 * i + k];
        d[k] = P[6 * i + 3 + k];
    }
    int step = (int)t[i];
    for (; step < niter; ++step) {
        float f[3];
        float w0[3];
        long long q[3];
        for (int k = 0; k < 3; ++k) {
            float fl = floorf(d[k]);
            f[k] = __fsub_rn(d[k], fl);
            q[k] = (long long)__fadd_rn(p0[k], fl);
            w0[k] = __fsub_rn(1.0f, f[k]);
        }
        float acc[3] = {0.0f, 0.0f, 0.0f};
        int bad = 0;
        for (int dz = 0; dz < 2; ++dz) {
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    const long long c[3] = {q[0] + dz, q[1] + dy, q[2] + dx};
                    int inb = 1;
                    int inv = 1;
                    for (int k = 0; k < 3; ++k) {
                        long long l = c[k] - lo[k];
                        inb = inb && l >= 0 && l < bs[k];
                        inv = inv && c[k] >= 0 && c[k] < vs[k];
                    }
                    if (inv && !inb) {
                        bad = 1;
                    }
                    float w = __fmul_rn(__fmul_rn(dz ? f[0] : w0[0], dy ? f[1] : w0[1]), dx ? f[2] : w0[2]);
                    long long o = inb ? ((c[0] - lz) * bh + (c[1] - ly)) * bw + (c[2] - lx) : 0;
                    for (int k = 0; k < 3; ++k) {
                        float v = inb ? __fmul_rn(im[k * sc + o], w) : 0.0f;
                        acc[k] = __fadd_rn(acc[k], v);
                    }
                }
            }
        }
        if (bad) {
            break;
        }
        for (int k = 0; k < 3; ++k) {
            float s = __fadd_rn(d[k], acc[k]);
            float a = -p0[k];
            float b = __fsub_rn((float)(vs[k] - 1), p0[k]);
            s = (s >= a) ? s : a;
            d[k] = (s <= b) ? s : b;
        }
    }
    t[i] = step;
    for (int k = 0; k < 3; ++k) {
        P[6 * i + 3 + k] = d[k];
    }
}
"""

# --------------------------------------------------------------------------------------------------
# CPU side: exact float32 fused multiply-add (the emulator's FFMA)
# --------------------------------------------------------------------------------------------------


def fma32(a: Any, b: Any, c: Any) -> np.ndarray:
    """Correctly rounded float32 ``a * b + c`` with one rounding (CUDA ``FFMA`` / ``__fmaf_rn``), elementwise.

    The product of two float32 values is exact in float64 (48 bits). The float64 sum ``s`` and its exact
    error ``e`` (TwoSum) give ``p + c`` exactly. Rounding ``s`` to odd and then to float32 is the
    correct float32 rounding, since 53 >= 24 + 2 bits. Rounding ``math.fma``'s float64 result to
    float32 instead would round twice, and would be wrong when that result lands on a float32 midpoint.
    """
    a64 = np.asarray(a, np.float32).astype(np.float64)
    b64 = np.asarray(b, np.float32).astype(np.float64)
    c64 = np.asarray(c, np.float32).astype(np.float64)
    p = a64 * b64
    s = p + c64
    pv = s - c64
    e = (p - pv) + (c64 - (s - pv))
    with np.errstate(invalid="ignore"):
        fix = np.isfinite(e) & (e != 0) & ((s.view(np.uint64) & np.uint64(1)) == 0)
    if np.any(fix):
        s = np.where(fix, np.nextafter(s, np.where(e > 0, np.inf, -np.inf)), s)
    with np.errstate(over="ignore"):
        return s.astype(np.float32)


# --------------------------------------------------------------------------------------------------
# GPU side: compile and launch (CuPy); GPU-only lines are excluded from coverage
# --------------------------------------------------------------------------------------------------

_module_cache: dict[int, Any] = {}


def _module(device_index: int) -> Any:  # pragma: no cover - needs a CUDA device
    """The compiled RawModule for one device (compiled on first use)."""
    import cupy as cp

    mod = _module_cache.get(device_index)
    if mod is None:
        with cp.cuda.Device(device_index):
            mod = cp.RawModule(code=KERNEL_SOURCE, options=COMPILE_OPTIONS)
            mod.get_function("bfs_grid_sample_3d")
            mod.get_function("bfs_follow_block")
        _module_cache[device_index] = mod
    return mod


_pixel_module_cache: dict[int, Any] = {}


def _pixel_module(device_index: int) -> Any:  # pragma: no cover - needs a CUDA device
    import cupy as cp

    mod = _pixel_module_cache.get(device_index)
    if mod is None:
        with cp.cuda.Device(device_index):
            mod = cp.RawModule(code=PIXEL_KERNEL_SOURCE, options=COMPILE_OPTIONS)
            mod.get_function("bfs_pixel_follow_block")
        _pixel_module_cache[device_index] = mod
    return mod


def pixel_follow_block(
    P: np.ndarray,
    t_start: np.ndarray,
    niter: int,
    im: np.ndarray,
    lo: tuple[int, int, int],
    box: tuple[int, int, int],
    vshape: tuple[int, int, int],
    device_index: int = 0,
) -> np.ndarray:  # pragma: no cover - needs a CUDA device
    """blockwise_dynamics._pixel_follow on the GPU: pixel-unit points ``P`` (n, 6) advanced in place over a staged
    box ``im`` (3, bz*by*bx; dP's z, y, x order). Returns the step each point stopped at."""
    import cupy as cp

    n = int(P.shape[0])
    if n == 0:
        return np.full(0, niter, np.int64)
    with cp.cuda.Device(device_index):
        P_d = cp.asarray(np.ascontiguousarray(P, dtype=np.float32))
        t_d = cp.asarray(np.ascontiguousarray(t_start, dtype=np.int64))
        im_d = cp.asarray(np.ascontiguousarray(im, dtype=np.float32))
        fn = _pixel_module(device_index).get_function("bfs_pixel_follow_block")
        args = (P_d, t_d, im_d, np.int64(n), np.int32(niter), *(np.int32(v) for v in (*vshape, *lo, *box)))
        fn(_blocks(n), (_THREADS,), args)
        P[...] = cp.asnumpy(P_d)
        t_esc = cp.asnumpy(t_d)
        del P_d, t_d, im_d
    return t_esc


def _blocks(n: int) -> tuple[int]:  # pragma: no cover - needs a CUDA device
    return ((n + _THREADS - 1) // _THREADS,)


def grid_sample_3d(im: Any, grid: Any, device_index: int = 0) -> Any:  # pragma: no cover - needs a CUDA device
    """``grid_sample(im[None], grid[None, None, None], align_corners=False)[0, :, 0, 0]`` on the GPU.

    ``im`` is (C, D, H, W) float32 and ``grid`` is (n, 3) float32 as (x, y, z), host or CuPy arrays.
    Returns a (C, n) CuPy array.
    """
    import cupy as cp

    with cp.cuda.Device(device_index):
        im_d = cp.ascontiguousarray(cp.asarray(im, dtype=cp.float32))
        g_d = cp.ascontiguousarray(cp.asarray(grid, dtype=cp.float32))
        if im_d.ndim != 4 or g_d.ndim != 2 or g_d.shape[1] != 3:
            raise ValueError(f"Expected im (C, D, H, W) and grid (n, 3); got {im_d.shape} and {g_d.shape}")
        C, D, H, W = (int(s) for s in im_d.shape)
        n = int(g_d.shape[0])
        out = cp.empty((C, n), dtype=cp.float32)
        if n:
            fn = _module(device_index).get_function("bfs_grid_sample_3d")
            fn(
                _blocks(n),
                (_THREADS,),
                (im_d, np.int32(C), np.int32(D), np.int32(H), np.int32(W), g_d, np.int64(n), out),
            )
        return out


def follow_block(
    P: np.ndarray,
    t_start: np.ndarray,
    niter: int,
    im: np.ndarray,
    lo: tuple[int, int, int],
    box: tuple[int, int, int],
    vshape: tuple[int, int, int],
    device_index: int = 0,
) -> np.ndarray:  # pragma: no cover - needs a CUDA device
    """Advance host points ``P`` (n, 3) in place from ``t_start`` to ``niter`` over a staged box on the GPU.

    ``im`` is the staged box (3, bz*by*bx) laid out as Cellpose's ``im`` (channel 0 x-flow). Returns the
    step each point stopped at: ``niter``, or the first step that would read an unstaged voxel.
    """
    import cupy as cp

    n = int(P.shape[0])
    if n == 0:
        return np.full(0, niter, np.int64)
    with cp.cuda.Device(device_index):
        P_d = cp.asarray(np.ascontiguousarray(P, dtype=np.float32))
        t_d = cp.asarray(np.ascontiguousarray(t_start, dtype=np.int64))
        im_d = cp.asarray(np.ascontiguousarray(im, dtype=np.float32))
        fn = _module(device_index).get_function("bfs_follow_block")
        args = (P_d, t_d, im_d, np.int64(n), np.int32(niter), *(np.int32(v) for v in (*vshape, *lo, *box)))
        fn(_blocks(n), (_THREADS,), args)
        P[...] = cp.asnumpy(P_d)
        t_esc = cp.asnumpy(t_d)
        del P_d, t_d, im_d
    return t_esc


def cuda_sampler_matches_torch(
    device_index: int = 0, n_points: int = 200_000, seed: int = 0
) -> bool:  # pragma: no cover - needs a CUDA device
    """Runtime certificate: this kernel vs ``torch.nn.functional.grid_sample`` on the device, bit for bit.

    Random, grid-aligned, edge and clamped points on a small volume with 2-voxel and odd axes.
    """
    import cupy as cp
    import torch

    rng = np.random.default_rng(seed)
    dev = torch.device("cuda", device_index)
    ok = True
    for vshape in ((7, 9, 11), (2, 5, 3), (5, 31, 17)):
        im = rng.standard_normal((3, *vshape)).astype(np.float32)
        P = rng.uniform(-1.05, 1.05, (n_points, 3)).astype(np.float32)
        P[: n_points // 4] = np.round(P[: n_points // 4] * 8) / 8
        P[n_points // 4 : n_points // 3] = np.nextafter(P[n_points // 4 : n_points // 3], np.float32(0))
        np.clip(P, -1.0, 1.0, out=P)
        ref = torch.nn.functional.grid_sample(
            torch.from_numpy(im)[None].to(dev), torch.from_numpy(P)[None, None, None].to(dev), align_corners=False
        )[0, :, 0, 0]
        mine = cp.asnumpy(grid_sample_3d(im, P, device_index))
        ok &= bool(np.array_equal(mine.view(np.uint32), ref.cpu().numpy().view(np.uint32)))
    return ok
