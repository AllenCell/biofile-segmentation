"""CPU evidence for the CUDA grid_sample kernel (bfs2.segmentation.cuda_grid_sample), no GPU needed.

The kernel's GPU proof (``test_cuda_grid_sample.py``, marked gpu) compares it with torch's CUDA
``grid_sample``. These tests establish the rest on the CPU:

- ``fma32`` is the correctly rounded float32 FMA (checked against exact rational arithmetic, including
  a case where rounding ``math.fma``'s double result to float32 rounds twice and is wrong);
- the emulator (``blockwise_dynamics._sample(fused=True)``) equals the kernel's own source text,
  translated statement by statement to Python with exact arithmetic;
- the emulator equals torch's CPU ``grid_sample`` wherever the CPU kernel performs the same roundings
  (every fused operation exact), and differs from it on ordinary inputs, as the CUDA kernel does;
- the block engine with CUDA arithmetic equals one whole-volume block, and the engine switch.
- NVRTC compiles the kernel to PTX in which every float operation has an explicit rounding mode.
"""

from __future__ import annotations

import ctypes
import functools
import glob
import math
import os
import re
import site
from fractions import Fraction

import numpy as np
import pytest

from bfs2.segmentation import blockwise_dynamics as bd
from bfs2.segmentation import cuda_grid_sample as cgs
from tests.test_segmentation.test_blockwise_dynamics import _case

# --------------------------------------------------------------------------------------------------
# Exact float32 arithmetic (independent of numpy's float32 ops): Fraction + correct rounding
# --------------------------------------------------------------------------------------------------


def _round_f32(x: Fraction) -> float:
    """Round an exact rational to the nearest float32, ties to even."""
    f = np.float32(float(x))
    best: tuple[tuple[Fraction, int], float] | None = None
    for c in (np.nextafter(f, np.float32(-np.inf)), f, np.nextafter(f, np.float32(np.inf))):
        if not np.isfinite(c):
            continue
        key = (abs(Fraction(float(c)) - x), int(np.array(c).view(np.uint32)) & 1)
        if best is None or key < best[0]:
            best = (key, float(c))
    assert best is not None
    return math.copysign(best[1], float(x)) if best[1] == 0 else best[1]


def _sign(v: float) -> float:
    return math.copysign(1.0, v)


def _add(a: float, b: float) -> float:
    r = Fraction(a) + Fraction(b)
    if r == 0:
        return -0.0 if _sign(a) < 0 and _sign(b) < 0 else 0.0
    return _round_f32(r)


def _sub(a: float, b: float) -> float:
    return _add(a, -b)


def _mul(a: float, b: float) -> float:
    r = Fraction(a) * Fraction(b)
    return math.copysign(0.0, _sign(a) * _sign(b)) if r == 0 else _round_f32(r)


def _fma(a: float, b: float, c: float) -> float:
    r = Fraction(a) * Fraction(b) + Fraction(c)
    if r == 0:
        if (a == 0 or b == 0) and c == 0:
            return -0.0 if _sign(a) * _sign(b) < 0 and _sign(c) < 0 else 0.0
        return 0.0
    return _round_f32(r)


# --------------------------------------------------------------------------------------------------
# Transliteration of the kernel's marked device code to Python
# --------------------------------------------------------------------------------------------------

_INTRINSICS = {
    "__fadd_rn": _add,
    "__fsub_rn": _sub,
    "__fmul_rn": _mul,
    "__fmaf_rn": _fma,
    "__int2float_rn": lambda i: _round_f32(Fraction(int(i))),
    "__float2int_rd": math.floor,
    "isfinite": math.isfinite,
    "isnan": math.isnan,
    "fminf": min,
    "fmaxf": max,
}


def _logical_lines(source: str):
    block = source.split("// BEGIN TRANSLITERATED", 1)[1].split("// END TRANSLITERATED", 1)[0]
    buf = ""
    for raw in block.splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        buf = f"{buf} {line}" if buf else line
        if buf.endswith(("{", "}", ";")):
            yield buf
            buf = ""
    assert not buf, f"unterminated statement: {buf!r}"


def _expr(e: str) -> str:
    e = re.sub(r"\((?:long long|int|float)\)", "", e)
    e = re.sub(r"\b(\d+\.\d*)f\b", r"\1", e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    if re.search(r"[{};?]|->|\+\+|--|\*\s*[A-Za-z_(]\w*\s*=", e):
        raise ValueError(f"untranslatable expression: {e!r}")
    return e


def transliterate(source: str) -> str:
    """The marked device functions as Python; raises on any statement outside the restricted grammar."""
    out, depth = [], 0
    for line in _logical_lines(source):
        pad = "    " * depth
        if m := re.fullmatch(r"__device__ __forceinline__ (?:float|int|void) (\w+)\((.*)\) \{", line):
            params = [p.strip().split()[-1].lstrip("*") for p in m.group(2).split(",")]
            out.append(f"{pad}def {m.group(1)}({', '.join(params)}):")
            depth += 1
        elif line == "}":
            depth -= 1
        elif m := re.fullmatch(r"if \((.*)\) \{", line):
            out.append(f"{pad}if {_expr(m.group(1))}:")
            depth += 1
        elif m := re.fullmatch(r"for \(int (\w+) = (.+); \1 < (.+); \+\+\1\) \{", line):
            out.append(f"{pad}for {m.group(1)} in range({_expr(m.group(2))}, {_expr(m.group(3))}):")
            depth += 1
        elif m := re.fullmatch(r"(?:float|int|long long) (\w+)\[(\d+)\];", line):
            out.append(f"{pad}{m.group(1)} = [0.0] * {m.group(2)}")
        elif m := re.fullmatch(r"(?:float|int|long long) (\w+) = (.+);", line):
            out.append(f"{pad}{m.group(1)} = {_expr(m.group(2))}")
        elif m := re.fullmatch(r"(\w+(?:\[[^=]+\])?) = (.+);", line):
            out.append(f"{pad}{_expr(m.group(1))} = {_expr(m.group(2))}")
        elif m := re.fullmatch(r"return (.+);", line):
            out.append(f"{pad}return {_expr(m.group(1))}")
        else:
            raise ValueError(f"statement outside the transliterated grammar: {line!r}")
    assert depth == 0
    return "\n".join(out)


@functools.cache
def _kernel_py() -> dict:
    ns = dict(_INTRINSICS)
    exec(compile(transliterate(cgs.KERNEL_SOURCE), "<kernel>", "exec"), ns)
    return ns


# --------------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------------


def _points(rng, n):
    """Random, grid-aligned (k/8), voxel-centre and -edge, nextafter-perturbed and clamped (+-1) points."""
    P = rng.uniform(-1.1, 1.1, (n, 3)).astype(np.float32)
    q = n // 6
    P[:q] = np.round(P[:q] * 8) / 8
    toward = np.where(rng.random((q, 3)) < 0.5, np.float32(-np.inf), np.float32(np.inf)).astype(np.float32)
    P[q : 2 * q] = np.nextafter(P[q : 2 * q], toward)
    return np.clip(P, -1, 1).astype(np.float32)


def _voxel_points(rng, n, vshape):
    """Points at voxel centres and edges of each axis: (2i+1)/n - 1 and 2i/n - 1, in float32."""
    out = np.empty((n, 3), np.float32)
    for k, size in enumerate((vshape[2], vshape[1], vshape[0])):
        i = rng.integers(0, size + 1, n)
        edge = rng.random(n) < 0.5
        num = np.where(edge, 2 * i, 2 * np.minimum(i, size - 1) + 1).astype(np.float32)
        out[:, k] = num / np.float32(size) - np.float32(1)
    return np.clip(out, -1, 1)


def _field(rng, vshape, scale=1.0):
    im = (rng.standard_normal((3, *vshape)) * scale).astype(np.float32)
    im.reshape(-1)[rng.random(im.size) < 0.05] = 0.0
    return im


# --------------------------------------------------------------------------------------------------
# fma32
# --------------------------------------------------------------------------------------------------


@pytest.mark.unit
def test_fma32_equals_exact_rational_fma_and_avoids_double_rounding():
    """fma32 is IEEE fusedMultiplyAdd in float32; float32(math.fma(...)) rounds twice and is not."""
    rng = np.random.default_rng(0)
    n = 20000
    a = (rng.standard_normal(n) * 2.0 ** rng.integers(-30, 30, n)).astype(np.float32)
    b = (rng.standard_normal(n) * 2.0 ** rng.integers(-30, 30, n)).astype(np.float32)
    c = (rng.standard_normal(n) * 2.0 ** rng.integers(-60, 60, n)).astype(np.float32)
    c[:500] = -(a[:500].astype(np.float64) * b[:500]).astype(np.float32)  # near-cancellation
    a[500:600], c[500:600] = 0.0, -0.0  # signed zeros
    b[600:700] = np.float32(1e-41)  # subnormal products
    # 1 + 2^-11 + 2^-24 is a float32 midpoint; + 2^-80 must round up, but float64 rounds it back onto
    # the midpoint and ties-to-even then rounds down.
    a[700], b[700], c[700] = np.float32(1 + 2**-12), np.float32(1 + 2**-12), np.float32(2.0**-80)
    got = cgs.fma32(a, b, c)
    want = np.array([_fma(float(x), float(y), float(z)) for x, y, z in zip(a, b, c, strict=True)], np.float32)
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))
    double_rounded = np.float32(math.fma(float(a[700]), float(b[700]), float(c[700])))
    assert double_rounded != got[700] and got[700] == np.float32(1 + 2**-11 + 2**-23)


# --------------------------------------------------------------------------------------------------
# Emulator == the kernel's source text
# --------------------------------------------------------------------------------------------------


@pytest.mark.unit
def test_transliteration_covers_every_marked_statement():
    """Every device function is translated; an unknown statement form is refused, never dropped."""
    py = transliterate(cgs.KERNEL_SOURCE)
    for name in ("bfs_source_index", "bfs_inside", "bfs_corner", "bfs_unstaged", "bfs_sample", "bfs_follow_point"):
        assert f"def {name}(" in py
    assert py.count("__fmaf_rn(") == 2 and "__fdiv_rn" not in cgs.KERNEL_SOURCE
    with pytest.raises(ValueError, match="grammar"):
        transliterate("// BEGIN TRANSLITERATED\nx += 1;\n// END TRANSLITERATED")
    with pytest.raises(ValueError, match="untranslatable"):
        transliterate("// BEGIN TRANSLITERATED\nint a = b ? c : d;\n// END TRANSLITERATED")


@pytest.mark.unit
@pytest.mark.parametrize(
    "vshape,lo,box",
    [
        ((7, 9, 11), (0, 0, 0), (7, 9, 11)),
        ((2, 5, 3), (0, 0, 0), (2, 5, 3)),
        ((12, 10, 14), (3, 2, 5), (6, 5, 7)),  # staged sub-box: in-volume corners outside it are "unstaged"
    ],
)
def test_emulator_equals_transliterated_kernel_sample(vshape, lo, box):
    rng = np.random.default_rng(sum(vshape))
    im = _field(rng, vshape, 3.0)
    P = np.concatenate([_points(rng, 1500), _voxel_points(rng, 500, vshape)])
    sl = tuple(slice(a, a + b) for a, b in zip(lo, box, strict=True))
    staged = np.ascontiguousarray(im[(slice(None), *sl)]).reshape(3, -1)
    out, bad = bd._sample(P, bd._Staged(staged, lo, box), vshape, fused=True)
    k = _kernel_py()
    flat = staged.reshape(-1).tolist()
    sc = box[0] * box[1] * box[2]
    D, H, W = vshape
    for i in range(P.shape[0]):
        o = [0.0, 0.0, 0.0]
        x, y, z = (float(v) for v in P[i])
        b = k["bfs_sample"](flat, sc, 3, D, H, W, *lo, *box, x, y, z, o, 1)
        assert bool(b) == bool(bad[i]), i
        if not b:
            assert np.array_equal(np.array(o, np.float32).view(np.uint32), out[:, i].view(np.uint32)), i
    if lo != (0, 0, 0):
        assert bad.any() and not bad.all()


@pytest.mark.unit
def test_emulated_follow_equals_transliterated_follow_point():
    """steps_interp's loop with escapes: bfs_follow_point vs the block engine's _follow(fused=True)."""
    dP, cp = _case("cells")
    vshape = cp.shape
    ext = bd._axis_extents(vshape)
    lo = (4, 4, 6)
    st = bd._stage(dP[:, 4:16, 4:22, 6:26], cp[4:16, 4:22, 6:26], lo, 0.0, ext)
    box = st.shape
    z, y, x = np.nonzero(cp[6:14, 8:18, 9:23] > 0)
    P = bd._normalize_points(z + 6, y + 8, x + 9, ext, reciprocal=True)
    pick = np.random.default_rng(0).choice(P.shape[0], 80, replace=False)
    P = P[pick]
    start = np.random.default_rng(1).integers(0, 5, P.shape[0])
    mine = P.copy()
    t_esc = bd._follow(mine, start, 30, st, vshape, fused=True)
    k = _kernel_py()
    flat = st.im.reshape(-1).tolist()
    for i in range(P.shape[0]):
        p = [float(v) for v in P[i]]
        s = k["bfs_follow_point"](p, int(start[i]), 30, flat, box[0] * box[1] * box[2], *vshape, *lo, *box)
        assert s == t_esc[i], i
        assert np.array_equal(np.array(p, np.float32).view(np.uint32), mine[i].view(np.uint32)), i
    assert (t_esc < 30).any() and (t_esc == 30).any()


# --------------------------------------------------------------------------------------------------
# Emulator vs torch's CPU kernel
# --------------------------------------------------------------------------------------------------


@pytest.fixture
def torch_cpu():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    return torch


def _torch_grid_sample(torch, im, P):
    return torch.nn.functional.grid_sample(
        torch.from_numpy(im)[None], torch.from_numpy(P)[None, None, None], align_corners=False
    )[0, :, 0, 0].numpy()


@pytest.mark.unit
@pytest.mark.parametrize("vshape", [(7, 9, 11), (2, 5, 3), (16, 3, 2), (5, 31, 17)])
def test_fused_emulator_equals_torch_cpu_where_every_fused_rounding_is_exact(torch_cpu, vshape):
    """Dyadic inputs make every product and sum exact, so FMA and separate rounding agree: CPU == CUDA."""
    rng = np.random.default_rng(len(vshape) + vshape[0])
    im = rng.integers(-3, 4, (3, *vshape)).astype(np.float32)
    P = (rng.integers(-32, 33, (20000, 3)) / 32).astype(np.float32)
    fused, _ = bd._sample(P, bd._Staged(im.reshape(3, -1), (0, 0, 0), vshape), vshape, fused=True)
    ref = _torch_grid_sample(torch_cpu, im, P)
    assert np.array_equal(fused.view(np.uint32), ref.view(np.uint32))


@pytest.mark.unit
@pytest.mark.parametrize("seed", range(3))
def test_cpu_and_cuda_arithmetic_differ_on_ordinary_inputs(torch_cpu, seed):
    """Where the FMAs round differently, the emulator leaves torch CPU by a few ulps; unfused stays equal."""
    rng = np.random.default_rng(seed)
    vshape = (9, 13, 11)
    im = _field(rng, vshape, [0.1, 1.0, 30.0][seed])
    P = _points(rng, 50000)
    st = bd._Staged(im.reshape(3, -1), (0, 0, 0), vshape)
    fused, _ = bd._sample(P, st, vshape, fused=True)
    unfused, _ = bd._sample(P, st, vshape, fused=False)
    ref = _torch_grid_sample(torch_cpu, im, P)
    assert np.array_equal(unfused.view(np.uint32), ref.view(np.uint32))
    differ = fused.view(np.uint32) != ref.view(np.uint32)
    assert 0.2 < differ.mean() < 0.8  # measured 0.48 of the values (0.80 of the points) at 200k points
    ulp = np.spacing(np.abs(im).max().astype(np.float32))
    assert np.abs(fused.astype(np.float64) - ref).max() <= 32 * ulp  # measured <= 10


@pytest.mark.unit
def test_cuda_normalisation_multiplies_by_the_double_reciprocal():
    """steps_interp's pt /= shape[k]: x * float32(1/ext) on CUDA, which is not x / ext for every x."""
    x = np.arange(0, 2000)
    ext = bd._axis_extents((2000, 2000, 2000))
    cpu = bd._normalize_points(x, x, x, ext)
    cuda = bd._normalize_points(x, x, x, ext, reciprocal=True)
    recip = (x.astype(np.float32) * np.float32(1.0 / 1999.0)) * np.float32(2) - np.float32(1)
    assert np.array_equal(cuda[:, 0].view(np.uint32), recip.view(np.uint32))
    assert (cpu[:, 0] != cuda[:, 0]).any()


# --------------------------------------------------------------------------------------------------
# Block engine with CUDA arithmetic, and the engine switch
# --------------------------------------------------------------------------------------------------


def _finals_raster(src, niter, block, halo, doublings, cuda_arith, stats=None, follow=None):
    """Final normalised positions of every foreground point in global raster order (CUDA or CPU arithmetic)."""
    st = {"points": 0} if stats is None else stats
    cores = bd._grid(src.shape, block)
    blocks = bd._follow_blocks(
        src, cores, niter, 0.0, bd._triple(halo), doublings, st, follow=follow, cuda_arith=cuda_arith
    )
    parts = dict(blocks)
    flat, finals = [], []
    for ci, P in parts.items():
        _, cpb = src.read(*bd._slices(*cores[ci]))
        z, y, x = bd._core_points(cpb, cores[ci], cores[ci][0], 0.0)
        flat.append((z * src.shape[1] + y) * src.shape[2] + x)
        finals.append(P)
    return np.concatenate(finals)[np.argsort(np.concatenate(flat))]


@pytest.mark.unit
@pytest.mark.parametrize("name", ["cells", "aniso", "smooth_random", "thin"])
@pytest.mark.parametrize("block,halo,doublings", [((8, 8, 8), 2, 1), ((5, 7, 6), 1, 0)])
def test_cuda_arith_block_follow_equals_one_whole_volume_block(name, block, halo, doublings):
    """Escapes, halo doubling and the point-wise fallback stay exact under the CUDA arithmetic."""
    dP, cp = _case(name)
    src = bd.ArrayFlowSource(dP, cp)
    st = {"points": 0}
    mine = _finals_raster(src, 60, block, halo, doublings, True, st)
    whole = _finals_raster(src, 60, src.shape, 0, 0, True)
    assert np.array_equal(mine.view(np.uint32), whole.view(np.uint32))
    assert sum(st["escaped_per_level"]) > 0
    if name in ("cells", "smooth_random"):  # the CPU arithmetic follows different trajectories
        cpu = _finals_raster(src, 60, src.shape, 0, 0, False)
        assert not np.array_equal(cpu.view(np.uint32), mine.view(np.uint32))


@pytest.mark.unit
def test_block_cuda_engine_path_with_the_emulated_kernel(monkeypatch):
    """compute_masks_blockwise(engine="block_cuda") end to end, the CuPy kernel replaced by its emulator."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("cellpose.dynamics")
    calls = []

    def emulated(index):
        calls.append(index)
        return functools.partial(bd._follow, fused=True)

    monkeypatch.setattr(bd, "_cuda_follow", emulated)
    monkeypatch.setattr(bd, "_select_engine", lambda engine, device: "block_cuda")
    monkeypatch.setattr(bd, "rank_seeds_like_cellpose", lambda npts, device=None: np.argsort(npts, kind="stable"))
    dP, cp = _case("cells")
    kw = {"niter": 100, "cellprob_threshold": 0.0, "min_size": 15, "max_size_fraction": 0.4}
    st = {}
    mine = bd.compute_masks_blockwise((dP, cp), device=torch.device("cuda", 1), block=8, halo=2, stats=st, **kw)
    whole = bd._blockwise_M0(
        bd.ArrayFlowSource(dP, cp),
        niter=100,
        cellprob_threshold=0.0,
        block=cp.shape,
        halo=(0, 0, 0),
        max_halo_doublings=0,
        rank=lambda npts: np.argsort(npts, kind="stable"),
        stats={"points": 0},
        cuda_arith=True,
    )
    ref = bd._fill_holes(bd._get_masks_tail(whole, cp.shape, 0.4), 15)
    assert calls == [1] and st["engine"] == "block_cuda" and sum(st["escaped_per_level"]) > 0
    assert np.array_equal(mine, ref) and mine.max() > 0


@pytest.mark.unit
def test_select_engine(monkeypatch, caplog):
    torch = pytest.importorskip("torch")
    cpu, cuda = torch.device("cpu"), torch.device("cuda", 0)
    checks = {"cuda": True}
    monkeypatch.setattr(bd, "_check_cuda_sampler", lambda index: checks["cuda"])
    monkeypatch.setattr(bd, "_check_sampler", lambda: True)
    monkeypatch.delenv(bd.MEMFIX_ENV, raising=False)
    assert bd._select_engine("auto", cpu) == "block"
    assert bd._select_engine("auto", cuda) == "global_torch"  # off by default
    monkeypatch.setenv(bd.MEMFIX_ENV, "block, Block_CUDA")
    assert bd.cuda_sampler_requested()
    assert bd._select_engine("auto", cuda) == "block_cuda"
    assert bd._select_engine("block_cuda", cuda) == "block_cuda"
    assert bd._select_engine("global_torch", cuda) == "global_torch"
    checks["cuda"] = False
    with caplog.at_level("WARNING"):
        assert bd._select_engine("auto", cuda) == "global_torch"
    assert "does not match" in caplog.text
    with pytest.raises(bd.CellposeInternalsChanged):
        bd._select_engine("block_cuda", cuda)
    with pytest.raises(ValueError, match="needs a CUDA device"):
        bd._select_engine("block_cuda", cpu)
    with pytest.raises(ValueError, match="engine must be one of"):
        bd._select_engine("blocks", cpu)
    monkeypatch.setattr(bd, "_check_sampler", lambda: False)
    assert bd._select_engine("auto", cpu) == "global_torch"
    with pytest.raises(bd.CellposeInternalsChanged):
        bd._select_engine("block", cpu)


@pytest.mark.unit
def test_check_cuda_sampler_is_cached_and_false_without_cupy(monkeypatch, caplog):
    def no_cupy(index):
        raise ImportError("No module named 'cupy'")

    monkeypatch.setattr(bd, "_cuda_sampler_verified", {})
    monkeypatch.setattr(cgs, "cuda_sampler_matches_torch", no_cupy)
    with caplog.at_level("WARNING"):
        assert bd._check_cuda_sampler(3) is False
    assert "unavailable" in caplog.text
    monkeypatch.setattr(cgs, "cuda_sampler_matches_torch", lambda index: True)
    assert bd._check_cuda_sampler(3) is False  # cached per device
    assert bd._check_cuda_sampler(0) is True
    assert bd._cuda_sampler_verified == {3: False, 0: True}


# --------------------------------------------------------------------------------------------------
# NVRTC: the kernel compiles (no GPU needed) and keeps every rounding explicit
# --------------------------------------------------------------------------------------------------


def _nvrtc():
    for d in site.getsitepackages():
        for pat in (
            "nvidia/cu13/lib/libnvrtc.so.*",
            "nvidia/cuda_nvrtc/lib/libnvrtc.so.*",
            "nvidia/*/bin/nvrtc64_*.dll",
        ):
            for f in sorted(glob.glob(os.path.join(d, pat))):
                if "builtins" in f:
                    continue
                try:
                    return ctypes.CDLL(f)
                except OSError:
                    continue
    pytest.skip("NVRTC is not installed")


def _compile_ptx(source: str, arch: str) -> str:
    lib = _nvrtc()
    prog = ctypes.c_void_p()
    assert lib.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), b"bfs_grid_sample.cu", 0, None, None) == 0
    opts = [f"--gpu-architecture={arch}".encode(), *(o.encode() for o in cgs.COMPILE_OPTIONS)]
    res = lib.nvrtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts))
    size = ctypes.c_size_t()
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
    log = ctypes.create_string_buffer(size.value)
    lib.nvrtcGetProgramLog(prog, log)
    assert res == 0, log.value.decode()
    lib.nvrtcGetPTXSize(prog, ctypes.byref(size))
    ptx = ctypes.create_string_buffer(size.value)
    lib.nvrtcGetPTX(prog, ptx)
    lib.nvrtcDestroyProgram(ctypes.byref(prog))
    return ptx.value.decode()


@pytest.mark.unit
@pytest.mark.parametrize("arch", ["compute_75", "compute_120"])
def test_kernel_compiles_with_explicit_rounding_only(arch):
    """No contractible f32 arithmetic in the PTX: ptxas cannot fuse or split anything."""
    ptx = _compile_ptx(cgs.KERNEL_SOURCE, arch)
    for entry in ("bfs_grid_sample_3d", "bfs_follow_block"):
        assert f".entry {entry}(" in ptx
    ops = re.findall(r"\b((?:add|sub|mul|fma|mad|div)(?:\.[a-z0-9]+)*\.f32)\b", ptx)
    assert all(".rn." in op for op in ops), sorted(set(ops))
    assert not any(".ftz" in op or op.startswith(("mad", "div")) for op in ops)
    assert "fma.rn.f32" in ops
