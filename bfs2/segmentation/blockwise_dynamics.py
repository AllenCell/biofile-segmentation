"""Bounded-memory reproduction of Cellpose 4.2's 3D mask stage (flow following + mask building).

``cellpose.dynamics.resize_and_compute_masks(dP, cellprob, do_3D=True)`` holds several volume-sized
buffers at once: the scaled flow field ``dP * mask / 5`` (12 B per voxel, on the host and on the
device), the foreground index (24 B per foreground voxel), the dense point histogram over the padded
volume with its max-pool clones, and the dense label buffer ``M1``. This module computes the SAME
masks, voxel for voxel and label for label, with dense working memory bounded by a block.

How each stage stays exact:

1. **Flow following** (``steps_interp``). The volume is split into cores. The flows of core + halo are
   staged, and the core's foreground points are followed with a sampler that repeats ATen's CPU
   ``grid_sampler_3d`` arithmetic (``align_corners=False``, zero padding, float32, same corner order
   and accumulation order), in Cellpose's global normalised coordinates. A point whose 2x2x2 corner
   set ever includes an in-volume voxel that is not staged stops *before* that step (its state up to
   then is exact) and is resumed in a block with twice the halo. A point that leaves that box too is
   re-binned: followed, with every other such point of its core, over the box of the block it now lies
   in, round after round until it has made all its steps. The confinement flag is the certificate: a
   point that was never flagged read only staged values, and staged values equal the global ones.
2. **Histogram, seeds and expansion** (``get_masks_torch``). All three are local: a seed test looks
   ``SEED_TEST_RADIUS`` = 2 bins around a bin (``max_pool_nd(kernel_size=5)``), a seed reaches
   ``SEED_REACH`` = 5 bins (the 11^3 box), and its expansion reads ``EXPAND_RADIUS`` = 5 bins of the
   histogram. A block's labels therefore need the histogram over core +/- ``HIST_HALO`` = 10 bins.
3. **Seed ranking.** Cellpose ranks seeds with ``npts.argsort()`` on the int32 counts of every seed
   in raster order. The global seed list is O(objects), so it is rebuilt in raster order and the same
   call is made on the same device: ties break exactly as they do in Cellpose, whatever the sort
   algorithm is.
4. **Tail.** Big-mask removal, renumbering and ``fill_holes_and_remove_small_masks`` are Cellpose's
   own code on the assembled mask.

Engines: ``"block"`` is the bounded numpy engine above and reproduces Cellpose on a CPU device.
``"block_cuda"`` is the same engine with the follow step on the GPU. It uses the CuPy kernel of
:mod:`bfs2.segmentation.cuda_grid_sample`, which repeats the CUDA ``grid_sample`` kernel's fused
arithmetic and ``steps_interp``'s CUDA normalisation. It reproduces Cellpose on that CUDA device with
one staged box on the GPU. ``"global_torch"`` is the exact fallback F3a: Cellpose's own
``grid_sample`` over a device copy of the whole flow field, the points followed in chunks, masks built
block-wise. It is exact by construction on any device. On a GPU, ``"auto"`` picks it unless
the ``block_cuda`` token is in force (``seg_memfix`` / ``BFS_SEG_MEMFIX``; off by default). It
passed segscale micro-test T-S1 on the GPU (33/33 bitwise against torch's CUDA grid_sample).
block_cuda checks itself against torch once per device before its first use.

Pixel-unit dynamics (``dynamics="pixel"``, used when ``seg_tile_grid`` is ``anchored``): Cellpose's
``steps_interp`` divides positions and flows by ``L - 1`` and samples with ``align_corners=False``, so a
point at voxel ``i`` is sampled at ``i * L / (L - 1) - 0.5`` and every float operation depends on the
point's absolute position and on the volume's extent: identical flows at another place, or in a bigger
volume, follow to different voxels (copy_exact: 72/382 nuclei exact after a 1-voxel shift). The pixel mode
keeps each point as its integer start voxel plus a float32 displacement, samples the scaled flows
``dP * mask / 5`` trilinearly at that voxel plus displacement in voxel units (zero outside the volume),
clamps the position to the volume, and ends at ``start + floor(displacement)``. Its arithmetic depends only
on the displacement and the flow values around the point, so translated flows give the translated
destinations away from the volume's faces. Seeds are ranked with a stable sort (ties in raster order,
which a translation keeps). It runs on the same block engine (staged boxes, escape certificate,
re-binning), with numpy on a CPU and a CUDA kernel on a GPU; every operation is one IEEE float32 rounding, so the
two give the same destinations, and so does any block layout. It does not reproduce Cellpose.

Everything here mirrors private Cellpose 4.2.1.1 internals. ``cellpose_internals_changed()`` hashes
their source; a mismatch refuses this path (``compute_masks_blockwise`` raises, the pipeline switch
``enabled()`` logs a WARNING and keeps Cellpose's own code).
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import itertools
import logging
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from bfs2.segmentation import cuda_grid_sample, memfix

logger = logging.getLogger(__name__)

CELLPOSE_VERSION = "4.2.1.1"
MEMFIX_ENV = memfix.ENV
MEMFIX_TOKEN = "block"
CUDA_SAMPLER_TOKEN = "block_cuda"  # also in seg_memfix: on a CUDA device, "auto" picks the block_cuda engine
ENGINES = ("auto", "block", "block_cuda", "global_torch")
#: ``cellpose``: steps_interp's arithmetic (the default); ``pixel``: translation-equivariant pixel-unit following.
DYNAMICS = ("cellpose", "pixel")

# get_masks_torch: seeds are bins equal to their 5-wide max (radius 2) holding > 10 points; a seed
# reaches 5 bins (arange(-5, 6)); five 3-wide max-pools grow it inside that box (radius 5) over bins
# holding > 2 points.
SEED_TEST_RADIUS = 2
SEED_REACH = 5
EXPAND_RADIUS = 5
HIST_HALO = SEED_REACH + max(SEED_TEST_RADIUS, EXPAND_RADIUS)
_SEED_MIN_COUNT = 10
_EXPAND_MIN_COUNT = 2
_EXPAND_ITERS = 5

DEFAULT_BLOCK = (128, 128, 128)
DEFAULT_HALO = 32
_STEP_CHUNK = 1 << 18  # points per vectorised Euler step (bounds the per-step temporaries)
_TORCH_CHUNK = 1 << 22  # points per grid_sample call in the global_torch engine
_SLAB = 16  # z-planes per host->device copy in the global_torch engine

# sha256 of each mirrored Cellpose function's source (def line to last body line), cellpose 4.2.1.1.
MIRRORED_SOURCES: dict[str, str] = {
    "dynamics.steps_interp": "d1491eb7ec145b3e198e440e3cbf5a4f764dee841750df5376ecb4991c110a50",
    "dynamics.follow_flows": "d938243d60eb7af844298ec53b8e0c3f675e38b9dd9fe4750028c9a227c89f90",
    "dynamics.max_pool1d": "29c0a1443dc4f575c3ace4c4acb7cc7ed494496070b633a422a28c06cc555d2b",
    "dynamics.max_pool_nd": "777711f6293cbd060e2b7605cc773445caedf9802cc055e887ac27fea285b941",
    "dynamics.get_masks_torch": "e91f7b550b1bbaf268aebcc216ee5c3d8a24e8f5a6275a7bc5e2acace4ffb3c1",
    "dynamics.compute_masks": "dcd0c794c9efd08e685be644f8081949df3ff3bf65a27f217bb24803713c9c89",
    "dynamics.resize_and_compute_masks": "3a7c4c78fa1e9d5254c9819a83a634ab7a152b46d976e33ab8958e5aaa328624",
    "models.CellposeModel.eval": "7575b467a6db564369a762560736058314a9bf8e7eb78eb08fa4942e1cd0039d",
    "models.CellposeModel._compute_masks": "5451388e7bbfb8a3af75f319e6d47aed82fb8f58049e098322e29691909bfa4a",
}

_F1 = np.float32(1.0)
_F2 = np.float32(2.0)
_FHALF = np.float32(0.5)
# ATen's corner order: tnw tne tsw tse bnw bne bsw bse, as (dz, dy, dx).
_CORNERS = tuple(itertools.product((0, 1), repeat=3))

Bounds = tuple[tuple[int, int, int], tuple[int, int, int]]
RankFn = Callable[[np.ndarray], np.ndarray]


class CellposeInternalsChanged(RuntimeError):
    """The installed Cellpose/torch no longer matches what this module reproduces."""


class FlowSource(Protocol):
    """Block reads of the network output: ``read`` returns (dP (3, z, y, x), cellprob (z, y, x))."""

    shape: tuple[int, int, int]

    def read(self, zs: slice, ys: slice, xs: slice) -> tuple[np.ndarray, np.ndarray]: ...


class ArrayFlowSource:
    """In-memory flows; blocks are views."""

    def __init__(self, dP: np.ndarray, cellprob: np.ndarray) -> None:
        if dP.ndim != 4 or dP.shape[0] != 3 or dP.shape[1:] != cellprob.shape:
            raise ValueError(
                f"Expected dP (3, Z, Y, X) and cellprob (Z, Y, X); got dP {dP.shape}, cellprob "
                f"{cellprob.shape}. Only the 3D (do_3D=True) mask stage is reproduced here."
            )
        self.dP = dP
        self.cellprob = cellprob
        self.shape = (int(cellprob.shape[0]), int(cellprob.shape[1]), int(cellprob.shape[2]))

    def read(self, zs: slice, ys: slice, xs: slice) -> tuple[np.ndarray, np.ndarray]:
        return self.dP[:, zs, ys, xs], self.cellprob[zs, ys, xs]


#: The threshold to pass with a :class:`ForegroundFlowSource`: ``True > 0`` and ``False > 0`` are the foreground.
FOREGROUND_THRESHOLD = 0.0


class ForegroundFlowSource(ArrayFlowSource):
    """Flows whose ``cellprob > threshold`` test has already been taken: ``read`` returns the boolean
    foreground in place of ``cellprob``.

    Every use of ``cellprob`` here is that test, so with ``cellprob_threshold=FOREGROUND_THRESHOLD``
    the engine sees exactly the foreground of the original threshold, without keeping ``cellprob``
    (and with it the network output it views) alive through the dynamics.
    """

    def __init__(self, dP: np.ndarray, foreground: np.ndarray) -> None:
        if foreground.dtype != np.bool_:
            raise TypeError(f"foreground must be a boolean array, got {foreground.dtype}")
        super().__init__(dP, foreground)


def as_flow_source(flows: Any) -> FlowSource:
    """``(dP, cellprob)`` arrays or any object with ``shape`` and ``read(zs, ys, xs)``."""
    if isinstance(flows, (tuple, list)) and len(flows) == 2:
        return ArrayFlowSource(np.asarray(flows[0]), np.asarray(flows[1]))
    if hasattr(flows, "read") and hasattr(flows, "shape"):
        if len(flows.shape) != 3:
            raise ValueError(f"Flow source shape must be (Z, Y, X), got {flows.shape}")
        return flows
    raise TypeError(f"Expected (dP, cellprob) or a flow source with .shape/.read(); got {type(flows).__name__}")


# --------------------------------------------------------------------------------------------------
# Guard: the Cellpose internals this module mirrors
# --------------------------------------------------------------------------------------------------


def _cellpose_dir() -> Path | None:
    spec = importlib.util.find_spec("cellpose")
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations)))


def cellpose_source_hashes() -> dict[str, str]:
    """sha256 of each mirrored function's source text, read from the installed files (no import)."""
    import ast

    root = _cellpose_dir()
    out: dict[str, str] = {}
    if root is None:
        return out
    texts: dict[str, list[str]] = {}
    trees: dict[str, ast.Module] = {}
    for name in MIRRORED_SOURCES:
        module, *path = name.split(".")
        if module not in texts:
            text = (root / f"{module}.py").read_text(encoding="utf-8")
            texts[module] = text.splitlines()
            trees[module] = ast.parse(text)
        node: ast.AST | None = trees[module]
        for part in path:
            body = getattr(node, "body", [])
            node = next(
                (n for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part),
                None,
            )
        if isinstance(node, ast.FunctionDef) and node.end_lineno is not None:
            src = "\n".join(texts[module][node.lineno - 1 : node.end_lineno])
            out[name] = hashlib.sha256(src.encode("utf-8")).hexdigest()
    return out


def cellpose_internals_changed() -> list[str]:
    """What differs from the Cellpose this module reproduces; empty when it matches."""
    try:
        installed = _dist_version("cellpose")
    except PackageNotFoundError:
        return ["cellpose is not installed"]
    problems = [] if installed == CELLPOSE_VERSION else [f"cellpose {installed} (expected {CELLPOSE_VERSION})"]
    try:
        hashes = cellpose_source_hashes()
    except (OSError, UnicodeDecodeError, SyntaxError) as exc:  # no .py sources (a frozen build), or unreadable ones
        return [*problems, f"Cellpose source unreadable ({type(exc).__name__}: {exc})"]
    problems += [f"{name} changed" for name, digest in MIRRORED_SOURCES.items() if hashes.get(name) != digest]
    return problems


def requested() -> bool:
    """The ``block`` token of ``seg_memfix`` / ``BFS_SEG_MEMFIX`` is in force."""
    return memfix.enabled(MEMFIX_TOKEN)


def cuda_sampler_requested() -> bool:
    """The ``block_cuda`` token is in force: follow flows block-wise on the GPU with the CuPy sampler."""
    return memfix.enabled(CUDA_SAMPLER_TOKEN)


def enabled() -> bool:
    """The pipeline switch: requested, and the installed Cellpose is the one reproduced here."""
    if not requested():
        return False
    problems = cellpose_internals_changed()
    if problems:
        logger.warning(
            "seg_memfix %s asks for block-wise Cellpose dynamics, but the installed Cellpose differs from "
            "the one it reproduces (%s); using Cellpose's own mask computation instead.",
            ",".join(sorted(memfix.tokens())),
            "; ".join(problems),
        )
        return False
    return True


# --------------------------------------------------------------------------------------------------
# Flow following: ATen grid_sampler_3d arithmetic on staged blocks. ``fused=False`` is the CPU
# kernel (every operation rounded); ``fused=True`` is the CUDA kernel's (two FMA sites, see
# cuda_grid_sample) and is the exact CPU emulator of the CuPy kernel.
# --------------------------------------------------------------------------------------------------


@dataclass
class _Staged:
    """Scaled flows of one box, laid out like Cellpose's ``im``: channel 0 x-flow, 1 y, 2 z."""

    im: np.ndarray  # (3, n_box_voxels) float32
    lo: tuple[int, int, int]
    shape: tuple[int, int, int]


def _axis_extents(shape: Sequence[int]) -> np.ndarray:
    """``np.array(shape)[::-1].astype("float") - 1`` as in steps_interp: (X-1, Y-1, Z-1), float64."""
    return np.array(shape)[::-1].astype("float") - 1


def _stage(dP_box: np.ndarray, cp_box: np.ndarray, lo: tuple[int, int, int], thr: float, ext: np.ndarray) -> _Staged:
    """Cellpose's ``dP * (cellprob > thr) / 5.`` and ``im[:, k] *= 2. / shape[k]``, element for element."""
    mask = cp_box > thr
    shape = (int(mask.shape[0]), int(mask.shape[1]), int(mask.shape[2]))
    im = np.empty((3, mask.size), np.float32)
    for n in range(3):
        v = ((dP_box[n] * mask) / 5.0).astype(np.float32, copy=False)
        k = 2 - n
        im[k] = v.reshape(-1)
        im[k] *= np.float32(2.0 / ext[k])
    return _Staged(im, lo, shape)


def _normalize_points(
    z: np.ndarray, y: np.ndarray, x: np.ndarray, ext: np.ndarray, reciprocal: bool = False
) -> np.ndarray:
    """steps_interp's ``pt``: voxel coordinates -> [-1, 1], as (n, 3) float32 in (x, y, z) order.

    ``pt[..., k] /= shape[k]`` divides on the CPU; on CUDA ATen multiplies by ``float(1.0 / shape[k])``
    (``reciprocal=True``).
    """
    P = np.empty((z.size, 3), np.float32)
    P[:, 0] = x
    P[:, 1] = y
    P[:, 2] = z
    for k in range(3):
        if reciprocal:
            P[:, k] *= np.float32(1.0 / float(ext[k]))
        else:
            P[:, k] /= np.float32(ext[k])
    P *= _F2
    P -= _F1
    return P


def _source_index(
    P: np.ndarray, vshape: tuple[int, int, int], fused: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``grid_sampler_compute_source_index(coord, size, Zeros, align_corners=False)`` for x, y, z.

    ``((coord + 1) * size - 1) / 2``, the product and the ``- 1`` fused on CUDA, then
    ``safe_downgrade_to_int_range`` (non-finite or beyond int32 -> -100).
    """
    Z, Y, X = vshape
    out = []
    for k, n in ((0, X), (1, Y), (2, Z)):
        t = P[:, k] + _F1
        u = cuda_grid_sample.fma32(t, np.float32(n), -_F1) if fused else t * np.float32(n) - _F1
        i = u / _F2
        with np.errstate(invalid="ignore"):
            out.append(np.where((np.abs(i) > np.float32(2147483648.0)) | ~np.isfinite(i), np.float32(-100.0), i))
    return out[0], out[1], out[2]


def _axis_corners(i: np.ndarray, n_vol: int, lo: int, n_box: int):
    f = np.floor(i)
    w1 = i - f
    w0 = (f + _F1) - i
    c0 = f.astype(np.int64)
    l0 = c0 - lo
    inv = ((c0 >= 0) & (c0 < n_vol), (c0 + 1 >= 0) & (c0 + 1 < n_vol))
    inb = ((l0 >= 0) & (l0 < n_box), (l0 + 1 >= 0) & (l0 + 1 < n_box))
    loc = (np.clip(l0, 0, n_box - 1), np.clip(l0 + 1, 0, n_box - 1))
    return (w0, w1), inv, inb, loc


def _sample(
    P: np.ndarray, st: _Staged, vshape: tuple[int, int, int], fused: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """``grid_sample`` of the staged box at points P: (3, n) values and ``bad`` (an unstaged in-volume read)."""
    ix, iy, iz = _source_index(P, vshape, fused)
    wx, invx, inbx, lx = _axis_corners(ix, vshape[2], st.lo[2], st.shape[2])
    wy, invy, inby, ly = _axis_corners(iy, vshape[1], st.lo[1], st.shape[1])
    wz, invz, inbz, lz = _axis_corners(iz, vshape[0], st.lo[0], st.shape[0])
    wxy = {(dy, dx): wx[dx] * wy[dy] for dy in (0, 1) for dx in (0, 1)}
    out = np.zeros((3, P.shape[0]), np.float32)
    bad = np.zeros(P.shape[0], bool)
    by, bx = st.shape[1], st.shape[2]
    for dz, dy, dx in _CORNERS:
        w = wxy[dy, dx] * wz[dz]
        inb = inbz[dz] & inby[dy] & inbx[dx]
        bad |= invz[dz] & invy[dy] & invx[dx] & ~inb
        t = st.im[:, (lz[dz] * by + ly[dy]) * bx + lx[dx]]
        if fused:  # CUDA: out_acc = fma(v, w, out_acc) for each in-volume corner
            out = np.where(inb, cuda_grid_sample.fma32(t, w, out), out)
            continue
        t *= w
        t[:, ~inb] = 0  # out-of-volume corners add nothing, as ATen skips them
        out += t
    return out, bad


def _step(
    P: np.ndarray, st: _Staged, vshape: tuple[int, int, int], fused: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """One ``grid_sample`` + clamp step of steps_interp for points P; ``bad`` marks unstaged reads."""
    out, bad = _sample(P, st, vshape, fused)
    new = np.empty_like(P)
    for k in range(3):
        new[:, k] = np.clip(P[:, k] + out[k], -1.0, 1.0)
    return new, bad


def _follow(
    P: np.ndarray, t_start: np.ndarray, niter: int, st: _Staged, vshape: tuple[int, int, int], fused: bool = False
) -> np.ndarray:
    """Advance P in place from step ``t_start[i]`` to ``niter``; return the step each point stopped at."""
    t_esc = np.full(P.shape[0], niter, np.int64)
    if P.shape[0] == 0:
        return t_esc
    order = np.argsort(t_start, kind="stable")
    starts = t_start[order]
    act = np.empty(0, np.int64)
    k = 0
    for t in range(int(starts[0]), niter):
        j = int(np.searchsorted(starts, t, side="right"))
        if j > k:
            act = np.concatenate([act, order[k:j]])
            k = j
        keep = []
        for c in range(0, act.size, _STEP_CHUNK):
            idx = act[c : c + _STEP_CHUNK]
            new, bad = _step(P[idx], st, vshape, fused)
            good = ~bad
            P[idx[good]] = new[good]
            t_esc[idx[bad]] = t
            keep.append(idx[good])
        if keep:
            act = np.concatenate(keep)
    return t_esc


def _follow_rebinned(
    P: np.ndarray,
    t_start: np.ndarray,
    niter: int,
    source: FlowSource,
    thr: float,
    ext: np.ndarray,
    follow: FollowFn,
    block: Sequence[int],
    halo: Sequence[int],
    fused: bool,
    stats: dict[str, Any],
    pixel: bool = False,
) -> None:
    """Exact terminal fallback: advance P in place from ``t_start`` to ``niter``, in rounds.

    Each round groups the points by the block of the voxel they now lie in and follows each group over that
    block's box (block + ``halo``); a point that leaves the box stops before the step it could not read and is
    re-binned in the next round. A round's first step reads the 2x2x2 corners of a voxel of the point's own
    block, which its box holds, so every round advances every point and the rounds end. A point's path depends
    only on the flow values at its corners, which every box holds alike, so it is the path a single box over
    the whole volume gives. (It replaces a point-by-point, step-by-step loop that ran for hours on full-resolution
    cells, whose paths leave the doubled halo by the hundreds of thousands.)
    """
    shape = source.shape
    blk = np.array([max(int(b), 1) for b in block], np.int64)
    nb = -(-np.array(shape, np.int64) // blk)
    stage = _pixel_stage if pixel else _stage
    t = np.array(t_start, np.int64, copy=True)
    active = np.flatnonzero(t < niter)
    while active.size:
        stats["rebin_rounds"] = stats.get("rebin_rounds", 0) + 1
        if pixel:
            v = _pixel_voxel(P[active])
            vox = [np.clip(v[:, a], 0, shape[a] - 1) for a in range(3)]
        else:
            ix, iy, iz = _source_index(P[active], shape, fused)
            vox = [
                np.clip(np.floor(i), 0, n - 1).astype(np.int64)
                for i, n in ((iz, shape[0]), (iy, shape[1]), (ix, shape[2]))
            ]
        key = ((vox[0] // blk[0]) * nb[1] + vox[1] // blk[1]) * nb[2] + vox[2] // blk[2]
        order = np.argsort(key, kind="stable")
        keys, starts = np.unique(key[order], return_index=True)
        for k, members in zip(keys.tolist(), np.split(order, starts[1:]), strict=True):
            idx = active[members]
            bz, rem = divmod(int(k), int(nb[1] * nb[2]))
            by, bx = divmod(rem, int(nb[2]))
            lo_core = (bz * int(blk[0]), by * int(blk[1]), bx * int(blk[2]))
            hi_core = tuple(min(lo_core[a] + int(blk[a]), shape[a]) for a in range(3))
            lo, hi = _grow((lo_core, hi_core), halo, shape)  # type: ignore[arg-type]
            dP_box, cp_box = source.read(*_slices(lo, hi))
            sub = P[idx]
            t[idx] = follow(sub, t[idx], niter, stage(dP_box, cp_box, lo, thr, ext), shape)
            P[idx] = sub
            stats["rebin_boxes"] = stats.get("rebin_boxes", 0) + 1
            del dP_box, cp_box
        active = active[t[active] < niter]


def _destinations(P: np.ndarray, ext: np.ndarray, vshape: tuple[int, int, int]) -> np.ndarray:
    """steps_interp's un-normalisation and compute_masks' ``.int()``, as flat voxel indices."""
    pt = P + _F1
    pt *= _FHALF
    for k in range(3):
        pt[:, k] *= np.float32(ext[k])
    p = pt.astype(np.int32).astype(np.int64)
    return (p[:, 2] * vshape[1] + p[:, 1]) * vshape[2] + p[:, 0]


def _grid(shape: Sequence[int], block: Sequence[int]) -> list[Bounds]:
    axes = [[(a, min(a + b, n)) for a in range(0, n, b)] for n, b in zip(shape, block, strict=True)]
    return [((z[0], y[0], x[0]), (z[1], y[1], x[1])) for z, y, x in itertools.product(*axes)]


def _slices(lo: Sequence[int], hi: Sequence[int]) -> tuple[slice, slice, slice]:
    return slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2])


def _grow(core: Bounds, halo: Sequence[int], shape: Sequence[int]) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    lo = (max(core[0][0] - halo[0], 0), max(core[0][1] - halo[1], 0), max(core[0][2] - halo[2], 0))
    hi = (
        min(core[1][0] + halo[0], shape[0]),
        min(core[1][1] + halo[1], shape[1]),
        min(core[1][2] + halo[2], shape[2]),
    )
    return lo, hi


def _core_points(cp_box: np.ndarray, core: Bounds, lo: Sequence[int], thr: float) -> tuple[np.ndarray, ...]:
    """Global (z, y, x) of the core's foreground, in the core's raster order."""
    sl = tuple(slice(c0 - l0, c1 - l0) for c0, c1, l0 in zip(core[0], core[1], lo, strict=True))
    z, y, x = np.nonzero(cp_box[sl] > thr)
    return z + core[0][0], y + core[0][1], x + core[0][2]


FollowFn = Callable[[np.ndarray, np.ndarray, int, _Staged, tuple[int, int, int]], np.ndarray]


def _follow_blocks(
    source: FlowSource,
    cores: list[Bounds],
    niter: int,
    thr: float,
    halo: Sequence[int],
    max_halo_doublings: int,
    stats: dict[str, Any],
    follow: FollowFn | None = None,
    cuda_arith: bool = False,
    pixel: bool = False,
) -> Iterator[tuple[int, np.ndarray]]:
    """(core index, final normalised positions) for each core with foreground, points in raster order.

    ``follow`` advances a core's points over a staged box (default: the numpy sampler). ``cuda_arith``
    reproduces Cellpose on a CUDA device: reciprocal normalisation and the fused CUDA sampler. A CUDA
    ``follow`` (the CuPy kernel) needs ``cuda_arith=True``. ``stats["pointwise"]`` counts the points
    that reached the re-binned fallback (:func:`_follow_rebinned`). ``pixel``: pixel-unit points
    (:func:`_pixel_points`; ``follow`` defaults to the numpy :func:`_pixel_follow`).
    """
    if follow is None:
        follow = _pixel_follow if pixel else functools.partial(_follow, fused=cuda_arith)
    stage = _pixel_stage if pixel else _stage
    shape = source.shape
    ext = _axis_extents(shape)
    escaped = [0] * (max_halo_doublings + 1)
    stats["escaped_per_level"] = escaped
    block = tuple(max((c[1][a] - c[0][a] for c in cores), default=1) for a in range(3))
    widest = [max(h, 1) << max_halo_doublings for h in halo]
    for ci, core in enumerate(cores):
        lo, hi = _grow(core, halo, shape)
        dP_box, cp_box = source.read(*_slices(lo, hi))
        z, y, x = _core_points(cp_box, core, lo, thr)
        if z.size == 0:
            continue
        P = _pixel_points(z, y, x) if pixel else _normalize_points(z, y, x, ext, reciprocal=cuda_arith)
        t_esc = follow(P, np.zeros(z.size, np.int64), niter, stage(dP_box, cp_box, lo, thr, ext), shape)
        del dP_box, cp_box
        for level in range(max_halo_doublings + 1):
            idx = np.flatnonzero(t_esc < niter)
            if idx.size == 0:
                break
            escaped[level] += int(idx.size)
            sub = P[idx]
            if level == max_halo_doublings:
                _follow_rebinned(
                    sub, t_esc[idx], niter, source, thr, ext, follow, block, widest, cuda_arith, stats, pixel=pixel
                )
                t_esc[idx] = niter
            else:
                lo2, hi2 = _grow(core, [max(h, 1) << (level + 1) for h in halo], shape)
                dP2, cp2 = source.read(*_slices(lo2, hi2))
                t_esc[idx] = follow(sub, t_esc[idx], niter, stage(dP2, cp2, lo2, thr, ext), shape)
                del dP2, cp2
            P[idx] = sub
        stats["points"] += int(z.size)
        yield ci, P
    stats["pointwise"] = escaped[-1]


def _follow_global_torch(
    source: FlowSource, cores: list[Bounds], niter: int, thr: float, device: Any, stats: dict[str, Any]
) -> list[np.ndarray]:
    """Exact fallback F3a: steps_interp's own torch ops over the whole flow field, points in chunks."""
    import torch

    shape = source.shape
    Z, Y, X = shape
    im = torch.zeros((1, 3, Z, Y, X), dtype=torch.float32, device=device)
    for z0 in range(0, Z, _SLAB):
        dP_s, cp_s = source.read(slice(z0, z0 + _SLAB), slice(None), slice(None))
        mask = cp_s > thr
        for n in range(3):
            im[0, 2 - n, z0 : z0 + _SLAB] = torch.from_numpy(np.ascontiguousarray((dP_s[n] * mask) / 5.0)).to(
                device, dtype=torch.float32
            )
    ext = _axis_extents(shape)
    for k in range(3):
        im[:, k] *= 2.0 / ext[k]

    dests: list[np.ndarray] = [np.empty(0, np.int64) for _ in cores]
    pending: list[tuple[int, tuple[np.ndarray, ...]]] = []

    def run(batch: list[tuple[int, tuple[np.ndarray, ...]]]) -> None:
        z = np.concatenate([b[1][0] for b in batch])
        y = np.concatenate([b[1][1] for b in batch])
        x = np.concatenate([b[1][2] for b in batch])
        pt = torch.zeros((1, 1, 1, z.size, 3), dtype=torch.float32, device=device)
        for n, coord in enumerate((z, y, x)):
            pt[0, 0, 0, :, 2 - n] = torch.from_numpy(coord).to(device, dtype=torch.float32)
        for k in range(3):
            pt[..., k] /= ext[k]
        pt *= 2
        pt -= 1
        for _ in range(niter):
            dPt = torch.nn.functional.grid_sample(im, pt, align_corners=False)
            for k in range(3):
                pt[..., k] += dPt[:, k]
                torch.clamp_(pt[..., k], -1.0, 1.0)
        pt += 1
        pt *= 0.5
        for k in range(3):
            pt[..., k] *= ext[k]
        p = pt[0, 0, 0].int().cpu().numpy().astype(np.int64)
        flat = (p[:, 2] * Y + p[:, 1]) * X + p[:, 0]
        start = 0
        for i, pts in batch:
            dests[i] = flat[start : start + pts[0].size]
            start += pts[0].size

    count = 0
    for i, core in enumerate(cores):
        _, cp_box = source.read(*_slices(*core))
        pts = _core_points(cp_box, core, core[0], thr)
        if pts[0].size == 0:
            continue
        pending.append((i, pts))
        count += pts[0].size
        stats["points"] += int(pts[0].size)
        if count >= _TORCH_CHUNK:
            run(pending)
            pending, count = [], 0
    if pending:
        run(pending)
    return dests


# --------------------------------------------------------------------------------------------------
# Pixel-unit flow following (dynamics="pixel"; see the module docstring)
# --------------------------------------------------------------------------------------------------


def _pixel_points(z: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """(n, 6) float32: the start voxel (z, y, x), exact as float32 below 2**24, then a zero displacement."""
    P = np.zeros((z.size, 6), np.float32)
    P[:, 0], P[:, 1], P[:, 2] = z, y, x
    return P


def _pixel_stage(
    dP_box: np.ndarray, cp_box: np.ndarray, lo: tuple[int, int, int], thr: float, ext: Any = None
) -> _Staged:
    """``dP * (cellprob > thr) / 5.`` of one box in voxel units, channels in dP's (z, y, x) order."""
    mask = cp_box > thr
    im = np.empty((3, mask.size), np.float32)
    for n in range(3):
        im[n] = ((dP_box[n] * mask) / 5.0).astype(np.float32, copy=False).reshape(-1)
    return _Staged(im, lo, (int(mask.shape[0]), int(mask.shape[1]), int(mask.shape[2])))


def _pixel_voxel(P: np.ndarray) -> np.ndarray:
    """(n, 3) int64 voxel each point lies in: start + floor(displacement)."""
    return (P[:, :3] + np.floor(P[:, 3:])).astype(np.int64)


def _pixel_destinations(P: np.ndarray, vshape: tuple[int, int, int]) -> np.ndarray:
    v = _pixel_voxel(P)
    return (v[:, 0] * vshape[1] + v[:, 1]) * vshape[2] + v[:, 2]


def _pixel_step(P: np.ndarray, im: np.ndarray, lo: Sequence[int], bshape: Sequence[int], vshape: Sequence[int]):
    """One Euler step of the points P (n, 6) over the staged box ``im``; ``bad`` marks an unstaged in-volume read.

    The CPU reference of ``cuda_grid_sample``'s ``bfs_pixel_follow_block``: keep the two in step.
    """
    p0, d = P[:, :3], P[:, 3:]
    fl = np.floor(d)
    f = d - fl
    q = (p0 + fl).astype(np.int64)
    w = (_F1 - f, f)
    lo_a, bs, vs = (np.asarray(v, dtype=np.int64) for v in (lo, bshape, vshape))
    acc = np.zeros_like(d)
    bad = np.zeros(P.shape[0], dtype=bool)
    for dz, dy, dx in _CORNERS:
        c = q + np.asarray((dz, dy, dx), dtype=np.int64)
        loc = c - lo_a
        inb = ((loc >= 0) & (loc < bs)).all(axis=1)
        bad |= ((c >= 0) & (c < vs)).all(axis=1) & ~inb
        loc = np.minimum(np.maximum(loc, 0), bs - 1)
        t = im[:, (loc[:, 0] * int(bshape[1]) + loc[:, 1]) * int(bshape[2]) + loc[:, 2]]
        t *= (w[dz][:, 0] * w[dy][:, 1]) * w[dx][:, 2]
        t[:, ~inb] = 0  # out-of-volume corners add nothing; unstaged ones stop the point (bad)
        acc += t.T
    new = P.copy()
    new[:, 3:] = np.minimum(np.maximum(d + acc, -p0), (vs - 1).astype(np.float32) - p0)
    return new, bad


def _pixel_follow(
    P: np.ndarray, t_start: np.ndarray, niter: int, st: _Staged, vshape: tuple[int, int, int]
) -> np.ndarray:
    """``_follow`` for pixel-unit points: advance P in place from ``t_start[i]``; return the step each stopped at."""
    t_esc = np.full(P.shape[0], niter, np.int64)
    if P.shape[0] == 0:
        return t_esc
    last_start = int(t_start.max())
    for t in range(int(t_start.min()), niter):
        act = np.flatnonzero((t_start <= t) & (t_esc == niter))
        if act.size == 0 and t >= last_start:
            break
        for c in range(0, int(act.size), _STEP_CHUNK):
            idx = act[c : c + _STEP_CHUNK]
            new, bad = _pixel_step(P[idx], st.im, st.lo, st.shape, vshape)
            P[idx[~bad]] = new[~bad]
            t_esc[idx[bad]] = t
    return t_esc


def pixel_follow_for(device: Any) -> FollowFn:
    """The pixel-unit ``follow`` for ``device``: the CUDA kernel on a CUDA device when CuPy is usable, else numpy
    (the same destinations)."""
    if getattr(device, "type", "cpu") == "cuda":
        from bfs2.utils.xp import HAS_CUPY

        if HAS_CUPY:  # pragma: no cover - needs a CUDA device
            index = device.index or 0

            def follow(
                P: np.ndarray, t_start: np.ndarray, niter: int, st: _Staged, vshape: tuple[int, int, int]
            ) -> np.ndarray:
                return cuda_grid_sample.pixel_follow_block(P, t_start, niter, st.im, st.lo, st.shape, vshape, index)

            return follow
    return _pixel_follow


def rank_seeds_stable(npts: np.ndarray) -> np.ndarray:
    """The pixel mode's seed ranking: by point count, ties in raster order (translation keeps that order)."""
    return np.argsort(np.asarray(npts), kind="stable")


# --------------------------------------------------------------------------------------------------
# Mask building: get_masks_torch on blocks
# --------------------------------------------------------------------------------------------------


def _sparse_histogram(dests: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Occupied destination bins (sorted flat indices) and their point counts (int32)."""
    d = np.concatenate(dests) if dests else np.empty(0, np.int64)
    if d.size == 0:
        return d, np.empty(0, np.int32)
    d.sort()
    starts = np.flatnonzero(np.concatenate(([True], d[1:] != d[:-1])))
    counts = np.diff(np.append(starts, d.size)).astype(np.int32)
    return d[starts], counts


def _select(flat: np.ndarray, lo: Sequence[int], hi: Sequence[int], vshape: Sequence[int]):
    """Indices into sorted ``flat`` of the entries inside box [lo, hi), and their (z, y, x)."""
    Y, X = vshape[1], vshape[2]
    zlo, zhi = max(lo[0], 0), min(hi[0], vshape[0])
    if zhi <= zlo:
        e = np.empty(0, np.int64)
        return e, e, e, e
    a, b = np.searchsorted(flat, [zlo * Y * X, zhi * Y * X])
    z, rem = np.divmod(flat[a:b], Y * X)
    y, x = np.divmod(rem, X)
    keep = np.flatnonzero((y >= lo[1]) & (y < hi[1]) & (x >= lo[2]) & (x < hi[2]))
    return keep + a, z[keep], y[keep], x[keep]


def _dense_hist(u: np.ndarray, counts: np.ndarray, lo: Sequence[int], hi: Sequence[int], vshape: Sequence[int]):
    """The histogram over box [lo, hi), which may extend past the volume (those bins stay 0)."""
    h = np.zeros(tuple(b - a for a, b in zip(lo, hi, strict=True)), np.int32)
    i, z, y, x = _select(u, lo, hi, vshape)
    h[z - lo[0], y - lo[1], x - lo[2]] = counts[i]
    return h


def _max_filter(a: np.ndarray, radius: int, axes: Sequence[int]) -> np.ndarray:
    """max_pool1d's truncated window max (stride 1, padding radius) along each axis in turn."""
    for axis in axes:
        out = a.copy()
        n = a.shape[axis]
        for d in range(1, radius + 1):
            if d >= n:
                break
            fwd = [slice(None)] * a.ndim
            src = [slice(None)] * a.ndim
            fwd[axis], src[axis] = slice(0, n - d), slice(d, n)
            np.maximum(out[tuple(fwd)], a[tuple(src)], out=out[tuple(fwd)])
            np.maximum(out[tuple(src)], a[tuple(fwd)], out=out[tuple(src)])
        a = out
    return a


def _find_seeds(u, counts, cores, vshape) -> tuple[np.ndarray, np.ndarray]:
    """Every seed (flat index, sorted = torch.nonzero's raster order) and its count, int32."""
    r = SEED_TEST_RADIUS
    flats, npts = [], []
    Y, X = vshape[1], vshape[2]
    for lo, hi in cores:
        glo = (lo[0] - r, lo[1] - r, lo[2] - r)
        ghi = (hi[0] + r, hi[1] + r, hi[2] + r)
        if _select(u, lo, hi, vshape)[0].size == 0:
            continue
        h = _dense_hist(u, counts, glo, ghi, vshape)
        hmax = _max_filter(h, r, (0, 1, 2))
        core = (slice(r, h.shape[0] - r), slice(r, h.shape[1] - r), slice(r, h.shape[2] - r))
        hc = h[core]
        z, y, x = np.nonzero((hc == hmax[core]) & (hc > _SEED_MIN_COUNT))
        flats.append(((z + lo[0]) * Y + (y + lo[1])) * X + (x + lo[2]))
        npts.append(hc[z, y, x])
    if not flats:
        return np.empty(0, np.int64), np.empty(0, np.int32)
    flat = np.concatenate(flats)
    order = np.argsort(flat)
    return flat[order], np.concatenate(npts)[order]


def rank_seeds_like_cellpose(npts: np.ndarray, device: Any = None) -> np.ndarray:
    """get_masks_torch's ``isort1 = npts.argsort()``: the same call on an int32 tensor on ``device``."""
    import torch

    t = torch.from_numpy(np.ascontiguousarray(npts, dtype=np.int32))
    if device is not None:
        t = t.to(device)
    return t.argsort().cpu().numpy()


def _expand_seeds(h: np.ndarray, sz: np.ndarray, sy: np.ndarray, sx: np.ndarray) -> np.ndarray:
    """Seed masks grown as get_masks_torch grows them, in 11^3 boxes; seed coords are local to h."""
    off = np.arange(-SEED_REACH, SEED_REACH + 1)
    box = h[
        (sz[:, None] + off)[:, :, None, None],
        (sy[:, None] + off)[:, None, :, None],
        (sx[:, None] + off)[:, None, None, :],
    ]
    allowed = box > _EXPAND_MIN_COUNT
    grown = np.zeros(allowed.shape, bool)
    grown[:, SEED_REACH, SEED_REACH, SEED_REACH] = True
    for _ in range(_EXPAND_ITERS):
        grown = _max_filter(grown, 1, (1, 2, 3))
        grown &= allowed
    return grown


def _label_bins(u, counts, seed_flat, seed_label, cores, vshape) -> np.ndarray:
    """Label (M1 value) of every occupied bin, per mask block."""
    lab_u = np.zeros(u.size, np.int64)
    rch, hh = SEED_REACH, HIST_HALO
    for lo, hi in cores:
        bi, bz, by, bx = _select(u, lo, hi, vshape)
        if bi.size == 0:
            continue
        si, sz, sy, sx = _select(seed_flat, [a - rch for a in lo], [b + rch for b in hi], vshape)
        if si.size == 0:
            continue
        glo = (lo[0] - hh, lo[1] - hh, lo[2] - hh)
        h = _dense_hist(u, counts, glo, (hi[0] + hh, hi[1] + hh, hi[2] + hh), vshape)
        grown = _expand_seeds(h, sz - glo[0], sy - glo[1], sx - glo[2])
        i, a, b, c = np.nonzero(grown)
        gz, gy, gx = sz[i] + a - rch, sy[i] + b - rch, sx[i] + c - rch
        inside = (gz >= lo[0]) & (gz < hi[0]) & (gy >= lo[1]) & (gy < hi[1]) & (gx >= lo[2]) & (gx < hi[2])
        cs = (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
        m1 = np.zeros(cs[0] * cs[1] * cs[2], np.int64)
        local = ((gz[inside] - lo[0]) * cs[1] + (gy[inside] - lo[1])) * cs[2] + (gx[inside] - lo[2])
        np.maximum.at(m1, local, seed_label[si[i[inside]]])
        lab_u[bi] = m1[((bz - lo[0]) * cs[1] + (by - lo[1])) * cs[2] + (bx - lo[2])]
    return lab_u


def _assemble(
    source: FlowSource,
    follow_cores: list[Bounds],
    dests: list[np.ndarray],
    mask_block: Sequence[int],
    thr: float,
    rank: RankFn,
    stats: dict[str, Any],
) -> np.ndarray | None:
    """get_masks_torch up to ``M0[inds] = M1`` (before big-mask removal); None when it finds no seed."""
    vshape = source.shape
    u, counts = _sparse_histogram(dests)
    mask_cores = _grid(vshape, mask_block)
    seed_flat, npts = _find_seeds(u, counts, mask_cores, vshape)
    n_seeds = int(seed_flat.size)
    stats["seeds"] = n_seeds
    stats["occupied_bins"] = int(u.size)
    if n_seeds == 0:
        return None
    seed_label = np.empty(n_seeds, np.int64)
    seed_label[rank(npts)] = np.arange(1, n_seeds + 1)
    lab_u = _label_bins(u, counts, seed_flat, seed_label, mask_cores, vshape)
    del counts, seed_flat, npts, seed_label
    M0 = np.zeros(vshape, dtype="uint16" if n_seeds < 2**16 else "uint32")
    for core, d in zip(follow_cores, dests, strict=True):
        if d.size == 0:
            continue
        _, cp_box = source.read(*_slices(*core))
        M0[_slices(*core)][cp_box > thr] = lab_u[np.searchsorted(u, d)]
    return M0


def _get_masks_tail(
    M0: np.ndarray | None, vshape: tuple[int, int, int], max_size_fraction: float, big_mask_voxels: float | None = None
) -> np.ndarray:
    """The rest of get_masks_torch and of compute_masks (do_3D, min_size=-1), verbatim. ``big_mask_voxels``: the
    big-mask cut in voxels instead of ``max_size_fraction`` of this volume (seg_tile_grid=anchored: a fraction of the
    uncropped volume, so it does not depend on the crop)."""
    import fastremap

    if M0 is None:
        logger.warning("no seeds found in get_masks_torch - no masks found.")
        mask = np.zeros(vshape, dtype="uint16")
    else:
        shape0 = vshape
        uniq, counts = fastremap.unique(M0, return_counts=True)
        big = np.prod(shape0) * max_size_fraction if big_mask_voxels is None else big_mask_voxels
        bigc = uniq[counts > big]
        if len(bigc) > 0 and (len(bigc) > 1 or bigc[0] != 0):
            M0 = fastremap.mask(M0, bigc)
        fastremap.renumber(M0, in_place=True)
        mask = M0.reshape(tuple(shape0))
    if mask.max() < 2**16 and mask.dtype != "uint16":
        mask = mask.astype("uint16")
    if mask.dtype == np.uint32:
        logger.warning("more than 65535 masks in image, masks returned as np.uint32")
    return mask


def _fill_holes(mask: np.ndarray, min_size: int) -> np.ndarray:
    """resize_and_compute_masks' last call (resize is None on BFS's resample=True path)."""
    from cellpose import utils

    return utils.fill_holes_and_remove_small_masks(mask, min_size=min_size)


# --------------------------------------------------------------------------------------------------
# Sampler self-check against torch (runtime certificate that ATen's CPU kernel is unchanged)
# --------------------------------------------------------------------------------------------------

_sampler_verified: bool | None = None


def sampler_matches_torch(n_points: int = 20000, seed: int = 0) -> bool:
    """Bitwise: this module's sampler vs ``torch.nn.functional.grid_sample`` on CPU, borders included."""
    import torch

    rng = np.random.default_rng(seed)
    vshape = (7, 9, 11)
    im = rng.standard_normal((3, *vshape)).astype(np.float32)
    P = rng.uniform(-1.05, 1.05, (n_points, 3)).astype(np.float32)
    P[: n_points // 4] = np.round(P[: n_points // 4] * 4) / 4  # grid-aligned and edge values
    np.clip(P, -1.0, 1.0, out=P)
    st = _Staged(im.reshape(3, -1), (0, 0, 0), vshape)
    new, bad = _step(P, st, vshape)
    ref = torch.nn.functional.grid_sample(
        torch.from_numpy(im)[None], torch.from_numpy(P)[None, None, None], align_corners=False
    )[0, :, 0, 0]
    expect = np.clip(P + ref.numpy().T, -1.0, 1.0)
    return (not bad.any()) and bool(np.array_equal(new.view(np.uint32), expect.view(np.uint32)))


def _check_sampler() -> bool:
    global _sampler_verified
    if _sampler_verified is None:
        _sampler_verified = sampler_matches_torch()
    return _sampler_verified


_cuda_sampler_verified: dict[int, bool] = {}


def _check_cuda_sampler(device_index: int) -> bool:
    """The CuPy kernel equals torch's CUDA grid_sample bit for bit on this device (checked once per device)."""
    if device_index not in _cuda_sampler_verified:
        try:
            ok = cuda_grid_sample.cuda_sampler_matches_torch(device_index)
        except ImportError as exc:  # no CuPy in this environment
            logger.warning("block_cuda engine unavailable (%s)", exc)
            ok = False
        _cuda_sampler_verified[device_index] = ok
    return _cuda_sampler_verified[device_index]


def _cuda_follow(device_index: int) -> FollowFn:
    """The block engine's ``follow`` on the GPU: the CuPy kernel over the staged box."""

    def follow(P: np.ndarray, t_start: np.ndarray, niter: int, st: _Staged, vshape: tuple[int, int, int]) -> np.ndarray:
        return cuda_grid_sample.follow_block(P, t_start, niter, st.im, st.lo, st.shape, vshape, device_index)

    return follow


def _select_engine(engine: str, device: Any) -> str:
    """Resolve ``engine`` for ``device``; refuse an engine whose sampler is not proven on it."""
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {', '.join(ENGINES)}; got {engine!r}")
    index = device.index or 0
    if engine == "auto":
        if device.type == "cpu":
            if _check_sampler():
                return "block"
            logger.warning("CPU grid_sample no longer matches the block sampler; using the global_torch engine")
            return "global_torch"
        if device.type == "cuda" and cuda_sampler_requested():
            if _check_cuda_sampler(index):
                return "block_cuda"
            logger.warning(
                "%s lists %s, but the CuPy sampler does not match torch's CUDA grid_sample on cuda:%d; "
                "using the global_torch engine",
                memfix.PARAM,
                CUDA_SAMPLER_TOKEN,
                index,
            )
        return "global_torch"
    if engine == "block" and not _check_sampler():
        raise CellposeInternalsChanged("torch's CPU grid_sample no longer matches the block sampler")
    if engine == "block_cuda":
        if device.type != "cuda":
            raise ValueError(f"engine 'block_cuda' needs a CUDA device, got {device}")
        if not _check_cuda_sampler(index):
            raise CellposeInternalsChanged(f"the CuPy sampler does not match torch's CUDA grid_sample on cuda:{index}")
    return engine


# --------------------------------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------------------------------


def _triple(v: int | Sequence[int]) -> tuple[int, int, int]:
    t = (v, v, v) if isinstance(v, int) else tuple(int(a) for a in v)
    if len(t) != 3 or min(t) < 0:
        raise ValueError(f"Expected an int or three non-negative ints, got {v!r}")
    return (t[0], t[1], t[2])


def _blockwise_M0(
    source: FlowSource,
    *,
    niter: int,
    cellprob_threshold: float,
    block: tuple[int, int, int],
    halo: tuple[int, int, int],
    max_halo_doublings: int,
    rank: RankFn,
    stats: dict[str, Any],
    follow: FollowFn | None = None,
    cuda_arith: bool = False,
    pixel: bool = False,
) -> np.ndarray | None:
    """Block engine end to end, up to get_masks_torch's ``M0[inds] = M1`` (None: no seed found)."""
    vshape = source.shape
    ext = _axis_extents(vshape)
    cores = _grid(vshape, block)
    dests = [np.empty(0, np.int64) for _ in cores]
    blocks = _follow_blocks(
        source, cores, niter, cellprob_threshold, halo, max_halo_doublings, stats, follow=follow,
        cuda_arith=cuda_arith, pixel=pixel,
    )  # fmt: skip
    for ci, P in blocks:
        dests[ci] = _pixel_destinations(P, vshape) if pixel else _destinations(P, ext, vshape)
    return _assemble(source, cores, dests, block, cellprob_threshold, rank, stats)


def compute_masks_blockwise(
    flows: Any,
    *,
    niter: int = 200,
    cellprob_threshold: float = 0.0,
    flow_threshold: float | None = 0.4,
    min_size: int = 15,
    max_size_fraction: float = 0.4,
    device: Any = None,
    block: int | Sequence[int] = DEFAULT_BLOCK,
    halo: int | Sequence[int] = DEFAULT_HALO,
    max_halo_doublings: int = 1,
    engine: str = "auto",
    stats: dict[str, Any] | None = None,
    dynamics: str = "cellpose",
    big_mask_voxels: float | None = None,
) -> np.ndarray:
    """Masks identical to ``dynamics.resize_and_compute_masks(dP, cellprob, do_3D=True, resize=None)``.

    ``flows`` is ``(dP, cellprob)`` or a :class:`FlowSource`. ``flow_threshold`` is accepted for
    signature parity and unused, as in Cellpose's 3D path. ``block``/``halo`` size the follow cores
    and their staged halo in voxels; points that leave the halo are resumed with ``halo * 2**k`` for
    k = 1..``max_halo_doublings``, then re-binned box by box (_follow_rebinned). ``stats`` (optional) receives the
    certificate: points followed, escapes per halo level, point-wise resumes, seeds, timings.

    Engines: ``"block"`` (numpy, CPU arithmetic), ``"block_cuda"`` (the CuPy kernel of
    :mod:`bfs2.segmentation.cuda_grid_sample`, CUDA arithmetic; the GPU holds one staged box and its
    points), ``"global_torch"`` (Cellpose's own ``grid_sample`` over the whole field). ``"auto"`` picks
    block on a CPU; on CUDA it picks block_cuda only when ``BFS_SEG_MEMFIX`` lists ``block_cuda``,
    else global_torch.

    Raises CellposeInternalsChanged when the installed Cellpose (or the chosen block engine's
    sampler against torch's grid_sample on that device) differs from what this function reproduces.

    ``dynamics="pixel"`` (``seg_tile_grid=anchored``): the block engine with pixel-unit following
    (module docstring) on ``device`` (the CUDA kernel, else numpy); ``engine`` is ignored, and a single-plane
    volume is allowed (2-D). Not Cellpose's masks. ``big_mask_voxels``: see :func:`_get_masks_tail`.
    """
    if dynamics not in DYNAMICS:
        raise ValueError(f"dynamics must be one of {', '.join(DYNAMICS)}; got {dynamics!r}")
    problems = cellpose_internals_changed()
    if problems:
        raise CellposeInternalsChanged("; ".join(problems))
    import torch

    source = as_flow_source(flows)
    vshape = source.shape
    pixel = dynamics == "pixel"
    if min(vshape) < (1 if pixel else 2):
        raise ValueError(f"Block-wise dynamics need every axis >= 2 voxels, got {vshape}")
    device = torch.device("cpu") if device is None else torch.device(device)
    engine = "pixel" if pixel else _select_engine(engine, device)

    st: dict[str, Any] = {} if stats is None else stats
    st.update(engine=engine, shape=vshape, points=0)
    blk = _triple(block)
    t0 = time.perf_counter()
    if pixel:
        M0 = _blockwise_M0(
            source,
            niter=niter,
            cellprob_threshold=cellprob_threshold,
            block=blk,
            halo=_triple(halo),
            max_halo_doublings=max_halo_doublings,
            rank=rank_seeds_stable,
            stats=st,
            follow=pixel_follow_for(device),
            pixel=True,
        )
    elif engine in ("block", "block_cuda"):
        cuda = engine == "block_cuda"
        M0 = _blockwise_M0(
            source,
            niter=niter,
            cellprob_threshold=cellprob_threshold,
            block=blk,
            halo=_triple(halo),
            max_halo_doublings=max_halo_doublings,
            rank=lambda npts: rank_seeds_like_cellpose(npts, device),
            stats=st,
            follow=_cuda_follow(device.index or 0) if cuda else None,
            cuda_arith=cuda,
        )
    else:
        cores = _grid(vshape, blk)
        dests = _follow_global_torch(source, cores, niter, cellprob_threshold, device, st)
        M0 = None
        if st["points"]:
            M0 = _assemble(
                source, cores, dests, blk, cellprob_threshold, lambda npts: rank_seeds_like_cellpose(npts, device), st
            )
        del dests
    t1 = time.perf_counter()
    if st["points"] == 0:
        logger.info("No cell pixels found.")
        return _fill_holes(np.zeros(vshape, "uint16"), min_size)
    mask = _fill_holes(_get_masks_tail(M0, vshape, max_size_fraction, big_mask_voxels), min_size)
    st.update(dynamics_s=t1 - t0, tail_s=time.perf_counter() - t1)
    logger.info(
        "Block-wise dynamics (%s): %d points, escapes per halo level %s, seeds %d, %.1fs (+%.1fs tail)",
        engine,
        st["points"],
        st.get("escaped_per_level", []),
        st.get("seeds", 0),
        st["dynamics_s"],
        st["tail_s"],
    )
    return mask


def compute_masks_from_eval_flows(
    model: Any, flows: Sequence[Any], *, niter: int | None, cellprob_threshold: float, min_size: int
) -> np.ndarray:
    """What ``CellposeModel.eval(do_3D=True)`` does after the network, from its ``compute_masks=False`` flows.

    eval's defaults as BFS calls it: no diameter, so ``rescale = 1`` and ``niter = 200`` unless set;
    ``max_size_fraction = 0.4``; ``_compute_masks`` runs 3D masks on the CPU for an MPS model.
    """
    import torch

    dP, cellprob = flows[1], flows[2]
    niter = int(200 / 1.0) if niter is None or niter == 0 else niter
    device = model.device
    if device.type == "mps":
        device = torch.device("cpu")
    masks = compute_masks_blockwise(
        (dP, cellprob),
        niter=niter,
        cellprob_threshold=cellprob_threshold,
        min_size=min_size,
        max_size_fraction=0.4,
        device=device,
    )
    return masks.squeeze()


def pixel_masks_2d(
    dP: np.ndarray,
    foreground: np.ndarray,
    *,
    niter: int,
    flow_threshold: float,
    min_size: int,
    big_mask_voxels: float,
    device: Any,
) -> np.ndarray:
    """Cellpose's 2-D ``resize_and_compute_masks`` for one plane with pixel-unit flow following (seg_tile_grid=anchored):
    flows ``dP`` (2, Y, X) and the thresholded ``foreground`` (Y, X); the bad-flow cut when ``flow_threshold`` > 0,
    then ``fill_holes_and_remove_small_masks``. The plane is followed as a one-plane volume (no z flow)."""
    from cellpose import dynamics

    vshape = (1, int(foreground.shape[0]), int(foreground.shape[1]))
    if not foreground.any():
        return _fill_holes(np.zeros(vshape[1:], "uint16"), min_size)
    flows3 = np.zeros((3, *vshape), np.float32)
    flows3[1:, 0] = dP
    st: dict[str, Any] = {"points": 0}
    M0 = _blockwise_M0(
        ForegroundFlowSource(flows3, foreground[None]), niter=niter, cellprob_threshold=FOREGROUND_THRESHOLD,
        block=DEFAULT_BLOCK, halo=(1, DEFAULT_HALO, DEFAULT_HALO), max_halo_doublings=1, rank=rank_seeds_stable,
        stats=st, follow=pixel_follow_for(device), pixel=True,
    )  # fmt: skip
    mask = _get_masks_tail(M0, vshape, 0.4, big_mask_voxels)[0]
    if mask.max() > 0 and flow_threshold is not None and flow_threshold > 0:
        mask = dynamics.remove_bad_flow_masks(mask, dP, threshold=flow_threshold, device=device)
    return _fill_holes(mask, min_size)
