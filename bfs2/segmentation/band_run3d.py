"""Block-streamed ``cellpose.core.run_3D``: host RAM bounded by a budget, not by the volume.

Cellpose 4.2's ``run_3D`` runs the network over every YX, ZY and ZX plane of the network input
(the volume after the anisotropy resize) and sums the three orientations into ``yf``, a
``(Lz', Ly, Lx, 4)`` float32 array (16 B per voxel). Each orientation's ``run_net`` first writes
its whole output into a new ``(planes, 3, Ly', Lx')`` float32 array (12 B per padded voxel), and
``CellposeModel._run_net`` then resamples ``yf`` to the original z extent through two more
volume-sized arrays. All of that is O(volume) host RAM on top of the input.

:func:`run_3D_banded` computes the same ``yf`` one block at a time, and :func:`run_net_3d` is
``_run_net``'s 3-D branch around it. A block is a band of y rows ``[y0, y1)`` times a range of x
columns ``[x0, x1)``, over all of z. It reads the input under the tiles that overlap it (at most one
tile of halo per side, in y and in x) and writes its finished voxels into ``out`` (a RAM array, a
memory map from :func:`scratch_array`, or any object that takes ``out[:, y0:y1, x0:x1] = block``).
:func:`plan_blocks` sizes the blocks from a RAM budget (``seg_band_ram_gb`` / ``BFS_SEG_BAND_RAM_GB``,
else a quarter of the available RAM). Bands of y come first. x is split only when a single tile row
of y at full width exceeds the budget. Host RAM is the input, ``out`` and one block.

Why every output voxel is bit-identical to Cellpose's whole-volume ``run_3D``:

1. Every plane is padded with ``transforms.get_pad_yx`` and tiled on the grid ``make_tiles``
   builds for the WHOLE padded plane, so each tile holds exactly Cellpose's pixels (zero padding,
   cast to float32 the same way) and gets Cellpose's network input.
2. ``average_tiles`` adds each pixel's covering tiles in raster order (float64 taper products,
   rounded into a float32 sum) and divides by their summed float64 taper. A pixel only ever
   sees the tiles that cover it, so calling ``average_tiles`` (Cellpose's own function) on just
   the tiles that overlap the block, in the same order and with the same tile shape (hence the same
   taper), reproduces the block's voxels bit for bit. Per pass:

   * YX planes (one per z; rows y, columns x): the tile rows overlapping ``[y0, y1)`` times the tile
     columns overlapping ``[x0, x1)``.
   * ZY planes (one per y; rows z, columns x): only the block's y planes; all tile rows, the tile
     columns overlapping ``[x0, x1)``.
   * ZX planes (one per x; rows z, columns y): only the block's x planes; all tile rows, the tile
     columns overlapping ``[y0, y1)``.
3. Each voxel of ``yf`` starts at 0.0 and gets the YX, then the ZY, then the ZX output added in
   float32, as in ``run_3D`` (the three passes run in that order inside each block).
4. ``_run_net``'s anisotropy resize of the input and its resample of ``yf`` back to ``Lz`` are
   ``resize_image`` calls along z, one cv2 call per WHOLE y-plane. A band of y rows is therefore
   resized as the whole volume is. x is never cut inside a cv2 call: an x-block resizes each input
   y-plane at full width and keeps its columns, and a band split in x is staged at the network's z
   (on disk, :func:`choose_scratch`) and resampled one full y-plane at a time.
5. A tile's network output must not depend on the rest of its batch beyond what ``batch_policy``
   reproduces. Cellpose batches all tiles of ``batch_size // ntiles`` consecutive planes, and a block
   runs only some of them:

   * ``"pack"``: full batches of the block's own tiles. Exact for a batch-invariant network.
   * ``"same_size"`` (default): each tile runs in a batch of the size Cellpose ran it in. Batches
     of the full ``batch_size`` are refilled with the block's own tiles. A smaller Cellpose batch
     (the end of a pass, a plane's remainder chunk) keeps every tile in its slot, padded with zero
     tiles. Exact when the output depends on the batch size and, at sizes other than
     ``batch_size``, on the slot, but not on the mates. That is what TensorRT FP16 showed on the
     lattice (work/segband/PROGRESS.md). It costs about what ``pack`` costs.
   * ``"same_slot"``: every tile keeps its slot. This costs about one forward per Cellpose batch per block.

   No policy can reproduce a network whose output for one tile depends on its batch-mates' values.

Cost: a cut re-runs the straddling tile row (y cut: YX and ZX passes) or tile column (x cut: YX
and ZY passes). Cuts at tile starts (:func:`tile_aligned_bands`, :func:`plan_blocks`) re-run exactly one.

Guard: the Cellpose functions mirrored or relied on here are pinned by version and sha256
(:data:`MIRRORED_SOURCES`). On any mismatch, or an option outside what is reproduced
(``augment``, a ``tile_overlap`` outside [0.05, 0.5]), Cellpose's own ``run_3D`` / ``_run_net`` runs
instead, with a WARNING. The pipeline switch is the ``band`` token of ``seg_memfix`` /
``BFS_SEG_MEMFIX`` (:mod:`bfs2.segmentation.memfix`); off by default.
"""

from __future__ import annotations

import ast
import errno
import functools
import hashlib
import importlib.util
import logging
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
import uuid
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np

from bfs2.segmentation import memfix
from bfs2.utils.wsl import is_wsl

logger = logging.getLogger(__name__)

CELLPOSE_VERSION = "4.2.1.1"
BAND_TOKEN = "band"
#: RAM budget in GiB for one block's working set (and for keeping ``yf`` in RAM); default: a
#: quarter of the available RAM, at least 1 GiB.
BAND_RAM_ENV = memfix.SETTINGS["band_ram_gb"][0]
#: Where a disk-backed ``yf`` lives: a directory, ``ram``, or unset (auto: :func:`choose_scratch`).
BAND_DIR_ENV = memfix.SETTINGS["band_dir"][0]
#: Explicit override of the budget plan: full-width bands of this many y tile rows.
BAND_TILE_ROWS_ENV = "BFS_SEG_BAND_TILE_ROWS"
#: ``same_size`` (default), ``pack`` or ``same_slot``; see the module docstring.
BAND_BATCH_ENV = "BFS_SEG_BAND_BATCH"
DEFAULT_BAND_TILE_ROWS = 4
BATCH_POLICIES = ("pack", "same_size", "same_slot")
RAM_BUDGET_FRACTION = 0.25
MIN_RAM_BUDGET = 1 << 30
DISK_HEADROOM = 1.2  # a scratch directory needs this much more free space than the file
SLOW_FILESYSTEMS = frozenset({"9p", "v9fs", "drvfs"})  # WSL's Windows-drive mounts: 0.1-0.3 GB/s
_FILE_ATTRIBUTE_COMPRESSED = 0x800

# sha256 of each Cellpose function's source (def line to last body line), cellpose 4.2.1.1.
# Mirrored here: core.run_3D, core.run_net (tile batching, crop), transforms.make_tiles (tile grid),
# models.CellposeModel._run_net (3-D branch). Called and relied on: core._forward, transforms.
# average_tiles / _taper_mask (per-pixel accumulation), get_pad_yx, resize_image_3d / resize_image /
# resize_safe (one cv2 call per y-plane).
MIRRORED_SOURCES: dict[str, str] = {
    "core._forward": "6efb255584f0176ec3fcc226eb0a05519c888a421df2be3292485285def972c1",
    "core.run_net": "9c1d21d398f2dc49f6308e184b818cc972949dd5db6528c23c409d6a48230163",
    "core.run_3D": "e80c3b82a39fa9b7e8b5da58b37c5c271eb0d3b2e41094a49c525db8fcef66ff",
    "transforms._taper_mask": "df2d0cd917f349b912f7b430731b31d581e0f4d37c85985372c7237da6da4732",
    "transforms.average_tiles": "24b66a83ff5a57b984eef73e94aaf2113626d7ccfbbc74344dab18c808e7c7de",
    "transforms.make_tiles": "4e3d50cbcf7fa24843186627dd06382e295b0f0977c810e208ca68ece7f61d48",
    "transforms.get_pad_yx": "28344e7a48ab516d9ef8219319a5b4998ea5dc01d8d6eaaabce9b2a8aae0d6cb",
    "transforms.resize_safe": "5f32cbe297a111677e536b240afa04fc9d83f6b55e48e63ddc842c64d97fddc9",
    "transforms.resize_image": "e6076b793ebbe3c56697129af11d9563fbf62af706df08cbc10662b8d62aaad5",
    "transforms.resize_image_3d": "9c1647468129760a33210416b0aa0063ad4373083740ed81e54181ad4ce0f57a",
    "models.CellposeModel._run_net": "995f40fcafc070a1205407f3411cb64861fca12bb5987712528867de56d5ebdb",
}

# run_3D's channel bookkeeping: pass p adds the network's flow channels 0 and 1 into these yf channels
# (cp[p] in run_3D); the cell probability (last channel) always goes to yf channel 3.
_FLOW_DEST = ((1, 2), (0, 2), (0, 1))

Range = tuple[int, int]
#: One y band and the x ranges it is split into.
Block = tuple[Range, tuple[Range, ...]]


# --------------------------------------------------------------------------------------------------
# Guard
# --------------------------------------------------------------------------------------------------


def _cellpose_dir() -> Path | None:
    spec = importlib.util.find_spec("cellpose")
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations)))


def cellpose_source_hashes() -> dict[str, str]:
    """sha256 of each pinned function's source text, read from the installed files (no import).

    Cached per file state (path, mtime, size): parsing the three modules costs a few MB of
    transient memory, which a per-segmentation check would otherwise pay every time.
    """
    root = _cellpose_dir()
    if root is None:
        return {}
    modules = sorted({name.split(".")[0] for name in MIRRORED_SOURCES})
    stamp = tuple((str(root / f"{m}.py"), *_stat(root / f"{m}.py")) for m in modules)
    return dict(_hashes(stamp, tuple(MIRRORED_SOURCES)))


def _stat(path: Path) -> tuple[int, int]:
    try:
        st = path.stat()
    except OSError:
        return -1, -1
    return st.st_mtime_ns, st.st_size


@functools.lru_cache(maxsize=4)
def _hashes(stamp: tuple[tuple[str, int, int], ...], names: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    files = {Path(path).stem: Path(path) for path, *_ in stamp}
    out: list[tuple[str, str]] = []
    lines: dict[str, list[str]] = {}
    trees: dict[str, ast.Module] = {}
    for name in names:
        module, *path = name.split(".")
        if module not in lines:
            text = files[module].read_text(encoding="utf-8")
            lines[module] = text.splitlines()
            trees[module] = ast.parse(text)
        node: ast.AST | None = trees[module]
        for part in path:
            body = getattr(node, "body", [])
            node = next(
                (n for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part),
                None,
            )
        if isinstance(node, ast.FunctionDef) and node.end_lineno is not None:
            src = "\n".join(lines[module][node.lineno - 1 : node.end_lineno])
            out.append((name, hashlib.sha256(src.encode("utf-8")).hexdigest()))
    return tuple(out)


def cellpose_internals_changed() -> list[str]:
    """What differs from the Cellpose this module reproduces; empty when it matches."""
    try:
        installed = _dist_version("cellpose")
    except PackageNotFoundError:
        return ["cellpose is not installed"]
    problems = [] if installed == CELLPOSE_VERSION else [f"cellpose {installed} (expected {CELLPOSE_VERSION})"]
    try:
        hashes = cellpose_source_hashes()
    except (OSError, UnicodeDecodeError, SyntaxError) as exc:  # no .py sources, or unreadable ones
        return [*problems, f"Cellpose source unreadable ({type(exc).__name__}: {exc})"]
    problems += [f"{name} changed" for name, digest in MIRRORED_SOURCES.items() if hashes.get(name) != digest]
    return problems


def _unreproduced(augment: bool, tile_overlap: float, batch_policy: str) -> list[str]:
    problems = cellpose_internals_changed()
    if augment:
        problems.append("augment=True (tile flips are not reproduced; BFS never augments)")
    if not 0.05 <= tile_overlap <= 0.5:
        # run_net counts tiles with the raw overlap and make_tiles with it clamped to [0.05, 0.5]
        problems.append(f"tile_overlap={tile_overlap} outside [0.05, 0.5]")
    if batch_policy not in BATCH_POLICIES:
        problems.append(f"batch_policy={batch_policy!r} (expected one of {BATCH_POLICIES})")
    return problems


def requested() -> bool:
    """The ``band`` token of ``seg_memfix`` / ``BFS_SEG_MEMFIX`` is in force."""
    return memfix.enabled(BAND_TOKEN)


# --------------------------------------------------------------------------------------------------
# Tile grids and block geometry
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Axis:
    """One plane axis: data length, zeros before the data, padded length and Cellpose's tile starts."""

    n: int
    pad: int
    length: int
    starts: tuple[int, ...]
    bsize: int

    def covering(self, lo: int, hi: int) -> Range:
        """Tile index range ``[first, last + 1)`` of the tiles overlapping data rows ``[lo, hi)``."""
        lo, hi = lo + self.pad, hi + self.pad
        idx = [j for j, s in enumerate(self.starts) if s < hi and s + self.bsize > lo]
        return idx[0], idx[-1] + 1

    def data_rows(self, sel: Range) -> Range:
        """The data rows under tiles ``sel`` (padding excluded)."""
        return max(self.starts[sel[0]] - self.pad, 0), min(self.starts[sel[1] - 1] + self.bsize - self.pad, self.n)

    @property
    def all(self) -> Range:
        return 0, len(self.starts)


def _tile_starts(length: int, bsize: int, tile_overlap: float) -> tuple[int, ...]:
    """``transforms.make_tiles(augment=False)``'s tile starts along an axis of padded length ``length``."""
    tile_overlap = min(0.5, max(0.05, tile_overlap))
    size = min(bsize, length)
    n = 1 if length <= bsize else int(np.ceil((1.0 + 2 * tile_overlap) * length / bsize))
    return tuple(int(s) for s in np.linspace(0, length - size, n).astype(int))


def _plane_axes(a: int, b: int, bsize: int, tile_overlap: float) -> tuple[_Axis, _Axis]:
    """Row and column axes of an ``(a, b)`` plane, padded as ``run_net`` pads it."""
    from cellpose import transforms

    pa1, pa2, pb1, pb2 = transforms.get_pad_yx(a, b, min_size=(bsize, bsize))
    la, lb = a + pa1 + pa2, b + pb1 + pb2
    if min(la, lb) < bsize:  # get_pad_yx(min_size=bsize) never pads below a tile
        raise AssertionError(f"padded plane {(la, lb)} smaller than the tile {bsize}")
    return (
        _Axis(a, pa1, la, _tile_starts(la, bsize, tile_overlap), bsize),
        _Axis(b, pb1, lb, _tile_starts(lb, bsize, tile_overlap), bsize),
    )


@dataclass(frozen=True)
class _Grids:
    """The three passes' plane axes: YX planes (rows y, cols x), ZY (rows z, cols x), ZX (rows z, cols y)."""

    yx: tuple[_Axis, _Axis]
    zy: tuple[_Axis, _Axis]
    zx: tuple[_Axis, _Axis]

    @classmethod
    def of(cls, Lz: int, Ly: int, Lx: int, bsize: int, tile_overlap: float) -> _Grids:
        return cls(
            _plane_axes(Ly, Lx, bsize, tile_overlap),
            _plane_axes(Lz, Lx, bsize, tile_overlap),
            _plane_axes(Lz, Ly, bsize, tile_overlap),
        )


@dataclass(frozen=True)
class _Geometry:
    """A block's tile selections per pass and its input halo (data coordinates)."""

    yx_rows: Range  # YX tile rows overlapping [y0, y1)
    yx_cols: Range  # YX tile columns overlapping [x0, x1)
    zy_cols: Range  # ZY tile columns overlapping [x0, x1)
    zx_cols: Range  # ZX tile columns overlapping [y0, y1)
    hy: Range  # input rows under every selected tile
    hx: Range  # input columns under every selected tile


def _geometry(y: Range, x: Range, g: _Grids) -> _Geometry:
    yx_rows, zx_cols = g.yx[0].covering(*y), g.zx[1].covering(*y)
    yx_cols, zy_cols = g.yx[1].covering(*x), g.zy[1].covering(*x)
    ry, rzx = g.yx[0].data_rows(yx_rows), g.zx[1].data_rows(zx_cols)
    cx, czy = g.yx[1].data_rows(yx_cols), g.zy[1].data_rows(zy_cols)
    return _Geometry(
        yx_rows,
        yx_cols,
        zy_cols,
        zx_cols,
        (min(ry[0], rzx[0]), max(ry[1], rzx[1])),
        (min(cx[0], czy[0]), max(cx[1], czy[1])),
    )


def _aligned_ranges(axis: _Axis, k: int) -> list[Range]:
    """Ranges of ``k`` tiles each along ``axis``, cut at tile starts (each cut re-runs one tile)."""
    cuts = sorted({s - axis.pad for s in axis.starts[k::k] if 0 < s - axis.pad < axis.n})
    edges = [0, *cuts, axis.n]
    return list(zip(edges[:-1], edges[1:], strict=True))


def tile_aligned_bands(
    Ly: int, Lx: int, bsize: int, tile_overlap: float = 0.1, tile_rows: int = DEFAULT_BAND_TILE_ROWS
) -> list[Range]:
    """Bands of ``tile_rows`` y tile rows each, cut at tile starts.

    A cut at a tile start makes exactly one tile row (the one before it) run for both bands, so the
    YX and ZX passes run ``ny + n_bands - 1`` tile rows instead of ``ny``.
    """
    if tile_rows < 1:
        raise ValueError(f"tile_rows must be >= 1, got {tile_rows}")
    return _aligned_ranges(_plane_axes(Ly, Lx, bsize, tile_overlap)[0], tile_rows)


def _check_ranges(ranges: Sequence[Range], n: int, what: str) -> tuple[Range, ...]:
    out = tuple((int(a), int(b)) for a, b in ranges)
    ok = bool(out) and out[0][0] == 0 and out[-1][1] == n and all(a < b for a, b in out)
    if not ok or any(p[1] != q[0] for p, q in zip(out[:-1], out[1:], strict=True)):
        raise ValueError(f"{what} must tile [0, {n}) in order, contiguous, with no empty range; got {list(out)}")
    return out


def _bands(n: int, rows: int | None, ranges: Sequence[Range] | None, what: str = "bands") -> tuple[Range, ...]:
    if ranges is not None:
        return _check_ranges(ranges, n, what)
    if rows is None or rows >= n:
        return ((0, n),)
    if rows < 1:
        raise ValueError(f"{what}: the range size must be >= 1, got {rows}")
    return tuple((a, min(a + rows, n)) for a in range(0, n, rows))


def _plan(
    Ly: int,
    Lx: int,
    *,
    band_rows: int | None = None,
    bands: Sequence[Range] | None = None,
    block_cols: int | None = None,
    x_blocks: Sequence[Range] | None = None,
    blocks: Sequence[tuple[Range, Sequence[Range]]] | None = None,
) -> list[Block]:
    """An explicit block layout: ``blocks`` (per band its own x ranges), or bands x one x split for all."""
    if blocks is not None:
        ys = _check_ranges([b for b, _ in blocks], Ly, "bands")
        return [(y, _check_ranges(xs, Lx, f"x ranges of band {y}")) for y, (_, xs) in zip(ys, blocks, strict=True)]
    xs = _bands(Lx, block_cols, x_blocks, "x ranges")
    return [(y, xs) for y in _bands(Ly, band_rows, bands)]


def band_ram_budget() -> int:
    """Bytes one block may use: ``seg_band_ram_gb`` (``$BFS_SEG_BAND_RAM_GB`` wins), else a quarter of the
    available RAM (>= 1 GiB)."""
    gb = memfix.parse_ram_gb(memfix.setting("band_ram_gb"))
    if gb is not None:
        return max(1, int(gb * 2**30))
    import psutil

    return max(MIN_RAM_BUDGET, int(RAM_BUDGET_FRACTION * psutil.virtual_memory().available))


def _block_bytes(
    y: Range, x: Range, geo: _Geometry, g: _Grids, *, nchan: int, batch_size: int, z_out: int | None, resized: bool
) -> int:
    """Upper estimate of one block's host working set (numpy buffers; ``out`` and the input x excluded)."""
    Lz, Lx, b = g.zy[0].n, g.yx[1].n, g.yx[0].bsize
    n, m = y[1] - y[0], x[1] - x[0]
    block_in = Lz * (geo.hy[1] - geo.hy[0]) * (geo.hx[1] - geo.hx[0]) * nchan * 4
    total = block_in * (3 if resized else 1) + (3 * Lz * Lx * nchan * 4 if resized and m < Lx else 0)
    total += Lz * n * m * 16  # the block's yf
    if z_out is not None:  # resample: the band at once (one x range) or one full y-plane at a time
        total += 2 * z_out * n * m * 16 if m == Lx else Lz * Lx * 16 + 2 * z_out * Lx * 16

    def span(axis: _Axis, sel: Range) -> int:
        return axis.starts[sel[1] - 1] + b - axis.starts[sel[0]]

    planes = [
        (span(g.yx[0], geo.yx_rows) * span(g.yx[1], geo.yx_cols), (geo.yx_rows[1] - geo.yx_rows[0]) * (geo.yx_cols[1] - geo.yx_cols[0])),
        (g.zy[0].length * span(g.zy[1], geo.zy_cols), len(g.zy[0].starts) * (geo.zy_cols[1] - geo.zy_cols[0])),
        (g.zx[0].length * span(g.zx[1], geo.zx_cols), len(g.zx[0].starts) * (geo.zx_cols[1] - geo.zx_cols[0])),
    ]  # fmt: skip
    area = max(a for a, _ in planes)
    tiles = max(t for _, t in planes)
    total += 2 * area * (4 * nchan + 3 * 4 + 8 + 8)  # sub-plane, average_tiles output and weights, taper temps
    total += (batch_size + tiles) * 3 * b * b * 4  # tile outputs of the planes in flight
    total += batch_size * b * b * (4 * nchan + 3 * 4)  # batch buffer + its forward's output
    return total


def plan_blocks(
    shape: tuple[int, ...],
    *,
    bsize: int,
    tile_overlap: float = 0.1,
    batch_size: int = 8,
    budget: int,
    z_out: int | None = None,
    resized: bool = False,
) -> tuple[list[Block], dict[str, Any]]:
    """The fewest tile-aligned cuts whose largest block fits ``budget`` bytes.

    Full-width bands of as many y tile rows as fit; if one tile row at full width is too much, one
    tile row per band and as many x tile columns per block as fit. One tile by one tile is the floor
    (reported, and used, when even that exceeds the budget).
    """
    Lz, Ly, Lx, nchan = shape
    g = _Grids.of(Lz, Ly, Lx, bsize, tile_overlap)
    kw: dict[str, Any] = {"nchan": nchan, "batch_size": batch_size, "z_out": z_out, "resized": resized}

    def worst(plan: list[Block]) -> int:
        return max(_block_bytes(y, x, _geometry(y, x, g), g, **kw) for y, xs in plan for x in xs)

    full = ((0, Lx),)
    plan: list[Block] = []
    for k in range(len(g.yx[0].starts), 0, -1):
        plan = [(y, full) for y in _aligned_ranges(g.yx[0], k)]
        est = worst(plan)
        if est <= budget:
            return plan, {"tile_rows": k, "tile_cols": len(g.yx[1].starts), "est_bytes": est, "budget": budget}
    rows = _aligned_ranges(g.yx[0], 1)
    for k in range(len(g.yx[1].starts) - 1, 0, -1):
        xs = tuple(_aligned_ranges(g.yx[1], k))
        plan = [(y, xs) for y in rows]
        est = worst(plan)
        if est <= budget or k == 1:
            if est > budget:
                logger.warning(
                    f"Band-streamed run_3D: even one tile x one tile ({est / 2**30:.2f} GiB per block) exceeds the "
                    f"{budget / 2**30:.2f} GiB budget; using it anyway. Raise {BAND_RAM_ENV} or free memory."
                )
            return plan, {"tile_rows": 1, "tile_cols": k, "est_bytes": est, "budget": budget}
    est = worst(plan)  # a single x tile column: one tile row per band is all that can be cut
    if est > budget:
        logger.warning(
            f"Band-streamed run_3D: one tile row ({est / 2**30:.2f} GiB) exceeds the {budget / 2**30:.2f} GiB budget."
        )
    return plan, {"tile_rows": 1, "tile_cols": 1, "est_bytes": est, "budget": budget}


# --------------------------------------------------------------------------------------------------
# Batching
# --------------------------------------------------------------------------------------------------


def cellpose_batch_of(
    plane: int, tile: int, n_planes: int, ntiles: int, batch_size: int
) -> tuple[int, int, tuple[int, int]]:
    """``(size, slot, batch id)`` of tile ``tile`` (raster index) of plane ``plane`` in ``core.run_net``.

    ``run_net`` stacks the tiles of ``max(1, batch_size // ntiles)`` consecutive planes and runs them
    in chunks of ``batch_size``.
    """
    nimgs = max(1, batch_size // ntiles)
    k = plane // nimgs
    rows = ntiles * (min(n_planes, (k + 1) * nimgs) - k * nimgs)
    r = (plane - k * nimgs) * ntiles + tile
    j = (r // batch_size) * batch_size
    return min(batch_size, rows - j), r - j, (k, r // batch_size)


class _PlaneJob:
    """Collects one plane's tile outputs and hands them to ``finish`` once all have arrived."""

    __slots__ = ("finish", "left", "n", "y")

    def __init__(self, n: int, finish: Callable[[np.ndarray], None]):
        self.n = n
        self.left = n
        self.finish = finish
        self.y: np.ndarray | None = None

    def put(self, i: int, out: np.ndarray) -> None:
        if self.y is None:
            self.y = np.empty((self.n, *out.shape), np.float32)
        self.y[i] = out
        self.left -= 1
        if self.left == 0:
            y, self.y = self.y, None
            self.finish(y)


class _Batcher:
    """Runs tiles through the network in batches shaped by ``policy`` (see the module docstring)."""

    def __init__(self, net: Any, batch_size: int, policy: str, nchan: int, bsize: int, stats: dict[str, int]):
        self.net = net
        self.batch_size = batch_size
        self.policy = policy
        self.buf = np.zeros((batch_size, nchan, bsize, bsize), np.float32)
        self.pending: list[tuple[_PlaneJob, int, int]] = []
        self.key: object = None
        self.cap = batch_size
        self.slotted = False
        self.stats = stats

    def add(self, tile: np.ndarray, job: _PlaneJob, i: int, size: int, slot: int, batch_id: tuple[int, int]) -> None:
        key: object
        if self.policy == "pack":
            key, cap, slotted = None, self.batch_size, False
        elif self.policy == "same_size" and size == self.batch_size:
            key, cap, slotted = size, size, False  # a full batch: refilled with this block's tiles
        else:  # same_slot, or a smaller Cellpose batch under same_size: Cellpose's batch, slot for slot
            key, cap, slotted = batch_id, size, True
        if self.pending and (key != self.key or len(self.pending) >= self.cap):
            self.flush()
        self.key, self.cap, self.slotted = key, cap, slotted
        s = slot if slotted else len(self.pending)
        self.buf[s] = tile
        self.pending.append((job, i, s))

    def flush(self) -> None:
        if not self.pending:
            return
        from cellpose import core

        n = len(self.pending) if self.policy == "pack" else self.cap
        used = {s for _, _, s in self.pending}
        for s in range(n):
            if s not in used:
                self.buf[s] = 0.0
        y, _style = core._forward(self.net, self.buf[:n])
        self.stats["forwards"] += 1
        self.stats["slotted_forwards"] += int(self.slotted)
        self.stats["tiles"] += len(self.pending)
        self.stats["padding_tiles"] += n - len(self.pending)
        pending, self.pending = self.pending, []
        for job, i, s in pending:
            job.put(i, y[s])


# --------------------------------------------------------------------------------------------------
# Input blocks
# --------------------------------------------------------------------------------------------------


class _ArrayRows:
    """The network input as given: blocks are slices of it (views of an array or a memory map)."""

    def __init__(self, x: np.ndarray):
        self.x = x
        self.shape: tuple[int, ...] = tuple(x.shape)

    def block(self, y: Range, x: Range) -> np.ndarray:
        return self.x[:, y[0] : y[1], x[0] : x[1]]


class _ZResizedRows:
    """``transforms.resize_image_3d(x, (Lz_new, Ly, Lx))``, computed for the requested block only.

    ``resize_image_3d`` resizes along z with one cv2 call per WHOLE y-plane, so a band of y rows is
    resized at once and an x range is cut out of each full-width resized y-plane: never a cv2 call on
    a partial plane.
    """

    def __init__(self, x: np.ndarray, Lz_new: int):
        self.x = x
        self.shape = (Lz_new, *x.shape[1:])

    def block(self, y: Range, x: Range) -> np.ndarray:
        from cellpose import transforms

        Lz_new, Lx = self.shape[0], self.x.shape[2]
        if x == (0, Lx):
            return transforms.resize_image_3d(self.x[:, y[0] : y[1]], (Lz_new, y[1] - y[0], Lx), no_channels=False)
        out = np.empty((Lz_new, y[1] - y[0], x[1] - x[0], self.x.shape[3]), self.x.dtype)
        for j in range(y[1] - y[0]):
            plane = transforms.resize_image_3d(self.x[:, y[0] + j : y[0] + j + 1], (Lz_new, 1, Lx), no_channels=False)
            out[:, j] = plane[:, 0, x[0] : x[1]]
        return out


# --------------------------------------------------------------------------------------------------
# Scratch location for a disk-backed yf
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ScratchChoice:
    """Where ``yf`` goes: a directory for :func:`scratch_array`, or RAM (``directory is None``)."""

    directory: Path | None
    reason: str
    warn: bool = False


def _platform() -> str:
    """``win32``, ``wsl`` or ``linux`` (any other POSIX counts as linux)."""
    if sys.platform == "win32":
        return "win32"
    return "wsl" if is_wsl() else "linux"


def _existing(path: Path) -> Path:
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def _free_bytes(path: Path) -> int:
    try:
        return int(shutil.disk_usage(_existing(path)).free)
    except OSError:
        return 0


def _mounts() -> list[tuple[str, str]]:
    """(mount point, filesystem type) from /proc/self/mounts."""
    try:
        text = Path("/proc/self/mounts").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            out.append((parts[1].replace("\\040", " "), parts[2]))
    return out


def _fs_type(path: Path) -> str:
    """Filesystem type of the mount that holds ``path`` (longest mount-point prefix)."""
    target = str(_existing(path).resolve())
    best, fs = "", ""
    for mount, kind in _mounts():
        if (target == mount or target.startswith(mount.rstrip("/") + "/")) and len(mount) >= len(best):
            best, fs = mount, kind
    return fs


def _wsl_drives() -> list[Path]:
    """WSL's Windows drives (``/mnt/<letter>``, 9p/drvfs)."""
    return [Path(m) for m, kind in _mounts() if re.fullmatch(r"/mnt/[a-z]", m) and kind in SLOW_FILESYSTEMS]


def _local_cache_dir() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "bfs2" / "band"


def _windows_drives() -> list[str]:  # pragma: no cover - Windows only (ctypes.windll)
    """Roots (``"C:\\\\"``) of fixed local NTFS drives."""
    import ctypes

    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    roots = []
    mask = kernel32.GetLogicalDrives()
    for i in range(26):
        if not mask & (1 << i):
            continue
        root = f"{chr(65 + i)}:\\"
        if kernel32.GetDriveTypeW(root) != 3:  # DRIVE_FIXED
            continue
        fs = ctypes.create_unicode_buffer(32)
        if kernel32.GetVolumeInformationW(root, None, 0, None, None, None, fs, 32) and fs.value == "NTFS":
            roots.append(root)
    return roots


def _is_compressed(path: Path) -> bool:
    """NTFS compression on ``path`` (or the existing ancestor whose attribute a new file would inherit)."""
    attrs = getattr(os.stat(_existing(path)), "st_file_attributes", 0)
    return bool(attrs & _FILE_ATTRIBUTE_COMPRESSED)


def _gib(n: int) -> str:
    return f"{n / 2**30:.2f} GiB"


def choose_scratch(
    nbytes: int, ram_budget: int, *, prefer_dir: str | os.PathLike[str] | None = None, ram_setting: bool = True
) -> ScratchChoice:
    """Where a ``yf`` of ``nbytes`` should live.

    ``seg_band_dir`` (``$BFS_SEG_BAND_DIR`` wins over it) decides when set: a directory, or ``ram``
    (ignored with ``ram_setting=False``, for the x-split band's stage, which by construction did not
    fit the RAM budget). Otherwise:

    * Linux / WSL: a directory on the local Linux filesystem (``$XDG_CACHE_HOME/bfs2/band``, then the
      temp directory), never a WSL Windows-drive mount (9p/drvfs). If none has
      ``nbytes x 1.2`` free: RAM if ``nbytes`` fits ``ram_budget``. Otherwise, in WSL, the
      ``/mnt/<drive>`` with the most free space, with a WARNING.
    * Windows: a fixed, uncompressed NTFS directory. That is ``prefer_dir``'s drive (the output
      directory) or the temp directory first, then the local drive with the most free space. Failing
      those, RAM.

    When nothing fits, RAM again, with a WARNING.
    """
    setting = memfix.setting("band_dir")
    if setting.lower() == "ram":
        if ram_setting:
            return ScratchChoice(None, f"{BAND_DIR_ENV}=ram")
    elif setting:
        return ScratchChoice(Path(setting), f"{BAND_DIR_ENV}={setting}")
    need = int(nbytes * DISK_HEADROOM)
    fits_ram = nbytes <= ram_budget
    if _platform() == "win32":
        return _choose_windows(nbytes, need, fits_ram, prefer_dir)
    return _choose_posix(nbytes, need, fits_ram, wsl=_platform() == "wsl")


def _choose_posix(nbytes: int, need: int, fits_ram: bool, *, wsl: bool) -> ScratchChoice:
    skipped = []
    for d in (_local_cache_dir(), Path(tempfile.gettempdir()) / "bfs2_band"):
        fs = _fs_type(d)
        if fs in SLOW_FILESYSTEMS or (wsl and str(_existing(d)).startswith("/mnt/")):
            skipped.append(f"{d} is on {fs or 'a Windows drive'}")
            continue
        free = _free_bytes(d)
        if free >= need:
            why = f"local filesystem {fs or '?'} with {_gib(free)} free for {_gib(nbytes)}"
            return ScratchChoice(d, f"{why} (skipped: {'; '.join(skipped)})" if skipped else why)
        skipped.append(f"{d}: {_gib(free)} free < {_gib(need)}")
    if fits_ram:
        return ScratchChoice(None, f"no local disk room ({'; '.join(skipped)}); yf fits the RAM budget")
    if wsl:
        drives = sorted(_wsl_drives(), key=_free_bytes, reverse=True)
        if drives and _free_bytes(drives[0]) >= need:
            return ScratchChoice(
                drives[0] / "bfs2_scratch" / "band",
                f"no local Linux disk has {_gib(need)} free ({'; '.join(skipped)}) and yf exceeds the RAM budget: "
                f"using the Windows drive {drives[0]} through WSL's 9p mount (0.1-0.3 GB/s, slow). Run BFS natively "
                "on Windows for speed, or free local disk space.",
                warn=True,
            )
    return ScratchChoice(
        None, f"no disk has {_gib(need)} free ({'; '.join(skipped)}); keeping yf in RAM over the budget", warn=True
    )


def _choose_windows(nbytes: int, need: int, fits_ram: bool, prefer_dir: str | os.PathLike[str] | None) -> ScratchChoice:
    roots = {r.upper() for r in _windows_drives()}

    def drive(p: Path) -> str:
        return (PureWindowsPath(p).drive + "\\").upper()

    first = [Path(prefer_dir) / ".bfs2_band"] if prefer_dir else []
    first.append(Path(tempfile.gettempdir()) / "bfs2_band")
    others = sorted(
        (Path(r) / "bfs2_scratch" / "band" for r in roots if r not in {drive(p) for p in first}),
        key=_free_bytes,
        reverse=True,
    )
    skipped = []
    for d in [*first, *others]:
        if drive(d) not in roots:
            skipped.append(f"{d} is not on a fixed NTFS drive")
        elif _is_compressed(d):
            skipped.append(f"{d} is NTFS-compressed")
        elif (free := _free_bytes(d)) < need:
            skipped.append(f"{d}: {_gib(free)} free < {_gib(need)}")
        else:
            why = f"local NTFS drive {drive(d)} with {_gib(free)} free for {_gib(nbytes)}"
            return ScratchChoice(d, f"{why} (skipped: {'; '.join(skipped)})" if skipped else why)
    if fits_ram:
        return ScratchChoice(None, f"no local drive has room ({'; '.join(skipped)}); yf fits the RAM budget")
    return ScratchChoice(
        None, f"no drive has {_gib(need)} free ({'; '.join(skipped)}); keeping yf in RAM over the budget", warn=True
    )


def _unlink_quietly(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def reserve_file_space(fd: int, nbytes: int) -> bool:
    """Allocate the first ``nbytes`` of the file behind ``fd`` now (Linux ``fallocate``), so that a full disk raises
    ENOSPC here rather than SIGBUS at the first write through a memory map of a sparse file.

    Returns False where nothing is reserved (not Linux, or a filesystem without fallocate: the file stays
    sparse); raises OSError (ENOSPC / EDQUOT) when the space is not there.
    """
    if not sys.platform.startswith("linux") or nbytes <= 0:
        return False
    import ctypes

    fallocate = ctypes.CDLL(None, use_errno=True).fallocate
    fallocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64]
    fallocate.restype = ctypes.c_int
    if fallocate(fd, 0, 0, nbytes) == 0:
        return True
    err = ctypes.get_errno()
    if err in (errno.ENOSPC, errno.EDQUOT):
        raise OSError(err, f"{os.strerror(err)}: cannot reserve {_gib(nbytes)} of scratch")
    return False


def scratch_array(
    shape: tuple[int, ...],
    directory: str | os.PathLike[str],
    dtype: Any = np.float32,
    *,
    reserve: bool = False,
    cache_resident: bool = True,
) -> np.memmap:
    """A zero-filled memory map (float32 unless ``dtype`` says otherwise) in a temporary file under ``directory``,
    deleted with the map.

    Windows: delete-on-close and, with ``cache_resident``, short-lived (FILE_ATTRIBUTE_TEMPORARY) flags, so the
    file disappears when the last view is released, or when the process dies. Short-lived files are kept in
    memory rather than written: right for the band path's yf, wrong for a scratch larger than RAM (its dirty
    pages are never written, so memory runs out). Linux: an anonymous temporary file (``O_TMPFILE``, or created
    and unlinked at once), likewise. A filesystem that refuses both gets a named file, removed when the map is
    collected (or at exit). ``reserve``: allocate the file's blocks first (:func:`reserve_file_space`), so a full
    disk raises OSError here.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    if os.name == "nt":  # pragma: no cover - Windows only
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL
        for flag in ("O_BINARY", "O_NOINHERIT", "O_TEMPORARY", *(("O_SHORT_LIVED",) if cache_resident else ())):
            flags |= getattr(os, flag, 0)
        fd = os.open(directory / f"bfs_band_yf_{uuid.uuid4().hex}.tmp", flags, 0o600)
        with os.fdopen(fd, "w+b") as f:
            return np.memmap(f, dtype=dtype, mode="w+", shape=shape)
    try:
        with tempfile.TemporaryFile(dir=directory, prefix="bfs_band_yf_") as f:
            if reserve:
                reserve_file_space(f.fileno(), nbytes)
            return np.memmap(f, dtype=dtype, mode="w+", shape=shape)
    except OSError as e:
        if e.errno in (errno.ENOSPC, errno.EDQUOT):
            raise
        fd, name = tempfile.mkstemp(dir=directory, prefix="bfs_band_yf_")
        try:
            with os.fdopen(fd, "w+b") as f:
                if reserve:
                    reserve_file_space(f.fileno(), nbytes)
                arr = np.memmap(f, dtype=dtype, mode="w+", shape=shape)
        except BaseException:
            _unlink_quietly(name)
            raise
        # numpy's private mmap handle (not in its stubs): it is freed only after every view of the map is
        weakref.finalize(getattr(arr, "_mmap"), _unlink_quietly, name)  # noqa: B009
        return arr


def _store(shape: tuple[int, ...], ram_budget: int, prefer_dir: Any, what: str, *, ram_setting: bool = True) -> Any:
    nbytes = int(np.prod(shape)) * 4
    choice = choose_scratch(nbytes, ram_budget, prefer_dir=prefer_dir, ram_setting=ram_setting)
    (logger.warning if choice.warn else logger.info)(
        f"band-streamed run_3D: {what} ({_gib(nbytes)}) in {choice.directory or 'RAM'}: {choice.reason}"
    )
    if choice.directory is None:
        return np.zeros(shape, np.float32)
    # Reserved, so a disk that fills raises ENOSPC here, not SIGBUS at a write through the map.
    return scratch_array(shape, choice.directory, reserve=True)


# --------------------------------------------------------------------------------------------------
# The block engine
# --------------------------------------------------------------------------------------------------


def _new_stats() -> dict[str, int]:
    return {
        "bands": 0,
        "blocks": 0,
        "forwards": 0,
        "slotted_forwards": 0,
        "tiles": 0,
        "padding_tiles": 0,
        "cellpose_tiles": 0,
    }


def _run_plane(
    batcher: _Batcher,
    src: np.ndarray,
    src_a0: int,
    src_b0: int,
    ax_a: _Axis,
    ax_b: _Axis,
    sel_a: Range,
    sel_b: Range,
    crop_a: Range,
    crop_b: Range,
    add: Callable[[np.ndarray], None],
    batch_info: Callable[[int], tuple[int, int, tuple[int, int]]],
) -> None:
    """Queue one plane's selected tiles; ``add`` gets the plane's averaged output over ``crop``.

    ``src`` holds the plane's data rows ``[src_a0, ...)`` and columns ``[src_b0, ...)`` (data
    coordinates, channels last). ``sel_*`` are tile index ranges on the whole plane's grid and
    ``crop_*`` data-coordinate ranges inside them.
    """
    from cellpose import transforms

    b = ax_a.bsize
    p0, p1 = ax_a.starts[sel_a[0]], ax_a.starts[sel_a[1] - 1] + b
    q0, q1 = ax_b.starts[sel_b[0]], ax_b.starts[sel_b[1] - 1] + b
    # the padded sub-plane under the selected tiles: run_net's np.pad(constant) zeros + the data
    sub = np.zeros((src.shape[-1], p1 - p0, q1 - q0), np.float32)
    r0, r1 = ax_a.data_rows(sel_a)
    c0, c1 = ax_b.data_rows(sel_b)
    if r0 < src_a0 or r1 > src_a0 + src.shape[0] or c0 < src_b0 or c1 > src_b0 + src.shape[1]:
        raise AssertionError(f"plane source rows/cols do not cover the selected tiles ({r0}:{r1}, {c0}:{c1})")
    if r1 > r0 and c1 > c0:
        sub[:, r0 + ax_a.pad - p0 : r1 + ax_a.pad - p0, c0 + ax_b.pad - q0 : c1 + ax_b.pad - q0] = src[
            r0 - src_a0 : r1 - src_a0, c0 - src_b0 : c1 - src_b0
        ].transpose(2, 0, 1)

    tiles = [(j, i) for j in range(*sel_a) for i in range(*sel_b)]
    ysub = [[ax_a.starts[j] - p0, ax_a.starts[j] - p0 + b] for j, _ in tiles]
    xsub = [[ax_b.starts[i] - q0, ax_b.starts[i] - q0 + b] for _, i in tiles]
    ra, rb = crop_a[0] + ax_a.pad - p0, crop_b[0] + ax_b.pad - q0

    def finish(y: np.ndarray) -> None:
        yfi = transforms.average_tiles(y, ysub, xsub, p1 - p0, q1 - q0)
        add(yfi[:, ra : ra + crop_a[1] - crop_a[0], rb : rb + crop_b[1] - crop_b[0]])

    job = _PlaneJob(len(tiles), finish)
    nx = len(ax_b.starts)
    for k, (j, i) in enumerate(tiles):
        ys, xs = ysub[k][0], xsub[k][0]
        batcher.add(sub[:, ys : ys + b, xs : xs + b], job, k, *batch_info(j * nx + i))


def _adder(dest: np.ndarray, flow_dest: tuple[int, int]) -> Callable[[np.ndarray], None]:
    """run_3D's ``yf[..., -1] += y[..., -1]`` and ``yf[..., cp[p][j]] += y[..., j]`` for one plane."""

    def add(o: np.ndarray) -> None:
        dest[..., 3] += o[-1]
        dest[..., flow_dest[0]] += o[0]
        dest[..., flow_dest[1]] += o[1]

    return add


def _run_blocks(
    net: Any,
    source: _ArrayRows | _ZResizedRows,
    *,
    batch_size: int,
    tile_overlap: float,
    bsize: int,
    plan: list[Block],
    z_out: int | None,
    out: Any,
    batch_policy: str,
    stats: dict[str, int],
    stage: Callable[[tuple[int, ...]], Any],
) -> tuple[Any, np.ndarray]:
    """``run_3D`` over ``source`` block by block (then ``resize_image_3d`` to ``z_out`` planes if given)."""
    from cellpose import transforms

    Lz, Ly, Lx, nchan = source.shape
    g = _Grids.of(Lz, Ly, Lx, bsize, tile_overlap)
    n_planes = (Lz, Ly, Lx)
    ntiles = [len(a.starts) * len(b.starts) for a, b in (g.yx, g.zy, g.zx)]
    stats["cellpose_tiles"] += sum(n * t for n, t in zip(n_planes, ntiles, strict=True))
    batcher = _Batcher(net, batch_size, batch_policy, nchan, bsize, stats)

    def info(p: int, plane: int) -> Callable[[int], tuple[int, int, tuple[int, int]]]:
        return lambda t: cellpose_batch_of(plane, t, n_planes[p], ntiles[p], batch_size)

    for (y0, y1), xs in plan:
        staged = stage((Lz, y1 - y0, Lx, 4)) if z_out is not None and len(xs) > 1 else None
        for x0, x1 in xs:
            geo = _geometry((y0, y1), (x0, x1), g)
            (h0, h1), (w0, w1) = geo.hy, geo.hx
            block = source.block(geo.hy, geo.hx)  # (Lz, h1 - h0, w1 - w0, nchan): the block and its halo
            yfb = np.zeros((Lz, y1 - y0, x1 - x0, 4), np.float32)
            logger.debug(f"block y {y0}:{y1} x {x0}:{x1} (input y {h0}:{h1} x {w0}:{w1})")
            for z in range(Lz):  # YX: rows y, columns x; the tiles overlapping the block in both
                _run_plane(
                    batcher, block[z], h0, w0, *g.yx, geo.yx_rows, geo.yx_cols, (y0, y1), (x0, x1),
                    _adder(yfb[z], _FLOW_DEST[0]), info(0, z),
                )  # fmt: skip
            batcher.flush()
            for y in range(y0, y1):  # ZY: the block's y planes; rows z, columns x
                _run_plane(
                    batcher, block[:, y - h0], 0, w0, *g.zy, g.zy[0].all, geo.zy_cols, (0, Lz), (x0, x1),
                    _adder(yfb[:, y - y0], _FLOW_DEST[1]), info(1, y),
                )  # fmt: skip
            batcher.flush()
            for x in range(x0, x1):  # ZX: the block's x planes; rows z, columns y
                _run_plane(
                    batcher, block[:, :, x - w0], 0, h0, *g.zx, g.zx[0].all, geo.zx_cols, (0, Lz), (y0, y1),
                    _adder(yfb[:, :, x - x0], _FLOW_DEST[2]), info(2, x),
                )  # fmt: skip
            batcher.flush()
            del block
            if z_out is None:
                out[:, y0:y1, x0:x1] = yfb
            elif staged is None:  # one x range = the whole band: resample it at once
                out[:, y0:y1] = transforms.resize_image_3d(yfb, (z_out, y1 - y0, Lx), no_channels=False)
            else:
                staged[:, :, x0:x1] = yfb
            del yfb
            stats["blocks"] += 1
        if staged is not None:  # resample one full-width y-plane at a time, as resize_image does
            for j in range(y1 - y0):
                out[:, y0 + j : y0 + j + 1] = transforms.resize_image_3d(
                    staged[:, j : j + 1], (z_out, 1, Lx), no_channels=False
                )
            del staged
        stats["bands"] += 1
    # run_3D returns the last pass's (ZX) styles: zeros, one row per x plane
    return out, np.zeros((Lx, 256), np.float32)


def run_3D_banded(
    net: Any,
    imgs: np.ndarray,
    batch_size: int = 8,
    augment: bool = False,
    tile_overlap: float = 0.1,
    bsize: int = 224,
    *,
    band_rows: int | None = None,
    bands: Sequence[Range] | None = None,
    block_cols: int | None = None,
    x_blocks: Sequence[Range] | None = None,
    blocks: Sequence[tuple[Range, Sequence[Range]]] | None = None,
    out: Any = None,
    batch_policy: str = "same_size",
    stats: dict[str, int] | None = None,
) -> tuple[Any, np.ndarray]:
    """``cellpose.core.run_3D(net, imgs, batch_size, augment, tile_overlap, bsize)``, one block at a time.

    The layout is explicit: ``blocks`` (each band with its own x ranges), or y bands (``bands`` or
    uniform ``band_rows``) times one x split (``x_blocks`` or uniform ``block_cols``); nothing means
    one block. ``out`` receives ``yf`` block by block (default: a new zeroed array). Returns
    ``(out, style)`` like ``run_3D``. Falls back to ``core.run_3D`` (copied into ``out`` if given)
    with a WARNING when the installed Cellpose or the options are not reproduced.
    """
    from cellpose import core

    problems = _unreproduced(augment, tile_overlap, batch_policy)
    if problems:
        logger.warning(f"Band-streamed run_3D unavailable ({'; '.join(problems)}); running Cellpose's run_3D.")
        yf, style = core.run_3D(
            net, imgs, batch_size=batch_size, augment=augment, tile_overlap=tile_overlap, bsize=bsize
        )
        if out is None:
            return yf, style
        out[...] = yf
        return out, style
    Lz, Ly, Lx = imgs.shape[:3]
    plan = _plan(Ly, Lx, band_rows=band_rows, bands=bands, block_cols=block_cols, x_blocks=x_blocks, blocks=blocks)
    if out is None:
        out = np.zeros((Lz, Ly, Lx, 4), np.float32)
    return _run_blocks(
        net,
        _ArrayRows(imgs),
        batch_size=batch_size,
        tile_overlap=tile_overlap,
        bsize=bsize,
        plan=plan,
        z_out=None,
        out=out,
        batch_policy=batch_policy,
        stats=_new_stats() if stats is None else stats,
        stage=lambda shape: np.zeros(shape, np.float32),
    )


def run_net_3d(
    model: Any,
    x: np.ndarray,
    *,
    batch_size: int = 8,
    augment: bool = False,
    tile_overlap: float = 0.1,
    bsize: int | None = None,
    anisotropy: float | None = 1.0,
    bands: Sequence[Range] | None = None,
    blocks: Sequence[tuple[Range, Sequence[Range]]] | None = None,
    band_tile_rows: int | None = None,
    ram_budget: int | None = None,
    out: Any = None,
    scratch_dir: str | os.PathLike[str] | None = None,
    prefer_dir: str | os.PathLike[str] | None = None,
    batch_policy: str | None = None,
    stats: dict[str, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``model._run_net(x, rescale=1.0, resample=True, ..., do_3D=True)`` with ``run_3D`` streamed over blocks.

    Returns ``(dP, cellprob, styles)``: views of the full ``(Lz, Ly, Lx, 4)`` ``yf``, as
    ``_run_net`` returns them. The layout is ``blocks`` or ``bands`` if given, else full-width
    tile-aligned bands of ``band_tile_rows`` (or ``$BFS_SEG_BAND_TILE_ROWS``) tile rows, else
    :func:`plan_blocks` under ``ram_budget`` (default :func:`band_ram_budget`). ``yf`` lives in
    ``out`` if given, else under ``scratch_dir``, else where :func:`choose_scratch` puts it
    (``prefer_dir`` defaults to the execution context's ``output_dir``). ``batch_policy`` defaults
    to ``$BFS_SEG_BAND_BATCH`` or ``"same_size"``. If the run fails, the scratch file is released
    with it.
    """
    policy = batch_policy or os.environ.get(BAND_BATCH_ENV, "").strip().lower() or "same_size"
    problems = _unreproduced(augment, tile_overlap, policy)
    if problems:
        logger.warning(f"Band-streamed run_3D unavailable ({'; '.join(problems)}); running Cellpose's _run_net.")
        return model._run_net(
            x,
            rescale=1.0,
            resample=True,
            augment=augment,
            batch_size=batch_size,
            tile_overlap=tile_overlap,
            bsize=bsize,
            anisotropy=anisotropy,
            do_3D=True,
        )
    from cellpose import models

    from bfs2.utils.context import get_context

    # CellposeModel._run_net, do_3D branch, rescale=1.0, resample=True
    tic = time.time()
    rescale = 1.0
    shape = x.shape
    nimg = shape[0]
    if bsize is None:
        bsize = 256 if model.backbone == "sam_vitl" else 384
    Lz, Ly, Lx = shape[:-1]
    source: _ArrayRows | _ZResizedRows = _ArrayRows(x)
    if rescale != 1.0 or (anisotropy is not None and anisotropy != 1.0):
        models.models_logger.info(f"resizing 3D image with anisotropy={anisotropy}")
        anisotropy = 1.0 if anisotropy is None else anisotropy
        new_shape = (int(Lz * anisotropy * rescale), int(Ly * rescale), int(Lx * rescale))
        if new_shape[0] != Lz:  # resize_image_3d only resizes the axes that change; y and x never do here
            source = _ZResizedRows(x, new_shape[0])
    z_out = Lz if Lz != source.shape[0] else None  # resample: `if rescale != 1.0 or Lz != yf.shape[0]`
    budget = ram_budget or band_ram_budget()
    plan_info: dict[str, Any] = {}
    if blocks is not None or bands is not None:
        plan = _plan(Ly, Lx, bands=bands, blocks=blocks)
    elif rows := band_tile_rows or int(os.environ.get(BAND_TILE_ROWS_ENV, "") or 0):
        plan = [(b, ((0, Lx),)) for b in tile_aligned_bands(Ly, Lx, bsize, tile_overlap, rows)]
    else:
        plan, plan_info = plan_blocks(
            source.shape,
            bsize=bsize,
            tile_overlap=tile_overlap,
            batch_size=batch_size,
            budget=budget,
            z_out=z_out,
            resized=isinstance(source, _ZResizedRows),
        )
    prefer = prefer_dir or get_context().extra.get("output_dir")
    if out is None:
        yshape = (Lz, Ly, Lx, 4)
        out = scratch_array(yshape, scratch_dir, reserve=True) if scratch_dir else _store(yshape, budget, prefer, "yf")
    stats = _new_stats() if stats is None else stats
    try:
        yf, styles = _run_blocks(
            model.net,
            source,
            batch_size=batch_size,
            tile_overlap=tile_overlap,
            bsize=bsize,
            plan=plan,
            z_out=z_out,
            out=out,
            batch_policy=policy,
            stats=stats,
            stage=lambda s: (
                scratch_array(s, scratch_dir, reserve=True)
                if scratch_dir
                else _store(s, 0, prefer, "a band of yf at the network's z, split in x", ram_setting=False)
            ),
        )
    except BaseException as exc:
        out = None  # with the frames below cleared, the last reference: a scratch file goes with it
        traceback.clear_frames(exc.__traceback__)
        raise
    if z_out is not None:
        models.models_logger.info("resizing 3D flows and cellprob to original image size")
    cellprob = yf[..., -1]
    dP = yf[..., :-1].transpose((3, 0, 1, 2))
    styles = styles.squeeze()
    if nimg > 1:
        models.models_logger.info("network run in %2.2fs" % (time.time() - tic))
    n_x = max(len(xs) for _, xs in plan)
    logger.info(
        f"band-streamed run_3D: {stats['bands']} band(s) x up to {n_x} x-block(s) ({stats['blocks']} blocks; "
        f"plan {plan_info or 'explicit'}), {stats['tiles']} tiles ({stats['tiles'] / max(stats['cellpose_tiles'], 1):.3f}x "
        f"Cellpose's), {stats['forwards']} forwards ({stats['slotted_forwards']} slot-kept), {stats['padding_tiles']} "
        f"padding tiles, policy {policy}, yf in {'a memory map' if isinstance(yf, np.memmap) else 'RAM'}"
    )
    return dP, cellprob, styles
