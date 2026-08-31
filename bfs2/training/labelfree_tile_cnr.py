"""Per-tile local-CNR gate for label-free training.

Complements the STACK-level gate in :mod:`bfs2.training.labelfree_cnr_gate`, which keeps
or drops a whole volume. That granularity throws away good data: in a thick, scattering
specimen the bottom tens of microns of a CAAX stack can be excellent while its top is
unusable, and a whole-volume verdict discards both together.

Two differences from the stack gate, both deliberate:

**Granularity.** The unit here is one training tile (one ``tile_starts`` coordinate), so a
stack contributes only the tiles whose own z-range carries usable signal.

**Background scope.** The stack gate normalises every z-plane against ONE median/SD taken
over the whole volume. That is depth-biased: out-of-focus and scattered light is largest
where the most tissue lies beyond the focal plane, so background SD falls with depth --
measured on these data, 17.4 near the coverslip to 4.7 at 95 um. Global CNR therefore
varies ~5x across depth where the local measure varies by a quarter. This module uses the
LOCAL background, from the tile's own z-planes, which is the definition
:func:`bfs2.training.volumetric_eval.local_object_cnr` and
:func:`bfs2.visualization.contact_sheet.local_cnr` already use -- the three must stay in
step, because a threshold found with one is read against numbers from the others.

Because the two normalisations are on different scales, ``--tile-cnr-min`` and
``--cnr-gate-min`` are NOT interchangeable and each needs its own threshold, found from a
report-only pass (``--tile-cnr-min 0`` rejects nothing and still writes the per-tile CSV).

A tile whose z-range spans the attenuation transition is handled without a separate rule:
its signal mean falls while its local background SD is set by the brighter planes, so its
local CNR lands between the good and bad regimes and a threshold in that gap excludes it.

**Scope of "local": the tile's Z-RANGE, whole planes -- not the tile's XY box.** Signal and
background are both taken over every voxel of the planes the tile spans, so two tiles at the
same z with different XY get the same score. That is deliberate: the quantity being judged is
whether this DEPTH still carries usable signal, which is a property of the z-range, and using
whole planes gives a far larger sample than one 256x256 box. It also makes the gate cheap --
the per-plane aggregates are computed once per stack and every tile is a slice-and-sum over
them, so scoring N tiles costs one pass over the volume rather than N.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.utils.logging_setup import get_logger

logger = get_logger(__name__)

#: Columns of the per-tile report CSV (``tile_cnr_gate.csv``).
TILE_CNR_CSV_COLUMNS: tuple[str, ...] = (
    "stem",
    "tile_index",
    "z0",
    "z1",
    "local_cnr",
    "signal_voxels",
    "background_voxels",
    "evaluated",
    "kept",
)


@dataclass(frozen=True, slots=True)
class TileCnrRow:
    """One tile's local-CNR measurement, as reported to ``tile_cnr_gate.csv``.

    ``local_cnr`` is kept as a float here (NaN when the tile could not be measured) and is
    formatted only at the CSV boundary -- the dict form stored a pre-formatted string, so a
    consumer wanting the number had to parse it back out of the report.
    """

    stem: str
    tile_index: int
    z0: int
    z1: int
    local_cnr: float  # NaN when the tile could not be measured
    signal_voxels: int
    background_voxels: int
    evaluated: bool
    kept: bool

    def as_csv_row(self) -> dict[str, Any]:
        """Render to the ``TILE_CNR_CSV_COLUMNS`` mapping ``csv.DictWriter`` consumes."""
        return {
            "stem": self.stem,
            "tile_index": self.tile_index,
            "z0": self.z0,
            "z1": self.z1,
            "local_cnr": f"{self.local_cnr:.4f}" if self.evaluated else "nan",
            "signal_voxels": self.signal_voxels,
            "background_voxels": self.background_voxels,
            "evaluated": int(self.evaluated),
            "kept": int(self.kept),
        }


@dataclass(frozen=True, slots=True)
class TileCnrGateResult:
    """Outcome of the per-tile CNR gate across every training pair.

    Carries the counts the trainer logs so they are derived once, here, rather than by
    string-keyed aggregation over report rows at the call site.
    """

    flags_by_input_path: dict[Path, list[bool]]
    rows: list[TileCnrRow]

    @property
    def n_tiles(self) -> int:
        return len(self.rows)

    @property
    def n_measurable(self) -> int:
        """Tiles the gate could actually judge; unmeasurable tiles are kept regardless."""
        return sum(1 for r in self.rows if r.evaluated)

    @property
    def n_rejected(self) -> int:
        return sum(1 for r in self.rows if not r.kept)


def plane_signal_stats(img, mask, xp=None):
    """Per-z-plane ``(count, sum)`` of ``img`` INSIDE ``mask``.

    Mirrors the signal side of :func:`bfs2.training.labelfree_cnr_gate.compute_zslice_cnr`,
    kept separate so the tile aggregation can slice it by z. Runs on whichever array module
    ``img`` lives on, so a CuPy volume stays on the GPU.
    """
    if xp is None:
        from bfs2.utils.xp import get_array_module_from_array

        xp = get_array_module_from_array(img)
    fg = mask > 0
    counts = fg.sum(axis=(1, 2)).astype(xp.float64)
    sums = (img * fg).sum(axis=(1, 2)).astype(xp.float64)
    return counts, sums


def tile_local_cnr_batch(bg_n, bg_s, bg_sq, sig_n, sig_s, z0s, z1s, xp=None):
    """Local CNR for MANY tile z-ranges at once. Returns ``(cnr, n_sig, n_bg)`` arrays.

    Vectorised the way :func:`bfs2.training.volumetric_eval.local_object_cnr` is: the
    per-plane aggregates are cumulatively summed ONCE, so every tile's aggregate is a
    two-index difference (``c[z1] - c[z0]``) and all tiles are reduced in one expression --
    no Python loop over tiles, and nothing larger than a per-plane vector is materialised.

    ``cnr`` is ``nan`` where the tile has no mask voxels or no local background spread.
    """
    if xp is None:
        from bfs2.utils.xp import get_array_module_from_array

        xp = get_array_module_from_array(bg_n)

    def _cum(a):
        return xp.concatenate([xp.zeros(1, dtype=xp.float64), xp.cumsum(a.astype(xp.float64))])

    c_bn, c_bs, c_bq = _cum(bg_n), _cum(bg_s), _cum(bg_sq)
    c_sn, c_ss = _cum(sig_n), _cum(sig_s)

    z0 = xp.asarray(z0s, dtype=xp.int64)
    z1 = xp.asarray(z1s, dtype=xp.int64)
    nz = bg_n.shape[0]
    z0 = xp.clip(z0, 0, nz)
    z1 = xp.clip(z1, 0, nz)

    n_bg = c_bn[z1] - c_bn[z0]
    s_bg = c_bs[z1] - c_bs[z0]
    q_bg = c_bq[z1] - c_bq[z0]
    n_sig = c_sn[z1] - c_sn[z0]
    s_sig = c_ss[z1] - c_ss[z0]

    ok = (n_bg > 0) & (n_sig > 0)
    n_bg_safe = xp.where(ok, n_bg, 1.0)
    n_sig_safe = xp.where(ok, n_sig, 1.0)
    bg_mean = s_bg / n_bg_safe
    # Var = E[x^2] - E[x]^2, clamped: cancellation on a near-constant background can go
    # slightly negative.
    bg_var = xp.maximum(0.0, q_bg / n_bg_safe - bg_mean * bg_mean)
    bg_sd = xp.sqrt(bg_var)
    sig_mean = s_sig / n_sig_safe

    valid = ok & (bg_sd > 0)
    cnr = xp.where(valid, (sig_mean - bg_mean) / xp.where(valid, bg_sd, 1.0), xp.nan)
    return cnr, n_sig, n_bg


def tile_local_cnr(
    bg_n: np.ndarray,
    bg_s: np.ndarray,
    bg_sq: np.ndarray,
    sig_n: np.ndarray,
    sig_s: np.ndarray,
    z0: int,
    z1: int,
) -> tuple[float, float, float]:
    """``(local_cnr, signal_voxels, background_voxels)`` for the z-range ``[z0, z1)``.

    ``(signal_mean - background_mean) / background_sd``, every term taken from the tile's
    own planes. Pure: all five inputs are per-plane aggregates
    (:func:`plane_signal_stats` and
    :func:`bfs2.training.volumetric_eval.plane_background_stats`), so this is a
    slice-and-sum with no volume access and no allocation.

    Returns ``nan`` for the CNR when the tile holds no mask voxels (nothing to measure) or
    the local background has no spread -- undefined rather than 0.0, since a zero would
    read as "terrible contrast" instead of "not measurable".
    """
    z0 = max(0, int(z0))
    z1 = min(int(z1), len(bg_n))
    if z1 <= z0:
        return float("nan"), 0.0, 0.0

    n_bg = float(bg_n[z0:z1].sum())
    n_sig = float(sig_n[z0:z1].sum())
    if n_sig <= 0 or n_bg <= 0:
        return float("nan"), n_sig, n_bg

    bg_mean = float(bg_s[z0:z1].sum()) / n_bg
    # Var = E[x^2] - E[x]^2, clamped: catastrophic cancellation on a near-constant
    # background can make this a small negative.
    bg_var = max(0.0, float(bg_sq[z0:z1].sum()) / n_bg - bg_mean * bg_mean)
    bg_sd = math.sqrt(bg_var)
    if bg_sd <= 0:
        return float("nan"), n_sig, n_bg

    sig_mean = float(sig_s[z0:z1].sum()) / n_sig
    return (sig_mean - bg_mean) / bg_sd, n_sig, n_bg


def tile_cnr_flags(
    img: np.ndarray,
    mask: np.ndarray,
    coords,
    roi: tuple[int, int, int],
    *,
    cnr_min: float,
    stem: str = "",
    use_gpu: bool = True,
) -> tuple[list[bool], list[TileCnrRow]]:
    """Per-tile keep flags aligned to ``coords`` order, plus report rows.

    ``cnr_min <= 0`` rejects nothing (report-only pass for threshold finding). A tile that
    cannot be measured -- no mask voxels in its z-range, or no background spread -- is KEPT
    and recorded with ``evaluated=0``: this gate never drops a tile it could not judge, and
    an object-free tile still teaches the model what background looks like.
    """
    from bfs2.training.volumetric_eval import plane_background_stats
    from bfs2.utils.xp import asnumpy, get_array_module  # noqa: F401

    if img.shape != mask.shape:
        logger.warning(
            "Tile CNR gate: shape mismatch for %s (signal %s vs mask %s); keeping every tile.",
            stem,
            img.shape,
            mask.shape,
        )
        return [True] * len(coords), []

    # Per-voxel work on the GPU when one is available (this is a whole-volume reduction);
    # the per-tile aggregation below is a handful of per-plane vectors, so it comes back to
    # the host. get_array_module() defaults to NUMPY -- the backend must be asked for by
    # name, and it RAISES when CuPy is missing, so the fallback is explicit.
    xp = np
    if use_gpu:
        try:
            xp = get_array_module("gpu")
        except ImportError:  # no CuPy: the vectorised CPU path is still ~0.4 s / 123 Mvox
            xp = np
    img_x = xp.asarray(img)
    if img_x.dtype.kind != "f":  # integer TIFFs -> float so sums do not overflow
        img_x = img_x.astype(xp.float32)
    mask_x = xp.asarray(mask)

    bg_n, bg_s, bg_sq = plane_background_stats(img_x, mask_x, xp=xp)
    sig_n, sig_s = plane_signal_stats(img_x, mask_x, xp=xp)

    z0s = [int(c[0]) for c in coords]
    z1s = [z + int(roi[0]) for z in z0s]
    cnr_a, n_sig_a, n_bg_a = tile_local_cnr_batch(bg_n, bg_s, bg_sq, sig_n, sig_s, z0s, z1s, xp=xp)
    cnr_a, n_sig_a, n_bg_a = asnumpy(cnr_a), asnumpy(n_sig_a), asnumpy(n_bg_a)

    keep: list[bool] = []
    rows: list[TileCnrRow] = []
    for i, (z0, z1) in enumerate(zip(z0s, z1s, strict=False)):
        cnr = float(cnr_a[i])
        evaluated = cnr == cnr  # not nan
        kept = True if not evaluated or cnr_min <= 0 else bool(cnr >= cnr_min)
        keep.append(kept)
        rows.append(
            TileCnrRow(
                stem=stem,
                tile_index=i,
                z0=int(z0),
                z1=int(z1),
                local_cnr=cnr,
                signal_voxels=int(n_sig_a[i]),
                background_voxels=int(n_bg_a[i]),
                evaluated=bool(evaluated),
                kept=bool(kept),
            )
        )
    return keep, rows


def filter_tiles(coords, tile_flags: list[bool] | None, keep: list[bool]):
    """Drop rejected tiles from ``coords``, keeping ``tile_flags`` index-aligned.

    ``tile_flags`` (the phenotype-oversampling flags) is indexed by tile position, so it
    has to be filtered in lockstep or the oversample bias lands on the wrong tiles.
    Returns ``(coords, tile_flags)`` unchanged when ``keep`` does not line up, so a
    mismatch degrades to "no filtering" instead of silently mis-pairing.

    Note for the caller: ``_chunk_coords(drop_last=True)`` keeps every batch a fixed shape
    for ``torch.compile`` but never drops the ONLY chunk, so a stack filtered below
    ``batch_size`` tiles trains one odd-shaped batch and costs a dynamo recompile. The
    caller logs that case rather than letting it pass silently.
    """
    if not keep or len(keep) != len(coords):
        return coords, tile_flags
    kept_coords = [c for c, k in zip(coords, keep, strict=False) if k]
    if tile_flags is None or len(tile_flags) != len(keep):
        return kept_coords, tile_flags
    kept_flags = [f for f, k in zip(tile_flags, keep, strict=False) if k]
    return kept_coords, kept_flags


def apply_tile_cnr_gate(
    pairs,
    request,
    roi: tuple[int, int, int],
    overlap: float,
) -> TileCnrGateResult:
    """Per-tile keep flags for every training pair, keyed by ``pair.input_path``.

    Resolves the measurement source and gold mask exactly as the stack gate does
    (:func:`bfs2.training.labelfree_cnr_gate.apply_cnr_gate`) -- discovery is done once per
    project rather than per pair. A pair whose signal or mask cannot be resolved is simply
    absent from the returned mapping, which the trainer reads as "no filtering for this
    stack": the gate never drops tiles it could not judge.

    Returns ``(flags_by_input_path, report_rows)``. ``report_rows`` is written verbatim to
    ``tile_cnr_gate.csv`` and is populated even in report-only mode (``tile_cnr_min <= 0``).
    """
    import tifffile

    from bfs2.preprocessing.label_free_prediction import tile_starts
    from bfs2.training.labelfree_cnr_gate import _discover_target_map
    from bfs2.training.labelfree_seg_eval import resolve_gold_mask_path

    comp = request.compartment
    use_aligned = getattr(request, "use_aligned", "auto")
    signal_fl = (getattr(request, "tile_cnr_fl_source", "") or "").strip() or request.fl_source
    mask_fl = (getattr(request, "gold_fl_source", "") or "").strip() or request.fl_source
    cnr_min = float(getattr(request, "tile_cnr_min", 0.0) or 0.0)

    project_dirs = {p.dataset_dir for p in pairs if p.dataset_dir}
    signal_maps: dict[Any, dict[str, Path] | None] = {}
    mask_maps: dict[Any, dict[str, Path] | None] = {}
    for pd in project_dirs:
        signal_maps[pd] = _discover_target_map(pd, comp, signal_fl, use_aligned)
        mask_maps[pd] = (
            signal_maps[pd] if mask_fl == signal_fl else _discover_target_map(pd, comp, mask_fl, use_aligned)
        )

    flags: dict[Path, list[bool]] = {}
    rows: list[TileCnrRow] = []
    for pair in pairs:
        pd = pair.dataset_dir
        signal_path = (signal_maps.get(pd) or {}).get(pair.stem)
        if signal_path is None and signal_fl == request.fl_source:
            signal_path = pair.target_path  # measure on the training target itself
        mask_src = (mask_maps.get(pd) or {}).get(pair.stem)
        mask_path = resolve_gold_mask_path(mask_src, pd, comp) if (mask_src is not None and pd) else None
        if signal_path is None or mask_path is None:
            logger.info("Tile CNR gate: no signal/mask for %s; every tile kept for this stack.", pair.stem)
            continue
        try:
            img = np.asarray(tifffile.imread(str(signal_path)))
            mask = np.asarray(tifffile.imread(str(mask_path)))
        except Exception as e:  # noqa: BLE001 - unreadable stack: keep every tile rather than drop blind
            logger.warning("Tile CNR gate: could not read %s / %s (%s); every tile kept.", signal_path, mask_path, e)
            continue
        coords = tile_starts(tuple(mask.shape), (int(roi[0]), int(roi[1]), int(roi[2])), overlap)
        # tuple(roi) would widen a fixed-width tuple to tuple[int, ...]; rebuild element-wise.
        roi3 = (int(roi[0]), int(roi[1]), int(roi[2]))
        keep, pair_rows = tile_cnr_flags(
            img,
            mask,
            coords,
            roi3,
            cnr_min=cnr_min,
            stem=pair.stem,
            # CPU deliberately, and NOT tied to request.use_gpu (which means "train on GPU").
            # Measured on a 123 Mvox stack / 162 tiles: CPU 0.83 s vs GPU 3.71 s for
            # bit-identical output. plane_background_stats loops over z, so the GPU pays a
            # kernel launch per plane plus the host->device transfer, while the CPU reductions
            # are already vectorised over (y, x) and the per-tile aggregation is a cumsum on
            # both paths. ~35 s for a 43-stack gate against a 4 h arm is not worth taking VRAM
            # from the training that is running alongside it.
            use_gpu=False,
        )
        rows.extend(pair_rows)
        if cnr_min > 0 and not all(keep):
            n_keep = sum(keep)
            # _chunk_coords never drops the ONLY chunk, so a stack filtered below batch_size
            # trains one odd-shaped batch and costs a torch.compile recompile. Surface it.
            if n_keep < int(getattr(request, "batch_size", 8) or 8):
                logger.warning(
                    "Tile CNR gate: %s reduced to %d tile(s), below batch_size -- this stack will "
                    "train one partial batch (torch.compile recompile).",
                    pair.stem,
                    n_keep,
                )
            flags[pair.input_path] = keep
    return TileCnrGateResult(flags_by_input_path=flags, rows=rows)


def write_tile_cnr_csv(rows: Sequence[TileCnrRow], path: Path) -> Path:
    """Write the per-tile report to ``path`` (always written, even in report-only mode)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(TILE_CNR_CSV_COLUMNS), lineterminator="\n")
        w.writeheader()
        w.writerows(r.as_csv_row() for r in rows)
    return path
