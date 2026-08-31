"""
Low-CNR crop rejection gate for label-free (brightfield -> fluorescence) training.

Fluorescence signal attenuates with depth; in the high-z slices of a crop the labeled
structure fades into the background until its contrast-to-noise ratio (CNR) collapses.
A brightfield->fluorescence model trained on such crops learns the z-attenuation pattern
*encoded in the fluorescence z-stack* rather than real structure -- a systematic artifact.

This module measures a per-z-slice CNR of the gold-mask foreground against a fixed
background-noise floor and drops crops whose high-z tail falls below a CNR threshold,
BEFORE they enter the training set. The per-slice CNR mirrors the fixed-noise-floor
formula in :func:`bfs2.training.volumetric_eval.compute_object_cnr` (background = all
``mask == 0`` voxels), binned by z-slice instead of by object label -- so the CNR provably
decays as signal attenuates with depth, which makes the faded top slices easy to detect.

The metric is backend-agnostic (NumPy or CuPy) via :mod:`bfs2.utils.xp`; the staging-time
orchestration reads TIFFs on a thread pool (the work is I/O-bound) and computes on the CPU.
"""

from __future__ import annotations

import csv
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from math import nan
from pathlib import Path

import numpy as np
import tifffile

from bfs2.utils.logging_setup import get_logger
from bfs2.utils.xp import asnumpy, get_array_module_from_array, xp_median, xp_std

logger = get_logger(__name__)

# Cap background voxels sampled for the noise floor so a huge volume's median/std stays
# cheap; the background is spatially homogeneous so a strided subsample is a faithful
# estimate (mirrors bfs2/preprocessing/channel_alignment.py::intensity_summary).
_MAX_BG_SAMPLES = 4_000_000


@dataclass
class ZSliceCNR:
    """Per-z-slice CNR profile of a crop's masked foreground vs its fixed noise floor."""

    z_indices: list[int]  # z slices that carry mask foreground (ascending)
    z_cnr: list[float]  # CNR at each of those slices (same order as z_indices)
    bg_median: float
    bg_std: float


@dataclass
class CropCNRGate:
    """Decision record for one (signal, mask) measurement of a crop."""

    stem: str
    compartment: str
    good_z_fraction: float  # fraction of mask-bearing slices with cnr >= cnr_min
    n_mask_slices: int
    deepest_good_z: int  # deepest z with cnr >= cnr_min (-1 if none)
    deepest_mask_z: int  # deepest z carrying mask (-1 if none)
    min_cnr: float  # min CNR over mask-bearing slices (nan if none)
    passed: bool
    evaluated: bool  # False when the crop could not be measured (no mask / no foreground)


@dataclass
class CNRGateResult:
    """Outcome of applying the CNR gate to a set of discovered pairs."""

    kept: list = field(default_factory=list)  # list[LFSourcePair] that survive the gate
    rejected: list = field(default_factory=list)  # list[LFSourcePair] dropped as too attenuated
    rows: list[dict] = field(default_factory=list)  # per-measurement report rows (crop_cnr_gate.csv)
    n_unevaluable: int = 0  # crops with no measurable compartment (kept, cannot judge)


def compute_zslice_cnr(img, mask, *, max_bg_samples: int = _MAX_BG_SAMPLES) -> ZSliceCNR:
    """Per-z-slice CNR of the masked foreground against a fixed background-noise floor.

    ``CNR(z) = (mean(img[z] over mask) - bg_median) / bg_std``, where the background
    (``bg_median``/``bg_std``) is computed ONCE over all ``mask == 0`` voxels -- a fixed
    noise floor, so the per-slice CNR decays as signal attenuates with depth (rather than
    cancelling out against a per-slice noise that shrinks with the signal). Mirrors
    :func:`bfs2.training.volumetric_eval.compute_object_cnr`, binned by z instead of label.

    Only slices that carry mask foreground are reported. Backend-agnostic: runs on CuPy
    when ``img`` is a CuPy array, else NumPy.

    Raises:
        ValueError: If ``img`` and ``mask`` shapes differ.
    """
    xp = get_array_module_from_array(img)
    if img.shape != mask.shape:
        raise ValueError(f"CNR gate: signal shape {tuple(img.shape)} != mask shape {tuple(mask.shape)}.")
    if img.dtype.kind != "f":  # integer TIFFs -> float so sums don't overflow / truncate
        img = img.astype(xp.float32)
    fg = mask > 0

    # Fixed background-noise floor from all non-object voxels (strided subsample for speed).
    bg = img[~fg].ravel()
    if bg.size == 0:
        bg_median = 0.0
        bg_std = 0.0
    else:
        if bg.size > max_bg_samples:
            bg = bg[:: int(bg.size // max_bg_samples) + 1]
        bg_median = float(xp_median(bg))
        bg_std = float(xp_std(bg))
    denom = bg_std if bg_std > 0 else 1.0

    # Per-z masked-mean signal (vectorized; mirrors merge_detection.analyze_z_intensity_profile_gpu).
    cnt = asnumpy(fg.sum(axis=(1, 2))).tolist()
    sig_sum = asnumpy((img * fg).sum(axis=(1, 2))).tolist()

    z_indices: list[int] = []
    z_cnr: list[float] = []
    for z, (c, s) in enumerate(zip(cnt, sig_sum, strict=False)):
        if c > 0:
            z_indices.append(z)
            z_cnr.append(float((s / c - bg_median) / denom))
    return ZSliceCNR(z_indices=z_indices, z_cnr=z_cnr, bg_median=bg_median, bg_std=bg_std)


def evaluate_crop_gate(
    img,
    mask,
    *,
    cnr_min: float,
    min_good_fraction: float,
    stem: str = "",
    compartment: str = "",
) -> CropCNRGate:
    """Score one crop: keep it when enough of its mask-bearing slices clear ``cnr_min``.

    ``passed = good_z_fraction >= min_good_fraction`` where ``good_z_fraction`` is the
    fraction of mask-bearing z-slices whose CNR is at least ``cnr_min``. A crop with no
    mask foreground cannot be judged: it returns ``evaluated=False, passed=True`` so the
    caller keeps it (we never drop a crop we could not measure).
    """
    prof = compute_zslice_cnr(img, mask)
    n = len(prof.z_indices)
    if n == 0:
        return CropCNRGate(
            stem=stem,
            compartment=compartment,
            good_z_fraction=nan,
            n_mask_slices=0,
            deepest_good_z=-1,
            deepest_mask_z=-1,
            min_cnr=nan,
            passed=True,
            evaluated=False,
        )
    good_z = [z for z, c in zip(prof.z_indices, prof.z_cnr, strict=False) if c >= cnr_min]
    good_fraction = len(good_z) / n
    return CropCNRGate(
        stem=stem,
        compartment=compartment,
        good_z_fraction=good_fraction,
        n_mask_slices=n,
        deepest_good_z=max(good_z) if good_z else -1,
        deepest_mask_z=max(prof.z_indices),
        min_cnr=min(prof.z_cnr),
        passed=good_fraction >= min_good_fraction,
        evaluated=True,
    )


def _load_3d(path: Path) -> np.ndarray:
    """Load a TIFF as a squeezed 3D ``(Z, Y, X)`` array.

    Raises:
        ValueError: If the array is not 3D after squeezing.
    """
    arr = np.squeeze(np.asarray(tifffile.imread(str(path))))
    if arr.ndim != 3:
        raise ValueError(f"CNR gate expected a 3D volume (Z, Y, X) from {path}, got shape {arr.shape}.")
    return arr


def _gate_workers() -> int:
    """Thread count for the I/O-bound TIFF reads (bounded so we never oversubscribe)."""
    return max(1, min(8, (os.cpu_count() or 2)))


def _discover_target_map(project_dir, compartment: str, fl_source: str, use_aligned: str) -> dict[str, Path] | None:
    """Map ``stem -> fluorescence target path`` for one project/compartment/source.

    Reuses the trainer's own project discovery so stems match the training pairs exactly.
    Returns ``None`` (a failure sentinel, with a warning) when discovery itself FAILS -- e.g.
    suffix-mode dataset dirs, which have no project layout, or a broken/unavailable reference
    source. A successful discovery returns a ``dict`` (possibly empty when no pairs matched).
    Callers must distinguish the two: a ``None`` map means "unevaluable, keep the crop"; an
    empty ``dict`` means discovery succeeded but the stem is genuinely absent.
    """
    from bfs2.training.labelfree_project import discover_project_pairs

    try:
        pairs = discover_project_pairs(project_dir, compartment, fl_source, use_aligned)
    except Exception as e:  # missing folder / not a project / bad channel index
        logger.warning(
            "CNR gate: discovery failed for project=%s compartment=%s fl_source=%s (%s); keeping those crops.",
            project_dir,
            compartment,
            fl_source,
            e,
        )
        return None
    return {p.stem: p.target_path for p in pairs}


def apply_cnr_gate(pairs, request) -> CNRGateResult:
    """Partition discovered training pairs into (kept, rejected) by per-z-slice CNR.

    For each pair the gate measures the CNR of ``cnr_gate_fl_source`` fluorescence (default
    ``"raw"`` -- intrinsic and condition-invariant) against the compartment's gold mask
    (resolved from the corrected source, ``gold_fl_source`` or ``fl_source``, exactly as the
    trainer resolves boundary/footprint masks). ``cnr_gate_require_both`` additionally gates
    on the OTHER compartment (the cell mask fades first), rejecting when either fails.

    A crop is rejected only when at least one compartment could be measured AND every measured
    compartment failed its good-slice fraction. Crops we cannot measure (no mask, or discovery
    failed) are kept and counted in ``n_unevaluable`` -- the gate never drops a crop it could
    not judge. Every measurement is recorded in ``rows`` for ``crop_cnr_gate.csv``.

    Exception -- CROSS-SOURCE gating (``cnr_gate_fl_source`` differs from ``fl_source``, e.g. judge
    crops on the denoised preprocessed stacks but train on raw): a crop that is absent from the
    reference source is rejected rather than kept-as-unevaluable, so the training crop set is
    byte-identical across input sources (raw- and denoised-trained models use exactly the same crops).
    """
    from bfs2.training.labelfree_seg_eval import resolve_gold_mask_path

    cnr_min = float(request.cnr_gate_min)
    min_good = float(request.cnr_gate_min_good_fraction)
    use_aligned = getattr(request, "use_aligned", "auto")
    signal_fl = (getattr(request, "cnr_gate_fl_source", "") or "").strip() or request.fl_source
    mask_fl = (getattr(request, "gold_fl_source", "") or "").strip() or request.fl_source
    # Cross-source gating: crops are JUDGED on ``signal_fl`` (e.g. the denoised preprocessed stacks)
    # while the model trains on a DIFFERENT ``request.fl_source`` (e.g. raw). In that mode a crop that
    # is absent from the reference source is not part of the reference crop set, so it is rejected
    # (below) instead of kept-as-unevaluable -- this makes the training crop set byte-identical across
    # input sources, so raw- and denoised-trained models use EXACTLY the same crops.
    cross_source = signal_fl != request.fl_source

    compartments = [request.compartment]
    if getattr(request, "cnr_gate_require_both", False):
        compartments.append("cell" if request.compartment == "nuclei" else "nuclei")

    project_dirs = {p.dataset_dir for p in pairs if p.dataset_dir}
    signal_maps: dict[tuple, dict[str, Path] | None] = {}
    mask_src_maps: dict[tuple, dict[str, Path] | None] = {}
    for pd in project_dirs:
        for comp in compartments:
            signal_maps[(pd, comp)] = _discover_target_map(pd, comp, signal_fl, use_aligned)
            mask_src_maps[(pd, comp)] = (
                signal_maps[(pd, comp)]
                if mask_fl == signal_fl
                else _discover_target_map(pd, comp, mask_fl, use_aligned)
            )

    # Build the flat measurement list: (pair_idx, compartment, signal_path, mask_path).
    measurements: list[tuple[int, str, Path, Path]] = []
    gates_by_pair: dict[int, list[CropCNRGate]] = {i: [] for i in range(len(pairs))}
    for idx, pair in enumerate(pairs):
        pd = pair.dataset_dir
        for comp in compartments:
            signal_map = signal_maps.get((pd, comp))
            signal_path = (signal_map or {}).get(pair.stem)
            if signal_path is None and comp == request.compartment and signal_fl == request.fl_source:
                signal_path = pair.target_path  # measure on the training target itself
            mask_src = (mask_src_maps.get((pd, comp)) or {}).get(pair.stem)
            mask_path = resolve_gold_mask_path(mask_src, pd, comp) if (mask_src is not None and pd) else None
            if signal_path is not None and mask_path is not None:
                measurements.append((idx, comp, signal_path, mask_path))
            elif cross_source and comp == request.compartment and signal_path is None and signal_map is not None:
                # Reference source WAS discovered (map is not None -- discovery succeeded) but this stem is
                # absent from it -> the crop is not part of the reference set, so reject it (evaluated=1) to
                # keep the training crop set identical to the reference. Report-only runs
                # (cnr_gate_min_good_fraction == 0) never reject, so mark it passed when min_good <= 0.
                # NB: when reference discovery FAILED the map is None, and we fall through to
                # keep-as-unevaluable below -- the gate never drops a crop it could not judge (e.g.
                # suffix-mode datasets, transient/unavailable reference source), so a discovery failure
                # can't reject the whole training set.
                gates_by_pair[idx].append(
                    CropCNRGate(pair.stem, comp, nan, 0, -1, -1, nan, passed=min_good <= 0.0, evaluated=True)
                )
            else:
                # Channel/mask unresolvable for this compartment: keep the crop but still record an
                # evaluated=0 row (the crop_cnr_gate.csv "why" the require_both docstring promises).
                gates_by_pair[idx].append(
                    CropCNRGate(pair.stem, comp, nan, 0, -1, -1, nan, passed=True, evaluated=False)
                )

    def _measure(m: tuple[int, str, Path, Path]) -> tuple[int, CropCNRGate]:
        idx, comp, signal_path, mask_path = m
        pair = pairs[idx]
        # Everything that can fail on a single crop -- read, shape check, and the CNR evaluation
        # itself -- is inside the try, so an edge case (e.g. in xp_median/xp_std) degrades that one
        # crop to evaluated=False instead of propagating out of ThreadPoolExecutor.map and crashing
        # the whole gate. Matches the module's "never drop/crash on a crop we can't judge" contract.
        try:
            img = _load_3d(signal_path).astype(np.float32, copy=False)
            mask = _load_3d(mask_path)
            if img.shape != mask.shape:
                logger.warning(
                    "CNR gate: shape mismatch for %s (signal %s vs mask %s); keeping crop.",
                    pair.stem,
                    img.shape,
                    mask.shape,
                )
                return idx, CropCNRGate(pair.stem, comp, nan, 0, -1, -1, nan, passed=True, evaluated=False)
            gate = evaluate_crop_gate(
                img, mask, cnr_min=cnr_min, min_good_fraction=min_good, stem=pair.stem, compartment=comp
            )
            return idx, gate
        except Exception as e:
            logger.warning("CNR gate: could not evaluate %s / %s (%s); keeping crop.", signal_path, mask_path, e)
            return idx, CropCNRGate(pair.stem, comp, nan, 0, -1, -1, nan, passed=True, evaluated=False)

    if measurements:
        with ThreadPoolExecutor(max_workers=_gate_workers()) as ex:
            for idx, gate in ex.map(_measure, measurements):
                gates_by_pair[idx].append(gate)

    result = CNRGateResult()
    for idx, pair in enumerate(pairs):
        gates = gates_by_pair[idx]
        evaluated = [g for g in gates if g.evaluated]
        if not evaluated:
            result.kept.append(pair)
            result.n_unevaluable += 1
            crop_kept = True
        else:
            crop_kept = all(g.passed for g in evaluated)
            (result.kept if crop_kept else result.rejected).append(pair)
        for g in gates:
            result.rows.append(
                {
                    "stem": g.stem,
                    "compartment": g.compartment,
                    "good_z_fraction": f"{g.good_z_fraction:.4f}",
                    "n_mask_slices": g.n_mask_slices,
                    "deepest_good_z": g.deepest_good_z,
                    "deepest_mask_z": g.deepest_mask_z,
                    "min_cnr": f"{g.min_cnr:.4f}",
                    "evaluated": int(g.evaluated),
                    "passed": int(g.passed),
                    "crop_kept": int(crop_kept),
                }
            )
    return result


_GATE_CSV_FIELDS = [
    "stem",
    "compartment",
    "good_z_fraction",
    "n_mask_slices",
    "deepest_good_z",
    "deepest_mask_z",
    "min_cnr",
    "evaluated",
    "passed",
    "crop_kept",
]


def write_crop_cnr_gate_csv(rows: list[dict], path: Path) -> Path:
    """Write the per-crop CNR gate report (one row per measured compartment; LF newlines)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_GATE_CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path
