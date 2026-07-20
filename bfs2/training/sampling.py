"""
Global slice sampling for Cellpose fine-tuning.

There are far more 2D slices than a fine-tune needs, so slices are selected *globally*
across all source volumes/FOVs with an explicit budget and composition rather than
per-volume. Selection is a two-pass flow that keeps memory bounded:

1. :func:`enumerate_candidates` walks every ``(volume, plane, slice)`` once and records
   only lightweight metadata (object count, dims, per-class counts) — no pixel arrays.
2. :func:`select_slices` makes a stratified global pick honouring the total budget, the
   per-plane composition fractions, and class-fraction targets.
3. :func:`materialize_slices` re-extracts just the winning slices and writes them.

The selected metadata is the single-source-of-truth training-set record
(:func:`write_training_set_csv`). This module is light (numpy/pandas/skimage only, no
cellpose) so it is unit-testable without a GPU.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from skimage.measure import label as cc_label

from bfs2.training.class_filter import ClassRule, count_classes, matches_any, parse_class_rule
from bfs2.training.slicing import _random_crop, iter_plane_slices
from bfs2.utils.logging_setup import get_logger

logger = get_logger(__name__)

_PLANES = ("YX", "YZ", "XZ")

# Volume tuples are (name, image, mask, label_class_map | None).
VolumeTuple = tuple[str, np.ndarray, np.ndarray, "dict[int, str] | None"]


def _stable_slice_seed(name: str, plane: str, idx: int, seed: int) -> int:
    """Process-stable 32-bit crop seed for a ``(name, plane, idx)`` slice.

    Python's builtin ``hash`` is salted per process (PYTHONHASHSEED), so it can't be
    used for a reproducible crop seed across runs. blake2s gives a stable digest.
    """
    digest = hashlib.blake2s(f"{name}|{plane}|{idx}|{seed}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0xFFFFFFFF


@dataclass
class SliceMeta:
    """Lightweight record of one candidate 2D slice (no pixel data)."""

    volume: str
    plane: str
    slice_index: int
    n_objects: int
    height: int
    width: int
    z_dim: int
    priority: bool = False  # satisfies a boost rule
    class_counts: dict[str, int] = field(default_factory=dict)


def parse_class_fraction_rule(spec: str) -> tuple[ClassRule, float]:
    """Parse a ``"class OP n:frac"`` spec, e.g. ``"metaphase>=1:0.3"``.

    Returns the underlying :class:`ClassRule` and the target fraction (0-1).

    Raises:
        ValueError: If the spec lacks a ``:fraction`` suffix or the fraction is invalid.
    """
    if ":" not in spec:
        raise ValueError(
            f"Invalid class-fraction rule {spec!r}. Expected '<class><op><int>:<fraction>', e.g. 'metaphase>=1:0.3'."
        )
    rule_part, frac_part = spec.rsplit(":", 1)
    try:
        fraction = float(frac_part)
    except ValueError as exc:
        raise ValueError(f"Invalid class-fraction rule {spec!r}: fraction {frac_part!r} is not a number.") from exc
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"Invalid class-fraction rule {spec!r}: fraction must be in [0, 1], got {fraction}.")
    return parse_class_rule(rule_part), fraction


def parse_class_fraction_rules(specs: Iterable[str]) -> list[tuple[ClassRule, float]]:
    """Parse a list of class-fraction rule strings, ignoring blanks."""
    return [parse_class_fraction_rule(s) for s in specs if s and s.strip()]


def candidates_for_volume(
    vol_tuple: VolumeTuple,
    *,
    planes: tuple[str, ...] = _PLANES,
    anisotropy: float = 1.0,
    min_objects_per_slice: int = 2,
    max_objects_per_slice: int = 0,
    skip_rules: list[ClassRule] | None = None,
    boost_rules: list[ClassRule] | None = None,
) -> list[SliceMeta]:
    """Enumerate candidate slices for a single source volume.

    Pure per-volume work (no cross-volume state) so it can be run concurrently across
    volumes. Applies the object-count range filter and class **skip** rules; tags
    slices satisfying a **boost** rule as priority. Holds no pixel arrays in its result.
    """
    skip_rules = skip_rules or []
    boost_rules = boost_rules or []
    name, image, mask, label_class_map = vol_tuple
    out: list[SliceMeta] = []
    z_dim = int(mask.shape[0])
    for plane in planes:
        for idx, (_img2d, mask2d) in enumerate(iter_plane_slices(image, mask, planes=(plane,), anisotropy=anisotropy)):
            relabeled = cc_label(mask2d)
            n_objects = int(relabeled.max())
            if n_objects < min_objects_per_slice:
                continue
            if max_objects_per_slice and n_objects > max_objects_per_slice:
                continue

            counts: dict[str, int] = {}
            priority = False
            if label_class_map:
                orig = np.unique(mask2d)
                orig = orig[orig != 0]
                cc = count_classes(orig.tolist(), label_class_map)
                if matches_any(cc, skip_rules):
                    continue
                counts = dict(cc)
                priority = matches_any(cc, boost_rules)

            h, w = mask2d.shape[:2]
            out.append(
                SliceMeta(
                    volume=name,
                    plane=plane,
                    slice_index=idx,
                    n_objects=n_objects,
                    height=int(h),
                    width=int(w),
                    z_dim=z_dim,
                    priority=priority,
                    class_counts=counts,
                )
            )
    return out


def enumerate_candidates(
    volumes: Iterable[VolumeTuple],
    *,
    planes: tuple[str, ...] = _PLANES,
    anisotropy: float = 1.0,
    min_objects_per_slice: int = 2,
    max_objects_per_slice: int = 0,
    skip_rules: list[ClassRule] | None = None,
    boost_rules: list[ClassRule] | None = None,
) -> list[SliceMeta]:
    """Enumerate candidate slices and their metadata across all volumes (sequential).

    Thin wrapper over :func:`candidates_for_volume`; the parallel staging path in
    ``trainer.prepare_staging`` calls the per-volume helper directly across a thread pool.
    """
    out: list[SliceMeta] = []
    for vol_i, vol_tuple in enumerate(volumes, start=1):
        logger.info("Scanning slices in source volume %d: %s", vol_i, vol_tuple[0])
        out.extend(
            candidates_for_volume(
                vol_tuple,
                planes=planes,
                anisotropy=anisotropy,
                min_objects_per_slice=min_objects_per_slice,
                max_objects_per_slice=max_objects_per_slice,
                skip_rules=skip_rules,
                boost_rules=boost_rules,
            )
        )
    return out


def _plane_budgets(planes_present: list[str], fractions: dict[str, float], total: int) -> dict[str, int]:
    """Split ``total`` across present planes by fractions (equal split if all zero)."""
    weights = {p: max(0.0, fractions.get(p, 0.0)) for p in planes_present}
    if sum(weights.values()) <= 0:
        weights = dict.fromkeys(planes_present, 1.0)
    norm = sum(weights.values())
    budgets = {p: int(np.floor(total * weights[p] / norm)) for p in planes_present}
    # Distribute rounding remainder to the largest-weight planes.
    remainder = total - sum(budgets.values())
    for p in sorted(planes_present, key=lambda q: weights[q], reverse=True):
        if remainder <= 0:
            break
        budgets[p] += 1
        remainder -= 1
    return budgets


def _take(pool: list[int], k: int, rng: np.random.Generator) -> list[int]:
    """Randomly take up to ``k`` indices from ``pool`` (returns sorted)."""
    if k <= 0 or not pool:
        return []
    if len(pool) <= k:
        return list(pool)
    chosen = rng.choice(len(pool), size=k, replace=False)
    return [pool[i] for i in sorted(chosen.tolist())]


def _select_in_plane(
    plane_idx: list[int],
    metas: list[SliceMeta],
    budget: int,
    class_fraction_rules: list[tuple[ClassRule, float]],
    rng: np.random.Generator,
) -> list[int]:
    """Pick up to ``budget`` slice indices from one plane, honouring class fractions."""
    if budget <= 0 or not plane_idx:
        return []
    if len(plane_idx) <= budget:
        return list(plane_idx)

    chosen: list[int] = []
    remaining = set(plane_idx)

    # Fill class-fraction targets first.
    for rule, fraction in class_fraction_rules:
        target = int(round(fraction * budget)) - sum(1 for i in chosen if rule.is_satisfied(_as_counter(metas[i])))
        if target <= 0:
            continue
        pool = [i for i in remaining if rule.is_satisfied(_as_counter(metas[i]))]
        picked = _take(pool, min(target, budget - len(chosen)), rng)
        chosen.extend(picked)
        remaining.difference_update(picked)
        if len(chosen) >= budget:
            return chosen[:budget]

    # Then prioritise boost slices, then random fill.
    priority_pool = [i for i in remaining if metas[i].priority]
    picked = _take(priority_pool, budget - len(chosen), rng)
    chosen.extend(picked)
    remaining.difference_update(picked)

    if len(chosen) < budget:
        chosen.extend(_take(list(remaining), budget - len(chosen), rng))
    return chosen


def _as_counter(meta: SliceMeta):
    """Adapt a SliceMeta's class_counts to the Counter-like interface ClassRule expects."""
    from collections import Counter

    return Counter(meta.class_counts)


def select_slices(
    candidates: list[SliceMeta],
    *,
    total_slices: int = 0,
    frac_xy: float = 0.0,
    frac_yz: float = 0.0,
    frac_xz: float = 0.0,
    class_fraction_rules: list[tuple[ClassRule, float]] | None = None,
    seed: int = 0,
) -> list[SliceMeta]:
    """Globally select slices honouring budget, plane composition and class fractions.

    ``total_slices <= 0`` keeps all candidates. Plane fractions are interpreted over the
    planes actually present (equal split when all are zero). Selection is deterministic
    for a given ``seed``.
    """
    if not candidates:
        return []
    class_fraction_rules = class_fraction_rules or []
    rng = np.random.default_rng(seed)

    total = total_slices if total_slices and total_slices > 0 else len(candidates)
    total = min(total, len(candidates))

    by_plane: dict[str, list[int]] = {}
    for i, meta in enumerate(candidates):
        by_plane.setdefault(meta.plane, []).append(i)
    planes_present = list(by_plane.keys())

    fractions = {"YX": frac_xy, "YZ": frac_yz, "XZ": frac_xz}
    budgets = _plane_budgets(planes_present, fractions, total)

    selected_idx: list[int] = []
    for plane in planes_present:
        selected_idx.extend(_select_in_plane(by_plane[plane], candidates, budgets[plane], class_fraction_rules, rng))

    # If plane shortfalls left us under budget, top up from any unused candidates.
    if len(selected_idx) < total:
        used = set(selected_idx)
        leftovers = [i for i in range(len(candidates)) if i not in used]
        selected_idx.extend(_take(leftovers, total - len(selected_idx), rng))

    selected_idx.sort()
    return [candidates[i] for i in selected_idx]


def build_wanted_index(selected: list[SliceMeta]) -> dict[tuple[str, str], set[int]]:
    """Index selected slices by ``(volume, plane)`` for a single pass over each volume."""
    wanted: dict[tuple[str, str], set[int]] = {}
    for meta in selected:
        wanted.setdefault((meta.volume, meta.plane), set()).add(meta.slice_index)
    return wanted


def materialize_volume_slices(
    vol_tuple: VolumeTuple,
    wanted: dict[tuple[str, str], set[int]],
    out_dir: Path,
    *,
    anisotropy: float = 1.0,
    crop_size: int = 0,
    mask_filter: str = "_masks.tif",
    seed: int = 0,
) -> int:
    """Write the selected slices for a single volume (parallel-safe: unique filenames).

    Crops are seeded deterministically per ``(volume, plane, slice_index)`` so the
    written slice is reproducible regardless of execution order. Returns the count written.
    """
    name, image, mask, _label_class_map = vol_tuple
    planes_for_vol = {plane for (vol, plane) in wanted if vol == name}
    written = 0
    for plane in planes_for_vol:
        indices = wanted[(name, plane)]
        for idx, (img2d, mask2d) in enumerate(iter_plane_slices(image, mask, planes=(plane,), anisotropy=anisotropy)):
            if idx not in indices:
                continue
            crop_rng = np.random.default_rng(_stable_slice_seed(name, plane, idx, seed))
            img2d, mask2d = _random_crop(img2d, mask2d, crop_size, crop_rng)
            relabeled = cc_label(mask2d).astype(np.uint16)
            base = f"{name}_{plane}_{idx:04d}"
            tifffile.imwrite(str(out_dir / f"{base}.tif"), img2d)
            tifffile.imwrite(str(out_dir / f"{base}{mask_filter}"), relabeled)
            written += 1
    return written


def materialize_slices(
    volumes: Iterable[VolumeTuple],
    selected: list[SliceMeta],
    out_dir: Path,
    *,
    anisotropy: float = 1.0,
    crop_size: int = 0,
    mask_filter: str = "_masks.tif",
    seed: int = 0,
) -> int:
    """Re-extract and write the selected slices to ``out_dir`` (sequential).

    Thin wrapper over :func:`materialize_volume_slices`; the parallel staging path in
    ``trainer.prepare_staging`` calls the per-volume helper directly across a thread pool.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = build_wanted_index(selected)

    written = 0
    for vol_i, vol_tuple in enumerate(volumes, start=1):
        logger.info("Writing selected slices from source volume %d: %s", vol_i, vol_tuple[0])
        written += materialize_volume_slices(
            vol_tuple,
            wanted,
            out_dir,
            anisotropy=anisotropy,
            crop_size=crop_size,
            mask_filter=mask_filter,
            seed=seed,
        )

    logger.info("Materialized %d selected slice(s) to %s", written, out_dir)
    return written


def write_training_set_csv(selected: list[SliceMeta], path: Path, split: str = "train") -> Path:
    """Write the slice-level training-set record CSV (single source of truth)."""
    class_names = sorted({c for m in selected for c in m.class_counts})
    rows = []
    for m in selected:
        row = {
            "split": split,
            "volume": m.volume,
            "plane": m.plane,
            "slice_index": m.slice_index,
            "n_objects": m.n_objects,
            "height": m.height,
            "width": m.width,
            "z_dim": m.z_dim,
            "priority": m.priority,
        }
        for cls in class_names:
            row[f"class_{cls}"] = m.class_counts.get(cls, 0)
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    logger.info("Wrote training-set record (%d rows) to %s", len(rows), path)
    return path
