"""
Merge over-segmented nucleus fragments back into their parent labels.

Targets two failure modes from Cellpose nuclei segmentation when no cell
channel is available to drive harmonization:

1. **Small fragment + large parent** (interphase): a sliver split off the
   parent nucleus, typical relative volume below `relative_volume_pct`
   times the per-timepoint median nucleus volume.

2. **Mitotic 50/50 split**: an interphase-sized nucleus split roughly
   in half across a large 3D boundary face. Size alone cannot
   distinguish this from two genuinely-adjacent nuclei, so we use a
   shape (sphericity) gate: a merge is accepted only when the combined
   shape is more spherical than the worst input piece.

All voxel-touching operations are single-pass and vectorized: per-label
volume and surface area, pairwise face counts and a final LUT remap.
Runs on GPU via CuPy when available, falls back to NumPy on CPU.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


SHIFTS: tuple[tuple[int, int, int], ...] = (
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
)


@dataclass
class MergeAudit:
    """Per-call summary returned alongside the merged mask."""

    rule_a_merges: int = 0
    rule_b_merges: int = 0
    labels_in: int = 0
    labels_out: int = 0
    median_volume: float = 0.0
    pairs: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule_a_merges": self.rule_a_merges,
            "rule_b_merges": self.rule_b_merges,
            "labels_in": self.labels_in,
            "labels_out": self.labels_out,
            "median_volume": self.median_volume,
            "pairs": list(self.pairs),
        }


def merge_oversegmented_nuclei(
    masks: np.ndarray,
    *,
    relative_volume_pct: float = 0.30,
    contact_fraction_min: float = 0.20,
    sphericity_min: float = 0.60,
    sphericity_gain_min: float = 0.02,
    use_gpu: bool = True,
) -> tuple[np.ndarray, MergeAudit]:
    """
    Merge over-segmented 3D nucleus fragments back into their parent labels.

    Parameters
    ----------
    masks : np.ndarray
        3D integer label mask (Z, Y, X). Background is 0. Dense or sparse
        label IDs are both supported.
    relative_volume_pct : float
        Rule A threshold. A label with volume < this fraction of the median
        nucleus volume is eligible as a "fragment" looking for a parent.
    contact_fraction_min : float
        Minimum (shared faces / smaller-label surface area) for two labels
        to be considered as a merge candidate, used by both rules.
    sphericity_min : float
        Rule B floor on the merged shape's isoperimetric sphericity. The
        voxel-face staircase puts the maximum achievable sphericity of a
        voxelized 3D ball near ~0.67, so this default (0.60) is calibrated
        to that regime rather than the continuous-geometry value of 1.0.
    sphericity_gain_min : float
        Rule B gain: the merged shape's sphericity must exceed
        `max(psi_a, psi_b) + sphericity_gain_min`. Prevents merging two
        clearly-distinct adjacent nuclei into a lobed peanut. Calibrated to
        the staircase regime: a hemisphere-vs-sphere gain is typically 0.03-0.04,
        while two separately-touching spheres show a *negative* gain.
    use_gpu : bool
        Use CuPy when available. Falls back to NumPy if CuPy import fails.

    Returns
    -------
    merged : np.ndarray
        Mask with the same shape and dtype as the input, with fragments
        relabeled to their parent. Label IDs are NOT compacted; gaps from
        merged-away labels remain (call `ensure_unique_labels` separately
        if dense IDs are required).
    audit : MergeAudit
        Per-merge audit rows and counts.
    """
    if masks.size == 0:
        return masks, MergeAudit()
    if masks.ndim != 3:
        raise ValueError(f"merge_oversegmented_nuclei expects a 3D mask, got ndim={masks.ndim}")

    xp, on_gpu = _resolve_backend(use_gpu)
    masks_xp = xp.asarray(masks)
    max_label = int(masks_xp.max())
    if max_label == 0:
        return masks, MergeAudit()

    volume = xp.bincount(masks_xp.ravel().astype(xp.int64), minlength=max_label + 1)
    foreground_volume = volume[1:]
    nz = foreground_volume[foreground_volume > 0]
    if nz.size == 0:
        return masks, MergeAudit()
    median_volume = float(_to_host(xp.median(nz)))

    surface, pair_counts = _surface_and_pair_counts(masks_xp, max_label, xp)

    surface_host = _to_host(surface)
    volume_host = _to_host(volume)
    sphericity_host = _sphericity(volume_host, surface_host)

    label_ids = np.flatnonzero(volume_host > 0)
    label_ids = label_ids[label_ids > 0]
    audit = MergeAudit(
        labels_in=int(label_ids.size),
        median_volume=median_volume,
    )
    if pair_counts is None or len(pair_counts) == 0 or label_ids.size < 2:
        audit.labels_out = audit.labels_in
        return masks, audit

    parent: dict[int, int] = {int(lid): int(lid) for lid in label_ids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        # Keep the larger-volume label as the representative so the surviving
        # ID is more likely to be the original parent rather than a fragment.
        if volume_host[ra] >= volume_host[rb]:
            parent[rb] = ra
        else:
            parent[ra] = rb

    fragment_threshold = relative_volume_pct * median_volume

    # Best parent per fragment (Rule A) is chosen by max contact fraction.
    best_parent_for_fragment: dict[int, tuple[float, int]] = {}

    for (a, b), shared in pair_counts.items():
        if shared <= 0:
            continue
        sa = surface_host[a]
        sb = surface_host[b]
        if sa <= 0 or sb <= 0:
            continue
        va = volume_host[a]
        vb = volume_host[b]
        if va <= 0 or vb <= 0:
            continue

        contact_a = shared / sa
        contact_b = shared / sb
        contact_max = max(contact_a, contact_b)

        psi_a = sphericity_host[a]
        psi_b = sphericity_host[b]
        v_merged = va + vb
        s_merged = sa + sb - 2 * shared
        psi_merged = _sphericity_scalar(v_merged, s_merged)

        # Rule A: one side is a small fragment touching the other significantly.
        rule_a_fired = False
        small, large = (a, b) if va <= vb else (b, a)
        small_contact = shared / surface_host[small]
        if volume_host[small] < fragment_threshold and small_contact >= contact_fraction_min:
            prev = best_parent_for_fragment.get(small)
            if prev is None or small_contact > prev[0]:
                best_parent_for_fragment[small] = (small_contact, large)
            rule_a_fired = True

        # Rule B: shape-validated merge for sized labels (e.g. mitotic 50/50).
        rule_b_fired = False
        if (
            contact_max >= contact_fraction_min
            and psi_merged >= sphericity_min
            and psi_merged >= max(psi_a, psi_b) + sphericity_gain_min
        ):
            union(int(a), int(b))
            audit.rule_b_merges += 1
            rule_b_fired = True

        if rule_a_fired or rule_b_fired:
            audit.pairs.append(
                {
                    "a": int(a),
                    "b": int(b),
                    "shared_faces": int(shared),
                    "contact_a": float(contact_a),
                    "contact_b": float(contact_b),
                    "vol_a": int(va),
                    "vol_b": int(vb),
                    "psi_a": float(psi_a),
                    "psi_b": float(psi_b),
                    "psi_merged": float(psi_merged),
                    "rule": "B" if rule_b_fired and not rule_a_fired else ("AB" if rule_b_fired else "A"),
                }
            )

    for fragment_id, (_, parent_id) in best_parent_for_fragment.items():
        union(int(fragment_id), int(parent_id))
        audit.rule_a_merges += 1

    lut_host = np.arange(max_label + 1, dtype=masks.dtype)
    changed = False
    for lid in label_ids:
        root = find(int(lid))
        if root != lid:
            lut_host[lid] = root
            changed = True

    if not changed:
        audit.labels_out = audit.labels_in
        return masks, audit

    lut_xp = xp.asarray(lut_host)
    merged_xp = lut_xp[masks_xp]
    merged = _to_host(merged_xp)

    if on_gpu:
        _free_gpu_pool()

    new_labels = np.unique(merged)
    audit.labels_out = int((new_labels > 0).sum())
    return merged, audit


def _resolve_backend(use_gpu: bool) -> tuple[Any, bool]:
    if use_gpu:
        try:
            import cupy as cp

            return cp, True
        except ImportError:
            logger.info("CuPy unavailable; merge_oversegmented_nuclei falling back to NumPy")
    return np, False


def _to_host(arr: Any) -> np.ndarray:
    """Move a CuPy/NumPy array (or 0-d) onto the host as a NumPy value."""
    if isinstance(arr, np.ndarray):
        return arr
    try:
        import cupy as cp

        if isinstance(arr, cp.ndarray):
            return cp.asnumpy(arr)
    except ImportError:
        pass
    return np.asarray(arr)


def _free_gpu_pool() -> None:
    try:
        import cupy as cp

        cp.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass


def _surface_and_pair_counts(
    masks_xp: Any,
    max_label: int,
    xp: Any,
) -> tuple[Any, dict[tuple[int, int], int]]:
    """Compute per-label surface area and pairwise shared-face counts.

    Single sweep over the 6-neighborhood: each shift contributes to a
    bincount over the centre voxel's label (surface area) and to a
    combined-key count of (min, max) label pairs (pair faces). The
    wrap-around edge slab introduced by ``roll`` is zeroed before
    comparison so it cannot create spurious boundaries.

    Returns
    -------
    surface : array of shape (max_label+1,)
        Per-label surface area in voxel faces.
    pair_counts : dict[(int, int), int]
        Shared face count between every touching (min(a,b), max(a,b))
        pair, with each face counted once (the 2x double-count from
        symmetric shifts is divided out).
    """
    stride = max_label + 1
    surface = xp.zeros(max_label + 1, dtype=xp.int64)
    pair_key_accum: list[Any] = []

    for dz, dy, dx in SHIFTS:
        shifted = xp.roll(masks_xp, shift=(dz, dy, dx), axis=(0, 1, 2))
        if dz == 1:
            shifted[0, :, :] = 0
        elif dz == -1:
            shifted[-1, :, :] = 0
        if dy == 1:
            shifted[:, 0, :] = 0
        elif dy == -1:
            shifted[:, -1, :] = 0
        if dx == 1:
            shifted[:, :, 0] = 0
        elif dx == -1:
            shifted[:, :, -1] = 0

        diff = masks_xp != shifted
        self_boundary = (masks_xp > 0) & diff
        if bool(self_boundary.any()):
            surface += xp.bincount(
                masks_xp[self_boundary].astype(xp.int64),
                minlength=max_label + 1,
            )

        pair_mask = self_boundary & (shifted > 0)
        if bool(pair_mask.any()):
            a = masks_xp[pair_mask].astype(xp.int64)
            b = shifted[pair_mask].astype(xp.int64)
            lo = xp.minimum(a, b)
            hi = xp.maximum(a, b)
            pair_key_accum.append(lo * stride + hi)

        del shifted, diff, self_boundary

    pair_counts: dict[tuple[int, int], int] = {}
    if pair_key_accum:
        all_keys = xp.concatenate(pair_key_accum)
        unique_keys, counts = xp.unique(all_keys, return_counts=True)
        unique_keys_host = _to_host(unique_keys).astype(np.int64)
        counts_host = _to_host(counts).astype(np.int64)
        # Each shared face is encountered twice across opposing shifts.
        for key, count in zip(unique_keys_host, counts_host):
            a = int(key // stride)
            b = int(key % stride)
            shared = int(count) // 2
            if shared > 0:
                pair_counts[(a, b)] = shared

    return surface, pair_counts


def _sphericity(volume: np.ndarray, surface: np.ndarray) -> np.ndarray:
    """Vectorized isoperimetric sphericity per label."""
    coef = math.pi ** (1.0 / 3.0)
    psi = np.zeros_like(volume, dtype=np.float64)
    safe = (volume > 0) & (surface > 0)
    if safe.any():
        v = volume[safe].astype(np.float64)
        s = surface[safe].astype(np.float64)
        psi[safe] = coef * np.power(6.0 * v, 2.0 / 3.0) / s
    return psi


def _sphericity_scalar(volume: float, surface: float) -> float:
    if volume <= 0 or surface <= 0:
        return 0.0
    return (math.pi ** (1.0 / 3.0)) * ((6.0 * volume) ** (2.0 / 3.0)) / surface
