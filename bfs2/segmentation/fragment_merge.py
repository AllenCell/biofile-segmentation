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

Voxels are read only to measure per-label statistics -- volume, exposed faces,
the faces each touching pair shares, and the bounding box -- one z-slab at a
time, with one halo plane carrying the faces between slabs. Every one of them
is an exact integer sum, minimum or maximum over voxels, so the slabs add up to
the whole-volume values bit for bit. The rules, the post-merge volume filter and
any further rounds then work on those statistics alone: a merge only relabels
voxels, so every statistic of the merged mask is a sum, minimum or maximum over
its members (a merged surface loses the faces its members shared). The result is
one label LUT, applied in a second slab pass. GPU and host memory are bounded by
the slab, not the volume: the whole-volume version raised GPU use by 7-8 GB on a
702x970x1014 lattice frame and could not run out of core at all.

Runs on GPU via CuPy when available, falls back to NumPy on CPU.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_INT64_MAX = np.iinfo(np.int64).max

#: Bytes per voxel of a statistics slab beyond twice the mask's itemsize (the slab and one comparison
#: temporary): a bool face mask, NumPy's intp copy inside bincount, and the boundary voxels' int64
#: coordinates and pair keys (a few % of the voxels on real masks).
STATS_BYTES_PER_VOXEL = 12
#: ... of a relabel slab beyond twice the itemsize (the slab and its relabelled copy): NumPy's intp copy
#: of the indices.
RELABEL_BYTES_PER_VOXEL = 8
#: Host bytes per voxel of a GPU slab, in units of the itemsize: the slab read (a copy for a memory map or
#: an out-of-core volume), its download, and an out-of-core volume's upsampling.
GPU_HOST_ITEMS_PER_VOXEL = 4
#: Fraction of free device memory (plus the CuPy pool's cached blocks) an automatic GPU budget takes.
GPU_HEADROOM = 0.5
#: Fraction of available host RAM an automatic host budget takes.
HOST_HEADROOM = 0.25
#: Ceiling on an automatic budget. Larger slabs buy nothing: the GPU pass is saturated well below it.
AUTO_BUDGET_CAP = 1 << 30
#: Pair rows held before the per-slab lists are summed into one.
_PAIR_CONSOLIDATE = 1 << 22


@dataclass
class MergeAudit:
    """Per-call summary returned alongside the merged mask."""

    rule_a_merges: int = 0
    rule_b_merges: int = 0
    rule_c_merges: int = 0
    rule_d_merges: int = 0
    rule_e_merges: int = 0
    rule_a_blocked_by_ceiling: int = 0
    bridges_blocked: int = 0
    labels_in: int = 0
    labels_out: int = 0
    labels_filtered: int = 0
    median_volume: float = 0.0
    pairs: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule_a_merges": self.rule_a_merges,
            "rule_b_merges": self.rule_b_merges,
            "rule_c_merges": self.rule_c_merges,
            "rule_d_merges": self.rule_d_merges,
            "rule_e_merges": self.rule_e_merges,
            "rule_a_blocked_by_ceiling": self.rule_a_blocked_by_ceiling,
            "bridges_blocked": self.bridges_blocked,
            "labels_in": self.labels_in,
            "labels_out": self.labels_out,
            "labels_filtered": self.labels_filtered,
            "median_volume": self.median_volume,
            "pairs": list(self.pairs),
        }


@dataclass(frozen=True)
class _Rules:
    """merge_oversegmented_nuclei's thresholds (see its docstring)."""

    relative_volume_pct: float
    absorb_union_median_factor: float
    contact_fraction_min: float
    sphericity_min: float
    sphericity_gain_min: float
    cross_contact_min: float
    cross_contact_psi_max: float
    cross_contact_psi_drop_max: float
    cross_contact_vol_max_pct: float
    union_volume_max: int
    union_contact_fraction_min: float
    min_volume_abs: int
    min_volume_rel: float
    audit_misses: bool


@dataclass
class _LabelStats:
    """Per-label statistics of a mask, indexed by label id (size = max label + 1; [0] is background).

    ``surface`` counts voxel faces whose neighbour holds a different value, the volume edge included;
    ``bbox_lo`` / ``bbox_hi`` are ``find_objects``' slice starts and stops per axis (z, y, x), meaningful
    where ``volume > 0``; the pairs are every two touching labels ``a < b`` with their shared face count,
    sorted by ``(a, b)``.
    """

    volume: np.ndarray
    surface: np.ndarray
    bbox_lo: np.ndarray
    bbox_hi: np.ndarray
    pair_a: np.ndarray
    pair_b: np.ndarray
    pair_n: np.ndarray


@dataclass
class _SlabPlan:
    """How a pass streamed the volume (logged, and read by tests)."""

    planes: int
    slabs: int = 0
    halvings: int = 0
    device: str = "CPU"
    cpu_fallback: bool = False
    gpu_pool_peak: int = 0

    def describe(self) -> str:
        text = f"{self.slabs} slabs of <= {self.planes} planes on {self.device}"
        if self.halvings:
            text += f", {self.halvings} OOM halvings"
        if self.cpu_fallback:
            text += ", NumPy after a one-plane OOM"
        if self.gpu_pool_peak:
            text += f", pool peak {self.gpu_pool_peak / 2**30:.2f} GiB"
        return text


def merge_oversegmented_nuclei(
    masks: Any,
    *,
    relative_volume_pct: float = 0.30,
    absorb_union_median_factor: float = 2.0,
    contact_fraction_min: float = 0.20,
    sphericity_min: float = 0.60,
    sphericity_gain_min: float = 0.02,
    cross_contact_min: float = 0.40,
    cross_contact_psi_max: float = 0.50,
    cross_contact_psi_drop_max: float = 0.15,
    cross_contact_vol_max_pct: float = 0.70,
    union_volume_max: int = 0,
    union_contact_fraction_min: float = 0.10,
    min_volume_abs: int = 0,
    min_volume_rel: float = 0.0,
    audit_misses: bool = False,
    use_gpu: bool = True,
    max_rounds: int = 1,
    gpu_budget_bytes: int | None = None,
    host_budget_bytes: int | None = None,
) -> tuple[Any, MergeAudit]:
    """
    Merge over-segmented 3D nucleus fragments back into their parent labels.

    Parameters
    ----------
    masks : np.ndarray or OocMasks
        3D integer label mask (Z, Y, X). Background is 0. Dense or sparse
        label IDs are both supported. An in-memory array, a memory map, or an
        out-of-core volume (``bfs2.segmentation.ooc.OocMasks``); it is read one
        z-slab at a time and never modified.
    relative_volume_pct : float
        Rule A threshold. A label with volume < this fraction of the median
    absorb_union_median_factor : float
        Ceiling on a Rule A absorption, as a multiple of the population
        median volume. ``0`` disables it. Rule A used to union on contact
        alone, so a fragment could be glued onto an already over-merged
        nucleus and make it larger still; the ceiling refuses that while
        leaving a genuine fragment-on-nucleus merge (~1.2x median) alone.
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
    cross_contact_min : float
        Rule C threshold. The "stacking axis" between two labels is the axis
        where their bounding boxes overlap least; the cross-section on the
        other two axes is what their joint face would naturally span if
        they were stacked chunks of the same object. Rule C fires when
        `shared / min(cross_section_a, cross_section_b) >= this`. Robust
        for elongated shapes (metaphase chromatin sliced crosswise: shared
        face ≈ full cross-section, ratio near 1.0) while two genuinely
        separate touching nuclei share only a small tangent disk relative
        to either cross-section. The cross-section ratio alone is not
        sufficient: paired sphericity guards below also gate Rule C.
    cross_contact_psi_max : float
        Rule C sphericity precondition: at least one of the two pieces
        must have individual sphericity below this value for Rule C to
        fire. Metaphase halves are hemispherical (psi ~0.30–0.45);
        finished interphase nuclei are individually spherical
        (psi ~0.55–0.65). Without this guard, Rule C over-merges
        adjacent intact nuclei whose contact face passes
        `cross_contact_min`.
    cross_contact_psi_drop_max : float
        Rule C merge-quality ceiling: `psi_merged` must be at least
        `max(psi_a, psi_b) - this` for Rule C to fire. Calibrated for
        genuinely-elongated fragment merges (e.g. mid-metaphase
        chromatin trios) which can drop psi 0.06-0.11 when reunited,
        while two distinct spherical neighbours pass the
        `cross_contact_psi_max` guard only if one is already non-
        spherical (typical of debris pairs, which Rule A handles).
    cross_contact_vol_max_pct : float
        Rule C fragment-volume ceiling: ``max(vol_a, vol_b)`` must be
        below ``this * median_nucleus_volume`` for Rule C to fire.
        Real fragments are by definition smaller than a typical
        nucleus; if both pieces are at or above median size they are
        almost certainly distinct intact nuclei whose contact face
        merely happens to look stacked. Default 0.70 leaves clear
        headroom for half-divided / metaphase pieces (typically
        20-50 % of median) while gating out pressed-together intact
        neighbours where individual psi is too close to the
        `cross_contact_psi_max` threshold to discriminate alone.
    union_volume_max : int
        Rule D ceiling, in VOXELS. Zero disables the rule (the default, so
        existing callers are unchanged). Two touching labels merge when their
        COMBINED volume stays under this ceiling and their contact clears
        `contact_fraction_min`.

        This is a stoichiometric argument rather than a geometric one, and it
        catches what Rules B and C cannot: an anaphase/telophase figure whose
        halves are neither small relative to the median (Rule A), nor made more
        spherical by merging (Rule B rejects it -- a dumbbell is less spherical
        than either lobe), nor reliably crosswise-sliced (Rule C). Set the
        ceiling below twice the smallest real interphase nucleus and two pieces
        that sum under it cannot BE two nuclei, whatever their shape.

        Measured on a 200-timepoint lattice H2B series (interphase 600-1400 um3):
        at a 1000 um3 ceiling, touching pairs split cleanly -- pairs under the
        ceiling had median contact fraction 0.11-0.19 while the 3000 pairs above
        it sat at 0.03-0.04 -- and the rule fired ~1.8 times per timepoint.
        Contact fraction alone does NOT separate them: genuine neighbours reach
        0.14-0.16, so the volume ceiling is what makes the test safe.
    union_contact_fraction_min : float
        Rule D's own contact gate, deliberately looser than
        `contact_fraction_min` (0.20): the VOLUME ceiling is what makes Rule D
        safe, so the contact test only has to exclude incidental single-voxel
        touches. Measured on lattice H2B, real fragment pairs sit at 0.11-0.19,
        so the 0.20 used by the other rules would reject almost all of them.
    max_rounds : int
        Re-run the whole rule set on the merged result, up to this many times,
        stopping as soon as a round changes nothing. One round is single-pass:
        volumes, surfaces and contacts are all measured BEFORE any merging, so a
        piece that only becomes mergeable once a neighbouring merge has changed
        the geometry is never revisited. Measured on a lattice H2B series, a
        hand-run chain of four successive passes removed ~0.5 objects per frame
        more than one pass, which compounded into ~40 fewer spurious tracks
        across 200 timepoints.
    min_volume_abs : int
        Post-merge absolute volume floor in voxels. Labels whose
        final volume (after merging) is strictly below this are
        removed from the output (set to background). Default 0
        disables the filter. Combined with `min_volume_rel` via OR
        semantics: a label is removed if it falls below *either*
        threshold.
    min_volume_rel : float
        Post-merge relative volume floor as a fraction of the
        post-merge median nucleus volume. Labels whose final volume
        is below `this * median_post_merge` are removed. Default 0.0
        disables the filter. Use this to drop apoptotic debris (e.g.
        0.10-0.20 strips pieces under 10-20 % of a typical nucleus).
        The median is recomputed after merging so reunited fragments
        do not inflate the threshold.
    audit_misses : bool
        If True, also record pairs that passed `cross_contact_min` but
        were rejected by the sphericity guards (`cross_contact_psi_max`
        or `cross_contact_psi_drop_max`), tagged with ``rule="C-miss"``.
        Lets the user see why a candidate metaphase did not merge so
        thresholds can be tuned from real data rather than blind. No
        effect on merging behaviour; affects only the audit listing.
    use_gpu : bool
        Use CuPy when available. Falls back to NumPy if CuPy import fails.
    gpu_budget_bytes, host_budget_bytes : int, optional
        Device and host memory a slab may use. ``None`` sizes them from what is
        free (``GPU_HEADROOM`` of free VRAM plus the CuPy pool's cached blocks,
        ``HOST_HEADROOM`` of available RAM, each capped at ``AUTO_BUDGET_CAP``).
        A slab that runs the device out of memory is retried at half the planes,
        and at one plane the rest runs on NumPy. The result does not depend on
        the slab size.

    Returns
    -------
    merged : np.ndarray or OocMasks
        Mask with the same shape and dtype as the input, with fragments
        relabeled to their parent (the input itself when nothing changed; for
        an out-of-core input, the same volume under a new label map). Label IDs are NOT compacted; gaps from
        merged-away labels remain (call `ensure_unique_labels` separately
        if dense IDs are required).
    audit : MergeAudit
        Per-merge audit rows and counts.
    """
    rules = _Rules(
        relative_volume_pct=relative_volume_pct,
        absorb_union_median_factor=absorb_union_median_factor,
        contact_fraction_min=contact_fraction_min,
        sphericity_min=sphericity_min,
        sphericity_gain_min=sphericity_gain_min,
        cross_contact_min=cross_contact_min,
        cross_contact_psi_max=cross_contact_psi_max,
        cross_contact_psi_drop_max=cross_contact_psi_drop_max,
        cross_contact_vol_max_pct=cross_contact_vol_max_pct,
        union_volume_max=union_volume_max,
        union_contact_fraction_min=union_contact_fraction_min,
        min_volume_abs=min_volume_abs,
        min_volume_rel=min_volume_rel,
        audit_misses=audit_misses,
    )
    if masks is None:
        # Honour the declared return type rather than propagating None to callers.
        return np.zeros((0, 0, 0), dtype=np.uint16), MergeAudit()
    if masks.size == 0:
        return masks, MergeAudit()
    if masks.ndim != 3:
        raise ValueError(f"merge_oversegmented_nuclei expects a 3D mask, got ndim={masks.ndim}")

    t0 = time.perf_counter()
    stats, stats_plan = _measure(masks, use_gpu, gpu_budget_bytes, host_budget_bytes)
    t_stats = time.perf_counter() - t0
    labels = np.flatnonzero(stats.volume)
    labels = labels[labels > 0]
    lut = np.arange(stats.volume.size, dtype=np.int64)

    if max_rounds > 1:
        # Each round sees the previous round's output, exactly as re-running the merge on it would.
        current = stats
        audit = MergeAudit()
        for round_index in range(max_rounds):
            round_lut, round_audit, current = _merge_round(current, rules)
            _compose(lut, round_lut)
            info = round_audit.as_dict()
            audit.rule_a_merges += info["rule_a_merges"]
            audit.rule_b_merges += info["rule_b_merges"]
            audit.rule_c_merges += info["rule_c_merges"]
            audit.rule_d_merges += info["rule_d_merges"]
            audit.rule_e_merges += info["rule_e_merges"]
            audit.rule_a_blocked_by_ceiling += info.get("rule_a_blocked_by_ceiling", 0)
            audit.bridges_blocked += info.get("bridges_blocked", 0)
            audit.labels_filtered += info["labels_filtered"]
            audit.pairs.extend(info["pairs"])
            if round_index == 0:
                audit.labels_in = info["labels_in"]
                audit.median_volume = info["median_volume"]
            audit.labels_out = info["labels_out"]
            if info["labels_out"] == info["labels_in"]:
                break  # fixed point reached
    else:
        round_lut, audit, _ = _merge_round(stats, rules)
        _compose(lut, round_lut)

    out = masks
    write_plan = None
    t1 = time.perf_counter()
    if bool((lut[labels] != labels).any()):
        table = lut.astype(masks.dtype)  # every value is an existing label id, so the mask dtype holds it
        if isinstance(masks, np.ndarray):
            out, write_plan = _relabel(masks, table, use_gpu, gpu_budget_bytes, host_budget_bytes)
        else:  # out of core (OocMasks): the merge becomes its label map, no voxel is rewritten
            out = masks.relabeled(table)
    t_write = time.perf_counter() - t1
    logger.info(
        f"fragment merge {tuple(masks.shape)} {np.dtype(masks.dtype)}: {audit.labels_in} -> {audit.labels_out} labels; "
        f"statistics {stats_plan.describe()} [{t_stats:.2f}s]; "
        + (
            f"relabel {write_plan.describe()} [{t_write:.2f}s]"
            if write_plan is not None
            else ("relabel as a label map" if out is not masks else "nothing to relabel")
        )
    )
    return out, audit


def _merge_round(stats: _LabelStats, rules: _Rules) -> tuple[np.ndarray, MergeAudit, _LabelStats]:
    """One pass of the rules over ``stats``: ``(lut, audit, statistics of the result)``.

    ``lut`` (int64, one entry per label id) sends every label to its merged id, or 0 when the post-merge
    volume filter removed it.
    """
    volume_host = stats.volume
    max_label = volume_host.size - 1
    if max_label == 0:
        return _finish_round(stats, None, MergeAudit(), rules)

    foreground_volume = volume_host[1:]
    nz = foreground_volume[foreground_volume > 0]
    if nz.size == 0:
        return _finish_round(stats, None, MergeAudit(), rules)
    median_volume = float(np.median(nz))

    surface_host = stats.surface
    sphericity_host = _sphericity(volume_host, surface_host)
    pair_counts: dict[tuple[int, int], int] = {
        (a, b): n for a, b, n in zip(stats.pair_a.tolist(), stats.pair_b.tolist(), stats.pair_n.tolist(), strict=True)
    }

    label_ids = np.flatnonzero(volume_host > 0)
    label_ids = label_ids[label_ids > 0]
    audit = MergeAudit(
        labels_in=int(label_ids.size),
        median_volume=median_volume,
    )
    if len(pair_counts) == 0 or label_ids.size < 2:
        return _finish_round(stats, None, audit, rules)

    relative_volume_pct = rules.relative_volume_pct
    absorb_union_median_factor = rules.absorb_union_median_factor
    contact_fraction_min = rules.contact_fraction_min
    sphericity_min = rules.sphericity_min
    sphericity_gain_min = rules.sphericity_gain_min
    cross_contact_min = rules.cross_contact_min
    cross_contact_psi_max = rules.cross_contact_psi_max
    cross_contact_psi_drop_max = rules.cross_contact_psi_drop_max
    cross_contact_vol_max_pct = rules.cross_contact_vol_max_pct
    union_volume_max = rules.union_volume_max
    union_contact_fraction_min = rules.union_contact_fraction_min
    audit_misses = rules.audit_misses

    parent: dict[int, int] = {int(lid): int(lid) for lid in label_ids}
    fragment_threshold = relative_volume_pct * median_volume

    # Per-component bookkeeping for the bridge guard: total volume and how many
    # nucleus-sized members (at or above the fragment threshold) each holds.
    comp_volume: dict[int, float] = {int(lid): float(volume_host[int(lid)]) for lid in label_ids}
    comp_cores: dict[int, int] = {int(lid): int(volume_host[int(lid)] >= fragment_threshold) for lid in label_ids}
    # A merged object bigger than this cannot be ONE nucleus reassembled from pieces.
    one_nucleus_max = float(union_volume_max) if union_volume_max > 0 else median_volume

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
            root, gone = ra, rb
        else:
            parent[ra] = rb
            root, gone = rb, ra
        comp_volume[root] += comp_volume.pop(gone)
        comp_cores[root] += comp_cores.pop(gone)

    def bridges_two_nuclei(a: int, b: int) -> bool:
        """True when joining a-b would fuse two nuclei through a small piece.

        The rules judge one interface at a time and union-find is transitive, so
        a debris or bead piece that passes against nucleus 1 and again against
        nucleus 2 used to fuse both nuclei. On the AICS61 lattice series 9 of 14
        confirmed merges were made that way (a 28-206 um3 piece between two
        700-1170 um3 nuclei). A direct nucleus-nucleus decision (both labels at
        or above the fragment threshold, e.g. two mitotic halves) is not a
        bridge, and a result no bigger than one nucleus is still allowed, so a
        mitotic nucleus shattered into several pieces still reassembles.
        """
        ra, rb = find(a), find(b)
        if ra == rb or not (comp_cores[ra] and comp_cores[rb]):
            return False
        direct = volume_host[a] >= fragment_threshold and volume_host[b] >= fragment_threshold
        return not direct and comp_volume[ra] + comp_volume[rb] > one_nucleus_max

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

        # A pair whose union would fuse two nuclei through a small piece is
        # refused by every rule below (see bridges_two_nuclei).
        if bridges_two_nuclei(int(a), int(b)):
            audit.bridges_blocked += 1
            continue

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

        # Rule C: cross-section-fill override for non-spherical merges
        # (e.g. metaphase chromatin split crosswise). For two chunks of one
        # elongated object, the joint face spans the full cross-section of
        # the narrower piece; two distinct nuclei share only a tangent disk.
        # Sphericity guards prevent over-merging neighbours whose contact
        # passes the cross-section threshold but whose individual shapes
        # are already finished spheres.
        rule_c_fired = False
        rule_c_missed = False
        cross_contact = 0.0
        if not rule_b_fired:
            cross_section_a, cross_section_b = _pair_cross_sections(stats.bbox_lo, stats.bbox_hi, int(a), int(b))
            if cross_section_a > 0 and cross_section_b > 0:
                cross_contact = shared / min(cross_section_a, cross_section_b)
                looks_like_fragment = min(psi_a, psi_b) < cross_contact_psi_max
                merge_not_degraded = psi_merged >= max(psi_a, psi_b) - cross_contact_psi_drop_max
                not_both_intact = max(va, vb) < cross_contact_vol_max_pct * median_volume
                cross_contact_passed = cross_contact >= cross_contact_min
                if cross_contact_passed and looks_like_fragment and merge_not_degraded and not_both_intact:
                    union(int(a), int(b))
                    audit.rule_c_merges += 1
                    rule_c_fired = True
                elif audit_misses and cross_contact_passed and not rule_a_fired:
                    # Pair cleared the contact threshold but was rejected by one
                    # of the guards (sphericity or fragment-volume); surface it
                    # so the user can see which threshold to nudge.
                    rule_c_missed = True

        # Rule D: volume stoichiometry. Two pieces that TOGETHER are too small to
        # be two nuclei are one nucleus, regardless of the shape they make -- the
        # case Rule B structurally cannot accept, because merging the two halves
        # of a dumbbell lowers sphericity.
        # The ceiling applies to the COMPONENTS being joined, not the two labels: judged
        # pairwise, A-B and then B-C each pass while the A-B-C result exceeds it.
        rule_d_fired = False
        root_a, root_b = find(int(a)), find(int(b))
        rule_d_volume = v_merged if root_a == root_b else comp_volume[root_a] + comp_volume[root_b]
        if (
            union_volume_max > 0
            and not rule_b_fired
            and not rule_c_fired
            and rule_d_volume <= union_volume_max
            and contact_max >= union_contact_fraction_min
        ):
            union(int(a), int(b))
            audit.rule_d_merges += 1
            rule_d_fired = True

        if rule_a_fired or rule_b_fired or rule_c_fired or rule_d_fired or rule_c_missed:
            if rule_c_missed and not (rule_a_fired or rule_b_fired or rule_c_fired or rule_d_fired):
                rule_label = "C-miss"
            else:
                rule_label = "".join(
                    tag
                    for tag, fired in (
                        ("A", rule_a_fired),
                        ("B", rule_b_fired),
                        ("C", rule_c_fired),
                        ("D", rule_d_fired),
                    )
                    if fired
                )
            audit.pairs.append(
                {
                    "a": int(a),
                    "b": int(b),
                    "shared_faces": int(shared),
                    "contact_a": float(contact_a),
                    "contact_b": float(contact_b),
                    "cross_contact": float(cross_contact),
                    "vol_a": int(va),
                    "vol_b": int(vb),
                    "psi_a": float(psi_a),
                    "psi_b": float(psi_b),
                    "psi_merged": float(psi_merged),
                    "rule": rule_label,
                }
            )

    # Rule A had NO ceiling: it absorbed a fragment into its best-contact
    # neighbour on contact alone, so a piece could be glued onto a nucleus that
    # was already an over-merge. Measured on two real lattice frames, that is
    # exactly what happened -- the largest object went 1934 -> 2072 um3 and
    # 1759 -> 2491, i.e. the merge step made the over-segmentation worse rather
    # than better, and the result then "split" a frame later and cost a track.
    #
    # The ceiling is expressed against the population median the caller already
    # computes, not an absolute volume, so it carries across datasets and needs
    # no new configuration. A genuine fragment landing on a genuine nucleus stays
    # well inside it (a 250 um3 piece on an 800 um3 parent is 1.2x a 884 um3
    # median); only an already-oversized parent trips it.
    #
    # Volumes are tracked per COMPONENT, because Rules B-D have already merged
    # labels and several fragments can target the same parent -- charging each
    # union against the single label's volume would let a component grow past the
    # ceiling one fragment at a time.
    component_volume: dict[int, float] = {}
    for lid in label_ids:
        root = find(int(lid))
        component_volume[root] = component_volume.get(root, 0.0) + float(volume_host[int(lid)])

    absorb_ceiling = absorb_union_median_factor * median_volume if absorb_union_median_factor > 0 else 0.0
    # Strongest interface first, so when the ceiling refuses a fragment it is the
    # weakest attachment that loses rather than whichever happened to be iterated.
    for fragment_id, (_, parent_id) in sorted(best_parent_for_fragment.items(), key=lambda kv: -kv[1][0]):
        root_f, root_p = find(int(fragment_id)), find(int(parent_id))
        if root_f == root_p:
            continue
        if bridges_two_nuclei(int(fragment_id), int(parent_id)):
            audit.bridges_blocked += 1
            continue
        merged_volume = component_volume.get(root_f, 0.0) + component_volume.get(root_p, 0.0)
        if absorb_ceiling > 0 and merged_volume > absorb_ceiling:
            audit.rule_a_blocked_by_ceiling += 1
            continue
        union(int(fragment_id), int(parent_id))
        new_root = find(int(fragment_id))
        component_volume.pop(root_f, None)
        component_volume.pop(root_p, None)
        component_volume[new_root] = merged_volume
        audit.rule_a_merges += 1

    # Rule E: cluster-level stoichiometry, for a nucleus shattered into 3+ pieces.
    #
    # The pairwise rules judge one interface at a time, so a cluster whose members
    # touch each other weakly is only partly reassembled: measured on real lattice
    # frames, a 4-piece mitotic nucleus had interfaces at 0.032, 0.072 and 0.176 of
    # the smaller surface, so Rule D's 0.10 gate joined one pair and left the rest.
    # The stoichiometric argument is about the WHOLE cluster, not the interfaces:
    # a connected group of sub-interphase pieces that touches no full-sized nucleus
    # and sums to less than one nucleus cannot be several nuclei. Merge the group.
    #
    # Requires the cluster to be self-contained -- no member touching a label at or
    # above the fragment threshold -- so this can never pull a piece off a real
    # neighbouring nucleus; that case is Rule A's, and it has already run.
    if union_volume_max > 0:
        neighbours_of: dict[int, set[int]] = {}
        for (a, b), shared in pair_counts.items():
            if shared > 0:
                neighbours_of.setdefault(a, set()).add(b)
                neighbours_of.setdefault(b, set()).add(a)
        small_labels = {int(lid) for lid in label_ids if volume_host[int(lid)] < fragment_threshold}
        visited: set[int] = set()
        for seed in sorted(small_labels):
            if seed in visited:
                continue
            component, stack, touches_big = {seed}, [seed], False
            visited.add(seed)
            while stack:
                label_now = stack.pop()
                for neighbour in neighbours_of.get(label_now, ()):
                    if neighbour not in small_labels:
                        touches_big = True
                    elif neighbour not in visited:
                        visited.add(neighbour)
                        component.add(neighbour)
                        stack.append(neighbour)
            if touches_big or len(component) < 3:
                continue
            if sum(volume_host[c] for c in component) > union_volume_max:
                continue
            members = sorted(component)
            for other in members[1:]:
                union(members[0], other)
            audit.rule_e_merges += len(members) - 1

    lut = np.arange(max_label + 1, dtype=np.int64)
    changed = False
    for lid in label_ids:
        root = find(int(lid))
        if root != lid:
            lut[lid] = root
            changed = True

    return _finish_round(stats, lut if changed else None, audit, rules)


def _finish_round(
    stats: _LabelStats, merge_lut: np.ndarray | None, audit: MergeAudit, rules: _Rules
) -> tuple[np.ndarray, MergeAudit, _LabelStats]:
    """Apply the post-merge volume filter (if requested) and tally ``labels_out``, on every return path."""
    merged = stats if merge_lut is None else _relabel_stats(stats, merge_lut)
    lut = np.arange(stats.volume.size, dtype=np.int64) if merge_lut is None else merge_lut
    if rules.min_volume_abs > 0 or rules.min_volume_rel > 0:
        removed, filtered_rows = _post_merge_volume_filter(
            merged, min_volume_abs=rules.min_volume_abs, min_volume_rel=rules.min_volume_rel
        )
        audit.labels_filtered = len(filtered_rows)
        audit.pairs.extend(filtered_rows)
        if removed.size:
            drop = np.arange(merged.volume.size, dtype=np.int64)
            drop[removed] = 0
            merged = _relabel_stats(merged, drop)
            _compose(lut, drop)
    audit.labels_out = int(np.count_nonzero(merged.volume[1:]))
    return lut, audit, merged


def _post_merge_volume_filter(
    stats: _LabelStats, *, min_volume_abs: int, min_volume_rel: float
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """The labels whose post-merge volume falls below either threshold, and their audit rows.

    Median is computed over post-merge nonzero label volumes (so reunited
    fragments contribute their merged size, not their original pre-merge
    pieces). Removal semantics is OR: a label is removed if either the
    absolute or the relative threshold rejects it. Returns one
    ``rule="filtered"`` audit row per removed label so the CSV writer can
    surface which labels were dropped and at what volume.

    A sub-threshold label that still ATTACHES to another label is spared. The
    floor exists to delete free-floating debris and beads; a small label fused
    to a nucleus is a piece of that nucleus, and deleting it removes real
    nuclear volume. Measured on a lattice H2B series, mitotic nuclei shattered
    into 3-4 pieces were reassembled by the merge rules but then lost 20-42% of
    their volume here, because the pieces the rules could not merge were below
    the floor and deleted -- a 318 um3 nucleus was recorded as 183 um3, which
    misclassifies it and invents a volume loss at division. "Attached" is read
    from the pair statistics: a label shares a face with another label exactly
    when it appears in a pair.
    """
    bincount = stats.volume
    empty = np.zeros(0, dtype=np.int64)
    if bincount.size <= 1:
        return empty, []
    fg_volumes = bincount[1:]
    nonzero = fg_volumes[fg_volumes > 0]
    if nonzero.size == 0:
        return empty, []
    median_vol = float(np.median(nonzero))

    abs_threshold = float(min_volume_abs) if min_volume_abs > 0 else 0.0
    rel_threshold = min_volume_rel * median_vol if min_volume_rel > 0 else 0.0
    threshold = max(abs_threshold, rel_threshold)
    if threshold <= 0:
        return empty, []

    label_ids_to_remove = np.flatnonzero((bincount > 0) & (bincount < threshold))
    label_ids_to_remove = label_ids_to_remove[label_ids_to_remove > 0]
    if label_ids_to_remove.size:
        attached = np.zeros(bincount.size, dtype=bool)
        attached[stats.pair_a] = True
        attached[stats.pair_b] = True
        label_ids_to_remove = label_ids_to_remove[~attached[label_ids_to_remove]]
    if label_ids_to_remove.size == 0:
        return empty, []

    filtered_rows: list[dict[str, Any]] = [
        {
            "a": int(label_id),
            "b": 0,
            "shared_faces": 0,
            "contact_a": 0.0,
            "contact_b": 0.0,
            "cross_contact": 0.0,
            "vol_a": int(bincount[label_id]),
            "vol_b": 0,
            "psi_a": 0.0,
            "psi_b": 0.0,
            "psi_merged": 0.0,
            "rule": "filtered",
        }
        for label_id in label_ids_to_remove.tolist()
    ]
    return label_ids_to_remove, filtered_rows


def _compose(lut: np.ndarray, round_lut: np.ndarray) -> None:
    """``lut`` followed by ``round_lut``, in place. A round only renames ids that are present, all of which
    are below ``round_lut.size``; anything else (an id absent from the mask) keeps its value."""
    inside = lut < round_lut.size
    lut[inside] = round_lut[lut[inside]]


def _relabel_stats(stats: _LabelStats, lut: np.ndarray) -> _LabelStats:
    """The statistics of ``lut[mask]``, from those of ``mask`` (``lut[0] == 0``; 0 removes a label).

    Exact, because relabelling moves no voxel: a merged label's volume and box are its members' sum and
    union; its exposed faces are its members' less the faces they shared (counted once from each side);
    two merged labels share every face any of their members shared. A label sent to 0 joins the background
    (the volume filter only removes labels that touch no other label, so no pair is lost with it).
    """
    ids = np.flatnonzero(stats.volume)
    ids = ids[ids > 0]
    new = lut[ids]
    n = int(new.max()) + 1 if new.size else 1
    volume = np.zeros(n, dtype=np.int64)
    np.add.at(volume, new, stats.volume[ids])
    volume[0] += stats.volume[0]
    surface = np.zeros(n, dtype=np.int64)
    np.add.at(surface, new, stats.surface[ids])
    bbox_lo = np.full((n, 3), _INT64_MAX, dtype=np.int64)
    np.minimum.at(bbox_lo, new, stats.bbox_lo[ids])
    bbox_hi = np.zeros((n, 3), dtype=np.int64)
    np.maximum.at(bbox_hi, new, stats.bbox_hi[ids])
    a = lut[stats.pair_a]
    b = lut[stats.pair_b]
    internal = a == b
    np.subtract.at(surface, a[internal], 2 * stats.pair_n[internal])
    surface[0] = 0
    keep = ~internal & (a > 0) & (b > 0)
    pair_a, pair_b, pair_n = _sum_pairs(np.minimum(a[keep], b[keep]), np.maximum(a[keep], b[keep]), stats.pair_n[keep])
    return _LabelStats(volume, surface, bbox_lo, bbox_hi, pair_a, pair_b, pair_n)


def _sum_pairs(a: np.ndarray, b: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows ``(a, b, n)`` with equal ``(a, b)`` summed, sorted by ``(a, b)``."""
    if a.size == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty.copy(), empty.copy()
    order = np.lexsort((b, a))
    a, b, n = a[order], b[order], n[order]
    first = np.ones(a.size, dtype=bool)
    first[1:] = (a[1:] != a[:-1]) | (b[1:] != b[:-1])
    starts = np.flatnonzero(first)
    return a[starts], b[starts], np.add.reduceat(n, starts)


# --------------------------------------------------------------------------------------------------
# Streaming the voxels
# --------------------------------------------------------------------------------------------------


def _read(masks: Any, z0: int, z1: int) -> np.ndarray:
    """Planes ``z0..z1-1`` of an in-memory array, a memory map or an out-of-core volume (``OocMasks.slab``)."""
    if isinstance(masks, np.ndarray):
        return masks[z0:z1]
    return masks.slab(z0, z1)


def _as_index(xp: Any, values: Any) -> Any:
    """``values`` as bincount / scatter indices: unchanged unless uint64, which NumPy will not cast to intp."""
    return values.astype(xp.int64) if values.dtype == np.uint64 else values


def _add_exposed(exposed: list[Any], values: Any) -> None:
    """One exposed face for every non-zero entry of ``values``."""
    values = values[values > 0]
    if values.size:
        exposed.append(values)


def _add_faces(xp: Any, exposed: list[Any], keys: list[Any], a: Any, b: Any, stride: int) -> None:
    """Faces between voxels ``a`` and ``b`` (equal-length label arrays that differ elementwise)."""
    _add_exposed(exposed, a)
    _add_exposed(exposed, b)
    both = (a > 0) & (b > 0)
    if bool(both.any()):
        a = a[both].astype(xp.int64)
        b = b[both].astype(xp.int64)
        keys.append(xp.minimum(a, b) * stride + xp.maximum(a, b))


def _scatter(xp: Any, op: str, target: Any, index: Any, values: Any) -> None:
    if xp is np:
        (np.minimum if op == "min" else np.maximum).at(target, index, values)
    else:  # pragma: no cover - CuPy only
        import cupyx

        (cupyx.scatter_min if op == "min" else cupyx.scatter_max)(target, index, values)


@dataclass
class _SlabStats:
    volume: np.ndarray
    surface: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    pair_a: np.ndarray
    pair_b: np.ndarray
    pair_n: np.ndarray


def _slab_stats(xp: Any, block: Any, halo: int, z0: int, first: bool, last: bool) -> _SlabStats:
    """Statistics of the planes ``block[halo:]`` (global z ``z0`` on), on the backend ``xp``.

    ``block[0]`` is the previous slab's last plane when ``halo`` is 1: the faces between it and this slab's
    first plane belong to this slab, both sides counted here. ``first`` / ``last``: the slab holds the volume's
    first / last plane, whose outer faces are exposed. Returns host arrays; ``hi`` holds the last coordinate
    (not the stop), -1 where a label is absent, ``lo`` int64 max.
    """
    own = block[halo:]
    _, _, X = own.shape
    own_max = int(own.max())
    stride = max(own_max, int(block[0].max()) if halo else 0) + 1
    volume = xp.bincount(_as_index(xp, own.reshape(-1)), minlength=own_max + 1)
    exposed: list[Any] = []
    keys: list[Any] = []

    if block.shape[0] > 1:  # z faces
        ne = block[1:] != block[:-1]
        _add_faces(xp, exposed, keys, block[:-1][ne], block[1:][ne], stride)
        del ne
    ne = own[:, 1:] != own[:, :-1]  # y faces
    _add_faces(xp, exposed, keys, own[:, :-1][ne], own[:, 1:][ne], stride)
    del ne
    zq, yq, xq = xp.nonzero(own[:, :, 1:] != own[:, :, :-1])  # x faces, kept as coordinates for the boxes
    left = own[zq, yq, xq]
    right = own[zq, yq, xq + 1]
    _add_faces(xp, exposed, keys, left, right, stride)

    # The volume's outer faces (both sides of a one-voxel axis count, as two faces).
    for plane in (own[:, 0, :], own[:, -1, :], own[:, :, 0], own[:, :, -1]):
        _add_exposed(exposed, plane.reshape(-1))
    if first:
        _add_exposed(exposed, own[0].reshape(-1))
    if last:
        _add_exposed(exposed, own[-1].reshape(-1))
    if exposed:
        surface = xp.bincount(_as_index(xp, xp.concatenate(exposed)), minlength=stride)
    else:
        surface = xp.zeros(stride, dtype=xp.int64)
    del exposed

    # Bounding boxes from the x runs: every row a label occupies holds one of its run starts, the leftmost
    # voxel is a start and the rightmost an end, so starts give z, y and x minima, starts z and y maxima, and
    # ends the x maximum.
    starts = right > 0
    ends = left > 0
    cz, cy = xp.nonzero(own[:, :, 0])
    ez, ey = xp.nonzero(own[:, :, X - 1])
    s_label = xp.concatenate([right[starts], own[cz, cy, 0]]).astype(xp.int64)
    s_z = xp.concatenate([zq[starts], cz]) + z0
    s_y = xp.concatenate([yq[starts], cy])
    s_x = xp.concatenate([xq[starts] + 1, xp.zeros(cz.size, dtype=xp.int64)])
    e_label = xp.concatenate([left[ends], own[ez, ey, X - 1]]).astype(xp.int64)
    e_x = xp.concatenate([xq[ends], xp.full(ez.size, X - 1, dtype=xp.int64)])
    del zq, yq, xq, left, right, starts, ends
    lo = [xp.full(own_max + 1, _INT64_MAX, dtype=xp.int64) for _ in range(3)]
    hi = [xp.full(own_max + 1, -1, dtype=xp.int64) for _ in range(3)]
    for axis, coord in enumerate((s_z, s_y, s_x)):
        _scatter(xp, "min", lo[axis], s_label, coord)
    _scatter(xp, "max", hi[0], s_label, s_z)
    _scatter(xp, "max", hi[1], s_label, s_y)
    _scatter(xp, "max", hi[2], e_label, e_x)

    pair_a = pair_b = pair_n = np.zeros(0, dtype=np.int64)
    if keys:
        unique, counts = xp.unique(xp.concatenate(keys), return_counts=True)
        unique = _to_host(unique).astype(np.int64, copy=False)
        pair_a, pair_b = unique // stride, unique % stride
        pair_n = _to_host(counts).astype(np.int64, copy=False)
    return _SlabStats(
        volume=_to_host(volume).astype(np.int64, copy=False),
        surface=_to_host(surface),
        lo=np.stack([_to_host(v) for v in lo], axis=1),
        hi=np.stack([_to_host(v) for v in hi], axis=1),
        pair_a=pair_a,
        pair_b=pair_b,
        pair_n=pair_n,
    )


class _Accumulator:
    """Whole-volume statistics summed slab by slab (sized to the largest label seen so far)."""

    def __init__(self) -> None:
        self.volume = np.zeros(1, dtype=np.int64)
        self.surface = np.zeros(1, dtype=np.int64)
        self.lo = np.full((1, 3), _INT64_MAX, dtype=np.int64)
        self.hi = np.full((1, 3), -1, dtype=np.int64)
        self.pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._pending = 0

    def _grow(self, n: int) -> None:
        grow = n - self.volume.size
        if grow > 0:
            self.volume = np.concatenate([self.volume, np.zeros(grow, dtype=np.int64)])
            self.surface = np.concatenate([self.surface, np.zeros(grow, dtype=np.int64)])
            self.lo = np.concatenate([self.lo, np.full((grow, 3), _INT64_MAX, dtype=np.int64)])
            self.hi = np.concatenate([self.hi, np.full((grow, 3), -1, dtype=np.int64)])

    def add(self, s: _SlabStats) -> None:
        self._grow(max(s.volume.size, s.surface.size))
        self.volume[: s.volume.size] += s.volume
        self.surface[: s.surface.size] += s.surface
        k = s.lo.shape[0]
        np.minimum(self.lo[:k], s.lo, out=self.lo[:k])
        np.maximum(self.hi[:k], s.hi, out=self.hi[:k])
        if s.pair_n.size:
            self.pairs.append((s.pair_a, s.pair_b, s.pair_n))
            self._pending += s.pair_n.size
            if self._pending > _PAIR_CONSOLIDATE:
                self.pairs = [self._summed()]
                self._pending = self.pairs[0][0].size

    def _summed(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.pairs:
            return _sum_pairs(*(np.zeros(0, dtype=np.int64),) * 3)
        return _sum_pairs(*(np.concatenate([p[i] for p in self.pairs]) for i in range(3)))

    def stats(self) -> _LabelStats:
        pair_a, pair_b, pair_n = self._summed()
        return _LabelStats(self.volume, self.surface, self.lo, self.hi + 1, pair_a, pair_b, pair_n)


def slab_planes(plane_voxels: int, bytes_per_voxel: int, budget: int) -> int:
    """Planes per slab that keep ``bytes_per_voxel`` per voxel within ``budget`` (at least one)."""
    return max(1, int(budget // max(1, plane_voxels * bytes_per_voxel)))


def _bytes_per_voxel(kind: str, itemsize: int) -> int:
    return 2 * itemsize + (STATS_BYTES_PER_VOXEL if kind == "stats" else RELABEL_BYTES_PER_VOXEL)


def _host_budget() -> int:
    from bfs2.utils.memory import available_ram_bytes

    return min(AUTO_BUDGET_CAP, int(available_ram_bytes() * HOST_HEADROOM))


def _gpu_budget() -> int:  # pragma: no cover - CuPy only
    import cupy as cp

    free, _total = cp.cuda.runtime.memGetInfo()
    return min(AUTO_BUDGET_CAP, int((free + cp.get_default_memory_pool().free_bytes()) * GPU_HEADROOM))


def _gpu_name() -> str:  # pragma: no cover - CuPy only
    try:
        import cupy as cp

        return f"GPU {cp.cuda.Device().id}"
    except Exception:  # noqa: BLE001 - a label for the log line only
        return "GPU"


def _pool_bytes() -> int:  # pragma: no cover - CuPy only
    try:
        import cupy as cp

        return int(cp.get_default_memory_pool().total_bytes())
    except Exception:  # noqa: BLE001 - a figure for the log line only
        return 0


def _is_gpu_oom(exc: BaseException) -> bool:  # pragma: no cover - CuPy only
    """CuPy's allocator running out, or a CUDA call failing with cudaErrorMemoryAllocation."""
    try:
        import cupy as cp
    except ImportError:
        return False
    if isinstance(exc, cp.cuda.memory.OutOfMemoryError):
        return True
    runtime_error = getattr(cp.cuda.runtime, "CUDARuntimeError", None)
    return runtime_error is not None and isinstance(exc, runtime_error) and getattr(exc, "status", None) == 2


def _stream(
    masks: Any,
    kind: str,
    use_gpu: bool,
    gpu_budget_bytes: int | None,
    host_budget_bytes: int | None,
    work: Callable[[Any, int, int], Any],
    commit: Callable[[int, int, Any], None],
) -> _SlabPlan:
    """Run ``work(xp, z0, z1)`` over z-slabs of ``masks`` and ``commit(z0, z1, result)`` each result.

    Slabs are sized from the GPU budget (and the host side of a GPU slab) or, on the CPU, the host budget.
    A slab that runs the device out of memory is retried at half the planes; at one plane the rest of the
    volume runs on NumPy. Whatever ``work`` returns is dropped after ``commit``, so no device array outlives
    its slab (and the pool's blocks stay reclaimable).
    """
    xp_gpu, on_gpu = _resolve_backend(use_gpu)
    Z, Y, X = (int(n) for n in masks.shape)
    itemsize = np.dtype(masks.dtype).itemsize
    cost = _bytes_per_voxel(kind, itemsize)
    host_budget = host_budget_bytes if host_budget_bytes is not None else _host_budget()
    if host_budget_bytes is None and not isinstance(masks, np.ndarray):
        from bfs2.segmentation import ooc_store

        host_budget = min(host_budget, ooc_store.ram_budget())  # an out-of-core run's seg_ooc_ram_gb
    cpu_planes = slab_planes(Y * X, cost, host_budget)
    plan = _SlabPlan(planes=0)
    planes = cpu_planes
    baseline = 0
    if on_gpu:
        _free_gpu_pool()
        baseline = _pool_bytes()
        gpu_budget = gpu_budget_bytes if gpu_budget_bytes is not None else _gpu_budget()
        planes = min(
            slab_planes(Y * X, cost, gpu_budget), slab_planes(Y * X, GPU_HOST_ITEMS_PER_VOXEL * itemsize, host_budget)
        )
        plan.device = _gpu_name()
    z = 0
    while z < Z:
        n = min(planes, Z - z)
        if not on_gpu:
            commit(z, z + n, work(np, z, z + n))
        else:
            oom = False
            result = None
            try:
                result = work(xp_gpu, z, z + n)
            except Exception as exc:
                if not _is_gpu_oom(exc):
                    raise
                oom = True
            # The fallback runs outside the except block: its traceback pins the failed slab's device buffers.
            if oom:
                _free_gpu_pool()
                if n > 1:
                    planes = max(1, n // 2)
                    plan.halvings += 1
                    logger.warning(f"fragment merge: GPU out of memory on a {n}-plane slab at z={z}; retrying {planes}")
                else:
                    logger.warning(f"fragment merge: GPU out of memory on one plane at z={z}; NumPy for the rest")
                    on_gpu = False
                    planes = cpu_planes
                    plan.cpu_fallback = True
                continue
            plan.gpu_pool_peak = max(plan.gpu_pool_peak, _pool_bytes() - baseline)
            commit(z, z + n, result)
        z += n
        plan.slabs += 1
        plan.planes = max(plan.planes, n)
    if plan.device != "CPU":  # started on the GPU; a CPU-only caller never imports CuPy
        _free_gpu_pool()
    return plan


def _measure(
    masks: Any, use_gpu: bool, gpu_budget_bytes: int | None, host_budget_bytes: int | None
) -> tuple[_LabelStats, _SlabPlan]:
    """Whole-volume label statistics, one z-slab (plus one halo plane) at a time."""
    Z = int(masks.shape[0])
    acc = _Accumulator()

    def work(xp: Any, z0: int, z1: int) -> _SlabStats:
        halo = 1 if z0 > 0 else 0
        block = xp.asarray(_read(masks, z0 - halo, z1))
        return _slab_stats(xp, block, halo, z0, z0 == 0, z1 == Z)

    plan = _stream(masks, "stats", use_gpu, gpu_budget_bytes, host_budget_bytes, work, lambda z0, z1, r: acc.add(r))
    return acc.stats(), plan


def _relabel(
    masks: np.ndarray, table: np.ndarray, use_gpu: bool, gpu_budget_bytes: int | None, host_budget_bytes: int | None
) -> tuple[np.ndarray, _SlabPlan]:
    """``table[masks]`` as a new array of the mask's dtype, one z-slab at a time."""
    out = np.empty(masks.shape, dtype=masks.dtype)

    def work(xp: Any, z0: int, z1: int) -> Any:
        slab = _read(masks, z0, z1)
        if xp is np:
            return table[slab]
        return xp.asarray(table)[xp.asarray(slab)]  # pragma: no cover - CuPy only

    def commit(z0: int, z1: int, result: Any) -> None:
        if isinstance(result, np.ndarray):
            out[z0:z1] = result
        else:  # pragma: no cover - CuPy only: download straight into the output
            result.get(out=out[z0:z1])

    plan = _stream(masks, "relabel", use_gpu, gpu_budget_bytes, host_budget_bytes, work, commit)
    return out, plan


def _resolve_backend(use_gpu: bool) -> tuple[Any, bool]:
    # HAS_CUPY is the process-wide probe, not the import: cupy imports fine on a host
    # with no CUDA device and only fails on the first array (cudaErrorNoDevice).
    from bfs2.utils.xp import HAS_CUPY, get_array_module

    if use_gpu and HAS_CUPY:
        return get_array_module("gpu"), True
    if use_gpu:
        logger.debug("No usable CUDA device; merge_oversegmented_nuclei running on NumPy")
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


def _pair_cross_sections(
    bbox_lo: np.ndarray,
    bbox_hi: np.ndarray,
    a: int,
    b: int,
) -> tuple[int, int]:
    """Return the cross-section areas (in voxels) of labels a and b
    perpendicular to their stacking axis.

    The stacking axis is the one where the bbox midpoints differ the most
    relative to their combined extent (i.e. the axis the labels are
    arranged along). The cross-section is the product of the bbox extents
    on the other two axes -- the natural face area their joint would span
    if they were stacked chunks of one object.

    Returns ``(0, 0)`` if either bbox is missing (label not present).
    """
    n = bbox_lo.shape[0]
    if not (0 < a < n and 0 < b < n) or bbox_lo[a, 0] == _INT64_MAX or bbox_lo[b, 0] == _INT64_MAX:
        return 0, 0
    starts_a, stops_a = bbox_lo[a].tolist(), bbox_hi[a].tolist()
    starts_b, stops_b = bbox_lo[b].tolist(), bbox_hi[b].tolist()

    extents_a = [int(stop - start) for start, stop in zip(starts_a, stops_a, strict=True)]
    extents_b = [int(stop - start) for start, stop in zip(starts_b, stops_b, strict=True)]
    mids_a = [0.5 * (start + stop) for start, stop in zip(starts_a, stops_a, strict=True)]
    mids_b = [0.5 * (start + stop) for start, stop in zip(starts_b, stops_b, strict=True)]

    # Stacking axis: largest midpoint separation normalised by combined extent.
    sep_scores = [abs(mids_a[i] - mids_b[i]) / max(1.0, 0.5 * (extents_a[i] + extents_b[i])) for i in range(3)]
    stacking_axis = int(np.argmax(sep_scores))

    cross_axes = [i for i in range(3) if i != stacking_axis]
    cs_a = extents_a[cross_axes[0]] * extents_a[cross_axes[1]]
    cs_b = extents_b[cross_axes[0]] * extents_b[cross_axes[1]]
    return cs_a, cs_b
