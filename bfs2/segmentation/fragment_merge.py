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


def merge_oversegmented_nuclei(
    masks: np.ndarray,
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
    if masks is not None and masks.size and masks.ndim == 3 and max_rounds > 1:
        kwargs: dict[str, Any] = {
            "relative_volume_pct": relative_volume_pct,
            "absorb_union_median_factor": absorb_union_median_factor,
            "contact_fraction_min": contact_fraction_min,
            "sphericity_min": sphericity_min,
            "sphericity_gain_min": sphericity_gain_min,
            "cross_contact_min": cross_contact_min,
            "cross_contact_psi_max": cross_contact_psi_max,
            "cross_contact_psi_drop_max": cross_contact_psi_drop_max,
            "cross_contact_vol_max_pct": cross_contact_vol_max_pct,
            "union_volume_max": union_volume_max,
            "union_contact_fraction_min": union_contact_fraction_min,
            "min_volume_abs": min_volume_abs,
            "min_volume_rel": min_volume_rel,
            "audit_misses": audit_misses,
            "use_gpu": use_gpu,
            "max_rounds": 1,
        }
        current = masks
        total = MergeAudit()
        for round_index in range(max_rounds):
            current, audit = merge_oversegmented_nuclei(current, **kwargs)
            info = audit.as_dict()
            total.rule_a_merges += info["rule_a_merges"]
            total.rule_b_merges += info["rule_b_merges"]
            total.rule_c_merges += info["rule_c_merges"]
            total.rule_d_merges += info["rule_d_merges"]
            total.rule_e_merges += info["rule_e_merges"]
            total.rule_a_blocked_by_ceiling += info.get("rule_a_blocked_by_ceiling", 0)
            total.bridges_blocked += info.get("bridges_blocked", 0)
            total.labels_filtered += info["labels_filtered"]
            total.pairs.extend(info["pairs"])
            if round_index == 0:
                total.labels_in = info["labels_in"]
                total.median_volume = info["median_volume"]
            total.labels_out = info["labels_out"]
            if info["labels_out"] == info["labels_in"]:
                break  # fixed point reached
        return current, total

    if masks is None:
        # Honour the declared return type rather than propagating None to callers.
        return np.zeros((0, 0, 0), dtype=np.uint16), MergeAudit()
    if masks.size == 0:
        return masks, MergeAudit()
    if masks.ndim != 3:
        raise ValueError(f"merge_oversegmented_nuclei expects a 3D mask, got ndim={masks.ndim}")

    def _finalize(out_masks: np.ndarray, out_audit: MergeAudit) -> tuple[np.ndarray, MergeAudit]:
        # Apply the post-merge volume filter (if requested) and tally
        # ``labels_out``. Centralised here so every return path applies
        # the same finalisation regardless of which early-out branch
        # short-circuited the merge logic above.
        if min_volume_abs > 0 or min_volume_rel > 0:
            out_masks, filtered_rows = _apply_post_merge_volume_filter(
                np.asarray(out_masks),
                min_volume_abs=min_volume_abs,
                min_volume_rel=min_volume_rel,
                use_gpu=use_gpu,
            )
            out_audit.labels_filtered = len(filtered_rows)
            out_audit.pairs.extend(filtered_rows)
        out_audit.labels_out = _count_labels(out_masks, use_gpu)
        return out_masks, out_audit

    xp, on_gpu = _resolve_backend(use_gpu)
    masks_xp = xp.asarray(masks)
    max_label = int(masks_xp.max())
    if max_label == 0:
        return _finalize(masks, MergeAudit())

    volume = xp.bincount(masks_xp.ravel().astype(xp.int64), minlength=max_label + 1)
    foreground_volume = volume[1:]
    nz = foreground_volume[foreground_volume > 0]
    if nz.size == 0:
        return _finalize(masks, MergeAudit())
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
        return _finalize(masks, audit)

    # Per-label bbox is needed for Rule C's cross-section test. Computed
    # once on the host array; scipy.ndimage.find_objects is O(V) and
    # returns one slice-tuple per label index.
    from scipy.ndimage import find_objects

    bboxes = find_objects(_to_host(masks_xp))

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
            cross_section_a, cross_section_b = _pair_cross_sections(bboxes, int(a), int(b))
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

    lut_host = np.arange(max_label + 1, dtype=masks.dtype)
    changed = False
    for lid in label_ids:
        root = find(int(lid))
        if root != lid:
            lut_host[lid] = root
            changed = True

    if not changed:
        return _finalize(masks, audit)

    lut_xp = xp.asarray(lut_host)
    merged_xp = lut_xp[masks_xp]
    merged = _to_host(merged_xp)

    if on_gpu:
        _free_gpu_pool()

    return _finalize(merged, audit)


def _touching_labels(masks: Any, candidates: Any, xp: Any = np) -> set[int]:
    """The ``candidates`` that share a voxel face with a different non-zero label.

    Only the candidates' own voxels and their six face-neighbours are read. The
    previous version compared every voxel with its neighbour along all three axes
    on the CPU and ran ``np.unique`` over the result: 7.8 s of a 16 s merge on one
    702x970x1014 lattice frame, to classify the few small labels the volume filter
    actually asks about.
    """
    candidates = _to_host(candidates).astype(np.int64, copy=False)
    if candidates.size == 0:
        return set()
    m = xp.asarray(masks)
    is_candidate = xp.zeros(int(m.max()) + 1, dtype=bool)
    is_candidate[xp.asarray(candidates[candidates <= int(m.max())])] = True
    coords = xp.nonzero(xp.take(is_candidate, m))
    own = m[coords]
    touching = xp.zeros(own.shape, dtype=bool)
    for axis in range(m.ndim):
        for step in (-1, 1):
            shifted = coords[axis] + step
            inside = (shifted >= 0) & (shifted < m.shape[axis])
            neighbour_coords = list(coords)
            neighbour_coords[axis] = xp.clip(shifted, 0, m.shape[axis] - 1)
            neighbour = m[tuple(neighbour_coords)]
            touching |= inside & (neighbour != 0) & (neighbour != own)
    return {int(x) for x in _to_host(xp.unique(own[touching]))}


def _count_labels(masks: np.ndarray, use_gpu: bool) -> int:
    """Number of distinct non-zero labels, via a bincount on the chosen backend."""
    xp, _ = _resolve_backend(use_gpu)
    counts = xp.bincount(xp.asarray(masks).ravel().astype(xp.int64))
    return int(_to_host((counts[1:] > 0).sum()))


def _apply_post_merge_volume_filter(
    masks: np.ndarray,
    *,
    min_volume_abs: int,
    min_volume_rel: float,
    protect_touching: bool = True,
    use_gpu: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Zero out labels whose post-merge volume falls below either threshold.

    Median is computed over post-merge nonzero label volumes (so reunited
    fragments contribute their merged size, not their original pre-merge
    pieces). Removal semantics is OR: a label is removed if either the
    absolute or the relative threshold rejects it. Returns the filtered
    mask plus one ``rule="filtered"`` audit row per removed label so the
    CSV writer can surface which labels were dropped and at what volume.

    ``protect_touching`` spares a sub-threshold label that still ATTACHES to
    another label. The floor exists to delete free-floating debris and beads; a
    small label fused to a nucleus is a piece of that nucleus, and deleting it
    removes real nuclear volume. Measured on a lattice H2B series, mitotic nuclei
    shattered into 3-4 pieces were reassembled by the merge rules but then lost
    20-42% of their volume here, because the pieces the rules could not merge were
    below the floor and deleted -- a 318 um3 nucleus was recorded as 183 um3,
    which misclassifies it and invents a volume loss at division.

    ``use_gpu`` runs the voxel counting, the touching test and the relabel on CuPy;
    the result is identical to the NumPy path.
    """
    xp, _ = _resolve_backend(use_gpu)
    masks_xp = xp.asarray(masks)
    bincount = _to_host(xp.bincount(masks_xp.ravel().astype(xp.int64)))
    if bincount.size <= 1:
        return masks, []
    fg_volumes = bincount[1:]
    nonzero = fg_volumes[fg_volumes > 0]
    if nonzero.size == 0:
        return masks, []
    median_vol = float(np.median(nonzero))

    abs_threshold = float(min_volume_abs) if min_volume_abs > 0 else 0.0
    rel_threshold = min_volume_rel * median_vol if min_volume_rel > 0 else 0.0
    threshold = max(abs_threshold, rel_threshold)
    if threshold <= 0:
        return masks, []

    label_ids_to_remove = np.flatnonzero((bincount > 0) & (bincount < threshold))
    label_ids_to_remove = label_ids_to_remove[label_ids_to_remove > 0]
    if protect_touching and label_ids_to_remove.size:
        attached = _touching_labels(masks_xp, label_ids_to_remove, xp)
        if attached:
            label_ids_to_remove = np.array(
                [lbl for lbl in label_ids_to_remove if int(lbl) not in attached], dtype=label_ids_to_remove.dtype
            )
    if label_ids_to_remove.size == 0:
        return masks, []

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

    lut = np.arange(bincount.size, dtype=masks.dtype)
    lut[label_ids_to_remove] = 0
    return _to_host(xp.take(xp.asarray(lut), masks_xp)), filtered_rows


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
        for key, count in zip(unique_keys_host, counts_host, strict=False):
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


def _pair_cross_sections(
    bboxes: list,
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
    # find_objects returns a list indexed by label-1; missing labels return None.
    if a - 1 < 0 or b - 1 < 0 or a - 1 >= len(bboxes) or b - 1 >= len(bboxes):
        return 0, 0
    box_a = bboxes[a - 1]
    box_b = bboxes[b - 1]
    if box_a is None or box_b is None:
        return 0, 0

    extents_a = [int(s.stop - s.start) for s in box_a]
    extents_b = [int(s.stop - s.start) for s in box_b]
    mids_a = [0.5 * (s.start + s.stop) for s in box_a]
    mids_b = [0.5 * (s.start + s.stop) for s in box_b]

    # Stacking axis: largest midpoint separation normalised by combined extent.
    sep_scores = [abs(mids_a[i] - mids_b[i]) / max(1.0, 0.5 * (extents_a[i] + extents_b[i])) for i in range(3)]
    stacking_axis = int(np.argmax(sep_scores))

    cross_axes = [i for i in range(3) if i != stacking_axis]
    cs_a = extents_a[cross_axes[0]] * extents_a[cross_axes[1]]
    cs_b = extents_b[cross_axes[0]] * extents_b[cross_axes[1]]
    return cs_a, cs_b
