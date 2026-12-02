"""Cost matrix computation for nucleus tracking.

This module computes assignment costs between nuclei in consecutive frames using
overlap (IoU), distance, and area similarity. The cost is minimized by the
Hungarian algorithm to find optimal assignments.

Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
Lines: 1535-1548, 1761-1886, 1899-1982
"""

import logging

import numpy as np
from scipy.optimize import linear_sum_assignment

from bfs2.tracking.mitosis_detection import (
    DIVISION_RECOVERY_CONSERVATION_MAX,
    DIVISION_RECOVERY_CONSERVATION_MIN,
    DIVISION_RECOVERY_DAUGHTER_RATIO_MAX,
)
from bfs2.utils.xp import (
    HAS_CUPY as USE_GPU,
)
from bfs2.utils.xp import (
    get_array_module_from_array,
    xp_sum,
)

logger = logging.getLogger(__name__)

# Try to import GPU libraries
try:
    import cupy as cp
except ImportError:
    cp = None


def build_overlap_cost_matrix(
    prev_mask: np.ndarray,
    curr_mask: np.ndarray,
    prev_nuclei: list,
    curr_nuclei: list,
    areas_prev: np.ndarray,
    areas_curr: np.ndarray,
    search_radius: float,
    dist_weight: float,
    intersection_counts: np.ndarray | None,
    dummy_cost: float = 2.0,
    min_overlap_fraction: float = 0.05,
    size_weight: float = 0.0,
    motion_weight: float = 0.0,
    predicted_positions: dict[int, tuple] | None = None,
    z_scale: float = 1.0,
    sparse_intersections: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Build dense cost matrix using IoU + distance + size + motion prediction.

    Cost = d/R + dist_weight * (1 - IoU) + size_weight * |a1 - a2| / max(a1, a2)
           + motion_weight * ||candidate - predicted||_aniso / R

    Distance is the primary signal; overlap modulates via dist_weight.
    Pairs with <min_overlap_fraction overlap in either direction use fallback
    (same formula with IoU=0).

    Original lines: 1802-1862

    Parameters
    ----------
    prev_mask : np.ndarray
        Previous frame's labeled mask.
    curr_mask : np.ndarray
        Current frame's labeled mask.
    prev_nuclei : list
        List of Nucleus objects from previous frame.
    curr_nuclei : list
        List of Nucleus objects from current frame.
    areas_prev : np.ndarray
        Per-label areas for previous mask.
    areas_curr : np.ndarray
        Per-label areas for current mask.
    search_radius : float
        Maximum search distance for normalization.
    dist_weight : float
        Weight for distance term in cost.
    intersection_counts : Optional[np.ndarray]
        Flattened intersection matrix from iou_matching module, or None.
    dummy_cost : float, optional
        Cost for non-overlapping pairs, by default 2.0.
    size_weight : float, optional
        Weight for area-similarity term in cost, by default 0.0.
    motion_weight : float, optional
        Weight for motion prediction term in cost, by default 0.0.
    predicted_positions : dict[int, tuple] | None, optional
        Maps prev label_id -> (z, y, x) predicted position in voxels.
    z_scale : float, optional
        Anisotropy correction: physical_z = voxel_z * z_scale, by default 1.0.

    Returns
    -------
    np.ndarray
        Cost matrix of shape (n_prev, n_curr).
    """
    n_prev = len(prev_nuclei)
    n_curr = len(curr_nuclei)
    cost_mat = np.full((n_prev, n_curr), dummy_cost, dtype=np.float32)

    # Pre-compute centroids (used by both overlap and distance-fallback paths)
    cent_prev = np.asarray([n.centroid for n in prev_nuclei], dtype=np.float32)
    cent_curr = np.asarray([n.centroid for n in curr_nuclei], dtype=np.float32)

    max_prev_label = int(prev_mask.max())
    max_curr_label = int(curr_mask.max())

    # --- Overlap-based costs ---
    # T17: accept a sparse (prev_labels, curr_labels, counts) triplet so the
    # caller can avoid materializing the dense (max_prev+1)*(max_curr+1) array
    # sized by the label-ID space. The dense `intersection_counts` path is kept
    # for backward compatibility; both derive the identical non-zero overlap
    # entries (same lexicographic (pid, cid) order), so the resulting costs are
    # bit-for-bit identical.
    overlap_labels = None  # (p_labels, c_labels, inter_vals) pre-filter
    if sparse_intersections is not None:
        sp_p, sp_c, sp_counts = sparse_intersections
        sp_p = np.asarray(sp_p)
        sp_c = np.asarray(sp_c)
        if sp_p.size:
            overlap_labels = (sp_p, sp_c, np.asarray(sp_counts, dtype=np.float32))
    elif intersection_counts is not None and intersection_counts.size:
        inter_mat = intersection_counts.reshape((max_prev_label + 1, max_curr_label + 1))
        p_all, c_all = np.nonzero(inter_mat)
        overlap_labels = (p_all, c_all, inter_mat[p_all, c_all].astype(np.float32))

    if overlap_labels is not None:
        p_labels, c_labels, inter_vals = overlap_labels

        # Build label-to-index maps
        prev_label_to_idx = {n.label_id: i for i, n in enumerate(prev_nuclei)}
        curr_label_to_idx = {n.label_id: i for i, n in enumerate(curr_nuclei)}

        # Filter to valid labels
        mask_keep = (
            (p_labels > 0)
            & (c_labels > 0)
            & np.array(
                [
                    pl in prev_label_to_idx and cl in curr_label_to_idx
                    for pl, cl in zip(p_labels, c_labels, strict=False)
                ]
            )
        )
        p_labels = p_labels[mask_keep]
        c_labels = c_labels[mask_keep]
        inter_vals = inter_vals[mask_keep]

        if p_labels.size:
            # Compute overlaps (GPU-ready)
            xp = get_array_module_from_array(inter_vals)
            overlap_prev = inter_vals / xp.maximum(areas_prev[p_labels], 1)
            overlap_curr = inter_vals / xp.maximum(areas_curr[c_labels], 1)

            # Filter by minimum overlap threshold in both directions
            good = (overlap_prev >= min_overlap_fraction) & (overlap_curr >= min_overlap_fraction)

            if np.any(good):
                p_labels = p_labels[good]
                c_labels = c_labels[good]
                inter_vals = inter_vals[good]

                # Map to indices
                p_indices = np.array([prev_label_to_idx[pl] for pl in p_labels], dtype=np.int32)
                c_indices = np.array([curr_label_to_idx[cl] for cl in c_labels], dtype=np.int32)

                # Compute distances (with anisotropy correction)
                diffs = cent_prev[p_indices] - cent_curr[c_indices]
                diffs[:, 0] *= z_scale  # anisotropy correction on z
                xp = get_array_module_from_array(diffs)
                dists = xp.sqrt(xp_sum(diffs * diffs, axis=1))

                # Compute IoU
                overlap_frac = inter_vals / (areas_prev[p_labels] + areas_curr[c_labels] - inter_vals)

                # Compute costs: distance-primary, overlap modulates
                costs = (dists / max(search_radius, 1e-6)) + dist_weight * (1.0 - overlap_frac)

                # Add size similarity term
                if size_weight > 0:
                    a_prev = areas_prev[p_labels].astype(np.float32)
                    a_curr = areas_curr[c_labels].astype(np.float32)
                    size_diff = np.abs(a_prev - a_curr) / np.maximum(a_prev, a_curr)
                    costs = costs + size_weight * size_diff

                # Add motion prediction term
                if motion_weight > 0 and predicted_positions is not None:
                    p_labels_np = p_labels
                    motion_costs = np.zeros(len(p_labels_np), dtype=np.float32)
                    for k in range(len(p_labels_np)):
                        pred = predicted_positions.get(int(p_labels_np[k]))
                        if pred is not None:
                            curr_cent = curr_nuclei[c_indices[k]].centroid
                            diff = np.array(pred, dtype=np.float32) - np.array(curr_cent, dtype=np.float32)
                            diff[0] *= z_scale  # anisotropy correction on z
                            motion_costs[k] = np.sqrt(np.sum(diff**2)) / max(search_radius, 1e-6)
                    costs = costs + motion_weight * motion_costs

                cost_mat[p_indices, c_indices] = costs.astype(np.float32)

    # --- Distance-based fallback for zero-overlap pairs ---
    # Pairs still at dummy_cost had no voxel overlap (e.g. 1-voxel z-shift).
    # Add fallback costs so the Hungarian solver can assign them optimally.
    if n_prev > 0 and n_curr > 0:
        cent_prev_s = cent_prev.copy()
        cent_prev_s[:, 0] *= z_scale
        cent_curr_s = cent_curr.copy()
        cent_curr_s[:, 0] *= z_scale
        # T11: accumulate the squared distance per axis instead of building the
        # (n_prev, n_curr, 3) broadcast intermediate. The per-element squares,
        # the z+y+x summation order, and the float32 dtype are all unchanged, so
        # dist_all is bit-identical to the dense form while using ~3x less peak
        # memory for the temporary.
        dz = cent_prev_s[:, 0][:, None] - cent_curr_s[:, 0][None, :]
        dy = cent_prev_s[:, 1][:, None] - cent_curr_s[:, 1][None, :]
        dx = cent_prev_s[:, 2][:, None] - cent_curr_s[:, 2][None, :]
        dist_all = np.sqrt(dz**2 + dy**2 + dx**2)

        needs_fallback = cost_mat >= dummy_cost - 1e-6
        within_range = dist_all < search_radius
        fallback_mask = needs_fallback & within_range

        if np.any(fallback_mask):
            d_norm = dist_all[fallback_mask] / max(search_radius, 1e-6)
            fb_costs = d_norm + dist_weight  # unified: same formula with IoU=0

            if size_weight > 0:
                fi, fj = np.nonzero(fallback_mask)
                a_p = np.array([prev_nuclei[i].area for i in fi], dtype=np.float32)
                a_c = np.array([curr_nuclei[j].area for j in fj], dtype=np.float32)
                fb_costs = fb_costs + size_weight * np.abs(a_p - a_c) / np.maximum(a_p, a_c)

            cost_mat[fallback_mask] = fb_costs.astype(np.float32)

    return cost_mat


def _division_sister(tail, head, tracks_dict: dict, skip: tuple):
    """The orphan newborn that, with ``head``, reads as ``tail``'s two daughters -- or None.

    Same gates as ``recover_missed_divisions`` (volume conservation and daughter ratio),
    so a pair declined here is a pair that pass can then link. There is no voxel size at
    this level, so distance is measured against the parent's own equivalent-sphere
    diameter in voxel-index space: on the AICS61 series the three folds that erased a
    division had the sister 61-70 voxels from the parent against diameters of 84-87.
    """
    if head.timepoint != tail.timepoint + 1 or not tail.area or not head.area:
        return None
    reach = (6.0 * float(tail.area) / np.pi) ** (1.0 / 3.0)
    c = np.asarray(tail.centroid, dtype=float)
    best = None
    for tid, ns in tracks_dict.items():
        if tid in skip or not ns:
            continue
        first = min(ns, key=lambda m: m.timepoint)
        if first.timepoint != head.timepoint or first.parent_id is not None or not first.area:
            continue
        d = float(np.linalg.norm(np.asarray(first.centroid, dtype=float) - c))
        if d > reach:
            continue
        conservation = (float(head.area) + float(first.area)) / float(tail.area)
        ratio = max(head.area, first.area) / min(head.area, first.area)
        if not (DIVISION_RECOVERY_CONSERVATION_MIN <= conservation <= DIVISION_RECOVERY_CONSERVATION_MAX):
            continue
        if ratio > DIVISION_RECOVERY_DAUGHTER_RATIO_MAX:
            continue
        if best is None or d < best[0]:
            best = (d, first)
    return None if best is None else best[1]


def release_prior_claim(prev_n, curr_n, tracks_dict: dict) -> None:
    """Take ``curr_n`` off any track already holding it, before it links to ``prev_n``'s track.

    Gap closing runs when the window commits t0 and can attach a nucleus at t0+2 to a
    track that ended at t0. The t0+1 -> t0+2 match runs one commit later and linked the
    same nucleus again, so it sat in two track lists; the short-track filter then cut
    whichever copy was short and the break came back (21 such nuclei in T205-T220).

    When ``prev_n``'s track began after the gap-closed track ended and has no parent, it
    is the same cell under a new id -- the nucleus was missed by the t0 -> t0+1 match --
    so it is folded into the gap-closed track. Otherwise the direct frame-to-frame match
    wins and the gap-closed track keeps only what it had before.
    """
    old_id = curr_n.track_id
    old = tracks_dict.get(old_id) if old_id is not None else None
    if old is None or not any(m is curr_n for m in old):
        return
    old[:] = [m for m in old if m is not curr_n]
    new_id = prev_n.track_id
    if old_id == new_id:
        return
    if not old:
        del tracks_dict[old_id]
        return
    new = tracks_dict[new_id]
    head = min(new, key=lambda m: m.timepoint)
    tail = max(old, key=lambda m: m.timepoint)
    if tail.timepoint >= head.timepoint or head.parent_id is not None or any(m.children_ids for m in new):
        return
    # A parent that ends one frame before two orphan newborns appear beside it, sharing
    # its volume, is a division -- not a cell that the t0 -> t0+1 match missed. Folding
    # one daughter back in would un-end the parent, and recover_missed_divisions keys on
    # a track's LAST detection followed by two orphans, so the division would vanish
    # before anything could link it. Decline: the direct match wins, the parent keeps
    # ending, and recovery sees the whole shape.
    sister = _division_sister(tail, head, tracks_dict, skip=(old_id, new_id))
    if sister is not None:
        logger.debug(
            "release_prior_claim DECLINED fold: track %s (ends T%s, %.0f um3) has two orphan "
            "daughters at T%s -- %s (%.0f um3) and %s (%.0f um3)",
            old_id,
            tail.timepoint,
            float(getattr(tail, "volume_um3", 0.0) or 0.0),
            head.timepoint,
            new_id,
            float(getattr(head, "volume_um3", 0.0) or 0.0),
            sister.track_id,
            float(getattr(sister, "volume_um3", 0.0) or 0.0),
        )
        return
    # This fold is the one step that can retire a parent-ENDS division before anything
    # links it. recover_missed_divisions identifies a parent as a track whose LAST
    # detection is followed by two orphan newborns; folding one of those newborns in
    # here means the parent no longer ends, so that pass never sees the shape at all.
    # Logged physically -- timepoints, volumes, separation -- because compact_track_ids
    # renumbers every id before anything is written, so ids alone identify nothing.
    if logger.isEnabledFor(logging.DEBUG):
        _sep = float(np.linalg.norm(np.asarray(head.centroid, dtype=float) - np.asarray(tail.centroid, dtype=float)))
        logger.debug(
            "release_prior_claim FOLD: track %s (ends T%s, %.0f um3) absorbs track %s "
            "(starts T%s, %.0f um3), %.0f vox apart",
            old_id,
            tail.timepoint,
            float(getattr(tail, "volume_um3", 0.0) or 0.0),
            new_id,
            head.timepoint,
            float(getattr(head, "volume_um3", 0.0) or 0.0),
            _sep,
        )
    head.parent_object_number = tail.label_id
    head.parent_image_number = tail.timepoint
    for m in new:
        m.track_id = old_id
    old.extend(sorted(new, key=lambda m: m.timepoint))
    del tracks_dict[new_id]


def solve_assignment(
    cost_matrix: np.ndarray,
    prev_nuclei: list,
    curr_nuclei: list,
    plausibility_check_fn,
    tracks_dict: dict,
    track_history_dict: dict,
    next_track_id_container: list,
    cost_threshold: float = 1.0,
) -> tuple[set[int], set[int], dict[int, int]]:
    """Solve Hungarian assignment and create links.

    Original lines: 1863-1886

    Parameters
    ----------
    cost_matrix : np.ndarray
        Cost matrix of shape (n_prev, n_curr).
    prev_nuclei : list
        List of Nucleus objects from previous frame.
    curr_nuclei : list
        List of Nucleus objects from current frame.
    plausibility_check_fn : callable
        Function(prev_nucleus, curr_nucleus) -> bool for validation.
    tracks_dict : dict
        Dictionary mapping track_id to list of nuclei.
    track_history_dict : dict
        Dictionary mapping track_id to list of timepoints.
    next_track_id_container : list
        Mutable container [next_track_id].
    cost_threshold : float, optional
        Maximum cost to accept assignment, by default 1.0.

    Returns
    -------
    Tuple[Set[int], Set[int], Dict[int, int]]
        (matched_prev_indices, matched_curr_indices, row_to_curr_map)
    """
    rows, cols = linear_sum_assignment(cost_matrix)

    matched_prev: set[int] = set()
    matched_curr: set[int] = set()
    row_to_curr: dict[int, int] = {}
    next_track_id = next_track_id_container[0]

    for r, c in zip(rows, cols, strict=False):
        if cost_matrix[r, c] >= cost_threshold:
            continue  # Ignore high-cost assignments

        prev_n = prev_nuclei[r]
        curr_n = curr_nuclei[c]

        # Plausibility check
        if not plausibility_check_fn(prev_n, curr_n):
            continue

        # Assign track ID (create new track if needed)
        if prev_n.track_id not in tracks_dict:
            prev_n.track_id = next_track_id
            tracks_dict[next_track_id] = [prev_n]
            track_history_dict[next_track_id] = [prev_n.timepoint]
            next_track_id += 1

        release_prior_claim(prev_n, curr_n, tracks_dict)
        curr_n.track_id = prev_n.track_id
        curr_n.track_length = prev_n.track_length + 1
        # Record parent linkage for CellProfiler compatibility
        curr_n.parent_object_number = prev_n.label_id
        curr_n.parent_image_number = prev_n.timepoint
        tracks_dict[prev_n.track_id].append(curr_n)

        matched_prev.add(r)
        matched_curr.add(c)
        row_to_curr[r] = c

    next_track_id_container[0] = next_track_id

    return matched_prev, matched_curr, row_to_curr


def swap_if_better(
    cost_matrix: np.ndarray,
    prev_nuclei: list,
    curr_nuclei: list,
    matched_prev: set[int],
    matched_curr: set[int],
    row_to_curr: dict[int, int],
    plausibility_check_fn,
    tracks_dict: dict,
    track_history_dict: dict,
    next_track_id_container: list,
    mitosis_cost_threshold: float = 0.7,
    max_daughter_parent_ratio: float = 0.80,
    min_daughter_volume_um3: float = 0.0,
    predictions_by_obj: dict[tuple[int, int], tuple[str, float]] | None = None,
) -> None:
    """Swap assignments if better overlap exists, or detect mitosis.

    For every unmatched current nucleus, check if it overlaps a previous nucleus
    better than that nucleus's current match. If so, swap. If both overlaps are
    strong, treat as mitosis.

    Original lines: 1888-1982

    Parameters
    ----------
    cost_matrix : np.ndarray
        Cost matrix of shape (n_prev, n_curr).
    prev_nuclei : list
        List of Nucleus objects from previous frame.
    curr_nuclei : list
        List of Nucleus objects from current frame.
    matched_prev : Set[int]
        Set of matched previous indices (modified in-place).
    matched_curr : Set[int]
        Set of matched current indices (modified in-place).
    row_to_curr : Dict[int, int]
        Map from previous index to current index (modified in-place).
    plausibility_check_fn : callable
        Function(prev_nucleus, curr_nucleus) -> bool.
    tracks_dict : dict
        Dictionary mapping track_id to list of nuclei.
    track_history_dict : dict
        Dictionary mapping track_id to list of timepoints.
    next_track_id_container : list
        Mutable container [next_track_id].
    mitosis_cost_threshold : float, optional
        Threshold for detecting mitosis (both costs must be below this).
    """
    n_curr = len(curr_nuclei)
    next_track_id = next_track_id_container[0]

    # Parent rows that have already divided (mitosis). They must not accept any
    # further links: once a parent splits into two daughters, a later current
    # nucleus whose argmin happens to be that row should fall through to a fresh
    # track, not re-extend the consumed parent.
    rows_consumed_by_mitosis: set[int] = set()

    for curr_idx_unmatched in set(range(n_curr)) - matched_curr:
        col = cost_matrix[:, curr_idx_unmatched]
        best_row = int(np.argmin(col))
        best_cost = float(col[best_row])

        if best_cost >= 1.0:  # No meaningful overlap
            continue

        if best_row in rows_consumed_by_mitosis:
            continue

        if best_row not in row_to_curr:
            # Previous nucleus not matched - easy case
            prev_n = prev_nuclei[best_row]
            curr_n = curr_nuclei[curr_idx_unmatched]

            if not plausibility_check_fn(prev_n, curr_n):
                continue

            # Ensure prev has a valid track before linking
            if prev_n.track_id is None or prev_n.track_id not in tracks_dict:
                prev_n.track_id = next_track_id
                tracks_dict[next_track_id] = [prev_n]
                track_history_dict[next_track_id] = [prev_n.timepoint]
                next_track_id += 1

            release_prior_claim(prev_n, curr_n, tracks_dict)
            curr_n.track_id = prev_n.track_id
            curr_n.track_length = prev_n.track_length + 1
            # Record parent linkage for CellProfiler compatibility
            curr_n.parent_object_number = prev_n.label_id
            curr_n.parent_image_number = prev_n.timepoint
            tracks_dict[prev_n.track_id].append(curr_n)

            matched_prev.add(best_row)
            matched_curr.add(curr_idx_unmatched)
            row_to_curr[best_row] = curr_idx_unmatched
            continue

        # Previous nucleus already linked - compare costs
        old_curr_idx = row_to_curr[best_row]
        old_cost = float(cost_matrix[best_row, old_curr_idx])

        # Case A: Both links are strong -> mitosis
        if old_cost < mitosis_cost_threshold and best_cost < mitosis_cost_threshold:
            parent_prev = prev_nuclei[best_row]
            child_n = curr_nuclei[curr_idx_unmatched]  # Second child
            old_curr_n = curr_nuclei[old_curr_idx]  # First child (already linked)

            if not plausibility_check_fn(parent_prev, child_n):
                continue

            # Volume validation for mitosis
            parent_vol = getattr(parent_prev, "volume_um3", 0.0) or parent_prev.area
            d1_vol = getattr(old_curr_n, "volume_um3", 0.0) or old_curr_n.area
            d2_vol = getattr(child_n, "volume_um3", 0.0) or child_n.area

            # Each daughter must exceed minimum volume
            if min_daughter_volume_um3 > 0 and (d1_vol < min_daughter_volume_um3 or d2_vol < min_daughter_volume_um3):
                continue
            # Each daughter must be smaller than parent (prevents re-linking same cell)
            if parent_vol > 0 and (
                d1_vol > max_daughter_parent_ratio * parent_vol or d2_vol > max_daughter_parent_ratio * parent_vol
            ):
                continue
            # Combined volume must approximate parent (mass conservation). The band
            # is phenotype-modulated (opt-in): a mitotic parent widens it (accept a
            # real division with an under-segmented daughter), a confidently-interphase
            # parent tightens it (reject a volume-only false division). "unknown"/off
            # reproduces the 0.60/1.40 default exactly.
            combined_low, combined_high = 0.60, 1.40
            if predictions_by_obj:
                from .phenotype_gate import parent_phenotype_state, swap_combined_band

                # ``old_curr_n`` (the first daughter) is still linked into the parent's
                # track here — it is not detached until below — and it sits at the current
                # frame, the tail of the phenotype window. Exclude it so the gate reflects
                # the parent's pre-division phenotype, not the daughter's current-frame call.
                parent_track = tracks_dict.get(parent_prev.track_id) or [parent_prev]
                parent_track = [n for n in parent_track if n is not old_curr_n] or [parent_prev]
                combined_low, combined_high = swap_combined_band(
                    parent_phenotype_state(parent_track, predictions_by_obj)
                )
            if parent_vol > 0:
                combined = d1_vol + d2_vol
                if combined < combined_low * parent_vol or combined > combined_high * parent_vol:
                    continue

            # FIX: First child also needs new track_id (currently has parent's)
            # Remove first child from parent's track
            try:
                tracks_dict[parent_prev.track_id].remove(old_curr_n)
            except (ValueError, KeyError):
                pass

            # Give first child new track ID with parent linkage
            old_curr_n.track_id = next_track_id
            old_curr_n.parent_id = parent_prev.track_id
            old_curr_n.parent_object_number = parent_prev.label_id
            old_curr_n.parent_image_number = parent_prev.timepoint
            tracks_dict[next_track_id] = [old_curr_n]
            track_history_dict[next_track_id] = [old_curr_n.timepoint]
            try:
                parent_prev.children_ids.append(old_curr_n.track_id)
            except Exception:
                parent_prev.children_ids = [old_curr_n.track_id]
            next_track_id += 1

            # Second child: new track with parent linkage. It was unmatched here but
            # gap closing may already hold it on another track.
            prior = tracks_dict.get(child_n.track_id)
            if prior is not None:
                prior[:] = [m for m in prior if m is not child_n]
                if not prior:
                    del tracks_dict[child_n.track_id]
            child_n.track_id = next_track_id
            child_n.parent_id = parent_prev.track_id
            child_n.parent_object_number = parent_prev.label_id
            child_n.parent_image_number = parent_prev.timepoint
            tracks_dict[next_track_id] = [child_n]
            track_history_dict[next_track_id] = [child_n.timepoint]
            parent_prev.children_ids.append(child_n.track_id)
            next_track_id += 1

            # Both daughters now have fresh track IDs. Clear the stale
            # row->curr mapping so a later iteration doesn't read an obsolete
            # cost, keep best_row in matched_prev so distance_rescue (which scans
            # rows not in matched_prev) can't re-link it, and mark it consumed so
            # a later curr whose argmin is this row falls through to a new track.
            row_to_curr.pop(best_row, None)
            rows_consumed_by_mitosis.add(best_row)

            matched_curr.add(curr_idx_unmatched)
            continue

        # Case B: Alternative is strictly better -> swap
        if best_cost + 1e-6 < old_cost:
            # Unlink old current nucleus
            old_curr_n = curr_nuclei[old_curr_idx]

            # Remove from original track
            try:
                tracks_dict[prev_nuclei[best_row].track_id].remove(old_curr_n)
            except (ValueError, KeyError):
                logger.debug(f"Warning: Could not remove nucleus from track {prev_nuclei[best_row].track_id}")

            # Give it a fresh track ID (no parent linkage - starts new track)
            old_curr_n.track_id = next_track_id
            old_curr_n.parent_object_number = None
            old_curr_n.parent_image_number = None
            tracks_dict[next_track_id] = [old_curr_n]
            track_history_dict[next_track_id] = [old_curr_n.timepoint]
            next_track_id += 1

            matched_curr.discard(old_curr_idx)

            # Link the better nucleus
            prev_n = prev_nuclei[best_row]
            new_curr_n = curr_nuclei[curr_idx_unmatched]

            if not plausibility_check_fn(prev_n, new_curr_n):
                continue

            release_prior_claim(prev_n, new_curr_n, tracks_dict)
            new_curr_n.track_id = prev_n.track_id
            new_curr_n.track_length = prev_n.track_length + 1
            # Record parent linkage for CellProfiler compatibility
            new_curr_n.parent_object_number = prev_n.label_id
            new_curr_n.parent_image_number = prev_n.timepoint
            tracks_dict[prev_n.track_id].append(new_curr_n)

            matched_curr.add(curr_idx_unmatched)
            row_to_curr[best_row] = curr_idx_unmatched

    next_track_id_container[0] = next_track_id


def distance_rescue(
    prev_nuclei: list,
    curr_nuclei: list,
    matched_prev: set[int],
    matched_curr: set[int],
    proximity_gate: float,
    min_volume_threshold: float,
    plausibility_check_fn,
    tracks_dict: dict,
    track_history_dict: dict,
    next_track_id_container: list,
    max_volume_ratio: float = 5.0,
    z_scale: float = 1.0,
) -> None:
    """Distance-based fallback for unmatched nuclei.

    Links remaining nuclei by proximity if they are within proximity_gate and
    pass volume ratio and plausibility checks.

    Original lines: 1983-2093

    Parameters
    ----------
    prev_nuclei : list
        List of Nucleus objects from previous frame.
    curr_nuclei : list
        List of Nucleus objects from current frame.
    matched_prev : Set[int]
        Set of matched previous indices (modified in-place).
    matched_curr : Set[int]
        Set of matched current indices (modified in-place).
    proximity_gate : float
        Maximum distance for rescue links.
    min_volume_threshold : float
        Minimum nucleus volume to consider.
    plausibility_check_fn : callable
        Function(prev_nucleus, curr_nucleus) -> bool.
    tracks_dict : dict
        Dictionary mapping track_id to list of nuclei.
    track_history_dict : dict
        Dictionary mapping track_id to list of timepoints.
    next_track_id_container : list
        Mutable container [next_track_id].
    max_volume_ratio : float, optional
        Maximum area ratio to allow, by default 5.0.
    z_scale : float, optional
        Anisotropy correction: physical_z = voxel_z * z_scale, by default 1.0.
    """
    n_prev = len(prev_nuclei)
    n_curr = len(curr_nuclei)

    remaining_prev = [idx for idx in range(n_prev) if idx not in matched_prev]
    remaining_curr = [idx for idx in range(n_curr) if idx not in matched_curr]

    if not (remaining_prev and remaining_curr):
        return

    # Filter by volume threshold
    indices_prev = []
    prev_pts_list = []
    for idx in remaining_prev:
        pn = prev_nuclei[idx]
        if pn.centroid is None or pn.area < min_volume_threshold:
            continue
        indices_prev.append(idx)
        prev_pts_list.append(pn.centroid)

    indices_curr = []
    curr_pts_list = []
    for idx in remaining_curr:
        cn = curr_nuclei[idx]
        if cn.centroid is None or cn.area < min_volume_threshold:
            continue
        indices_curr.append(idx)
        curr_pts_list.append(cn.centroid)

    if not (prev_pts_list and curr_pts_list):
        return

    # Compute distances with anisotropy correction (GPU if available)
    if USE_GPU:
        try:
            prev_pts = cp.asarray(prev_pts_list, dtype=cp.float32)
            curr_pts = cp.asarray(curr_pts_list, dtype=cp.float32)
            diffs = prev_pts[:, None, :] - curr_pts[None, :, :]
            diffs[:, :, 0] *= z_scale  # anisotropy correction on z
            dists = cp.sqrt(cp.sum(diffs * diffs, axis=2))
            dists_np = cp.asnumpy(dists)
        except Exception:
            prev_pts = np.asarray(prev_pts_list, dtype=np.float32)
            curr_pts = np.asarray(curr_pts_list, dtype=np.float32)
            diffs = prev_pts[:, None, :] - curr_pts[None, :, :]
            diffs[:, :, 0] *= z_scale  # anisotropy correction on z
            dists_np = np.sqrt(np.sum(diffs * diffs, axis=2))
    else:
        prev_pts = np.asarray(prev_pts_list, dtype=np.float32)
        curr_pts = np.asarray(curr_pts_list, dtype=np.float32)
        diffs = prev_pts[:, None, :] - curr_pts[None, :, :]
        diffs[:, :, 0] *= z_scale  # anisotropy correction on z
        dists_np = np.sqrt(np.sum(diffs * diffs, axis=2))

    next_track_id = next_track_id_container[0]

    # T9: require mutual nearest-neighbor agreement before a rescue link.
    # Each previous nucleus picks its nearest current nucleus (row argmin); a
    # purely one-directional pick is greedy and order-dependent, letting one
    # parent steal a daughter that is actually closest to a different parent
    # (or letting two parents contend for the same daughter). A link is only
    # accepted when the chosen current nucleus also picks this previous nucleus
    # as ITS nearest (column argmin), i.e. the pair are mutual nearest
    # neighbors. This is the second-pass filter from the finding.
    nearest_prev_for_curr = np.argmin(dists_np, axis=0)

    for ip, prev_idx in enumerate(indices_prev):
        jc = int(np.argmin(dists_np[ip]))
        dist_val = float(dists_np[ip, jc])

        if dist_val > proximity_gate:
            continue

        # Mutual-NN gate: the nearest current nucleus must also have this
        # previous nucleus as its nearest candidate, otherwise skip the link.
        if int(nearest_prev_for_curr[jc]) != ip:
            continue

        curr_idx = indices_curr[jc]
        if curr_idx in matched_curr:
            continue
        prev_n = prev_nuclei[prev_idx]
        curr_n = curr_nuclei[curr_idx]

        # Volume ratio check
        volume_ratio = max(prev_n.area, curr_n.area) / max(min(prev_n.area, curr_n.area), 1)
        if volume_ratio > max_volume_ratio:
            continue

        # Plausibility check
        if not plausibility_check_fn(prev_n, curr_n):
            continue

        # Create track if needed
        if prev_n.track_id not in tracks_dict:
            prev_n.track_id = next_track_id
            tracks_dict[next_track_id] = [prev_n]
            track_history_dict[next_track_id] = [prev_n.timepoint]
            next_track_id += 1

        release_prior_claim(prev_n, curr_n, tracks_dict)
        curr_n.track_id = prev_n.track_id
        curr_n.track_length = prev_n.track_length + 1
        # Record parent linkage for CellProfiler compatibility
        curr_n.parent_object_number = prev_n.label_id
        curr_n.parent_image_number = prev_n.timepoint
        tracks_dict[prev_n.track_id].append(curr_n)

        matched_prev.add(prev_idx)
        matched_curr.add(curr_idx)

    next_track_id_container[0] = next_track_id
