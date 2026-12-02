"""GPU-accelerated IoU (Intersection over Union) computation for nucleus tracking.

This module provides efficient overlap-based matching between nuclei in consecutive
frames. It uses GPU acceleration when available (CuPy) and falls back to NumPy.

The core algorithm computes sparse intersection counts between labeled masks using
vectorized bincount operations, avoiding per-nucleus boolean mask extraction.

Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
Lines: 861-983, 1761-2093
"""

import logging
from typing import TYPE_CHECKING, cast

import numpy as np

# Device-aware: cupy imports fine on a host with no usable GPU and only fails
# on the first kernel launch, so gate on the probe, not on the import.
from bfs2.tracking.cost_functions import (
    _entries_at,
    _merge_costs,
    add_appearance_cost,
    assign_with_no_link_option,
    candidate_pairs,
    release_prior_claim,
)
from bfs2.tracking.sparse_labels import (
    SparseLabels,
    as_sparse,
    blocked_label_counts,
    blocked_pair_counts,
    overlap_pairs,
)
from bfs2.utils.xp import HAS_CUPY as USE_GPU
from bfs2.utils.xp import to_device_pinned

if TYPE_CHECKING:
    from bfs2.tracking.ooc_frames import FrameTables

logger = logging.getLogger(__name__)

# Try to import GPU libraries
try:
    import cupy as cp
except ImportError:
    cp = None

# The cost matrix is built on the GPU; the assignment itself is solved on the CPU by
# ``assign_with_no_link_option`` (a few ms even for the augmented 2N x 2N problem).
GPU_HUNGARIAN_AVAILABLE = bool(USE_GPU)


def _pair_overlap_counts(pairs, base: int):
    """Count co-occurrences of encoded ``(prev_label, curr_label)`` pairs on GPU.

    Returns ``(prev_labels, curr_labels, counts)`` for pairs that actually share
    at least one voxel, sorted by ``(prev_label, curr_label)`` — the same order
    ``cp.nonzero`` yielded from the dense matrix this replaced.

    A dense ``cp.bincount(pairs, minlength=(max_prev+1) * (max_curr+1))``
    allocates one bin per label PAIR, which is quadratic in the label count:
    ~2600 nuclei per frame already needs 6.9M bins, and every bin but the few
    thousand co-occurring ones was discarded by the ``cp.nonzero`` that
    immediately followed. It is also the exact shape that trips a CuPy 14.1.1
    bug — a bincount with a large ``minlength`` AND a large input raises
    ``cudaErrorIllegalAddress``, poisoning the CUDA context so the NEXT
    timepoint dies at an unrelated ``cp.asarray``. Counting only the pairs that
    occur avoids both the quadratic allocation and the bug.
    """
    pair_ids, counts = cp.unique(pairs, return_counts=True)
    return pair_ids // base, pair_ids % base, counts


def compute_intersection_counts_gpu(
    prev_mask: np.ndarray, curr_mask: np.ndarray, max_prev_label: int, max_curr_label: int
) -> np.ndarray | None:
    """Compute intersection counts between two labeled masks on GPU.

    Uses CuPy's bincount to efficiently compute voxel overlap between all pairs
    of labels in O(N) time, where N is the number of voxels.

    Original lines: 861-883

    Parameters
    ----------
    prev_mask : np.ndarray
        Previous frame's labeled mask (uint16 or int32).
    curr_mask : np.ndarray
        Current frame's labeled mask (uint16 or int32).
    max_prev_label : int
        Maximum label ID in previous mask.
    max_curr_label : int
        Maximum label ID in current mask.

    Returns
    -------
    Optional[np.ndarray]
        Flattened array of intersection counts with length
        (max_prev_label + 1) * (max_curr_label + 1), or None if GPU unavailable
        or an error occurs.
    """
    if not USE_GPU:
        return None

    try:
        prev_gpu = cp.asarray(prev_mask, dtype=cp.int32)
        curr_gpu = cp.asarray(curr_mask, dtype=cp.int32)
        prev_flat = prev_gpu.ravel()
        curr_flat = curr_gpu.ravel()

        # Only count overlapping foreground voxels
        valid = (prev_flat > 0) & (curr_flat > 0)
        if not bool(valid.any()):
            return None

        pid = prev_flat[valid]
        cid = curr_flat[valid]

        # max_prev_label / max_curr_label are caller-supplied. If either
        # under-reports what the mask actually contains, the `pid * key_base +
        # cid` encoding stops being injective -- e.g. with key_base=2, (1, 3)
        # and (2, 1) both encode to 5 -- so counts merge onto the wrong label
        # pair, and the ids also run past the dense array this returns. Refuse
        # the call instead of returning quietly wrong overlaps.
        observed_prev = int(pid.max())
        observed_curr = int(cid.max())
        if observed_prev > int(max_prev_label) or observed_curr > int(max_curr_label):
            logger.debug(
                "GPU intersection count: declared maxima (prev=%s, curr=%s) do not cover "
                "observed labels (prev=%d, curr=%d)",
                max_prev_label,
                max_curr_label,
                observed_prev,
                observed_curr,
            )
            return None

        # Encode pairs as single integers for bincount
        key_base = int(max_curr_label + 1)
        pairs = pid.astype(cp.int64) * key_base + cid.astype(cp.int64)

        # Scatter the sparse pair counts into the dense flat array this
        # function contracts to return. Building it with a single
        # cp.bincount(minlength=(max_prev+1)*(max_curr+1)) hits the same CuPy
        # 14.1.1 illegal-address bug described in _pair_overlap_counts. The
        # guard above makes the dense length sufficient for every pair id.
        pair_ids, pair_counts = cp.unique(pairs, return_counts=True)
        counts = cp.zeros((int(max_prev_label) + 1) * (int(max_curr_label) + 1), dtype=pair_counts.dtype)
        counts[pair_ids] = pair_counts

        return cp.asnumpy(counts)

    except Exception as e:
        logger.debug(f"GPU intersection count failed: {e}")
        return None


def compute_intersection_counts_cpu(
    prev_mask: np.ndarray, curr_mask: np.ndarray, max_prev_label: int, max_curr_label: int
) -> np.ndarray | None:
    """Compute intersection counts between two labeled masks on CPU.

    CPU fallback for compute_intersection_counts_gpu using NumPy.

    Original lines: 1816-1825

    Parameters
    ----------
    prev_mask : np.ndarray
        Previous frame's labeled mask.
    curr_mask : np.ndarray
        Current frame's labeled mask.
    max_prev_label : int
        Maximum label ID in previous mask.
    max_curr_label : int
        Maximum label ID in current mask.

    Returns
    -------
    Optional[np.ndarray]
        Flattened array of intersection counts, or None if no overlaps exist.
    """
    try:
        prev_flat = prev_mask.ravel().astype(np.int32, copy=False)
        curr_flat = curr_mask.ravel().astype(np.int32, copy=False)

        valid = (prev_flat > 0) & (curr_flat > 0)
        if not np.any(valid):
            return None

        pid = prev_flat[valid]
        cid = curr_flat[valid]

        key_base = max_curr_label + 1
        pairs = pid.astype(np.int64) * int(key_base) + cid.astype(np.int64)

        counts_np = np.bincount(pairs, minlength=(max_prev_label + 1) * (max_curr_label + 1))

        return counts_np

    except Exception as e:
        logger.debug(f"CPU intersection count failed: {e}")
        return None


def compute_intersection_counts_sparse_gpu(
    prev_mask: np.ndarray, curr_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute sparse intersection counts between two labeled masks on GPU.

    T17: the dense :func:`compute_intersection_counts_gpu` allocates a flat array
    of length ``(max_prev + 1) * (max_curr + 1)`` — sized by the label-ID space,
    not the number of objects — which blows up when label IDs are large/sparse.
    This variant returns only the non-zero overlap triplet
    ``(prev_labels, curr_labels, counts)`` using ``unique(..., return_counts=True)``
    on the encoded pairs, so memory scales with the number of overlapping pairs.

    The returned entries (and their order: ascending by encoded ``pid * base + cid``,
    i.e. lexicographic ``(pid, cid)``) are identical to the non-zero entries that
    ``np.nonzero`` would recover from the dense matrix, so downstream costs match
    bit-for-bit.

    Returns
    -------
    Optional[tuple]
        ``(prev_labels, curr_labels, counts)`` host arrays, or ``None`` if GPU is
        unavailable, an error occurs, or there are no overlapping foreground voxels.
    """
    if not USE_GPU:
        return None

    try:
        if isinstance(prev_mask, SparseLabels) or isinstance(curr_mask, SparseLabels):
            prev_sp, curr_sp = as_sparse(prev_mask), as_sparse(curr_mask)
            pid, cid = overlap_pairs(
                cp.asarray(prev_sp.idx),
                cp.asarray(prev_sp.labels),
                cp.asarray(curr_sp.idx),
                cp.asarray(curr_sp.labels),
                cp,
            )
            if not pid.size:
                return None
            pid, cid = pid.astype(cp.int64), cid.astype(cp.int64)
            max_curr_label = curr_sp.max()
        else:
            prev_gpu = cp.asarray(prev_mask, dtype=cp.int32)
            curr_gpu = cp.asarray(curr_mask, dtype=cp.int32)
            prev_flat = prev_gpu.ravel()
            curr_flat = curr_gpu.ravel()

            valid = (prev_flat > 0) & (curr_flat > 0)
            if not bool(valid.any()):
                return None

            pid = prev_flat[valid].astype(cp.int64)
            cid = curr_flat[valid].astype(cp.int64)

            max_curr_label = int(curr_gpu.max())
        base = int(max_curr_label + 1)
        pairs = pid * base + cid

        unique_pairs, counts = cp.unique(pairs, return_counts=True)
        p_labels = cp.asnumpy(unique_pairs // base)
        c_labels = cp.asnumpy(unique_pairs % base)
        counts_np = cp.asnumpy(counts)
        return p_labels, c_labels, counts_np

    except Exception as e:
        logger.debug(f"GPU sparse intersection count failed: {e}")
        return None


def compute_intersection_counts_sparse_cpu(
    prev_mask: np.ndarray, curr_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """CPU fallback for :func:`compute_intersection_counts_sparse_gpu` (T17).

    Returns the same ``(prev_labels, curr_labels, counts)`` sparse triplet using
    NumPy ``unique`` so memory scales with overlapping pairs rather than the
    label-ID space.
    """
    try:
        if isinstance(prev_mask, SparseLabels) or isinstance(curr_mask, SparseLabels):
            prev_sp, curr_sp = as_sparse(prev_mask), as_sparse(curr_mask)
            pid, cid = overlap_pairs(prev_sp.idx, prev_sp.labels, curr_sp.idx, curr_sp.labels, np)
            if not pid.size:
                return None
            pid, cid = pid.astype(np.int64), cid.astype(np.int64)
        else:
            prev_flat = prev_mask.ravel().astype(np.int32, copy=False)
            curr_flat = curr_mask.ravel().astype(np.int32, copy=False)

            valid = (prev_flat > 0) & (curr_flat > 0)
            if not np.any(valid):
                return None

            pid = prev_flat[valid].astype(np.int64)
            cid = curr_flat[valid].astype(np.int64)

        base = int(curr_mask.max()) + 1
        pairs = pid * base + cid

        unique_pairs, counts = np.unique(pairs, return_counts=True)
        p_labels = unique_pairs // base
        c_labels = unique_pairs % base
        return p_labels, c_labels, counts

    except Exception as e:
        logger.debug(f"CPU sparse intersection count failed: {e}")
        return None


def compute_areas_gpu(mask: np.ndarray) -> np.ndarray:
    """Compute per-label areas (voxel counts) on GPU.

    Original lines: 893-894, 1791-1794

    Parameters
    ----------
    mask : np.ndarray
        Labeled mask array.

    Returns
    -------
    np.ndarray
        Array where index i contains the voxel count for label i.
    """
    if isinstance(mask, SparseLabels):
        return mask.areas()
    if USE_GPU:
        try:
            areas_gpu = cp.bincount(cp.asarray(mask).ravel())
            return cp.asnumpy(areas_gpu)
        except Exception:
            pass

    return np.bincount(mask.ravel())


def _device_overlap_counts(prev_mask, curr_mask):  # pragma: no cover - GPU only
    """``(areas_prev, areas_curr, prev labels, curr labels, shared voxels)`` of two frames, on the device.

    ``SparseLabels.areas`` on the device: the background's count at index 0, as the dense bincount gave
    (a host bincount of each frame's labels cost 0.1 s a lattice frame). A block of the foreground at a
    time (sparse_labels.FOREGROUND_BLOCK_VOXELS), so device memory is bounded by the block, not by the
    frame. The pairs are those that actually share a voxel, in (prev, curr) sorted order -- the order the
    dense nonzero() produced (see _pair_overlap_counts).
    """
    prev_sp, curr_sp = as_sparse(prev_mask), as_sparse(curr_mask)
    areas_prev = blocked_label_counts(prev_sp.labels, cp, to_device_pinned)
    areas_prev[0] = prev_sp.size - prev_sp.labels.size
    areas_curr = blocked_label_counts(curr_sp.labels, cp, to_device_pinned)
    areas_curr[0] = curr_sp.size - curr_sp.labels.size
    p_labels, c_labels, inter_counts = blocked_pair_counts(prev_sp, curr_sp, cp, to_device_pinned)
    return areas_prev, areas_curr, p_labels, c_labels, inter_counts


def gpu_overlap_hungarian(
    prev_mask: "np.ndarray | SparseLabels | FrameTables",
    curr_mask: "np.ndarray | SparseLabels | FrameTables",
    prev_nuclei: list,
    curr_nuclei: list,
    search_radius: float,
    dist_weight: float,
    plausibility_check_fn,
    tracks_dict: dict,
    track_history_dict: dict,
    next_track_id_container: list,  # [next_id] - mutable container
    dummy_cost: float = 2.0,
    min_overlap_fraction: float = 0.05,
    size_weight: float = 0.0,
    motion_weight: float = 0.0,
    predicted_positions: dict[int, tuple] | None = None,
    z_scale: float = 1.0,
    appearance_costs=None,
    prev_offsets: np.ndarray | None = None,
    observe_costs=None,
    overlaps_out: dict[tuple[int, int], int] | None = None,
    pair_table: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[set[int], set[int], np.ndarray | None, dict[int, int]]:
    """Fully GPU-accelerated overlap-based Hungarian matching.

    Builds cost matrix with IoU + distance + size + motion term on GPU,
    solves assignment on GPU, and applies plausibility gates.

    Returns matched_prev, matched_curr, the link costs (``cost_functions.SparseCost``), row_to_curr mapping.
    The cost matrix and row_to_curr are returned so the caller can run
    swap_if_better (mitosis detection) and distance_rescue.

    Original lines: 885-978

    Parameters
    ----------
    prev_mask : np.ndarray or SparseLabels
        Previous frame's labeled mask.
    curr_mask : np.ndarray or SparseLabels
        Current frame's labeled mask.
    prev_nuclei : list
        List of Nucleus objects from previous frame.
    curr_nuclei : list
        List of Nucleus objects from current frame.
    search_radius : float
        Maximum search distance for normalization.
    dist_weight : float
        Weight for distance term in cost: cost = (1-IoU) + dist_weight*(d/R).
    plausibility_check_fn : callable
        Function(prev_nucleus, curr_nucleus) -> bool that validates link.
    tracks_dict : dict
        Dictionary mapping track_id to list of nuclei.
    track_history_dict : dict
        Dictionary mapping track_id to list of timepoints.
    next_track_id_container : list
        Mutable container [next_track_id] to be incremented.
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
    appearance_costs : callable | np.ndarray | None, optional
        Appearance term from ``cost_functions.appearance_cost_pairs`` (or the dense
        ``appearance_cost_matrix``), added to every candidate pair before the solve. None adds nothing.
    prev_offsets : np.ndarray | None, optional
        (n_prev, 3) displacement in voxels added to each previous centroid before any
        distance is measured, as in ``cost_functions.build_overlap_cost_matrix``.
    observe_costs : callable, optional
        Called with the matrix before the solve, as in ``cost_functions.solve_assignment``.
    overlaps_out : dict, optional
        Filled with ``(prev label, curr label) -> shared voxels`` for every overlapping pair.
    pair_table : tuple, optional
        For out-of-core frames (``ooc_frames.FrameTables``, which hold no voxels): the pair's
        ``(prev label, curr label, shared voxels)`` triplet, sorted by the pair, in place of counting it.

    Returns
    -------
    Tuple[Set[int], Set[int], Optional[np.ndarray], Dict[int, int]]
        (matched_prev_indices, matched_curr_indices, cost_matrix_numpy, row_to_curr_map)
    """
    if not (USE_GPU and GPU_HUNGARIAN_AVAILABLE):
        return set(), set(), None, {}

    # The link costs are kept as their candidate pairs (cost_functions.SparseCost): overlapping
    # pairs, then pairs within search_radius. A dense (n_prev, n_curr) matrix, with its
    # per-axis distance temporaries, was ~6 x 4.4 GB of device memory at 33,000 nuclei.
    n_prev_all, n_curr_all = len(prev_nuclei), len(curr_nuclei)
    ov_rows = ov_cols = np.zeros(0, dtype=np.int64)
    ov_vals = np.zeros(0, dtype=np.float32)

    # Pre-compute centroids on GPU (used by both overlap and fallback paths)
    cent_prev = cp.asarray([n.centroid for n in prev_nuclei], dtype=cp.float32)
    if prev_offsets is not None and len(prev_nuclei):
        cent_prev = cent_prev + cp.asarray(prev_offsets, dtype=cp.float32)
    cent_curr = cp.asarray([n.centroid for n in curr_nuclei], dtype=cp.float32)

    # --- Overlap-based costs (conditional, no early returns) ---
    # Only the foreground goes to the device (see sparse_labels): two int32 copies of a
    # dense 1.79 Gvoxel Fluo-N3DL-TRIF frame pair were 14 GB of device memory for 22,625
    # labelled voxels a frame. Through page-locked staging, widened on the device; the
    # voxel counts and the overlapping pairs are the same integers the dense masks gave.
    if pair_table is not None:  # pragma: no cover - GPU only
        tables = cast("tuple[FrameTables, FrameTables]", (prev_mask, curr_mask))
        areas_prev, areas_curr = cp.asarray(tables[0].areas()), cp.asarray(tables[1].areas())
        p_labels, c_labels, inter_counts = (cp.asarray(a) for a in pair_table)
    else:
        areas_prev, areas_curr, p_labels, c_labels, inter_counts = _device_overlap_counts(prev_mask, curr_mask)

    if p_labels.size:
        if overlaps_out is not None:  # pragma: no cover - GPU only
            overlaps_out.update(
                zip(
                    zip(cp.asnumpy(p_labels).tolist(), cp.asnumpy(c_labels).tolist(), strict=True),
                    cp.asnumpy(inter_counts).tolist(),
                    strict=True,
                )
            )

        prev_label_to_idx = {n.label_id: i for i, n in enumerate(prev_nuclei)}
        curr_label_to_idx = {n.label_id: i for i, n in enumerate(curr_nuclei)}

        if p_labels.size > 0:
            p_np = cp.asnumpy(p_labels)
            c_np = cp.asnumpy(c_labels)
            keep = [pl in prev_label_to_idx and cl in curr_label_to_idx for pl, cl in zip(p_np, c_np, strict=False)]

            if any(keep):
                keep_idx = cp.asarray(np.nonzero(keep)[0])
                p_labels = p_labels[keep_idx]
                c_labels = c_labels[keep_idx]

                inter_vals = inter_counts[keep_idx].astype(cp.float32)
                overlap_prev = inter_vals / cp.maximum(areas_prev[p_labels], 1)
                overlap_curr = inter_vals / cp.maximum(areas_curr[c_labels], 1)
                good = (overlap_prev >= min_overlap_fraction) & (overlap_curr >= min_overlap_fraction)

                if bool(good.any()):
                    p_labels = p_labels[good]
                    c_labels = c_labels[good]
                    inter_vals = inter_vals[good]

                    p_idx = cp.asarray([prev_label_to_idx[int(pl)] for pl in cp.asnumpy(p_labels)], dtype=cp.int32)
                    c_idx = cp.asarray([curr_label_to_idx[int(cl)] for cl in cp.asnumpy(c_labels)], dtype=cp.int32)

                    diffs = cent_prev[p_idx] - cent_curr[c_idx]
                    diffs[:, 0] *= z_scale
                    dists = cp.sqrt(cp.sum(diffs * diffs, axis=1))

                    overlap_frac = inter_vals / (areas_prev[p_labels] + areas_curr[c_labels] - inter_vals)
                    costs_sel = (dists / max(search_radius, 1e-6)) + dist_weight * (1.0 - overlap_frac)

                    if size_weight > 0:
                        a_prev = areas_prev[p_labels].astype(cp.float32)
                        a_curr = areas_curr[c_labels].astype(cp.float32)
                        size_diff = cp.abs(a_prev - a_curr) / cp.maximum(a_prev, a_curr)
                        costs_sel = costs_sel + size_weight * size_diff

                    if motion_weight > 0 and predicted_positions is not None:
                        p_np_labels = cp.asnumpy(p_labels)
                        c_idx_np = cp.asnumpy(c_idx)
                        motion_costs_np = np.zeros(len(p_np_labels), dtype=np.float32)
                        for k in range(len(p_np_labels)):
                            pred = predicted_positions.get(int(p_np_labels[k]))
                            if pred is not None:
                                ci = int(c_idx_np[k])
                                curr_cent = curr_nuclei[ci].centroid
                                diff = np.array(pred, dtype=np.float32) - np.array(curr_cent, dtype=np.float32)
                                diff[0] *= z_scale
                                motion_costs_np[k] = np.sqrt(np.sum(diff**2)) / max(search_radius, 1e-6)
                        costs_sel = costs_sel + motion_weight * cp.asarray(motion_costs_np)

                    ov_rows = cp.asnumpy(p_idx).astype(np.int64)
                    ov_cols = cp.asnumpy(c_idx).astype(np.int64)
                    ov_vals = cp.asnumpy(costs_sel.astype(cp.float32))

    # --- Distance-based fallback for zero-overlap pairs ---
    # Only pairs within search_radius can take one: a KD-tree superset, then the same
    # float32 distance the dense matrix took on the device, in the same z+y+x order.
    fb_rows = fb_cols = np.zeros(0, dtype=np.int64)
    fb_vals = np.zeros(0, dtype=np.float32)
    if n_prev_all > 0 and n_curr_all > 0:
        cent_prev_s = cent_prev.copy()
        cent_prev_s[:, 0] *= z_scale
        cent_curr_s = cent_curr.copy()
        cent_curr_s[:, 0] *= z_scale
        fi, fj = candidate_pairs(cp.asnumpy(cent_prev_s), cp.asnumpy(cent_curr_s), search_radius)
        fi_g, fj_g = cp.asarray(fi), cp.asarray(fj)
        dz = cent_prev_s[fi_g, 0] - cent_curr_s[fj_g, 0]
        dy = cent_prev_s[fi_g, 1] - cent_curr_s[fj_g, 1]
        dx = cent_prev_s[fi_g, 2] - cent_curr_s[fj_g, 2]
        dist = cp.sqrt(dz**2 + dy**2 + dx**2)
        current = cp.asarray(_entries_at(ov_rows, ov_cols, ov_vals, fi, fj, n_curr_all, dummy_cost))
        fallback_mask = (current >= dummy_cost - 1e-6) & (dist < search_radius)

        if bool(cp.any(fallback_mask)):
            d_norm = dist[fallback_mask] / max(search_radius, 1e-6)
            fb_costs = d_norm + dist_weight  # unified: same formula with IoU=0
            keep = cp.asnumpy(fallback_mask)
            fi_np, fj_np = fi[keep], fj[keep]

            if size_weight > 0:
                a_p = cp.asarray([prev_nuclei[i].area for i in fi_np], dtype=cp.float32)
                a_c = cp.asarray([curr_nuclei[j].area for j in fj_np], dtype=cp.float32)
                fb_costs = fb_costs + size_weight * cp.abs(a_p - a_c) / cp.maximum(a_p, a_c)

            fb_rows, fb_cols, fb_vals = fi_np, fj_np, cp.asnumpy(fb_costs.astype(cp.float32))

    # Apply assignments with plausibility checks, on the host, as the dense matrix was (N10).
    cost_np = add_appearance_cost(
        _merge_costs((n_prev_all, n_curr_all), ov_rows, ov_cols, ov_vals, fb_rows, fb_cols, fb_vals, dummy_cost),
        appearance_costs,
        dummy_cost,
    )
    # Same solve as the CPU path, so a nucleus that ends is not forced onto a neighbour.
    if observe_costs is not None:
        observe_costs(cost_np)
    rows, cols = assign_with_no_link_option(cost_np, 1.0, points=(cp.asnumpy(cent_prev), cp.asnumpy(cent_curr)))

    matched_prev = set()
    matched_curr = set()
    next_track_id = next_track_id_container[0]

    for r, c in zip(rows, cols, strict=False):
        # cost_np, hoisted above the loop by #619 (N10): indexing cost_gpu
        # here syncs the device once per assignment.
        if float(cost_np[int(r), int(c)]) >= 1.0:
            continue

        prev_n = prev_nuclei[r]
        curr_n = curr_nuclei[c]

        if not plausibility_check_fn(prev_n, curr_n):
            continue

        # Assign track ID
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

        matched_prev.add(int(r))
        matched_curr.add(int(c))

    next_track_id_container[0] = next_track_id

    # Build row_to_curr mapping and convert cost matrix for swap_if_better
    row_to_curr = {int(r): int(c) for r, c in zip(rows, cols, strict=False) if int(r) in matched_prev}

    return matched_prev, matched_curr, cost_np, row_to_curr
