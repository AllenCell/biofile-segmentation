"""GPU-accelerated IoU (Intersection over Union) computation for nucleus tracking.

This module provides efficient overlap-based matching between nuclei in consecutive
frames. It uses GPU acceleration when available (CuPy) and falls back to NumPy.

The core algorithm computes sparse intersection counts between labeled masks using
vectorized bincount operations, avoiding per-nucleus boolean mask extraction.

Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
Lines: 861-983, 1761-2093
"""

import logging

import numpy as np

# Device-aware: cupy imports fine on a host with no usable GPU and only fails
# on the first kernel launch, so gate on the probe, not on the import.
from bfs2.tracking.cost_functions import release_prior_claim
from bfs2.utils.xp import HAS_CUPY as USE_GPU

logger = logging.getLogger(__name__)

# Try to import GPU libraries
try:
    import cupy as cp
except ImportError:
    cp = None

# Hungarian solver: prefer cupyx GPU version, fall back to scipy CPU version
# The 400x400 solver is fast on CPU (~5ms); the GPU advantage is in cost matrix building
GPU_HUNGARIAN_AVAILABLE = False
gpu_linear_sum_assignment = None
if USE_GPU:
    try:
        from cupyx.scipy.optimize import linear_sum_assignment as _gpu_lsa

        gpu_linear_sum_assignment = _gpu_lsa
        GPU_HUNGARIAN_AVAILABLE = True
        logger.info("GPU Hungarian solver available (cupyx.scipy.optimize)")
    except ImportError:
        pass

    if not GPU_HUNGARIAN_AVAILABLE:
        try:
            from scipy.optimize import linear_sum_assignment as _cpu_lsa

            def _gpu_cost_cpu_solve(cost_gpu):
                """Build cost on GPU, solve on CPU (fast for <1000x1000)."""
                cost_np = cp.asnumpy(cost_gpu)
                return _cpu_lsa(cost_np)

            gpu_linear_sum_assignment = _gpu_cost_cpu_solve
            GPU_HUNGARIAN_AVAILABLE = True
            logger.info("GPU Hungarian: cost matrix on GPU, solver on CPU (scipy fallback)")
        except ImportError:
            pass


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
    if USE_GPU:
        try:
            areas_gpu = cp.bincount(cp.asarray(mask).ravel())
            return cp.asnumpy(areas_gpu)
        except Exception:
            pass

    return np.bincount(mask.ravel())


def gpu_overlap_hungarian(
    prev_mask: np.ndarray,
    curr_mask: np.ndarray,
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
) -> tuple[set[int], set[int], np.ndarray | None, dict[int, int]]:
    """Fully GPU-accelerated overlap-based Hungarian matching.

    Builds cost matrix with IoU + distance + size + motion term on GPU,
    solves assignment on GPU, and applies plausibility gates.

    Returns matched_prev, matched_curr, cost_matrix (numpy), row_to_curr mapping.
    The cost matrix and row_to_curr are returned so the caller can run
    swap_if_better (mitosis detection) and distance_rescue.

    Original lines: 885-978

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

    Returns
    -------
    Tuple[Set[int], Set[int], Optional[np.ndarray], Dict[int, int]]
        (matched_prev_indices, matched_curr_indices, cost_matrix_numpy, row_to_curr_map)
    """
    if not (USE_GPU and GPU_HUNGARIAN_AVAILABLE):
        return set(), set(), None, {}

    try:
        # Initialize cost matrix upfront (always needed)
        cost_gpu = cp.full((len(prev_nuclei), len(curr_nuclei)), float(dummy_cost), dtype=cp.float32)

        # Pre-compute centroids on GPU (used by both overlap and fallback paths)
        cent_prev = cp.asarray([n.centroid for n in prev_nuclei], dtype=cp.float32)
        cent_curr = cp.asarray([n.centroid for n in curr_nuclei], dtype=cp.float32)

        # --- Overlap-based costs (conditional, no early returns) ---
        prev_gpu = cp.asarray(prev_mask, dtype=cp.int32)
        curr_gpu = cp.asarray(curr_mask, dtype=cp.int32)

        areas_prev = cp.bincount(prev_gpu.ravel())
        areas_curr = cp.bincount(curr_gpu.ravel())

        # Only the curr max is needed now: it is the pair-encoding base. The
        # prev max was the other dimension of the dense matrix that
        # _pair_overlap_counts replaced.
        max_curr_label = int(cp.max(curr_gpu))

        pf = prev_gpu.ravel()
        cf = curr_gpu.ravel()
        valid = (pf > 0) & (cf > 0)

        if bool(valid.any()):
            pid = pf[valid]
            cid = cf[valid]
            base = int(max_curr_label + 1)
            pairs = pid.astype(cp.int64) * base + cid.astype(cp.int64)
            # Sparse pair counts — see _pair_overlap_counts. Only label pairs
            # that actually share a voxel exist here, in the same (prev, curr)
            # sorted order the dense nonzero() produced.
            p_labels, c_labels, inter_counts = _pair_overlap_counts(pairs, base)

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

                        cost_gpu[p_idx, c_idx] = costs_sel

        # --- Distance-based fallback for zero-overlap pairs ---
        if len(prev_nuclei) > 0 and len(curr_nuclei) > 0:
            cent_prev_s = cent_prev.copy()
            cent_prev_s[:, 0] *= z_scale
            cent_curr_s = cent_curr.copy()
            cent_curr_s[:, 0] *= z_scale
            # T11: accumulate squared distance per axis instead of materializing
            # the (n_prev, n_curr, 3) broadcast intermediate. Per-element squares,
            # z+y+x summation order, and float32 dtype are unchanged -> identical
            # dist_all, ~3x lower peak memory for the temporary.
            dz = cent_prev_s[:, 0][:, None] - cent_curr_s[:, 0][None, :]
            dy = cent_prev_s[:, 1][:, None] - cent_curr_s[:, 1][None, :]
            dx = cent_prev_s[:, 2][:, None] - cent_curr_s[:, 2][None, :]
            dist_all = cp.sqrt(dz**2 + dy**2 + dx**2)

            needs_fallback = cost_gpu >= dummy_cost - 1e-6
            within_range = dist_all < search_radius
            fallback_mask = needs_fallback & within_range

            if bool(cp.any(fallback_mask)):
                d_norm = dist_all[fallback_mask] / max(search_radius, 1e-6)
                fb_costs = d_norm + dist_weight  # unified: same formula with IoU=0

                if size_weight > 0:
                    fi, fj = cp.nonzero(fallback_mask)
                    fi_np = cp.asnumpy(fi)
                    fj_np = cp.asnumpy(fj)
                    a_p = cp.asarray([prev_nuclei[i].area for i in fi_np], dtype=cp.float32)
                    a_c = cp.asarray([curr_nuclei[j].area for j in fj_np], dtype=cp.float32)
                    fb_costs = fb_costs + size_weight * cp.abs(a_p - a_c) / cp.maximum(a_p, a_c)

                cost_gpu[fallback_mask] = fb_costs.astype(cp.float32)

        # --- Solve on GPU (always runs) ---
        rows_gpu, cols_gpu = gpu_linear_sum_assignment(cost_gpu)
        # cupyx linear_sum_assignment may return numpy or cupy arrays
        rows = cp.asnumpy(rows_gpu) if hasattr(rows_gpu, "get") else rows_gpu
        cols = cp.asnumpy(cols_gpu) if hasattr(cols_gpu, "get") else cols_gpu

        # Apply assignments with plausibility checks.
        # N10: pull the cost matrix to the host ONCE up front. Indexing ``cost_gpu``
        # inside the loop forced a device sync per assignment; ``cost_gpu`` is not
        # mutated below, so the hoisted copy holds exactly the same float32 values.
        cost_np = cp.asnumpy(cost_gpu)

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

    except Exception as e:
        import traceback as _tb

        logger.warning(f"GPU overlap Hungarian failed: {type(e).__name__}: {e}\n{_tb.format_exc()}")
        return set(), set(), None, {}
