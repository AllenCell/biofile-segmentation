"""GPU-accelerated IoU (Intersection over Union) computation for nucleus tracking.

This module provides efficient overlap-based matching between nuclei in consecutive
frames. It uses GPU acceleration when available (CuPy) and falls back to NumPy.

The core algorithm computes sparse intersection counts between labeled masks using
vectorized bincount operations, avoiding per-nucleus boolean mask extraction.

Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
Lines: 861-983, 1761-2093
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Try to import GPU libraries
try:
    import cupy as cp
    USE_GPU = True
except ImportError:
    USE_GPU = False
    cp = None

# Try to import GPU Hungarian solver
GPU_HUNGARIAN_AVAILABLE = False
if USE_GPU:
    try:
        from cupyx.scipy.optimize import linear_sum_assignment as gpu_linear_sum_assignment
        GPU_HUNGARIAN_AVAILABLE = True
    except ImportError:
        pass


def compute_intersection_counts_gpu(
    prev_mask: np.ndarray,
    curr_mask: np.ndarray,
    max_prev_label: int,
    max_curr_label: int
) -> Optional[np.ndarray]:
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

        # Encode pairs as single integers for bincount
        key_base = int(max_curr_label + 1)
        pairs = pid.astype(cp.int64) * key_base + cid.astype(cp.int64)

        counts = cp.bincount(
            pairs,
            minlength=(int(max_prev_label) + 1) * (int(max_curr_label) + 1)
        )

        return cp.asnumpy(counts)

    except Exception as e:
        logger.debug(f"GPU intersection count failed: {e}")
        return None


def compute_intersection_counts_cpu(
    prev_mask: np.ndarray,
    curr_mask: np.ndarray,
    max_prev_label: int,
    max_curr_label: int
) -> Optional[np.ndarray]:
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

        counts_np = np.bincount(
            pairs,
            minlength=(max_prev_label + 1) * (max_curr_label + 1)
        )

        return counts_np

    except Exception as e:
        logger.debug(f"CPU intersection count failed: {e}")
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
    dummy_cost: float = 2.0
) -> tuple[set[int], set[int]]:
    """Fully GPU-accelerated overlap-based Hungarian matching.

    Builds cost matrix with IoU + distance term on GPU, solves assignment on GPU,
    and applies plausibility gates. Avoids CPU/GPU transfers until final assignment.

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

    Returns
    -------
    Tuple[Set[int], Set[int]]
        (matched_prev_indices, matched_curr_indices)
    """
    if not (USE_GPU and GPU_HUNGARIAN_AVAILABLE):
        return set(), set()

    try:
        prev_gpu = cp.asarray(prev_mask, dtype=cp.int32)
        curr_gpu = cp.asarray(curr_mask, dtype=cp.int32)

        # Compute areas on GPU
        areas_prev = cp.bincount(prev_gpu.ravel())
        areas_curr = cp.bincount(curr_gpu.ravel())

        max_prev_label = int(cp.max(prev_gpu))
        max_curr_label = int(cp.max(curr_gpu))

        # Compute intersections via pair bincount
        pf = prev_gpu.ravel()
        cf = curr_gpu.ravel()
        valid = (pf > 0) & (cf > 0)

        if not bool(valid.any()):
            return set(), set()

        pid = pf[valid]
        cid = cf[valid]
        base = int(max_curr_label + 1)
        pairs = pid.astype(cp.int64) * base + cid.astype(cp.int64)
        counts = cp.bincount(
            pairs,
            minlength=(max_prev_label + 1) * (max_curr_label + 1)
        )
        inter_mat = counts.reshape((max_prev_label + 1, max_curr_label + 1))

        # Map labels to indices
        prev_label_to_idx = {n.label_id: i for i, n in enumerate(prev_nuclei)}
        curr_label_to_idx = {n.label_id: i for i, n in enumerate(curr_nuclei)}

        # Filter nonzero intersections to present labels
        p_labels, c_labels = cp.nonzero(inter_mat)
        if p_labels.size == 0:
            return set(), set()

        p_np = cp.asnumpy(p_labels)
        c_np = cp.asnumpy(c_labels)
        keep = [
            pl in prev_label_to_idx and cl in curr_label_to_idx
            for pl, cl in zip(p_np, c_np)
        ]
        if not any(keep):
            return set(), set()

        keep_idx = cp.asarray(np.nonzero(keep)[0])
        p_labels = p_labels[keep_idx]
        c_labels = c_labels[keep_idx]

        # Compute overlaps and filter by 20% threshold
        inter_vals = inter_mat[p_labels, c_labels].astype(cp.float32)
        overlap_prev = inter_vals / cp.maximum(areas_prev[p_labels], 1)
        overlap_curr = inter_vals / cp.maximum(areas_curr[c_labels], 1)
        good = (overlap_prev >= 0.20) & (overlap_curr >= 0.20)

        if not bool(good.any()):
            return set(), set()

        p_labels = p_labels[good]
        c_labels = c_labels[good]
        inter_vals = inter_vals[good]

        # Build sparse cost on GPU
        p_idx = cp.asarray(
            [prev_label_to_idx[int(pl)] for pl in cp.asnumpy(p_labels)],
            dtype=cp.int32
        )
        c_idx = cp.asarray(
            [curr_label_to_idx[int(cl)] for cl in cp.asnumpy(c_labels)],
            dtype=cp.int32
        )

        # Compute distances on GPU
        cent_prev = cp.asarray(
            [n.centroid for n in prev_nuclei],
            dtype=cp.float32
        )
        cent_curr = cp.asarray(
            [n.centroid for n in curr_nuclei],
            dtype=cp.float32
        )
        diffs = cent_prev[p_idx] - cent_curr[c_idx]
        dists = cp.sqrt(cp.sum(diffs * diffs, axis=1))

        # Compute IoU and cost
        overlap_frac = inter_vals / (
            areas_prev[p_labels] + areas_curr[c_labels] - inter_vals
        )
        costs_sel = (1.0 - overlap_frac) + dist_weight * (
            dists / max(search_radius, 1e-6)
        )

        # Dense cost matrix on GPU
        cost_gpu = cp.full(
            (len(prev_nuclei), len(curr_nuclei)),
            float(dummy_cost),
            dtype=cp.float32
        )
        cost_gpu[p_idx, c_idx] = costs_sel

        # Solve on GPU
        rows_gpu, cols_gpu = gpu_linear_sum_assignment(cost_gpu)
        rows = cp.asnumpy(rows_gpu)
        cols = cp.asnumpy(cols_gpu)

        # Apply assignments with plausibility checks
        matched_prev = set()
        matched_curr = set()
        next_track_id = next_track_id_container[0]

        for r, c in zip(rows, cols):
            if float(cost_gpu[r, c].get()) >= 1.0:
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

            curr_n.track_id = prev_n.track_id
            curr_n.track_length = prev_n.track_length + 1
            tracks_dict[prev_n.track_id].append(curr_n)

            matched_prev.add(int(r))
            matched_curr.add(int(c))

        # Update next_track_id
        next_track_id_container[0] = next_track_id

        return matched_prev, matched_curr

    except Exception as e:
        logger.debug(f"GPU overlap Hungarian failed: {e}")
        return set(), set()
