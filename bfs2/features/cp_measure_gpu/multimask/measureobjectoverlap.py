"""
GPU-accelerated Object Overlap Measurements.

This module provides CuPy-based GPU acceleration for overlap analysis:
- Precision, recall, F-factor
- Rand index
- Earth Mover's Distance (EMD)
"""

import numpy as np

from ..backend import (
    GPU_AVAILABLE,
    to_gpu,
)

if GPU_AVAILABLE:
    import cupy as cp


def _compute_overlap_stats_gpu(ground_truth: "cp.ndarray", test: "cp.ndarray") -> tuple[float, float, float]:
    """
    Compute precision, recall, and F-factor for overlap.

    Parameters
    ----------
    ground_truth : cupy.ndarray
        Ground truth labels
    test : cupy.ndarray
        Test/predicted labels

    Returns
    -------
    tuple
        (precision, recall, f_factor)
    """
    gt_binary = ground_truth > 0
    test_binary = test > 0

    intersection = cp.sum(gt_binary & test_binary)
    gt_count = cp.sum(gt_binary)
    test_count = cp.sum(test_binary)

    precision = float(intersection / test_count) if test_count > 0 else 0.0
    recall = float(intersection / gt_count) if gt_count > 0 else 0.0

    if precision + recall > 0:
        f_factor = 2 * precision * recall / (precision + recall)
    else:
        f_factor = 0.0

    return precision, recall, f_factor


def _rand_scores_from_labels(gt_flat, test_flat, xp) -> tuple[float, float]:
    """
    Standard contingency-table Rand Index and Adjusted Rand Index.

    Backend-agnostic: ``xp`` is the array module (``numpy`` or ``cupy``) so the
    exact same numerics run on CPU (tested directly) and GPU (parity by
    construction). Uses the standard pair-counting definition matching
    ``sklearn.metrics.rand_score`` / ``adjusted_rand_score``:

        a       = sum_ij C(n_ij, 2)        (pairs grouped together in both)
        sum_a   = sum_i  C(a_i, 2)         (pairs together in ground truth)
        sum_b   = sum_j  C(b_j, 2)         (pairs together in test)
        RI      = (total_pairs + 2a - sum_a - sum_b) / total_pairs
        ARI     = (a - sum_a*sum_b/total_pairs)
                  / (0.5*(sum_a+sum_b) - sum_a*sum_b/total_pairs)

    Parameters
    ----------
    gt_flat, test_flat : array-like (1-D)
        Cluster labels for the pixel set under comparison (same length).
    xp : module
        Array backend (numpy or cupy).

    Returns
    -------
    tuple
        (rand_index, adjusted_rand_index)
    """
    n = int(gt_flat.shape[0])
    if n < 2:
        return 1.0, 1.0

    # Compact label encodings and a single combined key per pixel.
    _, gt_idx = xp.unique(gt_flat, return_inverse=True)
    _, test_idx = xp.unique(test_flat, return_inverse=True)
    gt_idx = gt_idx.astype(xp.int64).ravel()
    test_idx = test_idx.astype(xp.int64).ravel()
    n_test = int(test_idx.max()) + 1

    cell_counts = xp.bincount(gt_idx * n_test + test_idx).astype(xp.float64)
    a_i = xp.bincount(gt_idx).astype(xp.float64)
    b_j = xp.bincount(test_idx).astype(xp.float64)

    def _comb2(x):
        return x * (x - 1.0) / 2.0

    sum_comb = float(_comb2(cell_counts).sum())
    sum_a = float(_comb2(a_i).sum())
    sum_b = float(_comb2(b_j).sum())
    total_pairs = n * (n - 1) / 2.0

    rand_index = (total_pairs + 2.0 * sum_comb - sum_a - sum_b) / total_pairs

    expected = sum_a * sum_b / total_pairs
    max_index = 0.5 * (sum_a + sum_b)
    denom = max_index - expected
    if denom == 0.0:
        # Degenerate clusterings (e.g. a single cluster); ARI is 1 when the
        # observed agreement equals the expected, else 0.
        adjusted_rand = 1.0 if sum_comb == expected else 0.0
    else:
        adjusted_rand = (sum_comb - expected) / denom

    return float(rand_index), float(adjusted_rand)


def _compute_rand_index_gpu(ground_truth: "cp.ndarray", test: "cp.ndarray") -> tuple[float, float]:
    """
    Compute the standard Rand Index and Adjusted Rand Index on GPU.

    F21: the previous implementation randomly subsampled to 10k pixels (making
    the result non-deterministic), used a Python per-pixel loop to build the
    contingency table, and applied a non-standard Rand formula. This now uses
    the full pixel set and the standard pair-counting definition via the shared
    :func:`_rand_scores_from_labels` helper (validated against sklearn on CPU).

    Parameters
    ----------
    ground_truth : cupy.ndarray
        Ground truth labels
    test : cupy.ndarray
        Test/predicted labels

    Returns
    -------
    tuple
        (rand_index, adjusted_rand_index)
    """
    # Compare over the union of foreground pixels (preserves prior pixel set).
    fg_mask = (ground_truth > 0) | (test > 0)
    if int(cp.sum(fg_mask)) < 2:
        return 1.0, 1.0

    return _rand_scores_from_labels(ground_truth[fg_mask], test[fg_mask], cp)


def _compute_emd_approximation_gpu(source: "cp.ndarray", destination: "cp.ndarray", n_points: int = 50) -> float:
    """
    Compute approximate Earth Mover's Distance using K-means representative points.

    Parameters
    ----------
    source : cupy.ndarray
        Source labels
    destination : cupy.ndarray
        Destination labels
    n_points : int
        Number of representative points

    Returns
    -------
    float
        Approximate EMD
    """
    # Get coordinates of foreground pixels
    source_coords = cp.column_stack(cp.where(source > 0))
    dest_coords = cp.column_stack(cp.where(destination > 0))

    if len(source_coords) == 0 or len(dest_coords) == 0:
        return float("nan")

    # Sample points if too many
    if len(source_coords) > n_points:
        indices = cp.random.choice(len(source_coords), n_points, replace=False)
        source_points = source_coords[indices].astype(cp.float64)
    else:
        source_points = source_coords.astype(cp.float64)

    if len(dest_coords) > n_points:
        indices = cp.random.choice(len(dest_coords), n_points, replace=False)
        dest_points = dest_coords[indices].astype(cp.float64)
    else:
        dest_points = dest_coords.astype(cp.float64)

    # Compute pairwise distances
    n_source = len(source_points)
    n_dest = len(dest_points)

    # Simple greedy matching for EMD approximation
    total_dist = 0.0
    source_weights = cp.ones(n_source) / n_source
    dest_weights = cp.ones(n_dest) / n_dest

    for i in range(n_source):
        # Find closest destination point
        dists = cp.sqrt(cp.sum((dest_points - source_points[i]) ** 2, axis=1))

        # Weight by remaining capacity
        weighted_dists = dists / (dest_weights + 1e-10)
        closest_idx = int(cp.argmin(weighted_dists))

        # Move mass
        mass = min(float(source_weights[i]), float(dest_weights[closest_idx]))
        total_dist += mass * float(dists[closest_idx])

        source_weights[i] -= mass
        dest_weights[closest_idx] -= mass

    return total_dist


def measureobjectoverlap_gpu(
    ground_truth: np.ndarray, test: np.ndarray, compute_emd: bool = False, use_gpu: bool | None = None
) -> dict[str, float]:
    """
    GPU-accelerated object overlap measurements.

    Parameters
    ----------
    ground_truth : numpy.ndarray
        Ground truth labeled mask
    test : numpy.ndarray
        Test/predicted labeled mask
    compute_emd : bool
        Whether to compute Earth Mover's Distance
    use_gpu : bool, optional
        Force GPU mode

    Returns
    -------
    dict
        Dictionary of overlap measurements
    """
    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    if not use_gpu:
        from cp_measure.multimask.measureobjectoverlap import measureobjectoverlap

        return measureobjectoverlap(ground_truth, test, compute_emd)

    gt_gpu = to_gpu(ground_truth)
    test_gpu = to_gpu(test)

    results = {}

    # Precision, Recall, F-factor
    precision, recall, f_factor = _compute_overlap_stats_gpu(gt_gpu, test_gpu)
    results["Precision"] = precision
    results["Recall"] = recall
    results["F-factor"] = f_factor

    # Rand Index
    rand_index, adjusted_rand = _compute_rand_index_gpu(gt_gpu, test_gpu)
    results["RandIndex"] = rand_index
    results["AdjustedRandIndex"] = adjusted_rand

    # Earth Mover's Distance (optional, computationally expensive)
    if compute_emd:
        emd = _compute_emd_approximation_gpu(gt_gpu, test_gpu)
        results["EarthMoversDistance"] = emd

    # Additional metrics
    gt_binary = gt_gpu > 0
    test_binary = test_gpu > 0

    # True/False Positives/Negatives
    tp = float(cp.sum(gt_binary & test_binary))
    fp = float(cp.sum(~gt_binary & test_binary))
    fn = float(cp.sum(gt_binary & ~test_binary))
    tn = float(cp.sum(~gt_binary & ~test_binary))

    results["TruePositiveRate"] = tp / (tp + fn) if (tp + fn) > 0 else 0
    results["FalsePositiveRate"] = fp / (fp + tn) if (fp + tn) > 0 else 0
    results["TrueNegativeRate"] = tn / (tn + fp) if (tn + fp) > 0 else 0
    results["FalseNegativeRate"] = fn / (fn + tp) if (fn + tp) > 0 else 0

    return results
