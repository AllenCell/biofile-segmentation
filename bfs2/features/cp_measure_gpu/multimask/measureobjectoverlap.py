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


def _compute_overlap_stats_gpu(
    ground_truth: "cp.ndarray",
    test: "cp.ndarray"
) -> tuple[float, float, float]:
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


def _compute_rand_index_gpu(
    ground_truth: "cp.ndarray",
    test: "cp.ndarray"
) -> tuple[float, float]:
    """
    Compute Rand Index and Adjusted Rand Index on GPU.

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
    # Get all foreground pixels
    fg_mask = (ground_truth > 0) | (test > 0)
    n_pixels = int(cp.sum(fg_mask))

    if n_pixels < 2:
        return 1.0, 1.0

    gt_flat = ground_truth[fg_mask]
    test_flat = test[fg_mask]

    # Count pairs
    # Same cluster in both = a
    # Different cluster in both = d
    # Same in gt, different in test = b
    # Different in gt, same in test = c

    # For efficiency, we'll use a sampling approach for large images
    max_samples = 10000
    if n_pixels > max_samples:
        # Random sampling
        indices = cp.random.choice(n_pixels, max_samples, replace=False)
        gt_sample = gt_flat[indices]
        test_sample = test_flat[indices]
    else:
        gt_sample = gt_flat
        test_sample = test_flat

    n = len(gt_sample)

    # Compute contingency table efficiently
    gt_unique, gt_inverse = cp.unique(gt_sample, return_inverse=True)
    test_unique, test_inverse = cp.unique(test_sample, return_inverse=True)

    # Build contingency matrix
    contingency = cp.zeros((len(gt_unique), len(test_unique)), dtype=cp.int64)
    for i in range(n):
        contingency[gt_inverse[i], test_inverse[i]] += 1

    # Compute sums
    a = cp.sum(contingency**2)
    sum_gt = cp.sum(contingency.sum(axis=1)**2)
    sum_test = cp.sum(contingency.sum(axis=0)**2)

    n_pairs = n * (n - 1) / 2

    # Rand index
    rand_index = float((a - n) / 2 + (n_pairs - sum_gt/2 - sum_test/2 + a/2)) / n_pairs

    # Adjusted Rand Index
    expected = float(sum_gt * sum_test) / (4 * n_pairs**2) if n_pairs > 0 else 0
    max_index = float(sum_gt + sum_test) / (4 * n_pairs) if n_pairs > 0 else 0
    observed = float(a - n) / (2 * n_pairs) if n_pairs > 0 else 0

    if max_index - expected != 0:
        adjusted_rand = (observed - expected) / (max_index - expected)
    else:
        adjusted_rand = 0.0

    return rand_index, adjusted_rand


def _compute_emd_approximation_gpu(
    source: "cp.ndarray",
    destination: "cp.ndarray",
    n_points: int = 50
) -> float:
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
        return float('nan')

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
        dists = cp.sqrt(cp.sum((dest_points - source_points[i])**2, axis=1))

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
    ground_truth: np.ndarray,
    test: np.ndarray,
    compute_emd: bool = False,
    use_gpu: bool | None = None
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
    results['Precision'] = precision
    results['Recall'] = recall
    results['F-factor'] = f_factor

    # Rand Index
    rand_index, adjusted_rand = _compute_rand_index_gpu(gt_gpu, test_gpu)
    results['RandIndex'] = rand_index
    results['AdjustedRandIndex'] = adjusted_rand

    # Earth Mover's Distance (optional, computationally expensive)
    if compute_emd:
        emd = _compute_emd_approximation_gpu(gt_gpu, test_gpu)
        results['EarthMoversDistance'] = emd

    # Additional metrics
    gt_binary = gt_gpu > 0
    test_binary = test_gpu > 0

    # True/False Positives/Negatives
    tp = float(cp.sum(gt_binary & test_binary))
    fp = float(cp.sum(~gt_binary & test_binary))
    fn = float(cp.sum(gt_binary & ~test_binary))
    tn = float(cp.sum(~gt_binary & ~test_binary))

    results['TruePositiveRate'] = tp / (tp + fn) if (tp + fn) > 0 else 0
    results['FalsePositiveRate'] = fp / (fp + tn) if (fp + tn) > 0 else 0
    results['TrueNegativeRate'] = tn / (tn + fp) if (tn + fp) > 0 else 0
    results['FalseNegativeRate'] = fn / (fn + tp) if (fn + tp) > 0 else 0

    return results


# Alias for backward compatibility
measureobjectoverlap = measureobjectoverlap_gpu
