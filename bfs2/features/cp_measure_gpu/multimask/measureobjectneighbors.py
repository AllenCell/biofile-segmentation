"""
GPU-accelerated Object Neighbors Measurements.

This module provides CuPy-based GPU acceleration for neighbor analysis:
- Neighbor counting
- Distance calculations
- Adjacency detection
"""


import numpy as np

from ..backend import (
    GPU_AVAILABLE,
    to_cpu,
    to_gpu,
)

if GPU_AVAILABLE:
    import cupy as cp
    from cupyx.scipy import ndimage as cp_ndimage


def _dilate_labels_gpu(
    labels: "cp.ndarray",
    distance: int
) -> "cp.ndarray":
    """
    Dilate labels by a given distance on GPU.

    Parameters
    ----------
    labels : cupy.ndarray
        Labeled regions
    distance : int
        Dilation distance

    Returns
    -------
    cupy.ndarray
        Dilated labels
    """
    if distance == 0:
        return labels.copy()

    # Create structuring element
    y, x = cp.ogrid[-distance:distance+1, -distance:distance+1]
    footprint = (x*x + y*y <= distance*distance).astype(cp.bool_)

    # Dilate each label separately to avoid overlap conflicts
    unique_labels = cp.unique(labels)
    unique_labels = unique_labels[unique_labels > 0]

    result = labels.copy()
    for label in unique_labels:
        mask = labels == label
        dilated = cp_ndimage.binary_dilation(mask, structure=footprint)
        # Only extend into background
        result[(dilated) & (labels == 0)] = label

    return result


def _compute_neighbors_gpu(
    labels1: "cp.ndarray",
    labels2: "cp.ndarray",
    unique_labels1: "cp.ndarray"
) -> dict:
    """
    Compute neighbor information between two label sets on GPU.

    Parameters
    ----------
    labels1 : cupy.ndarray
        First label set
    labels2 : cupy.ndarray
        Second label set (possibly dilated)
    unique_labels1 : cupy.ndarray
        Unique labels in first set

    Returns
    -------
    dict
        Dictionary with neighbor counts and percentages
    """
    nobjects = len(unique_labels1)
    neighbor_count = cp.zeros(nobjects, dtype=cp.int32)
    percent_touching = cp.zeros(nobjects, dtype=cp.float64)

    for idx, label in enumerate(unique_labels1):
        mask1 = labels1 == label
        perimeter_mask = mask1 & (labels2 != label) & (labels2 > 0)

        # Count unique neighbors
        neighbors_at_border = labels2[perimeter_mask]
        if len(neighbors_at_border) > 0:
            unique_neighbors = cp.unique(neighbors_at_border)
            unique_neighbors = unique_neighbors[unique_neighbors != label]
            neighbor_count[idx] = len(unique_neighbors)

            # Percent touching
            total_perimeter = cp.sum(mask1)
            touching_perimeter = len(neighbors_at_border)
            percent_touching[idx] = touching_perimeter / total_perimeter if total_perimeter > 0 else 0

    return {
        'neighbor_count': neighbor_count,
        'percent_touching': percent_touching,
    }


def measureobjectneighbors_gpu(
    labels1: np.ndarray,
    labels2: np.ndarray,
    distance_method: str = "adjacent",
    distance: int = 0,
    use_gpu: bool | None = None
) -> dict[str, np.ndarray]:
    """
    GPU-accelerated neighbor measurements.

    Parameters
    ----------
    labels1 : numpy.ndarray
        First labeled mask
    labels2 : numpy.ndarray
        Second labeled mask
    distance_method : str
        "adjacent", "expand", or "within"
    distance : int
        Expansion distance for "expand" method
    use_gpu : bool, optional
        Force GPU mode

    Returns
    -------
    dict
        Dictionary of neighbor measurements
    """
    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    if not use_gpu:
        from cp_measure.multimask.measureobjectneighbors import measureobjectneighbors
        return measureobjectneighbors(labels1, labels2, distance_method, distance)

    labels1_gpu = to_gpu(labels1)
    labels2_gpu = to_gpu(labels2)

    unique_labels1 = cp.unique(labels1_gpu)
    unique_labels1 = unique_labels1[unique_labels1 > 0]

    unique_labels2 = cp.unique(labels2_gpu)
    unique_labels2 = unique_labels2[unique_labels2 > 0]

    nobjects1 = len(unique_labels1)
    nobjects2 = len(unique_labels2)

    if nobjects1 == 0 or nobjects2 == 0:
        return {}

    # Optionally expand labels
    if distance_method == "expand" and distance > 0:
        labels2_expanded = _dilate_labels_gpu(labels2_gpu, distance)
    else:
        labels2_expanded = labels2_gpu

    # Compute neighbor statistics
    neighbor_info = _compute_neighbors_gpu(labels1_gpu, labels2_expanded, unique_labels1)

    # Compute centroids for distance calculations
    centroids1 = cp.zeros((nobjects1, 2), dtype=cp.float64)
    centroids2 = cp.zeros((nobjects2, 2), dtype=cp.float64)

    for idx, label in enumerate(unique_labels1):
        mask = labels1_gpu == label
        coords = cp.where(mask)
        if len(coords[0]) > 0:
            centroids1[idx, 0] = cp.mean(coords[0].astype(cp.float64))
            centroids1[idx, 1] = cp.mean(coords[1].astype(cp.float64))

    for idx, label in enumerate(unique_labels2):
        mask = labels2_gpu == label
        coords = cp.where(mask)
        if len(coords[0]) > 0:
            centroids2[idx, 0] = cp.mean(coords[0].astype(cp.float64))
            centroids2[idx, 1] = cp.mean(coords[1].astype(cp.float64))

    # Compute pairwise distances
    first_closest_distance = cp.full(nobjects1, cp.inf)
    second_closest_distance = cp.full(nobjects1, cp.inf)

    for idx in range(nobjects1):
        dists = cp.sqrt(
            (centroids2[:, 0] - centroids1[idx, 0])**2 +
            (centroids2[:, 1] - centroids1[idx, 1])**2
        )

        if len(dists) > 0:
            sorted_dists = cp.sort(dists)
            first_closest_distance[idx] = sorted_dists[0]
            if len(sorted_dists) > 1:
                second_closest_distance[idx] = sorted_dists[1]

    # Compute angles to closest neighbor
    angle_between_neighbors = cp.zeros(nobjects1, dtype=cp.float64)
    for idx in range(nobjects1):
        dists = cp.sqrt(
            (centroids2[:, 0] - centroids1[idx, 0])**2 +
            (centroids2[:, 1] - centroids1[idx, 1])**2
        )
        if len(dists) > 0:
            closest_idx = cp.argmin(dists)
            dy = centroids2[closest_idx, 0] - centroids1[idx, 0]
            dx = centroids2[closest_idx, 1] - centroids1[idx, 1]
            angle_between_neighbors[idx] = cp.arctan2(dy, dx) * 180 / cp.pi

    results = {
        'NumberOfNeighbors': to_cpu(neighbor_info['neighbor_count']),
        'PercentTouching': to_cpu(neighbor_info['percent_touching']),
        'FirstClosestDistance': to_cpu(first_closest_distance),
        'SecondClosestDistance': to_cpu(second_closest_distance),
        'AngleBetweenNeighbors': to_cpu(angle_between_neighbors),
    }

    return results


# Alias for backward compatibility
measureobjectneighbors = measureobjectneighbors_gpu
