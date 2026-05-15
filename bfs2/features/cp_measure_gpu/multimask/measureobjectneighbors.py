"""
GPU-accelerated Object Neighbors Measurements.

Computes neighbor relationships between labeled objects using efficient
shift-based adjacency detection on GPU. All operations are vectorized
using CuPy array operations (no per-object Python loops).

Methods
-------
- "adjacent": Detect touching objects (immediate pixel neighbors)
- "expand": Detect objects within N pixels of each other
- "within": Use centroid-to-centroid distance threshold
"""

import numpy as np

from ..backend import (
    GPU_AVAILABLE,
    to_cpu,
    to_gpu,
)

if GPU_AVAILABLE:
    import cupy as cp


def _get_adjacency_offsets(ndim: int) -> list[tuple[int, ...]]:
    """All immediate neighbor offsets (8-connected for 2D, 26-connected for 3D)."""
    offsets = []
    if ndim == 2:
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if (dy, dx) != (0, 0):
                    offsets.append((dy, dx))
    elif ndim == 3:
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if (dz, dy, dx) != (0, 0, 0):
                        offsets.append((dz, dy, dx))
    return offsets


def _get_disk_offsets(distance: int, ndim: int) -> list[tuple[int, ...]]:
    """All integer offsets within Euclidean disk/sphere of given radius."""
    dist_sq = distance * distance
    offsets = []
    r = range(-distance, distance + 1)
    if ndim == 2:
        for dy in r:
            for dx in r:
                d = dy * dy + dx * dx
                if 0 < d <= dist_sq:
                    offsets.append((dy, dx))
    elif ndim == 3:
        for dz in r:
            for dy in r:
                for dx in r:
                    d = dz * dz + dy * dy + dx * dx
                    if 0 < d <= dist_sq:
                        offsets.append((dz, dy, dx))
    return offsets


def _compute_slices(
    offset: tuple[int, ...],
) -> tuple[tuple[slice, ...], tuple[slice, ...]]:
    """Compute array slices for comparing labels1[pos] with labels2[pos + offset].

    Returns slices such that labels1[slices1] aligns with labels2[slices2],
    avoiding wrap-around at array boundaries.
    """
    slices1 = []
    slices2 = []
    for o in offset:
        if o > 0:
            slices1.append(slice(None, -o))
            slices2.append(slice(o, None))
        elif o < 0:
            slices1.append(slice(-o, None))
            slices2.append(slice(None, o))
        else:
            slices1.append(slice(None))
            slices2.append(slice(None))
    return tuple(slices1), tuple(slices2)


def _compute_neighbors_shift(
    labels1: "cp.ndarray",
    labels2: "cp.ndarray",
    offsets: list[tuple[int, ...]],
    unique_labels1: "cp.ndarray",
) -> dict:
    """Compute neighbors using shift-based adjacency detection (vectorized).

    For each pixel offset in the neighborhood, compares labels1[pos] with
    labels2[pos + offset]. Where both are positive and different, the two
    labels are neighbors. Uses encoded pair IDs and bincount for fully
    vectorized counting with no per-object Python loops.
    """
    nobjects = len(unique_labels1)
    max_label = max(int(labels1.max()), int(labels2.max())) + 1

    all_pair_ids = []
    touching_mask = cp.zeros_like(labels1, dtype=cp.bool_)

    for offset in offsets:
        slices1, slices2 = _compute_slices(offset)
        l1 = labels1[slices1]
        l2 = labels2[slices2]

        # Boundary: pixels where labels1 and labels2 have different positive labels
        boundary = (l1 > 0) & (l2 > 0) & (l1 != l2)

        # Encode (label1, label2) pairs as single int64 for efficient unique counting
        pairs = l1[boundary].astype(cp.int64) * max_label + l2[boundary].astype(cp.int64)
        if pairs.size > 0:
            all_pair_ids.append(pairs)

        # Track which pixels in labels1 touch a different label in labels2
        touching_mask[slices1] |= boundary

    # Count unique neighbors per label using bincount
    neighbor_count = cp.zeros(nobjects, dtype=cp.int32)
    neighbor_labels = [""] * nobjects
    if all_pair_ids:
        unique_pairs = cp.unique(cp.concatenate(all_pair_ids))
        pair_l1 = (unique_pairs // max_label).astype(cp.int64)
        pair_l2 = (unique_pairs % max_label).astype(cp.int64)

        # Map label values to sequential indices
        label_to_idx = cp.full(max_label, -1, dtype=cp.int64)
        label_to_idx[unique_labels1.astype(cp.int64)] = cp.arange(nobjects, dtype=cp.int64)

        pair_idx = label_to_idx[pair_l1]
        # Filter: valid primary label index AND non-background neighbor
        valid = (pair_idx >= 0) & (pair_l2 > 0)
        if cp.any(valid):
            neighbor_count = cp.bincount(pair_idx[valid], minlength=nobjects).astype(cp.int32)

            # Build per-object neighbor label lists (on CPU — small data)
            pair_idx_cpu = to_cpu(pair_idx[valid])
            pair_l2_cpu = to_cpu(pair_l2[valid])
            for obj_idx, neighbor_label in zip(pair_idx_cpu, pair_l2_cpu):
                if neighbor_labels[obj_idx]:
                    neighbor_labels[obj_idx] += f",{int(neighbor_label)}"
                else:
                    neighbor_labels[obj_idx] = str(int(neighbor_label))

    # Percent touching: fraction of each object's pixels that border a different label
    percent_touching = cp.zeros(nobjects, dtype=cp.float64)
    if cp.any(touching_mask):
        touching_labels = labels1[touching_mask].astype(cp.int64)
        touch_counts = cp.bincount(touching_labels, minlength=max_label).astype(cp.float64)
        total_counts = cp.bincount(labels1[labels1 > 0].astype(cp.int64), minlength=max_label).astype(cp.float64)

        label_ints = unique_labels1.astype(cp.int64)
        has_pixels = total_counts[label_ints] > 0
        percent_touching[has_pixels] = touch_counts[label_ints[has_pixels]] / total_counts[label_ints[has_pixels]]

    return {
        "neighbor_count": neighbor_count,
        "percent_touching": percent_touching,
        "neighbor_labels": neighbor_labels,
    }


def _compute_centroids_vectorized(
    labels_gpu: "cp.ndarray",
    unique_labels: "cp.ndarray",
    nobjects: int,
    max_label: int,
) -> "cp.ndarray":
    """Compute centroids using bincount (fully vectorized, no per-object loops)."""
    ndim = labels_gpu.ndim
    mask = labels_gpu > 0
    coords = cp.where(mask)
    flat_labels = labels_gpu[mask].astype(cp.int64)

    counts = cp.bincount(flat_labels, minlength=max_label).astype(cp.float64)
    label_ints = unique_labels.astype(cp.int64)
    valid = counts[label_ints] > 0

    centroids = cp.zeros((nobjects, ndim), dtype=cp.float64)
    for d in range(ndim):
        coord_sums = cp.bincount(flat_labels, weights=coords[d].astype(cp.float64), minlength=max_label)
        centroids[valid, d] = coord_sums[label_ints[valid]] / counts[label_ints[valid]]

    return centroids


def _compute_neighbor_labels_cpu(
    labels1: np.ndarray,
    labels2: np.ndarray,
) -> list[str]:
    """Compute per-object neighbor label IDs using shift-based detection (CPU/numpy).

    Returns a list of comma-separated label ID strings, one per object in labels1.
    """
    unique_labels1 = np.unique(labels1)
    unique_labels1 = unique_labels1[unique_labels1 > 0]
    nobjects = len(unique_labels1)
    if nobjects == 0:
        return []

    max_label = max(int(labels1.max()), int(labels2.max())) + 1
    offsets = _get_adjacency_offsets(labels1.ndim)

    all_pair_ids = []
    for offset in offsets:
        slices1, slices2 = _compute_slices(offset)
        l1 = labels1[slices1]
        l2 = labels2[slices2]
        boundary = (l1 > 0) & (l2 > 0) & (l1 != l2)
        pairs = l1[boundary].astype(np.int64) * max_label + l2[boundary].astype(np.int64)
        if pairs.size > 0:
            all_pair_ids.append(pairs)

    neighbor_labels = [""] * nobjects
    if all_pair_ids:
        unique_pairs = np.unique(np.concatenate(all_pair_ids))
        pair_l1 = (unique_pairs // max_label).astype(np.int64)
        pair_l2 = (unique_pairs % max_label).astype(np.int64)

        label_to_idx = np.full(max_label, -1, dtype=np.int64)
        label_to_idx[unique_labels1.astype(np.int64)] = np.arange(nobjects, dtype=np.int64)

        pair_idx = label_to_idx[pair_l1]
        # Filter: valid primary label index AND non-background neighbor
        valid = (pair_idx >= 0) & (pair_l2 > 0)
        for obj_idx, neighbor_label in zip(pair_idx[valid], pair_l2[valid]):
            if neighbor_labels[obj_idx]:
                neighbor_labels[obj_idx] += f",{int(neighbor_label)}"
            else:
                neighbor_labels[obj_idx] = str(int(neighbor_label))

    return neighbor_labels


def measureobjectneighbors_gpu(
    labels1: np.ndarray,
    labels2: np.ndarray,
    distance_method: str = "adjacent",
    distance: int = 0,
    use_gpu: bool | None = None,
) -> dict[str, np.ndarray]:
    """
    GPU-accelerated neighbor measurements.

    Uses shift-based adjacency detection: for each pixel offset in a
    neighborhood, compares labels1[pos] with labels2[pos + offset] to find
    touching/nearby objects. All operations are vectorized.

    Parameters
    ----------
    labels1 : numpy.ndarray
        Primary labeled mask (2D or 3D)
    labels2 : numpy.ndarray
        Secondary labeled mask (can be same as labels1)
    distance_method : str
        "adjacent" (touching), "expand" (within pixel distance),
        or "within" (centroid distance)
    distance : int
        Pixel distance for "expand", or centroid threshold for "within"
    use_gpu : bool, optional
        Force GPU mode. Default: auto-detect.

    Returns
    -------
    dict[str, numpy.ndarray]
        NumberOfNeighbors, PercentTouching, FirstClosestDistance,
        SecondClosestDistance, AngleBetweenNeighbors
    """
    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    if not use_gpu:
        from cp_measure.multimask.measureobjectneighbors import measureobjectneighbors

        result = measureobjectneighbors(labels1, labels2, distance_method, distance)
        result["NeighborLabelIDs"] = _compute_neighbor_labels_cpu(labels1, labels2)
        return result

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

    ndim = labels1_gpu.ndim

    # Choose pixel offsets based on distance method
    if distance_method == "expand" and distance > 1:
        offsets = _get_disk_offsets(distance, ndim)
    else:
        # "adjacent" or small expand: immediate neighbors (8/26-connected)
        offsets = _get_adjacency_offsets(ndim)

    # Shift-based neighbor detection (vectorized)
    neighbor_info = _compute_neighbors_shift(labels1_gpu, labels2_gpu, offsets, unique_labels1)

    # Vectorized centroid computation using bincount
    max_label1 = int(unique_labels1.max()) + 1
    max_label2 = int(unique_labels2.max()) + 1
    centroids1 = _compute_centroids_vectorized(labels1_gpu, unique_labels1, nobjects1, max_label1)
    centroids2 = _compute_centroids_vectorized(labels2_gpu, unique_labels2, nobjects2, max_label2)

    # Vectorized pairwise distances using broadcasting
    diff = centroids1[:, cp.newaxis, :] - centroids2[cp.newaxis, :, :]  # (n1, n2, ndim)
    dists = cp.sqrt(cp.sum(diff**2, axis=2))  # (n1, n2)

    # Exclude self-distances for labels appearing in both sets
    max_label_both = max(max_label1, max_label2)
    label2_idx = cp.full(max_label_both, -1, dtype=cp.int64)
    label2_idx[unique_labels2.astype(cp.int64)] = cp.arange(nobjects2, dtype=cp.int64)
    self_col = label2_idx[unique_labels1.astype(cp.int64)]
    has_self = self_col >= 0
    if cp.any(has_self):
        rows = cp.arange(nobjects1, dtype=cp.int64)[has_self]
        dists[rows, self_col[has_self]] = cp.inf

    # For "within" method, override neighbor count with centroid distance threshold
    if distance_method == "within" and distance > 0:
        neighbor_info["neighbor_count"] = cp.sum(dists <= distance, axis=1).astype(cp.int32)

    # First and second closest distances
    sorted_dists = cp.sort(dists, axis=1)
    first_closest = sorted_dists[:, 0] if nobjects2 > 0 else cp.zeros(nobjects1)
    second_closest = sorted_dists[:, 1] if sorted_dists.shape[1] > 1 else cp.zeros(nobjects1)

    # Replace inf with 0 (no neighbor found)
    first_closest = cp.where(cp.isinf(first_closest), 0.0, first_closest)
    second_closest = cp.where(cp.isinf(second_closest), 0.0, second_closest)

    # Angle to closest neighbor (2D projection using last 2 spatial axes)
    closest_idx = cp.argmin(dists, axis=1)
    dy = centroids2[closest_idx, -2] - centroids1[:, -2]
    dx = centroids2[closest_idx, -1] - centroids1[:, -1]
    angle_between = cp.arctan2(dy, dx) * 180.0 / cp.pi

    return {
        "NumberOfNeighbors": to_cpu(neighbor_info["neighbor_count"]),
        "PercentTouching": to_cpu(neighbor_info["percent_touching"]),
        "NeighborLabelIDs": neighbor_info["neighbor_labels"],
        "FirstClosestDistance": to_cpu(first_closest),
        "SecondClosestDistance": to_cpu(second_closest),
        "AngleBetweenNeighbors": to_cpu(angle_between),
    }


# Alias for backward compatibility
measureobjectneighbors = measureobjectneighbors_gpu
