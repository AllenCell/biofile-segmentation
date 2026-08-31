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


# Above this radius, "expand" dispatches to the distance-transform path instead
# of the brute-force offset-shift loop. A 3D ball at distance=50 enumerates
# ~520K offsets; even small per-iter cost makes that path many minutes per
# task. The DT path is O(1) GPU ops regardless of distance.
_EXPAND_DT_THRESHOLD = 5


def _trim_memory_pool() -> None:
    """Release free CuPy blocks between large neighbor passes."""
    if GPU_AVAILABLE:
        cp.get_default_memory_pool().free_all_blocks()


def _get_adjacency_offsets(ndim: int) -> list[tuple[int, ...]]:
    """All immediate neighbor offsets (8-connected for 2D, 26-connected for 3D)."""
    offsets: list[tuple[int, ...]] = []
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
    offsets: list[tuple[int, ...]] = []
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

    touching_mask = cp.zeros_like(labels1, dtype=cp.bool_)
    unique_labels1_cpu = to_cpu(unique_labels1.astype(cp.int64))
    label_to_idx_cpu = np.full(max_label, -1, dtype=np.int64)
    label_to_idx_cpu[unique_labels1_cpu] = np.arange(nobjects, dtype=np.int64)
    # Lazy dict keyed by object index; avoids allocating N empty sets for
    # sparse scenes where most objects have no neighbors.
    neighbor_sets: dict[int, set[int]] = {}

    for offset in offsets:
        slices1, slices2 = _compute_slices(offset)
        l1 = labels1[slices1]
        l2 = labels2[slices2]

        # Boundary: pixels where labels1 and labels2 have different positive labels
        boundary = (l1 > 0) & (l2 > 0) & (l1 != l2)

        # Track which pixels in labels1 touch a different label in labels2
        touching_mask[slices1] |= boundary
        if cp.any(boundary):
            pairs = l1[boundary].astype(cp.int64) * max_label + l2[boundary].astype(cp.int64)
            unique_pairs_cpu = to_cpu(cp.unique(pairs))
            if unique_pairs_cpu.size > 0:
                pair_l1_cpu = (unique_pairs_cpu // max_label).astype(np.int64, copy=False)
                pair_l2_cpu = (unique_pairs_cpu % max_label).astype(np.int64, copy=False)
                pair_idx_cpu = label_to_idx_cpu[pair_l1_cpu]
                valid = (pair_idx_cpu >= 0) & (pair_l2_cpu > 0)
                for obj_idx, neighbor_label in zip(pair_idx_cpu[valid], pair_l2_cpu[valid], strict=False):
                    neighbor_sets.setdefault(int(obj_idx), set()).add(int(neighbor_label))
            del pairs
            _trim_memory_pool()

    neighbor_count = np.fromiter(
        (len(neighbor_sets.get(i, ())) for i in range(nobjects)),
        dtype=np.int32,
        count=nobjects,
    )
    neighbor_labels = [
        ",".join(str(label) for label in sorted(neighbor_sets[i])) if i in neighbor_sets else ""
        for i in range(nobjects)
    ]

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


def _compute_neighbors_expand_dt(
    labels1,
    labels2,
    distance: int,
    unique_labels1,
    *,
    xp=None,
    ndi=None,
    find_objects=None,
) -> dict:
    """Per-label bbox + distance-transform neighbor detection for large "expand" distance.

    Replaces the O(N_offsets) brute-force shift loop with one Euclidean
    distance transform per labels1 label, restricted to that label's
    bbox-expanded subregion. A 3D ball at distance=50 has ~520K offsets in
    the shift method; this path scales with N_labels1 × bbox_volume.

    Algorithm (matches offset-shift semantics exactly):

      For each labels1 label L1:
        1. Get bbox of L1 in labels1, expand by `distance`, clip to volume.
        2. Inside the expanded subregion, compute ``ndi.distance_transform_edt(
           ~(sub_l1 == L1))`` → distance from each subregion pixel to the
           nearest L1 pixel.
        3. Pixels where this distance ≤ `distance` AND ``sub_l2 > 0`` AND
           ``sub_l2 != L1`` give the labels2 neighbors of L1.
        4. ``percent_touching`` for L1: distance-transform the "other
           labels2" mask (``sub_l2 > 0 & sub_l2 != L1``), then fraction of
           L1 pixels with that distance ≤ `distance`.

    The brute-force shift path is still used for
    ``distance ≤ _EXPAND_DT_THRESHOLD`` where it's already fast.

    Parameters
    ----------
    labels1, labels2 : ndarray (cupy on GPU, numpy in tests)
        Labeled masks, same shape.
    distance : int
        Expansion radius in voxels (must be > 0).
    unique_labels1 : ndarray
        Non-background labels1 values, sorted ascending. Drives the output order.
    xp, ndi, find_objects : module/callable, optional
        Injected for testing on CPU (numpy + scipy). Defaults pick the GPU
        versions (cupy + cupyx.scipy.ndimage). ``find_objects`` accepts a CPU
        ndarray and returns a list of slice tuples (scipy.ndimage signature).

    Returns
    -------
    dict
        Same shape as ``_compute_neighbors_shift``:
        ``{"neighbor_count", "percent_touching", "neighbor_labels"}``.
    """
    if xp is None:
        if not GPU_AVAILABLE:
            raise RuntimeError("_compute_neighbors_expand_dt requires GPU when xp is not provided")
        xp = cp
    if ndi is None:
        from cupyx.scipy import ndimage as _cupyx_ndi  # noqa: PLC0415

        ndi = _cupyx_ndi
    if find_objects is None:
        # find_objects runs on CPU; transfer once per call.
        from scipy.ndimage import find_objects as _scipy_find_objects  # noqa: PLC0415

        def find_objects(arr):
            return _scipy_find_objects(to_cpu(arr))

    nobjects = len(unique_labels1)
    max_label = max(int(labels1.max()), int(labels2.max())) + 1
    shape = labels1.shape

    unique_labels1_cpu = to_cpu(unique_labels1.astype(xp.int64))
    label_to_idx_cpu = np.full(max_label, -1, dtype=np.int64)
    label_to_idx_cpu[unique_labels1_cpu] = np.arange(nobjects, dtype=np.int64)

    # find_objects returns a list of length max(labels) where entry[L-1] is
    # the bbox slices for label L (or None if L doesn't appear).
    slices_list = find_objects(labels1)

    neighbor_sets: dict[int, set[int]] = {}
    percent_touching = xp.zeros(nobjects, dtype=xp.float64)

    for L1 in unique_labels1_cpu:
        idx = int(label_to_idx_cpu[L1])
        if idx < 0:
            continue
        bb = slices_list[L1 - 1] if L1 - 1 < len(slices_list) else None
        if bb is None:
            continue

        expanded = tuple(
            slice(max(0, s.start - distance), min(shape[ax], s.stop + distance)) for ax, s in enumerate(bb)
        )
        sub_l1 = labels1[expanded]
        sub_l2 = labels2[expanded]

        mask_L1 = sub_l1 == L1
        # DT input: True at pixels NOT in L1 (foreground of DT). Returns
        # distance from each non-L1 pixel to the nearest L1 pixel.
        dist_to_L1 = ndi.distance_transform_edt(~mask_L1)
        in_range = (dist_to_L1 <= distance) & (sub_l2 > 0) & (sub_l2 != L1)
        if bool(xp.any(in_range)):
            l2_vals = sub_l2[in_range]
            unique_l2 = to_cpu(xp.unique(l2_vals.astype(xp.int64)))
            neighbor_sets[idx] = {int(v) for v in unique_l2}

        # percent_touching: L1 pixels with a different labels2 within `distance`.
        other_l2_mask = (sub_l2 > 0) & (sub_l2 != L1)
        n_total = int(xp.count_nonzero(mask_L1))
        if n_total > 0 and bool(xp.any(other_l2_mask)):
            dist_to_other_l2 = ndi.distance_transform_edt(~other_l2_mask)
            touching = mask_L1 & (dist_to_other_l2 <= distance)
            percent_touching[idx] = float(xp.count_nonzero(touching)) / n_total

    neighbor_count = np.fromiter(
        (len(neighbor_sets.get(i, ())) for i in range(nobjects)),
        dtype=np.int32,
        count=nobjects,
    )
    neighbor_labels = [
        ",".join(str(label) for label in sorted(neighbor_sets[i])) if i in neighbor_sets else ""
        for i in range(nobjects)
    ]

    _trim_memory_pool()

    return {
        "neighbor_count": neighbor_count,
        "percent_touching": percent_touching,
        "neighbor_labels": neighbor_labels,
    }


def _nearest_neighbor_chunk_size(nobjects1: int, ndim: int, dtype) -> int:
    """Choose a centroid chunk size that keeps temporary GPU buffers bounded."""
    itemsize = np.dtype(dtype).itemsize
    target_bytes = 64 * 1024 * 1024
    bytes_per_pair = max((ndim + 3) * itemsize, itemsize)
    chunk = target_bytes // max(nobjects1 * bytes_per_pair, 1)
    return max(1, min(int(chunk), 4096))


def _compute_closest_measurements_chunked(
    centroids1: "cp.ndarray",
    centroids2: "cp.ndarray",
    unique_labels1: "cp.ndarray",
    unique_labels2: "cp.ndarray",
    exclude_self: bool,
    distance_method: str,
    distance: int,
) -> tuple["cp.ndarray", "cp.ndarray", "cp.ndarray", "cp.ndarray | None"]:
    """Compute nearest-neighbor distances without materializing an n1 x n2 matrix."""
    nobjects1 = int(centroids1.shape[0])
    nobjects2 = int(centroids2.shape[0])
    dtype = centroids1.dtype
    ndim = int(centroids1.shape[1]) if centroids1.ndim == 2 else 1

    first_closest = cp.full(nobjects1, cp.inf, dtype=dtype)
    second_closest = cp.full(nobjects1, cp.inf, dtype=dtype)
    closest_idx = cp.full(nobjects1, -1, dtype=cp.int64)
    within_counts = cp.zeros(nobjects1, dtype=cp.int32) if distance_method == "within" else None

    # Self-exclusion via label matching is only meaningful when labels1 and
    # labels2 share the same object set. For distinct masks that happen to
    # reuse IDs, matching label IDs would drop real neighbors.
    if exclude_self:
        max_label_both = max(int(unique_labels1.max()), int(unique_labels2.max())) + 1
        label2_idx = cp.full(max_label_both, -1, dtype=cp.int64)
        label2_idx[unique_labels2.astype(cp.int64)] = cp.arange(nobjects2, dtype=cp.int64)
        self_col = label2_idx[unique_labels1.astype(cp.int64)]
        has_self = self_col >= 0
    else:
        self_col = cp.full(nobjects1, -1, dtype=cp.int64)
        has_self = cp.zeros(nobjects1, dtype=cp.bool_)
    row_idx = cp.arange(nobjects1, dtype=cp.int64)

    chunk_size = _nearest_neighbor_chunk_size(nobjects1, ndim, dtype)
    for start in range(0, nobjects2, chunk_size):
        stop = min(start + chunk_size, nobjects2)
        chunk = centroids2[start:stop]
        diff = centroids1[:, cp.newaxis, :] - chunk[cp.newaxis, :, :]
        dists = cp.sqrt(cp.sum(diff * diff, axis=2))
        del diff

        if cp.any(has_self):
            self_in_chunk = has_self & (self_col >= start) & (self_col < stop)
            if cp.any(self_in_chunk):
                rows = row_idx[self_in_chunk]
                cols = self_col[self_in_chunk] - start
                dists[rows, cols] = cp.inf

        if within_counts is not None:
            within_counts += cp.sum(dists <= distance, axis=1).astype(cp.int32)

        local_first_idx = cp.argmin(dists, axis=1)
        local_first = dists[row_idx, local_first_idx]
        local_first_global = local_first_idx + start

        dists_second = dists.copy()
        dists_second[row_idx, local_first_idx] = cp.inf
        local_second = dists_second[row_idx, cp.argmin(dists_second, axis=1)]
        del dists, dists_second

        better_first = local_first < first_closest
        updated_first = cp.where(better_first, local_first, first_closest)
        updated_first_idx = cp.where(better_first, local_first_global, closest_idx)

        candidate_second_a = cp.where(better_first, first_closest, second_closest)
        candidate_second_b = cp.where(better_first, local_second, local_first)
        updated_second = cp.minimum(candidate_second_a, candidate_second_b)

        first_closest = updated_first
        second_closest = updated_second
        closest_idx = updated_first_idx
        _trim_memory_pool()

    return first_closest, second_closest, closest_idx, within_counts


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
        for obj_idx, neighbor_label in zip(pair_idx[valid], pair_l2[valid], strict=False):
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

    # Pick the right neighbor-detection path. Large "expand" distances make
    # the offset-shift loop blow up (a 3D ball at distance=50 enumerates
    # ~520K offsets); dispatch those to the distance-transform path.
    if distance_method == "expand" and distance > _EXPAND_DT_THRESHOLD:
        neighbor_info = _compute_neighbors_expand_dt(labels1_gpu, labels2_gpu, distance, unique_labels1)
    else:
        if distance_method == "expand" and distance > 1:
            offsets = _get_disk_offsets(distance, ndim)
        else:
            # "adjacent" or small expand: immediate neighbors (8/26-connected)
            offsets = _get_adjacency_offsets(ndim)
        neighbor_info = _compute_neighbors_shift(labels1_gpu, labels2_gpu, offsets, unique_labels1)

    # Vectorized centroid computation using bincount
    max_label1 = int(unique_labels1.max()) + 1
    max_label2 = int(unique_labels2.max()) + 1
    centroids1 = _compute_centroids_vectorized(labels1_gpu, unique_labels1, nobjects1, max_label1)
    centroids2 = _compute_centroids_vectorized(labels2_gpu, unique_labels2, nobjects2, max_label2)

    # Only exclude label matches when labels1 and labels2 refer to the same
    # object set. Identity alone is too narrow — callers often pass an equal
    # copy. Fall back to shared-memory / array_equal for equivalent masks.
    exclude_self = labels1 is labels2 or (
        labels1.shape == labels2.shape and (np.shares_memory(labels1, labels2) or np.array_equal(labels1, labels2))
    )
    first_closest, second_closest, closest_idx, within_counts = _compute_closest_measurements_chunked(
        centroids1,
        centroids2,
        unique_labels1,
        unique_labels2,
        exclude_self,
        distance_method,
        distance,
    )

    # For "within" method, override neighbor count with centroid distance threshold
    if within_counts is not None:
        neighbor_info["neighbor_count"] = within_counts

    # Replace inf with 0 (no neighbor found)
    first_closest = cp.where(cp.isinf(first_closest), 0.0, first_closest)
    second_closest = cp.where(cp.isinf(second_closest), 0.0, second_closest)

    # Angle to closest neighbor (2D projection using last 2 spatial axes)
    angle_between = cp.zeros(nobjects1, dtype=cp.float64)
    valid_closest = closest_idx >= 0
    if cp.any(valid_closest):
        dy = centroids2[closest_idx[valid_closest], -2] - centroids1[valid_closest, -2]
        dx = centroids2[closest_idx[valid_closest], -1] - centroids1[valid_closest, -1]
        angle_between[valid_closest] = cp.arctan2(dy, dx) * 180.0 / cp.pi

    return {
        "NumberOfNeighbors": to_cpu(neighbor_info["neighbor_count"]),
        "PercentTouching": to_cpu(neighbor_info["percent_touching"]),
        "NeighborLabelIDs": neighbor_info["neighbor_labels"],
        "FirstClosestDistance": to_cpu(first_closest),
        "SecondClosestDistance": to_cpu(second_closest),
        "AngleBetweenNeighbors": to_cpu(angle_between),
    }
