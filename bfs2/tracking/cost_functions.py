"""Cost matrix computation for nucleus tracking.

This module computes assignment costs between nuclei in consecutive frames using
overlap (IoU), distance, and area similarity. The cost is minimized by the
Hungarian algorithm to find optimal assignments.

Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
Lines: 1535-1548, 1761-1886, 1899-1982
"""

import logging
from operator import attrgetter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, min_weight_full_bipartite_matching
from scipy.spatial import cKDTree

from bfs2.tracking.mitosis_detection import (
    DIVISION_DAUGHTER_BALANCE_MIN,
    DIVISION_RECOVERY_CONSERVATION_MAX,
    DIVISION_RECOVERY_CONSERVATION_MIN,
    DIVISION_RECOVERY_DAUGHTER_RATIO_MAX,
)
from bfs2.tracking.plausibility_gates import equivalent_radius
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


class SparseCost:
    """A frame pair's link costs held as its candidate pairs; every other pair costs ``fill``.

    Indexes like the dense ``(n_prev, n_curr)`` float32 matrix it replaces -- ``cost[i, j]``,
    ``cost[:, j]`` and ``cost[i, :]`` (dense vectors), ``cost[rows, cols]`` -- and gives the
    same values, so every reader of the matrix sees what it saw; only the storage is the
    candidates' (a dense matrix of a 33,000-nucleus frame pair was 4.4 GB, and building,
    copying and scanning it dominated the step). ``as_float64`` gives the same costs as float64,
    as ``np.asarray(dense, dtype=np.float64)`` did.
    """

    def __init__(self, shape, rows, cols, values, fill: float, dtype=np.float32) -> None:
        n_prev, n_curr = (int(shape[0]), int(shape[1]))
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        keys = rows * max(n_curr, 1) + cols
        order = np.argsort(keys, kind="stable")
        self.shape = (n_prev, n_curr)
        self.dtype = np.dtype(dtype)
        self.fill = self.dtype.type(fill)
        self.keys = keys[order]
        self.rows, self.cols = rows[order], cols[order]
        self.values = np.asarray(values)[order].astype(self.dtype, copy=False)
        if self.keys.size > 1 and np.any(self.keys[1:] == self.keys[:-1]):
            raise ValueError("a link cost is given twice for one pair")
        self.row_start = np.searchsorted(self.rows, np.arange(n_prev + 1, dtype=np.int64))
        by_col = np.argsort(self.cols, kind="stable")  # within a column, rows stay ascending
        self._col_rows, self._col_values = self.rows[by_col], self.values[by_col]
        self.col_start = np.searchsorted(self.cols[by_col], np.arange(n_curr + 1, dtype=np.int64))
        # key -> cost for ``cost[i, j]`` with integer i, j, built on the first such read and shared
        # with the float64 view: the swap passes read single pairs, tens of thousands a frame.
        self._by_key: dict[int, float] = {}

    @classmethod
    def from_dense(cls, dense: np.ndarray, fill: float) -> "SparseCost":
        """The entries of ``dense`` that differ from ``fill``."""
        dense = np.asarray(dense)
        rows, cols = np.nonzero(dense != dense.dtype.type(fill))
        return cls(dense.shape, rows, cols, dense[rows, cols], fill, dense.dtype)

    def as_float64(self) -> "SparseCost":
        out = SparseCost.__new__(SparseCost)
        out.__dict__.update(self.__dict__)
        out.dtype, out.fill = np.dtype(np.float64), np.float64(self.fill)
        out.values, out._col_values = self.values.astype(np.float64), self._col_values.astype(np.float64)
        return out

    @property
    def nnz(self) -> int:
        return int(self.keys.size)

    def lookup(self, rows, cols) -> np.ndarray:
        """``dense[rows, cols]`` for equal-length index arrays."""
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        keys = rows * max(self.shape[1], 1) + cols
        pos = np.searchsorted(self.keys, keys)
        pos = np.minimum(pos, max(self.keys.size - 1, 0))
        hit = self.keys[pos] == keys if self.keys.size else np.zeros(keys.shape, dtype=bool)
        out = np.full(keys.shape, self.fill, dtype=self.dtype)
        out[hit] = self.values[pos[hit]]
        return out

    def value(self, i: int, j: int):
        """``dense[i, j]`` for one pair, as a scalar of the matrix's dtype."""
        if not self._by_key and self.keys.size:
            self._by_key.update(zip(self.keys.tolist(), self.values.tolist(), strict=True))
        return self.dtype.type(self._by_key.get(i * max(self.shape[1], 1) + j, self.fill))

    def column_entries(self, j: int) -> tuple[np.ndarray, np.ndarray]:
        """The rows (ascending) and costs of column ``j``'s candidates."""
        a, b = self.col_start[j], self.col_start[j + 1]
        return self._col_rows[a:b], self._col_values[a:b]

    def row_entries(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """The columns (ascending) and costs of row ``i``'s candidates."""
        a, b = self.row_start[i], self.row_start[i + 1]
        return self.cols[a:b], self.values[a:b]

    def column(self, j: int) -> np.ndarray:
        out = np.full(self.shape[0], self.fill, dtype=self.dtype)
        rows, values = self.column_entries(j)
        out[rows] = values
        return out

    def row(self, i: int) -> np.ndarray:
        out = np.full(self.shape[1], self.fill, dtype=self.dtype)
        cols, values = self.row_entries(i)
        out[cols] = values
        return out

    def below(self, threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(rows, cols, costs)`` of every pair costing less than ``threshold``, in row-major order."""
        if self.fill < threshold:
            raise ValueError(f"every non-candidate pair costs {self.fill}, below {threshold}")
        keep = self.values < threshold
        return self.rows[keep], self.cols[keep], self.values[keep]

    def toarray(self) -> np.ndarray:
        out = np.full(self.shape, self.fill, dtype=self.dtype)
        out[self.rows, self.cols] = self.values
        return out

    def __getitem__(self, key):
        i, j = key
        if isinstance(i, (int, np.integer)) and isinstance(j, (int, np.integer)):
            return self.value(int(i), int(j))
        if isinstance(i, slice) and i == slice(None):
            return self.column(int(j))
        if isinstance(j, slice) and j == slice(None):
            return self.row(int(i))
        if np.ndim(i) == 0 and np.ndim(j) == 0:
            return self.lookup(np.array([i]), np.array([j]))[0]
        return self.lookup(i, j)


def as_float64(cost):
    """``cost`` as float64: a dense matrix copied as ``np.asarray(cost, np.float64)``, a SparseCost viewed."""
    if cost is None:
        return None
    return cost.as_float64() if isinstance(cost, SparseCost) else np.asarray(cost, dtype=np.float64)


def rows_below(cost, col: int, threshold: float) -> np.ndarray:
    """``np.nonzero(cost[:, col] < threshold)[0]``: from the column's candidates for a SparseCost."""
    if isinstance(cost, SparseCost) and cost.fill >= threshold:
        rows, values = cost.column_entries(col)
        return rows[values < threshold]
    return np.nonzero(cost[:, col] < threshold)[0]


def pairs_below_in_columns(cost, cols: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """``np.nonzero(cost[:, cols] < threshold)``: ``(row, k)`` with ``cols[k]`` the column, row-major.

    ``cols`` holds distinct columns. For a SparseCost only the columns' candidates are read.
    """
    cols = np.asarray(cols, dtype=np.intp)
    if not (isinstance(cost, SparseCost) and cost.fill >= threshold):
        return np.nonzero(cost[:, cols] < threshold)
    k_of_col = np.full(cost.shape[1], -1, dtype=np.intp)
    k_of_col[cols] = np.arange(cols.size, dtype=np.intp)
    keep = (k_of_col[cost.cols] >= 0) & (cost.values < threshold)
    rows, ks = cost.rows[keep].astype(np.intp), k_of_col[cost.cols[keep]]
    order = np.lexsort((ks, rows))
    return rows[order], ks[order]


def column_argmin(cost, col: int) -> int:
    """``np.argmin(cost[:, col])``: from the column's candidates for a SparseCost."""
    if not isinstance(cost, SparseCost):
        return int(np.argmin(cost[:, col]))
    rows, values = cost.column_entries(col)
    if not rows.size:
        return 0 if cost.shape[0] else int(np.argmin(values))  # argmin of an empty column raises
    best = int(rows[np.argmin(values)])  # rows ascending: the first row at the least candidate cost
    if rows.size == cost.shape[0]:
        return best
    gaps = np.flatnonzero(rows != np.arange(rows.size))
    first_fill = int(gaps[0]) if gaps.size else int(rows.size)  # the first row costing the fill
    least = values.min()
    if np.isnan(least) or least < cost.fill:
        return best
    return first_fill if least > cost.fill else min(best, first_fill)


def rows_below_by_cost(cost, col: int, threshold: float) -> np.ndarray:
    """The rows of ``cost[:, col]`` below ``threshold``, cheapest first, ties in row order.

    ``order = np.argsort(cost[:, col], kind="stable"); order[cost[order, col] < threshold]``,
    from the column's candidates for a SparseCost.
    """
    if isinstance(cost, SparseCost) and cost.fill >= threshold:
        rows, values = cost.column_entries(col)
        order = np.argsort(values, kind="stable")
        return rows[order][values[order] < threshold]
    column = cost[:, col]
    order = np.argsort(column, kind="stable")
    return order[column[order] < threshold]


def build_overlap_costs(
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
    prev_offsets: np.ndarray | None = None,
) -> SparseCost:
    """Build the frame pair's link costs using IoU + distance + size + motion prediction.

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
    prev_offsets : np.ndarray | None, optional
        (n_prev, 3) displacement, in voxels, added to each previous centroid before any
        distance is measured: where the local flow carried it (see
        ``NucleusTracker._local_flow``). None measures from the centroids themselves.

    Returns
    -------
    np.ndarray
        Cost matrix of shape (n_prev, n_curr).
    """
    n_prev = len(prev_nuclei)
    n_curr = len(curr_nuclei)
    ov_rows = ov_cols = np.zeros(0, dtype=np.int64)
    ov_vals = np.zeros(0, dtype=np.float32)

    # Pre-compute centroids (used by both overlap and distance-fallback paths)
    cent_prev = np.asarray([n.centroid for n in prev_nuclei], dtype=np.float32)
    if prev_offsets is not None and n_prev:
        cent_prev = cent_prev + np.asarray(prev_offsets, dtype=np.float32)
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

                ov_rows, ov_cols, ov_vals = (
                    p_indices.astype(np.int64),
                    c_indices.astype(np.int64),
                    costs.astype(np.float32),
                )

    # --- Distance-based fallback for zero-overlap pairs ---
    # Pairs still at dummy_cost had no voxel overlap (e.g. 1-voxel z-shift). Only pairs within
    # search_radius can take a fallback cost, so only those are measured (a KD-tree superset,
    # then the same float32 distance the dense matrix took, in the same z+y+x order).
    fb_rows = fb_cols = np.zeros(0, dtype=np.int64)
    fb_vals = np.zeros(0, dtype=np.float32)
    if n_prev > 0 and n_curr > 0:
        cent_prev_s = cent_prev.copy()
        cent_prev_s[:, 0] *= z_scale
        cent_curr_s = cent_curr.copy()
        cent_curr_s[:, 0] *= z_scale
        fi, fj = candidate_pairs(cent_prev_s, cent_curr_s, search_radius)
        dz = cent_prev_s[fi, 0] - cent_curr_s[fj, 0]
        dy = cent_prev_s[fi, 1] - cent_curr_s[fj, 1]
        dx = cent_prev_s[fi, 2] - cent_curr_s[fj, 2]
        dist = np.sqrt(dz**2 + dy**2 + dx**2)
        current = _entries_at(ov_rows, ov_cols, ov_vals, fi, fj, n_curr, dummy_cost)
        fallback = (current >= dummy_cost - 1e-6) & (dist < search_radius)
        if np.any(fallback):
            fi, fj = fi[fallback], fj[fallback]
            d_norm = dist[fallback] / max(search_radius, 1e-6)
            fb_costs = d_norm + dist_weight  # unified: same formula with IoU=0

            if size_weight > 0:
                a_p = np.array([prev_nuclei[i].area for i in fi], dtype=np.float32)
                a_c = np.array([curr_nuclei[j].area for j in fj], dtype=np.float32)
                fb_costs = fb_costs + size_weight * np.abs(a_p - a_c) / np.maximum(a_p, a_c)

            fb_rows, fb_cols, fb_vals = fi, fj, fb_costs.astype(np.float32)

    return _merge_costs((n_prev, n_curr), ov_rows, ov_cols, ov_vals, fb_rows, fb_cols, fb_vals, dummy_cost)


def build_overlap_cost_matrix(*args, **kwargs) -> np.ndarray:
    """``build_overlap_costs`` as the dense ``(n_prev, n_curr)`` float32 matrix."""
    return build_overlap_costs(*args, **kwargs).toarray()


def candidate_pairs(cent_prev_s: np.ndarray, cent_curr_s: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """``(i, j)``, ascending, of every pair of the two point sets that may lie closer than ``radius``.

    A superset (a KD-tree query widened by 1e-5 relative + 1e-3): the caller measures each pair's
    distance exactly as the dense matrix did and keeps those below ``radius``.
    """
    empty = np.zeros(0, dtype=np.int64)
    if not len(cent_prev_s) or not len(cent_curr_s) or not radius > 0:
        return empty, empty
    reach = float(radius) * (1 + 1e-5) + 1e-3
    pairs = cKDTree(np.asarray(cent_prev_s, np.float64)).sparse_distance_matrix(
        cKDTree(np.asarray(cent_curr_s, np.float64)), reach, output_type="ndarray"
    )
    i, j = pairs["i"].astype(np.int64), pairs["j"].astype(np.int64)
    order = np.lexsort((j, i))
    return i[order], j[order]


def _entries_at(rows, cols, values, qi, qj, n_curr: int, fill: float) -> np.ndarray:
    """The cost of each queried pair among the given entries (``fill`` where absent), float32."""
    out = np.full(len(qi), fill, dtype=np.float32)
    if not len(rows) or not len(qi):
        return out
    keys = np.asarray(rows, np.int64) * max(n_curr, 1) + np.asarray(cols, np.int64)
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    q = np.asarray(qi, np.int64) * max(n_curr, 1) + np.asarray(qj, np.int64)
    pos = np.minimum(np.searchsorted(keys, q), keys.size - 1)
    hit = keys[pos] == q
    out[hit] = np.asarray(values, dtype=np.float32)[order][pos[hit]]
    return out


def _merge_costs(shape, ov_rows, ov_cols, ov_vals, fb_rows, fb_cols, fb_vals, fill: float) -> SparseCost:
    """The overlap costs, each fallback cost written over (or beside) them: the dense matrix's two writes."""
    n_curr = max(int(shape[1]), 1)
    ov_keys = np.asarray(ov_rows, np.int64) * n_curr + np.asarray(ov_cols, np.int64)
    fb_keys = np.asarray(fb_rows, np.int64) * n_curr + np.asarray(fb_cols, np.int64)
    keep = ~np.isin(ov_keys, fb_keys)
    rows = np.concatenate([np.asarray(ov_rows, np.int64)[keep], np.asarray(fb_rows, np.int64)])
    cols = np.concatenate([np.asarray(ov_cols, np.int64)[keep], np.asarray(fb_cols, np.int64)])
    values = np.concatenate([np.asarray(ov_vals, np.float32)[keep], np.asarray(fb_vals, np.float32)])
    return SparseCost(shape, rows, cols, values, fill)


# Appearance term, measured on the CTC training sets (A549, CHO, MDA231, SIM+, CE; silver-truth
# detections, GT links): the change in (mean, std) intensity between two frames, in units of the
# frames' robust spread of those statistics across objects, is below 1 for 95% of true links on
# CE/MDA231 and separates a true link from a competitor 87-91% of the time -- but only ~60-66% of
# the time among near-ties in the geometric cost, which are the only decisions it can change.
# Capping it at one spread and weighting it 0.03 made the most pairwise decisions right on
# balance (100 fixed, 55 broken over 5.6M competitor pairs); larger weights broke more than they
# fixed. At 0.03 it can only move a decision whose geometric margin is under 0.03.
APPEARANCE_CAP = 1.0
APPEARANCE_MIN_NUCLEI = 3  # a robust spread of fewer objects means nothing


def _robust_spread(values: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def appearance_cost_matrix(prev_nuclei: list, curr_nuclei: list, weight: float) -> np.ndarray | None:
    """Per-pair appearance cost ``weight * min(d, APPEARANCE_CAP)``, or None when it cannot apply.

    ``d = hypot(|dmean| / s_mean, |dstd| / s_std)`` where ``s_*`` is the robust spread (1.4826 x
    MAD) of that statistic across the objects of each frame, averaged over the two frames. It is
    scale-free, so it needs no per-acquisition tuning. None -- no appearance term at all -- when
    the weight is 0, any nucleus lacks intensity statistics (no image was supplied), either frame
    has fewer than APPEARANCE_MIN_NUCLEI nuclei, or a spread is 0.
    """
    pairs = appearance_cost_pairs(prev_nuclei, curr_nuclei, weight)
    if pairs is None:
        return None
    rows, cols = np.indices((len(prev_nuclei), len(curr_nuclei))).reshape(2, -1)
    return pairs(rows, cols).reshape(len(prev_nuclei), len(curr_nuclei))


def appearance_cost_pairs(prev_nuclei: list, curr_nuclei: list, weight: float):
    """``(rows, cols) -> appearance_cost_matrix(...)[rows, cols]``, computed for those pairs alone, or None likewise."""
    if weight <= 0 or len(prev_nuclei) < APPEARANCE_MIN_NUCLEI or len(curr_nuclei) < APPEARANCE_MIN_NUCLEI:
        return None
    nuclei = [*prev_nuclei, *curr_nuclei]
    if any(n.intensity_mean is None or n.intensity_std is None for n in nuclei):
        return None
    mean_p = np.array([n.intensity_mean for n in prev_nuclei], dtype=np.float64)
    mean_c = np.array([n.intensity_mean for n in curr_nuclei], dtype=np.float64)
    std_p = np.array([n.intensity_std for n in prev_nuclei], dtype=np.float64)
    std_c = np.array([n.intensity_std for n in curr_nuclei], dtype=np.float64)
    spread_mean = 0.5 * (_robust_spread(mean_p) + _robust_spread(mean_c))
    spread_std = 0.5 * (_robust_spread(std_p) + _robust_spread(std_c))
    if not (spread_mean > 0 and spread_std > 0):
        return None

    def pairs(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        d = np.hypot((mean_p[rows] - mean_c[cols]) / spread_mean, (std_p[rows] - std_c[cols]) / spread_std)
        return (weight * np.minimum(d, APPEARANCE_CAP)).astype(np.float32)

    return pairs


def add_appearance_cost(cost_mat, appearance, dummy_cost: float):
    """Add the appearance term to every candidate pair; no-link entries stay at ``dummy_cost``.

    ``cost_mat`` is the dense matrix with ``appearance`` its dense term, or a ``SparseCost`` with
    ``appearance`` from ``appearance_cost_pairs`` (or the dense term).
    """
    if appearance is None:
        return cost_mat
    if isinstance(cost_mat, SparseCost):
        candidate = cost_mat.values < dummy_cost - 1e-6
        values = cost_mat.values.copy()
        rows, cols = cost_mat.rows[candidate], cost_mat.cols[candidate]
        values[candidate] += appearance(rows, cols) if callable(appearance) else appearance[rows, cols]
        return SparseCost(cost_mat.shape, cost_mat.rows, cost_mat.cols, values, cost_mat.fill)
    candidate = cost_mat < dummy_cost - 1e-6
    cost_mat[candidate] += appearance[candidate]
    return cost_mat


#: A nucleus gap closing has already attached to a track that ended before the previous
#: frame is refused as a second daughter when it has at least this fraction of that track's
#: last size: a daughter is half her mother, a cell that went undetected for a frame keeps
#: its size, and 1/sqrt(2) is the geometric midpoint of the two. Over every CTC development
#: sequence (2,490 predicted divisions on the silver-truth detections, labelled against GT)
#: the overlap-mitosis step took such a gap-closed nucleus 20 times, always across one missed
#: frame: 13 were false divisions (a neighbour missed for a frame, or two cells merged for a
#: frame that separated again) and 7 were true. This fraction refuses 9 of the 13 and 1 of
#: the 7; in the other 6 true ones the gap-closed track was the mother's own earlier
#: identity, 1.7-4.5x the daughter's size. PhC-C2DL-PSC 01: false divisions 98 -> 90 with
#: no true one lost (CTC scorer, tolerance 0).
REAPPEARED_NUCLEUS_MIN_SIZE_FRACTION = 2**-0.5


def _reappeared_nucleus(nucleus, tracks_dict: dict) -> bool:
    """True when gap closing holds ``nucleus`` as a track's continuation and it kept that track's size.

    Gap closing attaches a nucleus to a track that ended one or more frames earlier. If the
    nucleus is at least REAPPEARED_NUCLEUS_MIN_SIZE_FRACTION of that track's last detection,
    it is that cell back after a missed frame, not a daughter born beside a mother.
    """
    track = tracks_dict.get(nucleus.track_id) if nucleus.track_id is not None else None
    if not track or not any(m is nucleus for m in track):
        return False
    earlier = [m for m in track if m.timepoint < nucleus.timepoint]
    if not earlier:
        return False
    tail = max(earlier, key=attrgetter("timepoint"))
    return float(nucleus.area) >= REAPPEARED_NUCLEUS_MIN_SIZE_FRACTION * float(tail.area)


# Appearance history. Two neighbours that trade places and sizes from one frame to the next
# (touching nuclei whose shared boundary moves) make the crossed pairing the geometrically
# cheaper one, and one frame's appearance -- capped at APPEARANCE_CAP spreads -- cannot outweigh
# that. Each track's last few frames can: on CTC Fluo-N2DL-HeLa 01 T42-T53 two such nuclei kept
# their own intensity (std 90-250 against 420-590 grey levels) through every size and position
# flip. Measured over every development sequence's GT (1.13M pairs of true continuations whose
# crossed links are both candidates, 222 of them geometrically crossed; the tracker crossed 207
# of those and no pair the geometry had right): S, the difference of the two new nuclei projected on the discriminant
# between the two tracks' last APPEARANCE_HISTORY_FRAMES (mean above background, std), in units
# of the histories' own frame-to-frame scatter (at least APPEARANCE_HISTORY_NOISE_FLOOR of the
# frames' spread across nuclei), re-decides a pairing when |S| >= APPEARANCE_HISTORY_MIN_SCORE and
# ``cost margin < APPEARANCE_HISTORY_COST_PER_UNIT * |S|``: 22 decisions fixed, 5 broken, and no
# sequence with more than one net break. The bounds were picked for the largest pooled net
# gain among rules where no sequence loses more than one decision: without the minimum the same
# cost per unit fixes 43 and breaks 20 (the extra breaks are near-ties decided by noise, 2 on
# BF-C2DL-HSC 02 alone); at 0.01 per unit 51/24 with 6 net breaks on BF-C2DL-MuSC 02; 0.0167
# fixes 60 and breaks 69. Motion is the weaker evidence on the same pairs: the prediction error
# from each track's velocity over its last 2 frames fixed 43 and broke 30 at best (1 frame: never
# better than +1 net), and added to the appearance history it changed the pooled net by at most
# 5 decisions, so it is not used.
APPEARANCE_HISTORY_FRAMES = 3
APPEARANCE_HISTORY_NOISE_FLOOR = 0.1
APPEARANCE_HISTORY_MIN_SCORE = 8.0
APPEARANCE_HISTORY_COST_PER_UNIT = 1.0 / 120.0


def _appearance_features(n) -> np.ndarray | None:
    if n.intensity_mean is None or n.intensity_std is None:
        return None
    background = n.intensity_background if n.intensity_background is not None else 0.0
    return np.array([n.intensity_mean - background, n.intensity_std], dtype=np.float64)


def _appearance_history(prev_n, tracks_dict: dict) -> np.ndarray | None:
    """(APPEARANCE_HISTORY_FRAMES, 2) features of ``prev_n``'s track up to and including ``prev_n``, or None."""
    track = tracks_dict.get(prev_n.track_id) if prev_n.track_id is not None else None
    if not track:
        return None
    members = sorted([m for m in track if m.timepoint <= prev_n.timepoint], key=attrgetter("timepoint"))
    members = members[-APPEARANCE_HISTORY_FRAMES:]
    if len(members) < APPEARANCE_HISTORY_FRAMES or members[-1] is not prev_n:
        return None
    feats = [_appearance_features(m) for m in members]
    if any(f is None for f in feats):
        return None
    return np.array(feats)


def appearance_history_score(hist_a: np.ndarray, hist_b: np.ndarray, feat_1, feat_2, spread) -> float:
    """How strongly (``feat_1``, ``feat_2``) look like (track a, track b) rather than (b, a), in noise units.

    Positive: the order given; negative: crossed. The noise scale of each feature is the robust
    scatter of both histories about their medians, at least APPEARANCE_HISTORY_NOISE_FLOOR x
    ``spread`` (that feature's spread across the frames' nuclei). 0 when the histories coincide.
    """
    med_a, med_b = np.median(hist_a, axis=0), np.median(hist_b, axis=0)
    scatter = 1.4826 * np.median(np.concatenate([np.abs(hist_a - med_a), np.abs(hist_b - med_b)]), axis=0)
    sigma = np.maximum(scatter, APPEARANCE_HISTORY_NOISE_FLOOR * np.asarray(spread, dtype=np.float64))
    if not np.all(sigma > 0):
        return 0.0
    u = (med_a - med_b) / sigma
    norm = float(np.linalg.norm(u))
    if norm == 0.0:
        return 0.0
    return float(np.dot(u, (np.asarray(feat_1) - np.asarray(feat_2)) / sigma) / norm)


def _continuations(prev_nuclei: list, curr_nuclei: list, tracks_dict: dict) -> dict[int, int]:
    """prev row -> curr column of every continuation: a track whose last two members are that pair."""
    curr_index = {id(n): c for c, n in enumerate(curr_nuclei)}
    row_to_curr: dict[int, int] = {}
    for r, prev_n in enumerate(prev_nuclei):
        track = tracks_dict.get(prev_n.track_id) if prev_n.track_id is not None else None
        if track and len(track) >= 2 and track[-2] is prev_n and id(track[-1]) in curr_index:
            row_to_curr[r] = curr_index[id(track[-1])]
    return row_to_curr


def _exchange_successors(pa, pb, a2, b2, tracks_dict: dict) -> None:
    """Continuations pa->a2, pb->b2 become pa->b2, pb->a2."""
    ta, tb = tracks_dict[pa.track_id], tracks_dict[pb.track_id]
    ta[-1], tb[-1] = b2, a2
    for parent, child in ((pa, b2), (pb, a2)):
        child.track_id = parent.track_id
        child.track_length = parent.track_length + 1
        child.parent_object_number = parent.label_id
        child.parent_image_number = parent.timepoint


# Voxel support. Two touching nuclei whose shared boundary the segmentation moves between frames can
# trade most of their voxels: each one's detection then lies inside the other's in the next frame,
# and the pairing by centroid distance and size links one of them to a detection it shares next to
# no voxel with, while the other pairing is the one the voxels support. Measured on the tracker's
# decisions against GT over every 2D development sequence and the 3D ones harvested (A549, H157,
# MDA231, CHO, SIM+, CE 01, DRO; pairs of continuations whose crossed links are both candidates):
# exchanging a pairing whose weaker link shares at most VOXEL_SUPPORT_MAX_STRAIGHT of the smaller
# detection while both crossed links share at least VOXEL_SUPPORT_MIN_CROSSED of theirs fixed 18
# decisions and broke none (PhC-C2DH-U373 02, PhC-C2DL-PSC 01/02, BF-C2DL-MuSC 01). The crossed
# floor is what separates the two: at 0.6 it broke Fluo-N3DH-CE 01 and Fluo-N2DL-HeLa 01 decisions
# (a pair moving by its own separation also covers the other's old place, but only partly), while
# any straight cap from 0.05 to 0.3 broke none.
VOXEL_SUPPORT_MIN_CROSSED = 0.7
VOXEL_SUPPORT_MAX_STRAIGHT = 0.2


def swap_by_voxel_support(
    cost_matrix: np.ndarray,
    prev_nuclei: list,
    curr_nuclei: list,
    plausibility_check_fn,
    tracks_dict: dict,
    overlaps: dict[tuple[int, int], int],
    cost_threshold: float = 1.0,
) -> int:
    """Exchange the successors of two continuing tracks that the voxels contradict (see VOXEL_SUPPORT_MIN_CROSSED).

    ``overlaps`` maps (previous label, current label) to the voxels the two detections share; a
    link's support is that count over the smaller detection's size. Only pairings whose crossed
    links are both candidates below ``cost_threshold`` and plausible are exchanged, strongest
    support gain first, each link at most once. Returns the number of exchanges.
    """
    if cost_matrix is None or not overlaps or len(prev_nuclei) < 2 or len(curr_nuclei) < 2:
        return 0
    row_to_curr = _continuations(prev_nuclei, curr_nuclei, tracks_dict)
    if len(row_to_curr) < 2:
        return 0

    def support(r: int, c: int) -> float:
        p, q = prev_nuclei[r], curr_nuclei[c]
        return overlaps.get((p.label_id, q.label_id), 0) / max(min(float(p.area), float(q.area)), 1.0)

    cost = as_float64(cost_matrix)
    candidates = []
    for i, ci in row_to_curr.items():
        for j in rows_below(cost, ci, cost_threshold):
            j = int(j)
            cj = row_to_curr.get(j)
            if j <= i or cj is None or cost[i, cj] >= cost_threshold:
                continue
            straight = (support(i, ci), support(j, cj))
            crossed = (support(i, cj), support(j, ci))
            if min(straight) <= VOXEL_SUPPORT_MAX_STRAIGHT and min(crossed) >= VOXEL_SUPPORT_MIN_CROSSED:
                candidates.append((sum(straight) - sum(crossed), i, j))
    swapped = 0
    used: set[int] = set()
    for _gain, i, j in sorted(candidates):
        if i in used or j in used:
            continue
        ci, cj = row_to_curr[i], row_to_curr[j]
        pa, pb, a2, b2 = prev_nuclei[i], prev_nuclei[j], curr_nuclei[ci], curr_nuclei[cj]
        if not (plausibility_check_fn(pa, b2) and plausibility_check_fn(pb, a2)):
            continue
        _exchange_successors(pa, pb, a2, b2, tracks_dict)
        row_to_curr[i], row_to_curr[j] = cj, ci
        used.update((i, j))
        swapped += 1
        logger.debug("voxel-support swap T%s: tracks %s/%s exchange successors", a2.timepoint, pa.track_id, pb.track_id)
    return swapped


# Relative motion. Two neighbours that move together -- a tight pair jittering in tandem, a
# cluster carried by a local flow too sparse to measure -- often move by about their own
# separation, so one lands on the other's old place: the pairing that keeps each nucleus's own
# successor then costs less than the one where the pair's separation vector s turns round,
# because the link cost grows with each link's length, not with how the pair moved. Under any
# random-walk motion model (squared-distance likelihood) the pairing is instead decided by
# sum d^2, and sum_straight d^2 - sum_crossed d^2 = -2 s1.s2 (s1, s2 the separation before and
# after under the straight pairing): common motion cancels, and the straight pairing is the less
# likely one exactly when it reverses the pair. RELATIVE_MOTION_REVERSAL is that reversal,
# -s1.s2 / max(|s1|, |s2|)^2 (1 = a clean exchange of places). Measured on every 2D development
# sequence's GT (668k pairs of tracker continuations whose crossed links are both candidates,
# 78 of them crossed): re-deciding a cost-optimal pairing when the reversal is at least
# RELATIVE_MOTION_MIN_REVERSAL and its cost margin under RELATIVE_MOTION_MAX_MARGIN fixed 23
# decisions and broke 4, no sequence losing more than one net (BF-C2DL-MuSC 01: 16 fixed, 0 broken).
# A lower reversal floor admitted the near-orthogonal rotations of true neighbours (at 0: 36 more
# re-decisions, net worse); a wider margin re-decided pairings the geometry had right.
RELATIVE_MOTION_MIN_REVERSAL = 0.2
RELATIVE_MOTION_MAX_MARGIN = 0.1


def swap_by_relative_motion(
    cost_matrix: np.ndarray,
    prev_nuclei: list,
    curr_nuclei: list,
    plausibility_check_fn,
    tracks_dict: dict,
    prev_offsets: np.ndarray | None,
    z_scale: float,
    cost_threshold: float = 1.0,
) -> int:
    """Exchange the successors of two continuing tracks whose pairing reverses the pair (see RELATIVE_MOTION_REVERSAL).

    Only cost-optimal continuations are re-decided (``0 <= margin < RELATIVE_MOTION_MAX_MARGIN``,
    where ``margin`` is what the crossed pairing costs more) whose crossed links are both
    candidates below ``cost_threshold`` and plausible. Positions are the previous centroids
    carried by ``prev_offsets`` (the local flow) and the current centroids, z scaled by
    ``z_scale``. Strongest reversal first; each link is exchanged at most once. Returns the count.

    Runs after ``swap_by_appearance_history``, as it was measured: a pairing the appearance
    history exchanged is no longer cost-optimal (negative margin), so it is left alone.
    """
    if cost_matrix is None or len(prev_nuclei) < 2 or len(curr_nuclei) < 2:
        return 0
    row_to_curr = _continuations(prev_nuclei, curr_nuclei, tracks_dict)
    if len(row_to_curr) < 2:
        return 0
    scale = np.array([z_scale, 1.0, 1.0])
    prev = np.array([n.centroid for n in prev_nuclei], dtype=np.float64)
    if prev_offsets is not None:
        prev = prev + np.asarray(prev_offsets, dtype=np.float64)
    prev *= scale
    curr = np.array([n.centroid for n in curr_nuclei], dtype=np.float64) * scale
    cost = as_float64(cost_matrix)
    candidates = []
    for i, ci in row_to_curr.items():
        for j in rows_below(cost, ci, cost_threshold):
            j = int(j)
            cj = row_to_curr.get(j)
            if j <= i or cj is None or cost[i, cj] >= cost_threshold:
                continue
            margin = cost[i, cj] + cost[j, ci] - cost[i, ci] - cost[j, cj]
            if not 0.0 <= margin < RELATIVE_MOTION_MAX_MARGIN:
                continue
            s1, s2 = prev[i] - prev[j], curr[ci] - curr[cj]
            scale2 = max(float(np.dot(s1, s1)), float(np.dot(s2, s2)))
            reversal = -float(np.dot(s1, s2)) / scale2 if scale2 > 0 else 0.0
            if reversal >= RELATIVE_MOTION_MIN_REVERSAL:
                candidates.append((-reversal, i, j))
    swapped = 0
    used: set[int] = set()
    for _neg, i, j in sorted(candidates):
        if i in used or j in used:
            continue
        ci, cj = row_to_curr[i], row_to_curr[j]
        pa, pb, a2, b2 = prev_nuclei[i], prev_nuclei[j], curr_nuclei[ci], curr_nuclei[cj]
        if not (plausibility_check_fn(pa, b2) and plausibility_check_fn(pb, a2)):
            continue
        _exchange_successors(pa, pb, a2, b2, tracks_dict)
        row_to_curr[i], row_to_curr[j] = cj, ci
        used.update((i, j))
        swapped += 1
        logger.debug(
            "relative-motion swap T%s: tracks %s/%s exchange successors", a2.timepoint, pa.track_id, pb.track_id
        )
    return swapped


def _appearance_history_pairs(cost, row_to_curr, hist, feats_curr, spread, cost_threshold):
    """``(i, j, margin, s_bound)`` for every continuation pair ``swap_by_appearance_history`` weighs.

    The pairs are the loop it replaced: continuations ``i < j`` (rows of ``cost``) whose crossed
    links are both below ``cost_threshold`` and whose tracks both have a history, with the same
    ``margin`` (the same four float64 costs added in the same order). ``s_bound`` is a lower
    bound on the pair's ``appearance_history_score``, taken with array arithmetic for every pair
    at once and lowered by a relative 1e-6: the score itself goes through ``np.dot`` (BLAS), so
    only a pair the bound cannot rule out is scored exactly. Scoring each of the ~19,000 pairs
    of a 7,000-nucleus frame, with three ``np.median`` calls apiece, took 2.4 s a frame.
    """
    rows_c = np.fromiter(row_to_curr.keys(), dtype=np.intp, count=len(row_to_curr))
    cols_c = np.fromiter(row_to_curr.values(), dtype=np.intp, count=len(row_to_curr))
    curr_of_row = np.full(cost.shape[0], -1, dtype=np.intp)
    curr_of_row[rows_c] = cols_c
    j_all, k_all = pairs_below_in_columns(cost, cols_c, cost_threshold)
    i_all = rows_c[k_all]
    cj_all = curr_of_row[j_all]
    keep = (j_all > i_all) & (cj_all >= 0)
    i_all, j_all, ci_all, cj_all = i_all[keep], j_all[keep], cols_c[k_all[keep]], cj_all[keep]
    keep = cost[i_all, cj_all] < cost_threshold
    i_all, j_all, ci_all, cj_all = i_all[keep], j_all[keep], ci_all[keep], cj_all[keep]
    has_history = np.array(
        [hist(int(i)) is not None and hist(int(j)) is not None for i, j in zip(i_all, j_all, strict=True)], bool
    )
    i_all, j_all, ci_all, cj_all = i_all[has_history], j_all[has_history], ci_all[has_history], cj_all[has_history]
    if not i_all.size:
        return []
    margin = cost[i_all, cj_all] + cost[j_all, ci_all] - cost[i_all, ci_all] - cost[j_all, cj_all]
    ha = np.stack([hist(int(i)) for i in i_all])
    hb = np.stack([hist(int(j)) for j in j_all])
    med_a, med_b = np.median(ha, axis=1), np.median(hb, axis=1)
    deviations = np.concatenate([np.abs(ha - med_a[:, None]), np.abs(hb - med_b[:, None])], axis=1)
    scatter = 1.4826 * np.median(deviations, axis=1)
    sigma = np.maximum(scatter, APPEARANCE_HISTORY_NOISE_FLOOR * np.asarray(spread, dtype=np.float64))
    feats = np.asarray(feats_curr, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (med_a - med_b) / sigma
        norm = np.sqrt(np.sum(u * u, axis=1))
        score = np.sum(u * (feats[ci_all] - feats[cj_all]) / sigma, axis=1) / norm
    score = np.where(np.all(sigma > 0, axis=1) & (norm > 0), score, 0.0)
    bound = score - 1e-6 * (1.0 + np.abs(score))
    return list(zip(i_all.tolist(), j_all.tolist(), margin.tolist(), bound.tolist(), strict=True))


def swap_by_appearance_history(
    cost_matrix: np.ndarray,
    prev_nuclei: list,
    curr_nuclei: list,
    plausibility_check_fn,
    tracks_dict: dict,
    cost_threshold: float = 1.0,
) -> int:
    """Exchange the successors of two continuing tracks when their appearance histories outweigh the cost margin.

    Runs once the frame pair is fully linked, divisions included, and considers only
    continuations -- a track whose last two members are a previous and a current nucleus --
    because that is what it was measured on: a mother's appearance changes at division, and
    re-deciding a daughter against it swapped a neighbour into the lineage (CTC Fluo-N2DL-HeLa
    02, T44). For continuations a->a2 and b->b2 whose crossed links a->b2, b->a2 are both
    acceptable (below ``cost_threshold`` and plausible), the pairing is re-decided when the
    crossed one costs ``margin`` more, S -- ``appearance_history_score`` of (a2, b2) against the
    two tracks' histories -- is at most ``-APPEARANCE_HISTORY_MIN_SCORE`` and
    ``margin + APPEARANCE_HISTORY_COST_PER_UNIT * S < 0``.
    Strongest first; each link is exchanged at most once. Returns the number of exchanges.
    """
    if cost_matrix is None or len(prev_nuclei) < 3 or len(curr_nuclei) < 3:
        return 0
    row_to_curr = _continuations(prev_nuclei, curr_nuclei, tracks_dict)
    if len(row_to_curr) < 2:
        return 0
    feats_prev = [_appearance_features(n) for n in prev_nuclei]
    feats_curr = [_appearance_features(n) for n in curr_nuclei]
    if any(f is None for f in feats_prev + feats_curr):
        return 0
    spread = 0.5 * (
        np.array([_robust_spread(np.array([f[k] for f in feats_prev])) for k in range(2)])
        + np.array([_robust_spread(np.array([f[k] for f in feats_curr])) for k in range(2)])
    )
    cost = as_float64(cost_matrix)
    history: dict[int, np.ndarray | None] = {}

    def hist(r: int) -> np.ndarray | None:
        if r not in history:
            history[r] = _appearance_history(prev_nuclei[r], tracks_dict)
        return history[r]

    candidates = []
    for i, j, margin, s_bound in _appearance_history_pairs(cost, row_to_curr, hist, feats_curr, spread, cost_threshold):
        ci, cj = row_to_curr[i], row_to_curr[j]
        # Only the pairs whose screened score can pass are scored exactly; see _appearance_history_pairs.
        if margin + APPEARANCE_HISTORY_COST_PER_UNIT * s_bound >= 0 or s_bound > -APPEARANCE_HISTORY_MIN_SCORE:
            continue
        s = appearance_history_score(hist(i), hist(j), feats_curr[ci], feats_curr[cj], spread)
        gain = margin + APPEARANCE_HISTORY_COST_PER_UNIT * s
        if gain < 0 and s <= -APPEARANCE_HISTORY_MIN_SCORE:
            candidates.append((gain, i, j))
    swapped = 0
    used: set[int] = set()
    for _gain, i, j in sorted(candidates):
        if i in used or j in used:
            continue
        ci, cj = row_to_curr[i], row_to_curr[j]
        pa, pb, a2, b2 = prev_nuclei[i], prev_nuclei[j], curr_nuclei[ci], curr_nuclei[cj]
        if not (plausibility_check_fn(pa, b2) and plausibility_check_fn(pb, a2)):
            continue
        _exchange_successors(pa, pb, a2, b2, tracks_dict)
        row_to_curr[i], row_to_curr[j] = cj, ci
        used.update((i, j))
        swapped += 1
        logger.debug(
            "appearance-history swap T%s: tracks %s/%s exchange successors (cost margin %.3f)",
            a2.timepoint,
            pa.track_id,
            pb.track_id,
            float(cost[i, cj] + cost[j, ci] - cost[i, ci] - cost[j, cj]),
        )
    return swapped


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
    reach = 2.0 * equivalent_radius(float(tail.area), tail.planar)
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
    head = min(new, key=attrgetter("timepoint"))
    tail = max(old, key=attrgetter("timepoint"))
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


# Larger connected components of the linkable pairs are solved sparsely: the dense augmented
# matrix is (n_prev + n_curr)^2 float64 and ``linear_sum_assignment`` roughly cubic in its side.
DENSE_COMPONENT_MAX_NUCLEI = 4096


def assign_with_no_link_option(
    cost_matrix: np.ndarray, cost_threshold: float, points: tuple[np.ndarray, np.ndarray] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-cost links where leaving a nucleus unlinked is itself an option.

    ``linear_sum_assignment`` on the bare ``(n_prev, n_curr)`` matrix must match
    ``min(n_prev, n_curr)`` pairs, so a nucleus that leaves the field is forced onto
    SOMETHING. Links costing ``>= cost_threshold`` are discarded afterwards, but by then
    the forced pair has already bent the rest of the solution: on CTC Fluo-N3DH-CHO 01
    (t3 -> t4) a nucleus that ended was forced onto a 24.6 um neighbour, which beat
    keeping that neighbour's own 0.5 um link, and two tracks swapped.

    This solves the standard augmented problem (Jaqaman et al. 2008) instead: every
    previous nucleus may end and every current nucleus may start a track, each at
    ``cost_threshold / 2``. A link then wins over "end one track, start another" exactly
    when its cost is below ``cost_threshold`` -- the same acceptance rule the callers
    already apply, now applied inside the optimisation rather than after it.

    Returns the real ``(row, col)`` pairs of the optimum, like ``linear_sum_assignment``.
    See ``assign_pairs_with_no_link_option`` for how it is solved.
    """
    cost = as_float64(cost_matrix)
    n_prev, n_curr = cost.shape
    if isinstance(cost, SparseCost):
        rows, cols, values = cost.below(cost_threshold)
        return assign_pairs_with_no_link_option(n_prev, n_curr, rows, cols, values, cost_threshold, points=points)
    rows, cols = np.nonzero(cost < cost_threshold)
    return assign_pairs_with_no_link_option(n_prev, n_curr, rows, cols, cost[rows, cols], cost_threshold, points=points)


def assign_pairs_with_no_link_option(
    n_prev: int,
    n_curr: int,
    rows: np.ndarray,
    cols: np.ndarray,
    costs: np.ndarray,
    cost_threshold: float,
    points: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``assign_with_no_link_option`` for a cost given only at the pairs ``(rows, cols)``.

    Every other pair costs at least ``cost_threshold`` and can never link, so only these pairs
    matter: a nucleus in none of them ends or starts a track, and pairs that share no nucleus,
    directly or through a chain of other pairs, never compete. The augmented problem is
    therefore solved one connected component of the linkable pairs at a time, each on its own
    rows and columns in their original order. The whole augmented matrix was (n_prev + n_curr)^2
    float64 -- 1.6 GB and minutes of ``linear_sum_assignment`` a frame pair at 7,000 nuclei --
    where the components of a tissue are a few hundred nuclei each.

    A component of more than ``DENSE_COMPONENT_MAX_NUCLEI`` nuclei is solved on its pairs alone
    instead (``_solve_augmented_sparse``): nuclei packed closer than the search radius chain into
    one component spanning the field, and on a tiled CTC Fluo-N3DH-CE frame of 32,500 nuclei one
    of 28,700 took ``linear_sum_assignment`` minutes on a 6.6 GB augmented matrix.

    With ``points`` (the previous and current nuclei's positions, ``(n, d)`` arrays whose last two
    columns are y and x), a component of more than ``TILED_COMPONENT_MIN_NUCLEI`` nuclei is first
    solved in overlapping spatial tiles (``_solve_component_tiled``): LAPJVsp grew with the square of
    a component that spans a contiguous field (65 s at 200,000 nuclei, ~30 min at a million), the
    tiles grow linearly. Their combined links are kept only when an optimality certificate proves
    them optimal for the whole component; otherwise it is solved whole, as without ``points``.

    The optimum's cost is the same; among exactly tied optima the chosen one can differ from a
    solve of the whole matrix.
    """
    empty = np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    rows, cols, costs = np.asarray(rows, np.intp), np.asarray(cols, np.intp), np.asarray(costs, np.float64)
    link = costs < cost_threshold
    rows, cols, costs = rows[link], cols[link], costs[link]
    if n_prev == 0 or n_curr == 0 or not rows.size:
        return empty
    graph = coo_matrix((np.ones(rows.size), (rows, n_prev + cols)), shape=(n_prev + n_curr, n_prev + n_curr))
    n_components, component = connected_components(graph, directed=False)
    edge_component = component[rows]
    node_order = np.argsort(component, kind="stable")  # each component's nodes, in index order
    node_bounds = np.searchsorted(component[node_order], np.arange(n_components + 1))
    edge_order = np.argsort(edge_component, kind="stable")
    edge_bounds = np.searchsorted(edge_component[edge_order], np.arange(n_components + 1))
    local = np.empty(n_prev + n_curr, dtype=np.intp)
    out_rows, out_cols = [], []
    for c in np.unique(edge_component):
        nodes = node_order[node_bounds[c] : node_bounds[c + 1]]
        prev_nodes, curr_nodes = nodes[nodes < n_prev], nodes[nodes >= n_prev] - n_prev
        local[prev_nodes] = np.arange(prev_nodes.size)
        local[n_prev + curr_nodes] = np.arange(curr_nodes.size)
        edges = edge_order[edge_bounds[c] : edge_bounds[c + 1]]
        edge_rows, edge_cols = local[rows[edges]], local[n_prev + cols[edges]]
        if nodes.size > DENSE_COMPONENT_MAX_NUCLEI:
            solved = None
            if points is not None and nodes.size > TILED_COMPONENT_MIN_NUCLEI:
                solved = _solve_component_tiled(
                    edge_rows,
                    edge_cols,
                    costs[edges],
                    np.asarray(points[0])[prev_nodes],
                    np.asarray(points[1])[curr_nodes],
                    cost_threshold,
                )
            if solved is None:
                solved = _solve_augmented_sparse(
                    prev_nodes.size, curr_nodes.size, edge_rows, edge_cols, costs[edges], cost_threshold
                )
            r, k = solved
        else:
            sub = np.full((prev_nodes.size, curr_nodes.size), np.inf)
            sub[edge_rows, edge_cols] = costs[edges]
            r, k = _solve_augmented(sub, cost_threshold)
        out_rows.append(prev_nodes[r])
        out_cols.append(curr_nodes[k])
    all_rows, all_cols = np.concatenate(out_rows), np.concatenate(out_cols)
    order = np.argsort(all_rows, kind="stable")
    return all_rows[order], all_cols[order]


#: A larger component, when the nuclei's positions are known, is solved in overlapping tiles first.
TILED_COMPONENT_MIN_NUCLEI = 20_000
#: Previous nuclei in the core of one tile (its window adds a margin around it).
TILE_CORE_NUCLEI = 2_000
#: Relaxation sweeps the optimality certificate may take before the tiled links are given up.
CERTIFICATE_MAX_SWEEPS = 200


def _centroid_points(prev_nuclei: list, curr_nuclei: list) -> tuple[np.ndarray, np.ndarray] | None:
    """Both frames' centroids for ``assign_with_no_link_option(points=...)``; None when a frame is empty or a centroid missing."""
    if not prev_nuclei or not curr_nuclei:
        return None
    if any(n.centroid is None for n in prev_nuclei) or any(n.centroid is None for n in curr_nuclei):
        return None
    return (
        np.array([n.centroid for n in prev_nuclei], dtype=np.float64).reshape(len(prev_nuclei), -1),
        np.array([n.centroid for n in curr_nuclei], dtype=np.float64).reshape(len(curr_nuclei), -1),
    )


def _solve_component_tiled(
    rows: np.ndarray,
    cols: np.ndarray,
    costs: np.ndarray,
    prev_pts: np.ndarray,
    curr_pts: np.ndarray,
    cost_threshold: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """The no-link assignment of one component from overlapping y/x tiles, or None when not proven optimal.

    Each tile's window -- its core plus a margin of twice the longest link's y/x extent -- is solved
    exactly on its own links, and the links of the previous nuclei in the core are kept. A previous
    nucleus whose window cut a better partner off would leave the combination suboptimal, and two
    windows can give one current nucleus to two previous ones; ``_no_link_optimal`` proves the
    combination optimal for the whole component, or it is discarded.
    """
    n_prev, n_curr = prev_pts.shape[0], curr_pts.shape[0]
    prev_yx = np.asarray(prev_pts, dtype=np.float64).reshape(n_prev, -1)[:, -2:]
    curr_yx = np.asarray(curr_pts, dtype=np.float64).reshape(n_curr, -1)[:, -2:]
    if not (np.isfinite(prev_yx).all() and np.isfinite(curr_yx).all()):
        return None
    margin = 2.0 * float(np.abs(prev_yx[rows] - curr_yx[cols]).max()) + 1.0
    lo = np.minimum(prev_yx.min(axis=0), curr_yx.min(axis=0))
    span = np.maximum(prev_yx.max(axis=0), curr_yx.max(axis=0)) - lo + 1.0
    side = max(4.0 * margin, float(np.sqrt(span[0] * span[1] * TILE_CORE_NUCLEI / n_prev)))
    tile = np.floor((prev_yx - lo) / side).astype(np.int64)
    n_tiles = tile.max(axis=0) + 1
    if int(n_tiles[0]) * int(n_tiles[1]) < 2:
        return None
    tile_id = tile[:, 0] * n_tiles[1] + tile[:, 1]
    out_rows, out_cols = [], []
    for t in np.unique(tile_id):
        y0, x0 = lo + side * np.array([t // n_tiles[1], t % n_tiles[1]])

        def window(yx: np.ndarray, y0=y0, x0=x0) -> np.ndarray:
            return (
                (yx[:, 0] >= y0 - margin)
                & (yx[:, 0] < y0 + side + margin)
                & (yx[:, 1] >= x0 - margin)
                & (yx[:, 1] < x0 + side + margin)
            )

        in_prev, in_curr = window(prev_yx), window(curr_yx)
        edges = in_prev[rows] & in_curr[cols]
        local_prev, local_curr = np.cumsum(in_prev) - 1, np.cumsum(in_curr) - 1
        r, k = assign_pairs_with_no_link_option(
            int(in_prev.sum()),
            int(in_curr.sum()),
            local_prev[rows[edges]],
            local_curr[cols[edges]],
            costs[edges],
            cost_threshold,
        )
        r, k = np.flatnonzero(in_prev)[r], np.flatnonzero(in_curr)[k]
        core = tile_id[r] == t
        out_rows.append(r[core])
        out_cols.append(k[core])
    r, k = np.concatenate(out_rows), np.concatenate(out_cols)
    if np.unique(k).size != k.size:
        logger.info("Tiled assignment: two tiles linked one nucleus; solving the component whole")
        return None
    if not _no_link_optimal(n_prev, n_curr, rows, cols, costs, r, k, cost_threshold):
        logger.info("Tiled assignment not provably optimal; solving the component whole")
        return None
    order = np.argsort(r, kind="stable")
    return r[order], k[order]


def _no_link_optimal(
    n_prev: int,
    n_curr: int,
    rows: np.ndarray,
    cols: np.ndarray,
    costs: np.ndarray,
    link_rows: np.ndarray,
    link_cols: np.ndarray,
    cost_threshold: float,
) -> bool:
    """True when the links ``(link_rows, link_cols)`` are an optimum of the no-link assignment on ``(rows, cols, costs)``.

    The assignment is a min-cost flow (source -> previous -> current -> sink, the source-sink bypass
    standing for "no link", a link worth ``cost_threshold - cost``), and a flow is optimal exactly
    when its residual network has no negative cycle. Bellman-Ford from the source, all edges
    relaxed at once per sweep, settles in a few sweeps when there is none; a negative cycle, or
    more than ``CERTIFICATE_MAX_SWEEPS`` sweeps, gives False.
    """
    rows, cols = np.asarray(rows, np.int64), np.asarray(cols, np.int64)
    gain = float(cost_threshold) - np.asarray(costs, np.float64)
    linked = np.isin(rows * n_curr + cols, np.asarray(link_rows, np.int64) * n_curr + np.asarray(link_cols, np.int64))
    if int(linked.sum()) != len(link_rows):
        return False  # a link that is not a candidate pair
    prev_linked = np.zeros(n_prev, bool)
    prev_linked[link_rows] = True
    curr_linked = np.zeros(n_curr, bool)
    curr_linked[link_cols] = True
    source, sink = n_prev + n_curr, n_prev + n_curr + 1
    prev_ids, curr_ids = np.arange(n_prev), n_prev + np.arange(n_curr)
    tail = np.concatenate(
        [
            np.where(linked, n_prev + cols, rows),  # a link is undone current -> previous
            np.where(prev_linked, prev_ids, source),
            np.where(curr_linked, sink, curr_ids),
            [source, sink],
        ]
    )
    head = np.concatenate(
        [
            np.where(linked, rows, n_prev + cols),
            np.where(prev_linked, source, prev_ids),
            np.where(curr_linked, curr_ids, sink),
            [sink, source],
        ]
    )
    weight = np.concatenate([np.where(linked, gain, -gain), np.zeros(n_prev + n_curr), [0.0, 0.0]])
    order = np.argsort(head, kind="stable")
    tail, head, weight = tail[order], head[order], weight[order]
    starts = np.flatnonzero(np.r_[True, head[1:] != head[:-1]])
    heads = head[starts]
    dist = np.full(n_prev + n_curr + 2, np.inf)
    dist[source] = 0.0
    for _ in range(CERTIFICATE_MAX_SWEEPS):
        best = np.minimum.reduceat(dist[tail] + weight, starts)
        better = best < dist[heads]
        if not better.any():
            return True
        dist[heads[better]] = best[better]
    return False


def _solve_augmented_sparse(
    n_prev: int, n_curr: int, rows: np.ndarray, cols: np.ndarray, costs: np.ndarray, cost_threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """``_solve_augmented`` on the linkable pairs ``(rows, cols)`` alone, by sparse LAPJVsp.

    Only the augmented matrix's usable entries are kept: each link, each nucleus's own no-link
    entry, and, for every link ``(i, j)``, the entry pairing the start of ``j`` with the end of
    ``i``. The dense form offers every start x end pairing at 0, but a solution only ever pairs
    the starts and ends of nuclei it linked to each other, so the optimum is the same.

    ``min_weight_full_bipartite_matching`` drops zero weights, so every start x end entry costs
    1 and every no-link entry half of that more: a solution with ``m`` links uses ``m`` of the
    former and ``n_prev + n_curr - 2m`` of the latter, which adds the same constant to all of
    them. The link costs keep their exact values unless one of them is 0 or less, when they all
    rise until the least is 1 and every no-link entry rises by half as much.
    """
    rows, cols, costs = np.asarray(rows, np.intp), np.asarray(cols, np.intp), np.asarray(costs, np.float64)
    least = float(costs.min())
    shift = 0.0 if least > 0 else 1.0 - least
    no_link = 0.5 * float(cost_threshold) + 0.5 + 0.5 * shift
    starts, ends = n_prev + np.arange(n_curr), n_curr + np.arange(n_prev)
    graph = csr_matrix(
        (
            np.concatenate([costs + shift, np.full(n_prev + n_curr, no_link), np.ones(rows.size)]),
            (
                np.concatenate([rows, np.arange(n_prev), starts, n_prev + cols]),
                np.concatenate([cols, ends, np.arange(n_curr), n_curr + rows]),
            ),
        ),
        shape=(n_prev + n_curr, n_curr + n_prev),
    )
    r, k = min_weight_full_bipartite_matching(graph)
    real = (r < n_prev) & (k < n_curr)
    return r[real].astype(np.intp), k[real].astype(np.intp)


def _solve_augmented(cost: np.ndarray, cost_threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """The augmented no-link problem of ``assign_with_no_link_option`` on a dense ``cost``."""
    n_prev, n_curr = cost.shape
    forbidden = 1e9
    no_link = 0.5 * float(cost_threshold)
    big = np.zeros((n_prev + n_curr, n_curr + n_prev))
    big[:n_prev, :n_curr] = np.where(cost < cost_threshold, cost, forbidden)
    big[:n_prev, n_curr:] = forbidden
    big[n_prev:, :n_curr] = forbidden
    big[np.arange(n_prev), n_curr + np.arange(n_prev)] = no_link  # previous nucleus ends
    big[n_prev + np.arange(n_curr), np.arange(n_curr)] = no_link  # current nucleus starts
    rows, cols = linear_sum_assignment(big)
    real = (rows < n_prev) & (cols < n_curr)
    return rows[real], cols[real]


def link_cost_lookup(
    cost_matrix: np.ndarray | None,
    prev_nuclei: list,
    curr_nuclei: list,
    plausibility_check_fn,
    cost_threshold: float = 1.0,
):
    """``(prev, curr) -> cost`` for a link ``solve_assignment`` would accept, else None.

    Lets a later pass ask whether a link it wants to make is one the assignment step
    itself would have made -- below the same cost threshold and through the same
    plausibility gates -- without rebuilding the cost matrix. None when there is no matrix.
    """
    if cost_matrix is None:
        return None
    rows = {id(n): i for i, n in enumerate(prev_nuclei)}
    cols = {id(n): j for j, n in enumerate(curr_nuclei)}

    def link_cost(prev_n, curr_n) -> float | None:
        i, j = rows.get(id(prev_n)), cols.get(id(curr_n))
        if i is None or j is None:
            return None
        cost = float(cost_matrix[i, j])
        if cost >= cost_threshold or not plausibility_check_fn(prev_n, curr_n):
            return None
        return cost

    return link_cost


def solve_assignment(
    cost_matrix: np.ndarray,
    prev_nuclei: list,
    curr_nuclei: list,
    plausibility_check_fn,
    tracks_dict: dict,
    track_history_dict: dict,
    next_track_id_container: list,
    cost_threshold: float = 1.0,
    observe_costs=None,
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
    observe_costs : callable, optional
        Called with the matrix before the solve (``learned_scorer.link_candidate_observer``).

    Returns
    -------
    Tuple[Set[int], Set[int], Dict[int, int]]
        (matched_prev_indices, matched_curr_indices, row_to_curr_map)
    """
    if observe_costs is not None:
        observe_costs(cost_matrix)
    rows, cols = assign_with_no_link_option(
        cost_matrix, cost_threshold, points=_centroid_points(prev_nuclei, curr_nuclei)
    )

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


def _leave_tracks(nucleus, tracks_dict: dict, linked_to) -> None:
    """Take ``nucleus`` off its mother's track ``linked_to`` and off the track its id names, before it moves.

    The two are one track except after a refused swap: swap_if_better moves the mother's match to a
    fresh track before the plausibility gate, so when the gate fails the mother's row still names a
    match that has already left her track. A track left empty is deleted.
    """
    for tid in (linked_to, nucleus.track_id):
        track = tracks_dict.get(tid)
        if track is None:
            continue
        track[:] = [m for m in track if m is not nucleus]
        if not track:
            del tracks_dict[tid]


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
    division_refuted=None,
    division_probability=None,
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
    division_refuted : callable, optional
        ``(parent, first_child, second_child) -> bool``; True vetoes the mitosis.
    division_probability : callable, optional
        ``(parent, first_child, second_child) -> float | None``, the division model's score of a
        candidate ``division_refuted`` has judged; with it, competing mothers are considered.
    """
    n_curr = len(curr_nuclei)
    next_track_id = next_track_id_container[0]

    # Parent rows that have already divided (mitosis). They must not accept any
    # further links: once a parent splits into two daughters, a later current
    # nucleus whose argmin happens to be that row should fall through to a fresh
    # track, not re-extend the consumed parent.
    rows_consumed_by_mitosis: set[int] = set()

    def mitosis_allowed(parent_prev, old_curr_n, child_n) -> bool:
        """The overlap-mitosis checks for ``parent_prev -> {old_curr_n, child_n}``."""
        if not plausibility_check_fn(parent_prev, child_n):
            return False
        # Taking a cell that gap closing already continued would leave its track without
        # that continuation; see REAPPEARED_NUCLEUS_MIN_SIZE_FRACTION.
        if _reappeared_nucleus(child_n, tracks_dict):
            logger.debug(
                "Overlap mitosis at T%s refused: second daughter %s is gap-closed track %s reappearing",
                child_n.timepoint,
                child_n.label_id,
                child_n.track_id,
            )
            return False

        # Volume validation for mitosis
        parent_vol = getattr(parent_prev, "volume_um3", 0.0) or parent_prev.area
        d1_vol = getattr(old_curr_n, "volume_um3", 0.0) or old_curr_n.area
        d2_vol = getattr(child_n, "volume_um3", 0.0) or child_n.area

        # Each daughter must exceed minimum volume
        if min_daughter_volume_um3 > 0 and (d1_vol < min_daughter_volume_um3 or d2_vol < min_daughter_volume_um3):
            return False
        # Each daughter must be smaller than parent (prevents re-linking same cell)
        if parent_vol > 0 and (
            d1_vol > max_daughter_parent_ratio * parent_vol or d2_vol > max_daughter_parent_ratio * parent_vol
        ):
            return False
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
            combined_low, combined_high = swap_combined_band(parent_phenotype_state(parent_track, predictions_by_obj))
        if parent_vol > 0:
            combined = d1_vol + d2_vol
            if combined < combined_low * parent_vol or combined > combined_high * parent_vol:
                return False
        # A small piece coming off a nucleus conserves its volume too; the split detector
        # refuses it on the daughters' balance, and so must this path, now that the link
        # gate no longer refuses the parent's shrink onto the piece (it tests growth only).
        # 3D only: on the 2D CTC sequences this step's true daughters are born far more
        # unequal (Fluo-N2DH-SIM+ 02 T104: 194 + 1545 px, balance 0.13), and gating them
        # cost more divisions than it saved (SIM+ 02 -0.0053 CLB, PSC 01 -0.0003,
        # MuSC 02 +0.0026).
        small, large = sorted((d1_vol, d2_vol))
        small_clipped = getattr(child_n if d2_vol <= d1_vol else old_curr_n, "touches_border", False)
        if (
            large > 0
            and not getattr(parent_prev, "planar", False)
            and small / large < DIVISION_DAUGHTER_BALANCE_MIN
            and not small_clipped
        ):
            logger.debug(
                "Overlap mitosis at T%s refused: daughters %.0f and %.0f are not sisters (balance %.2f)",
                child_n.timepoint,
                d1_vol,
                d2_vol,
                small / large,
            )
            return False
        # Image evidence that the parent simply continued (mitosis_detection.image_refutes_division).
        # The second nucleus is then left unmatched, as a newborn the split detector re-tests.
        if division_refuted is not None and division_refuted(parent_prev, old_curr_n, child_n):
            logger.debug(
                "Overlap mitosis at T%s refused on image evidence: parent %s continued",
                child_n.timepoint,
                parent_prev.track_id,
            )
            return False
        return True

    # Strongest claim first: each unmatched nucleus in order of its cheapest link, ties in the
    # frame's position order (NucleusTracker.add_timepoint), never the mask's label numbering.
    unmatched = set(range(n_curr)) - matched_curr
    cheapest_row = {c: column_argmin(cost_matrix, c) for c in unmatched}
    # The unmatched nuclei whose cheapest mother each row is, in the order of ``unmatched``.
    cheapest_of: dict[int, list[int]] = {}
    for c in unmatched:
        cheapest_of.setdefault(cheapest_row[c], []).append(c)

    def claimed_by_another(row: int, curr_idx: int) -> bool:
        """Whether ``row`` is another unmatched nucleus's cheapest mother and could divide into it."""
        return any(
            other != curr_idx
            and other not in matched_curr
            and cost_matrix[row, other] < mitosis_cost_threshold
            and mitosis_allowed(prev_nuclei[row], curr_nuclei[row_to_curr[row]], curr_nuclei[other])
            for other in cheapest_of.get(row, ())
        )

    for curr_idx_unmatched in sorted(unmatched, key=lambda c: (float(cost_matrix[cheapest_row[c], c]), c)):
        best_row = cheapest_row[curr_idx_unmatched]
        best_cost = float(cost_matrix[best_row, curr_idx_unmatched])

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
            child_n = curr_nuclei[curr_idx_unmatched]  # Second child
            # The nucleus's cheapest mother is not the only one that could have divided into it.
            # With the division model, every matched previous nucleus whose links to it and to
            # its own match are both strong competes, and the model's likeliest division wins:
            # on PhC-C2DL-PSC 01 T175 and T186 the cheapest link went to a neighbour (p 0.36,
            # 0.48) beside the dividing mother (p 0.97, 0.96). Only when the cheapest mother's
            # division is itself admissible: the model re-decides WHICH mother divided, never
            # whether one did. Letting a competitor divide where the cheapest mother could not
            # (the model scoring pairs outside what it was trained on) cost Fluo-N3DH-CE 01
            # 0.077 CLB and PhC-C2DL-PSC 01 0.024 (fp_div 8 -> 82, 80 -> 123).
            rows = [best_row]
            if division_probability is not None:
                rows += [
                    int(i)
                    for i in rows_below_by_cost(cost_matrix, curr_idx_unmatched, mitosis_cost_threshold)
                    if i != best_row
                    and i in row_to_curr
                    and i not in rows_consumed_by_mitosis
                    and float(cost_matrix[i, row_to_curr[i]]) < mitosis_cost_threshold
                    # A mother another nucleus would divide from directly is not up for competition:
                    # handing it this nucleus instead left that daughter without a mother
                    # (Fluo-N2DH-SIM+ 02 T143, where only the label order decided which came first).
                    and not claimed_by_another(int(i), curr_idx_unmatched)
                ]
            allowed = [i for i in rows if mitosis_allowed(prev_nuclei[i], curr_nuclei[row_to_curr[i]], child_n)]
            if not allowed or allowed[0] != rows[0]:
                continue
            if division_probability is not None and len(allowed) > 1:
                scores = [division_probability(prev_nuclei[i], curr_nuclei[row_to_curr[i]], child_n) for i in allowed]
                best_row = max(zip(scores, allowed, strict=True), key=lambda s: -1.0 if s[0] is None else s[0])[1]
                best_cost = float(cost_matrix[best_row, curr_idx_unmatched])
            old_curr_idx = row_to_curr[best_row]
            old_cost = float(cost_matrix[best_row, old_curr_idx])
            parent_prev = prev_nuclei[best_row]
            old_curr_n = curr_nuclei[old_curr_idx]  # First child (already linked)

            logger.debug(
                "Overlap mitosis at T%s: parent %s (area %.0f) -> %s (area %.0f, cost %.3f) + %s (area %.0f, cost %.3f)",
                child_n.timepoint,
                parent_prev.track_id,
                parent_prev.area,
                old_curr_n.label_id,
                old_curr_n.area,
                old_cost,
                child_n.label_id,
                child_n.area,
                best_cost,
            )
            # FIX: First child also needs new track_id (currently has parent's)
            # Remove first child from parent's track
            _leave_tracks(old_curr_n, tracks_dict, parent_prev.track_id)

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
            _leave_tracks(old_curr_n, tracks_dict, prev_nuclei[best_row].track_id)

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


# Distances distance_rescue holds at once (pairs of unmatched nuclei): the whole
# unmatched x unmatched matrix grew with the square of the nuclei per frame.
RESCUE_CHUNK_PAIRS = 1 << 22


def _nearest_both_ways(prev_pts_list: list, curr_pts_list: list, z_scale: float, xp) -> tuple:
    """``(argmin, min)`` of each row and ``argmin`` of each column of the (prev, curr) distance matrix.

    The float32 distances of the whole matrix, computed by ``xp`` (numpy or cupy) a block of rows
    at a time with the same element-wise expression, and reduced on the host with numpy's argmin:
    the same values and first-index tie-break as the whole matrix gave, in bounded memory.
    """
    prev_pts = xp.asarray(prev_pts_list, dtype=xp.float32)
    curr_pts = xp.asarray(curr_pts_list, dtype=xp.float32)
    n_prev, n_curr = prev_pts.shape[0], curr_pts.shape[0]
    rows_per_block = max(1, RESCUE_CHUNK_PAIRS // n_curr)
    row_arg, row_min = np.empty(n_prev, np.intp), np.empty(n_prev, np.float32)
    col_arg, col_min = np.zeros(n_curr, np.intp), np.full(n_curr, np.inf, np.float32)
    cols = np.arange(n_curr)
    for start in range(0, n_prev, rows_per_block):
        diffs = prev_pts[start : start + rows_per_block, None, :] - curr_pts[None, :, :]
        diffs[:, :, 0] *= z_scale  # anisotropy correction on z
        dists = xp.sqrt(xp.sum(diffs * diffs, axis=2))
        dists = cp.asnumpy(dists) if xp is not np else dists
        del diffs
        stop = start + dists.shape[0]
        row_arg[start:stop] = np.argmin(dists, axis=1)
        row_min[start:stop] = dists[np.arange(dists.shape[0]), row_arg[start:stop]]
        block_arg = np.argmin(dists, axis=0)
        block_min = dists[block_arg, cols]
        better = block_min < col_min  # strictly: on a tie the earlier row keeps it, as argmin does
        col_arg[better] = block_arg[better] + start
        col_min[better] = block_min[better]
    return row_arg, row_min, col_arg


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

    # Each unmatched previous nucleus's nearest unmatched current one and the reverse, with
    # anisotropy correction (GPU if available).
    if USE_GPU:
        try:
            row_nearest, row_dist, nearest_prev_for_curr = _nearest_both_ways(prev_pts_list, curr_pts_list, z_scale, cp)
        except Exception:
            row_nearest, row_dist, nearest_prev_for_curr = _nearest_both_ways(prev_pts_list, curr_pts_list, z_scale, np)
    else:
        row_nearest, row_dist, nearest_prev_for_curr = _nearest_both_ways(prev_pts_list, curr_pts_list, z_scale, np)

    next_track_id = next_track_id_container[0]

    def _link(prev_idx: int, curr_idx: int) -> None:
        nonlocal next_track_id
        prev_n = prev_nuclei[prev_idx]
        curr_n = curr_nuclei[curr_idx]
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

    def _volume_ok(prev_n, curr_n) -> bool:
        return max(prev_n.area, curr_n.area) / max(min(prev_n.area, curr_n.area), 1) <= max_volume_ratio

    # T9: require mutual nearest-neighbor agreement before a rescue link.
    # Each previous nucleus picks its nearest current nucleus (row argmin); a
    # purely one-directional pick is greedy and order-dependent, letting one
    # parent steal a daughter that is actually closest to a different parent
    # (or letting two parents contend for the same daughter). A link is only
    # accepted when the chosen current nucleus also picks this previous nucleus
    # as ITS nearest (column argmin), i.e. the pair are mutual nearest
    # neighbors. This is the second-pass filter from the finding.
    for ip, prev_idx in enumerate(indices_prev):
        jc = int(row_nearest[ip])
        dist_val = float(row_dist[ip])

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
        if not _volume_ok(prev_n, curr_n) or not plausibility_check_fn(prev_n, curr_n):
            continue
        _link(prev_idx, curr_idx)

    # Unambiguous pairs past the proximity gate. The gate exists for crowded frames, where
    # a distant unmatched neighbour may be anyone's; it is no evidence against a pair that
    # are each other's nearest nucleus among EVERY nucleus of both frames. The matcher
    # leaves such a pair unlinked when size change and distance together pass its cost
    # threshold -- CTC BF-C2DL-MuSC 01 T649 -> T650: one myoblast in each frame, 54 px
    # apart and doubling in area, ended and restarted as a new track -- so ending one track
    # and starting another is the less likely reading. The jump and growth gates still apply.
    #
    # Not when either nucleus touches the edge of the image: there the cell can simply have
    # left the field, and another entered. CTC Fluo-C3DH-H157 02 T31 -> T32: a nucleus on
    # the y face ended and an unrelated one appeared 267 px away on the same face, with
    # only three cells in the frame; linked, it cost 0.012 CLB. On MuSC 01/02, Huh7 01
    # and H157 02 this pass made 48 links: the 47 correct ones had no nucleus on the border,
    # the one wrong one had both.
    #
    # And not when a second current nucleus also has the previous one as its nearest: that
    # is the shape of a division (a mother that ends beside two newborns), and linking one
    # newborn turns the division into a continuation. On CTC Fluo-N3DL-TRIC 01 27 of the
    # pass's 39 links were a mother to one of her two daughters (-0.019 CLB).
    left_prev = [i for i in indices_prev if i not in matched_prev]
    left_curr = {i for i in indices_curr if i not in matched_curr}
    if left_prev and left_curr:
        from scipy.spatial import cKDTree

        prev_all = [i for i, n in enumerate(prev_nuclei) if n.centroid is not None]
        curr_all = [i for i, n in enumerate(curr_nuclei) if n.centroid is not None]
        scale = np.array([z_scale, 1.0, 1.0], dtype=np.float64)

        def _pts(nuclei, idx):
            return np.asarray([nuclei[i].centroid for i in idx], dtype=np.float64) * scale

        prev_tree, curr_tree = cKDTree(_pts(prev_nuclei, prev_all)), cKDTree(_pts(curr_nuclei, curr_all))
        _, nearest_prev_of_curr = prev_tree.query(_pts(curr_nuclei, curr_all))
        claims = np.bincount(np.atleast_1d(nearest_prev_of_curr), minlength=len(prev_all))
        prev_pos = {i: k for k, i in enumerate(prev_all)}
        _, nearest_curr = curr_tree.query(_pts(prev_nuclei, left_prev))
        for prev_idx, jc in zip(left_prev, np.atleast_1d(nearest_curr), strict=True):
            curr_idx = curr_all[int(jc)]
            if curr_idx not in left_curr or curr_idx in matched_curr:
                continue
            jp = int(np.atleast_1d(nearest_prev_of_curr)[int(jc)])
            if prev_all[jp] != prev_idx or claims[prev_pos[prev_idx]] != 1:
                continue
            prev_n, curr_n = prev_nuclei[prev_idx], curr_nuclei[curr_idx]
            if getattr(prev_n, "touches_border", False) or getattr(curr_n, "touches_border", False):
                continue
            if _volume_ok(prev_n, curr_n) and plausibility_check_fn(prev_n, curr_n):
                _link(prev_idx, curr_idx)

    next_track_id_container[0] = next_track_id
