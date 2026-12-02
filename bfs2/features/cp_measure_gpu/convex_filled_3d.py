"""Exact 3D ConvexArea and FilledArea for every label of a mask volume in one pass.

Both reproduce ``skimage.measure.regionprops`` -- which is what cp_measure's CPU path
reports -- object for object:

* ``area_convex``: ``convex_hull_image`` builds the hull P of the object's voxel centres,
  widens every hull vertex by +-0.5 along each axis, hulls again, and counts the voxel
  centres ``p`` of the object's bounding box with ``eq . p + d < 1e-10`` for every facet.
  The second hull is the Minkowski sum of P with that diamond D, whose facets come from
  three known families (see :func:`_object_planes`), so only P needs qhull. A flat object
  (all voxels in one plane or on one line) has no 3D hull: qhull raises and skimage
  reports 0, so Solidity is inf.
* ``area_filled``: ``binary_fill_holes`` with a 3x3x3 structure on the object's bounding
  box. A hole of object A is a component of the non-A voxels, 26-connected, that does not
  reach the bounding box's border. Such a component never reaches the volume's border
  either, and conversely, so the holes of A are exactly the regions that A's pieces cut off
  from the volume border -- which one region graph answers for every label at once.

The voxel work runs on the GPU when ``xp`` is cupy; qhull builds P on the host from a few
hundred candidate vertices per object. The numpy path implements the same algorithms and
is what CI exercises.
"""

from __future__ import annotations

from itertools import product
from typing import Any, NamedTuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError

TOLERANCE = 1e-10  # skimage convex_hull_image default
# Support-test slack. Candidate normals are integer vectors scaled to unit length and the
# coordinates are integers below ~10^4, so distinct support values differ by far more.
_EPS = 1e-9
# The diamond D: vertices +-0.5 on each axis. Its 8 facet normals, its 6 edge directions
# (e_b - e_a, e_b + e_a for each axis pair) and, per direction, the two edges parallel to it.
_D_NORMALS = np.array(list(product((-1.0, 1.0), repeat=3))) / np.sqrt(3.0)
_D_SUPPORT_OF_NORMALS = 0.5 / np.sqrt(3.0)
_AXES = np.eye(3)
_F_DIRS = np.array([_AXES[b] + s * _AXES[a] for a, b in ((0, 1), (0, 2), (1, 2)) for s in (-1.0, 1.0)])
_F_EDGES = np.array(
    [
        [
            [0.5 * su * _AXES[a], 0.5 * sw * _AXES[b]]
            for su, sw in (((1.0, 1.0), (-1.0, -1.0)) if s < 0 else ((-1.0, 1.0), (1.0, -1.0)))
        ]
        for a, b in ((0, 1), (0, 2), (1, 2))
        for s in (-1.0, 1.0)
    ]
)  # (6 directions, 2 parallel edges, 2 endpoints, 3)
# Region-edge hash table: initial slots per region, minimum size, and the probe limit past
# which an insert gives up and the table is rebuilt four times larger.
_EDGE_SLOTS_PER_REGION = 8
_EDGE_MIN_TABLE_BITS = 16
_EDGE_MAX_PROBES = 128
_EDGE_MAX_TABLE_BITS = 28  # 2 GB of keys
# the 13 neighbours that precede a voxel in raster order, 26-connectivity
_BACKWARD = [(dz, dy, dx) for dz in (-1, 0) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dz, dy, dx) < (0, 0, 0)]


# --------------------------------------------------------------------------- convex


class HullSet(NamedTuple):
    """skimage's first hull P of every object, stacked, in each object's local frame.

    Object ``i`` owns ``vertices[v_start[i]:v_start[i + 1]]`` and the triangles
    ``triangles[t_start[i]:t_start[i + 1]]`` (global vertex indices) with plane equations
    ``equations[t_start[i]:t_start[i + 1]]``. ``extent[i]`` is its bounding box (nz, ny, nx),
    zero for an object with no hull.
    """

    vertices: np.ndarray
    v_start: np.ndarray
    triangles: np.ndarray
    equations: np.ndarray
    t_start: np.ndarray
    extent: np.ndarray


def hull_candidates(masks: Any, xp: Any, slab: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Voxels that can be convex-hull vertices, grouped by label in raster order.

    A hull vertex is never strictly between two voxels of its object on a line, so it is
    an endpoint of its run along z, along y and along x. Keeping only those voxels leaves
    the hull unchanged and cuts the points per object by one to two orders of magnitude.

    Returns host arrays ``labels`` (n,) and ``points`` (n, 3) of z, y, x.
    """
    depth, height, width = masks.shape
    parts = []
    for z0 in range(0, depth, slab):
        z1 = min(depth, z0 + slab)
        block = masks[max(z0 - 1, 0) : min(z1 + 1, depth)]
        block = xp.pad(block, ((int(z0 == 0), int(z1 == depth)), (1, 1), (1, 1)))
        core = block[1:-1, 1:-1, 1:-1]
        ends = (core != block[1:-1, 1:-1, :-2]) | (core != block[1:-1, 1:-1, 2:])
        ends &= (core != block[1:-1, :-2, 1:-1]) | (core != block[1:-1, 2:, 1:-1])
        ends &= (core != block[:-2, 1:-1, 1:-1]) | (core != block[2:, 1:-1, 1:-1])
        ends &= core > 0
        z, y, x = xp.nonzero(ends)
        parts.append((core[z, y, x].astype(xp.int64), z.astype(xp.int64) + z0, y.astype(xp.int64), x.astype(xp.int64)))
    labels, z, y, x = (xp.concatenate(column) for column in zip(*parts, strict=True))
    raster = (z * height + y) * width + x
    order = xp.argsort(labels * (depth * height * width) + raster)  # unique keys: no stability needed
    points = xp.stack([z[order], y[order], x[order]], axis=1)
    return _to_host(labels[order]), _to_host(points)


def hull_set(cand_labels: np.ndarray, cand_points: np.ndarray, labels: np.ndarray) -> HullSet:
    """skimage's first hull P of each object, built by qhull on the host.

    The only per-object host work in the convex path. qhull releases the GIL, so this can
    run in a worker thread while the GPU does other work.
    """
    wanted = np.asarray(labels, dtype=np.int64)
    starts = np.searchsorted(cand_labels, wanted, side="left")
    stops = np.searchsorted(cand_labels, wanted, side="right")
    n = len(wanted)
    extent = np.zeros((n, 3), dtype=np.int64)
    v_start, t_start = np.zeros(n + 1, dtype=np.int64), np.zeros(n + 1, dtype=np.int64)
    verts, tris, eqs = [], [], []
    for i in range(n):
        pts = cand_points[starts[i] : stops[i]]
        lo = pts.min(axis=0)
        local = (pts - lo).astype(np.float64)
        try:
            hull = ConvexHull(local)
        except QhullError:  # flat: skimage reports convex area 0
            v_start[i + 1], t_start[i + 1] = v_start[i], t_start[i]
            continue
        lut = np.full(len(local), -1, dtype=np.int64)
        lut[hull.vertices] = np.arange(len(hull.vertices)) + v_start[i]
        verts.append(local[hull.vertices])
        tris.append(lut[hull.simplices])
        eqs.append(hull.equations)
        v_start[i + 1] = v_start[i] + len(hull.vertices)
        t_start[i + 1] = t_start[i] + len(hull.simplices)
        extent[i] = pts.max(axis=0) - lo + 1
    return HullSet(
        np.concatenate(verts) if verts else np.empty((0, 3)),
        v_start,
        np.concatenate(tris) if tris else np.empty((0, 3), dtype=np.int64),
        np.concatenate(eqs) if eqs else np.empty((0, 4)),
        t_start,
        extent,
    )


def _object_planes(vertices: np.ndarray, triangles: np.ndarray, equations: np.ndarray) -> np.ndarray:
    """Facet planes (n . x + d <= 0) of P + D, for one object's P.

    Every facet of a Minkowski sum P + D has a normal from one of three families: a facet
    of P (shifted out by D's support), a facet of D (placed by P's support), or the cross
    product of an edge of P with an edge of D, where both sit on the supporting plane. Any
    normal with its offset set to the summed support is a valid bounding plane, so taking
    every family member that passes the support tests gives exactly P + D.
    """

    def d_support(n: np.ndarray) -> np.ndarray:
        return 0.5 * np.abs(n).max(axis=1)

    from_p = np.column_stack([equations[:, :3], equations[:, 3] - d_support(equations[:, :3])])
    from_d = np.column_stack([_D_NORMALS, -((vertices @ _D_NORMALS.T).max(axis=0) + _D_SUPPORT_OF_NORMALS)])

    pairs = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [0, 2]]])
    edges = np.unique(np.sort(pairs, axis=1), axis=0)
    m = np.cross((vertices[edges[:, 1]] - vertices[edges[:, 0]])[:, np.newaxis, :], _F_DIRS[np.newaxis]).reshape(-1, 3)
    direction = np.tile(np.arange(len(_F_DIRS)), len(edges))
    tail = np.repeat(edges[:, 0], len(_F_DIRS))
    m, direction, tail = np.concatenate([m, -m]), np.tile(direction, 2), np.tile(tail, 2)
    norm = np.linalg.norm(m, axis=1)
    ok = norm > 0
    n, direction, tail = m[ok] / norm[ok, np.newaxis], direction[ok], tail[ok]
    support = (n @ vertices.T).max(axis=1)
    on_p = np.einsum("kj,kj->k", n, vertices[tail]) >= support - _EPS
    hd = d_support(n)
    on_d = (np.einsum("kj,keaj->kea", n, _F_EDGES[direction]) >= hd[:, None, None] - _EPS).all(axis=2).any(axis=1)
    keep = on_p & on_d
    from_edges = np.column_stack([n[keep], -(support[keep] + hd[keep])])

    planes = np.concatenate([from_p, from_d, from_edges])
    _, first = np.unique(np.round(planes, 9), axis=0, return_index=True)  # drop repeats, keep exact values
    return planes[np.sort(first)]


def _planes_numpy(hulls: HullSet) -> tuple[np.ndarray, np.ndarray]:
    n = len(hulls.extent)
    parts, p_start = [], np.zeros(n + 1, dtype=np.int64)
    for i in range(n):
        v0, v1 = hulls.v_start[i], hulls.v_start[i + 1]
        t0, t1 = hulls.t_start[i], hulls.t_start[i + 1]
        planes = (
            _object_planes(hulls.vertices[v0:v1], hulls.triangles[t0:t1] - v0, hulls.equations[t0:t1])
            if t1 > t0
            else np.empty((0, 4))
        )
        parts.append(planes)
        p_start[i + 1] = p_start[i] + len(planes)
    return (np.concatenate(parts) if parts else np.empty((0, 4))), p_start


def count_in_hulls(hulls: HullSet, xp: Any) -> Any:
    """skimage ``area_convex`` per object from :func:`hull_set`'s output."""
    if xp is np:
        planes, p_start = _planes_numpy(hulls)
        return _count_in_hulls_numpy(planes, p_start, hulls.extent)
    planes, p_start = _planes_gpu(hulls, xp)  # pragma: no cover - GPU only
    return _count_in_hulls_gpu(planes, p_start, hulls.extent, xp)  # pragma: no cover - GPU only


def convex_areas(masks: Any, labels: Any, xp: Any) -> Any:
    """skimage ``area_convex`` (voxel count) for each label in ``labels`` (ascending)."""
    return count_in_hulls(hull_set(*hull_candidates(masks, xp), _to_host(labels)), xp)


def _row_bounds(eq: np.ndarray, z: np.ndarray, y: np.ndarray, nx: int) -> tuple[np.ndarray, np.ndarray]:
    """Per row (z, y): the x interval inside every facet, solved per facet then repaired.

    Division can put an endpoint one voxel off where a facet passes through a voxel centre,
    so each endpoint is re-tested with skimage's own predicate and moved until it agrees.
    """
    a, b, c, d = (eq[:, i][np.newaxis, :] for i in range(4))
    zc, yc = z[:, np.newaxis].astype(np.float64), y[:, np.newaxis].astype(np.float64)
    rest = a * zc + b * yc
    with np.errstate(divide="ignore", invalid="ignore"):
        bound = (TOLERANCE - d - rest) / c
    upper = np.where(c > 0, bound, np.inf).min(axis=1)
    lower = np.where(c < 0, bound, -np.inf).max(axis=1)
    empty = ((c == 0) & ~(rest + d < TOLERANCE)).any(axis=1)
    lo = np.where(lower < -1, 0, np.floor(np.clip(lower, -1, nx)) + 1).astype(np.int64)
    hi = np.where(upper > nx, nx - 1, np.ceil(np.clip(upper, -1, nx)) - 1).astype(np.int64)
    lo, hi = np.clip(lo, 0, nx), np.clip(hi, -1, nx - 1)

    def inside(x: np.ndarray) -> np.ndarray:
        s = rest + c * x[:, np.newaxis].astype(np.float64)
        return ((s + d) < TOLERANCE).all(axis=1)

    for _ in range(nx + 1):
        grow_lo = (lo > 0) & inside(lo - 1)
        grow_hi = (hi < nx - 1) & inside(hi + 1)
        lo, hi = lo - grow_lo, hi + grow_hi
        if not (grow_lo.any() or grow_hi.any()):
            break
    for _ in range(nx + 1):
        drop_lo = (lo <= hi) & ~inside(lo)
        lo = lo + drop_lo
        drop_hi = (hi >= lo) & ~inside(hi)
        hi = hi - drop_hi
        if not (drop_lo.any() or drop_hi.any()):
            break
    lo = np.where(empty, 0, lo)
    hi = np.where(empty, -1, hi)
    return lo, hi


def _count_in_hulls_numpy(planes: np.ndarray, p_start: np.ndarray, extent: np.ndarray) -> np.ndarray:
    counts = np.zeros(len(extent), dtype=np.float64)
    for i, (nz, ny, nx) in enumerate(extent):
        eq = planes[p_start[i] : p_start[i + 1]]
        if nz == 0 or len(eq) == 0:
            continue
        z, y = np.divmod(np.arange(nz * ny), ny)
        lo, hi = _row_bounds(eq, z, y, int(nx))
        counts[i] = np.maximum(hi - lo + 1, 0).sum()
    return counts


_COUNT_KERNEL = r"""
__device__ __forceinline__ bool inside(const double* eq, long long f0, long long f1,
                                       double z, double y, double x, double tol) {
    for (long long f = f0; f < f1; ++f) {
        const double* e = eq + 4 * f;
        double s = e[0] * z + e[1] * y;
        s = s + e[2] * x;
        if (!(s + e[3] < tol)) return false;
    }
    return true;
}

extern "C" __global__ void count_rows(const double* eq, const long long* eq_start,
                                      const long long* row_start, const long long* extent,
                                      long long n_objects, long long n_rows,
                                      unsigned long long* out, double tol) {
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rows) return;
    long long lo_o = 0, hi_o = n_objects - 1;  // object owning row r
    while (lo_o < hi_o) {
        long long mid = (lo_o + hi_o + 1) / 2;
        if (row_start[mid] <= r) lo_o = mid; else hi_o = mid - 1;
    }
    long long o = lo_o, k = r - row_start[o];
    long long ny = extent[3 * o + 1], nx = extent[3 * o + 2];
    double z = (double)(k / ny), y = (double)(k % ny);
    long long f0 = eq_start[o], f1 = eq_start[o + 1];
    double lower = -1e300, upper = 1e300;
    for (long long f = f0; f < f1; ++f) {
        const double* e = eq + 4 * f;
        double rest = e[0] * z + e[1] * y;
        double c = e[2];
        if (c > 0) { double b = (tol - e[3] - rest) / c; if (b < upper) upper = b; }
        else if (c < 0) { double b = (tol - e[3] - rest) / c; if (b > lower) lower = b; }
        else if (!(rest + e[3] < tol)) return;
    }
    long long lo = lower < -1 ? 0 : (long long)floor(fmin(lower, (double)nx)) + 1;
    long long hi = upper > nx ? nx - 1 : (long long)ceil(fmax(upper, -1.0)) - 1;
    lo = lo < 0 ? 0 : (lo > nx ? nx : lo);
    hi = hi < -1 ? -1 : (hi > nx - 1 ? nx - 1 : hi);
    while (lo > 0 && inside(eq, f0, f1, z, y, (double)(lo - 1), tol)) --lo;
    while (hi < nx - 1 && inside(eq, f0, f1, z, y, (double)(hi + 1), tol)) ++hi;
    while (lo <= hi && !inside(eq, f0, f1, z, y, (double)lo, tol)) ++lo;
    while (hi >= lo && !inside(eq, f0, f1, z, y, (double)hi, tol)) --hi;
    if (hi >= lo) atomicAdd(out + o, (unsigned long long)(hi - lo + 1));
}
"""
_kernels: dict[str, Any] = {}


def _kernel(name: str, source: str, xp: Any, options: tuple[str, ...] = ()) -> Any:  # pragma: no cover - GPU only
    key = f"{name}{options}"
    if key not in _kernels:
        # no FMA contraction, so the predicate rounds like numpy's separate multiply and add
        module = xp.RawModule(code=source, options=("--fmad=false", *options))
        _kernels[key] = module.get_function(name)
    return _kernels[key]


def _launch(fn: Any, n: int, args: tuple) -> None:  # pragma: no cover - GPU only
    threads = 256
    fn(((n + threads - 1) // threads,), (threads,), args)


def _count_in_hulls_gpu(planes: Any, p_start: Any, extent: np.ndarray, xp: Any) -> Any:  # pragma: no cover - GPU only
    rows = extent[:, 0] * extent[:, 1]
    row_start = np.concatenate([[0], np.cumsum(rows)]).astype(np.int64)
    n_rows = int(row_start[-1])
    out = xp.zeros(len(extent), dtype=xp.uint64)
    if n_rows:
        _launch(
            _kernel("count_rows", _COUNT_KERNEL, xp),
            n_rows,
            (
                xp.ascontiguousarray(xp.asarray(planes, dtype=xp.float64)),
                xp.asarray(p_start, dtype=xp.int64),
                xp.asarray(row_start),
                xp.asarray(np.ascontiguousarray(extent, dtype=np.int64)),
                np.int64(len(extent)),
                np.int64(n_rows),
                out,
                np.float64(TOLERANCE),
            ),
        )
    return out.astype(xp.float64)


_PLANES_KERNEL = r"""
// Support of P along each of D's 8 facet normals: one thread per (object, normal).
extern "C" __global__ void d_planes(const double* V, const long long* v_start, long long n_obj,
                                    const double* normals, double d_support, double* out) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_obj * 8) return;
    long long o = t / 8;
    const double* n = normals + 3 * (t % 8);
    double h = -1e300;
    for (long long v = v_start[o]; v < v_start[o + 1]; ++v) {
        double s = n[0] * V[3 * v] + n[1] * V[3 * v + 1];
        s = s + n[2] * V[3 * v + 2];
        if (s > h) h = s;
    }
    out[4 * t] = n[0]; out[4 * t + 1] = n[1]; out[4 * t + 2] = n[2]; out[4 * t + 3] = -(h + d_support);
}

// Edge x D-edge normals: one thread per (edge of P, D edge direction, sign). Kept when the
// edge of P and an edge of D parallel to the direction both lie on the supporting plane.
extern "C" __global__ void edge_planes(const double* V, const long long* v_start, const long long* edges,
                                       const long long* edge_obj, long long n_edges, const double* dirs,
                                       const double* d_edges, double eps, double* out, long long* out_obj,
                                       unsigned long long* counter, long long capacity) {
    long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_edges * 12) return;
    long long e = c / 12;
    int f = (int)((c % 12) / 2);
    double sign = (c % 2) ? -1.0 : 1.0;
    long long i = edges[2 * e], j = edges[2 * e + 1], o = edge_obj[e];
    double ex = V[3 * j] - V[3 * i], ey = V[3 * j + 1] - V[3 * i + 1], ez = V[3 * j + 2] - V[3 * i + 2];
    const double* fd = dirs + 3 * f;
    double mx = sign * (ey * fd[2] - ez * fd[1]);
    double my = sign * (ez * fd[0] - ex * fd[2]);
    double mz = sign * (ex * fd[1] - ey * fd[0]);
    double norm = sqrt(mx * mx + my * my + mz * mz);
    if (norm == 0.0) return;
    double nx = mx / norm, ny = my / norm, nz = mz / norm;
    double h = -1e300;
    for (long long v = v_start[o]; v < v_start[o + 1]; ++v) {
        double s = nx * V[3 * v] + ny * V[3 * v + 1];
        s = s + nz * V[3 * v + 2];
        if (s > h) h = s;
    }
    double tail = nx * V[3 * i] + ny * V[3 * i + 1];
    tail = tail + nz * V[3 * i + 2];
    if (tail < h - eps) return;
    double hd = 0.5 * fmax(fabs(nx), fmax(fabs(ny), fabs(nz)));
    bool on_d = false;
    for (int k = 0; k < 2; ++k) {
        const double* u = d_edges + ((f * 2 + k) * 2) * 3;
        const double* w = u + 3;
        double su = nx * u[0] + ny * u[1] + nz * u[2];
        double sw = nx * w[0] + ny * w[1] + nz * w[2];
        if (su >= hd - eps && sw >= hd - eps) on_d = true;
    }
    if (!on_d) return;
    unsigned long long slot = atomicAdd(counter, 1ULL);
    if ((long long)slot >= capacity) return;
    out[4 * slot] = nx; out[4 * slot + 1] = ny; out[4 * slot + 2] = nz; out[4 * slot + 3] = -(h + hd);
    out_obj[slot] = o;
}
"""


def _planes_gpu(hulls: HullSet, xp: Any) -> tuple[Any, Any]:  # pragma: no cover - GPU only
    """GPU twin of ``_planes_numpy``: every object's P + D facet planes, grouped by object."""
    n = len(hulls.extent)
    has_hull = np.diff(hulls.t_start) > 0
    vertices = xp.asarray(hulls.vertices, dtype=xp.float64)
    v_start = xp.asarray(hulls.v_start)
    vertex_obj = xp.asarray(np.repeat(np.arange(n), np.diff(hulls.v_start)))
    equations = xp.asarray(hulls.equations, dtype=xp.float64)

    normals = equations[:, :3]
    from_p = xp.column_stack([normals, equations[:, 3] - 0.5 * xp.abs(normals).max(axis=1)])
    p_obj = xp.asarray(np.repeat(np.arange(n), np.diff(hulls.t_start)))

    from_d = xp.empty((n * 8, 4), dtype=xp.float64)
    _launch(
        _kernel("d_planes", _PLANES_KERNEL, xp),
        n * 8,
        (vertices, v_start, np.int64(n), xp.asarray(_D_NORMALS), np.float64(_D_SUPPORT_OF_NORMALS), from_d),
    )
    keep_d = xp.asarray(np.repeat(has_hull, 8))
    from_d, d_obj = from_d[keep_d], xp.repeat(xp.arange(n), 8)[keep_d]

    tri = xp.asarray(hulls.triangles)
    pairs = xp.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]])
    n_vertices = max(int(vertices.shape[0]), 1)
    keys = xp.unique(pairs.min(axis=1) * n_vertices + pairs.max(axis=1))
    edges = xp.ascontiguousarray(xp.stack([keys // n_vertices, keys % n_vertices], axis=1))
    edge_obj = vertex_obj[edges[:, 0]]
    capacity = 2 * int(edges.shape[0]) + 1024
    while True:
        out = xp.empty((capacity, 4), dtype=xp.float64)
        out_obj = xp.empty(capacity, dtype=xp.int64)
        counter = xp.zeros(1, dtype=xp.uint64)
        _launch(
            _kernel("edge_planes", _PLANES_KERNEL, xp),
            int(edges.shape[0]) * 12,
            (
                vertices,
                v_start,
                edges,
                edge_obj,
                np.int64(edges.shape[0]),
                xp.asarray(_F_DIRS),
                xp.asarray(np.ascontiguousarray(_F_EDGES)),
                np.float64(_EPS),
                out,
                out_obj,
                counter,
                np.int64(capacity),
            ),
        )
        found = int(counter[0])
        if found <= capacity:
            break
        capacity = found

    planes = xp.concatenate([from_p, from_d, out[:found]])
    obj = xp.concatenate([p_obj, d_obj, out_obj[:found]])
    rounded = xp.rint(planes * 1e9).astype(xp.int64)  # drop repeats, keep exact values
    order = xp.lexsort(xp.stack([rounded[:, 3], rounded[:, 2], rounded[:, 1], rounded[:, 0], obj]))
    rounded, obj_sorted = rounded[order], obj[order]
    first = xp.ones(len(order), dtype=bool)
    first[1:] = (xp.diff(rounded, axis=0) != 0).any(axis=1) | (xp.diff(obj_sorted) != 0)
    planes, obj_sorted = planes[order][first], obj_sorted[first]
    p_start = xp.searchsorted(obj_sorted, xp.arange(n + 1))
    return planes, p_start


# --------------------------------------------------------------------------- filled


def filled_areas(masks: Any, labels: Any, volume: Any, xp: Any) -> Any:
    """skimage ``area_filled`` (voxel count) for each label in ``labels`` (ascending)."""
    if xp is np:
        region, region_label, region_size = _regions_numpy(masks)
        edges, touch_exterior = _region_edges_numpy(region, region_label, _border_regions(region, xp))
    else:  # pragma: no cover - GPU only
        region, region_label, region_size = _regions_gpu(masks, xp)
        edges, touch_exterior = _region_edges_gpu(region, region_label, _border_regions(region, xp), xp)
        del region
    holes = _hole_voxels(edges, touch_exterior, region_label, region_size)
    wanted = _to_host(labels).astype(np.int64)
    extra = np.array([holes.get(int(lab), 0) for lab in wanted], dtype=np.float64)
    return volume + xp.asarray(extra)


def _border_regions(region: Any, xp: Any) -> np.ndarray:
    faces = [region[0], region[-1], region[:, 0], region[:, -1], region[:, :, 0], region[:, :, -1]]
    return _to_host(xp.unique(xp.concatenate([f.ravel() for f in faces])))


def _regions_numpy(masks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Region id per voxel: each 26-connected background component and label piece."""
    from scipy import ndimage

    full = np.ones((3, 3, 3), dtype=bool)
    region = np.zeros(masks.shape, dtype=np.int64)
    region_label = [0]  # region 0 is unused
    nxt = 1
    boxes = ndimage.find_objects(masks)
    for value, view in [(0, (slice(None),) * 3), *((i + 1, b) for i, b in enumerate(boxes) if b is not None)]:
        pieces, n = ndimage.label(masks[view] == value, full)
        if n:
            sub = region[view]
            sub[pieces > 0] = pieces[pieces > 0] + (nxt - 1)
            region_label += [value] * n
            nxt += n
    sizes = np.bincount(region.ravel(), minlength=nxt)
    return region, np.array(region_label, dtype=np.int64), sizes


def _region_edges_numpy(
    region: np.ndarray, region_label: np.ndarray, border: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Region pairs that touch, and regions touching exterior background.

    Exterior background (a background component on the volume border) is always connected
    to the border, so it is folded into the border node: a region touching it is marked in
    ``touch_exterior`` instead of contributing an edge.
    """
    exterior = np.zeros(len(region_label), dtype=bool)
    exterior[border] = region_label[border] == 0
    touch = np.zeros(len(region_label), dtype=bool)
    touch[border] = True
    pairs = []
    depth, height, width = region.shape
    for dz, dy, dx in _BACKWARD:
        src = region[max(-dz, 0) :, max(-dy, 0) : height + min(-dy, 0), max(-dx, 0) : width + min(-dx, 0)]
        dst = region[: depth + dz, max(dy, 0) : height + min(dy, 0), max(dx, 0) : width + min(dx, 0)]
        a, b = src.ravel(), dst.ravel()
        diff = a != b
        a, b = a[diff], b[diff]
        ea, eb = exterior[a], exterior[b]
        touch[b[ea & ~eb]] = True
        touch[a[eb & ~ea]] = True
        keep = ~ea & ~eb
        pairs.append(np.stack([np.minimum(a[keep], b[keep]), np.maximum(a[keep], b[keep])], axis=1))
    edges = np.unique(np.concatenate(pairs), axis=0) if pairs else np.empty((0, 2), dtype=np.int64)
    touch &= ~exterior
    return edges, touch


_UNION_FIND_KERNEL = r"""
__device__ __forceinline__ IDX find_root(IDX* p, IDX x) {
    IDX r = p[x];
    while (r != x) {
        IDX g = p[r];
        if (g != r) p[x] = g;  // path halving: only ever points x at an ancestor
        x = r;
        r = p[x];
    }
    return x;
}

__device__ __forceinline__ void unite(IDX* p, IDX a, IDX b) {
    while (true) {
        a = find_root(p, a);
        b = find_root(p, b);
        if (a == b) return;
        if (a < b) { IDX t = a; a = b; b = t; }
        IDX old = atomicCAS((ATOMIC*)(p + a), (ATOMIC)a, (ATOMIC)b);
        if (old == a) return;
    }
}

extern "C" __global__ void uf_init(IDX* p, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = (IDX)i;
}

extern "C" __global__ void uf_merge(const int* m, IDX* p, long long depth, long long height, long long width) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long plane = height * width;
    if (i >= depth * plane) return;
    long long z = i / plane, y = (i % plane) / width, x = i % width;
    int v = m[i];
    for (int dz = -1; dz <= 0; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                if (dz == 0 && (dy > 0 || (dy == 0 && dx >= 0))) continue;
                long long zz = z + dz, yy = y + dy, xx = x + dx;
                if (zz < 0 || yy < 0 || yy >= height || xx < 0 || xx >= width) continue;
                long long j = (zz * height + yy) * width + xx;
                if (m[j] == v) unite(p, (IDX)i, (IDX)j);
            }
}

// Read-only walk for the flatten pass. find_root's path halving writes p[] of OTHER
// voxels; here a thread could overwrite a voxel's final root with a stale ancestor after
// that voxel's own thread wrote it, leaving a non-root parent that the compaction then
// maps to the wrong region. Each thread must write only its own entry.
__device__ __forceinline__ IDX find_root_readonly(const IDX* p, IDX x) {
    IDX r = p[x];
    while (r != x) { x = r; r = p[x]; }
    return x;
}

extern "C" __global__ void uf_flatten(IDX* p, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = find_root_readonly(p, (IDX)i);
}

// root voxel index -> compact region id, by binary search in the sorted root list
extern "C" __global__ void uf_compact(IDX* p, const IDX* roots, long long n_roots, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    IDX r = p[i];
    long long lo = 0, hi = n_roots - 1;
    while (lo < hi) {
        long long mid = (lo + hi) / 2;
        if (roots[mid] < r) lo = mid + 1; else hi = mid;
    }
    p[i] = (IDX)lo;
}
"""

_EDGE_KERNEL = r"""
// Region adjacency over 26-connectivity. Exterior background regions fold into the
// border node: a region touching one is flagged; every other pair goes into an open
// addressing hash set of (min << 32 | max) keys. An insert that needs more than
// MAX_PROBES slots flags overflow, and every thread stops once it is flagged, so a table
// that is too small fails fast and the host retries with a larger one.
extern "C" __global__ void region_edges(const IDX* region, const unsigned char* exterior,
                                        unsigned char* touch, unsigned long long* table,
                                        unsigned long long mask, unsigned int* overflow,
                                        long long depth, long long height, long long width) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long plane = height * width;
    if (i >= depth * plane || *(volatile unsigned int*)overflow) return;
    long long z = i / plane, y = (i % plane) / width, x = i % width;
    IDX a = region[i];
    unsigned char ea = exterior[a];
    for (int dz = -1; dz <= 0; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                if (dz == 0 && (dy > 0 || (dy == 0 && dx >= 0))) continue;
                long long zz = z + dz, yy = y + dy, xx = x + dx;
                if (zz < 0 || yy < 0 || yy >= height || xx < 0 || xx >= width) continue;
                IDX b = region[(zz * height + yy) * width + xx];
                if (a == b) continue;
                unsigned char eb = exterior[b];
                if (ea && eb) continue;
                if (ea) { touch[b] = 1; continue; }
                if (eb) { touch[a] = 1; continue; }
                unsigned long long lo = a < b ? a : b, hi = a < b ? b : a;
                unsigned long long key = (lo << 32) | hi;
                // MurmurHash3 fmix64: every key bit reaches the low bits that index the
                // table, so pairs sharing one region do not all start at the same slot
                unsigned long long slot = key;
                slot ^= slot >> 33;
                slot *= 0xff51afd7ed558ccdULL;
                slot ^= slot >> 33;
                slot *= 0xc4ceb9fe1a85ec53ULL;
                slot ^= slot >> 33;
                slot &= mask;
                for (int probe = 0;; ++probe) {
                    unsigned long long prev = atomicCAS(table + slot, 0xFFFFFFFFFFFFFFFFULL, key);
                    if (prev == 0xFFFFFFFFFFFFFFFFULL || prev == key) break;
                    if (probe == MAX_PROBES || *(volatile unsigned int*)overflow) {
                        atomicExch(overflow, 1u);
                        return;
                    }
                    slot = (slot + 1) & mask;
                }
            }
}
"""


def _index_options(n: int, xp: Any) -> tuple[Any, tuple[str, ...]]:  # pragma: no cover - GPU only
    if n < 2**31:
        return xp.int32, ("-DIDX=int", "-DATOMIC=int")
    return xp.int64, ("-DIDX=long long", "-DATOMIC=unsigned long long")


def _regions_gpu(masks: Any, xp: Any) -> tuple[Any, np.ndarray, np.ndarray]:  # pragma: no cover - GPU only
    """GPU twin of ``_regions_numpy``: lock-free union-find over equal 26-neighbours."""
    m = xp.ascontiguousarray(masks, dtype=xp.int32)
    n = m.size
    dtype, opts = _index_options(n, xp)
    region = xp.empty(m.shape, dtype=dtype)
    depth, height, width = (np.int64(s) for s in m.shape)
    _launch(_kernel("uf_init", _UNION_FIND_KERNEL, xp, opts), n, (region, np.int64(n)))
    _launch(_kernel("uf_merge", _UNION_FIND_KERNEL, xp, opts), n, (m, region, depth, height, width))
    _launch(_kernel("uf_flatten", _UNION_FIND_KERNEL, xp, opts), n, (region, np.int64(n)))
    flat = region.ravel()
    is_root = xp.ElementwiseKernel("T p", "bool r", "r = p == (T)i", "uf_is_root")(flat)
    roots = xp.nonzero(is_root)[0].astype(dtype)
    del is_root
    region_label = _to_host(m.ravel()[roots]).astype(np.int64)
    _launch(_kernel("uf_compact", _UNION_FIND_KERNEL, xp, opts), n, (region, roots, np.int64(roots.size), np.int64(n)))
    sizes = _to_host(xp.bincount(flat, minlength=int(roots.size)))
    return region, region_label, sizes


def _region_edges_gpu(
    region: Any, region_label: np.ndarray, border: np.ndarray, xp: Any
) -> tuple[np.ndarray, np.ndarray]:  # pragma: no cover - GPU only
    n_regions = len(region_label)
    if n_regions >= 2**32:
        raise RuntimeError(f"{n_regions} regions exceed the 32-bit edge key; this volume has too many objects")
    exterior = np.zeros(n_regions, dtype=np.uint8)
    exterior[border] = region_label[border] == 0
    _, opts = _index_options(region.size, xp)
    fn = _kernel("region_edges", _EDGE_KERNEL, xp, (*opts, f"-DMAX_PROBES={_EDGE_MAX_PROBES}"))
    depth, height, width = (np.int64(s) for s in region.shape)
    # A region touches a handful of others, so this keeps the table mostly empty.
    capacity = 1 << max(int(_EDGE_SLOTS_PER_REGION * n_regions - 1).bit_length(), _EDGE_MIN_TABLE_BITS)
    while True:
        table = xp.full(capacity, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=xp.uint64)
        touch = xp.zeros(n_regions, dtype=xp.uint8)
        overflow = xp.zeros(1, dtype=xp.uint32)
        _launch(
            fn,
            region.size,
            (region, xp.asarray(exterior), touch, table, np.uint64(capacity - 1), overflow, depth, height, width),
        )
        if not int(overflow[0]):
            break
        capacity *= 4
        if capacity > 1 << _EDGE_MAX_TABLE_BITS:
            raise RuntimeError(
                f"region-edge hash table would exceed 2**{_EDGE_MAX_TABLE_BITS} slots for "
                f"{n_regions} regions; this mask has far more touching region pairs than expected"
            )
    keys = _to_host(table[table != np.uint64(0xFFFFFFFFFFFFFFFF)])
    edges = np.stack([(keys >> np.uint64(32)).astype(np.int64), (keys & np.uint64(0xFFFFFFFF)).astype(np.int64)], 1)
    touch = _to_host(touch).astype(bool)
    touch[border] = True
    touch &= exterior == 0
    return edges, touch


def _hole_voxels(
    edges: np.ndarray, touch_exterior: np.ndarray, region_label: np.ndarray, region_size: np.ndarray
) -> dict[int, int]:
    """Voxels each label encloses: the regions its pieces cut off from the volume border.

    The graph's nodes are the regions that are not exterior background, plus one border
    node joined to every region that touches the border or exterior background. A label in
    one piece encloses exactly what that node's removal cuts off -- articulation points of
    a DFS from the border node, with the cut-off subtrees summed. A label in several pieces
    is checked directly by a search that skips all of its pieces.
    """
    n = len(region_label)
    root = n
    outer = np.flatnonzero(touch_exterior)
    to_root = np.full(len(outer), root)
    src = np.concatenate([edges[:, 0], edges[:, 1], outer, to_root])
    dst = np.concatenate([edges[:, 1], edges[:, 0], to_root, outer])
    # tocsr sums duplicates, so each neighbour appears once (a repeated parent edge would
    # read as a back edge and hide an articulation point)
    graph = coo_matrix((np.ones(len(src), dtype=np.int8), (src, dst)), shape=(n + 1, n + 1)).tocsr()
    indptr, indices = graph.indptr, graph.indices

    piece_counts = np.bincount(region_label[region_label > 0])
    holes: dict[int, int] = {}

    # Iterative Tarjan from the border node.
    disc = np.full(n + 1, -1, dtype=np.int64)
    low = np.zeros(n + 1, dtype=np.int64)
    subtree = np.zeros(n + 1, dtype=np.int64)  # voxels in each DFS subtree
    size = np.append(region_size[:n].astype(np.int64), 0)
    disc[root] = low[root] = 0
    counter = 1
    stack = [(root, -1, indptr[root])]
    while stack:
        v, parent, ptr = stack[-1]
        if ptr < indptr[v + 1]:
            stack[-1] = (v, parent, ptr + 1)
            w = indices[ptr]
            if w == parent:
                continue
            if disc[w] < 0:
                disc[w] = low[w] = counter
                counter += 1
                stack.append((w, v, indptr[w]))
            else:
                low[v] = min(low[v], disc[w])
            continue
        stack.pop()
        subtree[v] += size[v]
        if parent < 0:
            continue
        low[parent] = min(low[parent], low[v])
        subtree[parent] += subtree[v]
        if parent == root:
            continue
        lab = int(region_label[parent])
        if lab > 0 and piece_counts[lab] == 1 and low[v] >= disc[parent]:
            holes[lab] = holes.get(lab, 0) + int(subtree[v])

    # A label in several pieces: drop the edges of all its pieces and see what the border
    # node still reaches. Exterior background regions are not graph nodes (no edges), so
    # only regions the DFS reached can be cut off.
    multi = np.flatnonzero(piece_counts > 1)
    if len(multi):
        in_graph = disc >= 0
        node_label = np.append(region_label[:n], 0)
        src_all, dst_all = np.repeat(np.arange(n + 1), np.diff(indptr)), indices
        for multi_label in multi:
            keep = (node_label[src_all] != multi_label) & (node_label[dst_all] != multi_label)
            sub = coo_matrix((np.ones(int(keep.sum()), np.int8), (src_all[keep], dst_all[keep])), shape=(n + 1, n + 1))
            _, comp = connected_components(sub, directed=False)
            cut = in_graph & (comp != comp[root]) & (node_label != multi_label)
            hole = int(size[cut].sum())
            if hole:
                holes[int(multi_label)] = hole
    return holes


def _to_host(a: Any) -> np.ndarray:
    get = getattr(a, "get", None)
    return get() if callable(get) and "cupy" in type(a).__module__ else np.asarray(a)
