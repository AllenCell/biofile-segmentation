"""
GPU-accelerated Object Intensity Distribution Measurements.

This module provides CuPy-based GPU acceleration for:
- Radial distribution of intensity (2D and 3D)
- Radial Zernike features, in two dimensionality-specific flavours:

  * **2D** -- the ``cp_measure``/``centrosome`` ``(n, m)`` magnitude and phase
    columns, reproduced bit-for-bit (see ``_radial_zernikes_2d``).
  * **3D** -- Canterakis 3D Zernike moments over the unit *ball*, reported as
    the rotation-invariant descriptors ``F_{nl}`` in their own ``(n, l)``
    columns (see ``_radial_zernikes_3d``).

The two feature sets are genuinely different -- different index meaning,
different count, different names -- so a 3D value is never written into a
column named for a 2D one.

Backend agreement
-----------------
Both dimensionalities run one implementation over ``xp``, so a result must not
depend on whether a GPU was present. Two CuPy behaviours make that a claim to
test rather than assume, and both are load-bearing here:

* ``x ** 2`` and ``x ** 3`` are CUDA ``pow()`` calls, accurate to a couple of
  ulps but **not** exact, where NumPy turns an integer exponent into a
  multiplication. Every squared distance therefore goes through
  ``_squared_norm``; see it for the measurement and for why two ulps changed
  magnitudes by 1.4% and phases by pi.
* ``numpy.argsort`` defaults to an unstable introsort and ``cupy.argsort`` is
  stable, so ``_labelled_voxels`` asks for ``kind="stable"`` explicitly.
"""

import itertools
import math

import numpy as np
from scipy import ndimage as np_ndimage
from scipy import sparse as np_sparse

from .backend import (
    GPU_AVAILABLE,
    ensure_numpy,
    to_cpu,
    to_gpu,
)

if GPU_AVAILABLE:
    import cupy as cp
    from cupyx.scipy import ndimage as cp_ndimage
    from cupyx.scipy import sparse as cp_sparse

    # Import constants from original module
from cp_measure.core.measureobjectintensitydistribution import (
    M_CATEGORY,
    MF_FRAC_AT_D,
    MF_MEAN_FRAC,
    MF_RADIAL_CV,
    OF_FRAC_AT_D,
    OF_MEAN_FRAC,
    OF_RADIAL_CV,
)

_EPS = float(np.finfo(float).eps)
_TINY = float(np.finfo(float).tiny)

# Peak bytes the per-chunk basis scratch may occupy. The basis is (voxels in
# chunk) x (number of basis functions), so a whole lattice volume cannot be
# materialised at once -- 1e8 foreground voxels x 125 3D basis functions would
# be 200 GB. Chunking bounds it while keeping every operation batched.
_BASIS_CHUNK_BYTES = 256 * 1024**2


def _labelled_voxels(labels, xp):
    """Every labelled voxel's coordinates and intensity index, grouped by label.

    Returns ``(unique_labels, starts, coords, flat)``: the positive label values,
    the ``(J + 1,)`` offsets of each label's block, the ``(M, ndim)`` float64
    voxel coordinates and the flat indices needed to gather intensities.

    Sorting by label once is what lets every later reduction be a batched
    segment sum: a chunk of consecutive voxels then covers a consecutive range
    of labels, so the per-chunk contraction is a CSR row layout (one sparse
    matmul over all objects at once) instead of a per-object mask.

    The sort is ``kind="stable"`` because the order *within* a label is not an
    implementation detail: it decides which candidate point the enclosing-circle
    search starts from, and hence which of several cocircular support points the
    final radius is measured from. ``numpy.argsort`` defaults to an unstable
    introsort while ``cupy.argsort`` is stable, so leaving it to the default made
    the two backends walk different exchange sequences on 100% of objects and
    land on visibly different circles on some of them.
    """
    unique_labels = xp.unique(labels)
    unique_labels = unique_labels[unique_labels > 0]
    n_labels = int(unique_labels.size)
    if n_labels == 0:
        # cupy.bincount raises on an empty input ("zero-size array to reduction
        # operation CUPY_CUB_MAX") where numpy.bincount returns an empty array,
        # so an image with no objects has to short-circuit before it.
        return (
            unique_labels,
            xp.zeros(1, dtype=xp.int64),
            xp.zeros((0, labels.ndim), dtype=xp.float64),
            xp.zeros(0, dtype=xp.int64),
        )

    flat = xp.flatnonzero(labels > 0)
    lab = xp.searchsorted(unique_labels, labels.ravel()[flat])
    order = xp.argsort(lab, kind="stable")
    flat = flat[order]
    lab = lab[order]

    coords = xp.stack(xp.unravel_index(flat, labels.shape), axis=-1).astype(xp.float64)
    counts = xp.bincount(lab, minlength=n_labels)
    starts = xp.concatenate([xp.zeros(1, dtype=counts.dtype), xp.cumsum(counts)])
    return unique_labels, starts, coords, flat


def _segment_matrix(weights, starts, begin, end, n_labels, xp, sparse):
    """Sparse ``(J, chunk)`` operator whose row ``j`` sums voxel ``j``'s slice.

    ``starts`` are label offsets into the label-sorted voxel list, so clipping
    them into the chunk window yields a valid CSR ``indptr`` directly -- no
    scatter, no atomics. Multiplying it by a ``(chunk, T)`` basis block
    contracts every object against every basis function in one call.
    """
    width = end - begin
    indptr = xp.clip(starts - begin, 0, width).astype(xp.int32)
    indices = xp.arange(width, dtype=xp.int32)
    return sparse.csr_matrix((weights, indices, indptr), shape=(n_labels, width))


def _chunk_bounds(n_voxels: int, columns_per_voxel: int):
    """Chunk the voxel list so the scratch basis stays inside the byte budget."""
    per_voxel = max(1, columns_per_voxel) * 8
    width = max(1, int(_BASIS_CHUNK_BYTES // per_voxel))
    return [(start, min(start + width, n_voxels)) for start in range(0, n_voxels, width)]


def _neighbour_offsets(ndim: int) -> list[tuple[tuple[int, ...], float]]:
    """Every 3**ndim-1 neighbour offset with its Euclidean step cost.

    8-connected in 2D, 26-connected in 3D. Together with ``_geodesic_distance``
    this reproduces ``centrosome.propagate.propagate(zeros, seeds, mask, 1)``,
    which -- measured against the installed build -- is exactly the 8-connected
    chamfer geodesic distance (step costs 1 and sqrt(2)), *not* the Euclidean
    distance the previous GPU implementation used.
    """
    offsets = []
    for offset in itertools.product((-1, 0, 1), repeat=ndim):
        if any(offset):
            offsets.append((offset, math.sqrt(sum(o * o for o in offset))))
    return offsets


def _geodesic_distance(mask, centre: tuple[int, ...], xp):
    """Chamfer geodesic distance from ``centre``, travelling only inside ``mask``.

    Iterated min-plus relaxation to a fixed point (Bellman-Ford): each sweep
    applies every neighbour offset, so after k sweeps the array holds the
    shortest path using at most k hops. Voxels the centre cannot reach without
    leaving the mask keep ``inf`` -- the reference excludes those from
    ``good_mask`` in exactly the same way.
    """
    inf = xp.asarray(np.inf, dtype=xp.float64)
    dist = xp.full(mask.shape, np.inf, dtype=xp.float64)
    dist[centre] = 0.0

    offsets = _neighbour_offsets(mask.ndim)
    slices: list[tuple[tuple[slice, ...], tuple[slice, ...], float]] = []
    for offset, cost in offsets:
        dst: list[slice] = []
        src: list[slice] = []
        for size, step in zip(mask.shape, offset, strict=True):
            dst.append(slice(max(step, 0), size + min(step, 0)))
            src.append(slice(max(-step, 0), size - max(step, 0)))
        slices.append((tuple(dst), tuple(src), cost))

    for _ in range(int(mask.size) + 1):
        previous = dist.copy()
        # dst_sl/src_sl: `dst` and `src` are LISTS in the builder loop above,
        # while these are the tuples it stored.
        for dst_sl, src_sl, cost in slices:
            target = dist[dst_sl]
            # ``target`` is inf outside the mask and stays inf, so the object
            # can never be entered or crossed through background.
            candidate = xp.where(mask[dst_sl], dist[src_sl] + cost, inf)
            xp.minimum(target, candidate, out=target)
        if bool((dist == previous).all()):
            return dist

    raise RuntimeError(  # pragma: no cover - unreachable, bound is #voxels hops
        "geodesic distance relaxation failed to converge"
    )


def _sector_index(centre: tuple[int, ...], shape: tuple[int, ...], xp):
    """Anisotropy sectors: the 2D 8-wedge construction lifted to nD.

    ``cp_measure`` splits each object into 8 wedges by ``(di > 0)``, ``(dj > 0)``
    and ``(|di| > |dj|)`` -- i.e. by every coordinate axis plane and every
    ``|d_a| = |d_b|`` diagonal plane through the centre -- and takes the CV of
    the wedge means within each ring.

    Lifting that same construction to nD gives ``ndim`` sign bits plus
    ``ndim*(ndim-1)/2`` magnitude-comparison bits: 8 sectors in 2D (identical to
    the reference), 64 in 3D of which 48 are geometrically reachable. On a
    single-plane ``(1, Y, X)`` volume every dz is 0, which collapses the 3D
    construction back onto exactly the reference's 8 wedges -- so this is a
    generalisation of the reference, not a substitute for it.

    Like the reference, the comparisons are strict, so voxels sitting exactly on
    a ``|d_a| = |d_b|`` diagonal fall on one fixed side. That makes RadialCV
    slightly orientation-dependent; the 2D reference has the identical property
    (measured: 3e-4 change under transposition of a disc).
    """
    ndim = len(shape)
    deltas = [xp.arange(size, dtype=xp.int64) - centre[axis] for axis, size in enumerate(shape)]
    deltas = [d.reshape((-1,) + (1,) * (ndim - axis - 1)) for axis, d in enumerate(deltas)]

    sector = xp.zeros(shape, dtype=xp.int32)
    for axis in range(ndim):
        sector = sector + ((deltas[axis] > 0).astype(xp.int32) << axis)
    bit = ndim
    for a in range(ndim):
        for b in range(a + 1, ndim):
            sector = sector + ((abs(deltas[a]) > abs(deltas[b])).astype(xp.int32) << bit)
            bit += 1
    return sector


def _masked_cv(deviation: float, mean: float) -> float:
    """``deviation / mean`` with ``numpy.ma``'s divide-by-near-zero behaviour.

    The reference takes the CV of a *masked* array, and ``numpy.ma`` does not
    produce inf or nan when the denominator vanishes: its domained division
    masks any element where ``|numerator| * tiny >= |denominator|`` and fills it
    with the numerator. So a shell whose voxels are all zero -- or whose signed
    intensities cancel -- gets ``std`` rather than ``0/0``. Reproduced here
    because dividing directly would emit nan/inf where ``cp_measure`` emits a
    finite number (measured: 0.0 and 1.0 respectively on a plain disc).
    """
    if abs(deviation) * _TINY >= abs(mean):
        return deviation
    return deviation / mean


def _label_boxes(labels, unique_labels, xp) -> list[tuple[slice, ...]]:
    """Each label's bounding box, grown by one voxel and clipped to the array.

    The grown box is what makes the cropped distance transform identical to the
    whole-image one: every voxel just outside a label's tight bounding box is by
    definition not that label, hence background for the edge distance, so the
    nearest background voxel is always inside the grown box. Growing must be
    *clipped* rather than padded -- padding a ``(1, Y, X)`` volume in Z would
    invent background planes above and below and cap every edge distance at 1.

    All boxes come from one pass over the foreground (per-label coordinate min/max)
    instead of a full-volume ``labels == label`` and ``any()`` per object.
    """
    n = int(unique_labels.size)
    flat = xp.flatnonzero(labels.ravel() > 0)
    which = xp.searchsorted(unique_labels, labels.ravel()[flat])
    lows, highs = [], []
    for coord in xp.unravel_index(flat, labels.shape):
        lo = xp.full(n, np.iinfo(np.int64).max, dtype=xp.int64)
        hi = xp.full(n, -1, dtype=xp.int64)
        xp.minimum.at(lo, which, coord.astype(xp.int64))
        xp.maximum.at(hi, which, coord.astype(xp.int64))
        lows.append(to_cpu(lo))
        highs.append(to_cpu(hi))
    return [
        tuple(
            slice(max(int(lows[axis][i]) - 1, 0), min(int(highs[axis][i]) + 2, labels.shape[axis]))
            for axis in range(labels.ndim)
        )
        for i in range(n)
    ]


def _radial_distribution_nd(labels, pixels, scaled, bin_count, maximum_radius, xp, ndimage):
    """``cp_measure.get_radial_distribution`` generalised from 2D to nD.

    Same algorithm, same order of operations, same constants as the reference:
    the object centre is the voxel farthest from the edge, the radial coordinate
    is the *geodesic* distance from that centre normalised by
    ``d_from_centre / (d_from_centre + d_to_edge + 0.001)``, and the three
    features are the per-shell intensity fraction, that fraction over the
    per-shell voxel fraction, and the CV of the sector means within each shell.

    Verified against the reference on 2D input: given the reference's own centre,
    every feature agrees to 1.1e-16 across discs, ellipses, L-shapes, notched
    non-convex shapes and touching object pairs, for both ``scaled`` modes.

    The one deliberate deviation is the centre when the edge distance has a
    plateau (e.g. a rectangle, whose maximum runs along a ridge). The reference
    takes ``scipy.ndimage.maximum_position``, whose tie-break is unspecified and
    is not even self-consistent -- on the same object it returns row 12 for a
    scalar index and row 16 for a list index. This takes the first maximum in C
    order, which is deterministic and matches scipy's scalar-index result.
    """
    if labels.dtype == bool:
        labels = labels.astype(np.int32)

    unique_labels = xp.unique(labels)
    unique_labels = unique_labels[unique_labels > 0]
    nobjects = int(unique_labels.size)
    if nobjects == 0:
        return {}

    nbins = bin_count + 1
    ndim = labels.ndim
    nsectors = 1 << (ndim + ndim * (ndim - 1) // 2)

    fraction_at_distance = np.zeros((nobjects, nbins), dtype=np.float64)
    mean_pixel_fraction = np.zeros((nobjects, nbins), dtype=np.float64)
    radial_cv = np.zeros((nobjects, nbins), dtype=np.float64)

    boxes = _label_boxes(labels, unique_labels, xp)
    for index in range(nobjects):
        box = boxes[index]
        obj = labels[box] == unique_labels[index]
        obj_pixels = pixels[box]

        # Edge distance: everything that is not this label counts as background,
        # which is what the reference's per-colour-group transform amounts to.
        d_to_edge = ndimage.distance_transform_edt(obj)

        flat = int(xp.argmax(xp.where(obj, d_to_edge, xp.asarray(-1.0, dtype=d_to_edge.dtype))))
        centre = np.unravel_index(flat, obj.shape)

        d_from_centre = _geodesic_distance(obj, centre, xp)
        good = obj & xp.isfinite(d_from_centre)
        if not bool(good.any()):
            continue

        # Unreachable voxels hold inf; zero them before dividing so inf/inf never
        # arises. They are excluded by ``good`` either way.
        reachable = xp.where(good, d_from_centre, 0.0)
        if scaled:
            total_distance = reachable + d_to_edge
            normalized_distance = reachable / (total_distance + 0.001)
        else:
            normalized_distance = reachable / maximum_radius
        normalized_distance = xp.where(good, normalized_distance, 0.0)

        bin_indexes = normalized_distance.astype(xp.float64) * bin_count
        bin_indexes = bin_indexes.astype(xp.int32)
        bin_indexes = xp.where(bin_indexes > bin_count, bin_count, bin_indexes)

        good_bins = bin_indexes[good]
        good_pixels = obj_pixels[good].astype(xp.float64)

        histogram = xp.bincount(good_bins, weights=good_pixels, minlength=nbins)[:nbins]
        number_at_distance = xp.bincount(good_bins, minlength=nbins)[:nbins].astype(xp.float64)

        frac_d = histogram / histogram.sum()
        frac_bin = number_at_distance / number_at_distance.sum()
        fraction_at_distance[index] = to_cpu(frac_d)
        mean_pixel_fraction[index] = to_cpu(frac_d / (frac_bin + _EPS))

        good_sectors = _sector_index(centre, obj.shape, xp)[good]
        for b in range(nbins):
            in_bin = good_bins == b
            if not bool(in_bin.any()):
                continue
            sector_sum = xp.bincount(good_sectors[in_bin], weights=good_pixels[in_bin], minlength=nsectors)
            sector_count = xp.bincount(good_sectors[in_bin], minlength=nsectors).astype(xp.float64)
            # Empty sectors are dropped rather than counted as zero, matching the
            # reference's masked array over its 8 wedges.
            occupied = sector_count > 0
            sector_means = sector_sum[occupied] / sector_count[occupied]
            radial_cv[index, b] = _masked_cv(float(xp.std(sector_means)), float(xp.mean(sector_means)))

    results = {}
    for b in range(bin_count + (0 if scaled else 1)):
        for values, feature, overflow_feature in (
            (fraction_at_distance, MF_FRAC_AT_D, OF_FRAC_AT_D),
            (mean_pixel_fraction, MF_MEAN_FRAC, OF_MEAN_FRAC),
            (radial_cv, MF_RADIAL_CV, OF_RADIAL_CV),
        ):
            name = overflow_feature if b == bin_count else feature % (b + 1, bin_count)
            results[name] = values[:, b]
    return results


def get_radial_distribution_gpu(
    labels: np.ndarray,
    pixels: np.ndarray,
    scaled: bool = True,
    bin_count: int = 4,
    maximum_radius: int = 100,
    use_gpu: bool | None = None,
) -> dict[str, np.ndarray]:
    """
    GPU-accelerated radial distribution measurements (2D and 3D).

    Parameters
    ----------
    labels : numpy.ndarray
        Labeled regions, ``(Y, X)`` or ``(Z, Y, X)``
    pixels : numpy.ndarray
        Intensity image
    scaled : bool
        Whether to scale bins by object size
    bin_count : int
        Number of radial bins
    maximum_radius : int
        Maximum radius for unscaled bins
    use_gpu : bool, optional
        Force GPU mode

    Returns
    -------
    dict
        Dictionary of radial distribution measurements

    Notes
    -----
    Distances are in voxels, isotropically, exactly as in the 2D reference.
    Anisotropic Z sampling is *not* corrected for: with a coarse Z step the
    shells are ellipsoidal in physical space rather than spherical.

    Both backends and both dimensionalities run the same implementation, so a
    result never depends on whether a GPU happened to be present. Delegating 2D
    CPU calls to ``cp_measure`` instead would reintroduce that split: the two
    disagree by up to 0.2 on objects whose centre is a plateau, because the
    upstream tie-break is scipy-implementation-defined (see
    ``_radial_distribution_nd``). Upstream also raises ``IndexError`` on
    non-contiguous label ids such as ``{1, 5, 9}``, which this handles.
    """
    if labels.ndim not in (2, 3):
        raise NotImplementedError(
            f"radial_distribution supports 2D and 3D masks but got a {labels.ndim}D mask of shape "
            f"{labels.shape}. A 4D array in this pipeline is time or channels, not a fourth "
            f"spatial axis, so a 4D radial distribution would be meaningless -- call it per "
            f"timepoint/channel instead."
        )

    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    if not use_gpu:
        return _radial_distribution_nd(
            to_cpu(labels), to_cpu(pixels), scaled, bin_count, maximum_radius, np, np_ndimage
        )

    return _radial_distribution_nd(to_gpu(labels), to_gpu(pixels), scaled, bin_count, maximum_radius, cp, cp_ndimage)


def _zernike_indexes(zernike_degree: int) -> list[tuple[int, int]]:
    """The ``(n, m)`` index pairs, in ``centrosome``'s order.

    ``centrosome.zernike.get_zernike_indexes(limit)`` yields every ``n < limit``
    with ``m`` stepping from ``n % 2`` to ``n``; ``cp_measure`` calls it with
    ``limit = zernike_degree + 1``.
    """
    return [(n, m) for n in range(zernike_degree + 1) for m in range(n % 2, n + 1, 2)]


def _zernike_lut(indexes: list[tuple[int, int]]) -> np.ndarray:
    """``centrosome``'s radial-polynomial coefficients, front-padded for Horner.

    ``construct_zernike_lookuptable`` builds its factorials from a float64
    running product and divides by the product of three table entries in a
    single expression; both are reproduced literally, because the parity target
    is the reference's arithmetic rather than the mathematically ideal
    coefficient.

    The table is returned as ``(kmax + 1, T)`` with each column shifted to the
    END, so one ``kmax + 1``-step Horner loop evaluates every index at once: the
    leading zeros keep the accumulator at 0 until that column's real
    coefficients begin (``0 * r2 + 0 == 0`` exactly), which is bit-identical to
    running each index's own shorter loop.
    """
    n_max = max(n for n, _ in indexes)
    factorial = np.ones((1 + n_max,), dtype=float)
    factorial[1:] = np.cumprod(np.arange(1, 1 + n_max, dtype=float))
    k_max = max((n - m) // 2 for n, m in indexes)
    lut = np.zeros((k_max + 1, len(indexes)), dtype=float)
    for column, (n, m) in enumerate(indexes):
        alternating = 1
        n_plus = (n + m) // 2
        n_minus = (n - m) // 2
        for k in range(n_minus + 1):
            lut[k_max - n_minus + k, column] = (
                alternating * factorial[n - k] / (factorial[k] * factorial[n_plus - k] * factorial[n_minus - k])
            )
            alternating = -alternating
    return lut


def _run_end_candidates(labels, xp):
    """Voxels that begin or end a run of their label along the last axis.

    The minimum enclosing circle depends only on the convex hull, and a pixel
    strictly between its row's first and last pixel lies on the segment joining
    them, so dropping it cannot move the hull. Run ends are a superset of each
    row's first and last pixel and cost two shifted comparisons, which keeps the
    enclosing-circle search on O(perimeter) points instead of O(area).
    """
    opens = xp.empty(labels.shape, dtype=bool)
    opens[..., 0] = True
    opens[..., 1:] = labels[..., 1:] != labels[..., :-1]
    closes = xp.empty(labels.shape, dtype=bool)
    closes[..., -1] = True
    closes[..., :-1] = labels[..., :-1] != labels[..., 1:]
    return (labels > 0) & (opens | closes)


def _squared_norm(vectors, xp):
    """``(vectors ** 2).sum(-1)`` -- but with a squaring that is exact on both backends.

    ``x ** 2`` is *not* bit-identical between NumPy and CuPy. NumPy special-cases
    the integer exponent into a multiplication; CuPy routes it through the CUDA
    ``pow()``, which is an exp/log evaluation accurate to a couple of ulps but not
    exact. Measured: ``(-591.0) ** 2`` is 349281 on NumPy and 349280.99999999994
    on CuPy, and 24579 of 400000 random integer coordinates differ.

    That matters here rather than being a curiosity, because the enclosing-circle
    geometry is only exact while squared *integer* pixel coordinates stay
    integers: the circumcentre is then a ratio of exactly representable sums and
    is correctly rounded. Two ulps of slop in the squares put the GPU on a
    different exchange sequence from the CPU and, on real multi-object images,
    a different circle -- which propagated into magnitudes 2.2% apart (relative
    to the object's own ``Magnitude_0_0``, on a third of the objects) and phases
    a full pi apart. ``xp.square`` (equivalently ``x * x``) is exact and
    bit-identical on both backends, so every squared distance in this module goes
    through here.
    """
    return xp.square(vectors).sum(-1)


def _pad_by_label(values, starts, begin, end, xp):
    """Regroup labels ``[begin, end)`` of a label-sorted value list into a padded block.

    ``values`` is the ``(M, D)`` list sorted by label and ``starts`` its ``(J + 1,)``
    label offsets, the same layout ``_segment_matrix`` consumes. Returns the
    ``(end - begin, C, D)`` block and a ``(end - begin, C)`` mask of its real
    entries.

    The padding is what turns "per object" into "one axis": every later
    enclosing-circle step is a reduction over axis 1 covering all objects at
    once, with ``valid`` masking the padding.

    Taking a label *window* rather than the whole image is what bounds the
    allocation: the block is ``(labels in window) x (widest object) x D``, which
    has no a-priori size limit, so the caller splits the label range to keep it
    inside ``_BASIS_CHUNK_BYTES`` exactly as ``_chunk_bounds`` does for the
    Zernike basis.
    """
    counts = xp.diff(starts[begin : end + 1])
    width = max(int(counts.max()), 1)
    owner = xp.repeat(xp.arange(counts.size), counts)
    rank = xp.arange(int(counts.sum())) - xp.repeat(starts[begin:end] - starts[begin], counts)
    padded = xp.zeros((counts.size, width, values.shape[1]), dtype=values.dtype)
    padded[owner, rank] = values[starts[begin] : starts[end]]
    valid = xp.zeros((counts.size, width), dtype=bool)
    valid[owner, rank] = True
    return padded, valid


def _label_chunk_bounds(n_labels: int, width: int, columns: int):
    """Split the label range so one padded ``(chunk, width, columns)`` block fits the budget."""
    per_label = max(1, width * columns) * 8
    step = max(1, int(_BASIS_CHUNK_BYTES // per_label))
    return [(start, min(start + step, n_labels)) for start in range(0, n_labels, step)]


def _circumcircle(s0, s1, vertex, xp):
    """Circumcentre and radius of three points, in ``centrosome``'s expression order.

    Kept literally identical to ``minimum_enclosing_circle``'s three-point block:
    on integer pixel coordinates every product and sum below is exactly
    representable in float64, so the single division is correctly rounded and the
    result does not depend on which of the three points is passed as which
    argument (measured: bit-identical across all 6 permutations of 2979 random
    integer triples). Collinear triples get an infinite radius so they lose the
    ``argmin`` in ``_smallest_circle_of_four``.
    """
    y, x = 0, 1
    determinant = 2 * (
        s0[:, x] * (s1[:, y] - vertex[:, y])
        + s1[:, x] * (vertex[:, y] - s0[:, y])
        + vertex[:, x] * (s0[:, y] - s1[:, y])
    )
    safe = xp.where(determinant == 0, 1.0, determinant)
    square0 = _squared_norm(s0, xp)
    square1 = _squared_norm(s1, xp)
    square_v = _squared_norm(vertex, xp)
    centre_x = (
        square0 * (s1[:, y] - vertex[:, y]) + square1 * (vertex[:, y] - s0[:, y]) + square_v * (s0[:, y] - s1[:, y])
    ) / safe
    centre_y = (
        square0 * (vertex[:, x] - s1[:, x]) + square1 * (s0[:, x] - vertex[:, x]) + square_v * (s1[:, x] - s0[:, x])
    ) / safe
    centre = xp.stack([centre_y, centre_x], axis=-1)
    radius = xp.where(determinant == 0, np.inf, xp.sqrt(_squared_norm(s0 - centre, xp)))
    return centre, radius


# The minimum enclosing circle of a point set is determined by two or three of
# its points, so the smallest circle of four points is one of these ten.
_QUAD_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_QUAD_TRIPLES = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
_QUAD_SUPPORT = np.array([(i, j, j) for i, j in _QUAD_PAIRS] + list(_QUAD_TRIPLES), dtype=np.int64)


def _smallest_circle_of_four(quad, xp):
    """Exact smallest enclosing circle of four (possibly repeated) points.

    Enumerates the six diametral circles and four circumcircles and keeps the
    smallest that contains all four. Returns the centre, the radius, and the
    three points that determine it (a diametral circle repeats one), so the
    caller can carry the support set forward.

    Both formulas are ``centrosome``'s, and on integer pixel coordinates they are
    exact, so the circle this returns for a given support set is bit-identical to
    the one the reference returns for the same support set.
    """
    rows = xp.arange(quad.shape[0])
    centres = []
    radii = []
    for i, j in _QUAD_PAIRS:
        centres.append((quad[:, i] + quad[:, j]) / 2)
        radii.append(xp.sqrt(_squared_norm(quad[:, i] - quad[:, j], xp)) / 2)
    for i, j, k in _QUAD_TRIPLES:
        centre, radius = _circumcircle(quad[:, i], quad[:, j], quad[:, k], xp)
        centres.append(centre)
        radii.append(radius)
    centres = xp.stack(centres, axis=1)
    radii = xp.stack(radii, axis=1)

    spread = _squared_norm(quad[:, None, :, :] - centres[:, :, None, :], xp)
    # A support point's own distance round-trips through a sqrt and a division,
    # so compare against the radius with a few ulps of slack rather than exactly.
    encloses = (spread <= xp.square(radii)[:, :, None] * (1.0 + 1e-12) + 1e-9).all(-1)
    ranked = xp.where(encloses, radii, np.inf)
    best = xp.argmin(ranked, axis=1)
    support = quad[rows[:, None], xp.asarray(_QUAD_SUPPORT)[best]]
    return centres[rows, best], radii[rows, best], support


def _minimum_enclosing_circle(points, starts, xp):
    """Exact minimum enclosing circle of each label's points, batched over labels.

    ``points`` is the ``(M, 2)`` candidate list sorted by label and ``starts`` its
    ``(J + 1,)`` label offsets; returns ``(J, 2)`` centres and ``(J,)`` radii. The
    label range is split into windows that `_pad_by_label` can materialise inside
    the byte budget, so a label image with very many or very wide objects cannot
    blow up memory; on anything nucleus-shaped there is exactly one window.

    This is the disk ``cp_measure`` inscribes each object in before evaluating
    the Zernikes, via ``centrosome.cpmorphology.minimum_enclosing_circle``.

    The algorithm is basis exchange: hold a support set of at most three points,
    take its smallest enclosing circle, and while some point lies outside, fold
    the farthest such point into the support set. It is exact, and the proof is
    two lines: the smallest circle of a subset can never be larger than the
    smallest circle of the whole set, so once a subset's circle also encloses
    everything the two must coincide; and each exchange strictly grows the
    radius (the added point was strictly outside), so no support set can recur
    and the loop terminates.

    That reasoning is worth stating because the textbook alternative is not
    obviously safe. Chrystal's angle-sweep -- the algorithm centrosome itself
    runs -- accepts the circumcircle of the minimum-angle vertex, which is only
    the answer while every point stays on one side of the current chord.
    centrosome gets that by seeding with a convex-hull *edge*; seeded with an
    arbitrary pair it returns circles that do not enclose the object (measured:
    26 of 140 test shapes, radius short by up to 3.1 px on a plain disc).

    The **centre** agrees with centrosome bit-for-bit (measured: 358/358
    nucleus-sized objects and 160/160 adversarial shapes). It has to: the circle
    is unique, so both implementations land on the same support points, and the
    closing formulas are exact on integer pixel coordinates.

    The **radius** agrees bit-for-bit on most objects (measured: 66% over 389
    nucleus-sized objects) and to within **28 ulps** -- 6.2e-15 relative, mean
    2.3 ulps -- on the rest. An earlier revision of this docstring said "1-3
    ulps", which was measured on a handful of small shapes and understated it by
    an order of magnitude. The gap is not closeable from here -- see
    ``_radial_zernikes_2d`` for why it is visible at all.
    centrosome measures the radius from whichever of the cocircular support
    points its iteration happens to be holding, and that point is not determined
    by the circle: over 358 objects its radius is always ``|p - centre|`` for
    *some* support point (358/358) but matches no rule for *which* -- the
    largest 76%, the smallest 73%, the most common 77%, the first in centrosome's
    own convex-hull order 69%. Reproducing it needs centrosome's hull ordering
    and angle sweep replayed step for step, not a better enclosing-circle
    algorithm.

    Every step is batched -- each iteration is one reduction over the padded
    point axis for all objects at once, never a loop over objects. It also
    converges in a handful of passes rather than one per hull vertex.

    Every squared distance goes through ``_squared_norm``: with ``x ** 2`` the
    exchange sequence is not the same on both backends (see that function), and
    the circle it lands on is then not the same either.
    """
    n_labels = int(starts.size) - 1
    max_width = max(int(xp.diff(starts).max()), 1)
    centres, radii = [], []
    for begin, end in _label_chunk_bounds(n_labels, max_width, points.shape[1]):
        block, valid = _pad_by_label(points, starts, begin, end, xp)
        chunk_centre, chunk_radius = _exchange_to_enclosing_circle(block, valid, xp)
        centres.append(chunk_centre)
        radii.append(chunk_radius)
    return xp.concatenate(centres), xp.concatenate(radii)


def _exchange_to_enclosing_circle(points, valid, xp):
    """The basis-exchange loop itself, on one padded ``(J, C, 2)`` block."""
    n_labels, width = points.shape[0], points.shape[1]
    rows = xp.arange(n_labels)

    first = points[rows, xp.argmax(valid, axis=1)]
    spread = xp.where(valid, _squared_norm(points - first[:, None, :], xp), -1.0)
    far = points[rows, xp.argmax(spread, axis=1)]
    support = xp.stack([first, far, far], axis=1)
    # A single-candidate label collapses `far` onto `first`, giving the
    # centre-at-the-point, radius-0 circle centrosome returns for one hull point.
    centre = (first + far) / 2
    radius = xp.sqrt(_squared_norm(first - far, xp)) / 2

    settled = xp.zeros(n_labels, dtype=bool)
    for _ in range(4 * width + 16):
        distance = xp.where(valid, _squared_norm(points - centre[:, None, :], xp), -1.0)
        worst = xp.argmax(distance, axis=1)
        outside = (distance[rows, worst] > radius * radius) & ~settled
        if not bool(outside.any()):
            return centre, radius

        grown_centre, grown_radius, grown_support = _smallest_circle_of_four(
            xp.concatenate([support, points[rows, worst][:, None, :]], axis=1), xp
        )
        # Only an exchange that strictly grows the circle is real progress. A
        # point that sits outside by less than the round-off in `radius` cannot
        # grow it, and re-adding it would spin here forever, so that label is
        # settled at the precision float64 can express.
        accept = outside & (grown_radius > radius)
        settled = settled | (outside & ~accept)
        centre = xp.where(accept[:, None], grown_centre, centre)
        radius = xp.where(accept, grown_radius, radius)
        support = xp.where(accept[:, None, None], grown_support, support)

    raise RuntimeError(  # pragma: no cover - every pass either grows a circle or settles a label
        f"minimum enclosing circle did not converge for {int(outside.sum())} of {n_labels} objects in "
        f"{4 * width + 16} exchanges. Every pass either strictly grows a circle or settles a label, so "
        f"this should be unreachable -- please report the label image that produced it."
    )


def _radial_zernikes_2d(labels, pixels, zernike_degree, xp, sparse):
    """``cp_measure.get_radial_zernikes`` reproduced, batched over objects.

    M10: the previous GPU implementation diverged from the reference by up to
    385% -- not a tolerance question -- for two independent reasons, both fixed
    here.

    * It normalised the unit disk with the object **centroid** and the **maximum
      radius** from it. The reference inscribes the object in its
      ``minimum_enclosing_circle``. The two coincide only for point-symmetric
      objects, which is exactly why the divergence hid: on a disc or an ellipse
      the old code matched to 3e-16, on an L-shape it did not match at all.
    * It formed the azimuthal factor as ``exp(i m atan2(y, x))``. The reference
      builds ``z = y + 1j * x`` and raises it to the ``m``-th power, i.e.
      ``exp(i m atan2(x, y))``. That leaves the magnitude alone for ``m <= 1``
      but transposes the real and imaginary parts, so every ``ZernikePhase``
      column was wrong even on a disc (measured: -1.521 vs +1.521 for
      ``Phase_2_2``, and -0.286 vs +1.857 for ``Phase_1_1``).

    Parity, measured, and what is left
    ----------------------------------
    Given the same enclosing circle, every feature now agrees with the reference
    to 3.7e-14 absolute -- i.e. exactly, to summation order. The circle's centre
    agrees bit-for-bit on 100% of objects.

    What does **not** fully close is the enclosing *radius*, which agrees
    bit-for-bit on 66% of objects and to within 28 ulps (6.2e-15 relative) on the
    rest (see ``_minimum_enclosing_circle``: centrosome measures it from an
    arbitrary one of the cocircular support points). That would be invisible were
    it not for the reference's own ``s[r_square > 1] = 0`` guard: with the object
    inscribed in its enclosing circle, the support pixels sit at
    ``r_square == 1`` to within a few ulps, so a last-bit change in the radius
    silently keeps or drops them. The reference is chaotically sensitive there --
    perturbing its centre by one ulp changes which pixels it drops on 103 of 120
    test shapes and moves its own output by up to 0.04 absolute.

    So on nucleus-sized objects most magnitudes match to 1e-12 relative and the
    rest differ by a boundary pixel or two: measured over 277 objects at
    degree 9, p99 = 0.0105 and worst = 0.034 of that object's own
    ``ZernikeMagnitude_0_0``. **Do not read that residual as an accuracy claim
    about this code**; it is the reference discarding one or two legitimate
    boundary pixels by round-off, and closing it would mean replaying
    centrosome's convex-hull ordering and angle sweep step for step rather than
    computing the (unique) circle it is trying to compute.

    The **phase** residual against the reference has the same single cause and a
    much louder appearance, so it is quantified rather than left out: over the
    same 277 objects, 26.7% of ``ZernikePhase`` entries differ by more than
    1e-6 rad, p90 = 0.160, p99 = 1.14, worst = pi. A phase is the argument of a
    two-component vector, and an argument is ill-conditioned exactly where the
    vector is short. The vector itself agrees: ``|Omega_here - Omega_reference|``
    is at most 0.034 of that object's own ``ZernikeMagnitude_0_0`` (p99 = 0.012)
    -- the same residual as the magnitude above, from the same dropped boundary
    pixel. Every entry whose phase moves by more than half a radian sits on a
    column carrying under 6% of ``Magnitude_0_0``; over that same population,
    columns carrying more than 10% of it moved by at most 0.090 rad. That figure
    describes the measured fixtures, not a bound on the implementation - an
    independently generated field of the same character reaches 0.115 rad. The
    guarantee actually pinned is the weaker 0.2 rad asserted in
    ``test_radial_zernikes_2d_phase_residual_is_confined_to_ill_conditioned_columns``,
    together with the conditioning claim itself.

    One deliberate deviation on top of that: the reference indexes its per-object
    circle array by ``label - 1``, so non-contiguous label ids such as
    ``{1, 5, 9}`` raise ``IndexError`` upstream. This indexes by position in the
    sorted label list, which handles them -- the same deviation
    ``_radial_distribution_nd`` already documents.
    """
    indexes = _zernike_indexes(zernike_degree)
    names = [(f"{M_CATEGORY}_ZernikeMagnitude_{n}_{m}", f"{M_CATEGORY}_ZernikePhase_{n}_{m}") for n, m in indexes]

    unique_labels, starts, coords, flat = _labelled_voxels(labels, xp)
    n_labels = int(unique_labels.size)
    if n_labels == 0:
        return {name: np.zeros(0) for pair in names for name in pair}

    # The candidates are a subset of the already label-sorted voxel list, so
    # selecting them keeps that order and their label offsets are a prefix sum --
    # no second sort, and no chance of a differently ordered candidate list.
    keep = _run_end_candidates(labels, xp).ravel()[flat]
    candidate_starts = xp.concatenate([xp.zeros(1, dtype=xp.int64), xp.cumsum(keep.astype(xp.int64))])[starts]
    centre, radius = _minimum_enclosing_circle(coords[keep], candidate_starts, xp)

    counts = xp.diff(starts)
    voxel_label = xp.repeat(xp.arange(n_labels), counts)
    normalised = (coords - centre[voxel_label]) / radius[voxel_label][:, None]
    row = normalised[:, 0]
    column = normalised[:, 1]
    r_square = column * column + row * row

    weights = pixels.ravel()[flat].astype(xp.float64)
    lut = xp.asarray(_zernike_lut(indexes))
    order_of = xp.asarray(np.array([m for _, m in indexes], dtype=np.int64))
    m_max = max(m for _, m in indexes)
    n_terms = len(indexes)

    moment_real = xp.zeros((n_labels, n_terms), dtype=xp.float64)
    moment_imag = xp.zeros((n_labels, n_terms), dtype=xp.float64)
    for begin, end in _chunk_bounds(int(coords.shape[0]), 3 * n_terms + 2 * (m_max + 1)):
        chunk_r2 = r_square[begin:end]
        radial = xp.zeros((end - begin, n_terms), dtype=xp.float64)
        for step in range(lut.shape[0]):
            radial *= chunk_r2[:, None]
            radial += lut[step]
        radial[chunk_r2 > 1] = 0.0

        # z**m by repeated multiplication of z = row + 1j * column.
        power_real = xp.empty((end - begin, m_max + 1), dtype=xp.float64)
        power_imag = xp.empty((end - begin, m_max + 1), dtype=xp.float64)
        power_real[:, 0] = 1.0
        power_imag[:, 0] = 0.0
        for m in range(1, m_max + 1):
            power_real[:, m] = power_real[:, m - 1] * row[begin:end] - power_imag[:, m - 1] * column[begin:end]
            power_imag[:, m] = power_real[:, m - 1] * column[begin:end] + power_imag[:, m - 1] * row[begin:end]

        block = _segment_matrix(weights[begin:end], starts, begin, end, n_labels, xp, sparse)
        moment_real += block @ (radial * power_real[:, order_of])
        moment_imag += block @ (radial * power_imag[:, order_of])

    areas = counts.astype(xp.float64)[:, None]
    magnitude = xp.sqrt(moment_real * moment_real + moment_imag * moment_imag) / areas
    phase = xp.arctan2(moment_real, moment_imag)

    results = {}
    for column_index, (magnitude_name, phase_name) in enumerate(names):
        results[magnitude_name] = magnitude[:, column_index]
        results[phase_name] = phase[:, column_index]
    return results


def _zernike3d_indexes(order: int) -> tuple[list[tuple[int, int]], list[tuple[int, int, int]]]:
    """``(n, l)`` descriptor pairs and the ``(n, l, m)`` moment triples feeding them.

    ``n - l`` is even and ``0 <= l <= n``. Only ``m >= 0`` is carried: for a real
    image ``|Omega_nl^-m| == |Omega_nl^m|``, so the invariant counts each
    ``m > 0`` twice instead of computing it twice.
    """
    pairs = [(n, ell) for n in range(order + 1) for ell in range(n % 2, n + 1, 2)]
    triples = [(n, ell, m) for n, ell in pairs for m in range(ell + 1)]
    return pairs, triples


def _solid_harmonics(x, y, z, r_square, ell_max, xp):
    """Regular solid harmonics ``r**l Y_l^m`` for ``0 <= m <= l <= l_max``.

    Built by the standard two-term Cartesian recurrence, so there is no
    ``arccos``/``arctan2`` and nothing divides by ``r``: the ``r -> 0`` centre
    voxel is exact rather than a removable singularity. Verified against
    ``scipy.special.sph_harm_y`` to 9e-15 relative for ``l <= 8``.

    Returned as ``(points, (l_max + 1)(l_max + 2) // 2)`` real and imaginary
    blocks, with ``(l, m)`` in slot ``l * (l + 1) // 2 + m``. The loop is over
    the basis index only -- a fixed ~55 steps for degree 9, independent of how
    many objects or voxels there are -- and every step is a whole-array op.
    """
    slots = (ell_max + 1) * (ell_max + 2) // 2
    real = xp.empty((x.size, slots), dtype=xp.float64)
    imag = xp.empty((x.size, slots), dtype=xp.float64)
    real[:, 0] = 1.0 / math.sqrt(4.0 * math.pi)
    imag[:, 0] = 0.0
    for ell in range(1, ell_max + 1):
        here = ell * (ell + 1) // 2
        under = (ell - 1) * ell // 2
        sectorial = -math.sqrt((2 * ell + 1) / (2 * ell))
        real[:, here + ell] = sectorial * (x * real[:, under + ell - 1] - y * imag[:, under + ell - 1])
        imag[:, here + ell] = sectorial * (x * imag[:, under + ell - 1] + y * real[:, under + ell - 1])
        for m in range(ell):
            climb = math.sqrt((2 * ell - 1) * (2 * ell + 1) / ((ell - m) * (ell + m)))
            term_real = climb * z * real[:, under + m]
            term_imag = climb * z * imag[:, under + m]
            if ell - 2 >= m:
                deeper = (ell - 2) * (ell - 1) // 2
                drop = math.sqrt(
                    (2 * ell + 1) * (ell - 1 - m) * (ell - 1 + m) / ((2 * ell - 3) * (ell - m) * (ell + m))
                )
                term_real -= drop * r_square * real[:, deeper + m]
                term_imag -= drop * r_square * imag[:, deeper + m]
            real[:, here + m] = term_real
            imag[:, here + m] = term_imag
    return real, imag


def _radial_jacobi(r_square, pairs, xp):
    """``P_k^(0, l + 1/2)(2 r**2 - 1)`` for every ``(n, l)`` pair, ``k = (n - l) // 2``.

    The 3D Zernike radial polynomial is
    ``R_nl(r) = sqrt(2n + 3) r**l P_k^(0, l + 1/2)(2 r**2 - 1)``; substituting
    ``t = r**2`` turns ``int_0^1 R_nl R_n'l r**2 dr`` into exactly that Jacobi
    weight, which is what makes it ``delta_nn'``. Evaluated by the standard
    three-term recurrence in ``k``, verified against
    ``scipy.special.eval_jacobi`` to 4e-15 relative.
    """
    t = 2.0 * r_square - 1.0
    slot = {pair: index for index, pair in enumerate(pairs)}
    out = xp.empty((r_square.size, len(pairs)), dtype=xp.float64)
    for ell in sorted({ell for _, ell in pairs}):
        beta = ell + 0.5
        k_max = max((n - ell) // 2 for n, other in pairs if other == ell)
        previous = None
        before = None
        for k in range(k_max + 1):
            if k == 0:
                current = xp.ones(r_square.size, dtype=xp.float64)
            elif k == 1:
                current = 1.0 + (beta + 2.0) * (t - 1.0) / 2.0
            else:
                lead = 2.0 * k * (k + beta) * (2.0 * k + beta - 2.0)
                linear = (2.0 * k + beta - 1.0) * ((2.0 * k + beta) * (2.0 * k + beta - 2.0) * t - beta * beta)
                lag = 2.0 * (k - 1.0) * (k + beta - 1.0) * (2.0 * k + beta)
                current = (linear * previous - lag * before) / lead
            out[:, slot[(2 * k + ell, ell)]] = current
            before, previous = previous, current
    return out


def _radial_zernikes_3d(labels, pixels, zernike_degree, z_over_xy, xp, sparse, ndimage):
    """3D Zernike moments on the unit ball, reported as rotation invariants.

    N07: a 3D mask used to be refused outright, so a 3D run silently completed
    with no radial-Zernike columns at all. The 2D ``(n, m)`` basis genuinely has
    no 3D form -- it lives on the unit *disk* -- but that is an argument about
    the 2D basis, not a proof that no 3D construction exists. The 3D
    construction is Canterakis (1999) / Novotni & Klein (2003):

        Z_nlm(u) = R_nl(|u|) Y_l^m(u / |u|),   n - l even,  |m| <= l <= n
        Omega_nl^m = sum_voxels f(u) conj(Z_nlm(u)) dV
        F_nl = || Omega_nl || = sqrt(sum_m |Omega_nl^m|**2)

    ``F_nl`` is invariant under rotation about the origin because a rotation
    only mixes the ``2l + 1`` values of ``m`` within a fixed ``(n, l)`` through a
    unitary Wigner matrix, which preserves the norm over ``m``. The basis is
    orthonormal on the unit ball for ``int_ball Z conj(Z') dV`` -- verified by
    quadrature to 2.7e-14 -- so the moments are genuine expansion coefficients
    and the truncation error decreases with ``zernike_degree``.

    Normalisation: the origin is the object's geometric centroid and the
    unit-ball radius is the largest distance from it, which is the convention of
    the 3D-Zernike literature and, unlike the 2D path's minimum enclosing circle,
    has no reference to match. Both choices are rotation equivariant, which is
    what the invariance actually requires. ``dV`` is one voxel, so ``F_nl`` is an
    integral and not a per-voxel mean -- for a uniform object ``F_00`` is exactly
    ``sqrt(3) / (2 sqrt(pi))`` times the object's volume in unit-ball units.

    Anisotropic sampling
    --------------------
    Distances are measured in **physical** units, not voxels: ``z_over_xy`` is
    ``voxel_z_um / voxel_xy_um`` and stretches the Z offsets before anything else
    happens. Without it the unit ball is an ellipsoid in physical space, so the
    same cell on a 0.29 um lattice stack and on a 0.108 um confocal stack gets
    different descriptors -- silently, since nothing about the numbers looks
    wrong. Only the *ratio* enters, because a global scale multiplies the
    centroid, the radius and ``dV**(1/3)`` alike and cancels out of ``F_nl``
    exactly; ``z_over_xy = 1`` therefore reproduces the plain voxel-space result
    bit for bit.

    ``_radial_distribution_nd`` is deliberately **not** changed to match: its
    radial coordinate is a chamfer geodesic whose 26 step costs would each have
    to be re-derived for an anisotropic lattice, and it is at bit-level parity
    with a 2D reference that has no notion of spacing. Its docstring says so.

    The columns are named ``Zernike3DInvariant_{n}_{l}`` -- a different name,
    a different count, and a second index that is ``l`` and not ``m`` -- so a 3D
    value can never be mistaken for one of the 2D ``(n, m)`` columns.
    """
    pairs, triples = _zernike3d_indexes(zernike_degree)
    names = [f"{M_CATEGORY}_Zernike3DInvariant_{n}_{ell}" for n, ell in pairs]

    unique_labels, starts, coords, flat = _labelled_voxels(labels, xp)
    n_labels = int(unique_labels.size)
    if n_labels == 0:
        return {name: np.zeros(0) for name in names}

    counts = xp.diff(starts)
    voxel_label = xp.repeat(xp.arange(n_labels), counts)
    total = int(coords.shape[0])
    whole = _segment_matrix(xp.ones(total, dtype=xp.float64), starts, 0, total, n_labels, xp, sparse)
    # Physical, not voxel, coordinates: Z is stretched by the sampling ratio so
    # the unit ball is a ball in the specimen rather than in the microscope's
    # index space. ``z_over_xy == 1.0`` leaves every coordinate untouched.
    spacing = xp.asarray(np.array([z_over_xy, 1.0, 1.0], dtype=np.float64))
    physical = coords * spacing
    centroid = (whole @ physical) / counts.astype(xp.float64)[:, None]
    offset = physical - centroid[voxel_label]
    # NOT ``xp.maximum.at``: cupy routes that through ``cupyx.scatter_max``,
    # which truncates float64 to float32 without saying so (measured:
    # 80.20476797 comes back as 80.20476532), which would make the GPU and CPU
    # backends disagree by 5e-8 relative on every descriptor. ``ndimage.maximum``
    # is a labelled reduction and is exact in both.
    furthest = ndimage.maximum(_squared_norm(offset, xp), labels=voxel_label + 1, index=xp.arange(1, n_labels + 1))
    # A single-voxel object has no extent; dividing by its zero radius yields
    # nan, exactly as the 2D reference does for its own zero-radius circle.
    scale = xp.sqrt(xp.asarray(furthest, dtype=xp.float64))
    unit = offset / scale[voxel_label][:, None]

    ell_max = max(ell for _, ell in pairs)
    slots = (ell_max + 1) * (ell_max + 2) // 2
    pair_of = xp.asarray(np.array([pairs.index((n, ell)) for n, ell, _ in triples], dtype=np.int64))
    slot_of = xp.asarray(np.array([ell * (ell + 1) // 2 + m for _, ell, m in triples], dtype=np.int64))
    weights = pixels.ravel()[flat].astype(xp.float64)

    moment_real = xp.zeros((n_labels, len(triples)), dtype=xp.float64)
    moment_imag = xp.zeros((n_labels, len(triples)), dtype=xp.float64)
    for begin, end in _chunk_bounds(total, 2 * slots + len(pairs) + 2 * len(triples)):
        z = unit[begin:end, 0]
        y = unit[begin:end, 1]
        x = unit[begin:end, 2]
        chunk_r2 = x * x + y * y + z * z
        harmonic_real, harmonic_imag = _solid_harmonics(x, y, z, chunk_r2, ell_max, xp)
        jacobi = _radial_jacobi(chunk_r2, pairs, xp)

        block = _segment_matrix(weights[begin:end], starts, begin, end, n_labels, xp, sparse)
        radial = jacobi[:, pair_of]
        moment_real += block @ (radial * harmonic_real[:, slot_of])
        moment_imag += block @ (radial * harmonic_imag[:, slot_of])

    # dV is one voxel: ``z_over_xy`` in the stretched frame, over the ball radius
    # cubed. ``x ** 3`` is a CUDA ``pow()`` on the GPU and not bit-identical to
    # NumPy's, same as ``x ** 2`` -- see ``_squared_norm``.
    volume = z_over_xy / (scale[:, None] * scale[:, None] * scale[:, None])
    scaling = xp.asarray(np.array([math.sqrt(2 * n + 3) for n, _, _ in triples])) * volume
    power = (moment_real * moment_real + moment_imag * moment_imag) * scaling * scaling

    # One small dense matmul folds the |m| > 0 pairs (weight 2) into their
    # (n, l) descriptor, for every object at once.
    fold = np.zeros((len(triples), len(pairs)))
    for index, (n, ell, m) in enumerate(triples):
        fold[index, pairs.index((n, ell))] = 1.0 if m == 0 else 2.0
    invariant = xp.sqrt(power @ xp.asarray(fold))

    return {name: invariant[:, index] for index, name in enumerate(names)}


def get_radial_zernikes_gpu(
    labels: np.ndarray,
    pixels: np.ndarray,
    zernike_degree: int = 9,
    use_gpu: bool | None = None,
    voxel_z_um: float | None = None,
    voxel_xy_um: float | None = None,
) -> dict[str, np.ndarray]:
    """
    GPU-accelerated radial Zernike features (2D and 3D).

    Parameters
    ----------
    labels : numpy.ndarray
        Labeled regions, ``(Y, X)`` or ``(Z, Y, X)``
    pixels : numpy.ndarray
        Intensity image
    zernike_degree : int
        Maximum Zernike degree
    use_gpu : bool, optional
        Force GPU mode
    voxel_z_um, voxel_xy_um : float, optional
        Physical voxel spacing. Used by the **3D** path only, and only through
        the ratio ``voxel_z_um / voxel_xy_um``, to measure distances in the
        specimen rather than in voxels; see ``_radial_zernikes_3d``. Either one
        missing or non-positive means "assume isotropic", which is the
        pre-calibration behaviour exactly. Ignored by the 2D path, where the
        pipeline's in-plane sampling is isotropic by construction
        (``voxel_xy_um`` on both axes) and a *global* scale cancels out of the
        normalised disk, so honouring it would change nothing and would break
        bit-level parity with ``cp_measure``, which has no spacing at all.

    Returns
    -------
    dict
        For a 2D mask, ``ZernikeMagnitude_{n}_{m}`` and ``ZernikePhase_{n}_{m}``
        at parity with ``cp_measure``. For a 3D mask, the Canterakis 3D Zernike
        rotation invariants ``Zernike3DInvariant_{n}_{l}`` -- a different feature
        set with different names, never 3D values in the 2D columns.

    Notes
    -----
    Both backends run the same implementation, so a result never depends on
    whether a GPU happened to be present. See ``_radial_zernikes_2d`` for the
    2D parity argument and ``_radial_zernikes_3d`` for the 3D construction and
    its normalisation.
    """
    if labels.ndim not in (2, 3):
        raise NotImplementedError(
            f"radial_zernikes supports 2D and 3D masks but got a {labels.ndim}D mask of shape "
            f"{labels.shape}. A 4D array in this pipeline is time or channels, not a fourth "
            f"spatial axis, so a 4D Zernike expansion would be meaningless -- call it per "
            f"timepoint/channel instead."
        )
    if labels.shape != pixels.shape:
        # Intensities are gathered by a flat index built from `labels.shape`, so a
        # `pixels` array that merely has enough elements would gather silently
        # wrong values instead of failing.
        raise ValueError(
            f"labels and pixels must have the same shape, but got labels {labels.shape} and "
            f"pixels {pixels.shape}. Pass the intensity image for this exact mask -- crop or "
            f"select the matching channel/timepoint before calling."
        )

    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    if use_gpu:
        xp, sparse, ndimage = cp, cp_sparse, cp_ndimage  # pragma: no cover - requires a CUDA device
        # Blocks freed on another stream are not reusable by this one, so a whole
        # label + intensity volume can OOM while the pool still reports free
        # space. Return them to the driver before the transfer.
        cp.get_default_memory_pool().free_all_blocks()  # pragma: no cover - requires a CUDA device
        labels_in, pixels_in = to_gpu(labels), to_gpu(pixels)  # pragma: no cover - requires a CUDA device
    else:
        xp, sparse, ndimage = np, np_sparse, np_ndimage
        labels_in, pixels_in = to_cpu(labels), to_cpu(pixels)

    if labels_in.dtype == bool:
        labels_in = labels_in.astype(xp.int32)

    if labels_in.ndim == 2:
        results = _radial_zernikes_2d(labels_in, pixels_in, zernike_degree, xp, sparse)
    else:
        calibrated = voxel_z_um is not None and voxel_xy_um is not None and voxel_z_um > 0 and voxel_xy_um > 0
        z_over_xy = float(voxel_z_um) / float(voxel_xy_um) if calibrated else 1.0
        results = _radial_zernikes_3d(labels_in, pixels_in, zernike_degree, z_over_xy, xp, sparse, ndimage)
    return ensure_numpy(results)
