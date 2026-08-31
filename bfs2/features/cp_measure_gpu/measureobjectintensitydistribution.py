"""
GPU-accelerated Object Intensity Distribution Measurements.

This module provides CuPy-based GPU acceleration for:
- Radial distribution of intensity (2D and 3D)
- Radial Zernike features (2D only -- see ``_require_2d_zernike``)
"""

import itertools
import math

import numpy as np
from scipy import ndimage as np_ndimage

from .backend import (
    GPU_AVAILABLE,
    ensure_numpy,
    to_cpu,
    to_gpu,
)

if GPU_AVAILABLE:
    import cupy as cp
    from cupyx.scipy import ndimage as cp_ndimage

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


def _require_2d_zernike(labels: np.ndarray) -> None:
    """Reject non-2D input for the radial Zernikes.

    N07: the GPU implementation read ``coords[0]``/``coords[1]`` as y/x, so on a
    ``(Z, Y, X)`` volume it silently substituted Z for y and Y for x and dropped
    X entirely -- wrong numbers, no error.

    Unlike the radial *distribution* (which generalises to 3D and now does -- see
    ``_radial_distribution_nd``), the Zernikes have no 3D form to generalise to.
    Zernike polynomials are an orthogonal basis **on the unit disk**; the index
    pair ``(n, m)`` names a radial degree and an azimuthal frequency about a
    single centre in a single plane. The 3D analogue is a different construction
    -- Canterakis' 3D Zernike moments, built from solid harmonics with a
    ``(n, l, m)`` index triple -- which produces a different feature set with
    different names, not 3D values for these columns. Neither ``cp_measure`` nor
    ``centrosome`` implements it, so there is no reference to validate against
    and no way to fill these columns for a volume without inventing them.
    """
    if labels.ndim != 2:
        raise NotImplementedError(
            f"radial_zernikes is a 2D-only measurement but got a {labels.ndim}D mask of shape "
            f"{labels.shape}. Zernike polynomials are defined on the unit disk; the 3D analogue "
            f"(Canterakis 3D Zernike moments over solid harmonics) is a different feature set that "
            f"neither cp_measure nor centrosome implements, so these columns have no 3D value. "
            f"Either disable this feature for 3D data, or call it per Z-plane "
            f"(e.g. labels[z], pixels[z]). Note radial_distribution DOES support 3D."
        )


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
    slices = []
    for offset, cost in offsets:
        dst, src = [], []
        for size, step in zip(mask.shape, offset, strict=True):
            dst.append(slice(max(step, 0), size + min(step, 0)))
            src.append(slice(max(-step, 0), size - max(step, 0)))
        slices.append((tuple(dst), tuple(src), cost))

    for _ in range(int(mask.size) + 1):
        previous = dist.copy()
        for dst, src, cost in slices:
            target = dist[dst]
            # ``target`` is inf outside the mask and stays inf, so the object
            # can never be entered or crossed through background.
            candidate = xp.where(mask[dst], dist[src] + cost, inf)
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


def _object_slices(mask, xp) -> tuple[slice, ...]:
    """Bounding box of ``mask``, grown by one voxel and clipped to the array.

    The grown box is what makes the cropped distance transform identical to the
    whole-image one: every voxel just outside a label's tight bounding box is by
    definition not that label, hence background for the edge distance, so the
    nearest background voxel is always inside the grown box. Growing must be
    *clipped* rather than padded -- padding a ``(1, Y, X)`` volume in Z would
    invent background planes above and below and cap every edge distance at 1.
    """
    bounds = []
    for axis in range(mask.ndim):
        other = tuple(i for i in range(mask.ndim) if i != axis)
        present = xp.asnumpy(mask.any(axis=other)) if xp is not np else mask.any(axis=other)
        indices = np.flatnonzero(present)
        bounds.append(slice(max(int(indices[0]) - 1, 0), min(int(indices[-1]) + 2, mask.shape[axis])))
    return tuple(bounds)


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

    for index in range(nobjects):
        obj = labels == unique_labels[index]
        box = _object_slices(obj, xp)
        obj = obj[box]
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


def get_radial_zernikes_gpu(
    labels: np.ndarray, pixels: np.ndarray, zernike_degree: int = 9, use_gpu: bool | None = None
) -> dict[str, np.ndarray]:
    """
    GPU-accelerated radial Zernike features (2D only).

    Parameters
    ----------
    labels : numpy.ndarray
        Labeled regions
    pixels : numpy.ndarray
        Intensity image
    zernike_degree : int
        Maximum Zernike degree
    use_gpu : bool, optional
        Force GPU mode

    Returns
    -------
    dict
        Dictionary of Zernike magnitude and phase measurements
    """
    _require_2d_zernike(labels)

    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    if not use_gpu:
        from cp_measure.core.measureobjectintensitydistribution import get_radial_zernikes

        return get_radial_zernikes(labels, pixels, zernike_degree)

    labels_gpu = to_gpu(labels)
    pixels_gpu = to_gpu(pixels)

    unique_labels = cp.unique(labels_gpu)
    unique_labels = unique_labels[unique_labels > 0]
    nobjects = len(unique_labels)

    if nobjects == 0:
        return {}

    # Generate Zernike indices
    zernike_indices = []
    for n in range(zernike_degree + 1):
        for m in range(-n, n + 1, 2):
            if (n - abs(m)) % 2 == 0:
                zernike_indices.append((n, abs(m)))

    # Initialize results
    results = {}
    for n, m in zernike_indices:
        results[f"{M_CATEGORY}_ZernikeMagnitude_{n}_{m}"] = cp.zeros(nobjects, dtype=cp.float64)
        results[f"{M_CATEGORY}_ZernikePhase_{n}_{m}"] = cp.zeros(nobjects, dtype=cp.float64)

    for obj_idx, label in enumerate(unique_labels):
        obj_mask = labels_gpu == label
        coords = cp.where(obj_mask)

        if len(coords[0]) == 0:
            continue

        y_coords = coords[0].astype(cp.float64)
        x_coords = coords[1].astype(cp.float64)
        obj_pixels = pixels_gpu[obj_mask]

        # Find center and normalize
        centroid_y = cp.mean(y_coords)
        centroid_x = cp.mean(x_coords)

        dy = y_coords - centroid_y
        dx = x_coords - centroid_x
        radii = cp.sqrt(dy**2 + dx**2)
        max_radius = cp.max(radii) if len(radii) > 0 else 1.0

        if max_radius == 0:
            max_radius = 1.0

        y_norm = dy / max_radius
        x_norm = dx / max_radius
        rho = cp.sqrt(x_norm**2 + y_norm**2)
        theta = cp.arctan2(y_norm, x_norm)

        inside = rho <= 1.0
        area = cp.sum(inside)

        if area == 0:
            continue

        for n, m in zernike_indices:
            # Radial polynomial (simplified)
            R = cp.zeros_like(rho)
            for k in range((n - m) // 2 + 1):
                # Factorial computation
                def factorial(x):
                    result = 1
                    for i in range(2, x + 1):
                        result *= i
                    return result

                coef = (
                    (-1) ** k
                    * factorial(n - k)
                    / (factorial(k) * factorial((n + m) // 2 - k) * factorial((n - m) // 2 - k))
                )
                R += coef * rho ** (n - 2 * k)

            # Complex Zernike
            Z_real = R * cp.cos(m * theta)
            Z_imag = R * cp.sin(m * theta)

            # Weight by intensity
            vr = cp.sum(obj_pixels[inside] * Z_real[inside])
            vi = cp.sum(obj_pixels[inside] * Z_imag[inside])

            magnitude = cp.sqrt(vr**2 + vi**2) / area
            phase = cp.arctan2(vr, vi)

            results[f"{M_CATEGORY}_ZernikeMagnitude_{n}_{m}"][obj_idx] = magnitude
            results[f"{M_CATEGORY}_ZernikePhase_{n}_{m}"][obj_idx] = phase

    return ensure_numpy(results)
