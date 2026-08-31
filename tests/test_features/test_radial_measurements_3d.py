"""3D support for the radial measurements (N07, N08).

``get_radial_distribution_gpu`` now computes a real 3D result instead of
refusing. It is the ``cp_measure``/``centrosome`` algorithm generalised from 2D
to nD -- edge distance, *geodesic* distance from the farthest-from-edge centre,
normalised shells, and the CV of sector means within each shell -- so it is
validated the only way that means anything: the same code path, fed a
single-plane ``(1, Y, X)`` volume, must reproduce the 2D reference exactly.

``get_radial_zernikes_gpu`` now computes 3D too, as the Canterakis 3D Zernike
rotation invariants in their own ``Zernike3DInvariant_{n}_{l}`` columns. Those
are covered by ``test_radial_zernikes.py``; what stays here is that a 3D mask no
longer raises, and that the wrapper therefore no longer logs it as skipped.

Pre-fix behaviour these tests pin down:
  * every 3D radial-distribution assertion raised ``NotImplementedError``;
  * the 2D GPU path disagreed with ``cp_measure`` -- it used Euclidean rather
    than geodesic distance from the centre, and computed RadialCV as the CV over
    all voxels in a shell instead of over the 8 wedge means (measured: 0.152 vs
    the reference's 0.056 on a plain ellipse, a factor of ~3).
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
from scipy import ndimage as ndi

# Only the PUBLIC API is imported at module scope. `_geodesic_distance` is a new
# private helper, so importing it here made the whole module fail to COLLECT
# against pre-fix code -- which hid every behavioural test behind an ImportError
# and turned real discrimination ("the GPU disagrees with the reference") into
# the far weaker "this symbol does not exist yet". The two tests that need it
# import it locally.
from bfs2.features.cp_measure_gpu.measureobjectintensitydistribution import (
    get_radial_distribution_gpu,
    get_radial_zernikes_gpu,
)

BIN_COUNT = 4


def _volume(shape=(5, 20, 20)):
    rng = np.random.default_rng(0)
    labels = np.zeros(shape, dtype=np.int32)
    labels[1:4, 4:12, 4:12] = 1
    labels[1:4, 13:18, 13:18] = 2
    return labels, rng.random(shape)


def _ball(radius=12, shape=(31, 31, 31)):
    centre = tuple(s // 2 for s in shape)
    zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    distance = np.sqrt((zz - centre[0]) ** 2 + (yy - centre[1]) ** 2 + (xx - centre[2]) ** 2)
    return (distance <= radius).astype(np.int32), distance


def _plane_shapes():
    yy, xx = np.mgrid[0:41, 0:41]
    ell = (((yy - 20) / 16.0) ** 2 + ((xx - 20) / 12.0) ** 2 <= 1).astype(np.int32)
    disc = (np.hypot(yy - 20, xx - 20) <= 15).astype(np.int32)
    lshape = np.zeros((45, 45), dtype=np.int32)
    lshape[8:38, 8:20] = 1
    lshape[8:18, 8:38] = 1
    return {"ellipse": ell, "disc": disc, "L-shape": lshape}


def _worst(left, right):
    assert set(left) == set(right)
    return max(np.max(np.abs(np.asarray(left[k], float) - np.asarray(right[k], float))) for k in left)


def _feature(result, name, index=0):
    return [float(result[f"RadialDistribution_{name}_{b}of{BIN_COUNT}"][index]) for b in range(1, BIN_COUNT + 1)]


# ---------------------------------------------------------------------------
# The primitive: geodesic distance, not Euclidean distance
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_geodesic_distance_reproduces_centrosome_propagate():
    """The radial coordinate's distance primitive matches the reference's.

    ``cp_measure`` gets its distance-from-centre from
    ``centrosome.propagate.propagate(zeros, seeds, mask, 1)``, which is the
    8-connected chamfer geodesic -- a path that must stay inside the object. The
    previous GPU implementation used the straight-line Euclidean distance, which
    is a different quantity as soon as the object is not convex.
    """
    propagate = pytest.importorskip("centrosome.propagate").propagate

    yy, xx = np.mgrid[0:29, 0:31]
    mask = np.hypot(yy - 14, xx - 15) <= 12
    mask[6:9, 2:20] = False  # a wall that forces the geodesic to detour
    mask[18:21, 10:29] = False
    mask = ndi.label(mask)[0] == 1

    seed = tuple(np.argwhere(mask)[mask.sum() // 2])
    seeds = np.zeros(mask.shape, dtype=int)
    seeds[seed] = 1

    _, reference = propagate(np.zeros(mask.shape), seeds, mask, 1)
    from bfs2.features.cp_measure_gpu.measureobjectintensitydistribution import (
        _geodesic_distance,
    )

    measured = _geodesic_distance(mask, seed, np)

    reachable = mask & (reference >= 0)
    assert np.array_equal(reachable, mask & np.isfinite(measured))
    assert np.max(np.abs(reference[reachable] - measured[reachable])) == 0.0

    # The test would be worthless if geodesic and Euclidean agreed here.
    euclidean = np.sqrt(sum((g - s) ** 2 for g, s in zip(np.mgrid[0:29, 0:31], seed, strict=True)))
    assert np.max(np.abs(euclidean[reachable] - measured[reachable])) > 1.0


@pytest.mark.unit
def test_geodesic_distance_leaves_unreachable_voxels_infinite():
    """A component the centre cannot reach without leaving the mask is excluded."""
    mask = np.zeros((9, 9), dtype=bool)
    mask[1:4, 1:4] = True
    mask[6:9, 6:9] = True  # disconnected from the seeded component

    from bfs2.features.cp_measure_gpu.measureobjectintensitydistribution import (
        _geodesic_distance,
    )

    measured = _geodesic_distance(mask, (2, 2), np)

    assert np.all(np.isfinite(measured[1:4, 1:4]))
    assert np.all(np.isinf(measured[6:9, 6:9]))


# ---------------------------------------------------------------------------
# The proof: 3D code, fed a single plane, reproduces the 2D reference
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("scaled", [True, False])
@pytest.mark.parametrize("name", sorted(_plane_shapes()))
def test_radial_distribution_single_plane_volume_matches_2d_reference(name, scaled):
    """A ``(1, Y, X)`` volume through the 3D path == ``cp_measure`` on ``(Y, X)``.

    This is what makes the 3D result trustworthy rather than plausible. It runs
    the genuinely 3D machinery -- 26-neighbour geodesic relaxation, 3D edge
    distance, the 64-sector anisotropy partition -- and requires the answer to
    collapse onto the 2D reference exactly, which it only can if each of those
    generalisations degenerates correctly.
    """
    reference_fn = pytest.importorskip("cp_measure.core.measureobjectintensitydistribution").get_radial_distribution

    labels = _plane_shapes()[name]
    rng = np.random.default_rng(11)
    gradient = np.mgrid[0 : labels.shape[0], 0 : labels.shape[1]][0] / labels.shape[0]
    pixels = rng.random(labels.shape) * 0.4 + gradient

    # Guard the one documented deviation: on a plateau of equally-central voxels
    # the reference's tie-break is scipy-implementation-defined.
    edge = ndi.distance_transform_edt(labels > 0)
    assert np.sum(edge == edge.max()) == 1, f"{name} has an ambiguous centre"

    reference = reference_fn(labels, pixels, scaled, BIN_COUNT)
    volume = get_radial_distribution_gpu(labels[None], pixels[None], scaled=scaled, bin_count=BIN_COUNT, use_gpu=False)

    assert _worst(reference, volume) < 1e-12


# ---------------------------------------------------------------------------
# Analytic properties of a genuinely 3D object
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_radial_distribution_3d_constant_intensity_is_flat():
    """Uniform intensity: every shell's mean fraction is exactly 1 and CV exactly 0.

    MeanFrac is the shell's intensity fraction over its voxel fraction, so a
    constant image forces it to 1 in every populated shell whatever the shells
    are -- an exact check on the binning and both normalisations. Likewise the
    sector means within a shell are all equal, so RadialCV must be exactly 0.
    """
    labels, _ = _ball()

    result = get_radial_distribution_gpu(labels, np.ones(labels.shape), bin_count=BIN_COUNT, use_gpu=False)

    assert _feature(result, "MeanFrac") == pytest.approx([1.0] * BIN_COUNT, abs=1e-12)
    assert _feature(result, "RadialCV") == pytest.approx([0.0] * BIN_COUNT, abs=1e-12)
    assert sum(_feature(result, "FracAtD")) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.unit
def test_radial_distribution_3d_radial_ramp_gives_monotone_mean_fraction():
    """Intensity rising with radius must make MeanFrac rise from shell to shell.

    This is the check that the shells really are ordered by distance from the
    centre in 3D -- the N07 failure mode (an axis read as another) scrambles
    that ordering.
    """
    labels, radius = _ball()

    result = get_radial_distribution_gpu(labels, 1.0 + radius, bin_count=BIN_COUNT, use_gpu=False)

    mean_fraction = _feature(result, "MeanFrac")
    assert mean_fraction == sorted(mean_fraction)
    assert mean_fraction[0] < mean_fraction[-1]


@pytest.mark.unit
@pytest.mark.parametrize("axes", [(2, 1, 0), (1, 0, 2), (0, 2, 1)])
def test_radial_distribution_3d_has_no_privileged_axis(axes):
    """Permuting the axes of the input permutes nothing in the output.

    N07 was exactly a privileged-axis bug: Z was read as y, Y as x, and X was
    dropped. Rotating an anisotropic 3D object into a different axis triple has
    to leave FracAtD and MeanFrac unchanged to floating-point noise.

    RadialCV is excluded: the reference breaks ``|d_a| > |d_b|`` ties strictly,
    so voxels on a diagonal always fall on one fixed side and the wedge means are
    mildly orientation-dependent. The 2D reference has the same property
    (measured: 3e-4 change when a disc is transposed), so this is inherited from
    the definition, not introduced by the 3D generalisation.
    """
    labels, _ = _ball()
    rng = np.random.default_rng(3)
    zz = np.mgrid[0 : labels.shape[0], 0 : labels.shape[1], 0 : labels.shape[2]][0]
    pixels = 1.0 + 0.05 * zz + rng.random(labels.shape) * 0.01

    base = get_radial_distribution_gpu(labels, pixels, bin_count=BIN_COUNT, use_gpu=False)
    rotated = get_radial_distribution_gpu(
        np.transpose(labels, axes).copy(), np.transpose(pixels, axes).copy(), bin_count=BIN_COUNT, use_gpu=False
    )

    for feature in ("FracAtD", "MeanFrac"):
        assert _feature(base, feature) == pytest.approx(_feature(rotated, feature), abs=1e-12)


@pytest.mark.unit
def test_radial_distribution_3d_radial_cv_sees_a_z_only_gradient():
    """The anisotropy sectors span solid angle, not just the XY azimuth.

    A tempting cheaper generalisation keeps the reference's 8 azimuthal wedges
    about the Z axis. It also reduces to the 2D reference on a single plane, so
    the parity test above cannot tell the two apart -- but it reports *zero*
    anisotropy for intensity that varies purely along Z, which is precisely the
    structure 3D data has. The shipped construction splits by every coordinate
    plane and every ``|d_a| = |d_b|`` diagonal plane, so it registers a Z-only
    gradient just as strongly as the same gradient laid along X.
    """
    labels, _ = _ball()
    grids = np.mgrid[0 : labels.shape[0], 0 : labels.shape[1], 0 : labels.shape[2]]
    midpoint = labels.shape[0] // 2

    along_z = get_radial_distribution_gpu(labels, 1.0 + (grids[0] > midpoint), bin_count=BIN_COUNT, use_gpu=False)
    along_x = get_radial_distribution_gpu(labels, 1.0 + (grids[2] > midpoint), bin_count=BIN_COUNT, use_gpu=False)

    z_cv = _feature(along_z, "RadialCV")
    assert min(z_cv) > 0.1
    assert z_cv == pytest.approx(_feature(along_x, "RadialCV"), abs=0.05)


@pytest.mark.unit
def test_radial_distribution_3d_labels_are_measured_independently():
    """Two objects in one volume get their own centres and their own shells."""
    labels = np.zeros((21, 21, 42), dtype=np.int32)
    zz, yy, xx = np.mgrid[0:21, 0:21, 0:42]
    labels[np.sqrt((zz - 10) ** 2 + (yy - 10) ** 2 + (xx - 10) ** 2) <= 8] = 1
    labels[np.sqrt((zz - 10) ** 2 + (yy - 10) ** 2 + (xx - 31) ** 2) <= 8] = 2

    result = get_radial_distribution_gpu(labels, np.ones(labels.shape), bin_count=BIN_COUNT, use_gpu=False)

    for index in (0, 1):
        assert _feature(result, "MeanFrac", index) == pytest.approx([1.0] * BIN_COUNT, abs=1e-12)
    assert _feature(result, "FracAtD", 0) == pytest.approx(_feature(result, "FracAtD", 1), abs=1e-12)


# ---------------------------------------------------------------------------
# What is still refused, and why
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("use_gpu", [False, None])
def test_get_radial_zernikes_gpu_rejects_4d(use_gpu):
    """A 4th axis is time or channels, never a fourth spatial axis."""
    labels, pixels = _volume((3, 4, 6, 6))

    with pytest.raises(NotImplementedError) as exc:
        get_radial_zernikes_gpu(labels, pixels, use_gpu=use_gpu)

    assert "supports 2D and 3D" in str(exc.value)


@pytest.mark.unit
@pytest.mark.parametrize("use_gpu", [False, None])
def test_get_radial_distribution_gpu_rejects_4d(use_gpu):
    """A 4th axis is time or channels, never a fourth spatial axis."""
    labels, pixels = _volume((3, 4, 6, 6))

    with pytest.raises(NotImplementedError) as exc:
        get_radial_distribution_gpu(labels, pixels, use_gpu=use_gpu)

    assert "supports 2D and 3D" in str(exc.value)


@pytest.mark.unit
@pytest.mark.parametrize("scaled", [True, False])
def test_get_radial_distribution_gpu_still_accepts_2d(scaled):
    labels, pixels = _volume()

    result = get_radial_distribution_gpu(labels[2], pixels[2], scaled=scaled, use_gpu=False)

    assert result
    assert all(isinstance(v, np.ndarray) for v in result.values())


@pytest.mark.unit
def test_get_radial_zernikes_gpu_still_accepts_2d():
    labels, pixels = _volume()

    assert get_radial_zernikes_gpu(labels[2], pixels[2], use_gpu=False)


@pytest.mark.unit
@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "make_pixels"),
    [
        ("all zero", lambda shape: np.zeros(shape)),
        ("signed, cancelling", lambda shape: (np.mgrid[0 : shape[0], 0 : shape[1]][0] > 20) * 2.0 - 1.0),
    ],
)
def test_radial_cv_matches_reference_when_the_sector_mean_vanishes(name, make_pixels):
    """A vanishing sector mean must give a number, not inf or nan.

    ``cp_measure`` takes the CV of a masked array, and ``numpy.ma`` fills a
    divide-by-near-zero with the numerator rather than propagating inf/nan. A
    shell of all-zero voxels therefore reports 0.0 upstream and a cancelling
    signed shell reports 1.0 -- dividing directly would report nan and inf.
    """
    reference_fn = pytest.importorskip("cp_measure.core.measureobjectintensitydistribution").get_radial_distribution

    yy, xx = np.mgrid[0:41, 0:41]
    labels = (np.hypot(yy - 20, xx - 20) <= 15).astype(np.int32)
    pixels = make_pixels(labels.shape)

    reference = reference_fn(labels, pixels, True, BIN_COUNT)
    measured = get_radial_distribution_gpu(labels, pixels, bin_count=BIN_COUNT, use_gpu=False)

    assert np.all(np.isfinite(_feature(measured, "RadialCV"))), name
    assert _feature(measured, "RadialCV") == pytest.approx(_feature(reference, "RadialCV"), abs=1e-12)


@pytest.mark.unit
def test_radial_distribution_accepts_non_contiguous_label_ids():
    """Label ids need not be ``1..n``.

    ``cp_measure`` indexes its sparse histogram rows by ``label - 1`` while
    sizing them by the label *count*, so ids like ``{1, 5, 9}`` raise
    ``IndexError`` there. Rows here are keyed by rank among the present labels,
    which is why 2D CPU calls are no longer delegated upstream.
    """
    labels = np.zeros((41, 41), dtype=np.int32)
    labels[5:15, 5:15] = 1
    labels[5:15, 20:30] = 5
    labels[22:32, 5:15] = 9

    result = get_radial_distribution_gpu(labels, np.ones(labels.shape), bin_count=BIN_COUNT, use_gpu=False)

    for index in range(3):
        assert _feature(result, "MeanFrac", index) == pytest.approx([1.0] * BIN_COUNT, abs=1e-12)


# ---------------------------------------------------------------------------
# GPU path
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("name", sorted(_plane_shapes()))
def test_radial_distribution_gpu_2d_matches_cpu_reference(name):
    """The 2D GPU path now reproduces ``cp_measure``; it previously did not.

    Before this change it used Euclidean instead of geodesic distance and a
    whole-shell CV instead of the 8-wedge CV, so RadialCV came out roughly 3x
    the reference value on a plain ellipse.
    """
    pytest.importorskip("cupy")
    reference_fn = pytest.importorskip("cp_measure.core.measureobjectintensitydistribution").get_radial_distribution

    from bfs2.features.cp_measure_gpu.backend import GPU_AVAILABLE

    if not GPU_AVAILABLE:
        pytest.skip("CuPy unavailable")

    labels = _plane_shapes()[name]
    rng = np.random.default_rng(11)
    gradient = np.mgrid[0 : labels.shape[0], 0 : labels.shape[1]][0] / labels.shape[0]
    pixels = rng.random(labels.shape) * 0.4 + gradient

    reference = reference_fn(labels, pixels, True, BIN_COUNT)
    measured = get_radial_distribution_gpu(labels, pixels, bin_count=BIN_COUNT, use_gpu=True)

    assert _worst(reference, measured) < 1e-12


@pytest.mark.gpu
@pytest.mark.parametrize("ndim", [2, 3])
def test_radial_distribution_backends_agree_on_a_plateau_centre(ndim):
    """A rectangle's centre is a ridge of equally-central voxels, not a point.

    That is exactly where a tie-break shows, so it is where the CPU and GPU
    backends would diverge if they ran different implementations -- delegating
    2D CPU calls to ``cp_measure`` put them 0.2 apart here.
    """
    pytest.importorskip("cupy")

    from bfs2.features.cp_measure_gpu.backend import GPU_AVAILABLE

    if not GPU_AVAILABLE:
        pytest.skip("CuPy unavailable")

    labels = np.zeros((41, 41), dtype=np.int32)
    labels[6:36, 10:24] = 1
    pixels = np.random.default_rng(0).random(labels.shape) + 0.5
    if ndim == 3:
        labels, pixels = labels[None], pixels[None]

    edge = ndi.distance_transform_edt(labels > 0)
    assert np.sum(edge == edge.max()) > 1, "this shape is supposed to have an ambiguous centre"

    on_cpu = get_radial_distribution_gpu(labels, pixels, bin_count=BIN_COUNT, use_gpu=False)
    on_gpu = get_radial_distribution_gpu(labels, pixels, bin_count=BIN_COUNT, use_gpu=True)

    assert _worst(on_cpu, on_gpu) < 1e-12


@pytest.mark.gpu
def test_radial_distribution_gpu_3d_matches_cpu_implementation():
    """CuPy and NumPy backends agree on a genuinely 3D volume."""
    pytest.importorskip("cupy")

    from bfs2.features.cp_measure_gpu.backend import GPU_AVAILABLE

    if not GPU_AVAILABLE:
        pytest.skip("CuPy unavailable")

    labels, _ = _ball()
    pixels = np.random.default_rng(1).random(labels.shape)

    on_cpu = get_radial_distribution_gpu(labels, pixels, bin_count=BIN_COUNT, use_gpu=False)
    on_gpu = get_radial_distribution_gpu(labels, pixels, bin_count=BIN_COUNT, use_gpu=True)

    assert _worst(on_cpu, on_gpu) < 1e-12


# ---------------------------------------------------------------------------
# Wrapper integration
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_wrapper_measures_both_radial_families_on_3d(caplog, monkeypatch):
    """A 3D run emits radial-distribution AND 3D-Zernike columns, with nothing skipped."""
    pytest.importorskip("cp_measure")

    from bfs2.features import cp_measure_wrapper
    from bfs2.features.cp_measure_wrapper import CPMeasureConfig, run_cp_measurements

    labels, pixels = _volume()

    real_core = cp_measure_wrapper.get_core_measurements

    def patched_core():
        funcs = dict(real_core())
        funcs["radial_distribution"] = get_radial_distribution_gpu
        funcs["radial_zernikes"] = get_radial_zernikes_gpu
        return funcs

    monkeypatch.setattr(cp_measure_wrapper, "get_core_measurements", patched_core)

    config = CPMeasureConfig(
        use_gpu=False,
        enable_intensity=False,
        enable_sizeshape=False,
        enable_zernike=False,
        enable_ferret=False,
        enable_texture=False,
        enable_granularity=False,
        enable_radial_distribution=True,
        enable_radial_zernikes=True,
    )

    with caplog.at_level(logging.INFO, logger=cp_measure_wrapper.logger.name):
        results = run_cp_measurements(labels, pixels, config)

    assert "skipped (unsupported input)" not in caplog.text
    assert "measurement failed" not in caplog.text
    assert [k for k in results if "RadialDistribution_FracAtD" in k]
    # 3D gets the (n, l) invariants, never the 2D (n, m) magnitude/phase columns.
    assert [k for k in results if "Zernike3DInvariant" in k]
    assert not [k for k in results if "ZernikeMagnitude" in k or "ZernikePhase" in k]


@pytest.mark.unit
def test_wrapper_passes_voxel_spacing_into_the_3d_zernikes(monkeypatch):
    """``CPMeasureConfig.spacing`` has to reach the 3D Zernikes, or it is decorative.

    The descriptors are only comparable between a lattice stack and a confocal
    stack because distances are measured in micrometres, and the wrapper is the
    only place that knows the micrometres. Asserting that the wrapper's answer
    equals the directly-parameterised call is what makes the plumbing testable
    without duplicating the maths.

    Upstream ``cp_measure`` has no spacing parameter, so the wrapper only passes
    it when the resolved function accepts it; that guard is exercised by
    ``test_wrapper_measures_both_radial_families_on_3d``, which leaves ``spacing``
    unset.
    """
    pytest.importorskip("cp_measure")

    from bfs2.features import cp_measure_wrapper
    from bfs2.features.cp_measure_wrapper import CPMeasureConfig, run_cp_measurements

    labels, pixels = _volume()
    real_core = cp_measure_wrapper.get_core_measurements

    def patched_core():
        funcs = dict(real_core())
        funcs["radial_zernikes"] = get_radial_zernikes_gpu
        return funcs

    monkeypatch.setattr(cp_measure_wrapper, "get_core_measurements", patched_core)

    common = {
        "use_gpu": False,
        "enable_intensity": False,
        "enable_sizeshape": False,
        "enable_zernike": False,
        "enable_ferret": False,
        "enable_texture": False,
        "enable_granularity": False,
        "enable_radial_distribution": False,
        "enable_radial_zernikes": True,
        "zernike_degree": 4,
    }
    uncalibrated = run_cp_measurements(labels, pixels, CPMeasureConfig(**common))
    calibrated = run_cp_measurements(labels, pixels, CPMeasureConfig(spacing=(2.5, 1.0, 1.0), **common))

    keys = [k for k in uncalibrated if "Zernike3DInvariant" in k]
    assert keys
    want = get_radial_zernikes_gpu(labels, pixels, zernike_degree=4, use_gpu=False, voxel_z_um=2.5, voxel_xy_um=1.0)
    # Not bit-exact: the wrapper hands every measurement ``image.astype(float32)
    # / norm_scale`` rather than the caller's array, which on its own separates
    # the two by 1.6e-7 relative. The tolerance is that pre-existing conversion,
    # not slack in the spacing.
    for key in keys:
        np.testing.assert_allclose(calibrated[key], want[key], rtol=1e-5, atol=0, err_msg=key)

    unit = float(np.max(np.abs(uncalibrated["RadialDistribution_Zernike3DInvariant_0_0"])))
    moved = max(float(np.max(np.abs(calibrated[key] - uncalibrated[key]))) for key in keys)
    assert moved > 0.05 * unit, f"declaring a 2.5:1 Z step changed nothing ({moved / unit:.4f} x F_00)"
