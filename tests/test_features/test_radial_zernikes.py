"""Radial Zernike features: 2D parity with cp_measure (M10) and 3D invariants (N07).

Pre-fix behaviour these tests pin down:

* 2D (M10).* ``get_radial_zernikes_gpu`` disagreed with ``cp_measure`` on real
numbers, not on tolerance. It normalised the unit disk with the object centroid
and the maximum radius from it, where the reference inscribes the object in its
``centrosome`` ``minimum_enclosing_circle`` -- so an L-shape came out 385% wrong
while a disc matched to 3e-16, which is why it went unnoticed. Independently it
built the azimuthal factor as ``exp(i m atan2(y, x))`` where the reference uses
``(y + 1j x)**m``, so every phase column was wrong even on a disc.

*3D (N07).* Every 3D call raised ``NotImplementedError`` and the wrapper logged
it as skipped, so a 3D run completed "successfully" with the radial-Zernike
columns simply absent. There is no 3D reference in ``cp_measure`` or
``centrosome``, so the 3D tests validate mathematical properties instead:
the basis primitives against ``scipy.special``, orthonormality of the basis on
the unit ball, invariance under rotation, reconstruction error falling as the
order rises, and -- the one true analytic ground truth -- the closed-form
descriptors of a uniform solid **ellipsoid**, derived from its geometric moments
in the block above ``_ellipsoid_invariants``. The uniform *sphere* is kept as
the limiting case of that family rather than as the primary check: it is
rotationally symmetric, so every ``l > 0`` moment vanishes and an implementation
with wrong ``l`` indexing or a broken fold over ``m`` reproduces it exactly.

Two structural conventions, both learned the hard way on this file:

* a test whose subject existed before the fix asserts through the **public**
  function first, and imports private helpers only afterwards. Opening with the
  private import made the pre-fix run fail with ``ImportError``, which proves a
  symbol was missing and nothing at all about the numbers;
* anything claiming backend agreement runs on a **population** of objects. The
  single-object version of that test passed throughout a divergence that reached
  2.2% on magnitudes and pi on phases.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from bfs2.features.cp_measure_gpu.measureobjectintensitydistribution import get_radial_zernikes_gpu

DEGREE = 6

# The 2D parity assertions run on BOTH backends on purpose. Before this change
# the CPU path delegated straight to ``cp_measure``, so a CPU-only parity test
# was the reference compared against itself and could not fail however wrong the
# GPU maths was -- which is exactly how M10 survived. The GPU variant is what
# discriminates; it needs hardware, so it carries the ``gpu`` marker.
BACKENDS = [
    pytest.param(False, id="cpu"),
    pytest.param(True, marks=pytest.mark.gpu, id="gpu"),
]


def _skip_without_gpu(use_gpu):
    if not use_gpu:
        return
    pytest.importorskip("cupy")
    from bfs2.features.cp_measure_gpu.backend import GPU_AVAILABLE

    if not GPU_AVAILABLE:
        pytest.skip("no CUDA device")


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------


def _disc(shape=(48, 52), centre=(22, 26), radius=11):
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    labels = np.zeros(shape, np.int32)
    labels[(yy - centre[0]) ** 2 + (xx - centre[1]) ** 2 <= radius**2] = 1
    return labels


def _ell(shape=(48, 52)):
    """Asymmetric: its centroid is nowhere near its minimum-enclosing-circle centre."""
    labels = np.zeros(shape, np.int32)
    labels[6:38, 8:17] = 1
    labels[6:15, 8:44] = 1
    return labels


def _pixels(shape, seed=0):
    return np.random.default_rng(seed).random(shape)


def _blob_volume(size=33, seed=0):
    """A lumpy 3D object with no symmetry to hide behind."""
    rng = np.random.default_rng(seed)
    centre = size // 2
    zz, yy, xx = np.mgrid[0:size, 0:size, 0:size]
    field = np.zeros((size, size, size))
    for _ in range(5):
        peak = rng.uniform(-5, 5, 3) + centre
        field += np.exp(-(((zz - peak[0]) ** 2 + (yy - peak[1]) ** 2 + (xx - peak[2]) ** 2) / 22.0))
    return (field > 0.5).astype(np.int32), field


def _ball_volume(size=41, radius=17):
    centre = size // 2
    zz, yy, xx = np.mgrid[0:size, 0:size, 0:size]
    offset = np.stack([zz - centre, yy - centre, xx - centre], -1).astype(float)
    return ((offset**2).sum(-1) <= radius**2).astype(np.int32), offset


def _crowded_field(seed=7, shape=(320, 320), minimum=40):
    """Dozens of objects: rotated ellipses, half of them notched into non-convex Cs.

    One object cannot show a backend disagreement that only some objects have, and
    a point-symmetric one cannot show a wrong enclosing circle at all -- both of
    which is why this had to be a *population*.
    """
    rng = np.random.default_rng(seed)
    labels = np.zeros(shape, np.int32)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    placed: list[tuple[float, float, float]] = []
    count = 0
    for _ in range(600):
        cy, cx = rng.uniform(26, shape[0] - 26), rng.uniform(26, shape[1] - 26)
        a, b = rng.uniform(7, 18), rng.uniform(7, 18)
        if any((cy - py) ** 2 + (cx - px) ** 2 < (max(a, b) + reach + 2) ** 2 for py, px, reach in placed):
            continue
        angle = rng.uniform(0, np.pi)
        cosine, sine = np.cos(angle), np.sin(angle)
        along = (yy - cy) * cosine + (xx - cx) * sine
        across = -(yy - cy) * sine + (xx - cx) * cosine
        shape_mask = (along / a) ** 2 + (across / b) ** 2 <= 1.0
        if count % 2:
            shape_mask &= ~((along > 0) & (np.abs(across) < b * rng.uniform(0.3, 0.8)))
        if shape_mask.sum() < 40:
            continue
        count += 1
        labels[shape_mask] = count
        placed.append((cy, cx, max(a, b)))
    assert count >= minimum, count
    return labels, rng.random(shape)


def _moment_vectors(result, magnitude_keys):
    """The (real, imaginary) moment behind each reported magnitude/phase pair.

    The module reports ``magnitude = |Omega| / area`` and
    ``phase = arctan2(Re, Im)``, so ``Re = magnitude sin(phase)`` and
    ``Im = magnitude cos(phase)``. Comparing the vector rather than its argument
    is the well-conditioned comparison -- see the phase-residual test.
    """
    magnitude = np.stack([result[key] for key in magnitude_keys], 1)
    phase = np.stack([result[key.replace("Magnitude", "Phase")] for key in magnitude_keys], 1)
    return magnitude * np.sin(phase), magnitude * np.cos(phase)


# ---------------------------------------------------------------------------
# 2D parity with cp_measure (M10)
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("use_gpu", BACKENDS)
@pytest.mark.parametrize(("name", "labels"), [("disc", _disc()), ("L-shape", _ell())])
def test_radial_zernikes_2d_matches_cp_measure_exactly(name, labels, use_gpu):
    """Every 2D column equals the reference's, once the disk and the convention agree.

    The two shapes separate the two pre-fix bugs. On the *disc* the centroid and
    the enclosing-circle centre coincide, so only the azimuthal convention is
    under test -- and the pre-fix phases were wrong there (-1.521 vs +1.521 for
    ``Phase_2_2``). On the *L-shape* the two disks are genuinely different, which
    is what moved magnitudes by up to 385%.

    The parity assertion comes **first**, on the public function alone. An
    earlier revision opened with an import of the private enclosing-circle
    helpers, which made the pre-fix run die on ``ImportError`` before reaching a
    single number -- that only proves a symbol was absent, not that the answer
    was wrong. The enclosing-circle cross-check that follows is a diagnostic for
    when parity does break, so it imports lazily, after the numbers have spoken.
    """
    _skip_without_gpu(use_gpu)
    reference = pytest.importorskip("cp_measure.core.measureobjectintensitydistribution")
    centrosome_morphology = pytest.importorskip("centrosome.cpmorphology")

    pixels = _pixels(labels.shape, seed=3)

    want = reference.get_radial_zernikes(labels, pixels, DEGREE)
    got = get_radial_zernikes_gpu(labels, pixels, zernike_degree=DEGREE, use_gpu=use_gpu)

    assert set(got) == set(want)
    for key in want:
        np.testing.assert_allclose(got[key], want[key], rtol=0, atol=1e-13, err_msg=f"{name}: {key}")

    # Diagnostic, not the assertion under test: parity above can only hold while
    # the disk is centrosome's, because the reference zeroes pixels at
    # ``r_square > 1`` and its support pixels sit exactly on that boundary.
    centre, radius = _enclosing_circle(labels)
    want_centre, want_radius = centrosome_morphology.minimum_enclosing_circle(
        labels, np.asarray(np.unique(labels[labels > 0]), np.int32)
    )
    assert np.array_equal(centre, want_centre), f"{name}: enclosing centre is not centrosome's"
    assert np.array_equal(radius, want_radius), f"{name}: enclosing radius is not centrosome's"


def _enclosing_circle(labels, xp=np):
    """This module's enclosing circle for every label, via its private helpers.

    Imported inside the function on purpose: a module-level import would turn
    every test that merely *mentions* the circle into an import-error test.
    """
    from bfs2.features.cp_measure_gpu.measureobjectintensitydistribution import (
        _labelled_voxels,
        _minimum_enclosing_circle,
        _run_end_candidates,
    )

    _, starts, coords, flat = _labelled_voxels(labels, xp)
    keep = _run_end_candidates(labels, xp).ravel()[flat]
    candidate_starts = xp.concatenate([xp.zeros(1, dtype=xp.int64), xp.cumsum(keep.astype(xp.int64))])[starts]
    return _minimum_enclosing_circle(coords[keep], candidate_starts, xp)


@pytest.mark.unit
@pytest.mark.parametrize("use_gpu", BACKENDS)
def test_radial_zernikes_2d_uses_the_enclosing_circle_not_the_centroid(use_gpu):
    """The unit disk is the minimum enclosing circle, which is M10's root cause.

    Stated as a property rather than a golden number: on the L-shape, feeding the
    reference the centroid-plus-maximum-radius disk that the pre-fix code used
    reproduces the pre-fix answer and *not* the current one, so the disk really
    is what changed.
    """
    _skip_without_gpu(use_gpu)
    zernike = pytest.importorskip("centrosome.zernike")
    reference = pytest.importorskip("cp_measure.core.measureobjectintensitydistribution")

    labels = _ell()
    pixels = _pixels(labels.shape, seed=3)
    coords = np.argwhere(labels > 0).astype(float)
    centroid = coords.mean(axis=0)
    max_radius = np.sqrt(((coords - centroid) ** 2).sum(-1).max())

    indexes = zernike.get_zernike_indexes(DEGREE + 1)
    normalised = (coords - centroid) / max_radius
    polynomials = zernike.construct_zernike_polynomials(normalised[:, 1], normalised[:, 0], indexes)
    weights = pixels[coords[:, 0].astype(int), coords[:, 1].astype(int)]
    real = (weights[:, None] * polynomials.real).sum(0)
    imaginary = (weights[:, None] * polynomials.imag).sum(0)
    centroid_magnitude = np.sqrt(real**2 + imaginary**2) / len(coords)

    want = reference.get_radial_zernikes(labels, pixels, DEGREE)
    got = get_radial_zernikes_gpu(labels, pixels, zernike_degree=DEGREE, use_gpu=use_gpu)

    for n, m in indexes:
        key = f"RadialDistribution_ZernikeMagnitude_{n}_{m}"
        np.testing.assert_allclose(got[key], want[key], rtol=0, atol=1e-13, err_msg=key)

    # ... and the centroid disk is a genuinely different answer, not a rounding of it.
    worst = max(
        abs(centroid_magnitude[position] - float(want[f"RadialDistribution_ZernikeMagnitude_{n}_{m}"][0]))
        for position, (n, m) in enumerate(indexes)
    )
    assert worst > 1e-3


@pytest.mark.unit
@pytest.mark.parametrize("use_gpu", BACKENDS)
def test_radial_zernikes_2d_phase_follows_the_reference_convention(use_gpu):
    """``ZernikePhase`` uses ``(y + 1j x)**m``; the conventional ``atan2(y, x)`` is wrong.

    Isolated on a disc, where the two candidate disks coincide so the phase is
    the only thing that can differ. Pre-fix, ``Phase_2_2`` came out sign-flipped
    and ``Phase_1_1`` shifted by pi/2.
    """
    _skip_without_gpu(use_gpu)
    reference = pytest.importorskip("cp_measure.core.measureobjectintensitydistribution")

    labels = _disc()
    pixels = _pixels(labels.shape, seed=11)
    want = reference.get_radial_zernikes(labels, pixels, DEGREE)
    got = get_radial_zernikes_gpu(labels, pixels, zernike_degree=DEGREE, use_gpu=use_gpu)

    phases = [key for key in want if "Phase" in key]
    assert phases
    for key in phases:
        np.testing.assert_allclose(got[key], want[key], rtol=0, atol=1e-13, err_msg=key)
    # The conventional convention would have flipped the sign of the m=2 phase.
    flipped = "RadialDistribution_ZernikePhase_2_2"
    assert abs(float(want[flipped][0])) > 1e-3, "degenerate fixture: this phase cannot detect a sign flip"


@pytest.mark.unit
@pytest.mark.parametrize("use_gpu", BACKENDS)
def test_radial_zernikes_2d_phase_residual_is_confined_to_ill_conditioned_columns(use_gpu):
    """What the phase residual against ``cp_measure`` actually is, measured not asserted away.

    Over 277 mixed shapes (five seeds of this fixture) at degree 9, **26.7%** of
    ``ZernikePhase`` entries differ from ``cp_measure`` by more than 1e-6 rad,
    with p90 = 0.160, p99 = 1.14 and a maximum of pi. Quoted alone that reads
    like a broken implementation, so this test pins the reason.

    A phase is the *argument* of a two-component vector, and an argument is
    ill-conditioned exactly where the vector is short: displacing a vector of
    length ``e`` by ``d`` moves its argument by up to ``d / e``. The
    well-conditioned quantity is the vector itself, and it agrees:
    ``|Omega_got - Omega_want|`` is at most **0.034** of that object's own
    ``ZernikeMagnitude_0_0`` (p99 = 0.012), the same size as the magnitude
    residual documented in ``_radial_zernikes_2d`` and from the same cause -- the
    reference dropping a boundary pixel or two at its ``r_square > 1`` guard.

    Both halves are asserted, so the pair cannot silently drift apart:

    1. the vector residual is bounded;
    2. every entry whose phase moves by more than half a radian sits on a column
       whose own magnitude is a small fraction of ``Magnitude_0_0`` (0.019 on
       this fixture, 0.060 over the five seeds), while columns carrying more than
       10% of it move by at most 0.078 rad (0.090 over the five seeds).

    The bounds are set on the fixture this test actually runs -- seed 7, where the
    three quantities are 0.013, 0.019 and 0.078 -- with roughly a factor of three
    of headroom each.
    """
    _skip_without_gpu(use_gpu)
    reference = pytest.importorskip("cp_measure.core.measureobjectintensitydistribution")

    labels, pixels = _crowded_field()
    want = reference.get_radial_zernikes(labels, pixels, 9)
    got = get_radial_zernikes_gpu(labels, pixels, zernike_degree=9, use_gpu=use_gpu)

    magnitude_keys = sorted(key for key in want if "Magnitude" in key)
    unit = np.abs(want["RadialDistribution_ZernikeMagnitude_0_0"])[:, None]
    want_real, want_imaginary = _moment_vectors(want, magnitude_keys)
    got_real, got_imaginary = _moment_vectors(got, magnitude_keys)
    vector_residual = np.hypot(got_real - want_real, got_imaginary - want_imaginary) / unit
    relative_magnitude = np.stack([want[key] for key in magnitude_keys], 1) / unit
    phase_residual = np.abs(
        np.angle(
            np.exp(
                1j
                * (
                    np.stack([got[key.replace("Magnitude", "Phase")] for key in magnitude_keys], 1)
                    - np.stack([want[key.replace("Magnitude", "Phase")] for key in magnitude_keys], 1)
                )
            )
        )
    )

    assert vector_residual.max() < 0.03, f"moment vectors drifted: {vector_residual.max()}"
    loud = phase_residual > 0.5
    assert loud.any(), "degenerate fixture: no phase moves enough to test the conditioning claim"
    assert relative_magnitude[loud].max() < 0.05, (
        f"a phase moved by >0.5 rad on a column carrying {relative_magnitude[loud].max():.3f} of "
        "Magnitude_0_0, which is not an ill-conditioning artefact"
    )
    strong = relative_magnitude > 0.1
    assert strong.sum() > 100, "degenerate fixture: too few well-conditioned columns"
    assert phase_residual[strong].max() < 0.2, f"well-conditioned phases moved by {phase_residual[strong].max()}"


@pytest.mark.unit
def test_minimum_enclosing_circle_matches_centrosome():
    """The enclosing circle is centrosome's: centre bit-for-bit, radius to a few ulps.

    The radius can differ in its last bits because centrosome measures it from
    whichever cocircular support point its own iteration is holding; the circle
    it describes is identical. The tolerance is measured, not guessed: over 1200
    objects from this shape family the gap reaches 5 ulps (8.6e-16 relative), and
    over 389 nucleus-sized objects on a crowded field it reaches 28 ulps
    (6.2e-15). ``rtol`` is set above the larger of the two, since the family here
    is the small one and a bound that only just fits it would be luck.
    """
    centrosome_morphology = pytest.importorskip("centrosome.cpmorphology")

    rng = np.random.default_rng(19)
    checked = 0
    for trial in range(24):
        labels = np.zeros((44, 48), np.int32)
        yy, xx = np.mgrid[0:44, 0:48]
        if trial % 4 == 0:
            cy, cx, r = rng.uniform(12, 30), rng.uniform(12, 34), rng.uniform(4, 9)
            labels[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = 1
        elif trial % 4 == 1:
            y0, x0 = rng.integers(2, 14), rng.integers(2, 14)
            labels[y0 : y0 + rng.integers(6, 20), x0 : x0 + rng.integers(6, 24)] = 1
        elif trial % 4 == 2:
            labels = _ell((44, 48))
            labels[26:40, 30:46] = 2
        else:
            for patch in rng.integers(3, 36, size=(8, 2)):
                labels[patch[0] : patch[0] + 4, patch[1] : patch[1] + 4] = 1
        if not labels.any():
            continue

        unique_labels = np.unique(labels[labels > 0])
        centre, radius = _enclosing_circle(labels)
        want_centre, want_radius = centrosome_morphology.minimum_enclosing_circle(
            labels, np.asarray(unique_labels, np.int32)
        )

        np.testing.assert_array_equal(centre, want_centre, err_msg=f"trial {trial}")
        np.testing.assert_allclose(radius, want_radius, rtol=1e-14, atol=0, err_msg=f"trial {trial}")

        # It must genuinely enclose: a not-quite-enclosing circle is the failure
        # mode of the angle-sweep algorithm and is invisible to a tolerance check.
        points = np.argwhere(labels > 0).astype(float)
        owner = np.searchsorted(unique_labels, labels[labels > 0])
        assert np.all(np.linalg.norm(points - centre[owner], axis=1) <= radius[owner] + 1e-9)
        checked += 1
    assert checked >= 20


@pytest.mark.unit
def test_radial_zernikes_2d_is_unchanged_when_the_circle_search_has_to_chunk(monkeypatch):
    """Bounding the padded candidate block must not change the circle at all.

    ``_pad_by_label`` materialises ``(labels in window) x (widest object) x 2``
    float64s, which has no size limit of its own, so the label range is split to
    stay inside the same ``_BASIS_CHUNK_BYTES`` budget the Zernike basis uses.
    Squeezing that budget until every label needs its own window is the cheapest
    way to prove the split is a memory decision and nothing more: the circle is
    bit-identical either way, on both backends, because each label's exchange
    only ever reads its own points.

    The same constant also chunks the *basis* loop, whose per-chunk sums are
    accumulated in a different order once split -- on this CPU path that is still
    bit-exact, so the reported columns are compared exactly too.
    """
    from bfs2.features.cp_measure_gpu import measureobjectintensitydistribution as module

    labels, pixels = _crowded_field(seed=3, shape=(160, 160), minimum=8)
    whole_centre, whole_radius = _enclosing_circle(labels)
    whole = get_radial_zernikes_gpu(labels, pixels, zernike_degree=4, use_gpu=False)

    monkeypatch.setattr(module, "_BASIS_CHUNK_BYTES", 1)
    assert len(module._label_chunk_bounds(int(labels.max()), 64, 2)) == int(labels.max())
    chunked_centre, chunked_radius = _enclosing_circle(labels)
    chunked = get_radial_zernikes_gpu(labels, pixels, zernike_degree=4, use_gpu=False)

    np.testing.assert_array_equal(chunked_centre, whole_centre)
    np.testing.assert_array_equal(chunked_radius, whole_radius)
    for key in whole:
        np.testing.assert_array_equal(chunked[key], whole[key], err_msg=key)


@pytest.mark.unit
def test_radial_zernikes_2d_handles_non_contiguous_labels():
    """Label ids ``{1, 5}`` work here; upstream raises ``IndexError`` on them."""
    labels = _disc()
    labels[np.ix_(range(30, 44), range(32, 48))] = 5

    got = get_radial_zernikes_gpu(labels, _pixels(labels.shape), zernike_degree=2, use_gpu=False)

    assert got["RadialDistribution_ZernikeMagnitude_0_0"].shape == (2,)
    assert np.all(np.isfinite(got["RadialDistribution_ZernikeMagnitude_0_0"]))


@pytest.mark.unit
@pytest.mark.parametrize("use_gpu", BACKENDS)
def test_radial_zernikes_2d_empty_labels_returns_the_full_schema(use_gpu):
    """No objects still yields every column, as zero-length arrays, like the reference."""
    _skip_without_gpu(use_gpu)
    reference = pytest.importorskip("cp_measure.core.measureobjectintensitydistribution")

    labels = np.zeros((20, 20), np.int32)
    pixels = _pixels(labels.shape)

    got = get_radial_zernikes_gpu(labels, pixels, zernike_degree=2, use_gpu=use_gpu)

    assert set(got) == set(reference.get_radial_zernikes(labels, pixels, 2))
    assert all(value.shape == (0,) for value in got.values())


@pytest.mark.unit
@pytest.mark.parametrize("ndim", [2, 3])
def test_radial_zernikes_accepts_a_boolean_mask(ndim):
    """A bool mask is a one-object label image, not a dtype error."""
    if ndim == 2:
        labels, pixels = _disc(), _pixels((48, 52), seed=2)
    else:
        labels, pixels = _blob_volume(seed=3)

    from_bool = get_radial_zernikes_gpu(labels.astype(bool), pixels, zernike_degree=2, use_gpu=False)
    from_int = get_radial_zernikes_gpu(labels, pixels, zernike_degree=2, use_gpu=False)

    assert set(from_bool) == set(from_int)
    for key in from_int:
        np.testing.assert_array_equal(from_bool[key], from_int[key])


@pytest.mark.unit
def test_radial_zernikes_refuses_use_gpu_without_a_device(monkeypatch):
    """Asking for the GPU on a machine that has none is an error, not a silent fallback."""
    from bfs2.features.cp_measure_gpu import measureobjectintensitydistribution as module

    monkeypatch.setattr(module, "GPU_AVAILABLE", False)

    with pytest.raises(RuntimeError, match="GPU requested but not available"):
        get_radial_zernikes_gpu(_disc(), _pixels((48, 52)), use_gpu=True)


# ---------------------------------------------------------------------------
# 3D Zernike invariants (N07)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_radial_zernikes_3d_is_measured_not_refused():
    """A 3D mask produces (n, l) invariant columns and never the 2D (n, m) columns."""
    labels, field = _blob_volume()

    got = get_radial_zernikes_gpu(labels, field, zernike_degree=DEGREE, use_gpu=False)

    assert got, "3D returned nothing"
    assert all("Zernike3DInvariant" in key for key in got)
    assert not [key for key in got if "ZernikeMagnitude" in key or "ZernikePhase" in key]
    # (n, l) with n - l even: one column per pair, not per (n, m).
    expected = {
        f"RadialDistribution_Zernike3DInvariant_{n}_{ell}" for n in range(DEGREE + 1) for ell in range(n % 2, n + 1, 2)
    }
    assert set(got) == expected
    assert all(np.all(np.isfinite(value)) and value.shape == (1,) for value in got.values())


@pytest.mark.unit
def test_solid_harmonics_match_scipy():
    """The Cartesian recurrence really produces ``r**l Y_l^m``."""
    special = pytest.importorskip("scipy.special")
    from bfs2.features.cp_measure_gpu.measureobjectintensitydistribution import _solid_harmonics

    rng = np.random.default_rng(3)
    points = rng.normal(size=(500, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    points *= rng.uniform(0.05, 1.0, (500, 1)) ** (1 / 3)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    r_square = x * x + y * y + z * z
    radius = np.sqrt(r_square)
    polar = np.arccos(np.clip(z / radius, -1, 1))
    azimuth = np.arctan2(y, x)

    ell_max = 6
    real, imaginary = _solid_harmonics(x, y, z, r_square, ell_max, np)

    for ell in range(ell_max + 1):
        for m in range(ell + 1):
            want = special.sph_harm_y(ell, m, polar, azimuth) * radius**ell
            slot = ell * (ell + 1) // 2 + m
            np.testing.assert_allclose(real[:, slot], want.real, rtol=1e-11, atol=1e-13)
            np.testing.assert_allclose(imaginary[:, slot], want.imag, rtol=1e-11, atol=1e-13)


@pytest.mark.unit
def test_radial_jacobi_matches_scipy():
    """The radial factor is ``P_k^(0, l + 1/2)(2 r**2 - 1)``, the weight that makes it orthogonal."""
    special = pytest.importorskip("scipy.special")
    from bfs2.features.cp_measure_gpu.measureobjectintensitydistribution import (
        _radial_jacobi,
        _zernike3d_indexes,
    )

    r_square = np.linspace(0.0, 1.0, 257)
    pairs, _ = _zernike3d_indexes(8)

    got = _radial_jacobi(r_square, pairs, np)

    for index, (n, ell) in enumerate(pairs):
        want = special.eval_jacobi((n - ell) // 2, 0.0, ell + 0.5, 2.0 * r_square - 1.0)
        np.testing.assert_allclose(got[:, index], want, rtol=1e-11, atol=1e-13, err_msg=f"(n,l)=({n},{ell})")


@pytest.mark.unit
def test_zernike3d_basis_is_orthonormal_on_the_unit_ball():
    """``int_ball Z_nlm conj(Z_n'l'm') dV = delta``, by Gauss-Legendre quadrature.

    This is what makes the moments genuine expansion coefficients rather than
    arbitrary polynomial sums, so it is the check that a wrong normalisation
    constant or a wrong radial weight cannot survive.
    """
    from bfs2.features.cp_measure_gpu.measureobjectintensitydistribution import (
        _radial_jacobi,
        _solid_harmonics,
        _zernike3d_indexes,
    )

    order = 4
    pairs, triples = _zernike3d_indexes(order)
    nodes, weights = np.polynomial.legendre.leggauss(24)
    radius = 0.5 * (nodes + 1)
    radial_weight = 0.5 * weights
    cosines, angular_weight = np.polynomial.legendre.leggauss(24)
    polar = np.arccos(cosines)
    azimuth = 2 * np.pi * np.arange(24) / 24

    grid_r, grid_t, grid_p = np.meshgrid(radius, polar, azimuth, indexing="ij")
    volume = (radial_weight[:, None, None] * grid_r**2 * angular_weight[None, :, None] * (2 * np.pi / 24)).ravel()
    grid_r, grid_t, grid_p = grid_r.ravel(), grid_t.ravel(), grid_p.ravel()
    x = grid_r * np.sin(grid_t) * np.cos(grid_p)
    y = grid_r * np.sin(grid_t) * np.sin(grid_p)
    z = grid_r * np.cos(grid_t)
    r_square = x * x + y * y + z * z

    real, imaginary = _solid_harmonics(x, y, z, r_square, max(ell for _, ell in pairs), np)
    jacobi = _radial_jacobi(r_square, pairs, np)
    pair_of = [pairs.index((n, ell)) for n, ell, _ in triples]
    slot_of = [ell * (ell + 1) // 2 + m for _, ell, m in triples]
    scaling = np.array([np.sqrt(2 * n + 3) for n, _, _ in triples])
    positive = (jacobi[:, pair_of] * (real[:, slot_of] + 1j * imaginary[:, slot_of])) * scaling

    basis = []
    for index, (_, _, m) in enumerate(triples):
        basis.append(positive[:, index])
        if m > 0:  # Y_l^-m = (-1)**m conj(Y_l^m)
            basis.append((-1) ** m * np.conj(positive[:, index]))
    basis = np.array(basis)

    gram = (basis * volume) @ basis.conj().T
    np.testing.assert_allclose(gram, np.eye(basis.shape[0]), rtol=0, atol=1e-10)


@pytest.mark.unit
@pytest.mark.parametrize(("name", "axes"), [("z", (1, 2)), ("y", (0, 2)), ("x", (0, 1))])
def test_zernike3d_invariants_survive_a_90_degree_rotation(name, axes):
    """The descriptors are unchanged by a rotation the voxel grid represents exactly.

    A 90-degree turn maps voxel centres onto voxel centres, so the object is
    resampled without any interpolation error and invariance must hold to
    round-off, not to a few percent. Turning about x or y genuinely mixes the
    ``m`` components (a turn about z alone would not), so this fails for any
    implementation that reports individual ``Omega_nl^m`` instead of their norm.
    """
    labels, field = _blob_volume(seed=2)
    base = get_radial_zernikes_gpu(labels, field, zernike_degree=DEGREE, use_gpu=False)

    turned = get_radial_zernikes_gpu(
        np.ascontiguousarray(np.rot90(labels, 1, axes)),
        np.ascontiguousarray(np.rot90(field, 1, axes)),
        zernike_degree=DEGREE,
        use_gpu=False,
    )

    scale = max(float(abs(value[0])) for value in base.values())
    for key in base:
        assert abs(float(turned[key][0]) - float(base[key][0])) < 1e-10 * scale, f"{name}: {key}"


@pytest.mark.unit
def test_zernike3d_invariants_survive_an_arbitrary_rotation():
    """Invariance under a rotation that is not a grid symmetry.

    The support is a centred ball, identical in both runs, so the normalising
    centroid and radius are identical and the only difference is the intensity.
    The intensity is evaluated analytically at the voxel centres of the rotated
    frame, so there is no interpolation error either.

    It has to fall away before the ball's edge. A voxelised ball is only
    invariant under the 48 octahedral symmetries, so intensity sitting on its
    jagged rim is integrated over a slightly different region after a general
    rotation -- that, not the descriptors, is what limits agreement: the same
    test with the intensity spread out to the rim gives 1e-3 instead of the 4e-6
    it gives when the intensity has decayed by then.
    """
    labels, offset = _ball_volume()
    rng = np.random.default_rng(11)
    centres = rng.uniform(-6, 6, size=(4, 3))
    amplitudes = rng.uniform(0.5, 2.0, size=4)

    def field(points):
        out = np.zeros(points.shape[:-1])
        for amplitude, centre in zip(amplitudes, centres, strict=True):
            out += amplitude * np.exp(-((points - centre) ** 2).sum(-1) / 9.0)
        return out

    angle = 0.7
    axis = np.array([0.3, -0.5, 0.81])
    axis /= np.linalg.norm(axis)
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rotation = np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)

    base = get_radial_zernikes_gpu(labels, field(offset), zernike_degree=DEGREE, use_gpu=False)
    turned = get_radial_zernikes_gpu(labels, field(offset @ rotation), zernike_degree=DEGREE, use_gpu=False)

    scale = max(float(abs(value[0])) for value in base.values())
    for key in base:
        assert abs(float(turned[key][0]) - float(base[key][0])) < 1e-4 * scale, key


@pytest.mark.unit
def test_zernike3d_uniform_sphere_matches_its_analytic_value():
    """A uniform object has ``F_00 = sqrt(3) / (2 sqrt(pi)) * volume``, and a sphere has little else.

    ``Z_000`` is the constant ``sqrt(3) Y_0^0``, so for uniform intensity the
    zeroth moment is that constant times the object's volume in unit-ball units
    -- an identity with no discretisation error, which pins the normalisation
    constant exactly. Every other descriptor of a centred sphere must be small:
    the ``l > 0`` ones because it is isotropic, the ``l == 0, n > 0`` ones
    because a filled ball is the constant function, which is ``Z_000`` itself.
    """
    labels, _ = _ball_volume(size=49, radius=21)
    intensity = np.ones(labels.shape)

    got = get_radial_zernikes_gpu(labels, intensity, zernike_degree=4, use_gpu=False)

    coords = np.argwhere(labels > 0).astype(float)
    radius = np.sqrt(((coords - coords.mean(axis=0)) ** 2).sum(-1).max())
    want = np.sqrt(3) / (2 * np.sqrt(np.pi)) * len(coords) / radius**3
    zeroth = float(got["RadialDistribution_Zernike3DInvariant_0_0"][0])
    assert abs(zeroth - want) < 1e-9 * want

    others = [float(value[0]) for key, value in got.items() if not key.endswith("_0_0")]
    assert max(abs(value) for value in others) < 0.02 * zeroth


# ---------------------------------------------------------------------------
# The 3D ground truth: a uniform solid ELLIPSOID.
#
# A centred sphere is a degenerate check. It is rotationally symmetric, so every
# l > 0 moment vanishes, rotation invariance holds for any implementation, and
# the whole m-summation is exercised by nothing. Wrong l indexing, a broken
# solid-harmonic phase or a mishandled fold over m all reproduce sphere values
# perfectly. An ellipsoid does not let any of that through, and -- unlike every
# other 3D shape -- it has an exact closed-form answer.
#
# DERIVATION (used by ``_ellipsoid_invariants`` below).
#
# 1. Geometric moments. For E = {(x/A)^2 + (y/B)^2 + (z/C)^2 <= 1} with unit
#    density, substituting x = A u, y = B v, z = C w maps E onto the unit ball
#    with Jacobian ABC:
#         M_pqr = A^(p+1) B^(q+1) C^(r+1) * I_pqr,  I_pqr = int_ball u^p v^q w^r.
#    I_pqr vanishes unless p, q and r are all even, since an odd power is odd
#    under reflection in that coordinate plane, which the ball respects. For even
#    exponents, compare the Gaussian integral evaluated twice:
#         int_{R^3} |u|^p |v|^q |w|^r e^{-|x|^2} dx = G(p) G(q) G(r),
#             G(a) = Gamma((a+1)/2)                       [separable, 1D each]
#         = int_0^inf s^(p+q+r+2) e^{-s^2} ds * S = Gamma(T/2)/2 * S,  T = p+q+r+3
#             where S is the same integrand over the unit sphere  [polar form]
#    so S = 2 G(p)G(q)G(r) / Gamma(T/2), and radial integration over the ball
#    contributes int_0^1 s^(T-1) ds = 1/T:
#         I_pqr = 2 G(p) G(q) G(r) / (T * Gamma(T/2)).
#    Check: p=q=r=0 gives 2 pi^(3/2) / (3 Gamma(3/2)) = 4 pi / 3.
#
# 2. Z_nlm is a polynomial, so the moment is a finite linear combination.
#    R_nl(r) = sqrt(2n+3) r^l P_k^(0, l+1/2)(2 r^2 - 1) with k = (n-l)/2, and the
#    Jacobi factor is a polynomial in r^2 = x^2+y^2+z^2. For the angular part,
#    with the Condon-Shortley phase that ``scipy.special.sph_harm_y`` carries,
#         P_l^m(w) = (-1)^m (1 - w^2)^(m/2) Q(w),   Q = d^m P_l / dw^m,
#    and putting w = z/r, using (1 - w^2)^(m/2) e^(i m phi) r^m = (x + i y)^m,
#         r^l Y_l^m = N (-1)^m (x + i y)^m sum_s q_s z^s (x^2+y^2+z^2)^((l-m-s)/2)
#    with N = sqrt((2l+1)(l-m)! / (4 pi (l+m)!)) and q_s the coefficients of Q;
#    l - m - s is even by the parity of P_l, so every exponent is an integer and
#    the whole thing is a polynomial in x, y, z with no square roots left.
#
# 3. Omega_nl^m = int_E conj(Z_nlm) dV = sum_pqr conj(chi_pqr) M_pqr, and
#    F_nl = sqrt(|Omega^0|^2 + 2 sum_{m>0} |Omega^m|^2) for a real object.
#
# Step 2 is checked against ``scipy.special.sph_harm_y`` inside the test, so the
# reference is a derivation with an independent cross-check and not an assertion.
# ---------------------------------------------------------------------------

_ELLIPSOID_RATIOS = (1.0, 0.6, 0.35)


def _poly_mul(left, right):
    out: dict[tuple[int, int, int], complex] = {}
    for (p1, q1, r1), c1 in left.items():
        for (p2, q2, r2), c2 in right.items():
            key = (p1 + p2, q1 + q2, r1 + r2)
            out[key] = out.get(key, 0j) + c1 * c2
    return out


def _poly_pow(base, exponent):
    out: dict[tuple[int, int, int], complex] = {(0, 0, 0): 1 + 0j}
    for _ in range(exponent):
        out = _poly_mul(out, base)
    return out


_R_SQUARE_POLY = {(2, 0, 0): 1 + 0j, (0, 2, 0): 1 + 0j, (0, 0, 2): 1 + 0j}
_X_PLUS_IY_POLY = {(1, 0, 0): 1 + 0j, (0, 1, 0): 1j}


def _solid_harmonic_poly(ell, m):
    """``r**l Y_l^m`` as ``{(p, q, r): coefficient}`` -- derivation step 2 above."""
    legendre = np.polynomial.legendre.Legendre.basis(ell).convert(kind=np.polynomial.Polynomial)
    derivative = legendre.deriv(m).coef if m else legendre.coef
    norm = np.sqrt((2 * ell + 1) * math.factorial(ell - m) / (4 * np.pi * math.factorial(ell + m)))
    angular: dict[tuple[int, int, int], complex] = {}
    for power, coefficient in enumerate(derivative):
        if coefficient == 0:
            continue
        assert (ell - m - power) % 2 == 0
        term = _poly_mul({(0, 0, power): complex(coefficient)}, _poly_pow(_R_SQUARE_POLY, (ell - m - power) // 2))
        for key, value in term.items():
            angular[key] = angular.get(key, 0j) + value
    scaled = _poly_mul(_poly_pow(_X_PLUS_IY_POLY, m), angular)
    return {key: value * norm * (-1) ** m for key, value in scaled.items()}


def _zernike3d_poly(n, ell, m, special):
    """``Z_nlm`` as ``{(p, q, r): coefficient}``."""
    jacobi = special.jacobi((n - ell) // 2, 0.0, ell + 0.5)  # a poly1d in t
    in_r_square = np.polynomial.Polynomial(jacobi.coefficients[::-1])(np.polynomial.Polynomial([-1.0, 2.0]))
    radial: dict[tuple[int, int, int], complex] = {}
    for power, coefficient in enumerate(in_r_square.coef):
        if coefficient:
            for key, value in _poly_pow(_R_SQUARE_POLY, power).items():
                radial[key] = radial.get(key, 0j) + complex(coefficient) * value
    product = _poly_mul(radial, _solid_harmonic_poly(ell, m))
    return {key: value * np.sqrt(2 * n + 3) for key, value in product.items()}


def _ellipsoid_geometric_moment(p, q, r, semi_axes):
    """``int_E x**p y**q z**r dV`` for a uniform solid ellipsoid -- derivation step 1."""
    if p % 2 or q % 2 or r % 2:
        return 0.0
    total = p + q + r + 3
    unit_ball = (
        2.0
        * math.gamma((p + 1) / 2)
        * math.gamma((q + 1) / 2)
        * math.gamma((r + 1) / 2)
        / (total * math.gamma(total / 2))
    )
    a, b, c = semi_axes
    return a ** (p + 1) * b ** (q + 1) * c ** (r + 1) * unit_ball


def _ellipsoid_invariants(order, semi_axes, special):
    """Exact ``F_nl`` of a uniform solid ellipsoid -- derivation step 3."""
    out = {}
    for n in range(order + 1):
        for ell in range(n % 2, n + 1, 2):
            total = 0.0
            for m in range(ell + 1):
                moment = 0j
                for (p, q, r), coefficient in _zernike3d_poly(n, ell, m, special).items():
                    geometric = _ellipsoid_geometric_moment(p, q, r, semi_axes)
                    if geometric:
                        moment += np.conj(coefficient) * geometric
                total += (1.0 if m == 0 else 2.0) * abs(moment) ** 2
            out[(n, ell)] = np.sqrt(total)
    return out


def _voxel_ellipsoid(semi_major, ratios=_ELLIPSOID_RATIOS, z_over_xy=1.0):
    """Uniform ellipsoid of semi-axes ``semi_major * ratios`` um, sampled on a grid
    whose Z step is ``z_over_xy`` times its (unit) XY step."""
    a, b, c = (semi_major * ratio for ratio in ratios)
    half = (int(np.ceil(a / z_over_xy)) + 2, int(np.ceil(b)) + 2, int(np.ceil(c)) + 2)
    zz, yy, xx = np.mgrid[-half[0] : half[0] + 1, -half[1] : half[1] + 1, -half[2] : half[2] + 1].astype(float)
    inside = (zz * z_over_xy / a) ** 2 + (yy / b) ** 2 + (xx / c) ** 2 <= 1.0
    return inside.astype(np.int32)


def _normalising_radius(labels):
    """The module's own normalisation: largest distance from the voxel centroid."""
    coords = np.argwhere(labels > 0).astype(float)
    return float(np.sqrt(((coords - coords.mean(axis=0)) ** 2).sum(-1).max()))


@pytest.mark.unit
def test_zernike3d_cartesian_expansion_reproduces_scipy_spherical_harmonics():
    """The reference's step 2 is a real derivation: check it against ``scipy``.

    Everything the ellipsoid tests assert rests on ``Z_nlm`` being the polynomial
    written out above, so that claim is verified on its own before it is used --
    against ``scipy.special.sph_harm_y`` and ``eval_jacobi``, which know nothing
    about this module.
    """
    special = pytest.importorskip("scipy.special")

    rng = np.random.default_rng(0)
    points = rng.normal(size=(300, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    points *= rng.uniform(0.2, 1.0, (300, 1))
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    radius = np.linalg.norm(points, axis=1)

    worst = 0.0
    for n in range(5):
        for ell in range(n % 2, n + 1, 2):
            for m in range(ell + 1):
                got = np.zeros(len(points), complex)
                for (p, q, r), coefficient in _zernike3d_poly(n, ell, m, special).items():
                    got += coefficient * x**p * y**q * z**r
                want = (
                    np.sqrt(2 * n + 3)
                    * radius**ell
                    * special.eval_jacobi((n - ell) // 2, 0.0, ell + 0.5, 2 * radius**2 - 1)
                    * special.sph_harm_y(ell, m, np.arccos(z / radius), np.arctan2(y, x))
                )
                worst = max(worst, np.abs(got - want).max() / np.abs(want).max())
    assert worst < 1e-11, worst

    # ...and the closed-form geometric moments really are the ellipsoid's.
    assert abs(_ellipsoid_geometric_moment(0, 0, 0, (1.3, 0.7, 0.4)) - 4 / 3 * np.pi * 1.3 * 0.7 * 0.4) < 1e-14
    assert abs(_ellipsoid_geometric_moment(2, 0, 0, (1.3, 0.7, 0.4)) - 4 / 15 * np.pi * 1.3**3 * 0.7 * 0.4) < 1e-14


@pytest.mark.unit
def test_zernike3d_uniform_ellipsoid_matches_its_analytic_moments():
    """Every descriptor of a voxelised ellipsoid converges to the exact analytic value.

    The only error between the two is that the mask is a voxelisation of the
    ellipsoid rather than the ellipsoid: measured, the worst relative error falls
    0.023 -> 0.010 -> 0.0037 -> 0.0028 as the semi-major axis goes 10 -> 16 -> 24
    -> 34 voxels, which is the series the loop below actually measures. Both the level at the finest grid and the monotone decrease are
    asserted, because a wrong constant would sit at a floor instead of converging.

    The reference is normalised by the *same* radius the module uses, so what is
    under test is the moment machinery and not the choice of normalising ball.

    This is the test a wrong ``l`` index or a broken fold over ``m`` fails: see
    the l > 0 magnitudes asserted at the end, which the sphere test cannot see
    because for a sphere they are all zero. Measured by mutating the module and
    re-running the 3D suite:

    ==========================================================  ======  ======  =========
    injected bug                                                sphere  90-deg  ellipsoid
    ==========================================================  ======  ======  =========
    the fold over m forgets to double-count \\|m\\| > 0            pass    FAIL    FAIL
    every m reads the m = 0 harmonic                            FAIL    FAIL    FAIL
    l dropped from the radial polynomial (beta = 1/2 always)    pass    pass    FAIL
    l mis-indexed in the radial-to-triple gather                pass    pass    FAIL
    ==========================================================  ======  ======  =========

    The last two are exactly the "wrong l indexing" the sphere cannot see -- and
    neither can rotation invariance, because a wrong-but-consistent radial factor
    is still rotation invariant. Only the analytic ellipsoid catches them.
    """
    special = pytest.importorskip("scipy.special")

    order = 4
    errors = []
    for semi_major in (10, 16, 24, 34):
        labels = _voxel_ellipsoid(semi_major)
        got = get_radial_zernikes_gpu(labels, np.ones(labels.shape), zernike_degree=order, use_gpu=False)
        radius = _normalising_radius(labels)
        want = _ellipsoid_invariants(order, tuple(semi_major * r / radius for r in _ELLIPSOID_RATIOS), special)
        unit = want[(0, 0)]
        errors.append(
            max(
                abs(float(got[f"RadialDistribution_Zernike3DInvariant_{n}_{ell}"][0]) - value) / unit
                for (n, ell), value in want.items()
            )
        )

    assert errors[-1] < 5e-3, errors
    assert all(later < earlier for earlier, later in zip(errors[:-1], errors[1:], strict=True)), errors

    # Wrong-l detection: these are the descriptors a sphere cannot provide. If
    # l were mis-indexed, or the m-summation folded the wrong terms together,
    # the values above could not land on the analytic ones -- and the assertion
    # here is what guarantees there is something to get wrong.
    labels = _voxel_ellipsoid(24)
    got = get_radial_zernikes_gpu(labels, np.ones(labels.shape), zernike_degree=order, use_gpu=False)
    unit = float(got["RadialDistribution_Zernike3DInvariant_0_0"][0])
    for key, floor in (("2_0", 1.0), ("2_2", 0.4), ("4_0", 0.4), ("4_2", 0.5), ("4_4", 0.2)):
        value = float(got[f"RadialDistribution_Zernike3DInvariant_{key}"][0]) / unit
        assert value > floor, f"F_{key} is only {value:.4f} x F_00: the l > 0 basis is not being exercised"
    # Odd n vanishes for a centrally symmetric object, which is a second, free
    # structural check on the (n, l) indexing.
    for key in ("1_1", "3_1", "3_3"):
        assert abs(float(got[f"RadialDistribution_Zernike3DInvariant_{key}"][0])) < 1e-12 * unit


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "axis"),
    # Named in the harmonics' frame, where array axis 0 is z and axis 2 is x --
    # the same convention as the 90-degree test above. Getting this backwards
    # would silently mean "we only ever turned about the polar axis".
    [("z", (1.0, 0.0, 0.0)), ("y", (0.0, 1.0, 0.0)), ("x", (0.0, 0.0, 1.0))],
)
def test_zernike3d_ellipsoid_invariants_survive_an_arbitrary_rotation(name, axis):
    """Rotating a genuinely triaxial ellipsoid leaves ``F_nl`` alone.

    On a sphere this holds vacuously -- only ``l = 0`` is non-zero and nothing is
    mixed. On a triaxial ellipsoid every rotation redistributes weight across the
    ``2l + 1`` values of ``m`` within each ``(n, l)``, so this is the test that
    the ``m``-summation and the solid-harmonic phases are right. Turning about x
    and y matters as much as about z: a z-rotation only multiplies each
    ``Omega^m`` by a phase, which an implementation reporting individual
    ``Omega^m`` would survive.

    The ellipsoid is re-voxelised in the rotated frame rather than interpolated,
    so the only difference between the two masks is where the boundary lands on
    the grid; the residual is that voxelisation, not the descriptors. It is
    dominated by ``F_00``, which is volume over normalising-radius cubed and so
    reads every boundary voxel, and it falls with resolution -- measured worst
    case over the three axes: 0.039 at a semi-major of 24 voxels, 0.017 at 34,
    0.010 at 44. A broken ``m``-summation moves these by order 1, so the bound
    below separates the two by more than an order of magnitude.
    """
    special = pytest.importorskip("scipy.special")

    order = 4
    semi_axes = np.array([34.0 * ratio for ratio in _ELLIPSOID_RATIOS])
    angle = 0.63
    unit_axis = np.array(axis) / np.linalg.norm(axis)
    cross = np.array(
        [
            [0.0, -unit_axis[2], unit_axis[1]],
            [unit_axis[2], 0.0, -unit_axis[0]],
            [-unit_axis[1], unit_axis[0], 0.0],
        ]
    )
    rotation = np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)

    half = int(np.ceil(semi_axes.max())) + 2
    grid = np.stack(np.mgrid[-half : half + 1, -half : half + 1, -half : half + 1], -1).astype(float)
    upright = ((grid / semi_axes) ** 2).sum(-1) <= 1.0
    turned = (((grid @ rotation) / semi_axes) ** 2).sum(-1) <= 1.0

    base = get_radial_zernikes_gpu(
        upright.astype(np.int32), np.ones(upright.shape), zernike_degree=order, use_gpu=False
    )
    moved = get_radial_zernikes_gpu(turned.astype(np.int32), np.ones(turned.shape), zernike_degree=order, use_gpu=False)

    unit = float(base["RadialDistribution_Zernike3DInvariant_0_0"][0])
    for key in base:
        assert abs(float(moved[key][0]) - float(base[key][0])) < 0.03 * unit, f"{name}: {key}"

    # The rotation is not a symmetry of the grid, so it has genuinely moved the
    # object; and the descriptors it must preserve are large, not near zero.
    assert not np.array_equal(upright, turned)
    analytic = _ellipsoid_invariants(order, tuple(semi_axes / semi_axes.max()), special)
    assert analytic[(2, 0)] / analytic[(0, 0)] > 1.0


@pytest.mark.unit
def test_zernike3d_ellipsoid_converges_to_the_sphere_as_its_axes_equalise():
    """The two 3D fixtures are the same test at two ends of one family.

    As b, c -> a every descriptor beyond ``F_00`` must fall away to the sphere's
    (which are zero up to voxelisation). That link is what stops the sphere test
    and the ellipsoid test from being two unrelated numbers that happen to both
    pass. Measured, the largest of them goes 1.159 -> 0.549 -> 0.155 -> 0.036 for
    axis ratios (1, .6, .35), (1, .85, .75), (1, .96, .94), (1, .99, .99), and
    0.0047 for the sphere itself.
    """
    order = 4
    previous = None
    for ratios in ((1.0, 0.6, 0.35), (1.0, 0.85, 0.75), (1.0, 0.96, 0.94), (1.0, 0.99, 0.99)):
        labels = _voxel_ellipsoid(24, ratios)
        got = get_radial_zernikes_gpu(labels, np.ones(labels.shape), zernike_degree=order, use_gpu=False)
        unit = float(got["RadialDistribution_Zernike3DInvariant_0_0"][0])
        anisotropy = max(
            abs(float(got[f"RadialDistribution_Zernike3DInvariant_{key}"][0])) / unit
            for key in ("2_0", "2_2", "4_0", "4_2", "4_4")
        )
        assert previous is None or anisotropy < previous, (ratios, anisotropy, previous)
        previous = anisotropy

    sphere = _voxel_ellipsoid(24, (1.0, 1.0, 1.0))
    got = get_radial_zernikes_gpu(sphere, np.ones(sphere.shape), zernike_degree=order, use_gpu=False)
    unit = float(got["RadialDistribution_Zernike3DInvariant_0_0"][0])
    limit = max(
        abs(float(got[f"RadialDistribution_Zernike3DInvariant_{key}"][0])) / unit
        for key in ("2_0", "2_2", "4_0", "4_2", "4_4")
    )
    assert limit < 0.02
    assert previous < 0.05, previous
    assert previous > limit

    # ...and the sphere's own F_00 is the analytic uniform-object value, which is
    # what the a -> b -> c limit is converging *to*.
    coords = np.argwhere(sphere > 0)
    radius = _normalising_radius(sphere)
    assert abs(unit - np.sqrt(3) / (2 * np.sqrt(np.pi)) * len(coords) / radius**3) < 1e-9 * unit


@pytest.mark.unit
def test_zernike3d_same_physical_ellipsoid_matches_across_anisotropic_sampling():
    """A lattice stack and a confocal stack of one cell must give one answer.

    3D distances used to be measured in voxels, isotropically, so the unit
    normalisation ball was an *ellipsoid* in the specimen and the descriptors
    encoded the Z step as much as the cell. Measured on the ellipsoid fixture at
    ``voxel_z_um / voxel_xy_um`` of 1.5, 2 and 3, ignoring the spacing moves the
    descriptors by **1.23, 1.43 and 0.65 times F_00** -- larger than the
    quantity being measured, and silent.

    Declaring the spacing removes it: the same physical ellipsoid then agrees to
    2% across all four samplings, which is the voxelisation error of a stack with
    a third as many Z planes and nothing more.

    Both halves are asserted. The first is why the parameter has to exist; the
    second is that it works.
    """
    order = 4
    isotropic = _voxel_ellipsoid(24, z_over_xy=1.0)
    reference = get_radial_zernikes_gpu(
        isotropic, np.ones(isotropic.shape), zernike_degree=order, use_gpu=False, voxel_z_um=1.0, voxel_xy_um=1.0
    )
    unit = float(reference["RadialDistribution_Zernike3DInvariant_0_0"][0])

    # Declaring an isotropic spacing must be exactly the same as declaring none.
    plain = get_radial_zernikes_gpu(isotropic, np.ones(isotropic.shape), zernike_degree=order, use_gpu=False)
    for key in reference:
        np.testing.assert_array_equal(reference[key], plain[key], err_msg=key)

    for z_over_xy in (1.5, 2.0, 3.0):
        labels = _voxel_ellipsoid(24, z_over_xy=z_over_xy)
        ignored = get_radial_zernikes_gpu(labels, np.ones(labels.shape), zernike_degree=order, use_gpu=False)
        declared = get_radial_zernikes_gpu(
            labels,
            np.ones(labels.shape),
            zernike_degree=order,
            use_gpu=False,
            voxel_z_um=z_over_xy,
            voxel_xy_um=1.0,
        )
        silent = max(abs(float(ignored[key][0]) - float(reference[key][0])) for key in reference) / unit
        corrected = max(abs(float(declared[key][0]) - float(reference[key][0])) for key in reference) / unit
        assert silent > 0.5, f"z:xy={z_over_xy}: fixture no longer demonstrates the hazard ({silent})"
        assert corrected < 0.05, f"z:xy={z_over_xy}: still {corrected:.3f} x F_00 apart after declaring the spacing"

    # A non-positive or half-specified spacing means "unknown", not "zero".
    for kwargs in ({"voxel_z_um": 0.0, "voxel_xy_um": 1.0}, {"voxel_z_um": 2.0}, {"voxel_xy_um": 1.0}):
        fallback = get_radial_zernikes_gpu(
            isotropic, np.ones(isotropic.shape), zernike_degree=order, use_gpu=False, **kwargs
        )
        for key in reference:
            np.testing.assert_array_equal(fallback[key], plain[key], err_msg=f"{kwargs}: {key}")


@pytest.mark.unit
def test_zernike3d_reconstruction_error_falls_with_order():
    """The moments are expansion coefficients: more of them reconstruct the image better.

    Measured on a ball support, so the voxel sum really is an integral over the
    unit ball and the truncated series is an orthogonal projection.
    """
    from bfs2.features.cp_measure_gpu.measureobjectintensitydistribution import (
        _labelled_voxels,
        _radial_jacobi,
        _solid_harmonics,
        _zernike3d_indexes,
    )

    labels, offset = _ball_volume(size=37, radius=15)
    rng = np.random.default_rng(5)
    field = np.zeros(labels.shape)
    for _ in range(4):
        peak = rng.uniform(-7, 7, 3)
        field += rng.uniform(0.5, 2.0) * np.exp(-((offset - peak) ** 2).sum(-1) / 30.0)

    _, _, coords, flat = _labelled_voxels(labels, np)
    centred = coords - coords.mean(axis=0)
    radius = np.sqrt((centred**2).sum(-1).max())
    unit = centred / radius
    values = field.ravel()[flat]
    z, y, x = unit[:, 0], unit[:, 1], unit[:, 2]
    r_square = x * x + y * y + z * z

    errors = []
    for order in (0, 2, 4, 6, 8):
        pairs, triples = _zernike3d_indexes(order)
        real, imaginary = _solid_harmonics(x, y, z, r_square, max(ell for _, ell in pairs), np)
        jacobi = _radial_jacobi(r_square, pairs, np)
        pair_of = [pairs.index((n, ell)) for n, ell, _ in triples]
        slot_of = [ell * (ell + 1) // 2 + m for _, ell, m in triples]
        scaling = np.array([np.sqrt(2 * n + 3) for n, _, _ in triples])
        basis = (jacobi[:, pair_of] * (real[:, slot_of] + 1j * imaginary[:, slot_of])) * scaling
        moments = (values[:, None] * np.conj(basis)).sum(0) / radius**3

        rebuilt = np.zeros(values.size, complex)
        for index, (_, _, m) in enumerate(triples):
            rebuilt += moments[index] * basis[:, index]
            if m > 0:
                rebuilt += np.conj(moments[index]) * np.conj(basis[:, index])
        errors.append(np.linalg.norm(values - rebuilt.real) / np.linalg.norm(values))

    assert all(later < earlier for earlier, later in zip(errors[:-1], errors[1:], strict=True)), errors
    assert errors[-1] < 0.25 * errors[0]


@pytest.mark.unit
def test_zernike3d_separates_shapes_a_sphere_cannot():
    """The invariants are informative, not just invariant: an ellipsoid is not a ball.

    Rotation invariance alone is satisfied by any constant, so this checks the
    descriptors actually move when the shape does.
    """
    ball, offset = _ball_volume(size=41, radius=15)
    squashed = (
        ((offset[..., 0] / 8.0) ** 2 + (offset[..., 1] / 15.0) ** 2 + (offset[..., 2] / 15.0) ** 2) <= 1
    ).astype(np.int32)
    intensity = np.ones(ball.shape)

    round_result = get_radial_zernikes_gpu(ball, intensity, zernike_degree=4, use_gpu=False)
    flat_result = get_radial_zernikes_gpu(squashed, intensity, zernike_degree=4, use_gpu=False)

    key = "RadialDistribution_Zernike3DInvariant_2_2"
    scale = float(round_result["RadialDistribution_Zernike3DInvariant_0_0"][0])
    assert float(round_result[key][0]) < 0.02 * scale
    assert float(flat_result[key][0]) > 0.1 * scale


@pytest.mark.unit
def test_zernike3d_empty_labels_returns_the_full_schema():
    labels = np.zeros((8, 12, 12), np.int32)

    got = get_radial_zernikes_gpu(labels, np.zeros(labels.shape), zernike_degree=2, use_gpu=False)

    assert set(got) == {
        "RadialDistribution_Zernike3DInvariant_0_0",
        "RadialDistribution_Zernike3DInvariant_1_1",
        "RadialDistribution_Zernike3DInvariant_2_0",
        "RadialDistribution_Zernike3DInvariant_2_2",
    }
    assert all(value.shape == (0,) for value in got.values())


@pytest.mark.unit
def test_zernike3d_measures_every_object_independently():
    """Two objects in one volume give the same answer as each alone."""
    labels, field = _blob_volume(size=29, seed=6)
    stacked_labels = np.zeros((29, 29, 58), np.int32)
    stacked_field = np.zeros((29, 29, 58))
    stacked_labels[:, :, :29] = labels
    stacked_labels[:, :, 29:] = np.where(labels > 0, 2, 0)
    stacked_field[:, :, :29] = field
    stacked_field[:, :, 29:] = field

    alone = get_radial_zernikes_gpu(labels, field, zernike_degree=DEGREE, use_gpu=False)
    together = get_radial_zernikes_gpu(stacked_labels, stacked_field, zernike_degree=DEGREE, use_gpu=False)

    for key in alone:
        np.testing.assert_allclose(together[key], np.repeat(alone[key], 2), rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------------------
# GPU parity
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_radial_zernikes_2d_backends_agree_across_a_crowded_field():
    """A result must not depend on whether a GPU happened to be present -- on *every* object.

    The predecessor of this test measured one L-shape, and one object cannot
    catch a disagreement that only some objects have: on 40+ mixed shapes at
    degree 9 the two backends returned magnitudes differing by up to **2.2% of
    that object's own Magnitude_0_0** on a third of the objects, and phases
    differing by **pi**. Two CuPy behaviours caused it, both now pinned by this
    test:

    * ``x ** 2`` is a CUDA ``pow()`` and is not exact, so squared *integer* pixel
      coordinates came back off by an ulp and the enclosing-circle basis exchange
      took a different route (``_squared_norm``);
    * ``numpy.argsort`` is unstable and ``cupy.argsort`` is stable, so the two
      backends started that exchange from different candidate points
      (``_labelled_voxels``).

    The reported columns are asserted first, through the public function alone,
    so that a regression shows up as the wrong *number* rather than as a missing
    private helper. The enclosing circle is checked afterwards, bit-for-bit,
    because it is upstream of every column and says which backend moved.
    """
    pytest.importorskip("cupy")
    import cupy as cp

    from bfs2.features.cp_measure_gpu.backend import GPU_AVAILABLE

    if not GPU_AVAILABLE:
        pytest.skip("no CUDA device")

    labels, pixels = _crowded_field()
    n_objects = int(labels.max())
    assert n_objects >= 40

    on_gpu = get_radial_zernikes_gpu(labels, pixels, zernike_degree=9, use_gpu=True)
    on_cpu = get_radial_zernikes_gpu(labels, pixels, zernike_degree=9, use_gpu=False)

    assert set(on_gpu) == set(on_cpu)
    magnitude_keys = sorted(key for key in on_cpu if "Magnitude" in key)
    unit = np.abs(on_cpu["RadialDistribution_ZernikeMagnitude_0_0"])[:, None]
    magnitudes = np.abs(
        np.stack([on_gpu[key] for key in magnitude_keys], 1) - np.stack([on_cpu[key] for key in magnitude_keys], 1)
    )
    assert (magnitudes / unit).max() < 1e-12, f"magnitudes: {(magnitudes / unit).max()}"

    # Phases are compared wrapped, because +pi and -pi are the same angle.
    phases = np.abs(
        np.angle(
            np.exp(
                1j
                * (
                    np.stack([on_gpu[key.replace("Magnitude", "Phase")] for key in magnitude_keys], 1)
                    - np.stack([on_cpu[key.replace("Magnitude", "Phase")] for key in magnitude_keys], 1)
                )
            )
        )
    )
    assert phases.max() < 1e-9, f"phases: {phases.max()}"

    # Upstream of every column, and the sharpest statement available: identical
    # inputs, identical circle, right down to the last bit.
    cpu_centre, cpu_radius = _enclosing_circle(labels, np)
    gpu_centre, gpu_radius = _enclosing_circle(cp.asarray(labels), cp)
    np.testing.assert_array_equal(cp.asnumpy(gpu_centre), cpu_centre, err_msg="enclosing centre")
    np.testing.assert_array_equal(cp.asnumpy(gpu_radius), cpu_radius, err_msg="enclosing radius")


@pytest.mark.gpu
def test_radial_zernikes_3d_backends_agree_on_several_objects():
    """The same, for the 3D invariants: several objects, not one."""
    pytest.importorskip("cupy")
    from bfs2.features.cp_measure_gpu.backend import GPU_AVAILABLE

    if not GPU_AVAILABLE:
        pytest.skip("no CUDA device")

    labels, field = _blob_volume(size=29, seed=7)
    stacked_labels = np.zeros((29, 29, 87), np.int32)
    stacked_field = np.zeros((29, 29, 87))
    for index in range(3):
        window = slice(29 * index, 29 * (index + 1))
        stacked_labels[:, :, window] = np.where(labels > 0, index + 1, 0)
        stacked_field[:, :, window] = field * (index + 1)

    on_gpu = get_radial_zernikes_gpu(stacked_labels, stacked_field, zernike_degree=DEGREE, use_gpu=True)
    on_cpu = get_radial_zernikes_gpu(stacked_labels, stacked_field, zernike_degree=DEGREE, use_gpu=False)

    assert set(on_gpu) == set(on_cpu)
    unit = float(on_cpu["RadialDistribution_Zernike3DInvariant_0_0"].max())
    for key in on_cpu:
        assert on_cpu[key].shape == (3,)
        np.testing.assert_allclose(on_gpu[key], on_cpu[key], rtol=0, atol=1e-12 * unit, err_msg=key)


@pytest.mark.unit
@pytest.mark.parametrize("ndim", [2, 3])
def test_radial_zernikes_rejects_mismatched_labels_and_pixels(ndim: int):
    """Test that a pixels array of a different shape is refused, not gathered.

    Intensities are gathered through a flat index built from ``labels.shape``, so
    a ``pixels`` array that merely has enough elements would silently return
    values read from the wrong positions.
    """
    shape = (12, 10) if ndim == 2 else (4, 12, 10)
    labels = np.zeros(shape, dtype=np.int32)
    labels[(slice(1, 3),) * ndim] = 1
    # Same element count, different shape: an unchecked ravel would succeed.
    pixels = np.ones(int(np.prod(shape))).reshape(shape[::-1])

    with pytest.raises(ValueError, match="same shape") as excinfo:
        get_radial_zernikes_gpu(labels, pixels, use_gpu=False)

    message = str(excinfo.value)
    assert str(labels.shape) in message and str(pixels.shape) in message, (
        f"The error must name both shapes so the caller can see the mismatch; got {message!r}."
    )
