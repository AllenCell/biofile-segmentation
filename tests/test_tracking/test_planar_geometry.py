"""A single-plane (2D) mask measures areas, so sizes derived from it are those of disks.

Every size the tracker derives from a voxel count -- the median nucleus diameter behind
the jump and gap-closing gates, the parent radius behind the division centring gate --
used the sphere formula. Applied to a pixel area it returns cbrt(0.75 r^2) instead of r,
a third of the true radius for a 40-pixel-wide nucleus, so on 2D data those gates were
three times tighter than on 3D data with the same cells.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.tracking import mitosis_detection
from bfs2.tracking.nucleus_tracker import Nucleus, NucleusTracker, _division_gates, extract_nuclei_from_mask
from bfs2.tracking.plausibility_gates import equivalent_radius


def _disk_mask(shape, centres, r):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    mask = np.zeros(shape, np.uint16)
    for label, (y, x) in enumerate(centres, start=1):
        mask[(yy - y) ** 2 + (xx - x) ** 2 <= r * r] = label
    return mask


@pytest.mark.unit
def test_equivalent_radius_planar_is_a_disk_and_volumetric_a_sphere():
    assert equivalent_radius(np.pi * 20**2, planar=True) == pytest.approx(20.0)
    assert equivalent_radius(4.0 / 3.0 * np.pi * 20**3, planar=False) == pytest.approx(20.0)
    # z_scale converts voxel count to lateral-pixel volume: 2x-deep voxels hold twice the volume.
    assert equivalent_radius(4.0 / 3.0 * np.pi * 20**3 / 2, planar=False, z_scale=2.0) == pytest.approx(20.0)


@pytest.mark.unit
def test_extract_nuclei_marks_single_plane_masks_planar():
    flat = _disk_mask((64, 64), [(32, 32)], 8)

    assert [n.planar for n in extract_nuclei_from_mask(flat, 0)] == [True]
    assert [n.planar for n in extract_nuclei_from_mask(flat[np.newaxis], 0)] == [True]
    assert [n.planar for n in extract_nuclei_from_mask(np.stack([flat, flat]), 0)] == [False]


@pytest.mark.unit
def test_first_frame_diameter_of_2d_nuclei_is_the_disk_diameter():
    mask = _disk_mask((200, 200), [(50, 50), (50, 150), (150, 100)], 20)
    tracker = NucleusTracker(search_radius=100.0)

    tracker._track_first_timepoint(0, extract_nuclei_from_mask(mask, 0))

    assert tracker.avg_diameter == pytest.approx(40.0, rel=0.03)


def _planar(label, tp, yx, area, track_id):
    n = Nucleus(label_id=label, mask=None, timepoint=tp, centroid=(0.0, *yx), area=area)
    n.planar = True
    n.track_id = track_id
    return n


@pytest.mark.unit
def test_2d_division_centred_within_the_mother_disk_is_rewired():
    """Daughters centred 11 px off a 20 px-radius mother: inside one disk radius.

    The sphere formula put the radius of this 1257-pixel mother at 6.8 px and refused it.
    """
    parent = _planar(1, 9, (100.0, 100.0), int(np.pi * 20**2), 5)
    cont = _planar(1, 10, (90.0, 111.0), 790, 5)
    newborn = _planar(2, 10, (110.0, 111.0), 780, 77)
    tracks = {5: [parent, cont], 77: [newborn]}

    n = mitosis_detection.detect_division_by_splitting(
        [parent], [cont, newborn], tracks, {}, [900], search_radius=100.0, z_scale=1.0
    )

    assert n == 1
    assert cont.parent_id == 5 and newborn.parent_id == 5


@pytest.mark.unit
def test_division_gates_follow_the_dimensionality_of_the_nuclei():
    flat = _planar(1, 0, (0.0, 0.0), 100, 1)
    deep = Nucleus(label_id=1, mask=None, timepoint=0, centroid=(0.0, 0.0, 0.0), area=100)

    assert _division_gates([flat]) == mitosis_detection.PLANAR_DIVISION_GATES
    assert _division_gates([deep]) == {}
    assert _division_gates([]) == {}


@pytest.mark.unit
def test_2d_division_of_round_cells_with_daughters_covering_more_area_is_rewired():
    """Round daughters each holding half a round mother's volume cover 2 x 0.5^(2/3) = 1.26x its area.

    Here they cover 1.5x: inside the planar conservation ceiling (1.6), outside the 3D one (1.4).
    """
    area = int(np.pi * 20**2)

    def case():
        parent = _planar(1, 9, (100.0, 100.0), area, 5)
        cont = _planar(1, 10, (90.0, 100.0), int(0.76 * area), 5)
        newborn = _planar(2, 10, (110.0, 100.0), int(0.74 * area), 77)
        return [parent], [cont, newborn], {5: [parent, cont], 77: [newborn]}

    def run(**gates):
        prev, curr, tracks = case()
        return mitosis_detection.detect_division_by_splitting(
            prev, curr, tracks, {}, [900], search_radius=100.0, z_scale=1.0, **gates
        )

    assert run() == 0
    assert run(**mitosis_detection.PLANAR_DIVISION_GATES) == 1


@pytest.mark.unit
def test_competing_mothers_are_ranked_by_centring_in_their_own_radii():
    """A newborn two mothers could explain goes to the one it is better centred on, in mother radii.

    The gate is ``centring <= 1.0 parent radius``, so the score it ranks by must be in the same
    unit. Ranked in pixels, the small neighbour (4 px off-centre = 0.5 of its radius) beat the
    real 20 px-radius mother (8 px = 0.4 of hers), as on Fluo-N2DH-SIM+ 02.
    """
    mother = _planar(1, 9, (100.0, 100.0), int(np.pi * 20**2), 5)
    small = _planar(2, 9, (100.0, 140.0), int(np.pi * 8**2), 6)
    mother_cont = _planar(1, 10, (100.0, 88.0), 560, 5)
    small_cont = _planar(2, 10, (100.0, 160.0), 100, 6)
    newborn = _planar(3, 10, (100.0, 128.0), 200, 77)
    tracks = {5: [mother, mother_cont], 6: [small, small_cont], 77: [newborn]}

    n = mitosis_detection.detect_division_by_splitting(
        [mother, small],
        [mother_cont, small_cont, newborn],
        tracks,
        {},
        [900],
        search_radius=100.0,
        z_scale=1.0,
        **mitosis_detection.PLANAR_DIVISION_GATES,
    )

    assert n == 1
    assert newborn.parent_id == 5 and mother_cont.parent_id == 5
    assert small_cont.track_id == 6 and not small.children_ids


@pytest.mark.unit
def test_2d_division_is_centred_on_the_mother_where_she_was_before_rounding_up():
    """BF-C2DL-HSC 02, t1432 -> t1433: the mother rounds up in her last frame (387 -> 242 px)
    and her outline sits on one daughter, beyond it on the daughter axis. The volume gates
    pass only against her peak, and so does the geometry: measured at her peak-frame position.
    """

    peak = _planar(1, 1431, (496.0, 90.0), 387, 5)
    last = _planar(1, 1432, (484.0, 88.0), 242, 5)
    cont = _planar(1, 1433, (486.0, 89.0), 256, 5)
    newborn = _planar(2, 1433, (499.0, 99.0), 256, 77)
    prev, curr, tracks = [last], [cont, newborn], {5: [peak, last, cont], 77: [newborn]}
    n = mitosis_detection.detect_division_by_splitting(
        prev, curr, tracks, {}, [900], search_radius=60.0, z_scale=1.0, **mitosis_detection.PLANAR_DIVISION_GATES
    )
    assert n == 1
    assert curr[0].parent_id == 5 and curr[1].parent_id == 5

    # Volumetric nuclei are judged at the mother's last position only: the same case with
    # volumes whose sphere radius equals the disk radius above (11 px) is refused.
    def volumetric(label, tp, yx, area, track_id):
        n = Nucleus(label_id=label, mask=None, timepoint=tp, centroid=(0.0, *yx), area=int(area * 14.4))
        n.track_id = track_id
        return n

    peak = volumetric(1, 1431, (496.0, 90.0), 387, 5)
    last = volumetric(1, 1432, (484.0, 88.0), 242, 5)
    cont = volumetric(1, 1433, (486.0, 89.0), 256, 5)
    newborn = volumetric(2, 1433, (499.0, 99.0), 256, 77)
    n = mitosis_detection.detect_division_by_splitting(
        [last],
        [cont, newborn],
        {5: [peak, last, cont], 77: [newborn]},
        {},
        [900],
        search_radius=60.0,
        z_scale=1.0,
        **mitosis_detection.PLANAR_DIVISION_GATES,
    )
    assert n == 0


def _with_signal(n, mean, background=100.0):
    n.intensity_mean, n.intensity_std, n.intensity_background = mean, 1.0, background
    return n


@pytest.mark.unit
def test_2d_division_of_compacted_daughters_passes_on_conserved_signal_above_background():
    """Fluo-N2DL-HeLa: compact telophase daughters cover 0.44 of a flat G2 mother's area
    but carry her DNA -- their signal above background sums to ~1.0x hers.
    """

    def run(with_intensity, daughter_mean=327.0):
        # 7 px (0.39 radii) off the daughters' midpoint: centred for the size-based gates,
        # not textbook enough to pass on geometry alone.
        parent = _planar(1, 9, (100.0, 107.0), 1000, 5)
        cont = _planar(1, 10, (95.0, 100.0), 220, 5)
        newborn = _planar(2, 10, (105.0, 100.0), 220, 77)
        if with_intensity:
            _with_signal(parent, 200.0)  # signal 1000 * 100
            _with_signal(cont, daughter_mean)
            _with_signal(newborn, daughter_mean)
        tracks = {5: [parent, cont], 77: [newborn]}
        return mitosis_detection.detect_division_by_splitting(
            [parent],
            [cont, newborn],
            tracks,
            {},
            [900],
            search_radius=60.0,
            z_scale=1.0,
            **mitosis_detection.PLANAR_DIVISION_GATES,
        )

    assert run(with_intensity=False) == 0, "area alone refuses it: conservation 0.44"
    assert run(with_intensity=True) == 1
    # Dim daughters that do not carry the mother's signal (0.2x) are still refused.
    assert run(with_intensity=True, daughter_mean=145.0) == 0


@pytest.mark.unit
def test_signal_does_not_explain_compacted_daughters_of_volumetric_nuclei():
    """Lattice H2B T225/T286: the pieces of a prometaphase nucleus fragmenting in 3D carry
    its DNA as well as daughters would, so conserved signal is no evidence of a division."""

    def nuc(label, tp, yx, area, track_id, mean):
        n = Nucleus(label_id=label, mask=None, timepoint=tp, centroid=(10.0, *yx), area=area)
        n.track_id = track_id
        return _with_signal(n, mean)

    # 3 px (0.48 of the mother's 6.2 px radius) off the daughters' midpoint: centred, but not
    # textbook enough to pass on geometry alone.
    parent = nuc(1, 9, (100.0, 103.0), 1000, 5, 200.0)  # signal 1000 * 100
    cont = nuc(1, 10, (95.0, 100.0), 220, 5, 327.0)
    newborn = nuc(2, 10, (105.0, 100.0), 220, 77, 327.0)
    tracks = {5: [parent, cont], 77: [newborn]}

    n = mitosis_detection.detect_division_by_splitting(
        [parent], [cont, newborn], tracks, {}, [900], search_radius=60.0, z_scale=1.0
    )

    assert n == 0


@pytest.mark.unit
def test_extract_nuclei_records_the_frame_background_level():
    mask = _disk_mask((64, 64), [(20, 20), (44, 44)], 6)
    image = np.full((64, 64), 7.0, np.float32)
    image[mask > 0] = 50.0
    nuclei = extract_nuclei_from_mask(mask, 0, intensity=image)
    assert [n.intensity_background for n in nuclei] == [7.0, 7.0]
    assert [n.intensity_mean for n in nuclei] == [50.0, 50.0]
    assert all(n.intensity_background is None for n in extract_nuclei_from_mask(mask, 0))


@pytest.mark.unit
@pytest.mark.parametrize("large", [False, True])  # the plain path, and the histogram built for volumes
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("shape", [(5, 16, 16), (5, 16, 17)])  # even and odd background counts
def test_background_level_equals_the_median_of_the_unsegmented_voxels(dtype, shape, large, monkeypatch):
    from bfs2.tracking import nucleus_tracker
    from bfs2.tracking.nucleus_tracker import _background_level

    if large:
        monkeypatch.setattr(nucleus_tracker, "LARGE_FRAME_VOXELS", 0)

    rng = np.random.default_rng(7)
    top = 250 if dtype is np.uint8 else 60000
    image = rng.integers(0, top, size=shape).astype(dtype)
    mask = (rng.random(shape) < 0.3).astype(np.uint16)
    expected = float(np.median(image[mask == 0].astype(np.float32)))
    got = _background_level(image, mask, image[mask > 0], np)
    assert got == expected and isinstance(got, float)
    assert _background_level(image, np.ones(shape, np.uint16), image.ravel(), np) is None


@pytest.mark.unit
def test_signal_does_not_rescue_a_continuation_that_kept_its_area():
    """Only daughters too small for the mother's area are compaction. A neighbour that kept
    its area (drop 0.05) is refused even when the signals happen to halve.
    """
    parent = _with_signal(_planar(1, 9, (100.0, 100.0), 1000, 5), 200.0)
    cont = _with_signal(_planar(1, 10, (95.0, 100.0), 950, 5), 152.6)  # signal 0.5x the mother's
    newborn = _with_signal(_planar(2, 10, (105.0, 100.0), 300, 77), 266.7)  # signal 0.5x
    tracks = {5: [parent, cont], 77: [newborn]}
    n = mitosis_detection.detect_division_by_splitting(
        [parent],
        [cont, newborn],
        tracks,
        {},
        [900],
        search_radius=60.0,
        z_scale=1.0,
        **mitosis_detection.PLANAR_DIVISION_GATES,
    )
    assert n == 0


def _split(parent_history, cont, newborn, **gates):
    parent = parent_history[-1]
    tracks = {parent.track_id: [*parent_history, cont], newborn.track_id: [newborn]}
    return mitosis_detection.detect_division_by_splitting(
        [parent],
        [cont, newborn],
        tracks,
        {},
        [900],
        search_radius=60.0,
        z_scale=1.0,
        **{**mitosis_detection.PLANAR_DIVISION_GATES, **gates},
    )


@pytest.mark.unit
def test_centring_is_measured_in_the_mothers_pre_condensation_radius():
    """Fluo-N2DL-HeLa 01: a mother that rounded up from 670 to 413 px in her last frame, with
    daughters 13 px off her last position -- 1.13 of her condensed radius, 0.89 of the radius
    she had two frames earlier. The gate's 1.0-radius limit was measured in the latter.
    """
    peak = _planar(1, 7, (113.0, 100.0), 670, 5)
    mid = _planar(1, 8, (113.0, 100.0), 600, 5)
    parent = _planar(1, 9, (113.0, 100.0), 413, 5)
    cont = _planar(1, 10, (100.0, 88.0), 206, 5)
    newborn = _planar(2, 10, (100.0, 112.0), 161, 77)

    assert _split([peak, mid, parent], cont, newborn) == 1
    assert cont.parent_id == 5 and newborn.parent_id == 5


def _textbook_split(parent_yx=(100.0, 100.0), cont_area=1205):
    """Fluo-N2DH-SIM+ 02 t125: a 3015 px mother, a 1205 px continuing daughter and a
    169 px newborn mirrored across her -- conservation 0.46, sister ratio 7.1."""
    parent = _planar(1, 9, parent_yx, 3015, 5)
    cont = _planar(1, 10, (100.0, 80.0), cont_area, 5)
    newborn = _planar(2, 10, (100.0, 120.0), 169, 77)
    return _split([parent], cont, newborn), cont, newborn


@pytest.mark.unit
def test_textbook_geometry_explains_a_division_whose_daughter_sizes_fail():
    n, cont, newborn = _textbook_split()

    assert n == 1
    assert cont.parent_id == 5 and newborn.parent_id == 5


@pytest.mark.unit
def test_geometry_alone_explains_no_division_of_volumetric_nuclei():
    """Lattice H2B T171: a prophase nucleus segmented into two pieces is centred on itself,
    so textbook geometry is no evidence of a division in 3D."""
    parent = Nucleus(label_id=1, mask=None, timepoint=9, centroid=(10.0, 100.0, 100.0), area=3015)
    cont = Nucleus(label_id=1, mask=None, timepoint=10, centroid=(10.0, 100.0, 80.0), area=1205)
    newborn = Nucleus(label_id=2, mask=None, timepoint=10, centroid=(10.0, 100.0, 120.0), area=169)
    parent.track_id = cont.track_id = 5
    newborn.track_id = 77
    tracks = {5: [parent, cont], 77: [newborn]}

    n = mitosis_detection.detect_division_by_splitting(
        [parent], [cont, newborn], tracks, {}, [900], search_radius=60.0, z_scale=1.0
    )

    assert n == 0
    assert cont.track_id == 5


@pytest.mark.unit
def test_geometry_alone_needs_the_mother_on_the_daughters_midpoint():
    # 12 px = 0.39 of the mother's 31 px radius off the midpoint: sizes still fail, and the
    # geometry is not textbook enough to stand on its own.
    n, _, _ = _textbook_split(parent_yx=(112.0, 100.0))

    assert n == 0


@pytest.mark.unit
def test_geometry_alone_explains_a_continuing_daughter_segmented_larger_than_her_mother():
    """Fluo-N2DH-SIM+ 02 T28: a 1154 px mother, a 1426 px continuing daughter and a 242 px
    newborn, centred 0.22 of her radius off her position and 0.43 in from the end of the
    daughter axis. The continuing daughter GREW, which is size noise, not a stay-put neighbour."""
    parent = _planar(1, 9, (697.9, 573.8), 1154, 5)
    cont = _planar(1, 10, (675.5, 552.3), 1426, 5)
    newborn = _planar(2, 10, (717.1, 587.6), 242, 77)

    assert _split([parent], cont, newborn) == 1
    assert cont.parent_id == 5 and newborn.parent_id == 5


@pytest.mark.unit
def test_geometry_alone_needs_the_continuing_daughter_to_keep_part_of_her_mother():
    # A "continuation" holding under a fifth of the mother is a fragment, not a daughter.
    n, cont, _ = _textbook_split(cont_area=540)

    assert n == 0
    assert cont.track_id == 5


@pytest.mark.unit
def test_signal_decides_when_the_mothers_condensation_brackets_her_daughters():
    """Fluo-N2DL-HeLa 02 t33: daughters of 168+146 px are 1.64x the mother's condensed
    last frame (191 px) and 0.50x her peak (628 px), so neither area fits. Their signal
    above background conserves hers, which only a real division does."""

    def run(daughter_mean):
        peak = _planar(1, 7, (100.0, 107.0), 628, 5)
        parent = _planar(1, 9, (100.0, 107.0), 191, 5)
        # 7 px off-centre: not textbook enough to pass on geometry alone.
        cont = _planar(1, 10, (90.0, 100.0), 168, 5)
        newborn = _planar(2, 10, (110.0, 100.0), 146, 77)
        _with_signal(parent, 100.0 + 100.0 * 314 / 191)  # signal 314 * 100
        _with_signal(cont, daughter_mean)
        _with_signal(newborn, daughter_mean)
        return _split([peak, parent], cont, newborn)

    assert run(daughter_mean=200.0) == 1
    # Daughters carrying 2.5x the mother's signal are not her daughters.
    assert run(daughter_mean=350.0) == 0


@pytest.mark.unit
def test_daughters_cannot_carry_more_signal_than_the_mother_had_beyond_the_series_noise():
    """PhC-C2DL-PSC / Fluo-N2DL-HeLa: a mother plus a neighbour's nucleus passes every size
    and geometry gate, but together they carry ~2x her signal -- more than any continuation
    in the series gained in one frame."""

    def run(pair_mean, last_mean=200.0, ratios=None):
        peak = _planar(1, 8, (100.0, 100.0), 1000, 5)
        parent = _planar(1, 9, (100.0, 100.0), 1000, 5)
        cont = _planar(1, 10, (100.0, 88.0), 560, 5)
        newborn = _planar(2, 10, (100.0, 113.0), 540, 77)
        _with_signal(peak, 200.0)  # signal 1000 * 100
        _with_signal(parent, last_mean)
        _with_signal(cont, pair_mean)
        _with_signal(newborn, pair_mean)
        signal_ratios = list(ratios if ratios is not None else np.linspace(0.8, 1.2, 250))
        return _split([peak, parent], cont, newborn, signal_ratios=signal_ratios)

    # Daughters holding the mother's DNA (1100 px x 95 = 1.05x) divide ...
    assert run(pair_mean=195.0) == 1
    # ... daughters holding 2x it do not ...
    assert run(pair_mean=282.0) == 0
    # ... unless the series itself is that noisy, or has not yet shown its noise.
    assert run(pair_mean=282.0, ratios=np.linspace(0.3, 2.5, 250)) == 1
    assert run(pair_mean=282.0, ratios=np.linspace(0.8, 1.2, 50)) == 1
    # The reference is the most the mother carried: a dip in her last frame is no excuse.
    assert run(pair_mean=195.0, last_mean=160.0) == 1
