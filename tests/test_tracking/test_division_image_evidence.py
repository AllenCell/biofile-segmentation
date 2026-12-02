"""Image evidence against a division: the mother's footprint did not change.

Cases from the CTC development sequences, where the masks pass every division gate but the
raw image shows the mother simply continued beside a cell entering or a neighbour
(Fluo-C2DL-MSC 01 T27, DIC-C2DH-HeLa 01 T73).
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.tracking import mitosis_detection
from bfs2.tracking.cost_functions import swap_if_better
from bfs2.tracking.mitosis_detection import (
    DIVISION_IMAGE_MIN_LINKS,
    footprint_correlations,
    image_refutes_division,
)
from bfs2.tracking.nucleus_tracker import Nucleus, NucleusTracker

LINKS = list(np.linspace(0.3, 0.9, DIVISION_IMAGE_MIN_LINKS))  # p25 = 0.45


def _nuc(label, tp, area, track_id=None, centroid=(0.0, 50.0, 50.0)):
    n = Nucleus(label_id=label, mask=None, timepoint=tp, centroid=centroid, area=area)
    n.volume_um3 = area * 0.003048
    n.track_id = track_id
    return n


@pytest.mark.unit
def test_footprint_correlations_per_label():
    rng = np.random.default_rng(0)
    mask = np.zeros((20, 20), dtype=np.uint16)
    mask[2:8, 2:8] = 1
    mask[10:16, 10:16] = 2
    mask[0, 18:20] = 3
    a = rng.normal(size=(20, 20))
    b = a.copy()
    b[10:16, 10:16] = -a[10:16, 10:16]  # label 2 inverted
    b[0, 18:20] = 5.0  # label 3 flat in the second frame: r undefined

    r = footprint_correlations(mask, a, b)

    assert r[1] == pytest.approx(1.0)
    assert r[2] == pytest.approx(-1.0)
    assert 3 not in r


@pytest.mark.unit
def test_a_mother_whose_footprint_did_not_change_and_barely_shrank_is_refuted():
    """MSC 01 T27: 12655 px mother, pieces 10055 + 2016 (larger lost 21%), footprint r at the links' level."""
    parent = _nuc(3, 26, 12655, track_id=3)
    tracks = {3: [_nuc(3, 25, 10005, 3), parent]}
    assert image_refutes_division(parent, (_nuc(4, 27, 10055), _nuc(16, 27, 2016)), tracks, {3: 0.67}, LINKS)


@pytest.mark.unit
def test_a_reorganised_footprint_is_not_evidence_against_the_division():
    parent = _nuc(3, 26, 12655, track_id=3)
    tracks = {3: [parent]}
    assert not image_refutes_division(parent, (_nuc(4, 27, 10055), _nuc(16, 27, 2016)), tracks, {3: 0.1}, LINKS)


@pytest.mark.unit
def test_a_clear_size_split_is_left_to_the_masks():
    """Pieces 4647 + 4499 of a 9681 px mother: the image cue does not overrule a real split."""
    parent = _nuc(5, 21, 9681, track_id=5)
    tracks = {5: [parent]}
    assert not image_refutes_division(parent, (_nuc(1, 22, 4647), _nuc(2, 22, 4499)), tracks, {5: 0.9}, LINKS)


@pytest.mark.unit
def test_the_peak_of_the_condensation_window_is_the_reference():
    """A mother that condensed in her last frame: against her peak the larger piece lost 40%."""
    parent = _nuc(5, 21, 6000, track_id=5)
    tracks = {5: [_nuc(5, 20, 10000, 5), parent]}
    assert not image_refutes_division(parent, (_nuc(1, 22, 6000), _nuc(2, 22, 5000)), tracks, {5: 0.9}, LINKS)


@pytest.mark.unit
def test_no_evidence_without_a_baseline_or_a_correlation():
    parent = _nuc(3, 26, 12655, track_id=3)
    tracks = {3: [parent]}
    kids = (_nuc(4, 27, 10055), _nuc(16, 27, 2016))
    assert not image_refutes_division(parent, kids, tracks, {3: 0.9}, LINKS[: DIVISION_IMAGE_MIN_LINKS - 1])
    assert not image_refutes_division(parent, kids, tracks, {}, LINKS)


@pytest.mark.unit
def test_swap_if_better_leaves_a_refuted_second_daughter_unmatched():
    prev = [_nuc(1, 0, 2000, track_id=1)]
    curr = [_nuc(1, 1, 1500, track_id=1), _nuc(2, 1, 450)]
    tracks = {1: [prev[0], curr[0]]}
    matched_curr = {0}

    swap_if_better(
        np.array([[0.3, 0.4]], dtype=np.float32),
        prev,
        curr,
        {0},
        matched_curr,
        {0: 0},
        lambda p, c: True,
        tracks,
        {},
        [5],
        division_refuted=lambda p, a, b: True,
    )

    assert curr[1].parent_id is None and 1 not in matched_curr
    assert curr[0].track_id == 1, "the mother keeps her continuation"


@pytest.mark.unit
def test_the_split_detector_honours_the_veto():
    parent = _nuc(1, 9, 200_000, track_id=5, centroid=(100.0, 100.0, 100.0))
    cont = _nuc(1, 10, 100_000, track_id=5, centroid=(100.0, 100.0, 88.0))
    newborn = _nuc(2, 10, 95_000, track_id=77, centroid=(100.0, 100.0, 112.0))
    tracks = {5: [parent, cont], 77: [newborn]}

    def run(veto):
        return mitosis_detection.detect_division_by_splitting(
            [parent], [cont, newborn], tracks, {}, [900], search_radius=70.0, z_scale=1.0, division_refuted=veto
        )

    assert run(lambda p, c, n: True) == 0
    assert cont.track_id == 5 and newborn.parent_id is None
    assert run(None) == 1


@pytest.mark.unit
def test_the_tracker_has_no_image_evidence_without_images():
    tracker = NucleusTracker(search_radius=50.0)
    mask = np.zeros((1, 10, 10), dtype=np.uint16)
    mask[0, 2:6, 2:6] = 1
    for t in (0, 1):
        tracker.add_timepoint(t, [_nuc(1, t, 16)], mask)
    assert tracker._division_image_check(0, 1, tracker.timepoint_nuclei[0], {0}) is None


@pytest.mark.unit
def test_the_tracker_records_the_frames_links_as_its_baseline():
    rng = np.random.default_rng(1)
    tracker = NucleusTracker(search_radius=50.0)
    mask = np.zeros((1, 10, 10), dtype=np.uint16)
    mask[0, 2:6, 2:6] = 1
    image = rng.normal(size=(1, 10, 10))
    for t in (0, 1):
        tracker.add_timepoint(t, [_nuc(1, t, 16)], mask, intensity=image)

    check = tracker._division_image_check(0, 1, tracker.timepoint_nuclei[0], {0})

    assert callable(check)
    assert tracker._link_footprint_r == [pytest.approx(1.0)]


@pytest.mark.unit
def test_no_image_is_kept_and_correlations_go_with_their_masks():
    tracker = NucleusTracker(search_radius=50.0, global_window=0)
    mask = np.zeros((1, 4, 4), dtype=np.uint16)
    mask[0, 1:3, 1:3] = 1
    for t in range(6):
        tracker.add_timepoint(t, [], mask, intensity=np.arange(16.0).reshape(1, 4, 4) * (t + 1))
    assert not hasattr(tracker, "timepoint_images")
    assert {a for a, _b in tracker._pair_footprint_r} <= set(tracker.timepoint_masks)
    assert (4, 5) in tracker._pair_footprint_r
    last_t, _mask, values = tracker._footprint_frame
    values = values[2] if isinstance(values, tuple) else values  # (index, label, value) on a GPU
    assert last_t == 5 and values.size == 4, "only the latest frame's foreground values are kept"


@pytest.mark.unit
def test_arrival_correlations_equal_the_whole_frame_computation():
    rng = np.random.default_rng(3)
    mask = rng.integers(0, 5, size=(3, 12, 12)).astype(np.uint16)
    a, b = rng.integers(0, 4000, size=(2, 3, 12, 12)).astype(np.uint16)
    tracker = NucleusTracker(search_radius=50.0)
    tracker.add_timepoint(0, [], mask, intensity=a)
    tracker.add_timepoint(1, [], mask, intensity=b)
    assert tracker._pair_footprint_r[(0, 1)] == footprint_correlations(mask, a, b)


@pytest.mark.unit
def test_a_frame_without_an_image_has_no_evidence_with_either_neighbour():
    tracker = NucleusTracker(search_radius=50.0)
    mask = np.ones((1, 4, 4), dtype=np.uint16)
    image = np.arange(16.0).reshape(1, 4, 4)
    tracker.add_timepoint(0, [], mask, intensity=image)
    tracker.add_timepoint(1, [], mask)
    tracker.add_timepoint(2, [], mask, intensity=image)
    assert tracker._pair_footprint_r == {}


@pytest.mark.unit
def test_order_free_sums_give_the_sequential_correlations_when_exact():
    rng = np.random.default_rng(5)
    mask = rng.integers(0, 6, size=(4, 20, 20)).astype(np.uint16)
    a, b = rng.integers(0, 60000, size=(2, 4, 20, 20)).astype(np.uint16)
    sel = mask > 0
    got = mitosis_detection.footprint_correlations_on_device(mask[sel], a[sel], b[sel], np)
    assert got == footprint_correlations(mask, a, b)
    assert mitosis_detection.footprint_correlations_on_device(mask[:0], a[:0], b[:0], np) == {}


@pytest.mark.unit
def test_order_free_sums_decline_float_images_and_sums_past_float64_integers():
    labels = np.ones(3000, dtype=np.uint16)
    assert mitosis_detection.footprint_correlations_on_device(labels, np.ones(3000), np.ones(3000), np) is None
    big = np.full(3000, 2**31, dtype=np.int64)  # 3000 * 2**62 > 2**53
    assert mitosis_detection.footprint_correlations_on_device(labels, big, big, np) is None


@pytest.mark.unit
def test_the_image_evidence_reuses_the_extractors_foreground(monkeypatch):
    from bfs2.tracking import nucleus_tracker

    monkeypatch.setattr(nucleus_tracker, "LARGE_FRAME_VOXELS", 0)  # the device sums, on a GPU host
    rng = np.random.default_rng(8)
    masks = [rng.integers(0, 6, size=(4, 30, 30)).astype(np.uint16) for _ in range(3)]
    images = [rng.integers(0, 4000, size=(4, 30, 30)).astype(np.uint16) for _ in range(3)]
    reused, recomputed = NucleusTracker(search_radius=50.0), NucleusTracker(search_radius=50.0)
    for t, (m, im) in enumerate(zip(masks, images, strict=True)):
        frame: dict = {}
        nuclei = nucleus_tracker.extract_nuclei_from_mask(m, t, intensity=im, frame_out=frame)
        assert set(frame) == {"sparse", "values"}
        np.testing.assert_array_equal(frame["values"], im[m > 0])
        reused.add_timepoint(t, nuclei, m, intensity=im, frame=frame)
        recomputed.add_timepoint(t, nucleus_tracker.extract_nuclei_from_mask(m, t, intensity=im), m, intensity=im)
    assert reused._pair_footprint_r == recomputed._pair_footprint_r
    assert reused._pair_footprint_r[(1, 2)] == footprint_correlations(masks[1], images[1], images[2])
