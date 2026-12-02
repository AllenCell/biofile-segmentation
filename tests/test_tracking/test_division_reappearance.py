"""Two ways a neighbour distorts a division, from CTC DIC-C2DH-HeLa 02.

* T49 (and T26): the neighbour's own detection is missing in the frame, so one-to-one
  assignment hands it the second daughter (a 136 px jump) and leaves no newborn behind; the
  neighbour's detection comes back at its old position one frame later.
* T25: a cell entering the field at the image border, beside a mother one frame before her
  real division, is taken as her second daughter although it covers none of her footprint.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.tracking import mitosis_detection
from bfs2.tracking.nucleus_tracker import Nucleus, NucleusTracker


def _nuc(label, tp, centroid, area, track_id=None):
    n = Nucleus(label_id=label, mask=None, timepoint=tp, centroid=centroid, area=area)
    n.volume_um3 = area * 0.003048
    n.track_id = track_id
    return n


def _vanished_neighbour_frame(mother_cost=0.2, neighbour_back=True):
    """M divides into kept + taken; neighbour N (missing this frame) was linked to taken."""
    mother = _nuc(1, 9, (100.0, 100.0, 100.0), 200_000, 1)
    neighbour = _nuc(2, 9, (100.0, 100.0, 200.0), 60_000, 2)
    kept = _nuc(1, 10, (100.0, 100.0, 85.0), 110_000, 1)
    taken = _nuc(2, 10, (100.0, 100.0, 118.0), 100_000, 2)  # an 82 px jump for N
    later = [_nuc(1, 11, (100.0, 100.0, 80.0), 115_000), _nuc(2, 11, (100.0, 100.0, 122.0), 105_000)]
    if neighbour_back:
        later.append(_nuc(3, 11, (100.0, 100.0, 198.0), 62_000))
    tracks = {1: [mother, kept], 2: [neighbour, taken]}
    costs = {(id(neighbour), id(taken)): 0.5, (id(mother), id(taken)): mother_cost, (id(mother), id(kept)): 0.2}

    def link_cost(prev_n, curr_n):
        return costs.get((id(prev_n), id(curr_n)))

    def reappears(prev_n, next_n):
        return float(np.linalg.norm(np.subtract(next_n.centroid, prev_n.centroid))) <= 50.0

    return (mother, neighbour, kept, taken), later, tracks, link_cost, reappears


def _run(prev, curr, tracks, **kw):
    container = [900]
    n = mitosis_detection.detect_division_by_splitting(
        prev, curr, tracks, {}, container, search_radius=70.0, z_scale=1.0, **kw
    )
    return n


@pytest.mark.unit
def test_a_daughter_taken_by_a_neighbour_that_reappears_next_frame_goes_back_to_its_mother():
    (mother, neighbour, kept, taken), later, tracks, link_cost, reappears = _vanished_neighbour_frame()

    n = _run([mother, neighbour], [kept, taken], tracks, link_cost=link_cost, next_nuclei=later, reappears=reappears)

    assert n == 1
    assert taken.parent_id == 1 and kept.parent_id == 1
    assert sorted(mother.children_ids) == sorted([kept.track_id, taken.track_id])
    assert tracks[2] == [neighbour], "the neighbour must end, for gap closing to relink where it reappears"
    assert tracks[taken.track_id] == [taken]


@pytest.mark.unit
def test_a_neighbour_that_does_not_reappear_keeps_its_link():
    (mother, neighbour, kept, taken), later, tracks, link_cost, reappears = _vanished_neighbour_frame(
        neighbour_back=False
    )

    n = _run([mother, neighbour], [kept, taken], tracks, link_cost=link_cost, next_nuclei=later, reappears=reappears)

    assert n == 0
    assert tracks[2] == [neighbour, taken] and not mother.children_ids


@pytest.mark.unit
def test_a_neighbour_whose_link_is_about_as_good_as_the_mothers_keeps_it():
    """Fluo-N2DL-HeLa 01 T85: a fast neighbour, and a new cell appearing where it had been."""
    (mother, neighbour, kept, taken), later, tracks, link_cost, reappears = _vanished_neighbour_frame(mother_cost=0.45)

    n = _run([mother, neighbour], [kept, taken], tracks, link_cost=link_cost, next_nuclei=later, reappears=reappears)

    assert n == 0
    assert tracks[2] == [neighbour, taken]


@pytest.mark.unit
def test_without_the_next_frame_the_vanished_neighbour_case_is_not_examined():
    (mother, neighbour, kept, taken), _, tracks, link_cost, reappears = _vanished_neighbour_frame()

    assert _run([mother, neighbour], [kept, taken], tracks, link_cost=link_cost) == 0
    assert _run([mother, neighbour], [kept, taken], tracks, link_cost=link_cost, reappears=reappears) == 0


def _entering_masks(overlap_rows):
    """Mother (label 1) at t-1; at t a daughter (label 2) on the top border, overlapping by ``overlap_rows``."""
    prev = np.zeros((1, 20, 20), dtype=np.uint16)
    prev[0, 5:15, 5:15] = 1
    curr = np.zeros((1, 20, 20), dtype=np.uint16)
    curr[0, 0 : 5 + overlap_rows, 8:12] = 2
    return prev, curr


@pytest.mark.unit
@pytest.mark.parametrize(("overlap_rows", "border", "enters"), [(0, True, True), (2, True, False), (0, False, False)])
def test_a_border_cut_daughter_covering_none_of_the_mother_enters_the_field(overlap_rows, border, enters):
    prev, curr = _entering_masks(overlap_rows)
    mother = _nuc(1, 0, (0.0, 10.0, 10.0), 100)
    daughter = _nuc(2, 1, (0.0, 2.0, 10.0), int((curr == 2).sum()))
    daughter.touches_border = border

    assert mitosis_detection.daughter_enters_field(mother, daughter, prev, curr) is enters


@pytest.mark.unit
def test_the_tracker_refuses_a_division_into_a_cell_entering_the_field():
    prev, curr = _entering_masks(0)
    curr[0, 8:14, 6:14] = 3  # the mother's continuation
    tracker = NucleusTracker(search_radius=50.0)
    mother = _nuc(1, 0, (0.0, 10.0, 10.0), 100, 1)
    entering = _nuc(2, 1, (0.0, 2.0, 10.0), 20)
    entering.touches_border = True
    cont = _nuc(3, 1, (0.0, 11.0, 10.0), 48)
    tracker.add_timepoint(0, [mother], prev)
    tracker.add_timepoint(1, [entering, cont], curr)

    refuted = tracker._division_refuter(0, 1, [mother], {0})

    assert refuted(mother, cont, entering)
    entering.touches_border = False
    assert not refuted(mother, cont, entering)


@pytest.mark.unit
def test_a_daughter_cut_only_by_a_z_face_is_not_taken_for_a_cell_entering_the_field():
    """Fluo-N3DL-TRIC 02 T30: a true daughter that moved into the stack in z, beside her mother."""
    prev = np.zeros((4, 20, 20), dtype=np.uint16)
    prev[1:3, 5:15, 5:15] = 1
    curr = np.zeros((4, 20, 20), dtype=np.uint16)
    curr[0:2, 16:19, 8:12] = 2
    mother = _nuc(1, 0, (2.0, 10.0, 10.0), 200)
    daughter = _nuc(2, 1, (0.5, 17.0, 10.0), 24)
    daughter.touches_border = True

    assert not mitosis_detection.daughter_enters_field(mother, daughter, prev, curr)


@pytest.mark.unit
@pytest.mark.parametrize("markers", [False, True])  # fixed-size markers take _division's marker branch
@pytest.mark.parametrize("seed", range(6))
def test_the_indexed_reappearance_search_asks_what_a_full_scan_asks(monkeypatch, seed, markers):
    """The KD-tree only narrows which next-frame nuclei are tested; the tests, their order and
    the outcome must be those of scanning every next-frame nucleus."""

    from scipy.spatial import cKDTree

    class _FullScan(cKDTree):
        def query_ball_point(self, x, r, *a, **k):  # every point: the scan the index replaced
            return list(range(self.n))

        def query(self, x, k=1, *a, **kw):
            if k == 1 and np.ndim(x) == 1:
                return np.inf, 0
            return super().query(x, k, *a, **kw)

    rng = np.random.default_rng(seed)

    def area(a):
        return 100 if markers else a

    def scene():
        prev, curr, tracks = [], [], {}
        for i in range(40):
            p = _nuc(i + 1, 9, tuple(rng.uniform(0, 300, 3)), area(int(rng.integers(20_000, 200_000))), i + 1)
            step = rng.normal(0, 6 if rng.random() < 0.8 else 40, 3)
            c = _nuc(i + 1, 10, tuple(np.add(p.centroid, step)), area(int(p.area * rng.uniform(0.4, 1.1))), i + 1)
            prev.append(p)
            curr.append(c)
            tracks[i + 1] = [p, c]
        later = [_nuc(k + 1, 11, tuple(np.add(n.centroid, rng.normal(0, 8, 3))), n.area) for k, n in enumerate(curr)]
        later += [_nuc(100 + k, 11, tuple(rng.uniform(0, 300, 3)), area(50_000)) for k in range(15)]
        later.append(_nuc(200, 11, later[0].centroid, area(50_000)))  # an exact tie
        return prev, curr, tracks, later

    def run(tree_cls):
        rng_state = rng.bit_generator.state
        prev, curr, tracks, later = scene()
        rng.bit_generator.state = rng_state
        calls = []

        def link_cost(a, b):
            calls.append(("cost", a.label_id, a.timepoint, b.label_id, b.timepoint))
            return float(np.linalg.norm(np.subtract(a.centroid, b.centroid))) / 100.0

        def reappears(a, b):
            calls.append(("back", a.label_id, b.label_id))
            return float(np.linalg.norm(np.subtract(a.centroid, b.centroid))) <= 30.0

        monkeypatch.setattr(mitosis_detection, "cKDTree", tree_cls)
        n = _run(prev, curr, tracks, link_cost=link_cost, next_nuclei=later, reappears=reappears)
        state = sorted((t, [(m.label_id, m.timepoint, m.parent_id) for m in v]) for t, v in tracks.items())
        return n, calls, state

    got, expected = run(cKDTree), run(_FullScan)
    assert got == expected
    assert any(c[0] == "back" for c in got[1]), "the scene must reach the reappearance test"
