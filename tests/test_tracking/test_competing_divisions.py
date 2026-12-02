"""Competing division hypotheses: when two mothers could each have divided into the same nucleus,
the division model's likelier division wins in the assignment step's overlap mitosis
(PhC-C2DL-PSC 01: a neighbour's continuation beside a dividing mother)."""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.tracking.cost_functions import swap_if_better
from bfs2.tracking.nucleus_tracker import Nucleus


def _nuc(label, tp, area, track_id=None, centroid=(0.0, 50.0, 50.0)):
    n = Nucleus(label_id=label, mask=None, timepoint=tp, centroid=centroid, area=area)
    n.volume_um3 = area * 0.003048
    n.track_id = track_id
    return n


def _swap(division_probability, a_area=2000):
    """Mothers A and B, each matched; the unmatched nucleus q links most cheaply to A."""
    a, b = _nuc(1, 0, a_area, track_id=1), _nuc(2, 0, 2000, track_id=2)
    a1, b1, q = _nuc(1, 1, 900, track_id=1), _nuc(2, 1, 900, track_id=2), _nuc(3, 1, 800)
    tracks = {1: [a, a1], 2: [b, b1]}
    cost = np.array([[0.30, 0.90, 0.35], [0.90, 0.30, 0.40]], dtype=np.float32)
    swap_if_better(
        cost,
        [a, b],
        [a1, b1, q],
        {0, 1},
        {0, 1},
        {0: 0, 1: 1},
        lambda p, c: True,
        tracks,
        {},
        [5],
        division_probability=division_probability,
    )
    return (a, b), (a1, b1, q)


@pytest.mark.unit
def test_overlap_mitosis_gives_the_nucleus_to_the_likelier_mother():
    scores = {1: 0.2, 2: 0.9}
    (a, b), (a1, b1, q) = _swap(lambda p, d1, d2: scores[p.label_id])

    assert q.parent_id == 2 and b1.parent_id == 2, "the model's likelier division wins"
    assert not a.children_ids and a1.track_id == 1


@pytest.mark.unit
def test_overlap_mitosis_without_a_model_takes_the_cheapest_mother():
    (a, b), (a1, b1, q) = _swap(None)

    assert q.parent_id == 1 and a1.parent_id == 1
    assert not b.children_ids and b1.track_id == 2


@pytest.mark.unit
def test_a_competing_mother_cannot_divide_where_the_cheapest_one_could_not():
    """A's division fails the volume checks (her daughters would outgrow her): B, however likely,
    does not take q -- the model re-decides which mother divided, never whether one did."""
    scores = {1: 0.2, 2: 0.9}
    (a, b), (a1, b1, q) = _swap(lambda p, d1, d2: scores[p.label_id], a_area=1000)

    assert q.parent_id is None and not b.children_ids and not a.children_ids


def _two_divisions(unmatched_first: str):
    """Mothers A and B both divide: q1's cheapest mother is A, q2's is B, and the model finds
    A -> q2 the likeliest of the three divisions on offer (Fluo-N2DH-SIM+ 02 T143)."""
    a, b = _nuc(1, 0, 2000, track_id=1), _nuc(2, 0, 2000, track_id=2)
    a1, b1 = _nuc(1, 1, 900, track_id=1), _nuc(2, 1, 900, track_id=2)
    q1, q2 = _nuc(3, 1, 800), _nuc(4, 1, 800)
    costs = {id(a1): (0.33, 0.90), id(b1): (0.90, 0.28), id(q1): (0.485, 0.90), id(q2): (0.659, 0.45)}
    curr = [a1, b1, q1, q2] if unmatched_first == "q1" else [a1, b1, q2, q1]
    cost = np.array([[costs[id(n)][row] for n in curr] for row in (0, 1)], dtype=np.float32)
    scores = {(1, 3): 0.6, (1, 4): 0.9, (2, 4): 0.5}
    swap_if_better(
        cost,
        [a, b],
        curr,
        {0, 1},
        {0, 1},
        {0: 0, 1: 1},
        lambda p, c: True,
        {1: [a, a1], 2: [b, b1]},
        {},
        [5],
        division_probability=lambda p, d1, d2: scores[(p.label_id, d2.label_id)],
    )
    return q1, q2


@pytest.mark.unit
@pytest.mark.parametrize("unmatched_first", ["q1", "q2"])
def test_a_competing_mother_is_not_taken_from_her_own_daughter(unmatched_first):
    """Both mothers divide, whichever newborn comes first in the frame's list.

    Handing q2 to A because A -> q2 is the likelier division left q1, whose only admissible
    mother is A, with none, and B never divided. Which of the two was considered first was
    decided by the mask's label numbering.
    """
    q1, q2 = _two_divisions(unmatched_first)

    assert (q1.parent_id, q2.parent_id) == (1, 2)
