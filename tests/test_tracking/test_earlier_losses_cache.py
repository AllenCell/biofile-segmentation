"""The quiet-frame noise floor's per-track link cache returns exactly what a full rescan does."""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.tracking import mitosis_detection
from bfs2.tracking.mitosis_detection import EarlierLosses
from bfs2.tracking.nucleus_tracker import Nucleus


def _rescan(tracks_dict, timepoint):
    """The pre-cache implementation: sort every track and walk its frame links."""
    losses = []
    for track in tracks_dict.values():
        ordered = sorted(track, key=lambda n: n.timepoint)
        for p, n in zip(ordered, ordered[1:], strict=False):
            if n.timepoint < timepoint and n.timepoint == p.timepoint + 1:
                losses.extend(mitosis_detection._continuation_losses([n], {n.track_id: p}))
    return losses


def _nuc(rng, tp, track_id):
    n = Nucleus(label_id=int(rng.integers(1, 999)), mask=None, timepoint=tp, centroid=(0.0, 0.0, 0.0), area=0)
    n.area = int(rng.integers(0, 4)) and int(rng.integers(50, 150))  # some zero areas
    n.touches_border = bool(rng.random() < 0.1)
    n.track_id = track_id
    return n


@pytest.mark.unit
def test_cached_losses_equal_a_full_rescan_through_appends_edits_and_removals():
    rng = np.random.default_rng(11)
    tracks: dict[int, list[Nucleus]] = {}
    cache = EarlierLosses()
    next_id = 1
    for t in range(80):
        for key in list(tracks):
            r = rng.random()
            if r < 0.6:
                tracks[key].append(_nuc(rng, t, key))  # continues
            elif r < 0.7 and tracks[key]:
                tracks[key][-1] = _nuc(rng, tracks[key][-1].timepoint, key)  # successor exchanged
            elif r < 0.75:
                tracks[key].insert(0, _nuc(rng, max(0, t - 5), key))  # out-of-order member
            elif r < 0.8:
                del tracks[key]
            elif r < 0.85 and len(tracks[key]) > 2:
                tracks[key].pop(1)
        for _ in range(int(rng.integers(0, 3))):
            tracks[next_id] = [_nuc(rng, t, next_id)]
            next_id += 1
        cutoff = t + 1 - int(rng.integers(0, 3))
        assert cache(tracks, cutoff) == _rescan(tracks, cutoff)
    assert mitosis_detection._earlier_losses(tracks, 50) == _rescan(tracks, 50)
