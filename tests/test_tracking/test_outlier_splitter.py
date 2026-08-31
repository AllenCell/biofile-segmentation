"""N12 — outlier-step splitter: z anisotropy, robust scale, all outliers.

Three defects in one function:

* displacements were unscaled in z, so a deep jump measured in slice indices was
  compared against a lateral-pixel threshold and never split;
* the scale was the sample ``std`` of the same displacements, so teleports
  inflated their own threshold above themselves (zero splits);
* only the *first* outlier step was split, leaving later teleports intact.
"""

from __future__ import annotations

import pytest

from bfs2.tracking.outlier_splitter import (
    add_outlier_splitter_method,
    split_tracks_on_outlier_steps,
)

pytestmark = pytest.mark.unit


class _Nucleus:
    def __init__(self, centroid, track_id=1):
        self.centroid = centroid
        self.track_id = track_id


def _lateral_track(steps):
    """Track moving along x by ``steps`` (z and y fixed)."""
    x = 0.0
    pts = [(0.0, 0.0, 0.0)]
    for d in steps:
        x += d
        pts.append((0.0, 0.0, x))
    return [_Nucleus(p) for p in pts]


def _axial_track(steps):
    """Track moving along z by ``steps`` (y and x fixed)."""
    z = 0.0
    pts = [(0.0, 0.0, 0.0)]
    for d in steps:
        z += d
        pts.append((z, 0.0, 0.0))
    return [_Nucleus(p) for p in pts]


def _lengths(tracks):
    return sorted(len(v) for v in tracks.values())


# --------------------------------------------------------------------------
# Robust scale — a teleport must not inflate its own threshold
# --------------------------------------------------------------------------


def test_single_teleport_is_split_despite_inflating_the_std(tmp_path=None):
    """Test that one large jump among small steps is split.

    With the sample std, ``median + 4*std`` sits well above the jump itself.
    """
    tracks = {1: _lateral_track([2, 2, 2, 2, 300, 2, 2, 2])}

    out, next_id = split_tracks_on_outlier_steps(tracks, next_track_id=2, avg_diameter=10.0)

    assert _lengths(out) == [4, 5]
    assert next_id == 3


def test_two_teleports_produce_three_segments():
    """Test that every outlier step splits, not just the first."""
    tracks = {1: _lateral_track([2, 2, 2, 2, 300, 2, 2, 2, 300, 2, 2, 2])}

    out, next_id = split_tracks_on_outlier_steps(tracks, next_track_id=2, avg_diameter=10.0)

    assert _lengths(out) == [4, 4, 5]
    assert next_id == 4
    # Every segment carries a distinct track id, and the tail nuclei were relabelled.
    for tid, seg in out.items():
        if tid != 1:
            assert {n.track_id for n in seg} == {tid}


def test_uniform_fast_track_is_not_split():
    """Test that a fast but steady track survives intact.

    Every step here exceeds the ``1.5 x diameter`` floor, and MAD is exactly 0,
    so an unfloored robust scale would split on the 1-unit deviation.
    """
    tracks = {1: _lateral_track([40, 40, 40, 41])}

    out, next_id = split_tracks_on_outlier_steps(tracks, next_track_id=2, avg_diameter=10.0)

    assert _lengths(out) == [5]
    assert next_id == 2


def test_noisy_track_without_outliers_is_not_split():
    """Test that ordinary sub-threshold jitter never splits."""
    tracks = {1: _lateral_track([3, 5, 4, 6, 3, 5, 4])}

    out, next_id = split_tracks_on_outlier_steps(tracks, next_track_id=2, avg_diameter=10.0)

    assert _lengths(out) == [8]
    assert next_id == 2


# --------------------------------------------------------------------------
# z anisotropy
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("z_scale", "expected"),
    [
        (1.0, [6]),  # 6 slices measured as 6 lateral px -> under the 15 px floor
        (3.125, [3, 3]),  # 6 slices == 18.75 lateral px -> a teleport
    ],
)
def test_axial_jump_split_depends_on_z_scale(z_scale, expected):
    """Test that z anisotropy decides whether a deep jump is a teleport.

    Identical geometry, only ``z_scale`` differs — the parameter must be
    load-bearing, not decoration.
    """
    tracks = {1: _axial_track([0.2, 0.2, 6, 0.2, 0.2])}

    out, _ = split_tracks_on_outlier_steps(tracks, next_track_id=2, avg_diameter=10.0, z_scale=z_scale)

    assert _lengths(out) == expected


def test_z_scale_defaults_to_isotropic():
    """Test that omitting z_scale leaves z unscaled (previous behaviour)."""
    steps = [0.2, 0.2, 6, 0.2, 0.2]
    explicit, _ = split_tracks_on_outlier_steps(
        {1: _axial_track(steps)}, next_track_id=2, avg_diameter=10.0, z_scale=1.0
    )
    default, _ = split_tracks_on_outlier_steps({1: _axial_track(steps)}, next_track_id=2, avg_diameter=10.0)

    assert _lengths(default) == _lengths(explicit)


def test_lateral_displacement_unaffected_by_z_scale():
    """Test that z_scale does not move a purely lateral track's threshold."""
    steps = [2, 2, 2, 2, 300, 2, 2, 2]
    a, _ = split_tracks_on_outlier_steps({1: _lateral_track(steps)}, next_track_id=2, avg_diameter=10.0, z_scale=1.0)
    b, _ = split_tracks_on_outlier_steps({1: _lateral_track(steps)}, next_track_id=2, avg_diameter=10.0, z_scale=8.0)

    assert _lengths(a) == _lengths(b) == [4, 5]


# --------------------------------------------------------------------------
# Threshold floor / guards
# --------------------------------------------------------------------------


def test_search_radius_used_when_no_avg_diameter():
    """Test that the fallback baseline raises the floor and suppresses the split."""
    steps = [2, 2, 2, 2, 60, 2, 2, 2]

    with_diameter, _ = split_tracks_on_outlier_steps({1: _lateral_track(steps)}, next_track_id=2, avg_diameter=10.0)
    with_radius, _ = split_tracks_on_outlier_steps({1: _lateral_track(steps)}, next_track_id=2, search_radius=50.0)

    assert _lengths(with_diameter) == [4, 5]  # floor 15 -> 60 is a teleport
    assert _lengths(with_radius) == [9]  # floor 75 -> 60 is within reach


def test_short_tracks_are_skipped():
    """Test that tracks shorter than 3 points are never split."""
    tracks = {1: _lateral_track([500])}

    out, next_id = split_tracks_on_outlier_steps(tracks, next_track_id=2, avg_diameter=10.0)

    assert _lengths(out) == [2]
    assert next_id == 2


def test_higher_k_sigma_is_more_conservative():
    """Test that k_sigma still modulates the threshold."""
    steps = [2, 2, 2, 2, 30, 2, 2, 8, 2]

    low, _ = split_tracks_on_outlier_steps({1: _lateral_track(steps)}, next_track_id=2, avg_diameter=4.0, k_sigma=1.0)
    high, _ = split_tracks_on_outlier_steps({1: _lateral_track(steps)}, next_track_id=2, avg_diameter=4.0, k_sigma=50.0)

    assert len(low) > len(high)


def test_multiple_tracks_get_distinct_new_ids():
    """Test that ids stay unique when several tracks split in one pass."""
    tracks = {
        1: _lateral_track([2, 2, 300, 2, 2]),
        7: _lateral_track([2, 2, 300, 2, 300, 2]),
    }

    out, next_id = split_tracks_on_outlier_steps(tracks, next_track_id=8, avg_diameter=10.0)

    assert len(out) == 5
    assert len(set(out)) == 5
    assert next_id == 11


# --------------------------------------------------------------------------
# Instance-binding shim
# --------------------------------------------------------------------------


def test_add_outlier_splitter_method_forwards_z_scale():
    """Test that the dynamically bound method passes the tracker's z_scale."""

    class _Tracker:
        def __init__(self):
            self.tracks = {1: _axial_track([0.2, 0.2, 6, 0.2, 0.2])}
            self.next_track_id = 2
            self.search_radius = 50.0
            self.avg_diameter = 10.0
            self.z_scale = 3.125

    tracker = _Tracker()
    add_outlier_splitter_method(tracker)
    tracker.split_on_outlier_step()

    assert _lengths(tracker.tracks) == [3, 3]


def test_add_outlier_splitter_method_defaults_z_scale_when_absent():
    """Test that a tracker with no z_scale attribute still works (isotropic)."""

    class _Tracker:
        def __init__(self):
            self.tracks = {1: _axial_track([0.2, 0.2, 6, 0.2, 0.2])}
            self.next_track_id = 2
            self.search_radius = 50.0
            self.avg_diameter = 10.0

    tracker = _Tracker()
    add_outlier_splitter_method(tracker)
    tracker.split_on_outlier_step()

    assert _lengths(tracker.tracks) == [6]


# --------------------------------------------------------------------------
# NucleusTracker.split_on_outlier_step — the path production actually calls
# --------------------------------------------------------------------------


def _tracker_with(track, *, z_scale):
    """A real NucleusTracker carrying one track of real Nucleus objects."""
    from bfs2.tracking.nucleus_tracker import Nucleus, NucleusTracker

    tracker = NucleusTracker(search_radius=50.0, z_scale=z_scale)
    tracker.avg_diameter = 10.0
    tracker.tracks = {1: [Nucleus(i + 1, None, i, n.centroid, 1) for i, n in enumerate(track)]}
    tracker.next_track_id = 2
    return tracker


@pytest.mark.parametrize(("z_scale", "expected"), [(1.0, [6]), (3.125, [3, 3])])
def test_tracker_split_on_outlier_step_uses_its_own_z_scale(z_scale, expected):
    """Test that the class method forwards ``self.z_scale``, not the 1.0 default.

    ``add_outlier_splitter_method`` is a legacy shim; ``orchestrator`` calls this
    method. Identical geometry, only the tracker's z_scale differs.
    """
    tracker = _tracker_with(_axial_track([0.2, 0.2, 6, 0.2, 0.2]), z_scale=z_scale)

    tracker.split_on_outlier_step()

    assert _lengths(tracker.tracks) == expected


@pytest.mark.parametrize("bad", [0, 0.0, -1.0, -3.125, float("nan"), float("inf"), float("-inf")])
def test_tracker_rejects_a_z_scale_that_would_erase_the_z_component(bad):
    """Test that a non-positive or non-finite z_scale is refused at construction.

    ``z_scale=0`` multiplies every z displacement by zero, so an axial teleport
    measures as no movement at all and is silently never split (nor gated, nor
    counted as a mitosis displacement). ``orchestrator`` passes an explicit
    ``z_scale`` param through verbatim, so these values arrive straight from
    processing_parameters.csv.
    """
    from bfs2.tracking.nucleus_tracker import NucleusTracker

    with pytest.raises(ValueError, match="finite value greater than 0"):
        NucleusTracker(search_radius=50.0, z_scale=bad)


@pytest.mark.parametrize("good", [1.0, 3.125, 0.5, 1e-6, 1000.0])
def test_tracker_accepts_every_usable_z_scale(good):
    """Test that the guard rejects only the unusable values, not small or large ones."""
    from bfs2.tracking.nucleus_tracker import NucleusTracker

    assert NucleusTracker(search_radius=50.0, z_scale=good).z_scale == good


def test_tracker_z_scale_defaults_when_omitted():
    """Test that None still means the documented 3.125 default, not a rejection."""
    from bfs2.tracking.nucleus_tracker import NucleusTracker

    assert NucleusTracker(search_radius=50.0).z_scale == 3.125
    assert NucleusTracker(search_radius=50.0, z_scale=None).z_scale == 3.125


def test_tracker_rejects_a_non_numeric_z_scale_with_the_same_error():
    """Test that unparseable text reports the configuration error, not a cast error.

    ``orchestrator`` forwards the CSV value verbatim, so ``z_scale`` can arrive as
    a string. ``float("invalid")`` raised a bare "could not convert string to
    float" that names neither the parameter nor the file to edit.
    """
    from bfs2.tracking.nucleus_tracker import NucleusTracker

    for bad in ("invalid", "", [], object()):
        with pytest.raises(ValueError, match="finite value greater than 0"):
            NucleusTracker(search_radius=50.0, z_scale=bad)


def test_tracker_accepts_a_numeric_string_z_scale():
    """Test that the new try/except did not turn a parseable "3.125" into an error."""
    from bfs2.tracking.nucleus_tracker import NucleusTracker

    assert NucleusTracker(search_radius=50.0, z_scale="3.125").z_scale == 3.125


@pytest.mark.parametrize("bad", [0, 0.0, -1.0, -3.125, float("nan"), float("inf"), float("-inf"), "invalid", None])
def test_splitter_rejects_a_z_scale_that_would_erase_the_z_component(bad):
    """Test that the standalone splitter validates z_scale itself.

    ``NucleusTracker`` guards its constructor, but this function is public and is
    also reached through ``add_outlier_splitter_method``, so a direct caller
    passing 0 previously multiplied the z displacement away and kept an axial
    teleport as one unbroken track.
    """
    with pytest.raises(ValueError, match="finite value greater than 0"):
        split_tracks_on_outlier_steps(
            {1: _axial_track([0.2, 0.2, 30, 0.2, 0.2])}, next_track_id=2, avg_diameter=10.0, z_scale=bad
        )


def test_splitter_still_splits_the_axial_teleport_at_a_valid_z_scale():
    """Test that the new guard did not change the behaviour for usable values."""
    split, _ = split_tracks_on_outlier_steps(
        {1: _axial_track([0.2, 0.2, 30, 0.2, 0.2])}, next_track_id=2, avg_diameter=10.0, z_scale=1.0
    )

    assert _lengths(split) == [3, 3]


def test_tracker_split_on_outlier_step_returns_new_segment_count():
    """Test the documented return value: new segments, not tracks touched.

    Two teleports in one track produce three segments, i.e. two new ids — the
    orchestrator logs this number.
    """
    tracker = _tracker_with(_lateral_track([2, 2, 2, 2, 300, 2, 2, 2, 300, 2, 2, 2]), z_scale=1.0)

    assert tracker.split_on_outlier_step() == 2
    assert _lengths(tracker.tracks) == [4, 4, 5]
