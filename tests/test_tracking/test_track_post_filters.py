"""Tests for filter_tracks_by_rules track quality post-filter (WPS-H7)."""

import pytest

from bfs2.tracking.nucleus_tracker import Nucleus
from bfs2.tracking.track_postprocessing import TrackFilter, filter_tracks_by_rules


def _make_nucleus(label_id, timepoint, centroid=(5.0, 5.0, 5.0), area=1000, parent_id=None):
    """Create a Nucleus with the minimal attributes the filter reads."""
    n = Nucleus(label_id, None, timepoint, centroid, area)
    n.parent_id = parent_id
    return n


def _track(timepoints, centroid=(5.0, 5.0, 5.0), parent_id=None):
    """Build a single track (list of Nucleus) over the given timepoints.

    Only the first nucleus carries parent_id (daughter-track convention).
    """
    pts = []
    for i, tp in enumerate(timepoints):
        pts.append(_make_nucleus(1, tp, centroid=centroid, parent_id=parent_id if i == 0 else None))
    return pts


# Image is 10x10x10; an interior centroid is far from every border.
_SHAPE = (10, 10, 10)

# All-disabled sentinel kwargs; individual tests override one gate at a time.
_DISABLED = {
    "min_track_length": 1,
    "max_track_length": 0,
    "min_displacement": 0.0,
    "max_displacement": 0.0,
    "must_start_before": 0,
    "must_end_after": 0,
    "max_gap_fraction": 1.0,
    "remove_edge": False,
    "remove_incomplete": False,
    "remove_division_artifacts": False,
    "n_timepoints": 0,
}


def _run(tracks, **overrides):
    kw = {**_DISABLED, **overrides}
    return filter_tracks_by_rules(tracks, image_shape=_SHAPE, **kw)


@pytest.mark.unit
class TestFilterTracksByRules:
    def test_no_op_at_disabled_sentinels(self):
        """All gates disabled keeps every track unchanged."""
        tracks = {
            1: _track([1]),  # 1-frame
            2: _track([1, 2, 3]),  # interior
            3: _track([1, 2], centroid=(0.0, 5.0, 5.0)),  # border centroid
        }
        kept, counts = _run(tracks)
        assert set(kept.keys()) == {1, 2, 3}
        assert all(v == 0 for v in counts.values())

    def test_min_track_length_drops_short(self):
        """min_track_length=3 drops a 2-frame track, keeps a 3-frame track."""
        tracks = {1: _track([1, 2]), 2: _track([1, 2, 3])}
        kept, counts = _run(tracks, min_track_length=3)
        assert set(kept.keys()) == {2}
        assert counts["short"] == 1

    def test_min_track_length_le_1_is_noop(self):
        """min_track_length=1 keeps a 1-frame track."""
        tracks = {1: _track([1])}
        kept, counts = _run(tracks, min_track_length=1)
        assert set(kept.keys()) == {1}
        assert counts["short"] == 0

    def test_max_track_length_drops_long(self):
        """max_track_length=5 drops a 6-frame track; 0 keeps it."""
        long_track = {1: _track([1, 2, 3, 4, 5, 6])}
        kept, counts = _run(long_track, max_track_length=5)
        assert kept == {}
        assert counts["long"] == 1

        kept0, counts0 = _run({1: _track([1, 2, 3, 4, 5, 6])}, max_track_length=0)
        assert set(kept0.keys()) == {1}
        assert counts0["long"] == 0

    def test_min_displacement_drops_stationary(self):
        """Stationary track (start==end centroid) dropped when min_displacement>0."""
        stationary = _track([1, 2, 3], centroid=(5.0, 5.0, 5.0))
        kept, counts = _run({1: stationary}, min_displacement=1.0)
        assert kept == {}
        assert counts["low_displacement"] == 1

        # Same track is kept at the disabled sentinel.
        kept0, counts0 = _run({1: _track([1, 2, 3])}, min_displacement=0.0)
        assert set(kept0.keys()) == {1}

    def test_max_displacement_drops_fast(self):
        """Large net centroid shift dropped when max_displacement set; kept at 0.0."""
        pts = [
            _make_nucleus(1, 1, centroid=(1.0, 1.0, 1.0)),
            _make_nucleus(1, 2, centroid=(8.0, 8.0, 8.0)),
        ]
        kept, counts = _run({1: pts}, max_displacement=1.0)
        assert kept == {}
        assert counts["high_displacement"] == 1

        pts2 = [
            _make_nucleus(1, 1, centroid=(1.0, 1.0, 1.0)),
            _make_nucleus(1, 2, centroid=(8.0, 8.0, 8.0)),
        ]
        kept0, _ = _run({1: pts2}, max_displacement=0.0)
        assert set(kept0.keys()) == {1}

    def test_must_start_before_drops_late_start(self):
        """Track starting at tp=5 dropped when must_start_before=3; kept at 0."""
        tracks = {1: _track([5, 6, 7])}
        kept, counts = _run(tracks, must_start_before=3)
        assert kept == {}
        assert counts["late_start"] == 1

        kept0, _ = _run({1: _track([5, 6, 7])}, must_start_before=0)
        assert set(kept0.keys()) == {1}

    def test_must_end_after_drops_early_end(self):
        """Track ending at tp=2 dropped when must_end_after=8; kept at 0."""
        tracks = {1: _track([1, 2])}
        kept, counts = _run(tracks, must_end_after=8)
        assert kept == {}
        assert counts["early_end"] == 1

        kept0, _ = _run({1: _track([1, 2])}, must_end_after=0)
        assert set(kept0.keys()) == {1}

    def test_max_gap_fraction_drops_gappy(self):
        """Track observed at tp [1,5] (gap_frac 0.6) dropped at 0.2; kept at >=1.0."""
        gappy = {1: _track([1, 5])}  # span=5, observed=2 -> gap_frac=0.6
        kept, counts = _run(gappy, max_gap_fraction=0.2)
        assert kept == {}
        assert counts["gappy"] == 1

        kept0, _ = _run({1: _track([1, 5])}, max_gap_fraction=1.0)
        assert set(kept0.keys()) == {1}

    def test_remove_edge_drops_border_centroid(self):
        """Centroid at (0,y,x) dropped when remove_edge=True; interior kept; False keeps border."""
        border = {1: _track([1, 2], centroid=(0.0, 5.0, 5.0))}
        kept, counts = _run(border, remove_edge=True)
        assert kept == {}
        assert counts["edge"] == 1

        interior = {2: _track([1, 2], centroid=(5.0, 5.0, 5.0))}
        kept_i, counts_i = _run(interior, remove_edge=True)
        assert set(kept_i.keys()) == {2}
        assert counts_i["edge"] == 0

        kept_off, _ = _run({1: _track([1, 2], centroid=(0.0, 5.0, 5.0))}, remove_edge=False)
        assert set(kept_off.keys()) == {1}

    def test_remove_edge_2d_image_shape(self):
        """2D (Y,X) promotes to (1,Y,X); the degenerate z-dim must NOT count as edge.

        A track whose centroid is interior in Y/X (5,5 within a 10x10 frame) is kept
        even though its promoted z==0: the z-edge gate is skipped when z_max<=1, so a
        2D run with remove_edge=True no longer drops every track.
        """
        interior = {1: _track([1, 2], centroid=(0.0, 5.0, 5.0))}
        kept, counts = filter_tracks_by_rules(
            interior,
            image_shape=(10, 10),
            **{**_DISABLED, "remove_edge": True},
        )
        assert set(kept.keys()) == {1}
        assert counts["edge"] == 0

    def test_remove_incomplete_drops_partial(self):
        """With n_timepoints=10, a tp 1..4 track dropped; full-span gapless kept."""
        partial = {1: _track([1, 2, 3, 4])}
        kept, counts = _run(partial, remove_incomplete=True, n_timepoints=10)
        assert kept == {}
        assert counts["incomplete"] == 1

        full = {2: _track([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])}
        kept_f, counts_f = _run(full, remove_incomplete=True, n_timepoints=10)
        assert set(kept_f.keys()) == {2}
        assert counts_f["incomplete"] == 0

    def test_remove_division_artifacts_drops_short_daughter(self):
        """1-frame daughter (parent_id set) dropped; non-daughter 1-frame not dropped by this gate."""
        daughter = {1: _track([5], parent_id=99)}
        kept, counts = _run(daughter, remove_division_artifacts=True)
        assert kept == {}
        assert counts["division_artifact"] == 1

        non_daughter = {2: _track([5], parent_id=None)}
        kept_nd, counts_nd = _run(non_daughter, remove_division_artifacts=True)
        assert set(kept_nd.keys()) == {2}
        assert counts_nd["division_artifact"] == 0

    def test_returns_removed_counts(self):
        """removed_counts sums to (input - kept) and tags each reason."""
        tracks = {
            1: _track([1, 2]),  # short (len 2 < 3)
            2: _track([1, 2, 6]),  # len 3, span 6 -> gap_frac 0.5 > 0.2
            3: _track([1, 2, 3]),  # kept
        }
        kept, counts = _run(tracks, min_track_length=3, max_gap_fraction=0.2)
        assert set(kept.keys()) == {3}
        assert counts["short"] == 1
        assert counts["gappy"] == 1
        assert sum(counts.values()) == len(tracks) - len(kept)

    def test_empty_tracks_returns_empty(self):
        """filter_tracks_by_rules({}, ...) returns ({}, all-zero counts)."""
        kept, counts = _run({})
        assert kept == {}
        assert all(v == 0 for v in counts.values())


def _points(timepoints, xs, area=100):
    """Build TrackFilter input points: (z, y, x) centroids at the given timepoints."""
    return [
        {"centroid": [0.0, 0.0, float(x)], "area": area, "timepoint": int(tp)}
        for tp, x in zip(timepoints, xs, strict=True)
    ]


# Rule kwargs shared by the TrackFilter tests: late-starting tracks, 5 px/frame allowed.
_RULES = {
    "min_track_length_later": 4,
    "early_timepoint_threshold": 10,
    "max_displacement_per_frame": 5.0,
    "max_total_displacement": 500.0,
    "max_area_cv": 1.0,
    "max_displacement_cv": 2.0,
}


@pytest.mark.unit
class TestTrackFilterMetrics:
    def _metrics(self, points):
        return TrackFilter(use_gpu=False).compute_metrics({"1": points})["1"]

    def test_stationary_track_has_zero_displacement_cv_and_is_kept(self):
        """A perfectly stationary track is not erratic: cv 0, not removed."""
        m = self._metrics(_points(range(20, 30), [1.0] * 10))
        assert m["displacement_cv"] == 0.0
        assert TrackFilter.rule_filter(m, **_RULES) == (False, "valid")

    def test_gapped_track_displacement_is_per_elapsed_frame_and_is_kept(self):
        """1 px/frame across 10-frame gaps stays under a 5 px/frame limit."""
        m = self._metrics(_points(range(20, 70, 10), range(0, 50, 10)))
        assert m["max_displacement"] == pytest.approx(1.0)
        assert m["mean_displacement"] == pytest.approx(1.0)
        assert m["total_displacement"] == pytest.approx(40.0)
        assert TrackFilter.rule_filter(m, **_RULES) == (False, "valid")

    def test_gapped_track_exceeding_per_frame_limit_is_still_removed(self):
        """Dividing by elapsed frames must not disarm the gate: 10 px/frame over a gap is removed."""
        m = self._metrics(_points(range(20, 70, 10), range(0, 500, 100)))
        assert m["max_displacement"] == pytest.approx(10.0)
        assert TrackFilter.rule_filter(m, **_RULES)[0] is True

    def test_variable_motion_still_removed_as_erratic(self):
        """Genuinely variable per-frame motion keeps a high cv and is removed."""
        m = self._metrics(_points(range(20, 27), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0]))
        assert m["displacement_cv"] > _RULES["max_displacement_cv"]
        assert TrackFilter.rule_filter(m, **_RULES)[0] is True

    def test_duplicate_timepoints_count_as_one_elapsed_frame(self):
        """A repeated timepoint must not divide by zero; the step counts as one frame."""
        m = self._metrics(_points([20, 20, 21, 22], [0.0, 3.0, 6.0, 9.0]))
        assert m["max_displacement"] == pytest.approx(3.0)
        assert TrackFilter.rule_filter(m, **_RULES) == (False, "valid")


@pytest.mark.unit
def test_a_short_parent_already_dividing_in_the_first_frame_is_kept():
    """AICS61: 124 exists only at T100, where the recording starts, and divides into 139/140."""
    parent = _track([100])
    parent[0].children_ids = [2, 3]
    tracks = {1: parent, 2: _track(range(101, 110), parent_id=1), 3: _track(range(101, 110), parent_id=1)}
    kept, counts = _run(tracks, min_track_length=3)
    assert set(kept) == {1, 2, 3} and counts["short"] == 0


@pytest.mark.unit
def test_a_short_daughter_born_at_the_end_of_the_series_is_kept():
    parent = _track(range(100, 108))
    parent[-1].children_ids = [2]
    tracks = {1: parent, 2: _track([108, 109], parent_id=1)}
    kept, _ = _run(tracks, min_track_length=3)
    assert set(kept) == {1, 2}


@pytest.mark.unit
def test_a_short_track_without_lineage_at_the_boundary_is_still_removed():
    tracks = {1: _track([100]), 2: _track(range(100, 110)), 3: _track([108, 109])}
    kept, counts = _run(tracks, min_track_length=3)
    assert set(kept) == {2} and counts["short"] == 2


@pytest.mark.unit
def test_the_boundary_exemption_uses_the_recording_bounds_not_the_detections():
    """A short dividing track at T105 is at the boundary only if the recording starts there."""
    parent = _track([105])
    parent[0].children_ids = [2]
    tracks = {1: parent, 2: _track(range(106, 115), parent_id=1)}
    kept, _ = _run(tracks, min_track_length=3, series_bounds=(100, 114))
    assert set(kept) == {2}
    kept, _ = _run(tracks, min_track_length=3, series_bounds=(105, 114))
    assert set(kept) == {1, 2}


@pytest.mark.unit
def test_frames_hidden_inside_a_merge_are_not_counted_as_gaps():
    """AICS61 480 (T278-T282, then T285 after hiding inside 479) was deleted as gappy."""
    track = _track([278, 279, 280, 281, 282, 285])
    kept, counts = _run({1: track}, max_gap_fraction=0.2)
    assert kept == {} and counts["gappy"] == 1
    track[-1].hidden_before = 2
    kept, _ = _run({1: track}, max_gap_fraction=0.2)
    assert set(kept) == {1}
