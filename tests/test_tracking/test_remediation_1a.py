"""Phase 1 / Workstream 1A tracking-correctness remediation tests.

Covers findings:
- T1: gap closing runs on the local (global_window=0) path.
- T2: ``allow_division`` / ``track_allow_division`` drive ``enable_mitosis``.
- T4: ``hungarian``/``hybrid`` matcher aliases, CSV ``track_method`` mapping,
      and rejection of unknown matchers at startup.
- T5: gap-closing distance scales the Z component by ``z_scale``.
"""

import os
import sys

import numpy as np
import pytest

scipy = pytest.importorskip("scipy", reason="scipy not installed")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import bfs2.tracking.gap_closing as gap_closing_module
import bfs2.tracking.nucleus_tracker as tracker_module
from bfs2.tracking import NucleusTracker, extract_nuclei_from_mask
from bfs2.tracking.gap_closing import close_gaps_across_skip


@pytest.fixture(autouse=True)
def _cpu_tracking(monkeypatch):
    """Force CPU mode for deterministic tests (mirrors test_nucleus_tracker.py), restored afterwards.

    Assigning it at import time never undid it, so the GPU path stayed off for every later
    tracking test on the same xdist worker, not just this file's.
    """
    monkeypatch.setattr(tracker_module, "USE_GPU", False)
    monkeypatch.setattr(gap_closing_module, "USE_GPU", False)


# ---------------------------------------------------------------------------
# T4 — matcher aliasing / rejection (NucleusTracker)
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("alias", ["hungarian", "hybrid"])
def test_matcher_alias_maps_to_overlap(alias):
    tracker = NucleusTracker(search_radius=50.0, matcher=alias)
    assert tracker.matcher == "overlap"


@pytest.mark.unit
def test_matcher_overlap_and_legacy_preserved():
    assert NucleusTracker(search_radius=50.0, matcher="overlap").matcher == "overlap"
    assert NucleusTracker(search_radius=50.0, matcher="legacy").matcher == "legacy"


@pytest.mark.unit
def test_unknown_matcher_rejected_at_construction():
    with pytest.raises(ValueError, match="Unknown tracking matcher"):
        NucleusTracker(search_radius=50.0, matcher="definitely_not_a_matcher")


# ---------------------------------------------------------------------------
# T2 / T4 — orchestrator parameter wiring (capture NucleusTracker kwargs)
# ---------------------------------------------------------------------------


def _capture_tracker_kwargs(monkeypatch):
    """Patch the orchestrator's NucleusTracker and return a dict it fills in."""
    captured: dict = {}

    class _FakeTracker:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.tracks: dict = {}
            self.timepoint_nuclei: dict = {}
            self.timepoint_masks: dict = {}

        def release_frames(self):
            self.timepoint_masks.clear()

        def get_tracking_statistics(self):
            return {
                "total_tracks": 0,
                "total_nuclei": 0,
                "avg_track_length": 0,
                "timepoints_processed": 0,
            }

    import bfs2.tracking.orchestrator as orch

    monkeypatch.setattr(orch, "NucleusTracker", _FakeTracker)
    return captured


def _run_empty(tmp_path, params):
    from bfs2.tracking.orchestrator import process_position_group

    base = {
        "use_gpu": False,
        "write_outputs": False,
        "search_radius": 20.0,
        "voxel_xy_um": "0.16",
        "voxel_z_um": "0.5",
    }
    base.update(params)
    return process_position_group(
        position_key=("pos1", "C0"),
        file_list=[],
        output_dir=tmp_path,
        params=base,
    )


@pytest.mark.unit
def test_allow_division_false_disables_mitosis(tmp_path, monkeypatch):
    captured = _capture_tracker_kwargs(monkeypatch)
    _run_empty(tmp_path, {"allow_division": False})
    assert captured["enable_mitosis"] is False


@pytest.mark.unit
def test_track_allow_division_false_disables_mitosis(tmp_path, monkeypatch):
    captured = _capture_tracker_kwargs(monkeypatch)
    _run_empty(tmp_path, {"track_allow_division": False})
    assert captured["enable_mitosis"] is False


@pytest.mark.unit
def test_enable_mitosis_defaults_true(tmp_path, monkeypatch):
    captured = _capture_tracker_kwargs(monkeypatch)
    _run_empty(tmp_path, {})
    assert captured["enable_mitosis"] is True


@pytest.mark.unit
def test_csv_track_method_maps_to_matcher(tmp_path, monkeypatch):
    captured = _capture_tracker_kwargs(monkeypatch)
    _run_empty(tmp_path, {"track_method": "hungarian"})
    # CSV spelling `track_method` must reach the tracker's `matcher` kwarg.
    assert captured["matcher"] == "hungarian"


@pytest.mark.unit
def test_orchestrator_rejects_unknown_matcher_at_startup(tmp_path):
    # Uses the real NucleusTracker, so an unknown matcher must raise.
    with pytest.raises(ValueError, match="Unknown tracking matcher"):
        _run_empty(tmp_path, {"track_method": "bogus_matcher"})


# ---------------------------------------------------------------------------
# T5 — gap-closing distance scales Z by z_scale
# ---------------------------------------------------------------------------


def _make_nucleus(label_id, timepoint, centroid, area=100, track_id=None):
    from bfs2.tracking import Nucleus

    n = Nucleus(label_id=label_id, mask=None, timepoint=timepoint, centroid=centroid, area=area)
    n.track_id = track_id
    return n


@pytest.mark.unit
def test_gap_closing_z_scale_blocks_large_anisotropic_jump():
    """A pure-Z displacement that is in-gate at z_scale=1 must be rejected when
    z_scale inflates the Z distance past the proximity gate (T5)."""

    def always_plausible(prev_n, next_n, frames=2):
        return True

    # Track ended at t_prev with a nucleus at z=0; reappears 5 voxels away in Z.
    avg_diameter = 10.0  # gate = 0.6 * 10 = 6.0 voxels

    def build_state():
        prev = _make_nucleus(1, 0, (0.0, 5.0, 5.0), track_id=7)
        nxt = _make_nucleus(2, 2, (5.0, 5.0, 5.0))
        tp = {0: [prev], 2: [nxt]}
        tracks = {7: [prev]}
        return prev, nxt, tp, tracks

    # z_scale = 1.0: scaled distance = 5.0 < gate 6.0 -> link succeeds.
    prev, nxt, tp, tracks = build_state()
    close_gaps_across_skip(0, 2, tp, tracks, always_plausible, avg_diameter, 20.0, z_scale=1.0)
    assert nxt.track_id == 7
    assert len(tracks[7]) == 2

    # z_scale = 3.0: scaled distance = 15.0 > gate 6.0 -> link rejected.
    prev2, nxt2, tp2, tracks2 = build_state()
    close_gaps_across_skip(0, 2, tp2, tracks2, always_plausible, avg_diameter, 20.0, z_scale=3.0)
    assert nxt2.track_id is None
    assert len(tracks2[7]) == 1


# ---------------------------------------------------------------------------
# T1 — gap closing runs on the local (global_window=0) path
# ---------------------------------------------------------------------------


def _two_object_mask(b_present):
    """6x20x20 mask: object A always present; object B only when b_present."""
    mask = np.zeros((6, 20, 20), dtype=np.uint16)
    mask[1:5, 2:7, 2:7] = 1  # A (anchor)
    if b_present:
        mask[1:5, 2:7, 13:18] = 2  # B
    return mask


@pytest.mark.unit
def test_gap_closing_relinks_on_local_path():
    """B disappears at t=1 and reappears at t=2; with enable_gap_closing and the
    default global_window=0 it must be re-linked to its original track (T1)."""
    tracker = NucleusTracker(
        search_radius=50.0,
        enable_mitosis=False,
        enable_gap_closing=True,
        max_gap_length=3,
        matcher="overlap",
        global_window=0,
    )

    for t, b in [(0, True), (1, False), (2, True)]:
        mask = _two_object_mask(b_present=b)
        nuclei = extract_nuclei_from_mask(mask, timepoint=t)
        tracker.add_timepoint(t, nuclei, mask)
        tracker.track_timepoint(t)

    # Exactly two tracks: A (3 frames) and B (frames 0 and 2 bridged across 1).
    assert len(tracker.tracks) == 2
    track_lengths = sorted(len(v) for v in tracker.tracks.values())
    assert track_lengths == [2, 3]

    # The 2-frame track must span t=0 and t=2 (the gap-closed B track).
    bridged = [v for v in tracker.tracks.values() if len(v) == 2][0]
    assert [n.timepoint for n in bridged] == [0, 2]


@pytest.mark.unit
def test_gap_closing_disabled_keeps_separate_tracks():
    """Control: with gap closing off, the reappearing object stays a new track."""
    # max_gap_length=1 means the local gap-closing loop (skip in 2..len) never
    # runs, so the reappearing object is NOT bridged. Gap closing stays enabled
    # so per-frame masks are retained for the overlap matcher.
    tracker = NucleusTracker(
        search_radius=50.0,
        enable_mitosis=False,
        enable_gap_closing=True,
        max_gap_length=1,
        matcher="overlap",
        global_window=0,
    )

    for t, b in [(0, True), (1, False), (2, True)]:
        mask = _two_object_mask(b_present=b)
        nuclei = extract_nuclei_from_mask(mask, timepoint=t)
        tracker.add_timepoint(t, nuclei, mask)
        tracker.track_timepoint(t)

    # A (3 frames) + B@t0 (1) + B@t2 (1) = 3 tracks.
    assert len(tracker.tracks) == 3
