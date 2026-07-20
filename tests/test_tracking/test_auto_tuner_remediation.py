"""Phase 1 / Workstream 1A auto-tuner remediation tests.

Covers findings:
- T7: first-pass tracking uses the actual sampled frame index as the timepoint.
- T8: high new/lost-rate refinement LOWERS min_overlap_fraction (matches its
      stated rationale of accepting more matches).
- S12: first-pass displacement statistics scale the Z component by anisotropy.
- S13: ``timepoints_processed`` reflects the actual sampled frame count.
"""

import os
import sys

import numpy as np
import pytest

scipy = pytest.importorskip("scipy", reason="scipy not installed")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from bfs2.tracking import auto_tuner
from bfs2.tracking.auto_tuner import FirstPassTracker, TrackingResultsAnalyzer


class _FakeNucleus:
    def __init__(self, track_id, centroid, area=100):
        self.track_id = track_id
        self.centroid = centroid
        self.area = area


class _FakeTracker:
    """Minimal tracker stand-in for FirstPassTracker.run()."""

    def __init__(self, **kwargs):
        self.tracks: dict = {}

    def add_timepoint(self, timepoint, nuclei, mask):
        pass

    def track_timepoint(self, timepoint):
        return [timepoint]


def _patch_tracking_deps(monkeypatch, frames_by_tp, captured_timepoints):
    """Patch load_single_mask / extract_nuclei / NucleusTracker for run()."""
    monkeypatch.setattr(
        "bfs2.tracking.file_utils.load_single_mask",
        lambda path: np.zeros((2, 4, 4), dtype=np.uint16),
    )

    def fake_extract(mask, timepoint):
        captured_timepoints.append(timepoint)
        return frames_by_tp.get(timepoint, [])

    monkeypatch.setattr("bfs2.tracking.nucleus_tracker.extract_nuclei_from_mask", fake_extract)
    monkeypatch.setattr("bfs2.tracking.nucleus_tracker.NucleusTracker", _FakeTracker)


@pytest.mark.unit
def test_first_pass_uses_actual_sample_indices(monkeypatch):
    """T7: with sub-sampled frames the timepoints must be the real frame indices
    (e.g. 0,2,4,...) not the dense loop counter (0,1,2,...)."""
    n_files = 20
    files = [f"mask_{i:03d}.tif" for i in range(n_files)]
    fpt = FirstPassTracker(files, sample_fraction=0.15, anisotropy_ratio=1.0)

    captured: list = []
    _patch_tracking_deps(monkeypatch, frames_by_tp={}, captured_timepoints=captured)

    fpt.run(search_radius=20.0)

    # n_sample = max(10, int(20*0.15)) = 10; step = 20 // 10 = 2.
    assert captured == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]


@pytest.mark.unit
def test_first_pass_scales_z_displacement_by_anisotropy(monkeypatch):
    """S12: a pure 1-voxel Z move with anisotropy_ratio=3 must report a Z (and
    overall) displacement of 3.0, not the raw 1.0."""
    aniso = 3.0
    files = ["mask_000.tif", "mask_001.tif"]
    fpt = FirstPassTracker(files, sample_fraction=0.5, anisotropy_ratio=aniso)

    # n_sample = max(10, 1) = 10 >= 2 -> sample_indices = [0, 1].
    frames = {
        0: [_FakeNucleus(track_id=5, centroid=(0.0, 0.0, 0.0))],
        1: [_FakeNucleus(track_id=5, centroid=(1.0, 0.0, 0.0))],
    }
    captured: list = []
    _patch_tracking_deps(monkeypatch, frames_by_tp=frames, captured_timepoints=captured)

    stats = fpt.run(search_radius=20.0)

    assert stats.median_z_displacement == pytest.approx(3.0)
    assert stats.median_displacement == pytest.approx(3.0)


@pytest.mark.unit
def test_first_pass_records_actual_timepoints_processed(monkeypatch):
    """S13: timepoints_processed must equal the actual sampled count."""
    n_files = 20
    files = [f"mask_{i:03d}.tif" for i in range(n_files)]
    fpt = FirstPassTracker(files, sample_fraction=0.15, anisotropy_ratio=1.0)

    captured: list = []
    _patch_tracking_deps(monkeypatch, frames_by_tp={}, captured_timepoints=captured)
    fpt.run(search_radius=20.0)

    # Actual sampled frames = 10; the old estimate int(20 * 0.15) = 3 was wrong.
    assert fpt._timepoints_processed == 10
    assert fpt._timepoints_processed != int(n_files * fpt.sample_fraction)


@pytest.mark.unit
def test_refinement_lowers_min_overlap_fraction():
    """T8: high new+lost rates should LOWER min_overlap_fraction below the
    current value (the rationale is to accept more matches)."""
    analyzer = TrackingResultsAnalyzer()

    # 2 frames, each with very high new/lost counts -> rates > 5/frame.
    frame_stats = [
        {"new_tracks": 20, "lost_tracks": 20, "matched": 1},
        {"new_tracks": 20, "lost_tracks": 20, "matched": 1},
    ]
    current_params = {"track_min_overlap_fraction": 0.05}

    suggestions = analyzer._analyze_frame_stats(frame_stats, current_params)

    overlap_suggestions = [s for s in suggestions if s.parameter == "track_min_overlap_fraction"]
    assert overlap_suggestions, "expected a min_overlap_fraction suggestion"
    suggestion = overlap_suggestions[0]
    assert suggestion.suggested_value < suggestion.current_value
    assert suggestion.suggested_value == pytest.approx(0.03)
