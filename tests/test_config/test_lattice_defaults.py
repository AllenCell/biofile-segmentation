"""The tuned lattice tracking defaults (r80 sweep) + mitosis-precision wiring."""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.config import get_config_lattice_isotropic_h2b
from bfs2.tracking.auto_tuner import TRACKING_PROFILES
from bfs2.types.requests import TrackingRequest


@pytest.mark.unit
def test_lattice_config_uses_tuned_tracking_params():
    # Re-measured 2026-09 on the denoised/3d_flows pipeline and scored on DIVISION
    # accuracy (see TRACKING_PROFILES["lattice"]). The old 80 um came from the
    # pre-denoise 2d_stitched pipeline; on current data it calls 138 divisions
    # against the ~100 implied by the object count, where 9.5 um calls 104.
    c = get_config_lattice_isotropic_h2b()
    assert c.tracking.max_jump_factor == 1.8
    assert c.tracking.z_scale == 1.0  # isotropic
    assert c.tracking.search_radius == round(9.5 / 0.145)  # 9.5 µm ≈ 66 px


@pytest.mark.unit
def test_lattice_profile_has_tuned_search_radius_and_jump():
    settings = TRACKING_PROFILES["lattice"]["settings"]
    assert settings["track_search_radius_um"] == 9.5
    assert settings["track_max_jump_factor"] == 1.8


@pytest.mark.unit
def test_lattice_profile_does_not_weight_size_or_motion():
    """Both suppress division detection: a daughter is ~half its parent, so weighting
    the volume CHANGE penalises exactly the parent->daughter link. Measured one at a
    time against a ~100-division ground truth: size_weight 0.3 -> 56 divisions,
    motion_weight 0.15 -> 81, dist_weight 0.10 -> 82, all three -> 8."""
    settings = TRACKING_PROFILES["lattice"]["settings"]
    assert settings["track_size_weight"] == 0.0
    assert settings["track_motion_weight"] == 0.0
    assert settings["track_dist_weight_in_cost"] == 0.03


@pytest.mark.unit
def test_tracking_request_exposes_mitosis_precision_fields(tmp_path):
    # tmp_path is an absolute, platform-correct dir (a bare "/tmp/x" is relative on Windows)
    r = TrackingRequest(output_dir=tmp_path)
    # defaults match the previously-hardcoded orchestrator values
    assert r.mitosis_cost_threshold == 0.7
    assert r.daughter_max_distance_factor == 2.0
    assert r.daughter_volume_ratio_max == 3.0
    assert r.mitosis_volume_percentile == 25.0
    assert r.min_track_length_for_mitosis == 3
    # and they are settable (tunable)
    r2 = TrackingRequest(
        output_dir=tmp_path, mitosis_cost_threshold=0.5, daughter_max_distance_factor=1.5, daughter_volume_ratio_max=2.0
    )
    assert (r2.mitosis_cost_threshold, r2.daughter_max_distance_factor, r2.daughter_volume_ratio_max) == (0.5, 1.5, 2.0)
