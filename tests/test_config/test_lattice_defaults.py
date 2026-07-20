"""The tuned lattice tracking defaults (r80 sweep) + mitosis-precision wiring."""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.config import get_config_lattice_isotropic_h2b
from bfs2.tracking.auto_tuner import TRACKING_PROFILES
from bfs2.types.requests import TrackingRequest


@pytest.mark.unit
def test_lattice_config_uses_tuned_tracking_params():
    c = get_config_lattice_isotropic_h2b()
    assert c.tracking.max_jump_factor == 2.0
    assert c.tracking.z_scale == 1.0  # isotropic
    assert c.tracking.search_radius == round(80.0 / 0.145)  # 80 µm ≈ 552 px


@pytest.mark.unit
def test_lattice_profile_has_tuned_search_radius_and_jump():
    settings = TRACKING_PROFILES["lattice"]["settings"]
    assert settings["track_search_radius_um"] == 80.0
    assert settings["track_max_jump_factor"] == 2.0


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
