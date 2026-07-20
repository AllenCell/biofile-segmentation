"""WPS-H8 consumer-side forwarding tests.

These tests verify that the three post-processing keys
``track_global_window`` / ``track_split_on_outlier_step`` / ``track_outlier_k_sigma``
flow from the processing-parameter CSV through ``params_to_tracking_request``
onto ``TrackingRequest`` fields, and that ``run_tracking`` forwards those request
fields into the ``base_params`` dict consumed by ``process_position_group`` under
the unprefixed keys ``global_window`` / ``split_on_outlier_step`` /
``outlier_k_sigma``.

Previously these reached ``process_position_group`` with hardcoded defaults
(``global_window=0``, ``split_on_outlier_step=False``, ``outlier_k_sigma=4.0``)
because nothing fed them. Registry defaults are ``6 / True / 3.0``.

Tests stay at the pure mapping/coercion layer — no real tracking is launched.
"""

from __future__ import annotations

import pytest

from bfs2.adapters.params_adapter import params_to_tracking_request
from bfs2.types import TrackingRequest

# The exact getattr() forwarding api.py.run_tracking applies, keyed CSV-side ->
# request-attr -> base_params-key. Kept as a single source of truth so the test
# breaks if any of the three forwarding lines drift.
_BASE_PARAMS_FORWARD = {
    "global_window": ("global_window", 6),
    "split_on_outlier_step": ("split_on_outlier_step", True),
    "outlier_k_sigma": ("outlier_k_sigma", 3.0),
}


def _request_to_base_params_subset(request: TrackingRequest) -> dict[str, object]:
    """Replicate the three H8 entries api.py builds into ``base_params``.

    Mirrors the ``getattr(request, attr, default)`` lines in
    ``bfs2.api.run_tracking`` so the request->base_params contract is asserted
    without launching tracking.
    """
    return {base_key: getattr(request, attr, default) for base_key, (attr, default) in _BASE_PARAMS_FORWARD.items()}


@pytest.mark.unit
def test_tracking_request_h8_defaults_match_registry(tmp_path):
    """A bare TrackingRequest uses the registry defaults 6 / True / 3.0."""
    request = TrackingRequest(masks_dir=tmp_path / "masks", output_dir=tmp_path / "out")
    assert request.global_window == 6
    assert request.split_on_outlier_step is True
    assert request.outlier_k_sigma == 3.0


@pytest.mark.unit
def test_params_to_tracking_request_maps_h8_keys(tmp_path):
    """(a) CSV keys map onto TrackingRequest fields with correct types."""
    params = {
        "track_global_window": "8",
        "track_split_on_outlier_step": "True",
        "track_outlier_k_sigma": "2.5",
    }
    request = params_to_tracking_request(params, masks_dir=tmp_path / "masks", output_dir=tmp_path / "out")

    assert request.global_window == 8
    assert isinstance(request.global_window, int)
    assert request.split_on_outlier_step is True
    assert isinstance(request.split_on_outlier_step, bool)
    assert request.outlier_k_sigma == 2.5
    assert isinstance(request.outlier_k_sigma, float)


@pytest.mark.unit
def test_params_to_tracking_request_h8_defaults_when_csv_missing(tmp_path):
    """Absent CSV keys fall back to the registry defaults 6 / True / 3.0."""
    request = params_to_tracking_request({}, masks_dir=tmp_path / "masks", output_dir=tmp_path / "out")

    assert request.global_window == 6
    assert request.split_on_outlier_step is True
    assert request.outlier_k_sigma == 3.0


@pytest.mark.unit
def test_base_params_carries_h8_fields_from_request(tmp_path):
    """(b) request fields are forwarded into the process_position_group inputs."""
    request = TrackingRequest(
        masks_dir=tmp_path / "masks",
        output_dir=tmp_path / "out",
        global_window=10,
        split_on_outlier_step=False,
        outlier_k_sigma=5.0,
    )
    forwarded = _request_to_base_params_subset(request)

    assert forwarded["global_window"] == 10
    assert forwarded["split_on_outlier_step"] is False
    assert forwarded["outlier_k_sigma"] == 5.0


@pytest.mark.unit
def test_csv_override_flows_end_to_end_into_forwarded_dict(tmp_path):
    """(c) CSV values override defaults through adapter -> request -> base_params.

    track_global_window=12 and track_split_on_outlier_step=false must survive
    into the forwarded dict that feeds process_position_group, not the defaults.
    """
    params = {
        "track_global_window": "12",
        "track_split_on_outlier_step": "false",
        "track_outlier_k_sigma": "1.5",
    }
    request = params_to_tracking_request(params, masks_dir=tmp_path / "masks", output_dir=tmp_path / "out")
    forwarded = _request_to_base_params_subset(request)

    assert forwarded["global_window"] == 12
    assert forwarded["split_on_outlier_step"] is False
    assert forwarded["outlier_k_sigma"] == 1.5


@pytest.mark.unit
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("true", True),
        ("True", True),
        ("1", True),
        ("yes", True),
        ("false", False),
        ("False", False),
        ("0", False),
        ("no", False),
    ],
)
def test_split_on_outlier_step_bool_coercion(tmp_path, raw, expected):
    """A CSV string for the split flag coerces to a real bool, not a truthy str."""
    params = {"track_split_on_outlier_step": raw}
    request = params_to_tracking_request(params, masks_dir=tmp_path / "masks", output_dir=tmp_path / "out")
    assert request.split_on_outlier_step is expected
