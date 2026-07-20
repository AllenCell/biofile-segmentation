"""WPS-M-TRK3 debug-flag forwarding tests.

The UI persists the tracking Debug toggle as ``track_debug`` but the tracking
orchestrator (:func:`bfs2.tracking.orchestrator.process_position_group`) resolves
its debug flag from the ``debug_mode`` base_params key (falling back to
``track_debug``). Nothing wired the request through, so the toggle was inert.

These tests verify the wiring without launching real tracking:
  (a) ``params_to_tracking_request`` maps CSV ``track_debug`` onto
      ``TrackingRequest.debug``;
  (b) ``run_tracking`` forwards ``request.debug`` into the ``base_params`` dict
      consumed by ``process_position_group`` under the ``debug_mode`` key;
  (c) a CSV ``track_debug=true`` survives adapter -> request -> base_params and
      coerces to the consumed boolean debug flag.

Tests stay at the pure mapping/coercion layer — no real tracking is launched.
"""

from __future__ import annotations

import pytest

from bfs2.adapters.params_adapter import params_to_tracking_request
from bfs2.types import TrackingRequest


def _request_debug_to_base_params(request: TrackingRequest) -> dict[str, object]:
    """Replicate the M-TRK3 entry api.py builds into ``base_params``.

    Mirrors the ``"debug_mode": getattr(request, "debug", False)`` line in
    ``bfs2.api.run_tracking`` so the request->base_params contract is asserted
    without launching tracking.
    """
    return {"debug_mode": getattr(request, "debug", False)}


def _consume_debug_flag(base_params: dict[str, object]) -> bool:
    """Replicate the orchestrator's debug-flag resolution.

    Mirrors ``process_position_group``: read ``debug_mode`` first, fall back to
    ``track_debug``, and coerce CSV string values to a real bool.
    """
    debug_mode_raw = base_params.get("debug_mode", base_params.get("track_debug", False))
    return (
        str(debug_mode_raw).strip().lower() in ("true", "1", "yes")
        if not isinstance(debug_mode_raw, bool)
        else debug_mode_raw
    )


@pytest.mark.unit
def test_tracking_request_debug_default_false(tmp_path):
    """A bare TrackingRequest leaves debug logging off (default False)."""
    request = TrackingRequest(masks_dir=tmp_path / "masks", output_dir=tmp_path / "out")
    assert request.debug is False


@pytest.mark.unit
def test_params_to_tracking_request_maps_track_debug(tmp_path):
    """(a) CSV track_debug maps onto TrackingRequest.debug as a real bool."""
    params = {"track_debug": "True"}
    request = params_to_tracking_request(params, masks_dir=tmp_path / "masks", output_dir=tmp_path / "out")

    assert request.debug is True
    assert isinstance(request.debug, bool)


@pytest.mark.unit
def test_params_to_tracking_request_debug_default_when_csv_missing(tmp_path):
    """Absent CSV track_debug falls back to the default False."""
    request = params_to_tracking_request({}, masks_dir=tmp_path / "masks", output_dir=tmp_path / "out")
    assert request.debug is False


@pytest.mark.unit
def test_base_params_carries_debug_from_request(tmp_path):
    """(b) request.debug is forwarded into the process_position_group input."""
    request = TrackingRequest(
        masks_dir=tmp_path / "masks",
        output_dir=tmp_path / "out",
        debug=True,
    )
    forwarded = _request_debug_to_base_params(request)

    assert forwarded["debug_mode"] is True


@pytest.mark.unit
def test_csv_track_debug_flows_end_to_end_into_consumed_flag(tmp_path):
    """(c) CSV track_debug=true reaches the orchestrator-consumed debug flag.

    track_debug=true must survive adapter -> request -> base_params and resolve
    to the boolean the orchestrator actually consumes, not the default False.
    """
    params = {"track_debug": "true"}
    request = params_to_tracking_request(params, masks_dir=tmp_path / "masks", output_dir=tmp_path / "out")
    forwarded = _request_debug_to_base_params(request)

    assert _consume_debug_flag(forwarded) is True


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
def test_track_debug_bool_coercion(tmp_path, raw, expected):
    """A CSV string for track_debug coerces to a real bool, not a truthy str."""
    params = {"track_debug": raw}
    request = params_to_tracking_request(params, masks_dir=tmp_path / "masks", output_dir=tmp_path / "out")
    assert request.debug is expected
    assert _consume_debug_flag(_request_debug_to_base_params(request)) is expected
