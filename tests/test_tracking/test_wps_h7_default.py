"""WPS-H7 / WPS-M-SEG1 forwarding-layer default tests.

WPS-H7 (track quality post-filters) is WIRED as opt-in: the hard track-length
gate is no-op at ``min_track_length <= 1``, so the registry/adapter/request
defaults were flipped ``3 -> 1`` to keep default scientific output unchanged.
These tests pin the new default at the forwarding layer (TrackingRequest field
+ params_adapter fallback) so a regression that re-introduces the ``3`` default
(which would silently drop every <3-frame track) fails CI.

WPS-M-SEG1 removed the dead ``seg_roi_timeout`` round-trip. The
``SegmentationRequest.roi_timeout`` field was never read by any consumer, so it
was dropped; this test asserts the field is gone.

Tests stay at the pure type/mapping layer — no real tracking or segmentation
is launched.
"""

from __future__ import annotations

import dataclasses

import pytest

from bfs2.adapters.params_adapter import params_to_tracking_request
from bfs2.types import SegmentationRequest, TrackingRequest


@pytest.mark.unit
def test_tracking_request_min_track_length_default_is_one(tmp_path):
    """A bare TrackingRequest defaults min_track_length to 1 (H7 gate no-op)."""
    request = TrackingRequest(masks_dir=tmp_path / "masks", output_dir=tmp_path / "out")
    assert request.min_track_length == 1


@pytest.mark.unit
def test_params_to_tracking_request_min_track_length_default_when_csv_missing(tmp_path):
    """Absent CSV track_min_length resolves to the no-op default of 1."""
    request = params_to_tracking_request({}, masks_dir=tmp_path / "masks", output_dir=tmp_path / "out")
    assert request.min_track_length == 1


@pytest.mark.unit
def test_params_to_tracking_request_min_track_length_honors_csv(tmp_path):
    """An explicit CSV track_min_length overrides the default (opt-in filter)."""
    request = params_to_tracking_request(
        {"track_min_length": "5"}, masks_dir=tmp_path / "masks", output_dir=tmp_path / "out"
    )
    assert request.min_track_length == 5


@pytest.mark.unit
def test_segmentation_request_has_no_roi_timeout_field():
    """WPS-M-SEG1: the dead roi_timeout field is removed from SegmentationRequest."""
    field_names = {f.name for f in dataclasses.fields(SegmentationRequest)}
    assert "roi_timeout" not in field_names
