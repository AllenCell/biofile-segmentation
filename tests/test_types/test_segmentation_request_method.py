"""SegmentationRequest: ``use_3d`` is a working alias for ``nuclei_method``.

``__post_init__`` used to overwrite ``use_3d`` from ``nuclei_method`` unconditionally,
so ``SegmentationRequest(use_3d=True)`` silently ran 2-D stitched segmentation.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from bfs2.types import SegmentationRequest

pytestmark = pytest.mark.unit


def _request(tmp_path: Path, **kwargs) -> SegmentationRequest:
    return SegmentationRequest(input_path=Path("test.nd2"), channel="0", output_dir=tmp_path, **kwargs)


def test_segmentation_request_use_3d_true_selects_3d_flows(tmp_path):
    """Test that use_3d=True runs 3-D flows instead of being discarded."""
    req = _request(tmp_path, use_3d=True)

    assert req.nuclei_method == "3d_flows"
    assert req.use_3d is True
    assert req.seg_method == "3d_flows"


def test_segmentation_request_use_3d_true_overrides_the_2d_default_spelled_out(tmp_path):
    """Test that use_3d=True wins over nuclei_method="2d_stitched" (indistinguishable from the default)."""
    req = _request(tmp_path, use_3d=True, nuclei_method="2d_stitched")

    assert req.nuclei_method == "3d_flows"
    assert req.use_3d is True
    assert req.seg_method == "3d_flows"


def test_segmentation_request_use_3d_false_with_3d_flows_raises(tmp_path):
    """Test that an explicit conflicting pair raises, naming both fields."""
    with pytest.raises(ValueError, match=r"use_3d=False.*nuclei_method='3d_flows'"):
        _request(tmp_path, use_3d=False, nuclei_method="3d_flows")


def test_segmentation_request_nuclei_method_3d_flows_derives_use_3d(tmp_path):
    """Guard (passes pre-fix too): nuclei_method alone still derives use_3d."""
    req = _request(tmp_path, nuclei_method="3d_flows")

    assert req.use_3d is True
    assert req.seg_method == "3d_flows"


def test_segmentation_request_no_method_fields_defaults_to_2d_stitched(tmp_path):
    """Guard (passes pre-fix too): the dataclass default stays 2d_stitched."""
    req = _request(tmp_path)

    assert req.nuclei_method == "2d_stitched"
    assert req.use_3d is False
    assert req.seg_method == "2d_stitched"


def test_segmentation_request_agreeing_false_pair_stays_2d(tmp_path):
    """Guard (passes pre-fix too): use_3d=False with 2d_stitched is a consistent pair."""
    req = _request(tmp_path, use_3d=False, nuclei_method="2d_stitched")

    assert req.nuclei_method == "2d_stitched"
    assert req.use_3d is False
    assert req.seg_method == "2d_stitched"


def test_segmentation_request_replace_3d_to_2d_stitched_runs_2d(tmp_path):
    """Test that replace(nuclei_method="2d_stitched") on a 3-D request is not turned back into 3d_flows."""
    for original in (_request(tmp_path, nuclei_method="3d_flows"), _request(tmp_path, use_3d=True)):
        req = dataclasses.replace(original, nuclei_method="2d_stitched")

        assert req.nuclei_method == "2d_stitched"
        assert req.use_3d is False
        assert req.seg_method == "2d_stitched"


def test_segmentation_request_replace_2d_to_3d_flows_does_not_raise(tmp_path):
    """Test that replace(nuclei_method="3d_flows") on a 2-D request selects 3-D instead of raising."""
    for original in (_request(tmp_path), _request(tmp_path, use_3d=False)):
        req = dataclasses.replace(original, nuclei_method="3d_flows")

        assert req.nuclei_method == "3d_flows"
        assert req.use_3d is True
        assert req.seg_method == "3d_flows"


def test_segmentation_request_replace_with_use_3d_still_applies_the_alias(tmp_path):
    """Guard (passes pre-fix too): replace() passing use_3d keeps the rules: True upgrades, False conflicts."""
    req = dataclasses.replace(_request(tmp_path), use_3d=True)
    assert req.nuclei_method == "3d_flows"
    assert req.use_3d is True

    with pytest.raises(ValueError, match=r"use_3d=False.*nuclei_method='3d_flows'"):
        dataclasses.replace(_request(tmp_path, nuclei_method="3d_flows"), use_3d=False)


def test_segmentation_request_replace_unrelated_field_keeps_method(tmp_path):
    """Guard (passes pre-fix too): replacing another field leaves the resolved method alone."""
    req = dataclasses.replace(_request(tmp_path, use_3d=True), batch_size=4)

    assert req.nuclei_method == "3d_flows"
    assert req.use_3d is True
    assert req.batch_size == 4
