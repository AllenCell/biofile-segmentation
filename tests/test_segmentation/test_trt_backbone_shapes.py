"""Tests for per-backbone TRT engine shape derivation (cpdino vs cpsam)."""

from __future__ import annotations

import pytest

pytest.importorskip("torch", reason="trt_compile imports torch at module load")

from bfs2.segmentation.trt_compile import _trt_shapes_for_backbone  # noqa: E402


@pytest.mark.unit
def test_trt_shapes_for_backbone_cpsam():
    """cpsam (sam_vitl) tiles are 3-channel 256x256 — cellpose hard-rejects other sizes."""
    assert _trt_shapes_for_backbone("sam_vitl") == (256, 3)


@pytest.mark.unit
def test_trt_shapes_for_backbone_dino():
    """dino backbones tile at 384 and receive grayscale (1-channel) input.

    An engine built with cpsam's 256/3 dims fails cpdino inference at runtime:
    TRT rejects [N,1,384,384] against an engine expecting [-1,3,256,256].
    """
    assert _trt_shapes_for_backbone("dino_vitl") == (384, 1)


@pytest.mark.unit
def test_trt_shapes_for_backbone_none_defaults_to_cpsam():
    """A model without a backbone attribute keeps the proven cpsam dims."""
    assert _trt_shapes_for_backbone(None) == (256, 3)
