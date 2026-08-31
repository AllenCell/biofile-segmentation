"""Tests for per-compartment TRT engine channel derivation.

Kept out of test_trt_backbone_shapes.py deliberately: that module is gated on
``pytest.importorskip("torch")`` (trt_compile imports torch at module load),
which skips it entirely in CI. ``_trt_in_channels`` lives in the orchestrator,
which imports fine in the torch-less CI environment.
"""

from __future__ import annotations

import pytest

from bfs2.segmentation.orchestrator import _trt_in_channels


@pytest.mark.unit
def test_trt_in_channels_cyto_dino_is_two():
    """BFS cyto always evals the 2-channel (nuclei, cyto) composite on dino."""
    assert _trt_in_channels("cyto", "dino_vitl") == 2


@pytest.mark.unit
def test_trt_in_channels_derived_for_nuclei_and_cpsam():
    """Nuclei (any backbone) and cpsam cyto defer to the backbone default."""
    assert _trt_in_channels("nuclei", "dino_vitl") is None
    assert _trt_in_channels("nuclei", "sam_vitl") is None
    assert _trt_in_channels("cyto", "sam_vitl") is None
    assert _trt_in_channels("cyto", None) is None
