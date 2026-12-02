"""A blank ``seg_roi_viz_every_n`` cell means the registered default, on both segmentation paths."""

from __future__ import annotations

import pytest

import bfs2.segmentation.orchestrator as orch
from bfs2.config._default_params import DEFAULT_PARAMS
from tests.test_segmentation.test_host_streaming import _drive_run_segmentation

_REGISTERED_EVERY_N = int(next(p["Value"] for p in DEFAULT_PARAMS if p["Parameter"] == "seg_roi_viz_every_n"))


@pytest.mark.unit
def test_run_segmentation_blank_roi_viz_every_n_keeps_the_roi_crop(monkeypatch, tmp_path):
    """int("") used to raise after the ROI was set, so the ROI step's except skipped the crop while
    the later paste-back still used the ROI: a numpy broadcast error instead of masks."""
    rendered: list[tuple] = []
    monkeypatch.setattr(orch, "visualize_roi", lambda **kw: rendered.append(kw["roi"]))
    shape = (21, 64, 63)
    nuclei, _ = _drive_run_segmentation(
        monkeypatch, tmp_path, {"seg_downsample": "2", "seg_roi_enable": "True", "seg_roi_viz_every_n": ""}, shape
    )
    assert nuclei.shape == shape and nuclei.any()
    assert len(rendered) == 1, "a blank cadence is the registered default, which renders the ROI picture"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({}, _REGISTERED_EVERY_N),
        ({"seg_roi_viz_every_n": ""}, _REGISTERED_EVERY_N),
        ({"seg_roi_viz_every_n": "0"}, 0),
        ({"seg_roi_viz_every_n": "3"}, 3),
        ({"seg_roi_viz_every_n": "x"}, _REGISTERED_EVERY_N),
    ],
)
def test_roi_viz_every_n_blank_or_invalid_cell_means_registered_default(params, expected):
    """Both segmentation paths (in-RAM and seg_memfix ooc) read the cadence through this one parser."""
    assert orch._roi_viz_every_n(params) == expected
