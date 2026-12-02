"""``seg_nuclei_stitch_threshold`` / ``seg_cell_stitch_threshold`` must reach Cellpose's 2D+stitching eval.

The orchestrator used to hardcode ``stitch_threshold=0.5`` at every ``eval_2d_stitched`` call, so the
registered CSV rows (and the Segment page widgets bound to them) changed nothing: a 16-plane spheroid
stack segmented with ``seg_nuclei_stitch_threshold=0.25`` logged ``stitch_threshold=0.5`` and produced
the same masks as the default.
"""

from __future__ import annotations

import pytest

from tests.test_segmentation.test_tile_grid import _run

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("threshold", ["0.25", "0.0"])
def test_nuclei_stitch_threshold_param_reaches_eval_2d_stitched(monkeypatch, tmp_path, threshold):
    """The CSV value, not a hardcoded 0.5, is the ``stitch_threshold`` Cellpose receives."""
    params = {"seg_nuclei_method": "2d_stitched", "seg_nuclei_stitch_threshold": threshold, "seg_roi_enable": "False"}
    calls, _, _ = _run(monkeypatch, tmp_path, params)
    assert len(calls) == 1
    assert calls[0]["stitch_threshold"] == pytest.approx(float(threshold))


def test_nuclei_stitch_threshold_defaults_to_cellpose_half(monkeypatch, tmp_path):
    """A CSV without the row keeps Cellpose's default of 0.5."""
    calls, _, _ = _run(monkeypatch, tmp_path, {"seg_nuclei_method": "2d_stitched", "seg_roi_enable": "False"})
    assert calls[0]["stitch_threshold"] == pytest.approx(0.5)


def test_nuclei_stitch_threshold_blank_cell_keeps_default(monkeypatch, tmp_path):
    """A registered row with an empty cell must not raise ``float("")``; it keeps Cellpose's 0.5."""
    params = {"seg_nuclei_method": "2d_stitched", "seg_nuclei_stitch_threshold": "", "seg_roi_enable": "False"}
    calls, _, _ = _run(monkeypatch, tmp_path, params)
    assert calls[0]["stitch_threshold"] == pytest.approx(0.5)


def test_nuclei_stitch_threshold_garbage_cell_raises(monkeypatch, tmp_path):
    """A non-blank cell that is not a number fails the run instead of silently running at 0.5."""
    params = {"seg_nuclei_method": "2d_stitched", "seg_nuclei_stitch_threshold": "0,25", "seg_roi_enable": "False"}
    with pytest.raises(ValueError, match="seg_nuclei_stitch_threshold='0,25' is not a number"):
        _run(monkeypatch, tmp_path, params)
