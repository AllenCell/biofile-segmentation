"""The segmentation ROI grows through dim tissue at the edges of a specimen.

Regression for a CAAX spheroid (Oct 2026): Otsu over the bright membrane label set the box,
so it stopped at Z 130 of 153 and 40-85 px short of the tissue in X and Y while the planes
outside it were still half dim tissue. The Z-only extension stopped at its 10-slice cap and
never looked at X or Y, so the cells at the edges were cropped out before Cellpose ran.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.segmentation import roi_detection as rd

SHAPE = (40, 200, 200)
# The specimen: a dim cylinder through the whole stack, radius 70 about the frame's centre, so it
# spans Y and X 30-170 and leaves the frame's corners empty, as a spheroid does.
RADIUS = 70
BRIGHT_BOX = (5, 30, 60, 140, 60, 140)  # what a bright-structure threshold finds


def _specimen(seed: int = 0, background_busy: float = 0.0) -> np.ndarray:
    """Flat background with sparse speckle, dim textured tissue, bright blobs in the middle."""
    rng = np.random.default_rng(seed)
    vol = np.full(SHAPE, 100, np.uint16)
    vol[rng.random(SHAPE) < 0.01] = 200
    if background_busy:
        vol[rng.random(SHAPE) < background_busy] = 300
    yy, xx = np.ogrid[: SHAPE[1], : SHAPE[2]]
    tissue = np.broadcast_to((yy - 100) ** 2 + (xx - 100) ** 2 < RADIUS**2, SHAPE)
    vol[tissue & (rng.random(SHAPE) < 0.3)] = 300
    z0, z1, y0, y1, x0, x1 = BRIGHT_BOX
    core = np.zeros(SHAPE, bool)
    core[z0:z1, y0:y1, x0:x1] = True
    vol[core & (rng.random(SHAPE) < 0.05)] = 2000
    return vol


def _reaches_the_tissue_edge(box) -> bool:
    """Z covers the whole stack; Y and X end within the disk's thin last rows, never outside it."""
    z0, z1, y0, y1, x0, x1 = box
    return (z0, z1) == (0, 40) and all(30 <= lo <= 40 and 160 <= hi <= 170 for lo, hi in ((y0, y1), (x0, x1)))


@pytest.mark.unit
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_extend_bounds_for_dim_edges_grows_every_face_to_the_tissue_and_stops_there(seed):
    grown = rd._extend_bounds_for_dim_edges(_specimen(seed), *BRIGHT_BOX)
    assert _reaches_the_tissue_edge(grown), grown


@pytest.mark.unit
def test_extend_bounds_for_dim_edges_leaves_the_box_when_the_background_is_busy():
    """Background that clears the low threshold as often as tissue cannot be told from it."""
    vol = _specimen(background_busy=0.3)
    assert rd._extend_bounds_for_dim_edges(vol, *BRIGHT_BOX) == BRIGHT_BOX


@pytest.mark.unit
def test_extend_bounds_for_dim_edges_measures_the_background_over_the_box_planes_only():
    """Busy planes above and below the box are no evidence about the background beside it."""
    vol = _specimen()
    rng = np.random.default_rng(3)
    for zs in (slice(0, 5), slice(30, 40)):
        part = vol[zs]
        part[rng.random(part.shape) < 0.3] = 300
    z0, z1, *_ = rd._extend_bounds_for_dim_edges(vol, *BRIGHT_BOX)
    assert (z0, z1) == (0, 40)


@pytest.mark.unit
def test_extend_bounds_for_dim_edges_leaves_the_box_with_no_corner_to_measure():
    """A box spanning the whole of Y leaves no outside corner, so the background is unknown."""
    box = (5, 30, 0, 200, 60, 140)
    assert rd._extend_bounds_for_dim_edges(_specimen(), *box) == box


@pytest.mark.unit
def test_extend_bounds_for_dim_edges_never_shrinks_the_box():
    box = (2, 38, 20, 180, 20, 180)  # larger than the tissue in Y and X
    z0, z1, y0, y1, x0, x1 = rd._extend_bounds_for_dim_edges(_specimen(), *box)
    assert z0 <= 2 and z1 >= 38 and y0 <= 20 and y1 >= 180 and x0 <= 20 and x1 >= 180


@pytest.mark.unit
@pytest.mark.parametrize("return_mask", [False, True])
def test_detect_roi_smart_grows_the_detected_box(monkeypatch, return_mask):
    mask = np.ones(SHAPE, bool)
    monkeypatch.setattr(
        rd,
        "_detect_roi_smart_unextended",
        lambda *a, **k: (BRIGHT_BOX, mask) if k["return_mask"] else BRIGHT_BOX,
    )
    result = rd.detect_roi_smart(_specimen(), return_mask=return_mask)
    if return_mask:
        assert _reaches_the_tissue_edge(result[0]) and result[1] is mask
    else:
        assert _reaches_the_tissue_edge(result)


@pytest.mark.unit
def test_detect_roi_smart_does_not_grow_a_br_subtracted_box(monkeypatch):
    """After black-reference subtraction the background median is ~0, so the low threshold means nothing."""
    monkeypatch.setattr(rd, "_detect_roi_smart_unextended", lambda *a, **k: BRIGHT_BOX)
    assert rd.detect_roi_smart(_specimen(), br_subtracted=True) == BRIGHT_BOX


@pytest.mark.unit
def test_detect_roi_smart_passes_no_roi_through(monkeypatch):
    monkeypatch.setattr(rd, "_detect_roi_smart_unextended", lambda *a, **k: None)
    assert rd.detect_roi_smart(_specimen()) is None
