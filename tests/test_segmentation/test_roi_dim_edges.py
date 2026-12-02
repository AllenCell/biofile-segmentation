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


@pytest.mark.unit
@pytest.mark.parametrize("return_mask", [False, True])
def test_detect_roi_smart_keeps_the_detected_box_when_the_growth_is_off(monkeypatch, return_mask):
    """seg_roi_extend_dim_edges=False gives the box detection gave before the growth, which earlier runs
    (the BFS paper's Figures 2-4) need to reproduce their masks."""
    mask = np.ones(SHAPE, bool)
    monkeypatch.setattr(
        rd,
        "_detect_roi_smart_unextended",
        lambda *a, **k: (BRIGHT_BOX, mask) if k["return_mask"] else BRIGHT_BOX,
    )
    result = rd.detect_roi_smart(_specimen(), return_mask=return_mask, extend_dim_edges=False)
    if return_mask:
        assert result[0] == BRIGHT_BOX and result[1] is mask
    else:
        assert result == BRIGHT_BOX


@pytest.mark.unit
@pytest.mark.parametrize("extend", [True, False])
def test_the_out_of_core_roi_follows_the_same_setting(monkeypatch, extend):
    from bfs2.segmentation import ooc_roi

    monkeypatch.setattr(ooc_roi, "_detect_roi_unextended", lambda *a, **k: (BRIGHT_BOX, None))
    roi, _ = ooc_roi.detect_roi(
        _specimen(),
        padding=(1, 1, 1),
        method="robust",
        roi_percentile_value=95.0,
        roi_top_z_include_margin=2,
        extend_dim_edges=extend,
    )
    assert _reaches_the_tissue_edge(roi) if extend else roi == BRIGHT_BOX


@pytest.mark.unit
@pytest.mark.parametrize(("value", "expected"), [(None, True), ("True", True), ("False", False), ("false", False)])
def test_the_out_of_core_config_reads_the_setting(value, expected):
    from bfs2.segmentation import ooc
    from bfs2.segmentation import orchestrator as orch

    comp = ooc.Compartment(
        method="3d_flows", flow_threshold=0.0, cellprob_threshold=0.0, flow3D_smooth=2.0, min_size=15,
        normalize=True, niter=0,
        stretch=ooc.Stretch(enable=True, method="percentile", norm3d=True, percentile=(1.0, 90.0)),
    )  # fmt: skip
    settings = {
        "downsample": 2,
        "anisotropy": 1.0,
        "batch_size": 8,
        "roi_enable": True,
        "roi_method": "robust",
        "roi_percentile": 95.0,
        "roi_padding": (1, 1, 1),
        "roi_top_z_include_margin": 2,
        "gpu_roi_detection": True,
        "multi_roi_enable": False,
        "relabel_mode": "cell_by_nuclei",
        "boundary_mode": "none",
        "keep_unmatched": False,
        "ensure_sequential": True,
        "filter_cyto_by_nuclei": False,
        "enable_filtering": False,
        "enable_merged": False,
        "fix_fragments_before": False,
        "fix_fragments_after": False,
        "save_preprocess_crops": False,
        "save_preprocess_seg_crops": False,
    }
    params = {} if value is None else {"seg_roi_extend_dim_edges": value}
    cfg = orch._ooc_config(
        params, nuclei=comp, run_nuclei=True, cell=None, merge_fragments=False, model_cache=None, gpu_device=None,
        **settings,
    )  # fmt: skip
    assert cfg.roi_extend_dim_edges is expected


def _keyword(path, func: str, keyword: str):
    import ast
    from pathlib import Path

    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None)) == func
    ]  # fmt: skip
    return [next((k.value for k in c.keywords if k.arg == keyword), None) for c in calls]


@pytest.mark.unit
def test_both_segmentation_paths_pass_the_setting_to_the_roi_detector():
    """In RAM the orchestrator reads seg_roi_extend_dim_edges; out of core the config carries it."""
    import ast

    from bfs2.segmentation import ooc
    from bfs2.segmentation import orchestrator as orch

    in_ram = _keyword(orch.__file__, "detect_roi_smart", "extend_dim_edges")
    assert in_ram and all(isinstance(v, ast.Name) and v.id == "roi_extend_dim_edges" for v in in_ram)
    out_of_core = _keyword(ooc.__file__, "detect_roi", "extend_dim_edges")
    assert out_of_core and all(isinstance(v, ast.Attribute) and v.attr == "roi_extend_dim_edges" for v in out_of_core)
    assert 'get_param(params, "seg_roi_extend_dim_edges", True)' in open(orch.__file__, encoding="utf-8").read()
