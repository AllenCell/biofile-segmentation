"""scaled_foreground_flows builds dynamics.compute_masks's flow field bit for bit (numpy only)."""

import numpy as np
import pytest

from bfs2.segmentation.cellpose_eval import lean_eval_supported, scaled_foreground_flows


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


@pytest.mark.unit
@pytest.mark.parametrize("in_place", [False, True])
def test_scaled_foreground_flows_matches_cellpose_expression_bitwise(in_place):
    """dynamics.compute_masks builds ``dP * (cellprob > t) / 5.``; the in-place version must equal it."""
    rng = np.random.default_rng(0)
    yf = (rng.standard_normal((6, 9, 11, 4)) * 4).astype(np.float32)  # run_3D's (Z, Y, X, 4) layout
    # NaN, infinities and -0.0 on both foreground and background voxels
    yf[0, 0, :8, 0] = [np.nan, np.inf, -np.inf, -0.0] * 2
    yf[0, 0, :8, 3] = [5.0, -5.0, 5.0, -5.0, -5.0, 5.0, -5.0, 5.0]
    dP = yf[..., :-1].transpose((3, 0, 1, 2))
    cellprob = yf[..., -1]
    threshold = -0.5
    with np.errstate(invalid="ignore"):
        want = dP * (cellprob > threshold) / 5.0
        source = np.array(dP) if in_place else dP
        got = scaled_foreground_flows(source, cellprob > threshold, in_place=in_place)
    assert _same(got, want)
    assert np.shares_memory(got, source) is in_place


@pytest.mark.unit
def test_lean_eval_supported_is_false_for_a_stub_model():
    """Without Cellpose, or for anything that is not a CellposeModel, model.eval keeps running."""
    assert lean_eval_supported(object()) is False
