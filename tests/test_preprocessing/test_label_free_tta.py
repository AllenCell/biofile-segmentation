"""Label-free test-time augmentation (label_free_tta; CSV parameter lf_tta)."""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.preprocessing.label_free_tta import D4_XY, LF_TTA_MODES, predict_d4_xy, resolve_lf_tta

try:
    import torch
except ImportError:  # the CI test env has no torch: only the CSV/registry tests run there
    torch = None
needs_torch = pytest.mark.skipif(torch is None, reason="torch is not installed")


@pytest.mark.unit
def test_lf_tta_is_registered_with_default_none():
    (row,) = [r for r in DEFAULT_PARAMS if r["Parameter"] == "lf_tta"]
    assert row["Value"] == "none" and row["Stage"] == "preprocessing"
    assert LF_TTA_MODES == ("none", "d4_xy")


@pytest.mark.unit
@pytest.mark.parametrize(("value", "expected"), [(None, "none"), ("", "none"), (" none ", "none"), (" d4_xy", "d4_xy")])
def test_resolve_lf_tta_reads_the_csv_value(value, expected):
    assert resolve_lf_tta({"lf_tta": value}) == expected
    assert resolve_lf_tta({}) == "none"


@pytest.mark.unit
@pytest.mark.parametrize("value", ["d4", "d8", "true", "flip", "D4_XY"])  # the app's control shows exact values only
def test_resolve_lf_tta_refuses_an_unknown_mode(value):
    with pytest.raises(ValueError, match="lf_tta"):
        resolve_lf_tta({"lf_tta": value})


@pytest.mark.unit
def test_d4_xy_lists_the_identity_first_and_eight_distinct_transforms():
    assert D4_XY[0] == (False, 0) and len(set(D4_XY)) == 8


def _g(x, flip, k):
    return torch.rot90(x.flip(-1) if flip else x, k, dims=(-2, -1))


def _random(shape, seed=0):
    return torch.from_numpy(np.random.default_rng(seed).normal(size=shape).astype(np.float32))


@pytest.mark.unit
@needs_torch
def test_the_eight_transforms_are_distinct_and_inverted_correctly():
    x = _random((1, 1, 2, 6, 6))
    seen = [_g(x, f, k) for f, k in D4_XY]
    for i, a in enumerate(seen):
        assert all(not torch.equal(a, b) for b in seen[i + 1 :])
    for (f, k), gx in zip(D4_XY, seen, strict=True):
        back = torch.rot90(gx, -k, dims=(-2, -1))
        assert torch.equal(back.flip(-1) if f else back, x)


@pytest.mark.unit
@needs_torch
@pytest.mark.parametrize("shape", [(1, 1, 3, 8, 8), (1, 1, 3, 5, 7), (2, 1, 1, 4, 9)])
def test_tta_with_an_identity_predictor_returns_its_input(shape):
    """Every transform is undone: an identity predictor gives the input back (to float32 rounding of the 8-term
    mean), also for non-square Y/X, and the input is not modified in place."""
    x = _random(shape)
    keep = x.clone()
    out = predict_d4_xy(lambda t: t, x)
    torch.testing.assert_close(out, x, rtol=1e-6, atol=1e-7)
    assert torch.equal(x, keep)


@pytest.mark.unit
@needs_torch
def test_tta_on_a_symmetric_input_with_an_equivariant_predictor_equals_one_prediction():
    """A D4-symmetric (Y, X) input and a predictor that commutes with every transform: all 8 terms are equal."""
    v = _random((1, 1, 2, 6, 6), seed=3)
    sym = sum(_g(v, f, k) for f, k in D4_XY)
    for f, k in D4_XY:
        torch.testing.assert_close(_g(sym, f, k), sym)

    def equivariant(t):  # pointwise, so it commutes with any permutation of voxels
        return torch.tanh(t) * 2.0 + 0.5

    torch.testing.assert_close(predict_d4_xy(equivariant, sym), equivariant(sym))


@pytest.mark.unit
@needs_torch
def test_tta_output_is_equivariant_for_any_predictor():
    """Averaging over the group makes even a position-dependent predictor equivariant: TTA(g x) = g TTA(x)."""
    w = _random((1, 1, 2, 6, 6), seed=5)

    def positional(t):
        return t * w + w**2

    x = _random((1, 1, 2, 6, 6), seed=7)
    tx = predict_d4_xy(positional, x)
    for f, k in D4_XY:
        torch.testing.assert_close(predict_d4_xy(positional, _g(x, f, k)), _g(tx, f, k))
    assert not torch.allclose(tx, positional(x))  # the average differs from one prediction here


@pytest.mark.unit
@needs_torch
def test_tta_averages_in_float32():
    x = _random((1, 1, 1, 4, 4)).half()
    assert predict_d4_xy(lambda t: t, x).dtype == torch.float32


@pytest.mark.unit
@needs_torch
def test_parse_lf_tuning_params_reads_lf_tta():
    from bfs2.preprocessing.label_free_prediction import parse_lf_tuning_params

    assert parse_lf_tuning_params({}).tta == "none"
    assert parse_lf_tuning_params({"lf_tta": "d4_xy"}).tta == "d4_xy"
    with pytest.raises(ValueError, match="lf_tta"):
        parse_lf_tuning_params({"lf_tta": "d8"})


def _bare_predictor(tta, seen):
    """A LabelFreePredictor without a model: its sliding-window call is replaced by a recorder (x -> 2x + 1)."""
    from bfs2.preprocessing.label_free_prediction import LabelFreePredictor

    p = LabelFreePredictor.__new__(LabelFreePredictor)
    p.tta, p.in_channels, p.temporal_context, p.z_resample_factor = tta, 1, 0, None
    p._trt_build_pending, p.backend, p.trt_engine, p.device = False, "pytorch", None, torch.device("cpu")
    p.inference_args = {}

    def fake(t):
        seen.append(tuple(t.shape))
        return 2.0 * t + 1.0

    p._predict_pytorch_tensor = fake
    return p


@pytest.mark.unit
@needs_torch
def test_predict_runs_eight_transformed_predictions_only_with_d4_xy():
    vol = np.random.default_rng(1).normal(1000, 50, size=(3, 5, 7)).astype(np.float32)
    z = (vol - vol.mean()) / vol.std()
    for tta, n_calls in (("none", 1), ("d4_xy", 8)):
        seen: list[tuple] = []
        out = _bare_predictor(tta, seen).predict(vol, return_float=True)
        assert len(seen) == n_calls
        np.testing.assert_allclose(out, 2.0 * z + 1.0, rtol=1e-5, atol=1e-5)
    assert sorted(set(seen)) == [(1, 1, 3, 5, 7), (1, 1, 3, 7, 5)]  # odd rotations swap Y and X


@pytest.mark.unit
@needs_torch
def test_d4_xy_refuses_a_patch_that_is_not_square_in_the_plane():
    """An odd rotation swaps Y and X; a TensorRT engine takes one patch shape, so a rectangular patch cannot serve."""
    vol = np.random.default_rng(1).normal(1000, 50, size=(3, 5, 7)).astype(np.float32)
    seen: list[tuple] = []
    p = _bare_predictor("d4_xy", seen)
    p.inference_args = {"roi_size": [32, 128, 256]}
    with pytest.raises(ValueError, match="square in Y and X"):
        p.predict(vol, return_float=True)
    assert seen == []
    p.inference_args = {"roi_size": [32, 256, 256]}
    p.predict(vol, return_float=True)
    assert len(seen) == 8
    rectangular = _bare_predictor("none", seen)  # without TTA a rectangular patch is as before
    rectangular.inference_args = {"roi_size": [32, 128, 256]}
    rectangular.predict(vol, return_float=True)
    assert len(seen) == 9


@pytest.mark.unit
@needs_torch
def test_an_engine_that_fails_is_tried_once_per_volume_not_once_per_transform(monkeypatch):
    import bfs2.preprocessing.label_free_prediction as lfp

    vol = np.random.default_rng(1).normal(1000, 50, size=(3, 6, 6)).astype(np.float32)
    seen: list[tuple] = []
    p = _bare_predictor("d4_xy", seen)
    p.backend, p.trt_engine = "tensorrt", object()
    engine_calls = []

    def failing_window(**_kw):
        engine_calls.append(1)
        raise RuntimeError("profile mismatch")

    monkeypatch.setattr(lfp, "_sliding_window_inference", failing_window)
    p.predict(vol, return_float=True)
    assert len(engine_calls) == 1 and len(seen) == 8
