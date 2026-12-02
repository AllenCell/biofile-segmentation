"""run_cellpose_eval must give CellposeModel.eval's masks bit for bit, without building the flow picture.

The model is a real ``CellposeModel`` whose network is a small deterministic stand-in (flows up the
smoothed image, cellprob from brightness), so Cellpose's own convert/normalize, ``run_3D`` tiling
over three orientations, anisotropy resize, flow smoothing, flow following, mask building and
hole filling all run, on CPU, in both paths.
"""

import importlib.metadata
from unittest.mock import MagicMock

import numpy as np
import pytest


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


torch = pytest.importorskip("torch")
cellpose_models = pytest.importorskip("cellpose.models")

from bfs2.segmentation import cellpose_eval  # noqa: E402
from bfs2.segmentation.cellpose_eval import (  # noqa: E402
    VALIDATED_CELLPOSE_SOURCE_SHA256,
    VALIDATED_CELLPOSE_VERSION,
    cellpose_source_fingerprint,
    lean_eval_supported,
    run_cellpose_eval,
)
from bfs2.segmentation.cellpose_wrapper import eval_2d_stitched, eval_3d_flows  # noqa: E402

pytestmark = pytest.mark.unit


class _GradientNet(torch.nn.Module):
    """Stand-in for Cellpose's network: flows point up the blurred image, cellprob follows brightness."""

    def __init__(self):
        super().__init__()
        self.device = torch.device("cpu")
        self.dtype = torch.float32

    def forward(self, X):
        img = X.mean(dim=1, keepdim=True)
        blur = torch.nn.functional.avg_pool2d(img, 5, stride=1, padding=2)
        gy, gx = torch.gradient(blur, dim=(2, 3))
        return torch.cat([gy * 40.0, gx * 40.0, 16.0 * (blur - 0.3)], dim=1), torch.zeros(X.shape[0], 256)


def _model():
    model = cellpose_models.CellposeModel.__new__(cellpose_models.CellposeModel)
    model.device = torch.device("cpu")
    model.backbone = "sam_vitl"
    model.pretrained_model = "gradient-stand-in"
    model.net = _GradientNet()
    return model


def _blobs(shape=(10, 36, 36), channels=None, seed=0):
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.indices(shape)
    vol = rng.normal(0.05, 0.02, shape)
    for cz, cy, cx in ((3, 9, 9), (5, 25, 12), (6, 14, 27), (4, 27, 28)):
        vol += np.exp(-(((zz - cz) * 1.5) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 4.0**2))
    vol = vol.astype(np.float32)
    if channels:
        vol = np.stack([vol * (0.5 + 0.5 * c) for c in range(channels)], axis=1)  # (Z, C, Y, X)
    return vol


@pytest.fixture
def flow_calls(monkeypatch):
    """Every ``dynamics.follow_flows`` call's field, seed indices and niter, copied as it was passed."""
    from cellpose import dynamics

    calls = []
    real = dynamics.follow_flows

    def _recording(dP, inds, niter=200, device=None):
        calls.append((np.array(dP), tuple(np.array(i) for i in inds), niter))
        return real(dP, inds, niter=niter, device=device)

    monkeypatch.setattr(dynamics, "follow_flows", _recording)
    return calls


def _both(calls, volume, **kwargs):
    """(model.eval masks, run_cellpose_eval masks, inputs after each, normalize_default after each).

    Also asserts that both paths handed flow following the same field and seeds, bit for bit:
    the masks alone could hide a difference that the dynamics happen to absorb.
    """
    eval_kwargs = {k: v for k, v in kwargs.items() if k != "do_3D"}
    ref_input, lean_input = volume.copy(), volume.copy()
    ref = _model().eval(ref_input, do_3D=kwargs["do_3D"], **eval_kwargs)[0]
    ref_defaults = dict(cellpose_models.normalize_default)
    ref_calls = list(calls)
    calls.clear()
    lean = run_cellpose_eval(_model(), lean_input, **kwargs)
    assert len(calls) == len(ref_calls)
    for (field, inds, niter), (ref_field, ref_inds, ref_niter) in zip(calls, ref_calls, strict=True):
        assert _same(field, ref_field) and niter == ref_niter
        assert all(_same(a, b) for a, b in zip(inds, ref_inds, strict=True))
    return ref, lean, (ref_input, lean_input), (ref_defaults, dict(cellpose_models.normalize_default))


_BASE = {"batch_size": 8, "z_axis": 0, "flow_threshold": 0.0, "cellprob_threshold": 0.0, "min_size": 20, "niter": 0}


@pytest.mark.parametrize(
    "extra",
    [
        {"flow3D_smooth": 0, "anisotropy": 1.0, "normalize": True, "channel_axis": None},
        {"flow3D_smooth": 2.0, "anisotropy": 2.0, "normalize": True, "channel_axis": None},
        {"flow3D_smooth": [2.0, 1.0, 1.0], "anisotropy": 1.5, "normalize": True, "channel_axis": None, "niter": 60},
        {"flow3D_smooth": 0, "anisotropy": 1.0, "normalize": False, "channel_axis": None},
        {"flow3D_smooth": 1.0, "anisotropy": 2.0, "normalize": True, "channel_axis": 1},
    ],
    ids=["no-smooth", "iso-smooth-aniso2", "zsmooth-niter60", "no-normalize", "composite"],
)
def test_run_cellpose_eval_3d_masks_equal_model_eval(flow_calls, extra):
    kwargs = {**_BASE, **extra, "do_3D": True}
    volume = _blobs(channels=2 if extra["channel_axis"] == 1 else None)
    ref, lean, inputs, defaults = _both(flow_calls, volume, **kwargs)
    assert _same(lean, ref)
    assert len(np.unique(ref)) >= 3, "the stand-in network must produce several objects"
    assert _same(*inputs), "Cellpose normalises the caller's float32 array in place; both paths must"
    assert defaults[0] == defaults[1]


def test_run_cellpose_eval_3d_uint16_input_equals_model_eval(flow_calls):
    """A non-float input is converted by normalize_img (a copy the lean path drops early)."""
    volume = (_blobs() * 20000).astype(np.uint16)
    ref, lean, inputs, _ = _both(
        flow_calls,
        volume,
        **{**_BASE, "flow3D_smooth": 1.0, "anisotropy": 1.0, "normalize": True, "channel_axis": None, "do_3D": True},
    )
    assert _same(lean, ref) and len(np.unique(ref)) >= 3
    assert _same(*inputs)


def test_run_cellpose_eval_3d_without_foreground_returns_cellposes_empty_masks(flow_calls):
    kwargs = {**_BASE, "cellprob_threshold": 50.0, "flow3D_smooth": 2.0, "anisotropy": 1.0, "normalize": True}
    ref, lean, _, _ = _both(flow_calls, _blobs(), channel_axis=None, do_3D=True, **kwargs)
    assert _same(lean, ref) and not ref.any()


def test_run_cellpose_eval_2d_stitched_masks_equal_model_eval(flow_calls):
    kwargs = {**_BASE, "stitch_threshold": 0.5, "anisotropy": 2.0, "normalize": True, "channel_axis": None}
    ref, lean, inputs, _ = _both(flow_calls, _blobs(), do_3D=False, **kwargs)
    assert _same(lean, ref) and len(np.unique(ref)) >= 3
    assert _same(*inputs)


@pytest.mark.parametrize("smooth", [0, 2.0], ids=["unsmoothed", "smoothed"])
def test_run_cellpose_eval_releases_flow_buffers_once_idle(monkeypatch, smooth):
    """yf is gone by flow following and the followed field by mask building; model.eval keeps yf throughout."""
    import gc
    import weakref

    from cellpose import dynamics

    real_follow, real_masks = dynamics.follow_flows, dynamics.get_masks_torch

    def _probe(runner):
        seen: dict = {}
        model = _model()
        real_run_net = model._run_net

        def run_net(*args, **kwargs):
            dP, cellprob, styles = real_run_net(*args, **kwargs)
            seen["yf"] = weakref.ref(cellprob.base)  # cellprob and dP are views of run_3D's output
            return dP, cellprob, styles

        def follow(dP, inds, niter=200, device=None):
            gc.collect()
            seen["yf_at_follow"] = seen["yf"]() is not None
            seen["field"] = weakref.ref(dP)
            return real_follow(dP, inds, niter=niter, device=device)

        def masks(*args, **kwargs):
            gc.collect()
            seen["yf_at_masks"] = seen["yf"]() is not None
            seen["field_at_masks"] = seen["field"]() is not None
            return real_masks(*args, **kwargs)

        model._run_net = run_net
        monkeypatch.setattr(dynamics, "follow_flows", follow)
        monkeypatch.setattr(dynamics, "get_masks_torch", masks)
        kwargs = {**_BASE, "flow3D_smooth": smooth, "anisotropy": 1.0, "normalize": True, "channel_axis": None}
        runner(model, _blobs(), do_3D=True, **kwargs)
        return seen

    lean = _probe(run_cellpose_eval)
    assert lean == {**lean, "yf_at_follow": False, "yf_at_masks": False, "field_at_masks": False}
    full = _probe(lambda model, volume, **kwargs: model.eval(volume, **kwargs))
    assert full["yf_at_follow"] and full["yf_at_masks"], "the contrast: model.eval holds yf through the dynamics"


def test_run_cellpose_eval_never_builds_the_flow_picture(monkeypatch):
    from cellpose import plot

    def _refuse(_dP):
        raise AssertionError("dx_to_circ was called")

    monkeypatch.setattr(plot, "dx_to_circ", _refuse)
    kwargs = {**_BASE, "flow3D_smooth": 1.0, "anisotropy": 1.0, "normalize": True, "channel_axis": None}
    with pytest.raises(AssertionError, match="dx_to_circ"):
        _model().eval(_blobs(), do_3D=True, **kwargs)
    run_cellpose_eval(_model(), _blobs(), do_3D=True, **kwargs)


@pytest.mark.parametrize("wrapper", [eval_3d_flows, eval_2d_stitched])
def test_wrapper_masks_only_equals_the_full_eval(monkeypatch, wrapper):
    """seg_memfix lean: return_flows=False segments through run_cellpose_eval, same masks."""
    kwargs = {"flow_threshold": 0.0, "cellprob_threshold": 0.0, "batch_size": 8, "anisotropy": 2.0, "min_size": 20}
    if wrapper is eval_3d_flows:
        kwargs["flow3D_smooth"] = [2.0, 1.0, 1.0]
    full = wrapper(_model(), _blobs(), **kwargs)
    monkeypatch.setenv("BFS_SEG_MEMFIX", "lean")
    calls: list = []
    monkeypatch.setattr(
        "bfs2.segmentation.cellpose_wrapper.run_cellpose_eval",
        lambda *a, **k: calls.append(1) or run_cellpose_eval(*a, **k),
    )
    lean = wrapper(_model(), _blobs(), return_flows=False, **kwargs)
    assert full[1] is not None and lean[1:] == (None, None) and calls == [1]
    assert _same(lean[0], full[0])


@pytest.mark.parametrize("wrapper", [eval_3d_flows, eval_2d_stitched])
def test_wrapper_without_lean_token_runs_model_eval_and_returns_flows(monkeypatch, wrapper):
    """seg_memfix lean off: return_flows=False changes nothing; model.eval runs and its flows come back."""
    model = _model()
    seen: list = []
    real_eval = model.eval
    model.eval = lambda *a, **k: seen.append(1) or real_eval(*a, **k)
    monkeypatch.setattr(
        "bfs2.segmentation.cellpose_wrapper.run_cellpose_eval",
        lambda *a, **k: pytest.fail("run_cellpose_eval must not run without the lean token"),
    )
    kwargs = {"flow_threshold": 0.0, "cellprob_threshold": 0.0, "batch_size": 8, "anisotropy": 1.0, "min_size": 20}
    out = wrapper(model, _blobs(), return_flows=False, **kwargs)
    assert seen == [1] and out[1] is not None and out[2] is not None


@pytest.mark.parametrize("memfix", ["lean", ""])
def test_wrapper_masks_only_keeps_model_eval_for_other_models(monkeypatch, caplog, memfix):
    """A stub or wrapper model is not CellposeModel: its own eval runs; with lean its flows are dropped and a
    WARNING says the lean path (and with it band) did not run."""
    monkeypatch.setenv("BFS_SEG_MEMFIX", memfix)
    model = MagicMock()
    masks = np.ones((2, 4, 4), np.uint16)
    model.eval.return_value = (masks, ["rgb", "dP", "cellprob"], np.zeros(256))
    with caplog.at_level("WARNING"):
        out = eval_3d_flows(model, np.zeros((2, 4, 4), np.float32), anisotropy=1.0, return_flows=False)
    assert out[0] is masks
    assert (out[1:] == (None, None)) is bool(memfix)
    assert ("lean Cellpose evaluation needs a plain CellposeModel" in caplog.text) is bool(memfix)
    model.eval.assert_called_once()


def test_lean_eval_supported_needs_cellposes_own_methods_and_source(monkeypatch):
    assert lean_eval_supported(_model())
    assert not lean_eval_supported(MagicMock())

    class _Wrapped(cellpose_models.CellposeModel):
        def eval(self, *args, **kwargs):  # noqa: D401 - a caller's override
            return super().eval(*args, **kwargs)

    assert not lean_eval_supported(_Wrapped.__new__(_Wrapped))

    monkeypatch.setattr(cellpose_eval, "_fingerprint_matches", None)
    monkeypatch.setattr(cellpose_eval, "VALIDATED_CELLPOSE_SOURCE_SHA256", "0" * 64)
    assert not lean_eval_supported(_model())


def test_installed_cellpose_is_the_validated_source():
    """Fails loudly when Cellpose changes code run_cellpose_eval copies: re-validate, then re-pin."""
    assert importlib.metadata.version("cellpose") == VALIDATED_CELLPOSE_VERSION
    assert cellpose_source_fingerprint() == VALIDATED_CELLPOSE_SOURCE_SHA256
