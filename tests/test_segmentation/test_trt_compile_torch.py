"""Tests for compile_model_torch — torch.compile path + suppress_errors guard."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("torch", reason="trt_compile imports torch at module load")

from bfs2.segmentation import trt_compile  # noqa: E402
from bfs2.segmentation.trt_compile import compile_model_torch  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_dynamo_suppress_errors():
    """compile_model_torch sets the process-global torch._dynamo suppress_errors;
    save/restore it so these tests don't leak state into other torch.compile tests."""
    import torch._dynamo as _dynamo

    saved = _dynamo.config.suppress_errors
    yield
    _dynamo.config.suppress_errors = saved


@pytest.mark.unit
def test_compile_model_torch_no_net_returns_unchanged():
    """A model without a .net attribute is returned untouched (cannot compile)."""

    class NoNet:
        pass

    m = NoNet()
    assert compile_model_torch(m) is m


@pytest.mark.unit
def test_compile_model_torch_sets_suppress_errors_and_wraps_net():
    """The guard must enable dynamo suppress_errors and wrap model.net.

    suppress_errors=True is the whole point: torch.compile lowers lazily on the
    first forward inside Cellpose, so without it a LoweringException escapes and
    hard-aborts segmentation instead of degrading to eager.
    """
    import torch._dynamo as _dynamo

    _dynamo.config.suppress_errors = False  # ensure the guard is what flips it

    model = MagicMock()
    original_net = object()
    model.net = original_net
    compiled_sentinel = object()

    with patch.object(trt_compile.torch, "compile", return_value=compiled_sentinel) as mock_compile:
        result = compile_model_torch(model)

    assert _dynamo.config.suppress_errors is True
    mock_compile.assert_called_once()
    assert mock_compile.call_args.kwargs.get("mode") == "max-autotune"
    assert model.net is compiled_sentinel
    assert result is model


@pytest.mark.unit
def test_compile_model_torch_failure_is_non_fatal():
    """If torch.compile raises, the original model/net is returned unchanged."""
    model = MagicMock()
    original_net = object()
    model.net = original_net

    with patch.object(trt_compile.torch, "compile", side_effect=RuntimeError("lowering boom")):
        result = compile_model_torch(model)

    assert result is model
    assert model.net is original_net  # not replaced when compile fails
