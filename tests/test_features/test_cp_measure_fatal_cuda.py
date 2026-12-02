"""Test `_abort_if_fatal_cuda` halts the process on poisoned CUDA state.

When a CUDA kernel performs an illegal memory access, the entire CUDA context
is destroyed. Every subsequent CUDA call — including innocuous ones like
`cp.asarray` for a small host array — raises `cudaErrorIllegalAddress`. The
measurement loops used to wrap each kernel in `except Exception:` and log a
warning, so the pipeline churned through every remaining scene emitting
zero-feature rows and masking the original failure.

These tests pin the behavior that a fatal CUDA error raises `SystemExit` (so
the broad `except Exception` blocks can't swallow it) and that non-fatal
exceptions propagate unchanged.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from bfs2.features.cp_measure_wrapper import _abort_if_fatal_cuda


class _FakeCUDARuntimeError(Exception):
    """Stand-in for cupy_backends.cuda.api.runtime.CUDARuntimeError.

    The real class is only importable when CuPy is installed. We inject our
    own class into sys.modules so the helper's isinstance check fires in CI
    without a real CUDA toolchain.
    """


def _make_cuda_mock_modules() -> dict:
    """Build a fake cupy_backends module hierarchy backed by _FakeCUDARuntimeError."""
    fake_rt = types.ModuleType("cupy_backends.cuda.api.runtime")
    fake_rt.CUDARuntimeError = _FakeCUDARuntimeError

    fake_api = types.ModuleType("cupy_backends.cuda.api")
    fake_api.runtime = fake_rt

    fake_cuda = types.ModuleType("cupy_backends.cuda")
    fake_cuda.api = fake_api

    fake_backends = types.ModuleType("cupy_backends")
    fake_backends.cuda = fake_cuda

    return {
        "cupy_backends": fake_backends,
        "cupy_backends.cuda": fake_cuda,
        "cupy_backends.cuda.api": fake_api,
        "cupy_backends.cuda.api.runtime": fake_rt,
    }


@pytest.mark.unit
def test_non_cuda_exception_passes_through():
    """A plain ValueError is never fatal — the helper should return silently."""
    _abort_if_fatal_cuda(ValueError("regular failure"), context="test")


@pytest.mark.unit
def test_unrecognized_cuda_error_passes_through():
    """A CUDARuntimeError without one of the fatal markers is recoverable."""
    with patch.dict(sys.modules, _make_cuda_mock_modules()):
        exc = _FakeCUDARuntimeError("cudaErrorMemoryAllocation: out of memory")
        # Not a fatal marker — should not raise SystemExit.
        _abort_if_fatal_cuda(exc, context="test")


@pytest.mark.unit
@pytest.mark.parametrize(
    "message",
    [
        "cudaErrorIllegalAddress: an illegal memory access was encountered",
        "cudaErrorLaunchFailure: unspecified launch failure",
        "CUDA context is destroyed",
        "invalid device pointer",
    ],
)
def test_fatal_cuda_error_raises_system_exit(message):
    """Each poisoning signature must turn into SystemExit.

    We inject our own class into cupy_backends so the helper's isinstance
    check fires even without a real CUDA toolchain installed.
    """
    with patch.dict(sys.modules, _make_cuda_mock_modules()):
        with pytest.raises(SystemExit) as excinfo:
            _abort_if_fatal_cuda(_FakeCUDARuntimeError(message), context="test")
        assert excinfo.value.code == 1


# =============================================================================
# Integration tests: drive run_cp_measurements through each measurement site
# and verify fatal CUDA errors propagate as SystemExit rather than being
# swallowed by the `except Exception` ladder. Each parametrized case exercises
# a different `_abort_if_fatal_cuda` call site so the full wiring is covered.
# =============================================================================

_ALL_CORE_KEYS = [
    "intensity",
    "sizeshape",
    "texture",
    "granularity",
    "radial_distribution",
    "radial_zernikes",
    "zernike",
    "ferret",
]


def _build_config():
    """Build a MagicMock config that survives the wrapper's `optimize_for_3d`
    rebind. Without pinning `.optimize_for_3d` to return the same config
    object, `config = config.optimize_for_3d(image.ndim)` replaces our
    explicit `use_gpu=False` with a fresh (truthy) MagicMock, forcing the GPU
    branch and defeating the test setup.
    """
    config = MagicMock()
    config.timing_logs = False
    config.use_gpu = False
    config.metrics = []
    config.texture_scale_list = [3]  # single scale → texture for-loop runs once
    config.optimize_for_3d = lambda ndim: config
    return config


def _skimage_mock_with_relabel():
    """Return a sys.modules patch dict that mocks skimage but supplies a real
    `relabel_sequential` stub so the wrapper's tuple-unpack assignment
    `mask_relabeled, _fwd, inverse_map = relabel_sequential(...)` succeeds."""
    skimage_seg = MagicMock()

    def _stub_relabel(mask):
        mask_i32 = mask.astype(np.int32)
        unique = np.unique(mask_i32)
        return mask_i32, unique, unique

    skimage_seg.relabel_sequential = _stub_relabel

    skimage = MagicMock()
    skimage.segmentation = skimage_seg

    return {"skimage": skimage, "skimage.segmentation": skimage_seg}


def _tiny_mask_and_image():
    mask = np.zeros((2, 2, 2), dtype=np.int32)
    mask[0, 0, 0] = 1
    image = np.ones((2, 2, 2), dtype=np.float32)
    return mask, image


@pytest.mark.unit
@pytest.mark.parametrize("failing_key", _ALL_CORE_KEYS)
def test_fatal_cuda_in_core_measurement_aborts_run(failing_key):
    """A fatal CUDA error from any core kernel must propagate `SystemExit`
    out of `run_cp_measurements` — the broad `except Exception` must not
    swallow it and let the pipeline emit zero-feature rows downstream."""
    import bfs2.features.cp_measure_wrapper as mod

    def _failing(*_args, **_kwargs):
        raise _FakeCUDARuntimeError(f"cudaErrorIllegalAddress: {failing_key} went OOB")

    def _benign(*_args, **_kwargs):
        return {}

    core_funcs = {k: (_failing if k == failing_key else _benign) for k in _ALL_CORE_KEYS}
    config = _build_config()
    mask, image = _tiny_mask_and_image()

    sys_modules_patch = {**_skimage_mock_with_relabel(), **_make_cuda_mock_modules()}

    with (
        patch.object(mod, "HAS_CP_MEASURE", True),
        patch.object(mod, "get_core_measurements", return_value=core_funcs),
        patch.object(mod, "get_correlation_measurements", return_value={}),
        patch.object(mod, "get_multimask_measurements", return_value={}),
        patch.dict(sys.modules, sys_modules_patch),
    ):
        with pytest.raises(SystemExit) as excinfo:
            mod.run_cp_measurements(mask=mask, image=image, config=config)
        assert excinfo.value.code == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    "failing_key,multi_kind",
    [
        ("pearson", "coloc"),
        ("manders_fold", "coloc"),
        ("costes", "coloc"),
        ("rwc", "coloc"),
        ("coloc_overlap", "coloc"),
        ("overlap", "multi"),
        ("neighbors", "multi"),
    ],
)
def test_fatal_cuda_in_coloc_or_multimask_aborts_run(failing_key, multi_kind):
    """Same invariant for the colocalization and multi-mask measurement sites."""
    import bfs2.features.cp_measure_wrapper as mod
    from bfs2.features.cp_measure_gpu import measurecolocalization

    def _failing(*_args, **_kwargs):
        raise _FakeCUDARuntimeError(f"cudaErrorIllegalAddress: {failing_key} went OOB")

    def _benign(*_args, **_kwargs):
        return {}

    core_funcs = dict.fromkeys(_ALL_CORE_KEYS, _benign)
    coloc_funcs = dict.fromkeys(["pearson", "manders_fold", "rwc", "coloc_overlap"], _benign)
    multi_funcs = dict.fromkeys(["overlap", "neighbors"], _benign)
    # Costes is not taken from the registry: both paths call the scale-aware
    # function directly.
    costes = _failing if failing_key == "costes" else _benign
    if failing_key != "costes":
        if multi_kind == "coloc":
            coloc_funcs[failing_key] = _failing
        else:
            multi_funcs[failing_key] = _failing

    config = _build_config()
    mask, image = _tiny_mask_and_image()
    second_image = np.ones_like(image)
    second_mask = mask.copy()

    sys_modules_patch = {**_skimage_mock_with_relabel(), **_make_cuda_mock_modules()}

    with (
        patch.object(mod, "HAS_CP_MEASURE", True),
        patch.object(mod, "get_core_measurements", return_value=core_funcs),
        patch.object(mod, "get_correlation_measurements", return_value=coloc_funcs),
        patch.object(mod, "get_multimask_measurements", return_value=multi_funcs),
        patch.object(measurecolocalization, "get_correlation_costes_gpu", costes),
        patch.dict(sys.modules, sys_modules_patch),
    ):
        with pytest.raises(SystemExit) as excinfo:
            mod.run_cp_measurements(
                mask=mask,
                image=image,
                config=config,
                second_image=second_image,
                second_mask=second_mask,
            )
        assert excinfo.value.code == 1


@pytest.mark.unit
def test_non_fatal_measurement_failure_raises_instead_of_dropping_columns():
    """A recoverable (non-CUDA) failure must raise CPMeasurementError, not log and continue.

    It used to log a warning and return the other measurements, so the failed one's
    columns were NaN for that timepoint while the run reported success -- an
    out-of-memory error looked exactly like an object with no measurement.
    """
    import bfs2.features.cp_measure_wrapper as mod

    def _failing(*_args, **_kwargs):
        raise ValueError("not a CUDA error; recoverable")

    def _benign(*_args, **_kwargs):
        return {}

    core_funcs = {k: (_failing if k == "intensity" else _benign) for k in _ALL_CORE_KEYS}
    config = _build_config()
    mask, image = _tiny_mask_and_image()

    sys_modules_patch = {**_skimage_mock_with_relabel(), **_make_cuda_mock_modules()}

    with (
        patch.object(mod, "HAS_CP_MEASURE", True),
        patch.object(mod, "get_core_measurements", return_value=core_funcs),
        patch.object(mod, "get_correlation_measurements", return_value={}),
        patch.object(mod, "get_multimask_measurements", return_value={}),
        patch.dict(sys.modules, sys_modules_patch),
        pytest.raises(mod.CPMeasurementError, match="'intensity' failed.*ValueError: not a CUDA error") as err,
    ):
        mod.run_cp_measurements(mask=mask, image=image, config=config, timing_context="S0|T0003")

    assert err.value.measurement == "intensity"
    assert err.value.context == "S0|T0003"
    assert isinstance(err.value.__cause__, ValueError)


@pytest.mark.unit
def test_system_exit_escapes_broad_except():
    """`except Exception` must not swallow the abort."""
    with patch.dict(sys.modules, _make_cuda_mock_modules()):

        def bad_op():
            raise _FakeCUDARuntimeError("cudaErrorIllegalAddress: kernel wrote out of bounds")

        with pytest.raises(SystemExit):
            try:
                bad_op()
            except Exception as e:
                _abort_if_fatal_cuda(e, context="simulated_measurement")
                pytest.fail("Helper did not raise — SystemExit would have been swallowed")
