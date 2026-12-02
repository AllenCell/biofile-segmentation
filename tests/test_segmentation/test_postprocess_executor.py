"""Unit tests for segmentation orchestrator postprocess executor (thread-safe)."""

import time

# Module-level alias for the tests below that reference it; the older tests in
# this file import it locally as `mod`. Both refer to the same module.
import numpy as np
import pytest

import bfs2.segmentation.orchestrator as orch  # noqa: E402


@pytest.fixture(autouse=True)
def reset_postprocess_globals():
    """Reset postprocess executor globals before and after each test."""
    import bfs2.segmentation.orchestrator as mod

    mod._postprocess_executor = None
    mod._pending_postprocess_futures = []
    yield
    # Cleanup: shut down any executor created by the test
    try:
        if mod._postprocess_executor is not None:
            mod._postprocess_executor.shutdown(wait=False)
    except Exception:
        pass
    mod._postprocess_executor = None
    mod._pending_postprocess_futures = []


@pytest.mark.unit
def test_get_postprocess_executor_creates_executor():
    """Test that _get_postprocess_executor creates a ThreadPoolExecutor on first call."""
    import bfs2.segmentation.orchestrator as mod

    assert mod._postprocess_executor is None
    executor = mod._get_postprocess_executor()
    assert executor is not None
    assert mod._postprocess_executor is executor


@pytest.mark.unit
def test_get_postprocess_executor_returns_same_instance():
    """Test that _get_postprocess_executor returns the same executor on repeated calls."""
    import bfs2.segmentation.orchestrator as mod

    executor1 = mod._get_postprocess_executor()
    executor2 = mod._get_postprocess_executor()
    assert executor1 is executor2


@pytest.mark.unit
def test_submit_async_postprocess_tracks_future():
    """Test that submit_async_postprocess adds the future to pending list."""
    import bfs2.segmentation.orchestrator as mod

    results = []

    def simple_task():
        results.append(1)
        return 42

    future = mod.submit_async_postprocess(simple_task)
    assert future is not None

    # Future should be tracked
    # Wait for it to complete
    future.result(timeout=5)
    assert results == [1]


@pytest.mark.unit
def test_wait_for_pending_postprocess_completes_tasks():
    """Test that wait_for_pending_postprocess waits for all submitted tasks."""
    import bfs2.segmentation.orchestrator as mod

    results = []

    def slow_task():
        time.sleep(0.05)
        results.append("done")

    mod.submit_async_postprocess(slow_task)
    assert "done" not in results  # Not done yet (or may be done quickly)

    mod.wait_for_pending_postprocess(timeout=5.0)
    assert "done" in results


@pytest.mark.unit
def test_wait_for_pending_postprocess_noop_when_empty():
    """Test that wait_for_pending_postprocess returns immediately when no tasks pending."""
    import bfs2.segmentation.orchestrator as mod

    # Should not raise, should return quickly
    t0 = time.perf_counter()
    mod.wait_for_pending_postprocess()
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0


@pytest.mark.unit
def test_shutdown_postprocess_executor_resets_globals():
    """Test that shutdown_postprocess_executor cleans up global state."""
    import bfs2.segmentation.orchestrator as mod

    # Create executor
    mod._get_postprocess_executor()
    assert mod._postprocess_executor is not None

    # Shutdown
    mod.shutdown_postprocess_executor()
    assert mod._postprocess_executor is None
    assert mod._pending_postprocess_futures == []


@pytest.mark.unit
def test_shutdown_postprocess_executor_noop_when_not_started():
    """Test that shutdown_postprocess_executor is safe to call with no executor."""
    import bfs2.segmentation.orchestrator as mod

    assert mod._postprocess_executor is None
    mod.shutdown_postprocess_executor()  # should not raise
    assert mod._postprocess_executor is None


# ---------------------------------------------------------------------------
# _maybe_compile_model: TensorRT-only after torch.compile was removed
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_maybe_compile_model_returns_model_untouched_when_trt_off():
    """With seg_use_tensorrt off there is nothing to do — and no import of tensorrt.

    TensorRT is on by default (a missing row means on, see
    tests/test_config/test_tensorrt_defaults.py), so this explicit opt-out and the
    CPU-device exit are what keep a run off the TensorRT import.
    """
    import bfs2.segmentation.orchestrator as mod

    sentinel = object()
    assert mod._maybe_compile_model(sentinel, {"seg_use_tensorrt": "False"}) is sentinel


@pytest.mark.unit
def test_maybe_compile_model_passes_derived_channels_to_trt(monkeypatch):
    """The TRT path forwards batch size, device, precision and per-compartment channels.

    Covers the branch without torch or tensorrt by FAKING the trt_compile module
    in sys.modules: `_maybe_compile_model` does a function-local
    `from bfs2.segmentation.trt_compile import compile_model_trt`, and that module
    imports torch at load time, which CI does not install. Importing it here
    instead would ModuleNotFoundError (it did).

    The argument asserted most deliberately is in_channels — that is what #714's
    cpdino shape fix depends on.
    """
    import sys
    import types

    import bfs2.segmentation.orchestrator as mod

    seen = {}

    def _fake_compile(model, **kwargs):
        seen.update(kwargs)
        return "compiled"

    fake = types.ModuleType("bfs2.segmentation.trt_compile")
    fake.compile_model_trt = _fake_compile
    monkeypatch.setitem(sys.modules, "bfs2.segmentation.trt_compile", fake)

    class _Model:
        backbone = "dino_vitl"

    out = mod._maybe_compile_model(
        _Model(),
        {"seg_use_tensorrt": "True", "seg_batch_size": "16", "seg_use_bfloat16": "True"},
        device_id=1,
        model_name="cpdino",
        compartment="cyto",
    )
    assert out == "compiled"
    assert seen["batch_size"] == 16
    assert seen["device_id"] == 1
    assert seen["use_bfloat16"] is True
    assert seen["model_name"] == "cpdino"
    # dino cyto evals the 2-channel (nuclei, cyto) composite
    assert seen["in_channels"] == 2


@pytest.mark.unit
@pytest.mark.parametrize("use_tensorrt", ["True", "False"])
def test_a_cuda_model_builds_and_evaluates_at_the_batch_its_gpu_fits(monkeypatch, use_tensorrt):
    """The fitted batch sizes the engine AND is stored on the model, where every eval caps its batch.

    An engine's profile is [1, batch], so an eval at the CSV's larger batch would be rejected by it;
    the eager path (TensorRT off or failed) needs the cap just as much on a small card.
    """
    import sys
    import types

    import bfs2.segmentation.orchestrator as mod
    from bfs2.utils.trt_build_policy import fitted_batch_size

    seen = {}

    def _fake_compile(model, **kwargs):
        seen.update(kwargs)
        return model

    fake = types.ModuleType("bfs2.segmentation.trt_compile")
    fake.compile_model_trt = _fake_compile
    monkeypatch.setitem(sys.modules, "bfs2.segmentation.trt_compile", fake)
    fits = []
    monkeypatch.setattr(
        mod, "_fit_batch_to_device", lambda model, requested, *a, engine: fits.append((requested, engine)) or 8
    )

    class _Model:
        backbone = "sam_vitl"
        device = types.SimpleNamespace(type="cuda")

    model = _Model()
    out = mod._maybe_compile_model(model, {"seg_use_tensorrt": use_tensorrt, "seg_batch_size": "32"}, device_id=0)
    assert out is model
    assert fits == [(32, use_tensorrt == "True")]
    assert fitted_batch_size(model, 32) == 8
    assert seen.get("batch_size") == (8 if use_tensorrt == "True" else None)


@pytest.mark.unit
def test_a_cpu_model_is_not_fitted(monkeypatch):
    import types

    import bfs2.segmentation.orchestrator as mod
    from bfs2.utils.trt_build_policy import SEG_BATCH_ATTR

    monkeypatch.setattr(mod, "_fit_batch_to_device", lambda *a, **k: pytest.fail("fitted a CPU model"))

    class _Model:
        device = types.SimpleNamespace(type="cpu")

    model = _Model()
    assert mod._maybe_compile_model(model, {"seg_use_tensorrt": "True", "seg_batch_size": "32"}) is model
    assert not hasattr(model, SEG_BATCH_ATTR)


@pytest.mark.unit
def test_critical_task_failure_raises_at_the_drain():
    """A failed task that produces required output must fail the run.

    The drain used to only log, so a full disk or permission error in a task
    on this executor would be reported as a successful segmentation.
    """

    def _boom():
        raise OSError("disk full")

    orch.submit_async_postprocess(_boom, critical=True, label="required output")
    with pytest.raises(RuntimeError, match="Required segmentation output failed to write"):
        orch.wait_for_pending_postprocess()


@pytest.mark.unit
def test_non_critical_task_failure_only_logs():
    """Best-effort work (debug crops) must not fail the run."""

    def _boom():
        raise RuntimeError("debug crop failed")

    orch.submit_async_postprocess(_boom, label="debug crop")
    orch.wait_for_pending_postprocess()  # must not raise


@pytest.mark.unit
def test_successful_tasks_drain_cleanly():
    """The happy path leaves nothing pending."""
    seen = []
    orch.submit_async_postprocess(seen.append, 1, label="ok")
    orch.wait_for_pending_postprocess()
    assert seen == [1]
    with orch._postprocess_lock:
        assert orch._pending_postprocess_futures == []


@pytest.mark.unit
def test_mask_writes_are_synchronous(tmp_path):
    """save_segmentation_results must leave the file on disk when it returns.

    This is the invariant the async experiment would have broken: callers
    (skip-if-exists checks, the features stage) read these files immediately.
    """
    nuc = np.zeros((2, 4, 4), dtype=np.uint16)
    nuc[0, 1, 1] = 5
    orch.save_segmentation_results(nuc, None, tmp_path, "sync_stem")
    assert (tmp_path / "sync_stem_cp_masks.tif").exists()


# ---------------------------------------------------------------------------
# GPU parallelism layers: timepoint workers vs the nuclei/cyto split
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_compartment_split_defaults_on_when_flag_absent():
    """Direct callers (run_segmentation_pipeline, tests) keep single-worker behaviour."""
    assert orch.compartment_split_allowed({}) is True


@pytest.mark.unit
@pytest.mark.parametrize("value", ["true", "True", "TRUE", "1", "yes", " true "])
def test_compartment_split_enabled_spellings(value):
    assert orch.compartment_split_allowed({orch.SPLIT_FLAG: value}) is True


@pytest.mark.unit
@pytest.mark.parametrize("value", ["false", "False", "0", "no", ""])
def test_compartment_split_disabled_spellings(value):
    """run_segmentation_batch writes "false" when batch_workers > 1.

    Both layers claiming the same GPUs put 4 concurrent inferences on 2 devices
    and degraded per-compartment inference from 17.2 s to 64.1 s
    (docs/performance-benchmark.md), so this must not be permissive.
    """
    assert orch.compartment_split_allowed({orch.SPLIT_FLAG: value}) is False


@pytest.mark.unit
def test_batch_sets_the_flag_from_worker_count():
    """The value run_segmentation_batch writes must round-trip through the helper."""
    for batch_workers, expected in ((1, True), (2, False), (4, False)):
        params = {orch.SPLIT_FLAG: "true" if batch_workers == 1 else "false"}
        assert orch.compartment_split_allowed(params) is expected


@pytest.mark.unit
@pytest.mark.parametrize(("n_workers", "expected"), [(1, "true"), (2, "false"), (4, "false")])
def test_compartment_split_policy(n_workers, expected):
    """One worker may split compartments across GPUs; more may not."""
    assert orch.compartment_split_policy(n_workers=n_workers) == expected


@pytest.mark.unit
def test_policy_round_trips_through_the_allowed_check():
    """The value a dispatcher stamps must read back the same way."""
    for n in (1, 2, 8):
        params = {orch.SPLIT_FLAG: orch.compartment_split_policy(n_workers=n)}
        assert orch.compartment_split_allowed(params) is (n == 1)


@pytest.mark.unit
def test_every_batch_dispatcher_stamps_the_split_flag():
    """All three worker pools must set the flag — fixing one is not enough.

    run_segmentation_batch, the headless CLI loop and the Streamlit loop each
    own a ThreadPoolExecutor over timepoints. The orchestrator was fixed first
    and the CLI path kept oversubscribing both GPUs, which is exactly the
    near-twin trap CLAUDE.md warns about. Assert structurally that every
    dispatcher references the flag.
    """
    from pathlib import Path

    root = Path(orch.__file__).resolve().parents[2]
    for rel in ("bfs2/segmentation/orchestrator.py", "bfs2/cli.py", "bfs2/ui/streamlit_app/pages/segment.py"):
        src = (root / rel).read_text(encoding="utf-8")
        assert "SPLIT_FLAG" in src, f"{rel} does not stamp the compartment-split flag"
