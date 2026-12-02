"""Unit tests for CP3 denoise runner concurrency guards."""

import sys
import time
import types

import numpy as np
import pytest

from bfs2.preprocessing import denoise_cp3_runner as runner


@pytest.mark.unit
def test_resolve_all_channels_scans_directory_tiff_names(tmp_path):
    """'all' over a directory of per-channel TIFFs enumerates every channel."""
    for ch in (0, 1):
        for t in (1, 2):
            (tmp_path / f"fused_S0_C{ch}_T{t:04d}.tif").write_bytes(b"")
    assert runner._resolve_all_channels(str(tmp_path)) == [0, 1]


@pytest.mark.unit
def test_resolve_all_channels_directory_without_channel_tokens_falls_back(tmp_path):
    """A directory whose TIFFs lack _C<n>_ tokens can't be enumerated by name;
    with no readable image it falls back to [0] rather than raising."""
    (tmp_path / "fused_S0_T0001.tif").write_bytes(b"")
    assert runner._resolve_all_channels(str(tmp_path)) == [0]


@pytest.mark.unit
def test_resolve_all_channels_missing_path_falls_back(tmp_path):
    """A non-existent / unreadable input resolves to [0] instead of crashing."""
    assert runner._resolve_all_channels(str(tmp_path / "does_not_exist")) == [0]


class _FakeNet:
    pass


class _FakeModel:
    def __init__(self):
        self.net = _FakeNet()


class _FakeBf16Tensor:
    """Duck-typed stand-in for a torch bf16 tensor (no torch needed)."""

    dtype = "torch.bfloat16"

    def __init__(self):
        self.floated = False

    def float(self):
        self.floated = True
        return _FakeFp32Tensor()


class _FakeFp32Tensor:
    dtype = "torch.float32"


@pytest.mark.unit
def test_cast_bf16_outputs_handles_tuple():
    """A (y, style) tuple with bf16 entries is downcast; non-bf16 entries pass through."""
    y, style = _FakeBf16Tensor(), _FakeFp32Tensor()
    out = runner._cast_bf16_outputs_to_fp32((y, style))
    assert isinstance(out, tuple)
    assert isinstance(out[0], _FakeFp32Tensor)  # bf16 → fp32
    assert out[1] is style  # already fp32, untouched
    assert y.floated is True


@pytest.mark.unit
def test_cast_bf16_outputs_handles_single_tensor():
    """A bare bf16 tensor output is downcast to fp32."""
    out = runner._cast_bf16_outputs_to_fp32(_FakeBf16Tensor())
    assert isinstance(out, _FakeFp32Tensor)


@pytest.mark.unit
def test_cast_bf16_outputs_passthrough_non_tensor():
    """Non-tensor / non-bf16 outputs are returned unchanged."""
    assert runner._cast_bf16_outputs_to_fp32(None) is None
    sentinel = object()
    assert runner._cast_bf16_outputs_to_fp32(sentinel) is sentinel


@pytest.mark.unit
def test_bf16_cast_hook_registered_when_bfloat16_enabled():
    """Eager bf16 path registers a forward hook so net outputs are cast to fp32."""

    class _NetWithHooks:
        def __init__(self):
            self.hooks = []

        def register_forward_hook(self, fn):
            self.hooks.append(fn)

    class _Model:
        def __init__(self):
            self.net = _NetWithHooks()

    model = _Model()
    runner._apply_inference_optimizations(model, compile_model=False, device_id=0, slot=0, use_bfloat16=True)
    assert len(model.net.hooks) == 1
    # The registered hook downcasts bf16 outputs.
    hook = model.net.hooks[0]
    casted = hook(model.net, (None,), (_FakeBf16Tensor(),))
    assert isinstance(casted[0], _FakeFp32Tensor)


@pytest.mark.unit
def test_no_bf16_hook_when_disabled():
    """Without bfloat16 there is no output-cast hook."""

    class _NetWithHooks:
        def __init__(self):
            self.hooks = []

        def register_forward_hook(self, fn):
            self.hooks.append(fn)

    class _Model:
        def __init__(self):
            self.net = _NetWithHooks()

    model = _Model()
    runner._apply_inference_optimizations(model, compile_model=False, device_id=0, slot=0, use_bfloat16=False)
    assert model.net.hooks == []


@pytest.mark.unit
def test_tensorrt_failure_falls_back_to_torch_compile_when_compile_enabled(monkeypatch):
    """If TRT declines but compile_model=True, torch.compile runs as the fallback."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(runner, "_apply_tensorrt", lambda *a, **k: False)

    compile_called = {"called": False}

    def _fake_compile(net, *args, **kwargs):
        compile_called["called"] = True
        return net

    monkeypatch.setattr(torch, "compile", _fake_compile)

    model = _FakeModel()
    runner._apply_inference_optimizations(model, compile_model=True, device_id=0, slot=0, use_tensorrt=True)
    assert compile_called["called"] is True


@pytest.mark.unit
def test_plan_filename_encodes_channels_for_denoise():
    """1-channel denoise engines get a distinct cache key; 3-channel cpsam is unchanged."""
    pytest.importorskip("torch")
    from bfs2.segmentation.trt_compile import TRT_ENGINE_VERSION, _plan_filename

    v = TRT_ENGINE_VERSION
    # Default (cpsam, 3ch) carries no channel suffix.
    assert _plan_filename(64, 256, True) == f"cpsam_b64_256x256_bf16_v{v}.plan"
    # Denoise (1ch) is disambiguated so it cannot collide with a 3ch engine.
    assert _plan_filename(8, 224, True, "denoise_cyto3", 1) == f"denoise_cyto3_c1_b8_224x224_bf16_v{v}.plan"
    assert _plan_filename(8, 224, False, "denoise_cyto3", 1) == f"denoise_cyto3_c1_b8_224x224_fp16_v{v}.plan"


@pytest.mark.unit
def test_apply_tensorrt_returns_false_without_cache_dir(monkeypatch):
    """No cache dir and no resolvable Cellpose model dir → decline (return False)."""
    # Force the model-dir fallback to be unavailable so the result is
    # deterministic regardless of whether cellpose is installed in the env.
    monkeypatch.setattr(runner, "_resolve_denoise_trt_cache_dir", lambda _name: None)
    model = _FakeModel()
    original_net = model.net
    ok = runner._apply_tensorrt(
        model,
        device_id=0,
        slot=0,
        cache_dir=None,
        model_name="denoise_cyto3",
        use_bfloat16=False,
        batch_size=8,
        bsize=224,
    )
    assert ok is False
    assert model.net is original_net  # net untouched


@pytest.mark.unit
def test_resolve_denoise_trt_cache_dir_uses_cellpose_model_dir(monkeypatch, tmp_path):
    """Cache dir derives as <cellpose MODEL_DIR>/<model>_trt."""
    fake_models = types.ModuleType("cellpose.models")
    fake_models.MODEL_DIR = tmp_path
    fake_cellpose = types.ModuleType("cellpose")
    fake_cellpose.models = fake_models
    monkeypatch.setitem(sys.modules, "cellpose", fake_cellpose)
    monkeypatch.setitem(sys.modules, "cellpose.models", fake_models)

    result = runner._resolve_denoise_trt_cache_dir("denoise_cyto3")
    assert result == tmp_path / "denoise_cyto3_trt"


@pytest.mark.unit
def test_resolve_denoise_trt_cache_dir_returns_none_when_cellpose_missing(monkeypatch):
    """When cellpose can't be imported, the resolver returns None (graceful decline)."""
    # Mapping a module name to None in sys.modules makes `import` raise ImportError.
    monkeypatch.setitem(sys.modules, "cellpose", None)
    monkeypatch.setitem(sys.modules, "cellpose.models", None)
    assert runner._resolve_denoise_trt_cache_dir("denoise_cyto3") is None


@pytest.mark.unit
def test_tensorrt_priority_short_circuits_torch_compile(monkeypatch):
    """When TensorRT succeeds, torch.compile must not run even if compile_model=True."""
    # Fake a successful TRT swap; it returns True without importing torch.
    monkeypatch.setattr(runner, "_apply_tensorrt", lambda *a, **k: True)

    model = _FakeModel()
    sentinel_net = model.net
    runner._apply_inference_optimizations(
        model,
        compile_model=True,
        device_id=0,
        slot=0,
        use_tensorrt=True,
    )
    # TRT path returned early; net was not replaced by torch.compile.
    assert model.net is sentinel_net


@pytest.mark.unit
def test_tensorrt_failure_falls_through_to_eager_when_compile_disabled(monkeypatch):
    """If TRT declines and compile_model=False, the model is left eager (no torch import)."""
    monkeypatch.setattr(runner, "_apply_tensorrt", lambda *a, **k: False)

    model = _FakeModel()
    original_net = model.net
    runner._apply_inference_optimizations(
        model,
        compile_model=False,
        device_id=0,
        slot=0,
        use_tensorrt=True,
    )
    assert model.net is original_net


@pytest.mark.unit
def test_optimizations_noop_when_model_has_no_net():
    """A model without a .net attribute is handled gracefully (no crash)."""

    class _NoNet:
        net = None

    runner._apply_inference_optimizations(_NoNet(), compile_model=True, device_id=0, slot=0)


@pytest.mark.unit
def test_pipelined_saver_enforces_max_pending(monkeypatch):
    """Saver should block submitters when pending writes reach the cap."""

    def slow_imwrite(*args, **kwargs):
        time.sleep(0.15)

    monkeypatch.setattr(runner, "imwrite", slow_imwrite)

    saver = runner.PipelinedSaver(max_pending=1)
    arr = np.zeros((4, 4), dtype=np.uint16)
    try:
        t0 = time.perf_counter()
        saver.save_async("first.tif", arr)
        saver.save_async("second.tif", arr)  # must wait for first write to finish
        elapsed = time.perf_counter() - t0
        assert elapsed >= 0.14
    finally:
        saver.shutdown()


@pytest.mark.unit
def test_pipelined_saver_releases_permit_on_submit_failure(monkeypatch):
    """If executor.submit() raises, the acquired semaphore permit must be released
    so later save_async() calls do not block forever on a leaked permit."""

    saver = runner.PipelinedSaver(max_pending=1)
    arr = np.zeros((4, 4), dtype=np.uint16)

    class _BrokenExecutor:
        def submit(self, *args, **kwargs):
            raise RuntimeError("executor shutdown")

    saver.executor = _BrokenExecutor()  # type: ignore[assignment]

    try:
        with pytest.raises(RuntimeError, match="executor shutdown"):
            saver.save_async("fail1.tif", arr)
        # If the permit leaked, this second call (with max_pending=1) would block
        # indefinitely. The fact that it returns proves the permit was released.
        with pytest.raises(RuntimeError, match="executor shutdown"):
            saver.save_async("fail2.tif", arr)
    finally:
        # Don't call shutdown() — we've replaced .executor with a stub.
        pass


@pytest.mark.unit
def test_pipelined_saver_surfaces_async_write_errors(monkeypatch):
    """Write failures should be counted by wait_all() without raising."""

    def broken_imwrite(*args, **kwargs):
        raise RuntimeError("write failed")

    monkeypatch.setattr(runner, "imwrite", broken_imwrite)

    saver = runner.PipelinedSaver(max_pending=1)
    arr = np.zeros((4, 4), dtype=np.uint16)

    try:
        saver.save_async("broken.tif", arr)
        errors = saver.wait_all()
        assert errors == 1
    finally:
        saver.executor.shutdown(wait=True)


@pytest.mark.unit
def test_threaded_denoiser_caps_pending_saves():
    """Threaded denoiser should keep saver backlog small on high worker counts."""

    class DummyModel:
        pass

    denoiser = runner.ThreadedDenoiser(model=DummyModel(), max_workers=16, use_gpu=False)
    try:
        # Verify the save queue is bounded (capped at 128).
        assert denoiser.saver.max_pending <= 128
    finally:
        denoiser.shutdown()


@pytest.mark.unit
def test_threaded_denoiser_sizes_pool_from_max_inflight():
    """When max_inflight is given, the load pool grows to that depth so the
    extra threads act as a prefetch buffer (not capped to gpu_capacity + 2)."""

    class DummyModel:
        pass

    # Single slot, but request 6 in-flight → pool should be 6 (5 prefetch).
    denoiser = runner.ThreadedDenoiser(model=DummyModel(), max_workers=2, use_gpu=False, max_inflight=6)
    try:
        assert denoiser.max_workers == 6
    finally:
        denoiser.shutdown()


@pytest.mark.unit
def test_threaded_denoiser_max_inflight_bounded_by_pool_cap():
    """A very deep max_inflight request is clamped to the prefetch pool cap so
    host RAM stays bounded (each in-flight task holds a full Z-stack)."""

    class DummyModel:
        pass

    denoiser = runner.ThreadedDenoiser(model=DummyModel(), max_workers=2, use_gpu=False, max_inflight=1000)
    try:
        assert denoiser.max_workers == runner._PREFETCH_POOL_CAP
    finally:
        denoiser.shutdown()


@pytest.mark.unit
def test_resolve_target_inflight_explicit_wins():
    """An explicit max_inflight is used, floored at the slot count."""
    assert runner._resolve_target_inflight(n_slots=2, max_workers=4, max_inflight=10) == 10
    assert runner._resolve_target_inflight(n_slots=4, max_workers=4, max_inflight=1) == 4


@pytest.mark.unit
def test_resolve_target_inflight_auto_uses_slots_plus_prefetch():
    """Auto (no max_inflight) = slots + 4 prefetch when gpu_workers is small."""
    assert runner._resolve_target_inflight(n_slots=2, max_workers=2, max_inflight=0) == 6
    assert runner._resolve_target_inflight(n_slots=1, max_workers=1, max_inflight=None) == 5


@pytest.mark.unit
def test_resolve_target_inflight_honors_gpu_workers_floor():
    """gpu_workers (max_workers) is a floor on the auto in-flight depth."""
    assert runner._resolve_target_inflight(n_slots=2, max_workers=8, max_inflight=0) == 8


@pytest.mark.unit
def test_resolve_target_inflight_capped_at_128():
    """The resolved depth is capped at 128 (pool further bounded at construction)."""
    assert runner._resolve_target_inflight(n_slots=2, max_workers=4, max_inflight=1000) == 128


@pytest.mark.unit
def test_threaded_denoiser_default_pool_without_max_inflight():
    """Without max_inflight, the pool keeps the conservative gpu_capacity + 2
    sizing (no behavior change for callers that don't request prefetch depth)."""

    class DummyModel:
        pass

    # 1 slot, gpu_capacity=1 → effective = min(8, 1 + 2) = 3.
    denoiser = runner.ThreadedDenoiser(model=DummyModel(), max_workers=8, use_gpu=False)
    try:
        assert denoiser.max_workers == 3
    finally:
        denoiser.shutdown()


@pytest.mark.unit
def test_threaded_denoiser_lazy_loads_tiff_from_input_path(tmp_path, monkeypatch):
    """Worker should load TIFF lazily when task volume is not preloaded."""

    monkeypatch.setattr(runner, "imwrite", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        runner,
        "imread",
        lambda *_args, **_kwargs: np.ones((4, 8, 8), dtype=np.uint16),
    )

    class DummyModel:
        def eval(self, x, **kwargs):
            return x.astype(np.float32, copy=False)

    denoiser = runner.ThreadedDenoiser(model=DummyModel(), max_workers=2, use_gpu=False)
    try:
        task = runner.DenoiseTask(
            t_idx=1,
            channel=0,
            vol=None,
            input_path=tmp_path / "fake.tif",
            output_path=tmp_path / "out.tif",
            rescale_params={"raw_max": 100.0, "out_min": 0.0, "out_max": 1.0},
        )
        result = denoiser.process_task(
            task=task,
            mode="constant",
            eval_mode="3d",
        )
        assert result == 1
    finally:
        denoiser.shutdown()


@pytest.mark.unit
def test_pipelined_saver_shutdown_returns_failure_count(monkeypatch):
    """Test that PipelinedSaver.shutdown() returns the number of failed writes."""

    def broken_imwrite(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(runner, "imwrite", broken_imwrite)

    saver = runner.PipelinedSaver(max_pending=2)
    import numpy as np

    arr = np.zeros((4, 4), dtype=np.uint16)
    saver.save_async("a.tif", arr)
    errors = saver.shutdown()
    assert errors == 1


@pytest.mark.unit
def test_pipelined_saver_shutdown_returns_zero_on_success(monkeypatch):
    """Test that PipelinedSaver.shutdown() returns 0 when all writes succeed."""
    monkeypatch.setattr(runner, "imwrite", lambda *a, **kw: None)

    saver = runner.PipelinedSaver(max_pending=2)
    import numpy as np

    arr = np.zeros((4, 4), dtype=np.uint16)
    saver.save_async("good.tif", arr)
    errors = saver.shutdown()
    assert errors == 0


@pytest.mark.unit
def test_fast_exit_calls_os_exit_and_flushes_streams(monkeypatch):
    """_fast_exit must flush stdout/stderr, best-effort CUDA cleanup, then os._exit —
    this bypasses PyTorch/CUDA destructor chains that hang on some driver stacks."""
    import os
    import sys

    exit_calls: list[int] = []
    stdout_flushed = {"n": 0}
    stderr_flushed = {"n": 0}

    def fake_exit(code):
        exit_calls.append(code)

    class _Stream:
        def __init__(self, counter):
            self._counter = counter

        def flush(self):
            self._counter["n"] += 1

    monkeypatch.setattr(os, "_exit", fake_exit)
    monkeypatch.setattr(sys, "stdout", _Stream(stdout_flushed))
    monkeypatch.setattr(sys, "stderr", _Stream(stderr_flushed))

    runner._fast_exit(0)

    assert exit_calls == [0]
    assert stdout_flushed["n"] == 1
    assert stderr_flushed["n"] == 1


@pytest.mark.unit
def test_fast_exit_passes_through_nonzero_code(monkeypatch):
    """_fast_exit(1) must propagate the requested exit code."""
    import os

    exit_calls: list[int] = []
    monkeypatch.setattr(os, "_exit", lambda code: exit_calls.append(code))

    runner._fast_exit(1)

    assert exit_calls == [1]


# ---------------------------------------------------------------------------
# Float-stats accumulator + final computation
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_accumulate_for_stats_appends_whole_array_under_cap():
    """Below the byte cap, the full array is kept (not subsampled)."""
    flats: list[np.ndarray] = []
    arr = np.arange(100, dtype=np.float32)
    total, seen = runner._accumulate_for_stats(flats, 0, arr, 0, cap=10_000)
    assert len(flats) == 1
    assert flats[0].size == 100
    assert flats[0].dtype == np.float32
    assert total == arr.nbytes
    assert seen == 1


@pytest.mark.unit
def test_accumulate_for_stats_converts_non_float32_input():
    """Input arrays of other dtypes are converted to float32 in the buffer."""
    flats: list[np.ndarray] = []
    arr = np.arange(50, dtype=np.uint16)
    runner._accumulate_for_stats(flats, 0, arr, 0, cap=10_000)
    assert flats[0].dtype == np.float32
    assert flats[0].size == 50


@pytest.mark.unit
def test_accumulate_for_stats_random_samples_to_per_volume_budget():
    """Each volume is uniformly random-subsampled to the per-volume ceiling
    (not strided) before storage."""
    flats: list[np.ndarray] = []
    arr = np.arange(1000, dtype=np.float32)
    runner._accumulate_for_stats(flats, 0, arr, 0, per_volume_values=100)
    assert len(flats) == 1
    assert flats[0].size == 100
    # Subsample preserves values from the original (no synthesis)
    assert np.isin(flats[0], arr).all()


@pytest.mark.unit
def test_accumulate_for_stats_reservoir_bounds_buffer_without_rebalancing():
    """Once the byte cap is reached the buffer stops growing and stored samples
    are NOT re-subsampled on every call — reservoir replacement is O(1) per
    volume, so a long timelapse can't blow up into O(n^2) work."""
    flats: list[np.ndarray] = []
    seen = 0
    total = 0
    # per_volume = 50 values (200 bytes); cap = 600 bytes → 3 slots.
    for i in range(50):
        arr = np.arange(i * 1000, i * 1000 + 50, dtype=np.float32)
        total, seen = runner._accumulate_for_stats(flats, total, arr, seen, cap=600, per_volume_values=50)

    assert seen == 50
    # Buffer bounded regardless of how many volumes streamed through.
    assert len(flats) == 3
    assert total <= 600
    assert sum(int(a.nbytes) for a in flats) <= 600
    # Stored samples are whole per-volume subsamples, never re-diced.
    assert all(a.size == 50 for a in flats)


@pytest.mark.unit
def test_accumulate_for_stats_reservoir_replaces_from_all_volumes():
    """Reservoir replacement can retain samples from volumes seen after the
    buffer filled (not just the first ones that filled it)."""
    rng_volumes = 200
    # Force a deterministic-ish check: with many volumes and a tiny buffer, the
    # retained set should include values from beyond the first 3 volumes.
    flats: list[np.ndarray] = []
    seen = 0
    total = 0
    for i in range(rng_volumes):
        arr = np.full(50, float(i), dtype=np.float32)  # each volume = its index
        total, seen = runner._accumulate_for_stats(flats, total, arr, seen, cap=600, per_volume_values=50)
    retained_volume_ids = {float(a[0]) for a in flats}
    # Astronomically unlikely to still be exactly {0,1,2} after 200 volumes.
    assert retained_volume_ids != {0.0, 1.0, 2.0}


@pytest.mark.unit
def test_compute_float_stats_from_flats_empty_returns_none():
    """Empty buffer → no stats."""
    assert runner._compute_float_stats_from_flats([], ch=0, mins=[], maxs=[]) is None


@pytest.mark.unit
def test_compute_float_stats_from_flats_single_array_basic_fields():
    """Stats dict carries the expected schema and 2048-bin histogram."""
    rng = np.random.default_rng(seed=42)
    arr = rng.normal(loc=0.5, scale=0.1, size=10_000).astype(np.float32)
    stats = runner._compute_float_stats_from_flats([arr], ch=1, mins=[], maxs=[])

    assert stats is not None
    assert stats["channel"] == 1
    assert stats["samples_used"] == 10_000
    # P50 close to the loc of the normal distribution
    assert abs(stats["p50"] - 0.5) < 0.02
    # Histogram has the expected resolution
    assert len(stats["histogram"]["counts"]) == 2048
    assert len(stats["histogram"]["bin_edges"]) == 2049
    assert len(stats["histogram"]["bin_centers"]) == 2048
    # Trim metadata included
    assert stats["trim_hi_percentile"] == 99.99
    assert stats["samples_trimmed"] >= 0


@pytest.mark.unit
def test_compute_float_stats_from_flats_external_min_max_used():
    """When the caller passes per-timepoint min/max, those win over the
    concatenated-buffer extremes (the buffer may be a random subsample)."""
    arr = np.zeros(100, dtype=np.float32)  # buffer min/max would both be 0
    stats = runner._compute_float_stats_from_flats([arr], ch=0, mins=[-3.0], maxs=[7.0])
    assert stats is not None
    assert stats["min"] == -3.0
    assert stats["max"] == 7.0


@pytest.mark.unit
def test_compute_float_stats_from_flats_trims_top_outliers():
    """A single huge outlier should not pull the p99/p99.9 of the displayed
    distribution; the P99.99 trim drops it and reports samples_trimmed > 0."""
    base = np.full(10_000, 0.5, dtype=np.float32)
    base[-1] = 1_000.0  # hot pixel
    stats = runner._compute_float_stats_from_flats([base], ch=0, mins=[], maxs=[])
    assert stats is not None
    # The outlier sat above the P99.99 threshold and got cut from the histogram pass
    assert stats["samples_trimmed"] >= 1
    # p99.9 should reflect the bulk distribution, not the outlier
    assert stats["p99.9"] < 10.0


@pytest.mark.unit
def test_compute_float_stats_from_flats_concatenates_multiple_arrays():
    """Multiple flats are concatenated before percentile/histogram computation."""
    flats = [
        np.full(1000, 0.1, dtype=np.float32),
        np.full(1000, 0.9, dtype=np.float32),
    ]
    stats = runner._compute_float_stats_from_flats(flats, ch=0, mins=[], maxs=[])
    assert stats is not None
    assert stats["samples_used"] == 2000
    # Bimodal distribution → median sits between the two peaks
    assert 0.1 <= stats["p50"] <= 0.9


# ---------------------------------------------------------------------------
# Float-stats bounded-memory subsampling (the 170-180GB RAM blowup fix)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_subsample_flat_returns_whole_below_ceiling():
    """Arrays at/under the ceiling are returned in full (as contiguous float32)."""
    rng = np.random.default_rng(0)
    arr = np.arange(100, dtype=np.float32)
    out = runner._subsample_flat(arr, max_values=1000, rng=rng)
    assert out.size == 100
    assert out.dtype == np.float32
    assert np.array_equal(np.sort(out), arr)


@pytest.mark.unit
def test_subsample_flat_caps_large_array_without_full_copy():
    """Arrays above the ceiling are reduced to exactly max_values, sampled from
    the original (so no full-resolution copy is retained)."""
    rng = np.random.default_rng(0)
    arr = np.arange(1_000_000, dtype=np.float32)
    out = runner._subsample_flat(arr, max_values=10_000, rng=rng)
    assert out.size == 10_000
    assert out.dtype == np.float32
    assert np.isin(out, arr).all()


@pytest.mark.unit
def test_accumulate_for_stats_subsamples_at_intake_no_full_volume_retained():
    """A volume far larger than the per-volume ceiling is subsampled BEFORE
    storage, so the buffer never holds a full-resolution copy."""
    flats: list[np.ndarray] = []
    big = np.arange(2_000_000, dtype=np.float32)
    # Huge byte cap so the reservoir path is NOT what bounds memory — the
    # per-volume intake ceiling must do it on its own.
    runner._accumulate_for_stats(flats, 0, big, 0, cap=10 * 1024**3, per_volume_values=50_000)
    assert len(flats) == 1
    assert flats[0].size == 50_000  # not 2,000,000
    assert flats[0].dtype == np.float32


@pytest.mark.unit
def test_accumulate_for_stats_stays_bounded_across_many_volumes():
    """Feeding many large volumes keeps the retained buffer bounded by the cap,
    regardless of how many timepoints arrive."""
    flats: list[np.ndarray] = []
    total_bytes = 0
    seen = 0
    cap = 1_000_000  # bytes
    per_volume_values = 100_000
    for i in range(50):
        vol = np.full(500_000, float(i), dtype=np.float32)
        total_bytes, seen = runner._accumulate_for_stats(
            flats, total_bytes, vol, seen, cap=cap, per_volume_values=per_volume_values
        )
        assert total_bytes <= cap
        # No single stored sample exceeds the per-volume ceiling either.
        assert all(a.size <= per_volume_values for a in flats)
    assert seen == 50


@pytest.mark.unit
def test_accumulate_for_stats_subsample_preserves_distribution():
    """Subsampled stats track the true percentiles within a small tolerance."""
    rng = np.random.default_rng(42)
    data = rng.normal(loc=0.5, scale=0.1, size=4_000_000).astype(np.float32)
    flats: list[np.ndarray] = []
    runner._accumulate_for_stats(flats, 0, data, 0, cap=10 * 1024**3, per_volume_values=200_000)
    stats = runner._compute_float_stats_from_flats(flats, ch=0, mins=[float(data.min())], maxs=[float(data.max())])
    assert stats is not None
    assert abs(stats["p50"] - float(np.percentile(data, 50))) < 0.01
    assert stats["min"] == float(data.min())
    assert stats["max"] == float(data.max())


# ---------------------------------------------------------------------------
# ThreadedDenoiser float-stats integration (no GPU, no model.eval)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_threaded_denoiser_update_float_stats_accumulates_per_channel():
    """_update_float_stats should append each volume into the per-channel
    buffer and track running min/max across calls."""

    class DummyModel:
        pass

    denoiser = runner.ThreadedDenoiser(model=DummyModel(), max_workers=2, use_gpu=False)
    try:
        vol_a = np.full((4, 8, 8), 0.2, dtype=np.float32)
        vol_b = np.full((4, 8, 8), 0.8, dtype=np.float32)

        denoiser._update_float_stats(ch=1, out=vol_a)
        denoiser._update_float_stats(ch=1, out=vol_b)

        entry = denoiser.channel_float_stats[1]
        assert len(entry["flats"]) == 2
        # Compare with approx — float32 round-trip introduces ~1e-8 noise
        assert entry["mins"] == pytest.approx([0.2, 0.8], abs=1e-6)
        assert entry["maxs"] == pytest.approx([0.2, 0.8], abs=1e-6)
        assert entry["bytes"] == vol_a.nbytes + vol_b.nbytes
    finally:
        denoiser.shutdown()


@pytest.mark.unit
def test_threaded_denoiser_update_float_stats_separates_channels():
    """Different channels keep separate buffers."""

    class DummyModel:
        pass

    denoiser = runner.ThreadedDenoiser(model=DummyModel(), max_workers=2, use_gpu=False)
    try:
        denoiser._update_float_stats(ch=0, out=np.zeros((2, 4, 4), dtype=np.float32))
        denoiser._update_float_stats(ch=1, out=np.ones((2, 4, 4), dtype=np.float32))

        assert set(denoiser.channel_float_stats.keys()) == {0, 1}
        assert denoiser.channel_float_stats[0]["maxs"] == [0.0]
        assert denoiser.channel_float_stats[1]["mins"] == [1.0]
    finally:
        denoiser.shutdown()


@pytest.mark.unit
def test_threaded_denoiser_get_float_stats_emits_per_channel_dicts():
    """get_float_stats should run _compute_float_stats_from_flats once per
    channel and return a dict keyed by channel id with the full stats schema."""

    class DummyModel:
        pass

    denoiser = runner.ThreadedDenoiser(model=DummyModel(), max_workers=2, use_gpu=False)
    try:
        rng = np.random.default_rng(seed=3)
        denoiser._update_float_stats(ch=1, out=rng.normal(loc=0.3, scale=0.05, size=(4, 32, 32)).astype(np.float32))

        all_stats = denoiser.get_float_stats()
        assert 1 in all_stats
        assert all_stats[1]["channel"] == 1
        # Min/max come from the running per-volume extrema (not the trimmed pass)
        assert all_stats[1]["min"] == pytest.approx(float(denoiser.channel_float_stats[1]["mins"][0]))
        assert all_stats[1]["max"] == pytest.approx(float(denoiser.channel_float_stats[1]["maxs"][0]))
        # Histogram has the documented 2048-bin resolution
        assert len(all_stats[1]["histogram"]["counts"]) == 2048
    finally:
        denoiser.shutdown()


@pytest.mark.unit
def test_threaded_denoiser_get_float_stats_empty_returns_empty_dict():
    """No accumulated data → empty result (caller can short-circuit save)."""

    class DummyModel:
        pass

    denoiser = runner.ThreadedDenoiser(model=DummyModel(), max_workers=2, use_gpu=False)
    try:
        assert denoiser.get_float_stats() == {}
    finally:
        denoiser.shutdown()


@pytest.mark.unit
def test_load_allowed_tasks_returns_none_when_path_is_none():
    """No --tasks_file → no filtering: iterator processes the full range."""
    assert runner._load_allowed_tasks(None) is None
    assert runner._load_allowed_tasks("") is None


@pytest.mark.unit
def test_load_allowed_tasks_parses_pairs_from_json_sidecar(tmp_path):
    """Happy path: orchestrator's [[ch, tp], ...] payload becomes a tuple set."""
    import json

    sidecar = tmp_path / "tasks.json"
    sidecar.write_text(json.dumps({"tasks": [[0, 50], [0, 300], [1, 200]]}))

    allowed = runner._load_allowed_tasks(str(sidecar))

    assert allowed == {(0, 50), (0, 300), (1, 200)}


@pytest.mark.unit
def test_load_allowed_tasks_returns_none_on_malformed_file(tmp_path, capsys):
    """Malformed JSON or missing file falls back to None (range-only mode) so
    a corrupt sidecar never aborts the run. The warning must include the
    underlying exception type so operators can see *why* the file was rejected
    (vs. silently falling back to the full range)."""
    bad = tmp_path / "bad.json"
    bad.write_text("not-json-{{")
    assert runner._load_allowed_tasks(str(bad)) is None

    missing = tmp_path / "does_not_exist.json"
    assert runner._load_allowed_tasks(str(missing)) is None

    out = capsys.readouterr().out
    # Both failures should have surfaced a [CP3 Runner] warning with an
    # exception class name (JSONDecodeError, FileNotFoundError, etc).
    assert out.count("[CP3 Runner] WARNING: failed to load tasks_file") == 2
    assert "JSONDecodeError" in out or "ValueError" in out
    assert "FileNotFoundError" in out


@pytest.mark.unit
def test_validate_denoise_channel_accepts_in_range():
    """P26: an in-range channel index is returned unchanged."""
    assert runner._validate_denoise_channel(0, 3) == 0
    assert runner._validate_denoise_channel(2, 3) == 2


@pytest.mark.unit
def test_validate_denoise_channel_raises_out_of_range():
    """P26: an out-of-range channel must raise (not silently remap to C0)."""
    with pytest.raises(ValueError, match="out of range"):
        runner._validate_denoise_channel(4, 3)
    with pytest.raises(ValueError, match="out of range"):
        runner._validate_denoise_channel(-1, 3)


@pytest.mark.unit
def test_set_scene_or_raise_success():
    """P27: a successful set_scene returns normally."""

    class _Bio:
        def __init__(self):
            self.scene = None

        def set_scene(self, idx):
            self.scene = idx

    bio = _Bio()
    runner._set_scene_or_raise(bio, 2)
    assert bio.scene == 2


@pytest.mark.unit
def test_set_scene_or_raise_fails_fast():
    """P27: a set_scene failure must raise (so a requested --scene is never
    silently ignored and processed on the wrong scene)."""

    class _Bio:
        def set_scene(self, idx):
            raise RuntimeError("no such scene")

    with pytest.raises(RuntimeError, match="Refusing to continue"):
        runner._set_scene_or_raise(_Bio(), 3)


@pytest.mark.unit
def test_load_allowed_tasks_empty_tasks_returns_empty_set(tmp_path):
    """A sidecar with `{"tasks": []}` is distinct from None: the runner WILL
    apply filtering and skip everything. Callers shouldn't write such files,
    but the helper must not crash if they do."""
    import json

    sidecar = tmp_path / "empty.json"
    sidecar.write_text(json.dumps({"tasks": []}))

    allowed = runner._load_allowed_tasks(str(sidecar))
    assert allowed == set()


# ---------------------------------------------------------------------------
# _fine_mode_below_p90 + _compute_float_stats_from_flats mode (label-free recast)
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_fine_mode_below_p90_finds_near_zero_background():
    """A clean channel whose background denoises to ~0 must report a near-zero
    mode, not a coarse-bin artifact well above it."""
    rng = np.random.RandomState(0)
    # dense near-zero background + a sparse bright signal tail
    bg = np.abs(rng.normal(0.0, 0.001, 200_000))
    sig = rng.uniform(0.2, 1.5, 5_000)
    mode = runner._fine_mode_below_p90(np.concatenate([bg, sig]))
    assert 0.0 <= mode < 0.02  # near the true ~0 background, not lifted to the signal


@pytest.mark.unit
def test_fine_mode_below_p90_finds_offset_background_lobe():
    """A channel whose modal background sits at a nonzero level (e.g. biliverdin)
    reports that level, not an edge artifact."""
    rng = np.random.RandomState(1)
    bg = rng.normal(0.03, 0.003, 200_000)  # modal background at ~0.03
    sig = rng.uniform(0.2, 1.5, 8_000)
    mode = runner._fine_mode_below_p90(np.concatenate([bg, sig]))
    assert 0.02 < mode < 0.04  # tracks the offset background peak


@pytest.mark.unit
def test_compute_float_stats_uses_fine_mode_and_reports_p99_99():
    """The sidecar stats carry the fine mode and an exact p99.99 for out_max."""
    rng = np.random.RandomState(2)
    flat = np.concatenate([np.abs(rng.normal(0.0, 0.001, 100_000)), rng.uniform(0.2, 1.0, 3_000)]).astype(np.float32)
    stats = runner._compute_float_stats_from_flats([flat], ch=0, mins=[0.0], maxs=[1.0])
    assert stats is not None
    assert 0.0 <= stats["mode"] < 0.02
    assert "p99.99" in stats and stats["p99.99"] >= stats["p99.9"]


# ---------------------------------------------------------------------------
# _median_per_slice_p99 (debris-robust raw_max base)
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_median_per_slice_p99_robust_to_bright_debris_slices():
    """A few apoptotic/mitotic bright-outlier slices must NOT move the median-per-slice-p99
    base (the whole reason it replaces the debris-inflated whole-volume p99.9)."""
    rng = np.random.default_rng(3)
    clean = rng.uniform(50, 150, size=(24, 40, 40)).astype(np.float32)
    debris = clean.copy()
    for zi in (0, 5, 23):  # sparse bright debris slices
        debris[zi] = 60000.0
    base_clean = runner._median_per_slice_p99(clean)
    base_debris = runner._median_per_slice_p99(debris)
    assert base_debris == pytest.approx(base_clean, rel=0.05)
    # sanity: a whole-volume p99.9 IS inflated by the same debris (contrast the robust base)
    assert float(np.percentile(debris, 99.9)) > 10 * float(np.percentile(clean, 99.9))


@pytest.mark.unit
def test_median_per_slice_p99_matches_manual_median_of_slice_p99s():
    """It is exactly the median over z of each slice's 99th percentile."""
    rng = np.random.default_rng(4)
    vol = rng.uniform(0, 1000, size=(10, 16, 16)).astype(np.float32)
    expected = float(np.median(np.percentile(vol, 99, axis=(1, 2))))
    assert runner._median_per_slice_p99(vol) == pytest.approx(expected)


@pytest.mark.unit
def test_median_per_slice_p99_z_stride_stays_representative():
    """A z-stride subsample stays close to the full-Z base on a smooth stack."""
    rng = np.random.default_rng(5)
    vol = rng.uniform(50, 150, size=(40, 24, 24)).astype(np.float32)
    full = runner._median_per_slice_p99(vol, z_stride=1)
    strided = runner._median_per_slice_p99(vol, z_stride=4)
    assert strided == pytest.approx(full, rel=0.1)


@pytest.mark.unit
def test_median_per_slice_p99_handles_2d_input():
    """A 2D (single-slice) input falls back to a flat p99 rather than raising."""
    rng = np.random.default_rng(6)
    plane = rng.uniform(0, 100, size=(32, 32)).astype(np.float32)
    assert runner._median_per_slice_p99(plane) == pytest.approx(float(np.percentile(plane, 99)))


@pytest.mark.unit
def test_interphase_masked_percentile_excludes_compact_bright_object():
    """out_max percentile drops to the interphase level when a compact very-bright object
    (apoptotic/mitotic) is masked; disabled (area_max<=0) returns the unmasked percentile."""
    pytest.importorskip("scipy")
    vol = np.zeros((4, 80, 80), dtype=np.float32)
    vol[:, 10:50, 10:50] = 1.0  # large dim interphase region (kept)
    vol[:, 60:66, 60:66] = 8.0  # small (36px) very-bright compact object (masked at area_max=80)
    unmasked, masked = runner._interphase_masked_percentile(vol, 99.99, bright_k=3.0, area_max=80)
    assert unmasked == pytest.approx(8.0, abs=0.5)
    assert masked == pytest.approx(1.0, abs=0.5)  # bright object removed -> interphase level


@pytest.mark.unit
def test_interphase_masked_percentile_area_max_zero_disables_masking():
    pytest.importorskip("scipy")
    vol = np.zeros((3, 40, 40), dtype=np.float32)
    vol[:, 5:20, 5:20] = 1.0
    vol[:, 30:33, 30:33] = 9.0
    unmasked, masked = runner._interphase_masked_percentile(vol, 99.99, bright_k=3.0, area_max=0)
    assert unmasked == masked  # no-op when disabled


@pytest.mark.unit
def test_interphase_masked_percentile_keeps_large_bright_object():
    """A LARGE bright object (bright interphase, not compact debris) exceeds area_max and is kept,
    so out_max is not lowered — guards against over-masking real interphase nuclei."""
    pytest.importorskip("scipy")
    vol = np.zeros((3, 80, 80), dtype=np.float32)
    vol[:, 10:70, 10:70] = 6.0  # 3600px bright object > area_max=80 -> kept
    unmasked, masked = runner._interphase_masked_percentile(vol, 99.99, bright_k=3.0, area_max=80)
    assert masked == pytest.approx(unmasked)


@pytest.mark.unit
def test_bg_noise_sigma_scales_with_background_spread():
    """_bg_noise_sigma is a robust (MAD-based) estimate of the background noise sigma; it grows with
    the background spread and is ~0 for a flat background."""
    rng = np.random.default_rng(0)
    flat = np.full((2, 100, 100), 0.05, dtype=np.float32)
    assert runner._bg_noise_sigma(flat, 0.05) == pytest.approx(0.0, abs=1e-6)
    noisy = (0.05 + rng.normal(0, 0.01, size=(2, 100, 100))).astype(np.float32)
    s = runner._bg_noise_sigma(noisy, 0.05)
    assert 0.002 < s < 0.02  # order of the injected 0.01 spread (one-sided MAD about the mode)


@pytest.mark.unit
def test_sweep_output_path_suffixes_denoise_step_dir():
    from pathlib import Path

    p = Path("/x/preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop/scene_S0/f_C1_T0001.tif")
    out = runner._sweep_output_path(p, 3)
    assert out.parent.parent.name == "BROffsetCorrected_AttenuationCorrected_Denoised_Crop_k3"
    assert out.parent.name == "scene_S0" and out.name == "f_C1_T0001.tif"


@pytest.mark.unit
def test_every_accumulate_for_stats_call_site_passes_seen_and_unpacks_two_values():
    """Every in-tree call of ``_accumulate_for_stats`` must pass ``seen`` and
    unpack the ``(bytes, seen)`` pair.

    The sequential (non-threaded) denoise path called it with three positional
    arguments and bound the 2-tuple return to a single name, which is a
    ``TypeError`` the moment the branch runs. The branch is currently
    unreachable (``--threaded`` is ``store_true`` with ``default=True`` and
    argparse rejects every false spelling), so only a static check can catch a
    regression here — a runtime test cannot reach the code.
    """
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(sys.modules[runner.__name__]))
    sig = inspect.signature(runner._accumulate_for_stats)
    required = [
        name
        for name, p in sig.parameters.items()
        if p.default is inspect.Parameter.empty and p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    ]

    call_sites = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_accumulate_for_stats"
    ]
    assert call_sites, "expected at least one call site to guard"

    for call in call_sites:
        supplied = {kw.arg for kw in call.keywords if kw.arg} | set(required[: len(call.args)])
        missing = [name for name in required if name not in supplied]
        assert not missing, f"line {call.lineno}: _accumulate_for_stats missing {missing}"

    # Each call's value must be unpacked into exactly two targets.
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        value = node.value
        if not (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == "_accumulate_for_stats"
        ):
            continue
        target = node.targets[0]
        assert isinstance(target, ast.Tuple) and len(target.elts) == 2, (
            f"line {node.lineno}: _accumulate_for_stats returns (bytes, seen); "
            "bind both, e.g. `ch_bytes, ch_seen = _accumulate_for_stats(...)`"
        )


@pytest.mark.unit
def test_denoise_volume_gpu_tiled_forwards_the_tile_size(monkeypatch):
    """The GPU tiler's tile edge must match the TRT engine's (--trt_bsize), not a hardcoded 224."""
    import bfs2.preprocessing.denoise_tiled_gpu as tiled

    seen = {}

    def fake_run_net(net, imgi, **kwargs):
        seen.update(kwargs)
        return imgi

    monkeypatch.setattr(tiled, "run_net_tiled_gpu", fake_run_net)
    model = types.SimpleNamespace(net=object(), device="cuda:0")
    vol = np.zeros((2, 8, 8), dtype=np.float32)

    out = runner._denoise_volume_gpu_tiled(model, vol, 4, 2, 256)

    assert seen["bsize"] == 256
    assert out.shape == vol.shape


@pytest.mark.unit
def test_threaded_denoiser_passes_the_trt_tile_size_to_the_gpu_tiler():
    import inspect

    assert runner.ThreadedDenoiser(model=object(), gpu_tiler_bsize=256, use_gpu=False).gpu_tiler_bsize == 256
    assert "self.gpu_tiler_bsize," in inspect.getsource(runner.ThreadedDenoiser._denoise_volume)
    assert "gpu_tiler_bsize=args.trt_bsize" in inspect.getsource(runner.main)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("tp_start", "tp_end", "expected"),
    [
        (0, 9, (0, 9)),  # a series staged from T0000: truthiness read this as "no filter"
        (0, 0, (0, 0)),
        (5, 10, (5, 10)),
        (None, None, None),  # the parent forwards no flags when no range was requested
    ],
)
def test_requested_tp_range_tells_a_t0000_window_from_no_range(tp_start, tp_end, expected):
    assert runner.requested_tp_range(tp_start, tp_end) == expected


@pytest.mark.unit
def test_main_reads_the_window_through_requested_tp_range():
    import inspect

    assert "tp_range = requested_tp_range(args.tp_start, args.tp_end)" in inspect.getsource(runner.main)


@pytest.mark.unit
def test_denoise_volume_gpu_tiled_puts_repo_root_on_sys_path_before_import(monkeypatch):
    """The runner is spawned as a bare script in the CP3 env, where `bfs2` is not
    installed and sys.path[0] is the runner's own directory. `--gpu_tiler` without
    `--use_tensorrt` then reached `from bfs2.preprocessing.denoise_tiled_gpu import`
    with no repo root on sys.path; the ModuleNotFoundError was caught by
    process_task and the timepoint silently produced no output."""
    from pathlib import Path

    repo_root = str(Path(runner.__file__).resolve().parents[2])
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != repo_root])

    class _ReachedNet(Exception):
        pass

    class _Model:
        @property
        def net(self):
            raise _ReachedNet

    with pytest.raises(_ReachedNet):
        runner._denoise_volume_gpu_tiled(_Model(), np.zeros((1, 4, 4), dtype=np.float32), 1, 1)
    assert repo_root in sys.path


@pytest.mark.unit
def test_resolve_denoise_trt_cache_dir_prefers_bfs2_trt_cache_dir(monkeypatch, tmp_path):
    """The container's models folder is mounted read-only, so the engine must go to the shared cache."""
    fake_models = types.ModuleType("cellpose.models")
    fake_models.MODEL_DIR = tmp_path / "read_only_models"
    fake_cellpose = types.ModuleType("cellpose")
    fake_cellpose.models = fake_models
    monkeypatch.setitem(sys.modules, "cellpose", fake_cellpose)
    monkeypatch.setitem(sys.modules, "cellpose.models", fake_models)
    monkeypatch.setenv("BFS2_TRT_CACHE_DIR", str(tmp_path / "trt"))

    assert runner._resolve_denoise_trt_cache_dir("denoise_cyto3") == tmp_path / "trt" / "denoise"
