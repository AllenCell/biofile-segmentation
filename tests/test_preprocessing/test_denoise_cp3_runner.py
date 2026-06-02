"""Unit tests for CP3 denoise runner concurrency guards."""

import time

import numpy as np
import pytest

from bfs2.preprocessing import denoise_cp3_runner as runner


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
        # max_workers=16 → io_headroom=8 → effective=24 → pending=min(128, 24*4)=96
        # Verify the save queue is bounded (capped at 128).
        assert denoiser.saver.max_pending <= 128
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
            black_offset=0,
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
    total = runner._accumulate_for_stats(flats, 0, arr, cap=10_000)
    assert len(flats) == 1
    assert flats[0].size == 100
    assert flats[0].dtype == np.float32
    assert total == arr.nbytes


@pytest.mark.unit
def test_accumulate_for_stats_converts_non_float32_input():
    """Input arrays of other dtypes are converted to float32 in the buffer."""
    flats: list[np.ndarray] = []
    arr = np.arange(50, dtype=np.uint16)
    runner._accumulate_for_stats(flats, 0, arr, cap=10_000)
    assert flats[0].dtype == np.float32
    assert flats[0].size == 50


@pytest.mark.unit
def test_accumulate_for_stats_random_samples_when_cap_partial():
    """When the new array exceeds the cap, it's uniformly random-subsampled
    to the per-volume budget (not strided)."""
    flats: list[np.ndarray] = []
    arr = np.arange(1000, dtype=np.float32)
    # cap = 400 bytes = 100 float32 values; with 1 volume, per_volume = 100
    runner._accumulate_for_stats(flats, 0, arr, cap=400)
    assert len(flats) == 1
    assert flats[0].size == 100
    # Subsample preserves values from the original (no synthesis)
    assert np.isin(flats[0], arr).all()


@pytest.mark.unit
def test_accumulate_for_stats_rebalances_existing_volumes_when_cap_exceeded():
    """Once the cap is exceeded, every volume — including earlier ones —
    gets downsampled to an equal per-volume share. This is the reservoir
    fix for the prior 'first volumes hog the buffer' bias."""
    flats: list[np.ndarray] = []
    # Three volumes of 200 values each = 2400 bytes total. Cap = 1200 bytes
    # (300 float32 values total). Per-volume budget after rebalance = 100.
    for i in range(3):
        arr = np.arange(i * 1000, i * 1000 + 200, dtype=np.float32)
        runner._accumulate_for_stats(flats, sum(a.nbytes for a in flats), arr, cap=1200)

    assert len(flats) == 3
    # Every volume should now hold the same number of values (within ±1 due to
    # the per-volume budget arithmetic) so percentiles aren't biased toward
    # whichever volume was appended first.
    sizes = [a.size for a in flats]
    assert max(sizes) - min(sizes) <= 1
    # Each volume's samples should still come from its original disjoint range
    for i, arr in enumerate(flats):
        assert ((arr >= i * 1000) & (arr < i * 1000 + 200)).all()


@pytest.mark.unit
def test_compute_float_stats_from_flats_empty_returns_none():
    """Empty buffer → no stats."""
    assert runner._compute_float_stats_from_flats([], ch=0, mins=[], maxs=[]) is None


@pytest.mark.unit
def test_compute_float_stats_from_flats_single_array_basic_fields():
    """Stats dict carries the expected schema and 400-bin histogram."""
    rng = np.random.default_rng(seed=42)
    arr = rng.normal(loc=0.5, scale=0.1, size=10_000).astype(np.float32)
    stats = runner._compute_float_stats_from_flats([arr], ch=1, mins=[], maxs=[])

    assert stats is not None
    assert stats["channel"] == 1
    assert stats["samples_used"] == 10_000
    # P50 close to the loc of the normal distribution
    assert abs(stats["p50"] - 0.5) < 0.02
    # Histogram has the expected resolution
    assert len(stats["histogram"]["counts"]) == 400
    assert len(stats["histogram"]["bin_edges"]) == 401
    assert len(stats["histogram"]["bin_centers"]) == 400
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
        # Histogram has the documented 400-bin resolution
        assert len(all_stats[1]["histogram"]["counts"]) == 400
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
def test_load_allowed_tasks_empty_tasks_returns_empty_set(tmp_path):
    """A sidecar with `{"tasks": []}` is distinct from None: the runner WILL
    apply filtering and skip everything. Callers shouldn't write such files,
    but the helper must not crash if they do."""
    import json

    sidecar = tmp_path / "empty.json"
    sidecar.write_text(json.dumps({"tasks": []}))

    allowed = runner._load_allowed_tasks(str(sidecar))
    assert allowed == set()
