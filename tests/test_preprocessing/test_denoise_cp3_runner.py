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
