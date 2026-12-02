"""The feature queues' multiprocessing.Manager must be shut down even when the run raises.

Both queues created ``mp.Manager()`` and never shut it down. On a normal return that
went unnoticed -- the Manager's own finalizer stops its server process when the
function's locals are freed -- but a raise keeps the frame alive through the
traceback, so the Manager's server process outlived the run for as long as anything
held the exception (a failed background job keeps its exception to report it).

A CPU-only run must not start a Manager at all. Only GPU tasks acquire its semaphores,
yet both queues started one unconditionally, and starting one spawns a server process
and waits -- with no timeout -- for it to report back. On the Windows CI runner that wait
intermittently never returned: faulthandler caught the 45-minute hangs of 2026-09-27 in
``BaseManager.start``, reached from a CPU feature test.
"""

import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("pandas")


class _RecordingManager:
    """Stands in for ``mp.Manager()`` and records whether it was shut down."""

    def __init__(self):
        self.shut_down = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.shutdown()
        return False

    def shutdown(self):
        self.shut_down = True

    def BoundedSemaphore(self, value=1):  # noqa: N802 -- mirrors the Manager API
        return threading.BoundedSemaphore(value)


class _PoolThatBreaks:
    """A process pool that fails as it starts, like a pool whose workers die at spawn."""

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        raise RuntimeError("process pool broke")

    def __exit__(self, *exc):
        return False


def _task(*, gpu: bool) -> tuple:
    """One flat-queue task; field 9 is the task's gpu flag."""
    return ("S0", 0, "nuclei", 0, 7, {}, {}, [0], [], gpu, 1, False, "nuclei", 1.0, 1.0, 1.0, "")


def _feature_args(tmp_path, *, gpu: str, gpu_slots: int) -> SimpleNamespace:
    masks = tmp_path / "masks"
    masks.mkdir(exist_ok=True)
    return SimpleNamespace(
        channels="0",
        gpu_metrics="voxels",
        gpu=gpu,
        require_gpu=False,
        raw=str(tmp_path / "raw"),
        raw_pattern="*.tif",
        norm=None,
        p_low=1.0,
        p_high=99.0,
        masks=str(masks),
        mask_pattern="*.tif",
        t_start=0,
        t_stop=0,
        out=str(tmp_path / "features.csv"),
        append=False,
        workers=1,
        mem_budget_gb=None,
        prefetch=None,
        gpu_devices=None,
        gpu_device=0,
        gpu_slots=gpu_slots,
    )


def _cupy_found(monkeypatch, found: bool) -> None:
    """Pin run_feature_extraction's CuPy probe (a local find_spec call), either way."""
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **k: (object() if found else None) if name == "cupy" else real(name, *a, **k),
    )


@pytest.fixture
def recorded_manager(monkeypatch):
    import bfs2.features.batch_processor as bp

    made: list[_RecordingManager] = []

    def _make():
        manager = _RecordingManager()
        made.append(manager)
        return manager

    monkeypatch.setattr(bp.mp, "Manager", _make)
    monkeypatch.setattr(bp, "ProcessPoolExecutor", _PoolThatBreaks)
    return made


@pytest.mark.unit
def test_flat_queue_shuts_the_manager_down_when_the_pool_raises(monkeypatch, recorded_manager):
    """Test _run_gpu_features_flat releases its Manager on the exception path."""
    import bfs2.features.batch_processor as bp

    monkeypatch.setattr(bp, "estimate_tp_bytes", lambda *a, **k: 1024)
    monkeypatch.setattr(bp, "is_stop_requested", lambda *a, **k: False)
    task = _task(gpu=True)

    with pytest.raises(RuntimeError, match="process pool broke"):
        bp._run_gpu_features_flat(
            tasks=[task], gpu_devices=[0], gpu_slots_per_device=1, workers=1, prefetch=1, mem_budget_gb=1.0
        )

    assert len(recorded_manager) == 1
    assert recorded_manager[0].shut_down, "the Manager outlived a run that raised"


@pytest.mark.unit
def test_timepoint_queue_shuts_the_manager_down_when_the_pool_raises(monkeypatch, tmp_path, recorded_manager):
    """Test run_feature_extraction releases its Manager on the exception path."""
    import bfs2.features.batch_processor as bp

    _cupy_found(monkeypatch, True)
    args = _feature_args(tmp_path, gpu="auto", gpu_slots=1)

    with pytest.raises(RuntimeError, match="process pool broke"):
        bp.run_feature_extraction(args)

    assert len(recorded_manager) == 1
    assert recorded_manager[0].shut_down, "the Manager outlived a run that raised"


@pytest.mark.unit
def test_flat_queue_starts_no_manager_when_no_task_uses_the_gpu(monkeypatch, recorded_manager):
    """Test a CPU-only flat run never starts a Manager, even with slots configured.

    The pipeline passes a device list and two slots whenever the use_gpu parameter is
    set, CuPy or not -- exactly what CI does -- so slots alone must not start one.
    """
    import bfs2.features.batch_processor as bp

    monkeypatch.setattr(bp, "estimate_tp_bytes", lambda *a, **k: 1024)
    monkeypatch.setattr(bp, "is_stop_requested", lambda *a, **k: False)

    with pytest.raises(RuntimeError, match="process pool broke"):
        bp._run_gpu_features_flat(
            tasks=[_task(gpu=False)], gpu_devices=[0], gpu_slots_per_device=2, workers=1, prefetch=1, mem_budget_gb=1.0
        )

    assert recorded_manager == [], "a CPU-only run started a Manager server process"


@pytest.mark.unit
def test_timepoint_queue_starts_no_manager_on_a_cpu_run(monkeypatch, tmp_path, recorded_manager):
    """Test run_feature_extraction without a GPU never starts a Manager."""
    import bfs2.features.batch_processor as bp

    _cupy_found(monkeypatch, False)
    args = _feature_args(tmp_path, gpu="auto", gpu_slots=2)

    with pytest.raises(RuntimeError, match="process pool broke"):
        bp.run_feature_extraction(args)

    assert recorded_manager == [], "a CPU-only run started a Manager server process"
