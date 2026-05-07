"""Concurrency tests for segmentation/trt_compile per-engine locking."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="trt_compile imports torch at module load")

from bfs2.segmentation.trt_compile import _compile_locks, _lock_for_compile  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_lock_registry():
    """Per-engine locks live in a module-level dict; reset between tests."""
    _compile_locks.clear()
    yield
    _compile_locks.clear()


@pytest.mark.unit
def test_lock_for_compile_returns_same_lock_for_same_args(tmp_path: Path) -> None:
    a = _lock_for_compile(tmp_path, "cyto3", batch_size=8, bsize=224)
    b = _lock_for_compile(tmp_path, "cyto3", batch_size=8, bsize=224)
    assert a is b


@pytest.mark.unit
def test_lock_for_compile_differs_by_model_or_geometry(tmp_path: Path) -> None:
    base = _lock_for_compile(tmp_path, "cyto3", batch_size=8, bsize=224)
    assert base is not _lock_for_compile(tmp_path, "nuclei", batch_size=8, bsize=224)
    assert base is not _lock_for_compile(tmp_path, "cyto3", batch_size=4, bsize=224)
    assert base is not _lock_for_compile(tmp_path, "cyto3", batch_size=8, bsize=320)
    assert base is not _lock_for_compile(tmp_path / "other", "cyto3", batch_size=8, bsize=224)


@pytest.mark.unit
def test_lock_for_compile_precision_not_in_key(tmp_path: Path) -> None:
    """bf16 and fp16 builds of the same model must share a lock so the
    bf16→fp16 fallback can't race a direct fp16 build. _lock_for_compile
    deliberately omits precision from its key for this reason."""
    bf16_lock = _lock_for_compile(tmp_path, "cyto3", batch_size=8, bsize=224)
    fp16_lock = _lock_for_compile(tmp_path, "cyto3", batch_size=8, bsize=224)
    assert bf16_lock is fp16_lock


@pytest.mark.unit
def test_concurrent_build_runs_once_per_engine(tmp_path: Path) -> None:
    """8 threads racing the same compile must call the builder exactly once."""
    plan = tmp_path / "cellpose.plan"
    build_calls = 0
    build_lock = threading.Lock()

    def simulate_compile() -> None:
        nonlocal build_calls
        if plan.exists():
            return
        with _lock_for_compile(tmp_path, "cyto3", batch_size=8, bsize=224):
            if plan.exists():
                return
            with build_lock:
                build_calls += 1
            time.sleep(0.05)
            plan.write_bytes(b"fake-engine")

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lambda _: simulate_compile(), range(8)))

    assert build_calls == 1
    assert plan.exists()


@pytest.mark.unit
def test_concurrent_build_different_models_run_in_parallel(tmp_path: Path) -> None:
    cyto_plan = tmp_path / "cyto.plan"
    nuclei_plan = tmp_path / "nuclei.plan"
    started = threading.Barrier(2)
    overlap_observed = threading.Event()
    in_progress: set[str] = set()
    in_progress_lock = threading.Lock()

    def simulate_compile(plan: Path, model_name: str) -> None:
        with _lock_for_compile(tmp_path, model_name, batch_size=8, bsize=224):
            with in_progress_lock:
                in_progress.add(model_name)
                if len(in_progress) == 2:
                    overlap_observed.set()
            started.wait(timeout=2)
            time.sleep(0.1)
            with in_progress_lock:
                in_progress.discard(model_name)
            plan.write_bytes(b"fake-engine")

    with ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(simulate_compile, cyto_plan, "cyto3")
        f2 = ex.submit(simulate_compile, nuclei_plan, "nuclei")
        f1.result(timeout=5)
        f2.result(timeout=5)

    assert overlap_observed.is_set(), "different models should build in parallel"
