"""Concurrency tests for lf_trt_compile per-engine locking."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="lf_trt_compile imports torch at module load")

from bfs2.preprocessing.lf_trt_compile import _compile_locks, _lock_for_plan  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_lock_registry():
    """Per-engine locks live in a module-level dict; reset between tests."""
    _compile_locks.clear()
    yield
    _compile_locks.clear()


@pytest.mark.unit
def test_lock_for_plan_returns_same_lock_for_same_path(tmp_path: Path) -> None:
    plan = tmp_path / "lf_cell.plan"
    assert _lock_for_plan(plan) is _lock_for_plan(plan)


@pytest.mark.unit
def test_lock_for_plan_returns_different_locks_for_different_paths(tmp_path: Path) -> None:
    cell_lock = _lock_for_plan(tmp_path / "lf_cell.plan")
    nuclei_lock = _lock_for_plan(tmp_path / "lf_nuclei.plan")
    assert cell_lock is not nuclei_lock


@pytest.mark.unit
def test_concurrent_build_runs_once_per_engine(tmp_path: Path) -> None:
    """8 threads racing to build the same plan must call the builder exactly once."""
    plan = tmp_path / "lf_cell.plan"
    build_calls = 0
    build_lock = threading.Lock()

    def simulate_compile() -> None:
        nonlocal build_calls
        # Same double-checked locking pattern compile_lf_model_trt uses.
        if plan.exists():
            return
        with _lock_for_plan(plan):
            if plan.exists():
                return
            with build_lock:
                build_calls += 1
            time.sleep(0.05)  # simulate ONNX export + TRT build
            plan.write_bytes(b"fake-engine")

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lambda _: simulate_compile(), range(8)))

    assert build_calls == 1
    assert plan.exists()


@pytest.mark.unit
def test_concurrent_build_different_engines_run_in_parallel(tmp_path: Path) -> None:
    """Cell and nuclei builds should overlap, not serialize on a global lock."""
    cell_plan = tmp_path / "lf_cell.plan"
    nuclei_plan = tmp_path / "lf_nuclei.plan"
    started = threading.Barrier(2)
    overlap_observed = threading.Event()
    in_progress: set[str] = set()
    in_progress_lock = threading.Lock()

    def simulate_compile(plan: Path, label: str) -> None:
        with _lock_for_plan(plan):
            with in_progress_lock:
                in_progress.add(label)
                if len(in_progress) == 2:
                    overlap_observed.set()
            started.wait(timeout=2)
            time.sleep(0.1)
            with in_progress_lock:
                in_progress.discard(label)
            plan.write_bytes(b"fake-engine")

    with ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(simulate_compile, cell_plan, "cell")
        f2 = ex.submit(simulate_compile, nuclei_plan, "nuclei")
        f1.result(timeout=5)
        f2.result(timeout=5)

    assert overlap_observed.is_set(), "different engines should build in parallel"
