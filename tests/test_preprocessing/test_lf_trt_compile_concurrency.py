"""Concurrency tests for lf_trt_compile's process-wide engine build lock."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="lf_trt_compile imports torch at module load")

from bfs2.preprocessing.lf_trt_compile import _build_lock  # noqa: E402


@pytest.mark.unit
def test_concurrent_build_runs_once_per_engine(tmp_path: Path) -> None:
    """8 threads racing to build the same plan must call the builder exactly once."""
    plan = tmp_path / "lf_cell.plan"
    build_calls = 0
    build_calls_lock = threading.Lock()

    def simulate_compile() -> None:
        nonlocal build_calls
        # Same double-checked locking pattern compile_lf_model_trt uses.
        if plan.exists():
            return
        with _build_lock:
            if plan.exists():
                return
            with build_calls_lock:
                build_calls += 1
            time.sleep(0.05)  # simulate ONNX export + TRT build
            plan.write_bytes(b"fake-engine")

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lambda _: simulate_compile(), range(8)))

    assert build_calls == 1
    assert plan.exists()


@pytest.mark.unit
def test_different_engines_build_one_at_a_time(tmp_path: Path) -> None:
    """Cell and nuclei builds must not overlap: ONNX export is process-global state and
    two builds at once do not fit in an 8 GB GPU."""
    running = 0
    max_running = 0
    state_lock = threading.Lock()

    def simulate_compile(plan: Path) -> None:
        nonlocal running, max_running
        with _build_lock:
            with state_lock:
                running += 1
                max_running = max(max_running, running)
            time.sleep(0.05)
            with state_lock:
                running -= 1
            plan.write_bytes(b"fake-engine")

    with ThreadPoolExecutor(max_workers=4) as ex:
        futures = [ex.submit(simulate_compile, tmp_path / f"lf_{name}.plan") for name in ("cell", "nuclei", "a", "b")]
        for f in futures:
            f.result(timeout=5)

    assert max_running == 1
