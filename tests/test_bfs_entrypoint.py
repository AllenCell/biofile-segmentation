"""Tests for the ``BFS.py`` Streamlit entrypoint.

Streamlit re-executes the entry script top to bottom on every rerun, so anything
``BFS.py`` guards with a module-level flag is re-armed on every widget
interaction. These tests execute the module source twice, which is what a rerun
actually does, rather than calling the function twice in one execution.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

BFS_ENTRYPOINT = Path(__file__).resolve().parents[1] / "BFS.py"


def _execute_bfs_module() -> dict:
    """Execute BFS.py in a fresh namespace, the way a Streamlit rerun does."""
    namespace: dict = {"__name__": "__not_main__", "__file__": str(BFS_ENTRYPOINT)}
    exec(compile(BFS_ENTRYPOINT.read_text(encoding="utf-8"), str(BFS_ENTRYPOINT), "exec"), namespace)
    return namespace


@pytest.fixture
def fake_torch(monkeypatch):
    """A torch stub that records how many times the warmup body reached it."""
    calls: list[str] = []

    cuda = types.SimpleNamespace(
        is_available=lambda: (calls.append("is_available"), False)[1],
        device_count=lambda: 0,
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    return calls


@pytest.fixture(autouse=True)
def _clear_warmup_flag():
    """The guard lives on ``sys`` and outlives a module execution, by design."""
    attr = "_bfs2_cublas_warmed"
    had = hasattr(sys, attr)
    previous = getattr(sys, attr, None)
    if had:
        delattr(sys, attr)
    yield
    if hasattr(sys, attr):
        delattr(sys, attr)
    if had:
        setattr(sys, attr, previous)


@pytest.mark.unit
def test_the_cublas_warmup_runs_once_across_two_module_executions(fake_torch):
    """Test that a Streamlit rerun does not re-run the cuBLAS warmup.

    A module-global guard is rebound to ``False`` by the re-execution, so the
    warmup fired a matmul + bmm on every GPU on every rerun (observed live: 10
    rounds in one process).
    """
    first = _execute_bfs_module()
    first["_warmup_cublas_before_cupy_import"]()
    assert fake_torch == ["is_available"]

    second = _execute_bfs_module()
    second["_warmup_cublas_before_cupy_import"]()

    assert fake_torch == ["is_available"], "warmup re-armed by the module re-execution"


@pytest.mark.unit
def test_the_warmup_guard_is_not_a_module_global(fake_torch):
    """Test that the guard is stored where a re-execution cannot reset it."""
    namespace = _execute_bfs_module()
    namespace["_warmup_cublas_before_cupy_import"]()

    assert getattr(sys, "_bfs2_cublas_warmed", False) is True
    assert "_CUBLAS_WARMED" not in namespace


@pytest.mark.unit
def test_a_torch_failure_does_not_propagate(monkeypatch):
    """Test that the warmup stays best-effort when torch is unusable."""

    def _raise():
        raise RuntimeError("no driver")

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=_raise)))

    _execute_bfs_module()["_warmup_cublas_before_cupy_import"]()
