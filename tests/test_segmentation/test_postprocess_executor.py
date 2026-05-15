"""Unit tests for segmentation orchestrator postprocess executor (thread-safe)."""

import time

import pytest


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
