"""
Tests for BFS2 Utility Modules.
"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


class TestArrayBackend:
    """Tests for GPU/CPU array backend utilities."""

    def test_get_array_module_numpy(self):
        """Test getting numpy module."""
        from bfs2.utils import get_array_module

        xp = get_array_module("numpy")
        assert xp is np

    def test_get_array_module_cpu(self):
        """Test 'cpu' backend returns numpy."""
        from bfs2.utils import get_array_module

        xp = get_array_module("cpu")
        assert xp is np

    def test_asnumpy_with_numpy(self):
        """Test asnumpy with numpy array."""
        from bfs2.utils import asnumpy

        arr = np.array([1, 2, 3])
        result = asnumpy(arr)

        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, arr)

    def test_get_backend_numpy(self):
        """Test detecting numpy backend."""
        from bfs2.utils import get_backend

        arr = np.array([1, 2, 3])
        backend = get_backend(arr)

        assert backend == "numpy"


class TestMemoryUtils:
    """Tests for memory management utilities."""

    def test_get_available_memory_cpu(self):
        """Test getting available CPU memory."""
        from bfs2.utils import get_available_memory

        memory = get_available_memory(gpu=False)
        assert memory > 0

    def test_estimate_batch_size(self):
        """Test batch size estimation."""
        from bfs2.utils import estimate_batch_size

        # 1 MB per item, 1 GB available
        batch_size = estimate_batch_size(
            item_size_bytes=1024 * 1024,
            available_memory=1024 * 1024 * 1024,
            memory_fraction=0.5,
        )

        assert batch_size > 0
        assert batch_size <= 512  # Half of 1 GB / 1 MB

    def test_estimate_batch_size_min_max(self):
        """Test batch size bounds."""
        from bfs2.utils import estimate_batch_size

        # Very small available memory
        batch_size = estimate_batch_size(
            item_size_bytes=1024 * 1024 * 1024,  # 1 GB items
            available_memory=100,
            min_batch=5,
            max_batch=100,
        )

        assert batch_size == 5  # Should use min

    def test_estimate_array_memory(self):
        """Test array memory estimation."""
        from bfs2.utils.memory import estimate_array_memory

        # 100x100x100 float32 array
        memory = estimate_array_memory(
            shape=(100, 100, 100),
            dtype="float32",
            overhead_factor=1.0,
        )

        expected = 100 * 100 * 100 * 4  # 4 bytes per float32
        assert memory == expected


class TestMemoryTracker:
    """Tests for MemoryTracker class."""

    def test_memory_tracker_snapshot(self):
        """Test taking memory snapshots."""
        from bfs2.utils import MemoryTracker

        tracker = MemoryTracker(gpu=False)

        mem1 = tracker.snapshot("before")
        _mem2 = tracker.snapshot("after")

        assert mem1 > 0
        assert "before" in tracker.snapshots
        assert "after" in tracker.snapshots

    def test_memory_tracker_diff(self):
        """Test calculating memory differences."""
        from bfs2.utils import MemoryTracker

        tracker = MemoryTracker(gpu=False)
        tracker.snapshots["a"] = 1000
        tracker.snapshots["b"] = 500

        diff = tracker.diff("a", "b")
        assert diff == 500

    def test_memory_tracker_report(self):
        """Test generating memory report."""
        from bfs2.utils import MemoryTracker

        tracker = MemoryTracker(gpu=False)
        tracker.snapshot("start")

        # Allocate some memory
        _ = np.zeros((1000, 1000))

        tracker.snapshot("end")

        report = tracker.report()
        assert "Memory Report:" in report
        assert "start" in report
        assert "end" in report


class TestPerformanceTimer:
    """Tests for performance timer."""

    def test_performance_timer_context(self):
        """Test timer as context manager."""
        import time

        from bfs2.utils import performance_timer

        with performance_timer("test_operation") as timer:
            time.sleep(0.01)  # 10ms

        # Timer result available after context
        assert timer is not None

    def test_timed_decorator(self):
        """Test @timed() decorator."""
        import time

        from bfs2.utils import timed

        @timed()  # timed takes optional parameters so needs parentheses
        def slow_function():
            time.sleep(0.01)
            return 42

        result = slow_function()
        assert result == 42


class TestExecutionContext:
    """Tests for execution context management."""

    def test_context_scope(self):
        """Test context_scope context manager."""
        from bfs2.utils import context_scope, get_context

        with context_scope(run_id="test_123", stage="segmentation"):
            ctx = get_context()
            assert ctx.run_id == "test_123"
            assert ctx.stage == "segmentation"

    def test_set_and_get_context(self):
        """Test setting and getting context."""
        from bfs2.utils import get_context, set_context

        set_context(run_id="run_456", analysis_id="analysis_789")

        ctx = get_context()
        assert ctx.run_id == "run_456"
        assert ctx.analysis_id == "analysis_789"


class TestPerformanceTracker:
    """Tests for global performance tracker."""

    def test_get_tracker_singleton(self):
        """Test that get_tracker returns singleton."""
        from bfs2.utils import get_tracker

        tracker1 = get_tracker()
        tracker2 = get_tracker()

        assert tracker1 is tracker2

    def test_tracker_record_event(self):
        """Test recording performance events."""
        from bfs2.utils import get_tracker

        tracker = get_tracker()
        initial_count = len(tracker._events)

        tracker.record_simple(
            operation="test_event",
            duration_s=1.5,
            key="value",
        )

        assert len(tracker._events) == initial_count + 1
