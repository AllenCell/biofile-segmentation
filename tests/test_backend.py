"""
Tests for GPU/CPU Backend Abstraction and Memory Utilities.
"""

import numpy as np
import pytest


class TestArrayBackend:
    """Tests for array backend abstraction (xp module)."""

    def test_get_array_module_numpy(self):
        """Test getting numpy as array module."""
        from bfs2.utils.xp import get_array_module

        xp = get_array_module("numpy")
        assert xp is np

    def test_get_array_module_cpu(self):
        """Test getting numpy via 'cpu' backend."""
        from bfs2.utils.xp import get_array_module

        xp = get_array_module("cpu")
        assert xp is np

    def test_asnumpy_passthrough(self):
        """Test asnumpy with numpy array passes through."""
        from bfs2.utils.xp import asnumpy

        arr = np.array([1, 2, 3])
        result = asnumpy(arr)

        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, arr)

    def test_to_backend_numpy(self):
        """Test to_backend with numpy backend."""
        from bfs2.utils.xp import to_backend

        arr = np.array([1, 2, 3])
        result = to_backend(arr, "numpy")

        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, arr)

    def test_to_backend_cpu(self):
        """Test to_backend with cpu backend."""
        from bfs2.utils.xp import to_backend

        arr = np.array([1, 2, 3])
        result = to_backend(arr, "cpu")

        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, arr)

    def test_sync_gpu_noop_for_numpy(self):
        """Test sync_gpu is no-op for numpy arrays."""
        from bfs2.utils.xp import sync_gpu

        # Should not raise
        sync_gpu()

    def test_array_backend_context_manager(self):
        """Test ArrayBackend context manager."""
        from bfs2.utils.xp import ArrayBackend

        with ArrayBackend("cpu") as xp:
            assert xp is np
            arr = xp.array([1, 2, 3])
            assert isinstance(arr, np.ndarray)

    def test_get_backend(self):
        """Test get_backend detects numpy."""
        from bfs2.utils.xp import get_backend

        arr = np.array([1, 2, 3])
        backend = get_backend(arr)
        assert backend == "numpy"


class TestMemoryUtilities:
    """Tests for memory management utilities."""

    def test_get_available_memory(self):
        """Test getting available memory."""
        from bfs2.utils.memory import get_available_memory

        mem = get_available_memory(gpu=False)
        assert isinstance(mem, (int, float))
        assert mem > 0

    def test_estimate_batch_size(self):
        """Test batch size estimation."""
        from bfs2.utils.memory import estimate_batch_size

        # Estimate for 100MB per item
        batch_size = estimate_batch_size(
            item_size_bytes=100 * 1024 * 1024,  # 100 MB
            available_memory=1024 * 1024 * 1024,  # 1 GB
            memory_fraction=0.8,
        )

        assert isinstance(batch_size, int)
        assert batch_size >= 1
        # Should be around 8 (1GB * 0.8 / 100MB)
        assert batch_size <= 10

    def test_memory_guard_context_manager(self):
        """Test memory_guard context manager."""
        from bfs2.utils.memory import memory_guard

        with memory_guard(threshold_gb=1.0):
            # Should not raise for small allocations
            arr = np.zeros((100, 100), dtype=np.float32)
            assert arr is not None

    def test_memory_tracker(self):
        """Test MemoryTracker class."""
        from bfs2.utils.memory import MemoryTracker

        tracker = MemoryTracker(gpu=False)

        # Take snapshots
        mem1 = tracker.snapshot("before")

        # Allocate some memory
        _arr = np.zeros((1000, 1000), dtype=np.float64)

        _mem2 = tracker.snapshot("after")

        assert "before" in tracker.snapshots
        assert "after" in tracker.snapshots
        assert mem1 > 0

    def test_memory_tracker_report(self):
        """Test MemoryTracker report generation."""
        from bfs2.utils.memory import MemoryTracker

        tracker = MemoryTracker(gpu=False)
        tracker.snapshot("start")
        tracker.snapshot("end")

        report = tracker.report()
        assert "Memory Report:" in report
        assert "start" in report
        assert "end" in report


class TestCuPyFallback:
    """Tests for CuPy fallback behavior when GPU unavailable."""

    def test_cupy_unavailable_fallback(self):
        """Test graceful fallback when CuPy unavailable."""
        from bfs2.utils.xp import CUPY_AVAILABLE, get_array_module

        # get_array_module should always work for CPU
        xp = get_array_module("numpy")
        assert xp is np

    def test_get_array_module_gpu_raises_when_cupy_unavailable(self):
        """Test get_array_module raises ImportError with cupy-cuda13x hint when GPU requested but CuPy unavailable."""
        from unittest.mock import patch

        import bfs2.utils.xp as xp_module

        with patch.object(xp_module, "HAS_CUPY", False):
            with pytest.raises(ImportError, match="cupy-cuda13x"):
                xp_module.get_array_module("gpu")

        with patch.object(xp_module, "HAS_CUPY", False):
            with pytest.raises(ImportError, match="cupy-cuda13x"):
                xp_module.get_array_module("cupy")

    def test_get_scipy_ndimage_numpy_array(self):
        """Test get_scipy_ndimage returns scipy.ndimage for numpy arrays."""
        from scipy import ndimage as scipy_ndimage

        from bfs2.utils.xp import get_scipy_ndimage

        arr = np.zeros((5, 5))
        result = get_scipy_ndimage(arr)
        assert result is scipy_ndimage

    def test_get_scipy_ndimage_cupy_array_mocked(self):
        """Test get_scipy_ndimage returns cupyx ndimage for GPU arrays (mocked)."""
        from types import ModuleType
        from unittest.mock import MagicMock, patch

        import bfs2.utils.xp as xp_module

        mock_arr = MagicMock()
        mock_arr.__cuda_array_interface__ = {}

        mock_cp_ndimage = MagicMock()
        mock_cupyx_scipy = MagicMock()
        mock_cupyx_scipy.ndimage = mock_cp_ndimage

        mock_cupyx = ModuleType("cupyx")
        mock_cupyx.scipy = mock_cupyx_scipy

        with patch.object(xp_module, "HAS_CUPY", True):
            with patch.dict("sys.modules", {"cupyx": mock_cupyx, "cupyx.scipy": mock_cupyx_scipy}):
                result = xp_module.get_scipy_ndimage(mock_arr)
                assert result is mock_cp_ndimage

    def test_to_backend_gpu_unavailable(self):
        """Test to_backend with GPU unavailable."""
        from bfs2.utils.xp import CUPY_AVAILABLE, to_backend

        arr = np.array([1, 2, 3])

        if not CUPY_AVAILABLE:
            # Should raise ImportError for GPU
            with pytest.raises(ImportError):
                to_backend(arr, "gpu")

    def test_gpu_memory_unavailable(self):
        """Test GPU memory functions when GPU unavailable."""
        from bfs2.utils.memory import get_available_memory
        from bfs2.utils.xp import CUPY_AVAILABLE

        if not CUPY_AVAILABLE:
            # Should return 0 for GPU memory
            mem = get_available_memory(gpu=True)
            assert mem == 0


class TestArrayOperations:
    """Tests for array operations across backends."""

    def test_array_creation(self):
        """Test array creation works with abstraction."""
        from bfs2.utils.xp import get_array_module

        xp = get_array_module("numpy")
        new_arr = xp.ones((5, 5))
        assert new_arr.shape == (5, 5)
        assert new_arr.sum() == 25

    def test_array_math_operations(self):
        """Test math operations work correctly."""
        from bfs2.utils.xp import asnumpy, get_array_module

        xp = get_array_module("numpy")
        arr = xp.array([1, 2, 3, 4, 5], dtype=np.float32)

        # Test operations
        result = xp.sum(arr)
        assert asnumpy(result) == 15

        result = xp.mean(arr)
        assert abs(asnumpy(result) - 3.0) < 0.01

    def test_array_slicing(self):
        """Test array slicing works correctly."""
        from bfs2.utils.xp import get_array_module

        xp = get_array_module("numpy")
        arr = xp.arange(100).reshape(10, 10)

        # Test slicing
        sliced = arr[2:5, 3:7]
        assert sliced.shape == (3, 4)

        # Test advanced indexing
        indexed = arr[[0, 5, 9], :]
        assert indexed.shape == (3, 10)
