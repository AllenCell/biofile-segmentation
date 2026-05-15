"""Tests for GPU detection and WSL CUDA path workaround."""

from __future__ import annotations

import os
import sys
import types
from unittest.mock import mock_open, patch

import pytest


class TestDetectGpuStatus:
    """Tests for _detect_gpu_status in app.py."""

    @pytest.mark.unit
    def test_both_unavailable(self, monkeypatch):
        """Test GPU detection when neither torch nor cupy are available."""
        # Setting sys.modules[name] = None makes `import name` raise ImportError
        monkeypatch.setitem(sys.modules, "torch", None)
        monkeypatch.setitem(sys.modules, "cupy", None)

        from bfs2.ui.streamlit_app.app import _detect_gpu_status

        torch_status, cupy_status, gpu_available = _detect_gpu_status.__wrapped__()
        assert "unavailable" in torch_status or "not installed" in torch_status
        assert gpu_available is False

    @pytest.mark.unit
    def test_torch_cpu_only(self, monkeypatch):
        """Test GPU detection with torch available but no CUDA."""
        fake_torch = types.ModuleType("torch")
        fake_cuda = types.ModuleType("torch.cuda")
        fake_cuda.is_available = lambda: False  # type: ignore[attr-defined]
        fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "cupy", None)

        from bfs2.ui.streamlit_app.app import _detect_gpu_status

        torch_status, cupy_status, gpu_available = _detect_gpu_status.__wrapped__()
        assert torch_status == "PyTorch: CPU-only"
        assert gpu_available is False

    @pytest.mark.unit
    def test_torch_with_gpu(self, monkeypatch):
        """Test GPU detection with torch and CUDA available."""
        fake_torch = types.ModuleType("torch")
        fake_cuda = types.ModuleType("torch.cuda")
        fake_cuda.is_available = lambda: True  # type: ignore[attr-defined]
        fake_cuda.get_device_name = lambda idx: "NVIDIA RTX 4070"  # type: ignore[attr-defined]
        fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "cupy", None)

        from bfs2.ui.streamlit_app.app import _detect_gpu_status

        torch_status, cupy_status, gpu_available = _detect_gpu_status.__wrapped__()
        assert "NVIDIA RTX 4070" in torch_status
        assert gpu_available is True

    @pytest.mark.unit
    def test_cupy_attribute_error(self, monkeypatch):
        """Test GPU detection handles cupy AttributeError gracefully."""
        import builtins

        real_import = builtins.__import__

        monkeypatch.setitem(sys.modules, "torch", None)
        # Remove cupy from sys.modules so __import__ is called
        monkeypatch.delitem(sys.modules, "cupy", raising=False)

        def fail_cupy(name, *args, **kwargs):
            if name == "cupy":
                raise AttributeError("'LoadedDL' object has no attribute 'found_via'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fail_cupy)

        from bfs2.ui.streamlit_app.app import _detect_gpu_status

        torch_status, cupy_status, gpu_available = _detect_gpu_status.__wrapped__()
        assert "AttributeError" in cupy_status
        assert gpu_available is False


class TestEnsureCudaPathForWsl:
    """Tests for _ensure_cuda_path_for_wsl in xp.py."""

    @pytest.mark.unit
    def test_skips_when_cuda_path_set(self, monkeypatch):
        """Test that function returns early if CUDA_PATH is already set."""
        monkeypatch.setenv("CUDA_PATH", "/existing/cuda")
        from bfs2.utils.xp import _ensure_cuda_path_for_wsl

        _ensure_cuda_path_for_wsl()
        assert os.environ["CUDA_PATH"] == "/existing/cuda"

    @pytest.mark.unit
    def test_skips_on_non_wsl_linux(self, monkeypatch):
        """Test that function does nothing on native Linux."""
        monkeypatch.delenv("CUDA_PATH", raising=False)

        proc_version = "Linux version 6.18.5-generic (buildd@lcy02-amd64)"
        with patch("builtins.open", mock_open(read_data=proc_version)):
            from bfs2.utils.xp import _ensure_cuda_path_for_wsl

            _ensure_cuda_path_for_wsl()
        assert "CUDA_PATH" not in os.environ

    @pytest.mark.unit
    def test_sets_cuda_path_on_wsl(self, monkeypatch):
        """Test that function sets CUDA_PATH on WSL when /usr/local/cuda exists."""
        monkeypatch.delenv("CUDA_PATH", raising=False)

        proc_version = "Linux version 5.15.0 (Microsoft@Microsoft.com)"
        with (
            patch("builtins.open", mock_open(read_data=proc_version)),
            patch("os.path.exists", return_value=True),
        ):
            from bfs2.utils.xp import _ensure_cuda_path_for_wsl

            _ensure_cuda_path_for_wsl()
        assert os.environ.get("CUDA_PATH") == "/usr/local/cuda"

    @pytest.mark.unit
    def test_no_cuda_toolkit_on_wsl(self, monkeypatch):
        """Test that function does nothing on WSL if /usr/local/cuda doesn't exist."""
        monkeypatch.delenv("CUDA_PATH", raising=False)

        proc_version = "Linux version 5.15.0 (Microsoft@Microsoft.com)"
        with (
            patch("builtins.open", mock_open(read_data=proc_version)),
            patch("os.path.exists", return_value=False),
        ):
            from bfs2.utils.xp import _ensure_cuda_path_for_wsl

            _ensure_cuda_path_for_wsl()
        assert "CUDA_PATH" not in os.environ

    @pytest.mark.unit
    def test_skips_when_no_proc_version(self, monkeypatch):
        """Test that function handles missing /proc/version (e.g. Windows/macOS)."""
        monkeypatch.delenv("CUDA_PATH", raising=False)

        with patch("builtins.open", side_effect=FileNotFoundError):
            from bfs2.utils.xp import _ensure_cuda_path_for_wsl

            _ensure_cuda_path_for_wsl()
        assert "CUDA_PATH" not in os.environ
