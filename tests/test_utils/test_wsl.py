"""Tests for the WSLg GPU OpenGL default used by every napari launcher."""

from __future__ import annotations

import importlib

import pytest

from bfs2.utils import wsl


@pytest.fixture
def no_driver(monkeypatch, tmp_path):
    """No GALLIUM_DRIVER, restored afterwards even when the code under test sets it."""
    monkeypatch.setenv("GALLIUM_DRIVER", "placeholder")  # records the original value for undo
    monkeypatch.delenv("GALLIUM_DRIVER")
    monkeypatch.delenv("LIBGL_DRIVERS_PATH", raising=False)
    gpu = tmp_path / "dxg"
    gpu.touch()
    dri = tmp_path / "dri"
    dri.mkdir()
    (dri / "d3d12_dri.so").touch()
    monkeypatch.setattr(wsl, "_WSL_GPU_DEVICE", gpu)
    monkeypatch.setattr(wsl, "_MESA_DRI_DIRS", (str(dri),))
    monkeypatch.setattr(wsl, "is_wsl", lambda: True)
    return gpu


@pytest.mark.unit
def test_prefer_wsl_gpu_opengl_wsl_with_gpu_selects_d3d12(no_driver):
    wsl.prefer_wsl_gpu_opengl()
    assert wsl.os.environ["GALLIUM_DRIVER"] == "d3d12"


@pytest.mark.unit
def test_prefer_wsl_gpu_opengl_user_driver_is_kept(no_driver, monkeypatch):
    monkeypatch.setenv("GALLIUM_DRIVER", "llvmpipe")
    wsl.prefer_wsl_gpu_opengl()
    assert wsl.os.environ["GALLIUM_DRIVER"] == "llvmpipe"


@pytest.mark.unit
def test_prefer_wsl_gpu_opengl_not_wsl_leaves_driver_unset(no_driver, monkeypatch):
    monkeypatch.setattr(wsl, "is_wsl", lambda: False)
    wsl.prefer_wsl_gpu_opengl()
    assert "GALLIUM_DRIVER" not in wsl.os.environ


@pytest.mark.unit
def test_prefer_wsl_gpu_opengl_no_gpu_device_leaves_driver_unset(no_driver):
    no_driver.unlink()  # WSL without GPU passthrough: forcing d3d12 would leave no working driver
    wsl.prefer_wsl_gpu_opengl()
    assert "GALLIUM_DRIVER" not in wsl.os.environ


@pytest.mark.unit
def test_prefer_wsl_gpu_opengl_mesa_without_d3d12_leaves_driver_unset(no_driver, monkeypatch, tmp_path):
    # Mesa gives no fallback for a GALLIUM_DRIVER it cannot load, so the viewer would not start
    monkeypatch.setattr(wsl, "_MESA_DRI_DIRS", (str(tmp_path / "empty"),))
    wsl.prefer_wsl_gpu_opengl()
    assert "GALLIUM_DRIVER" not in wsl.os.environ


@pytest.mark.unit
def test_prefer_wsl_gpu_opengl_d3d12_on_libgl_drivers_path_selects_d3d12(no_driver, monkeypatch, tmp_path):
    custom = tmp_path / "custom"
    custom.mkdir()
    (custom / "d3d12_dri.so").touch()
    monkeypatch.setattr(wsl, "_MESA_DRI_DIRS", ())
    monkeypatch.setenv("LIBGL_DRIVERS_PATH", str(custom))
    wsl.prefer_wsl_gpu_opengl()
    assert wsl.os.environ["GALLIUM_DRIVER"] == "d3d12"


@pytest.mark.unit
def test_prefer_wsl_gpu_opengl_libgl_drivers_path_without_d3d12_leaves_driver_unset(no_driver, monkeypatch, tmp_path):
    # Mesa searches only LIBGL_DRIVERS_PATH when it is set, so the system driver cannot be loaded
    custom = tmp_path / "custom"
    custom.mkdir()
    monkeypatch.setenv("LIBGL_DRIVERS_PATH", str(custom))
    wsl.prefer_wsl_gpu_opengl()
    assert "GALLIUM_DRIVER" not in wsl.os.environ


@pytest.mark.unit
def test_importing_visualization_package_selects_wsl_gpu_driver(no_driver):
    import bfs2.visualization

    importlib.reload(bfs2.visualization)
    assert wsl.os.environ["GALLIUM_DRIVER"] == "d3d12"
