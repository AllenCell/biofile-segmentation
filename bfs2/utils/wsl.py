"""Whether this process runs under WSL (Windows Subsystem for Linux)."""

from __future__ import annotations

import os
from pathlib import Path

_WSL_MARKERS = ("/proc/sys/kernel/osrelease", "/proc/version")
_WSL_GPU_DEVICE = Path("/dev/dxg")  # present only when WSL exposes the Windows GPU
_MESA_DRI_DIRS = ("/usr/lib/x86_64-linux-gnu/dri", "/usr/lib64/dri", "/usr/lib/dri")


def is_wsl() -> bool:
    """WSL marks its kernel release and version with ``microsoft``."""
    for path in _WSL_MARKERS:
        try:
            if "microsoft" in Path(path).read_text(encoding="utf-8", errors="replace").lower():
                return True
        except OSError:
            continue
    return False


def _mesa_has_d3d12() -> bool:
    """Whether Mesa can load the d3d12 driver (distros build it optionally).

    Mesa searches only ``LIBGL_DRIVERS_PATH`` when that is set, so the standard
    directories count only without it.
    """
    configured = os.environ.get("LIBGL_DRIVERS_PATH")
    dirs = configured.split(os.pathsep) if configured else _MESA_DRI_DIRS
    return any((Path(d) / "d3d12_dri.so").exists() for d in dirs if d)


def prefer_wsl_gpu_opengl() -> None:
    """Point Mesa at WSLg's GPU driver when no driver has been chosen.

    Mesa under WSLg does not pick ``d3d12`` on its own: it tries zink, fails, and
    renders napari with llvmpipe on the CPU, which crawls on a full-size volume.
    A ``GALLIUM_DRIVER`` Mesa cannot load gets no fallback, so it is set only when
    both the GPU device and Mesa's d3d12 driver exist. Must run before the first
    OpenGL context; a ``GALLIUM_DRIVER`` the user set wins.
    """
    if "GALLIUM_DRIVER" in os.environ or not is_wsl():
        return
    if _WSL_GPU_DEVICE.exists() and _mesa_has_d3d12():
        os.environ["GALLIUM_DRIVER"] = "d3d12"
