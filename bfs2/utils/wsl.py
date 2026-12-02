"""Whether this process runs under WSL (Windows Subsystem for Linux)."""

from __future__ import annotations

from pathlib import Path

_WSL_MARKERS = ("/proc/sys/kernel/osrelease", "/proc/version")


def is_wsl() -> bool:
    """WSL marks its kernel release and version with ``microsoft``."""
    for path in _WSL_MARKERS:
        try:
            if "microsoft" in Path(path).read_text(encoding="utf-8", errors="replace").lower():
                return True
        except OSError:
            continue
    return False
