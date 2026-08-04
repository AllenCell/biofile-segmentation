"""Run an FMS-needing script under an external (Windows/pyenv) Python from WSL.

Steps that touch FMS / ``\\allen`` (build filelists, load bead images) can't run under a
WSL2 interpreter (no corporate DNS, no ``\\allen`` mount), but a Windows/pyenv Python
outside WSL2 reaches both. So the skill, ``/loop`` and the ``.sh`` scripts can point these
tools at that interpreter via ``--python <path>`` or the ``BFS_WIN_PYTHON`` env var, and
this helper re-executes the script there, translating WSL paths (``/mnt/c/...``) in the
argv to Windows form (``C:\\...``) so the Windows process can read them.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def is_wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def is_windows_python(python: str) -> bool:
    p = (python or "").replace("\\", "/").lower()
    return p.endswith(".exe") or "/mnt/" in p or ":" in (python or "")


def to_win_path(token: str) -> str:
    """Translate a WSL absolute path (``/mnt/c/x``) to Windows form via ``wslpath``; leave
    non-path tokens (flags, values not starting with ``/``) unchanged."""
    if not token or not token.startswith("/"):
        return token
    try:
        return subprocess.check_output(["wslpath", "-w", token], text=True).strip()  # noqa: S603,S607
    except Exception:  # noqa: BLE001
        return token


def resolve_external_python(override: str = "") -> str:
    """The configured external Python: ``--python`` override, else ``$BFS_WIN_PYTHON``, else ''."""
    return override or os.environ.get("BFS_WIN_PYTHON", "")


def maybe_reexec(script_file: str, override: str = "") -> None:
    """If an external Python is configured and differs from the current interpreter, re-exec
    ``script_file`` under it. When targeting a Windows Python from WSL, translate the script
    path and every ``/`` argv token to Windows form. No-op otherwise (so a normal run is
    unaffected). Strips the ``--python``/``-P`` option from the forwarded argv."""
    target = resolve_external_python(override)
    if not target:
        return
    if os.path.realpath(target) == os.path.realpath(sys.executable):
        return  # already running under it

    # drop --python / -P (and its value) from the forwarded args
    argv = sys.argv[1:]
    forwarded: list[str] = []
    skip = False
    for a in argv:
        if skip:
            skip = False
            continue
        if a in ("--python", "-P"):
            skip = True
            continue
        if a.startswith("--python="):
            continue
        forwarded.append(a)

    win = is_wsl() and is_windows_python(target)
    script = to_win_path(os.path.abspath(script_file)) if win else script_file
    args = [to_win_path(a) if win else a for a in forwarded]
    cmd = [target, script, *args]
    os.execv(target, cmd)  # noqa: S606 — intentional hand-off to the external interpreter
