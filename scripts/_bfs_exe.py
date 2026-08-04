"""Resolve the ``bfs`` CLI executable for scripts that shell out to it.

A bare ``bfs`` only works when the venv's ``Scripts``/``bin`` dir is on PATH. The
Windows batch wrappers are inconsistent about that (``3_batch_process.bat`` and
``5_process_and_train.bat`` prepend it, ``4_train_labelfree.bat`` does not), and a
direct ``python scripts/<x>.py`` invocation never does — so a bare ``bfs`` dies with
``FileNotFoundError``. Resolving against the running interpreter works in every case,
because the script is always launched by the venv's python.

Kept dependency-free (no ``import bfs2``) so the standalone scripts stay importable
without the package environment.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def bfs_executable() -> str:
    """Full path to the ``bfs`` CLI next to the running interpreter.

    Falls back to the bare name so a PATH-based install still works.
    """
    scripts_dir = Path(sys.executable).parent
    for name in ("bfs.exe", "bfs"):
        cand = scripts_dir / name
        # exists() also accepts a directory named `bfs` and a non-executable file, either
        # of which would be returned and shadow both the next candidate and the PATH
        # fallback. os.access(X_OK) is a no-op filter on Windows (every file reads as
        # executable), which is why is_file() is checked too.
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return "bfs"


def resolve_bfs_argv(argv: list[str]) -> list[str]:
    """Replace a leading bare ``bfs`` with its resolved full path for execution."""
    if argv and argv[0] == "bfs":
        return [bfs_executable(), *argv[1:]]
    return argv
