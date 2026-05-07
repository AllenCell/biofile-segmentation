"""Windows-friendly launcher for the BFS2 CLI entrypoint."""

from __future__ import annotations

import os
import subprocess
import sys
import warnings
from pathlib import Path


def _find_install_root() -> Path:
    """Locate the BFS install root from either the copied root launcher or venv Scripts."""
    script_path = Path(__file__).resolve()

    root_candidate = script_path.parent
    if (root_candidate / ".venv").exists():
        return root_candidate

    if root_candidate.name.lower() == "scripts" and root_candidate.parent.name.lower().startswith(".venv"):
        return root_candidate.parent.parent

    # Case 3: In .venv/Lib/site-packages/bfs2/ (pip-installed package)
    for ancestor in script_path.parents:
        if ancestor.name.lower() == ".venv":
            return ancestor.parent

    fallback = Path.cwd()
    warnings.warn(
        f"Could not detect BFS2 install root from {script_path}; "
        f"falling back to current directory: {fallback}. "
        "Shell activation may fail if run from an unrelated directory.",
        stacklevel=2,
    )
    return fallback


def _open_windows_shell() -> int:
    """Open an activated cmd.exe shell for headless batch commands."""
    install_root = _find_install_root()
    activate = install_root / ".venv" / "Scripts" / "activate.bat"
    if not activate.exists():
        print(f"Error: Virtual environment not found at {activate.parent.parent}", file=sys.stderr)
        print("Run the BFS2 installer to create the environment.", file=sys.stderr)
        return 1
    cmd_exe = os.environ.get("COMSPEC", "cmd.exe")

    shell_command = (
        f'cd /d "{install_root}" && '
        f'call "{activate}" && '
        "echo BFS2 CLI environment ready. && "
        "echo. && "
        "echo Canonical GUI-to-headless batch command: && "
        "echo   bfs batch C:\\path\\to\\project\\configs\\processing_parameters.csv C:\\path\\to\\project\\paths_csv\\file_list.csv --stages preprocess,segment,features,track,postprocess --output-dir C:\\path\\to\\project --gpu && "
        "echo. && "
        "echo Single-file CSV-parity command: && "
        "echo   bfs pipeline --params-csv C:\\path\\to\\project\\configs\\processing_parameters.csv --input-path C:\\path\\to\\input.nd2 --stages preprocess,segment,features,track --output-dir C:\\path\\to\\project --gpu && "
        "echo. && "
        "title BFS2 CLI"
    )
    return subprocess.call([cmd_exe, "/K", shell_command])


def main() -> None:
    """Launch BFS2 CLI or open an activated Windows command prompt."""
    if os.name == "nt" and len(sys.argv) == 1:
        raise SystemExit(_open_windows_shell())

    from bfs2.cli_entry import main as cli_main

    cli_main()


if __name__ == "__main__":
    main()
