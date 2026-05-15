"""Executable launcher for the BFS2 Streamlit UI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    """Run the packaged Streamlit app via ``streamlit run``."""
    entrypoint = Path(__file__).resolve().with_name("streamlit_entrypoint.py")
    cmd = [sys.executable, "-m", "streamlit", "run", str(entrypoint), *sys.argv[1:]]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
