#!/usr/bin/env python
"""
Launch Napari annotation tool for cell classification.

Thin wrapper that delegates to ``bfs2.scripts.launch_annotator``.
Kept here for backwards compatibility with existing workflows.

Usage::

    python scripts/launch_annotator.py --raw_dir ... --mask_dir ... --annotations_file ...

Or, preferred (works in installed environments too)::

    python -m bfs2.scripts.launch_annotator --raw_dir ... --mask_dir ... --annotations_file ...
"""

import os
import runpy
import sys
from pathlib import Path

# Add parent directory to path to find bfs2 module when running standalone
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Enable napari async mode for proper slicing of 4D Dask arrays in 3D view
os.environ["NAPARI_ASYNC"] = "1"

if __name__ == "__main__":
    # Delegate to the package module
    runpy.run_module("bfs2.scripts.launch_annotator", run_name="__main__", alter_sys=True)
