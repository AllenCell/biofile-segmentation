#!/usr/bin/env python
"""
BFS 2.0: Complete 3D Nuclei Segmentation Pipeline

Complete pipeline with all stages (in order):
1. Load Data - file selection, CSV batch processing, directory scanning
2. Preprocessing - black reference, z-attenuation, denoise
3. Segment - Cellpose segmentation with GPU support
4. Features - GPU-accelerated measurements (AFTER segmentation, BEFORE tracking)
5. Classification - annotation and model training
6. Track - GPU-accelerated nucleus tracking (AFTER features/classification)
7. Postprocessing - manifests, OME-Zarr conversion
8. Visualize - Napari viewer
9. Pipeline - batch execution

Usage:
    streamlit run BFS.py
    streamlit run BFS.py -- --legacy   # Use legacy UI

CLI usage:
    python BFS.py segment input.nd2 --channel DAPI
"""

from pathlib import Path
import sys

# Set to False to use the legacy (original) UI
USE_NEW_UI = True


def run_streamlit_ui(use_legacy: bool = False):
    """Run the Streamlit UI."""
    from bfs2.utils.cublas_warmup import warmup_cublas_before_cupy_import

    warmup_cublas_before_cupy_import()  # before the app import below: it imports CuPy
    if use_legacy:
        # Run legacy UI (original BFS.py implementation)
        legacy_path = Path(__file__).parent / "BFS_legacy.py"
        if legacy_path.exists():
            exec(compile(legacy_path.read_text(encoding="utf-8"), legacy_path, "exec"))
        else:
            print(f"Error: Legacy UI not found at {legacy_path}")
            sys.exit(1)
    else:
        # Run new modular UI
        from bfs2.ui.streamlit_app.app import main

        main()


if __name__ == "__main__":
    # Check for --legacy flag in streamlit args
    use_legacy = "--legacy" in sys.argv

    # Check if running in CLI mode
    if len(sys.argv) > 1 and sys.argv[1] in ["segment", "preprocess", "track", "features", "pipeline"]:
        from bfs2.cli import main

        main()
    else:
        # Streamlit mode
        run_streamlit_ui(use_legacy=use_legacy or not USE_NEW_UI)
