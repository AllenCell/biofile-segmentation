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


# Guard flag for :func:`_warmup_cublas_before_cupy_import`. It lives on ``sys``,
# NOT as a module global: Streamlit re-executes this file top to bottom on every
# rerun, which rebinds every global here back to its initial value. A module-level
# ``_CUBLAS_WARMED = False`` therefore re-arms the warmup on every widget
# interaction (observed live: 10 rounds in one process). ``sys`` is imported once
# per process and is never re-executed, so an attribute on it is the state that
# actually survives a rerun.
_CUBLAS_WARMED_ATTR = "_bfs2_cublas_warmed"


def _warmup_cublas_before_cupy_import():
    """Initialize PyTorch's cuBLAS handles before anything imports CuPy.

    Runs **once per process**. Streamlit re-executes this file top to bottom on
    every rerun, so an unguarded call fires a matmul + bmm on every GPU on every
    widget interaction (observed: 10 rounds in one process) and floods the log.
    The handles it creates are process-wide and survive reruns, so repeating it
    buys nothing.

    On Windows + Blackwell, importing CuPy loads a cuBLAS runtime that wins the
    DLL race against PyTorch's, after which every PyTorch matmul/bmm raises
    ``CUBLAS_STATUS_NOT_INITIALIZED``. The visible symptom in the app is not
    training but **segmentation**: building a TensorRT engine runs a matmul during
    the ONNX export, so it fails and silently falls back to eager PyTorch --
    losing the whole TensorRT speedup with only a WARNING in the log.

    ``bfs2.cli.main`` already does this for the CLI subcommands; the Streamlit
    entrypoint is the other process start, and ``streamlit_app.app`` imports CuPy.
    Warming *after* CuPy is imported does not work (measured: both devices still
    raise), so it has to happen here, before the first bfs2 import.
    """
    if getattr(sys, _CUBLAS_WARMED_ATTR, False):
        return
    setattr(sys, _CUBLAS_WARMED_ATTR, True)
    try:
        import torch

        if not torch.cuda.is_available():
            return
        from bfs2.training.trainer import warmup_cublas_before_cupy

        for device_index in range(torch.cuda.device_count()):
            warmup_cublas_before_cupy(device_index, use_gpu=True)
    except Exception:  # noqa: BLE001 - best-effort; a real GPU fault surfaces later
        pass


def run_streamlit_ui(use_legacy: bool = False):
    """Run the Streamlit UI."""
    _warmup_cublas_before_cupy_import()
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
