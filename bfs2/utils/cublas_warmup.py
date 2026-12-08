"""Warm PyTorch's cuBLAS on every GPU before anything in the process imports CuPy.

This module must not import CuPy, directly or through another bfs2 module: its
callers run it precisely because CuPy has not been imported yet.
``bfs2.utils.gpu_scheduler`` imports CuPy, so this cannot live there.
"""

from __future__ import annotations

import sys
import threading

# The guard lives on ``sys``, NOT as a module global: Streamlit re-executes its main
# script top to bottom on every rerun, and a guard kept in that script is rebound to
# its initial value each time (observed live: 10 rounds in one process). ``sys`` is
# imported once per process and is never re-executed.
_CUBLAS_WARMED_ATTR = "_bfs2_cublas_warmed"
# Streamlit runs each browser session's script on its own thread, so a second session
# must wait for the first warmup to finish before its app import can bring in CuPy.
_WARMUP_LOCK = threading.Lock()


def warmup_cublas_before_cupy_import() -> None:
    """Initialize PyTorch's cuBLAS handles on every visible GPU, once per process.

    On Windows, importing CuPy before PyTorch has initialized cuBLAS breaks PyTorch's
    cuBLAS: every later matmul raises ``CUBLAS_STATUS_NOT_INITIALIZED``. In the GUI
    that surfaces as segmentation failing (a TensorRT build fails during the ONNX
    export and falls back, then eager inference fails in
    ``cublasLtMatmulAlgoGetHeuristic``). Warming *after* CuPy is imported does not
    work (measured), so the Streamlit entry scripts call this before their first
    import of ``bfs2.ui.streamlit_app``, which imports CuPy.

    Best-effort: a GPU that cannot be warmed surfaces its real error later. The guard
    is set before the work so a GPU that always raises is not re-probed on every rerun.
    """
    with _WARMUP_LOCK:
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
