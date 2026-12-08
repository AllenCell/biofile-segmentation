"""Script target used by the BFS2 Streamlit launcher."""

from __future__ import annotations

from bfs2.utils.cublas_warmup import warmup_cublas_before_cupy_import

warmup_cublas_before_cupy_import()  # before the app import below: it imports CuPy

from bfs2.ui.streamlit_app.app import main  # noqa: E402

if __name__ == "__main__":
    main()
