@echo off
REM BFS2 Environment Setup using UV (Fast Python Package Installer)
REM
REM Prerequisites:
REM   - Python 3.12 installed
REM   - CUDA 13.x drivers installed
REM
REM Usage:
REM   setup_env_uv.bat

echo ========================================
echo BFS2 Environment Setup (UV)
echo ========================================

REM Check if uv is installed
where uv >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo Installing uv...
    pip install uv
)

REM Create virtual environment using system Python (avoids group policy issues)
echo.
echo Creating virtual environment...
if exist bfs2 (
    echo Removing existing bfs2...
    rmdir /s /q bfs2
)
REM Use system Python from conda instead of uv managed Python
uv venv bfs2 --python python

REM Activate virtual environment
echo.
echo Activating virtual environment...
call bfs2\Scripts\activate.bat

REM Install PyTorch with CUDA first (from PyTorch index)
echo.
echo Installing PyTorch with CUDA 13.x...
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130

REM Install CuPy for CUDA 13.x
echo.
echo Installing CuPy for CUDA 13.x...
uv pip install cupy-cuda13x

REM Install core scientific packages
echo.
echo Installing core scientific packages...
uv pip install numpy scipy pandas scikit-image scikit-learn matplotlib

REM Install image I/O packages
echo.
echo Installing image I/O packages...
uv pip install tifffile imagecodecs h5py zarr numcodecs dask xarray

REM Install bioio ecosystem
echo.
echo Installing bioio ecosystem...
uv pip install bioio bioio-nd2 bioio-czi bioio-tifffile bioio-ome-zarr ome-zarr ome-types

REM Install segmentation
echo.
echo Installing Cellpose...
uv pip install cellpose

REM Install visualization
echo.
echo Installing napari and visualization tools...
uv pip install "napari[all]" napari-ome-zarr magicgui vispy pyqt6

REM Install feature extraction
echo.
echo Installing feature extraction packages...
uv pip install cp_measure centrosome mahotas

REM Install GUI and utilities
echo.
echo Installing Streamlit and utilities...
uv pip install streamlit tqdm psutil fire pyyaml joblib networkx natsort

REM Install tracking
echo.
echo Installing tracking packages...
uv pip install btrack

REM Install additional dependencies
echo.
echo Installing additional dependencies...
uv pip install pydantic typer fastapi uvicorn duckdb pyarrow s3fs aiobotocore

REM Install dev dependencies
echo.
echo Installing development dependencies...
uv pip install pytest pytest-cov pytest-xdist pytest-timeout ruff mypy pre-commit

REM Install documentation dependencies
echo.
echo Installing documentation dependencies...
uv pip install mkdocs mkdocs-material pymdown-extensions mkdocs-with-pdf

REM Install the project in editable mode
echo.
echo Installing BFS2 in editable mode...
uv pip install -e .

echo.
echo ========================================
echo Setup complete!
echo ========================================
echo.
echo To activate the environment:
echo   bfs2\Scripts\activate
echo.
echo To run the app:
echo   streamlit run bfs.py
echo.
