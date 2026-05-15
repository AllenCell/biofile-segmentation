@echo off
REM BFS2 Environment Setup using Conda + Pip
REM
REM Usage:
REM   setup_env_conda.bat

echo ========================================
echo BFS2 Environment Setup (Conda + Pip)
echo ========================================

REM Remove existing environment if it exists
echo.
echo Removing existing bfs2 environment if present...
call conda deactivate
call conda env remove -n bfs2 -y 2>nul

REM Create new conda environment with Python 3.12
echo.
echo Creating conda environment with Python 3.12...
call conda create -n bfs2 python=3.12 -y

REM Activate the environment
echo.
echo Activating bfs2 environment...
call conda activate bfs2

REM Install PyTorch with CUDA
echo.
echo Installing PyTorch with CUDA 13.x...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130

REM Install CuPy for CUDA 13.x
echo.
echo Installing CuPy for CUDA 13.x...
pip install cupy-cuda13x

REM Install all requirements
echo.
echo Installing requirements...
pip install -r requirements-uv.txt

REM Install the project in editable mode
echo.
echo Installing BFS2 in editable mode...
pip install -e .

echo.
echo ========================================
echo Setup complete!
echo ========================================
echo.
echo To activate the environment:
echo   conda activate bfs2
echo.
echo To run the app:
echo   streamlit run bfs.py
echo.
