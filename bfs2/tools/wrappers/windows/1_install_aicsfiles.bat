@echo off
REM ===========================================================================
REM  1_install_aicsfiles.bat
REM  One-time: install the internal aicsfiles (FMS) client into the BFS 2.26.1
REM  installer venv, so the "pull from GitHub issues" step can query FMS.
REM  Double-click to run. It prompts for both paths (press Enter to accept the
REM  shown default); edit the defaults below if you like.
REM ===========================================================================
setlocal

REM  Defaults (press Enter at each prompt to accept). Prefer the saved 0_configure path.
set "BFS=C:\dev\BFS2_2.26.1_3.14\BFS"
if defined BFS_INSTALL_PATH set "BFS=%BFS_INSTALL_PATH%"
set "AICSFILES_SRC=C:\dev\aicsfiles-python\aicsfiles-python"
if defined BFS_AICSFILES_SRC set "AICSFILES_SRC=%BFS_AICSFILES_SRC%"

echo BFS installer folder (contains .venv\Scripts\python.exe).
set /p "BFS=  BFS path [%BFS%]: "
echo.
echo aicsfiles-python source folder (contains pyproject.toml).
set /p "AICSFILES_SRC=  aicsfiles source [%AICSFILES_SRC%]: "
echo.

REM  Strip any surrounding quotes the user may have pasted.
set "BFS=%BFS:"=%"
set "AICSFILES_SRC=%AICSFILES_SRC:"=%"

set "PY=%BFS%\.venv\Scripts\python.exe"

if not exist "%PY%" (
    echo ERROR: Python not found at "%PY%"
    echo    Re-run and enter the correct BFS installer folder.
    pause & exit /b 1
)
if not exist "%AICSFILES_SRC%\pyproject.toml" (
    echo ERROR: no pyproject.toml at "%AICSFILES_SRC%"
    echo    Re-run and enter the folder that contains the aicsfiles pyproject.toml.
    pause & exit /b 1
)

echo Installing aicsfiles (editable) from:
echo    %AICSFILES_SRC%
echo into the BFS 2.26.1 venv:
echo    %BFS%\.venv
echo.
"%PY%" -m pip install -e "%AICSFILES_SRC%"
if errorlevel 1 (
    echo.
    echo pip install failed. If it is a dependency/build error, try:
    echo    "%PY%" -m pip install -e "%AICSFILES_SRC%" --no-build-isolation
    pause & exit /b 1
)

echo.
"%PY%" -c "import aicsfiles; print('aicsfiles OK')"
if errorlevel 1 ( echo aicsfiles import still failing. & pause & exit /b 1 )

echo.
echo Installing imaging deps used by the filelist/alignment/QC scripts
echo    (bioio, bioio-nd2, scikit-image, scipy, matplotlib)...
"%PY%" -m pip install --upgrade-strategy only-if-needed bioio bioio-nd2 scikit-image scipy matplotlib
if errorlevel 1 (
    echo.
    echo Imaging-deps install failed. Re-run, or install manually:
    echo    "%PY%" -m pip install --upgrade-strategy only-if-needed bioio bioio-nd2 scikit-image scipy matplotlib
    pause & exit /b 1
)

echo.
"%PY%" -c "import bioio, bioio_nd2, skimage, scipy, matplotlib; print('imaging deps OK')"
if errorlevel 1 ( echo imaging-deps import still failing. & pause & exit /b 1 )

echo.
echo Done. This env can now query FMS, read images (nd2/czi/tiff/zarr), and run the
echo alignment/QC scripts. You only need to run this once.
pause
