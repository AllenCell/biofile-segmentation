@echo off
REM ===========================================================================
REM  6_cnr_report.bat
REM  Cross-batch QC: compare FL-channel CNR and brightfield intensity ranges
REM  across the preprocessing steps (raw -> black-ref -> attenuation -> denoise)
REM  and across plates, to decide empirically whether batch normalization is
REM  needed before label-free training. Run AFTER processing (bat 3 or 5).
REM  Writes cnr_report.csv + cnr_report_summary.csv under the project root.
REM ===========================================================================
setlocal

set "SRC=C:\dev\BFS2_main_source_aicsfiles\BFS"
if defined BFS_SRC_PATH set "SRC=%BFS_SRC_PATH%"
set "BFS=C:\dev\BFS2_2.26.1_3.14\BFS"
if defined BFS_INSTALL_PATH set "BFS=%BFS_INSTALL_PATH%"

set "PROJ_ROOT=%BFS%\project"
if defined BFS_LABELFREE_ROOT set "PROJ_ROOT=%BFS_LABELFREE_ROOT%"
if exist "%PROJ_ROOT%\no_batch_norm" set "PROJ_ROOT=%PROJ_ROOT%\no_batch_norm"

set "PY=%BFS%\.venv\Scripts\python.exe"
if not exist "%PY%" ( echo ERROR: Python not found at "%PY%" & pause & exit /b 1 )
if not exist "%SRC%\scripts\cnr_report.py" (
    echo ERROR: cnr_report.py not found under "%SRC%\scripts". Fix SRC at the top.
    pause & exit /b 1
)

echo Project root - where the PROCESSED plate folders live.
set /p "PROJ_ROOT=  Project root [%PROJ_ROOT%]: "
set "PROJ_ROOT=%PROJ_ROOT:"=%"
echo.
echo Which plates (barcodes)?  blank = all processed plates.
set "BARCODES=all"
set /p "BARCODES=  Barcodes [all]: "
echo.
echo Z-sampling stride (higher = faster, coarser). 1 = every slice.
set "STRIDE=4"
set /p "STRIDE=  Stride-Z [%STRIDE%]: "

echo.
"%PY%" "%SRC%\scripts\cnr_report.py" --project-root "%PROJ_ROOT%" --barcodes "%BARCODES%" --stride-z %STRIDE%
if errorlevel 1 ( echo. & echo CNR report reported problems ^(see above^). & pause & exit /b 1 )

echo.
echo Done. See %PROJ_ROOT%\cnr_report.csv and %PROJ_ROOT%\cnr_report_summary.csv
echo (the summary flags per step/role whether batch normalization is recommended).
pause
