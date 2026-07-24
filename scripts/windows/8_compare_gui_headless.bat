@echo off
REM ===========================================================================
REM  8_compare_gui_headless.bat
REM  Verify GUI-mode processing and this headless bfs-batch path produce IDENTICAL
REM  outputs. Point it at the two project roots (one processed in the GUI, one by
REM  bats 3/5). Per step (raw -> black-ref -> attenuation -> denoise), per scene,
REM  per channel it reports max/mean abs diff, MSE, Pearson r + identical flag, and
REM  compares the ProcessingLogs (normalized) so every step can be diffed directly.
REM  Writes compare_report.csv (+ _logs.csv).
REM ===========================================================================
setlocal

set "SRC=C:\dev\BFS2_main_source_aicsfiles\BFS"
if defined BFS_SRC_PATH set "SRC=%BFS_SRC_PATH%"
set "BFS=C:\dev\BFS2_2.26.1_3.14\BFS"
if defined BFS_INSTALL_PATH set "BFS=%BFS_INSTALL_PATH%"

set "ROOT=%BFS%\project"
if defined BFS_LABELFREE_ROOT set "ROOT=%BFS_LABELFREE_ROOT%"
REM  Default: compare the no_batch_norm run vs the batch_norm run (or point GUI at a GUI-processed root).
set "GUI=%ROOT%\no_batch_norm"
set "HEADLESS=%ROOT%\batch_norm"

set "PY=%BFS%\.venv\Scripts\python.exe"
if not exist "%PY%" ( echo ERROR: Python not found at "%PY%" & pause & exit /b 1 )
if not exist "%SRC%\scripts\compare_processing.py" (
    echo ERROR: compare_processing.py not found under "%SRC%\scripts". Fix SRC at the top.
    pause & exit /b 1
)

echo GUI-processed project root (or a single ^<barcode^> folder).
set /p "GUI=  GUI root [%GUI%]: "
set "GUI=%GUI:"=%"
echo.
echo Headless (bat 3/5) project root.
set /p "HEADLESS=  Headless root [%HEADLESS%]: "
set "HEADLESS=%HEADLESS:"=%"
echo.
echo Which plates (barcodes)?  blank = all common plates.
set "BARCODES=all"
set /p "BARCODES=  Barcodes [all]: "
echo.
echo Max abs diff still counted as a match (0 = require bit-identical).
set "TOL=0"
set /p "TOL=  Tolerance [0]: "

echo.
"%PY%" "%SRC%\scripts\compare_processing.py" --gui "%GUI%" --headless "%HEADLESS%" --barcodes "%BARCODES%" --tol %TOL%
if errorlevel 2 ( echo. & echo Outputs DIFFER ^(see above / compare_report.csv^). & pause & exit /b 2 )
if errorlevel 1 ( echo. & echo Compare reported a problem ^(see above^). & pause & exit /b 1 )

echo.
echo Done. See %HEADLESS%\compare_report.csv and %HEADLESS%\compare_report_logs.csv
pause
