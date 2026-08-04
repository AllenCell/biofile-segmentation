@echo off
REM ===========================================================================
REM  7_batch_norm.bat
REM  Per-plate DENOISE batch normalization. From each plate's denoise output it
REM  computes per FL channel:  out_min = the modal background (--nuclei-low-pct 0),
REM  out_max = P99.99 x (1 + headroom) (--out-max-percentile 99.99), raw_max =
REM  mult x median-per-slice-p99 of the pre-denoise step (--raw-max-mult-nuclei 3.13
REM  / --raw-max-mult-cyto 5.87) -- and writes these
REM  const_ch{ch}_* values (+ denoise_method=Constant Rescaling) into each plate's
REM  processing_parameters.csv so a denoise RE-RUN lands every plate in a consistent
REM  range (stable label-free training). Brightfield is report-only.
REM
REM  Flow:  process (bat 3/5)  ->  7_batch_norm  ->  re-run denoise (bat 3/5).
REM  Writes batch_norm_report.csv (+ _zscore.csv) with every chosen value (auditable).
REM ===========================================================================
setlocal

set "SRC=C:\dev\BFS2_main_source_aicsfiles\BFS"
if defined BFS_SRC_PATH set "SRC=%BFS_SRC_PATH%"
set "BFS=C:\dev\BFS2_2.26.1_3.14\BFS"
if defined BFS_INSTALL_PATH set "BFS=%BFS_INSTALL_PATH%"

set "PROJ_ROOT=%BFS%\project"
if defined BFS_LABELFREE_ROOT set "PROJ_ROOT=%BFS_LABELFREE_ROOT%"
REM  Default to the no_batch_norm run (analyze it, write the batch_norm params there).
if exist "%PROJ_ROOT%\no_batch_norm" set "PROJ_ROOT=%PROJ_ROOT%\no_batch_norm"

set "PY=%BFS%\.venv\Scripts\python.exe"
if not exist "%PY%" ( echo ERROR: Python not found at "%PY%" & pause & exit /b 1 )
if not exist "%SRC%\scripts\batch_norm.py" (
    echo ERROR: batch_norm.py not found under "%SRC%\scripts". Fix SRC at the top.
    pause & exit /b 1
)

echo Project root - where the PROCESSED (denoised) plate folders live.
set /p "PROJ_ROOT=  Project root [%PROJ_ROOT%]: "
set "PROJ_ROOT=%PROJ_ROOT:"=%"
echo.
echo Which plates (barcodes)?  blank = all processed plates.
set "BARCODES=all"
set /p "BARCODES=  Barcodes [all]: "
echo.
echo Headroom above P99 (fraction; 0.20 = 20%%). Higher leaves more range above P99
echo for mitotic DNA so its predicted probability stays above interphase.
set "HEADROOM=0.20"
set /p "HEADROOM=  Headroom [%HEADROOM%]: "
echo.
echo Dry run (compute + report only, do NOT edit params)?  [y/N]
set "DRY="
set /p "DRY=  Dry run [N]: "
set "DRY_ARG="
if /I "%DRY%"=="y" set "DRY_ARG=--dry-run"
echo.
echo Batch normalization compares plates, so it needs 2+ processed barcodes. Allow a
echo single plate anyway (normalizes it against itself)?  [y/N]
set "SINGLE="
set /p "SINGLE=  Allow single plate [N]: "
set "SINGLE_ARG="
if /I "%SINGLE%"=="y" set "SINGLE_ARG=--allow-single"

echo.
"%PY%" "%SRC%\scripts\batch_norm.py" --project-root "%PROJ_ROOT%" --barcodes "%BARCODES%" --headroom %HEADROOM% %DRY_ARG% %SINGLE_ARG%
if errorlevel 1 ( echo. & echo Batch-norm reported problems ^(see above^). & pause & exit /b 1 )

echo.
echo Done. See %PROJ_ROOT%\batch_norm_report.csv and %PROJ_ROOT%\batch_norm_zscore.csv .
echo If applied, RE-RUN denoise (bat 3 or 5) so the new const_ch recast takes effect.
pause
