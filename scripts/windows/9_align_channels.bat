@echo off
REM ===========================================================================
REM  9_align_channels.bat
REM  Camera/channel alignment for label-free training. Per barcode: loads the bead
REM  calibration image (from <barcode>.beads_source.json written by bat 2), registers
REM  each FL channel (default 488,640) to the pristine BRIGHTFIELD reference, saves the
REM  transform (configs\channel_alignment.json), reports pre/post alignment stats +
REM  radial residual profile + before/after images, and applies the transform to the
REM  DENOISED FL TIFFs of every stack (brightfield untouched).
REM
REM  Run AFTER processing (3/5) and BEFORE 4_train_labelfree, on the run you'll train.
REM ===========================================================================
setlocal

set "SRC=C:\dev\BFS2_main_source_aicsfiles\BFS"
if defined BFS_SRC_PATH set "SRC=%BFS_SRC_PATH%"
set "BFS=C:\dev\BFS2_2.26.1_3.14\BFS"
if defined BFS_INSTALL_PATH set "BFS=%BFS_INSTALL_PATH%"

set "PROJ_ROOT=%BFS%\project"
if defined BFS_LABELFREE_ROOT set "PROJ_ROOT=%BFS_LABELFREE_ROOT%"
REM  Align the run you'll train on (batch_norm if present, else no_batch_norm).
if exist "%PROJ_ROOT%\batch_norm" ( set "PROJ_ROOT=%PROJ_ROOT%\batch_norm" ) else ( if exist "%PROJ_ROOT%\no_batch_norm" set "PROJ_ROOT=%PROJ_ROOT%\no_batch_norm" )

set "PY=%BFS%\.venv\Scripts\python.exe"
if not exist "%PY%" ( echo ERROR: Python not found at "%PY%" & pause & exit /b 1 )
if not exist "%SRC%\scripts\align_channels.py" (
    echo ERROR: align_channels.py not found under "%SRC%\scripts". Fix SRC at the top.
    pause & exit /b 1
)

echo Inspect calibration straight from GitHub issues? Enter an issue range/list (e.g. 69-76)
echo to load each issue's bead image and score it (no processing needed) -- good for a
echo cross-scope record. Leave blank to align the PROCESSED projects instead.
set "ISSUES="
set /p "ISSUES=  Issues [blank=processed]: "
set "ISSUES_ARG="
if not "%ISSUES%"=="" (
    set "ISSUES_ARG=--issues %ISSUES%"
    if "%GITHUB_TOKEN%"=="" set /p GITHUB_TOKEN=Enter GitHub SSO token (fine-grained PAT):
)
echo.
echo Project root - where the PROCESSED (denoised) plate folders live (ignored in issues mode).
set /p "PROJ_ROOT=  Project root [%PROJ_ROOT%]: "
set "PROJ_ROOT=%PROJ_ROOT:"=%"
echo.
echo Which plates (barcodes)?  blank = all.
set "BARCODES=all"
set /p "BARCODES=  Barcodes [all]: "
echo.
echo FL channels to align to brightfield (names, comma-separated).
set "CHANNELS=488,640"
set /p "CHANNELS=  Channels [488,640]: "
echo.
echo Transform:  translation (rigid, default) ^| affine (full 3D, corrects rotation/scale)
set "TRANSFORM=translation"
set /p "TRANSFORM=  Transform [translation]: "
echo.
echo Dry run (compute + report + images only, do NOT modify TIFFs)?  [y/N]
set "DRY="
set /p "DRY=  Dry run [N]: "
set "DRY_ARG="
if /I "%DRY%"=="y" set "DRY_ARG=--dry-run"

echo.
"%PY%" "%SRC%\scripts\align_channels.py" --project-root "%PROJ_ROOT%" --barcodes "%BARCODES%" %ISSUES_ARG% --align-channels "%CHANNELS%" --transform %TRANSFORM% --check-all-beads %DRY_ARG%
if errorlevel 1 ( echo. & echo Alignment reported problems ^(see above^). & pause & exit /b 1 )

echo.
echo Done. See %PROJ_ROOT%\alignment_report.csv, per-barcode configs\channel_alignment.json,
echo configs\alignment_images\ (before/after), and configs\alignment_radial_*.json.
pause
