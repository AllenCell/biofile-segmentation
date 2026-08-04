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
REM  Strip quotes FIRST, before %ISSUES% is expanded anywhere else. A typed value
REM  like 1"&calc&"2 closes the quotes of the very next `if not "%ISSUES%"==""` and
REM  runs calc before any validation happens — quoting the echo below is not enough
REM  when the value can supply its own quote. With quotes gone, the surrounding ones
REM  keep every remaining metacharacter inert. Same guard as 2_build_filelists.
set "ISSUES=%ISSUES:"=%"
REM  Validate through PowerShell reading $env:ISSUES, so the value is never placed on
REM  a cmd command line at all. The previous `echo "%ISSUES%"| findstr ... >nul && (...)`
REM  carried FIVE quotes: cmd was still inside the quoted region when it reached the
REM  redirection and the conditional, so both became literal findstr arguments and the
REM  rejection branch never fired. Escaping a quote inside a findstr class cannot be
REM  made to balance on one line, so the pipe is gone entirely.
REM  The guard is FLAT (goto + label), NOT an `if not "%ISSUES%"=="" ( ... )` block:
REM  cmd parses a ( ) block as one unit, so a label inside it is unreachable. That
REM  means there is no paren to close after :issues_ok - a leftover ")" here is a
REM  hard syntax error that aborts the whole script on the very first run.
if "%ISSUES%"=="" goto :issues_ok
powershell -NoProfile -Command "exit ([int]($env:ISSUES -notmatch '^[0-9,!-]+$'))"
if errorlevel 1 ( echo ERROR: Issues may contain only digits, commas, hyphens and '!'. & pause & exit /b 1 )
:issues_ok
set "ISSUES_ARG="
REM  Quote the value at the call site too, so whitespace can't split the argument.
if not "%ISSUES%"=="" set "ISSUES_ARG=--issues "%ISSUES%""
REM  The prompt and its check must NOT sit inside a ( ) block: cmd expands a whole
REM  parenthesised block in one pass, so the %GITHUB_TOKEN% written by the `for`
REM  would still read as its pre-block (empty) value and the run would abort even
REM  after a valid PAT was typed. Plain gotos keep each line expanded as it runs.
if "%ISSUES%"=="" goto :have_token
if not "%GITHUB_TOKEN%"=="" goto :have_token
REM  Masked prompt: set /p would echo the PAT in plaintext.
for /f "usebackq delims=" %%p in (`powershell -NoProfile -Command "$s=Read-Host -AsSecureString 'Enter GitHub SSO token (fine-grained PAT)'; [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($s))"`) do set "GITHUB_TOKEN=%%p"
if "%GITHUB_TOKEN%"=="" ( echo ERROR: no token given. & pause & exit /b 1 )
:have_token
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
