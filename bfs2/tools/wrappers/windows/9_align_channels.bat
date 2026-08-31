@echo off
REM ===========================================================================
REM  9_align_channels.bat
REM  Camera/channel alignment for label-free training. Per barcode: loads the bead
REM  calibration image (from <barcode>.beads_source.json written by bat 2), splits the
REM  channels into the REFERENCE CAMERA (never warped) and everything else, registers each
REM  remaining channel onto the reference with an affine transform, saves it
REM  (configs\channel_alignment.json + configs\channel_alignment.csv), writes bead QC once
REM  per bead dataset (configs\bead_qc\), and applies the transform to the DENOISED TIFFs
REM  of every stack, cropping all preprocessing outputs to the same dims.
REM
REM  Run AFTER processing (3/5) and BEFORE 4_train_labelfree, on the run you'll train.
REM ===========================================================================
setlocal

set "BFS=C:\dev\BFS2_2.26.1_3.14\BFS"
if defined BFS_INSTALL_PATH set "BFS=%BFS_INSTALL_PATH%"

set "PROJ_ROOT=%BFS%\project"
if defined BFS_LABELFREE_ROOT set "PROJ_ROOT=%BFS_LABELFREE_ROOT%"
REM  Align the run you'll train on (batch_norm if present, else no_batch_norm).
if exist "%PROJ_ROOT%\batch_norm" ( set "PROJ_ROOT=%PROJ_ROOT%\batch_norm" ) else ( if exist "%PROJ_ROOT%\no_batch_norm" set "PROJ_ROOT=%PROJ_ROOT%\no_batch_norm" )

set "PY=%BFS%\.venv\Scripts\python.exe"
if not exist "%PY%" ( echo ERROR: Python not found at "%PY%" & pause & exit /b 1 )
REM  Issues mode does not use the console, so the existence check lives in that branch below.
set "BFSEXE=%BFS%\.venv\Scripts\bfs.exe"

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
REM  `set "VAR="` UNSETS the variable and `set /p` leaves it untouched when the user
REM  just presses Enter, so it is still UNDEFINED here. `%VAR:"=%` does not expand for
REM  an undefined variable - it yields the literal `"=`, which turns the next
REM  `if not "%ISSUES%"=="" ...` into `if not ""="=="" ...`: a hard parse error
REM  ("was unexpected at this time") on the DOCUMENTED blank/default path.
if defined ISSUES set "ISSUES=%ISSUES:"=%"
REM  The prompt shows [processed] as the default; a typed `processed` is not a real
REM  channel name (both args default to "" and expect names from image metadata),
REM  so treat it as blank rather than passing it through as a literal.
if /i "%ISSUES%"=="processed" set "ISSUES="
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
REM  Strip typed quotes on the free-text prompts, exactly as ISSUES/PROJ_ROOT above do: an
REM  unbalanced quote in the value closes the quoting of the very next `if "%VAR%"==""` and
REM  hands the remainder of that line to cmd as commands. The transform value is validated
REM  by `bfs align` itself, so there is no allowlist to duplicate here.
set "BARCODES=all"
set /p "BARCODES=  Barcodes [all]: "
set "BARCODES=%BARCODES:"=%"
echo.
echo Channels to transform (names, comma-separated).  'auto' = every channel NOT on the
echo reference camera. Names come from image metadata, so any naming convention works.
set "CHANNELS=auto"
set /p "CHANNELS=  Channels [auto]: "
set "CHANNELS=%CHANNELS:"=%"
echo.
echo Reference-camera channels - never warped (blank = auto-detect).
set "REFCAM="
set /p "REFCAM=  Reference camera [auto]: "
REM  `set "VAR="` UNSETS the variable and `set /p` leaves it untouched when the user
REM  just presses Enter, so it is still UNDEFINED here. `%VAR:"=%` does not expand for
REM  an undefined variable - it yields the literal `"=`, which turns the next
REM  `if not "%REFCAM%"=="" ...` into `if not ""="=="" ...`: a hard parse error
REM  ("was unexpected at this time") on the DOCUMENTED blank/default path.
if defined REFCAM set "REFCAM=%REFCAM:"=%"
REM  The prompt shows [auto] as the default; a typed `auto` is not a real
REM  channel name (both args default to "" and expect names from image metadata),
REM  so treat it as blank rather than passing it through as a literal.
if /i "%REFCAM%"=="auto" set "REFCAM="
set "REFCAM_ARG="
if not "%REFCAM%"=="" set "REFCAM_ARG=--ref-camera-channels "%REFCAM%""
echo.
echo Reference channel the fit registers against - a FLUORESCENCE channel on the
echo reference camera (blank = auto-detect).
set "REFCH="
set /p "REFCH=  Reference channel [auto]: "
REM  `set "VAR="` UNSETS the variable and `set /p` leaves it untouched when the user
REM  just presses Enter, so it is still UNDEFINED here. `%VAR:"=%` does not expand for
REM  an undefined variable - it yields the literal `"=`, which turns the next
REM  `if not "%REFCH%"=="" ...` into `if not ""="=="" ...`: a hard parse error
REM  ("was unexpected at this time") on the DOCUMENTED blank/default path.
if defined REFCH set "REFCH=%REFCH:"=%"
REM  The prompt shows [auto] as the default; a typed `auto` is not a real
REM  channel name (both args default to "" and expect names from image metadata),
REM  so treat it as blank rather than passing it through as a literal.
if /i "%REFCH%"=="auto" set "REFCH="
set "REFCH_ARG="
if not "%REFCH%"=="" set "REFCH_ARG=--ref-channel "%REFCH%""
echo.
echo Transform:  affine (default, corrects rotation/scale/shear) ^| translation (rigid)
set "TRANSFORM=affine"
set /p "TRANSFORM=  Transform [affine]: "
set "TRANSFORM=%TRANSFORM:"=%"
echo.
echo Bead QC (detection overlay, Z-binned zoom montages, before/after) is written once per
echo bead dataset and skipped afterwards. Skip it entirely?  [y/N]
set "NOQC="
set /p "NOQC=  Skip QC [N]: "
set "QC_ARG="
if /I "%NOQC%"=="y" set "QC_ARG=--no-qc"
echo.
echo Dry run (compute + report + images only, do NOT modify TIFFs)?  [y/N]
set "DRY="
set /p "DRY=  Dry run [N]: "
set "DRY_ARG="
if /I "%DRY%"=="y" set "DRY_ARG=--dry-run"

echo.
if not "%ISSUES%"=="" (
    REM  Issue-inspection mode: scores bead images straight from GitHub issues. Ships with the
    REM  package like everything else, so no source checkout is needed - it just needs FMS/GitHub
    REM  access.
    "%PY%" -m bfs2.tools.align_channels %ISSUES_ARG% --align-channels "%CHANNELS%" %REFCAM_ARG% %REFCH_ARG% --transform "%TRANSFORM%" --check-all-beads %QC_ARG%
) else (
    REM  Normal path: the installed console. No source checkout required.
    if not exist "%BFSEXE%" ( echo ERROR: bfs console not found at "%BFSEXE%" & pause & exit /b 1 )
    "%BFSEXE%" align --project-root "%PROJ_ROOT%" --barcodes "%BARCODES%" --align-channels "%CHANNELS%" %REFCAM_ARG% %REFCH_ARG% --transform "%TRANSFORM%" --check-all-beads %QC_ARG% %DRY_ARG%
)
if errorlevel 1 ( echo. & echo Alignment reported problems ^(see above^). & pause & exit /b 1 )

echo.
echo Done. See %PROJ_ROOT%\alignment_report.csv, and per barcode:
echo   configs\channel_alignment.json  (applied by the pipeline)
echo   configs\channel_alignment.csv   (readable record of the fitted equations)
echo   configs\bead_qc\                (detection overlay, zoom montages, before/after)
pause
