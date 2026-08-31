@echo off
REM ===========================================================================
REM  2_build_filelists_from_issues.bat
REM  Pull the dataset-tracking GitHub issues, query FMS per barcode, and write a
REM  per-barcode, channel-layout-CORRECTED processing_parameters.csv + filelists
REM  under <BFS>\project\<barcode>\ .  These are ready for GUI tuning per dataset
REM  and for headless bfs batch.  Double-click to run.
REM
REM  Requires: 1_install_aicsfiles.bat already run, LabKey login done in a browser,
REM            \\allen mapped, and a GitHub SSO token (fine-grained PAT).
REM ===========================================================================
setlocal

REM  ---- Defaults (press Enter at each prompt to accept) ----
set "BFS=C:\dev\BFS2_2.26.1_3.14\BFS"
if defined BFS_INSTALL_PATH set "BFS=%BFS_INSTALL_PATH%"
set "REPO=AllenCell/lumenoid-program"
set "LABEL=dataset"
REM  No installer creates %BFS%\configs\ — the shipped canonical CSV is the one inside
REM  the package (which install.ps1 patches with the CP3 paths). Prefer a tuned copy
REM  under %BFS%\configs\ if the user made one, then the installed package. There is
REM  deliberately no source-checkout candidate: the tools ship inside bfs2.
set "BASE_PARAMS=%BFS%\configs\processing_parameters.csv"
if not exist "%BASE_PARAMS%" set "BASE_PARAMS=%BFS%\bfs2\config\processing_parameters.csv"
REM  Resolve the packaged CSV out-of-band. This CANNOT be a `for /f ... in (`cmd`)`
REM  one-liner: the leading "" flips cmd's quote parity, so the -c payload lands
REM  OUTSIDE the quoted region and its parentheses close the in-clause early, at the
REM  first `)` -- cmd then reports `.parent/... was unexpected at this time`. Writing
REM  to a temp file keeps the snippet fully quoted and needs no nesting at all.
if exist "%BASE_PARAMS%" goto :base_params_done
REM  Unique per-run name: a fixed %TEMP% file lets two concurrent runs truncate or read
REM  each other's output, and `>` follows a pre-existing reparse point at that path.
set "BFS_BP_TMP=%TEMP%\bfs2_base_params_%RANDOM%%RANDOM%.txt"
"%BFS%\.venv\Scripts\python.exe" -c "import bfs2.config,pathlib;print(pathlib.Path(bfs2.config.__file__).parent/'processing_parameters.csv')" >"%BFS_BP_TMP%" 2>nul
if exist "%BFS_BP_TMP%" set /p BASE_PARAMS=<"%BFS_BP_TMP%"
del "%BFS_BP_TMP%" >nul 2>&1
set "BFS_BP_TMP="
:base_params_done
set "OUTPUT_ROOT=%BFS%\project"
set "SELECT_FIRST="
set "CHANNELS_SCOPE=fl+bf"

set "PY=%BFS%\.venv\Scripts\python.exe"

if not exist "%PY%" ( echo ERROR: Python not found at "%PY%" & pause & exit /b 1 )

REM  ---- Prompt: which issues to build ----
echo Which issues to build?  Examples:
echo    (blank) = every open '%LABEL%' issue
echo    69-76   = a range of issue numbers
echo    69,71,74 = a specific list      69-76,!70 = a range minus one
echo    3500008771 = a single plate barcode
set "ISSUES="
set /p "ISSUES=  Issues [all]: "
REM  ---- Validate ISSUES before it is interpolated into commands ----
REM  Blank = all. Otherwise allow only digits, commas, hyphens and '!'; reject
REM  anything with shell metacharacters (& | > < " etc). findstr returns 0 when it
REM  FINDS a disallowed char, so that branch is the reject path.
REM  Strip quotes FIRST, before %ISSUES% is expanded anywhere else. Quoting the echo
REM  is not enough when the value can supply its own quote: `1"&calc&"2` closes the
REM  quotes of the very next `if not "%ISSUES%"==""` and runs calc before findstr
REM  ever sees the value. With quotes gone, the surrounding ones keep every remaining
REM  metacharacter inert.
REM  `set "VAR="` UNSETS the variable, and `set /p` leaves it untouched when the
REM  user just presses Enter - so it is still UNDEFINED here. `%VAR:"=%` does not
REM  expand for an undefined variable: it yields the literal `"=`, which then turns
REM  the next `if ..."%ISSUES%"=="" ...` into `if ...""="=="" ...` - a hard parse
REM  error ("was unexpected at this time") on the documented blank/default path.
REM  Guard the dequote with `if defined` so blank stays blank.
if defined ISSUES set "ISSUES=%ISSUES:"=%"
REM  The prompt shows [all] as the default, so accept a typed `all` as blank too.
if /i "%ISSUES%"=="all" set "ISSUES="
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

REM  ---- Prompt: the TUNED base params CSV ----
echo.
echo Tuned processing_parameters.csv to use as the base (must EXIST before this build;
echo channel name + index are looked up per barcode from FMS). Press Enter for the
echo installer default. Do NOT point at a per-barcode output under the output root.
set /p "BASE_PARAMS=  Base params CSV [%BASE_PARAMS%]: "
set "BASE_PARAMS=%BASE_PARAMS:"=%"
if not exist "%BASE_PARAMS%" ( echo ERROR: base params CSV not found at "%BASE_PARAMS%". & pause & exit /b 1 )

REM  ---- Prompt: where to write the per-dataset output folders ----
echo.
echo Output root - each dataset is written to ^<root^>\^<barcode^>\ .
set /p "OUTPUT_ROOT=  Output root [%OUTPUT_ROOT%]: "
set "OUTPUT_ROOT=%OUTPUT_ROOT:"=%"

REM  ---- Prompt: stacks per plate (blank = all positions) ----
echo.
echo Stacks (positions) per plate to select. Blank = all; e.g. 5 for a quick run.
set /p "SELECT_FIRST=  Stacks per plate [all]: "
REM  ---- Validate SELECT_FIRST before it is interpolated into commands ----
REM  Blank = all. Otherwise it must be a positive integer. Dequoted first for the
REM  same reason as ISSUES above. [1-9][0-9]* rather than [0-9][0-9]*: 0 stacks is
REM  not a shorter run, it selects nothing.
REM  `set "VAR="` UNSETS the variable, and `set /p` leaves it untouched when the
REM  user just presses Enter - so it is still UNDEFINED here. `%VAR:"=%` does not
REM  expand for an undefined variable: it yields the literal `"=`, which then turns
REM  the next `if ..."%SELECT_FIRST%"=="" ...` into `if ...""="=="" ...` - a hard parse
REM  error ("was unexpected at this time") on the documented blank/default path.
REM  Guard the dequote with `if defined` so blank stays blank.
if defined SELECT_FIRST set "SELECT_FIRST=%SELECT_FIRST:"=%"
REM  The prompt shows [all] as the default, so accept a typed `all` as blank too.
if /i "%SELECT_FIRST%"=="all" set "SELECT_FIRST="
if not "%SELECT_FIRST%"=="" (
    echo "%SELECT_FIRST%"| findstr /r "^\"[1-9][0-9]*\"$" >nul || ( echo ERROR: Stacks must be a positive integer. & pause & exit /b 1 )
)

REM  channels_to_process = fl+bf (all fluorescent + brightfield). The black-reference,
REM  z-attenuation and denoise steps are auto-set to the FL channels only (their GUI
REM  checkboxes). No prompt needed.

REM  GitHub SSO token: reuse GITHUB_TOKEN from the environment (persisted from a
REM  previous run), else prompt once and offer to save it to your Windows user
REM  environment so you never re-enter it.
echo.
if not "%GITHUB_TOKEN%"=="" goto :have_token
REM  Prompt for the PAT with a MASKED PowerShell Read-Host so it is not echoed to
REM  the console (set /p would show the secret in plaintext as you type / on screen).
for /f "usebackq delims=" %%p in (`powershell -NoProfile -Command "$s=Read-Host -AsSecureString 'Enter GitHub SSO token (fine-grained PAT)'; [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($s))"`) do set "GITHUB_TOKEN=%%p"
if "%GITHUB_TOKEN%"=="" ( echo ERROR: no token given. & pause & exit /b 1 )
choice /C YN /N /M "Save this token to your Windows user environment so you don't re-enter it? [Y/N] "
if errorlevel 2 goto :have_token
setx GITHUB_TOKEN "%GITHUB_TOKEN%" >nul
echo   Saved (GITHUB_TOKEN in your user environment). New windows pick it up automatically.
echo   Note: stored in plaintext in your user registry. Remove it later by running
echo   clear_github_token.bat.
:have_token

set "SELECT_ARG="
if not "%SELECT_FIRST%"=="" set "SELECT_ARG=--select-first %SELECT_FIRST%"
set "ISSUES_ARG="
if not "%ISSUES%"=="" set "ISSUES_ARG=--issues "%ISSUES%""

echo.
echo Building filelists + per-barcode params from %REPO% (label=%LABEL%, issues=%ISSUES%, scope=%CHANNELS_SCOPE%) ...
echo.
"%PY%" -m bfs2.tools.build_filelists_from_issues --repo "%REPO%" --label "%LABEL%" --skip-done %ISSUES_ARG% --base-params "%BASE_PARAMS%" --output-root "%OUTPUT_ROOT%" --channels-scope "%CHANNELS_SCOPE%" --variants "windows,linux,beaker" --file-type "nd2,czi" %SELECT_ARG%
if errorlevel 1 ( echo. & echo Build reported failures ^(see above^). & pause & exit /b 1 )

REM  Remember where we built so 3_batch_process / 4_train / 5_process_and_train default here.
setx BFS_LABELFREE_ROOT "%OUTPUT_ROOT%" >nul

echo.
echo Done. Per-dataset folders written under:
echo    %OUTPUT_ROOT%\^<barcode^>\
echo Each has ^<barcode^>.processing_parameters.csv (channels remapped for THAT plate),
echo the windows/linux/beaker filelists, and a configs\ copy for training.
echo Open a barcode's processing_parameters.csv in the BFS GUI to tune per dataset.
pause
