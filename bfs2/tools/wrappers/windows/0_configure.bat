@echo off
REM ===========================================================================
REM  0_configure.bat
REM  Set + REMEMBER the BFS installer folder the other scripts use. Prompts default
REM  to the last saved value (or the built-in default the first time). Run once per
REM  workstation, or again after installing a new BFS version. Every 1-9 script
REM  reads this.
REM
REM  A source checkout is no longer needed: the workflow tools ship inside the
REM  installed package (bfs2.tools), so the scripts run straight off the install.
REM ===========================================================================
setlocal

set "BFS=C:\dev\BFS2_2.26.1_3.14\BFS"
if defined BFS_INSTALL_PATH set "BFS=%BFS_INSTALL_PATH%"
echo BFS installer folder (contains .venv, models, project).
set /p "BFS=  BFS install path [%BFS%]: "
set "BFS=%BFS:"=%"

REM  Strip a trailing backslash: setx "C:\dev\BFS\" escapes the closing quote and
REM  stores C:\dev\BFS" — every later script then builds broken paths.
REM  ...but never on a drive root: "C:\" would become "C:", which cmd reads as
REM  "current directory on drive C", so a later `pushd "%%BFS%%"` lands wherever the
REM  shell happened to be instead of the root.
if "%BFS:~-1%"=="\" if not "%BFS:~1%"==":\" set "BFS=%BFS:~0,-1%"

REM  Validate before saving so a typo surfaces here, not two scripts later.
if not exist "%BFS%\" ( echo ERROR: BFS install path not found: "%BFS%" & pause & exit /b 1 )

setx BFS_INSTALL_PATH "%BFS%" >nul
echo.
echo Saved. New terminals default to:
echo    BFS = %BFS%
echo (already-open windows keep the old values until reopened.)
pause
