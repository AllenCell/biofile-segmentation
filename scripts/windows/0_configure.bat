@echo off
REM ===========================================================================
REM  0_configure.bat
REM  Set + REMEMBER the paths the other scripts use: the BFS installer folder and
REM  the source checkout. Prompts default to the last saved values (or the built-in
REM  defaults the first time). Run once per workstation, or again to update a path
REM  (e.g. after installing a new BFS version). Every 1-9 script reads these.
REM ===========================================================================
setlocal

set "BFS=C:\dev\BFS2_2.26.1_3.14\BFS"
if defined BFS_INSTALL_PATH set "BFS=%BFS_INSTALL_PATH%"
set "SRC=C:\dev\BFS2_main_source_aicsfiles\BFS"
if defined BFS_SRC_PATH set "SRC=%BFS_SRC_PATH%"

echo BFS installer folder (contains .venv, models, project).
set /p "BFS=  BFS install path [%BFS%]: "
set "BFS=%BFS:"=%"
echo.
echo Source checkout (contains scripts\ and .claude\).
set /p "SRC=  Source path [%SRC%]: "
set "SRC=%SRC:"=%"

setx BFS_INSTALL_PATH "%BFS%" >nul
setx BFS_SRC_PATH "%SRC%" >nul
echo.
echo Saved. New terminals default to:
echo    BFS = %BFS%
echo    SRC = %SRC%
echo (already-open windows keep the old values until reopened.)
pause
