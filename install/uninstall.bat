@echo off
REM =============================================================================
REM BFS2 Uninstallation Script for Windows (CMD)
REM =============================================================================
REM This is a wrapper that calls the PowerShell uninstallation script.
REM For more options, run: powershell -ExecutionPolicy Bypass -File uninstall.ps1 -Help
REM
REM Options:
REM   --all             Also delete the entire BFS folder
REM   --force           Skip confirmation prompts
REM   --keep-processes  Do not stop python/streamlit/napari processes
REM   --help            Show this help message
REM =============================================================================

echo.
echo =============================================
echo   BFS2 Uninstallation Script (Windows)
echo =============================================
echo.

REM Check if PowerShell is available
where powershell >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo ERROR: PowerShell is required but not found.
    echo Please install PowerShell or run uninstall.ps1 directly.
    exit /b 1
)

REM Parse arguments and pass to PowerShell
set "ARGS="
:parse_args
if "%~1"=="" goto run_ps
if /i "%~1"=="--all" (
    set "ARGS=%ARGS% -All"
    shift
    goto parse_args
)
if /i "%~1"=="--force" (
    set "ARGS=%ARGS% -Force"
    shift
    goto parse_args
)
if /i "%~1"=="--keep-processes" (
    set "ARGS=%ARGS% -KeepProcesses"
    shift
    goto parse_args
)
if /i "%~1"=="--help" (
    echo Usage: uninstall.bat [options]
    echo.
    echo Options:
    echo   --all             Also delete the entire BFS folder
    echo   --force           Skip confirmation prompts
    echo   --keep-processes  Do not stop python/streamlit/napari processes
    echo   --help            Show this help message
    echo.
    echo Examples:
    echo   uninstall.bat                 Remove generated artifacts, keep source
    echo   uninstall.bat --all           Remove BFS folder entirely
    echo   uninstall.bat --all --force   Non-interactive full removal
    exit /b 0
)
shift
goto parse_args

:run_ps
echo Running PowerShell uninstaller...
echo.
powershell -ExecutionPolicy Bypass -File "%~dp0uninstall.ps1" %ARGS%

if %ERRORLEVEL% neq 0 (
    echo.
    echo Uninstallation failed with error code %ERRORLEVEL%
    exit /b %ERRORLEVEL%
)
