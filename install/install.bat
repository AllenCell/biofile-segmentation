@echo off
REM =============================================================================
REM BFS2 Installation Script for Windows (CMD)
REM =============================================================================
REM This is a wrapper that calls the PowerShell installation script.
REM For more options, run: powershell -ExecutionPolicy Bypass -File install.ps1 -Help
REM
REM Options:
REM   --no-gpu       Skip GPU/CUDA dependencies
REM   --dev          Include development dependencies
REM   --python VER   Specify Python version (3.12, 3.13, 3.14, 3.14t)
REM   --no-prompt    Skip interactive prompts (use defaults)
REM   --no-cp3       Skip creating the Cellpose 3 denoising environment
REM   --help         Show this help message
REM =============================================================================

echo.
echo =============================================
echo   BFS2 Installation Script (Windows)
echo =============================================
echo.

REM Check if PowerShell is available
where powershell >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo ERROR: PowerShell is required but not found.
    echo Please install PowerShell or run install.ps1 directly.
    exit /b 1
)

REM Parse arguments and pass to PowerShell
set "ARGS="
:parse_args
if "%~1"=="" goto run_ps
if /i "%~1"=="--no-gpu" (
    set "ARGS=%ARGS% -NoGpu"
    shift
    goto parse_args
)
if /i "%~1"=="--dev" (
    set "ARGS=%ARGS% -Dev"
    shift
    goto parse_args
)
if /i "%~1"=="--no-prompt" (
    set "ARGS=%ARGS% -NoPrompt"
    shift
    goto parse_args
)
if /i "%~1"=="--no-cp3" (
    set "ARGS=%ARGS% -NoCp3"
    shift
    goto parse_args
)
if /i "%~1"=="--python" (
    set "ARGS=%ARGS% -PythonVersion %~2"
    shift
    shift
    goto parse_args
)
if /i "%~1"=="--help" (
    echo Usage: install.bat [options]
    echo.
    echo Options:
    echo   --no-gpu       Skip GPU/CUDA dependencies
    echo   --dev          Include development dependencies
    echo   --python VER   Specify Python version
    echo                  Valid: 3.12, 3.13, 3.14, 3.14t ^(free-threading^)
    echo   --no-prompt    Skip interactive prompts ^(use defaults^)
    echo   --no-cp3       Skip Cellpose 3 denoising environment
    echo   --help         Show this help message
    echo.
    echo Python Versions:
    echo   3.12   Python 3.12.8 - Stable, widely tested
    echo   3.13   Python 3.13.1 - Current stable ^(recommended^)
    echo   3.14   Python 3.14.2 - Latest stable
    echo   3.14t  Python 3.14.2 free-threading ^(no GIL, experimental^)
    echo.
    echo Examples:
    echo   install.bat                     Interactive installation
    echo   install.bat --python 3.13       Use Python 3.13.1
    echo   install.bat --python 3.14       Use Python 3.14.2
    echo   install.bat --python 3.14t      Use Python 3.14.2 free-threading
    echo   install.bat --no-gpu --dev      CPU-only with dev tools
    echo   install.bat --no-prompt         Non-interactive with defaults
    echo   install.bat --no-cp3            Skip CP3 denoising environment
    exit /b 0
)
shift
goto parse_args

:run_ps
echo Running PowerShell installer...
echo.
powershell -ExecutionPolicy Bypass -File "%~dp0install.ps1" %ARGS%

if %ERRORLEVEL% neq 0 (
    echo.
    echo Installation failed with error code %ERRORLEVEL%
    exit /b %ERRORLEVEL%
)

echo.
echo To activate the environment in CMD:
echo   .venv\Scripts\activate.bat
echo.
