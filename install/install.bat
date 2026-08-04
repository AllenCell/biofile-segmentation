@echo off
REM =============================================================================
REM BFS2 Installation Script for Windows (CMD)
REM =============================================================================
REM This is a wrapper that calls the PowerShell installation script.
REM Run install.bat --help for the option list (install.ps1 declares no -Help switch).
REM
REM Options:
REM   --no-gpu         Skip GPU/CUDA dependencies
REM   --dev            Include development dependencies
REM   --python VER     Specify Python version (3.13, 3.14, 3.14t)
REM   --no-prompt      Skip interactive prompts (use defaults)
REM   --no-cp3         Skip creating the Cellpose 3 denoising environment
REM   --models PATH    Bundled models folder to copy in (needed by 4_/5_ label-free)
REM   --system-python  Use the system Python instead of downloading one
REM   --python-path P  Full path to a specific Python executable
REM   --help           Show this help message
REM =============================================================================

REM setlocal so ARGS doesn't leak into the calling shell.
setlocal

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
REM  The three value-taking switches consume %~2, so each needs its value checked
REM  before shifting twice: `install.bat --models --no-gpu` would otherwise become
REM  -ModelsPath "--no-gpu" AND swallow the real flag, and `--models` with nothing
REM  after it passed an empty -ModelsPath.
REM
REM  Each dispatches to a top-level label rather than validating inside the ( ) block.
REM  A block is expanded in one pass, so a variable set inside it reads its pre-block
REM  value on the next line. The obvious alternative — piping the value to findstr to
REM  test for a leading dash — is worse than useless: escaping a quote inside the
REM  findstr pattern leaves an odd number of quotes on the line, so cmd is still
REM  inside a quoted region at the redirection and the conditional, both become
REM  literal arguments to findstr, and the guard silently never fires. Substring
REM  expansion off a plain variable needs no quoting and no child process at all.
if /i "%~1"=="--python" goto opt_python
REM  Without --models a --no-prompt install skips Show-ModelsDialog, leaving
REM  models\labelfree\ empty — 4_train_labelfree.bat and 5_process_and_train.bat
REM  both hard-exit on the missing checkpoints.
if /i "%~1"=="--models" goto opt_models
if /i "%~1"=="--system-python" (
    set "ARGS=%ARGS% -SystemPython"
    shift
    goto parse_args
)
if /i "%~1"=="--python-path" goto opt_python_path
if /i "%~1"=="--help" (
    echo Usage: install.bat [options]
    echo.
    echo Options:
    echo   --no-gpu       Skip GPU/CUDA dependencies
    echo   --dev          Include development dependencies
    echo   --python VER   Specify Python version
    echo                  Valid: 3.13, 3.14, 3.14t ^(free-threading^)
    echo   --no-prompt    Skip interactive prompts ^(use defaults^)
    echo   --no-cp3       Skip Cellpose 3 denoising environment
    echo   --models PATH  Bundled models folder to copy in
    echo                  ^(required by 4_/5_ label-free training with --no-prompt^)
    echo   --system-python      Use the system Python instead of downloading one
    echo   --python-path PATH   Full path to a specific Python executable
    echo   --help         Show this help message
    echo.
    echo Python Versions:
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
    echo   install.bat --no-prompt --models D:\bfs_models
    exit /b 0
)
REM  Fail loudly instead of silently dropping the argument — a typo'd flag used to be
REM  discarded, so the install ran with defaults and the mistake surfaced much later.
echo ERROR: unknown option "%~1". Run install.bat --help for the option list.
exit /b 1

:opt_python
REM  %ARGS% is expanded UNQUOTED on the powershell line below, and -PythonVersion is
REM  the one value not wrapped in quotes there, so `--python 3.13^&calc` would run
REM  calc. The switch documents exactly three values; accept only those. 3.12 is NOT
REM  among them: pyproject sets requires-python = ">=3.13", so a 3.12 venv builds
REM  fine and then fails at `uv pip install -e .` with a resolver error.
if "%~2"=="" goto missing_value
if /i "%~2"=="3.13" goto opt_python_ok
if /i "%~2"=="3.14" goto opt_python_ok
if /i "%~2"=="3.14t" goto opt_python_ok
echo ERROR: --python must be one of 3.13, 3.14, 3.14t ^(got "%~2"^).
exit /b 1
:opt_python_ok
set "ARGS=%ARGS% -PythonVersion %~2"
shift
shift
goto parse_args

:opt_models
if "%~2"=="" goto missing_value
set "OPTVAL=%~2"
if "%OPTVAL:~0,1%"=="-" goto missing_value
set "ARGS=%ARGS% -ModelsPath "%OPTVAL%""
shift
shift
goto parse_args

:opt_python_path
if "%~2"=="" goto missing_value
set "OPTVAL=%~2"
if "%OPTVAL:~0,1%"=="-" goto missing_value
set "ARGS=%ARGS% -PythonPath "%OPTVAL%""
shift
shift
goto parse_args

:missing_value
echo ERROR: "%~1" needs a value. Run install.bat --help for the option list.
exit /b 1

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
