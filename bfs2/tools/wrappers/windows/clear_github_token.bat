@echo off
REM ===========================================================================
REM  clear_github_token.bat
REM  Remove the cached GitHub SSO token from your Windows user environment (the
REM  GITHUB_TOKEN that 2_build_filelists_from_issues.bat offered to save). Run this
REM  when you're done to shrink the security footprint. Double-click to run.
REM ===========================================================================
setlocal

echo Removing GITHUB_TOKEN from your Windows user environment ...
reg delete "HKCU\Environment" /v GITHUB_TOKEN /f >nul 2>&1
if errorlevel 1 (
    echo   GITHUB_TOKEN was not set in your user environment - nothing to remove.
) else (
    echo   Removed. New terminals will no longer have GITHUB_TOKEN.
)

REM Clear it in THIS session too.
set "GITHUB_TOKEN="

echo.
echo Note: already-open terminals keep the old value until they are closed / you sign
echo out and back in. To use the token again later, run 2_build_filelists_from_issues.bat
echo and choose to save it when prompted.
pause
