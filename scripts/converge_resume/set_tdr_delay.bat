@echo off
REM ============================================================================
REM Raise the Windows WDDM TDR (Timeout Detection & Recovery) timeout.
REM
REM The 2026-07-12 run hard-locked the workstation: a long GPU denoise kernel
REM exceeded the default 2-second WDDM watchdog -> nvlddmkm forced a GPU reset
REM (Event 153 "UCodeReset TDR occurred") -> the reset faulted in kernel mode
REM -> bugcheck 0x0000007F (double fault) -> full hang, hard reset required.
REM
REM Raising TdrDelay/TdrDdiDelay lets legitimately-long compute kernels run
REM without tripping the watchdog. Defaults: TdrDelay=2, TdrDdiDelay=5.
REM
REM WARNING: TdrDelay was ALREADY 10s when the box crashed, so this raise is only
REM headroom. The primary fixes are a CLEAN NVIDIA DRIVER REINSTALL (the crash logged
REM a corrupt driver: nvlddmkm "message table not found") and LOWER GPU concurrency.
REM Do not treat this .bat as the fix on its own.
REM
REM MUST be run ELEVATED (Run as administrator). REBOOT afterward to take effect.
REM ============================================================================

net session >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: this must be run as Administrator. Right-click -^> Run as administrator.
    pause
    exit /b 1
)

reg add "HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers" /v TdrDelay    /t REG_DWORD /d 60 /f
reg add "HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers" /v TdrDdiDelay /t REG_DWORD /d 60 /f

echo.
echo Set TdrDelay=60s and TdrDdiDelay=60s.
echo REBOOT REQUIRED for these to take effect.
pause
