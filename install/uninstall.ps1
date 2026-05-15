<#
.SYNOPSIS
    BFS2 Uninstallation Script for Windows
.DESCRIPTION
    Stops any running BFS2 processes that hold file locks on the install folder
    and removes generated artifacts (.venv, .venv-cp3, .uv-python, .uv-cache,
    .streamlit, __pycache__, .pytest_cache, .ruff_cache, .mypy_cache).

    By default only generated artifacts are removed so a git-cloned repo keeps
    its tracked files. Pass -All to also delete the BFS folder itself.

    Solves the common Windows "folder in use by another program" error caused
    by python.exe or .pyd modules from .venv still being held open.
.PARAMETER All
    Remove the entire BFS folder after cleaning up artifacts.
.PARAMETER Force
    Skip confirmation prompts.
.PARAMETER KeepProcesses
    Do not stop python/streamlit/napari processes. Fails if any hold locks.
.EXAMPLE
    .\uninstall.ps1
    .\uninstall.ps1 -All
    .\uninstall.ps1 -All -Force
#>

param(
    [switch]$All,
    [switch]$Force,
    [switch]$KeepProcesses
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir
Set-Location $RepoRoot

Write-Host ""
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "  BFS2 Uninstallation Script (Windows)" -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Target: $RepoRoot" -ForegroundColor Gray
Write-Host ""

# -----------------------------------------------------------------------------
# Confirm
# -----------------------------------------------------------------------------
if (-not $Force) {
    if ($All) {
        Write-Host "  This will DELETE the entire folder: $RepoRoot" -ForegroundColor Yellow
    } else {
        Write-Host "  This will remove generated artifacts in: $RepoRoot" -ForegroundColor Yellow
        Write-Host "  (.venv, .venv-cp3, .uv-python, .uv-cache, caches)" -ForegroundColor Gray
    }
    $response = Read-Host "  Continue? [y/N]"
    if ($response -notmatch '^(y|yes)$') {
        Write-Host "  Aborted." -ForegroundColor Yellow
        exit 0
    }
}

# -----------------------------------------------------------------------------
# Step 1: Stop processes that may hold file locks on .venv/.pyd files
# -----------------------------------------------------------------------------
if (-not $KeepProcesses) {
    Write-Host "[1/3] Stopping BFS2 processes holding file locks..." -ForegroundColor Yellow

    $venvPaths = @(
        (Join-Path $RepoRoot ".venv"),
        (Join-Path $RepoRoot ".venv-cp3")
    )

    $candidates = Get-Process -Name python, pythonw, streamlit, napari `
        -ErrorAction SilentlyContinue

    $stopped = 0
    foreach ($proc in $candidates) {
        $exePath = $null
        try { $exePath = $proc.Path } catch { $exePath = $null }

        $fromVenv = $false
        if ($exePath) {
            foreach ($venv in $venvPaths) {
                if ($exePath -like "$venv*") {
                    $fromVenv = $true
                    break
                }
            }
        }

        # Also kill processes whose working dir is inside the repo root (best-effort).
        # We stop python/streamlit/napari regardless when they live under RepoRoot.
        $fromRepo = $false
        if ($exePath -and $exePath -like "$RepoRoot*") {
            $fromRepo = $true
        }

        if ($fromVenv -or $fromRepo) {
            Write-Host "  Stopping PID $($proc.Id): $exePath" -ForegroundColor Gray
            try {
                Stop-Process -Id $proc.Id -Force -ErrorAction Stop
                $stopped++
            } catch {
                Write-Host "  WARN: could not stop PID $($proc.Id): $_" -ForegroundColor Yellow
            }
        }
    }

    if ($stopped -eq 0) {
        Write-Host "  No matching processes found." -ForegroundColor Gray
    } else {
        # Give Windows a moment to release handles.
        Start-Sleep -Seconds 2
    }
} else {
    Write-Host "[1/3] Skipping process cleanup (-KeepProcesses)" -ForegroundColor Yellow
}

# -----------------------------------------------------------------------------
# Step 2: Remove generated artifacts
# -----------------------------------------------------------------------------
Write-Host "[2/3] Removing generated artifacts..." -ForegroundColor Yellow

$artifacts = @(
    ".venv",
    ".venv-cp3",
    ".uv-python",
    ".uv-cache",
    ".streamlit",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache"
)

$failed = @()
foreach ($rel in $artifacts) {
    $path = Join-Path $RepoRoot $rel
    if (Test-Path $path) {
        Write-Host "  Removing $rel..." -ForegroundColor Gray
        try {
            Remove-Item -Recurse -Force -LiteralPath $path -ErrorAction Stop
        } catch {
            Write-Host "  WARN: failed to remove $rel ($_)" -ForegroundColor Yellow
            $failed += $rel
        }
    }
}

# Recursive __pycache__ cleanup.
Get-ChildItem -Path $RepoRoot -Recurse -Force -Directory `
    -Filter "__pycache__" -ErrorAction SilentlyContinue | ForEach-Object {
    try {
        Remove-Item -Recurse -Force -LiteralPath $_.FullName -ErrorAction Stop
    } catch {
        $failed += $_.FullName
    }
}

if ($failed.Count -gt 0) {
    Write-Host ""
    Write-Host "  Some items could not be removed:" -ForegroundColor Yellow
    foreach ($f in $failed) { Write-Host "    $f" -ForegroundColor Yellow }
    Write-Host ""
    Write-Host "  Close any terminal/Explorer/IDE window inside the folder and retry." -ForegroundColor Yellow
    Write-Host "  If it still fails, reboot and run: .\install\uninstall.ps1 -All -Force" -ForegroundColor Yellow
}

# -----------------------------------------------------------------------------
# Step 3: Optionally remove the full folder
# -----------------------------------------------------------------------------
if ($All) {
    Write-Host "[3/3] Removing install folder..." -ForegroundColor Yellow
    # We must leave RepoRoot before deleting it.
    $parent = Split-Path -Parent $RepoRoot
    Set-Location $parent
    try {
        Remove-Item -Recurse -Force -LiteralPath $RepoRoot -ErrorAction Stop
        Write-Host "  Removed: $RepoRoot" -ForegroundColor Green
    } catch {
        Write-Host "  ERROR: could not remove $RepoRoot" -ForegroundColor Red
        Write-Host "    $_" -ForegroundColor Red
        Write-Host ""
        Write-Host "  A process is still holding the folder open." -ForegroundColor Yellow
        Write-Host "  Reboot and delete manually, or use Sysinternals handle.exe:" -ForegroundColor Yellow
        Write-Host "    handle.exe -a `"$RepoRoot`"" -ForegroundColor Cyan
        exit 1
    }
} else {
    Write-Host "[3/3] Leaving source files in place (pass -All to remove folder)" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Done." -ForegroundColor Green
Write-Host ""
