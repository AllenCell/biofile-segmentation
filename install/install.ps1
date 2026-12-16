<#
.SYNOPSIS
    BFS2 Installation Script for Windows
.DESCRIPTION
    Installs BFS2 with uv package manager, including optional GPU support.
    Shows interactive dialogs for Python version and GPU configuration.
    Optionally creates a separate CP3 environment for Cellpose 3 denoising.

    Python versions available:
    - 3.13  = Python 3.13 (current stable, recommended)
    - 3.14  = Python 3.14 (latest stable)
    - 3.14t = Python 3.14 free-threading (no GIL, experimental)
.PARAMETER NoGpu
    Skip GPU/CUDA dependencies
.PARAMETER Dev
    Include development dependencies
.PARAMETER PythonVersion
    Specify Python version (skips interactive selection)
    Valid values: 3.13, 3.14, 3.14t (free-threading)
.PARAMETER NoPrompt
    Skip all interactive prompts (use defaults)
.PARAMETER NoCp3
    Skip creating the Cellpose 3 denoising environment
.PARAMETER SystemPython
    Use existing system Python instead of uv-managed Python
    (required if group policy blocks uv-downloaded Python)
.PARAMETER PythonPath
    Explicit path to Python executable (overrides PythonVersion)
.PARAMETER ModelsPath
    Path to a models folder (or .zip archive) to copy into <repo>/models/, or an https:// or
    s3:// URL of a .zip archive, or of a folder ending in / that holds a SHA256SUMS file (downloaded
    first and verified against it; an s3:// bucket must be public).
    Optional; when not provided the default public models folder is fetched (skipped with a
    warning if unreachable). Use -NoModels to skip.
.PARAMETER NoModels
    Do not fetch the default public models folder.
.EXAMPLE
    .\install.ps1
    .\install.ps1 -NoGpu
    .\install.ps1 -Dev -PythonVersion 3.13
    .\install.ps1 -PythonVersion 3.14
    .\install.ps1 -PythonVersion 3.14t
    .\install.ps1 -NoCp3
    .\install.ps1 -SystemPython
    .\install.ps1 -PythonPath "C:\Python314\python.exe"
    .\install.ps1 -ModelsPath "C:\Users\me\Downloads\bfs2_models.zip"
#>

param(
    [switch]$NoGpu,
    [switch]$Dev,
    [string]$PythonVersion = "",
    [switch]$NoPrompt,
    [switch]$NoCp3,
    [switch]$SystemPython,
    [string]$PythonPath = "",
    [string]$ModelsPath = "",
    [switch]$NoModels
)

# Public models folder fetched when none is given (blank at the prompt, or -NoPrompt).
# Soft default: if it cannot be read, the install carries on without models.
$DefaultModelsUrl = "s3://allencell/aics/bfs2_segmentation_tracking_datasets/installer_models/models/"

$ErrorActionPreference = "Stop"

# -----------------------------------------------------------------------------
# Function: Show Python version selection dialog
# -----------------------------------------------------------------------------
function Show-PythonDialog {
    Write-Host ""
    Write-Host "  +--------------------------------------------------------------+" -ForegroundColor Cyan
    Write-Host "  |           Select Python Version for BFS2                     |" -ForegroundColor Cyan
    Write-Host "  +--------------------------------------------------------------+" -ForegroundColor Cyan
    Write-Host "  |                                                              |" -ForegroundColor Cyan
    Write-Host "  |  1) Python 3.13    - Current stable, recommended             |" -ForegroundColor Cyan
    Write-Host "  |  2) Python 3.14    - Latest stable                           |" -ForegroundColor Cyan
    Write-Host "  |  3) Python 3.14t   - Free-threading (no GIL), experimental   |" -ForegroundColor Cyan
    Write-Host "  |                                                              |" -ForegroundColor Cyan
    Write-Host "  +--------------------------------------------------------------+" -ForegroundColor Cyan
    Write-Host ""

    while ($true) {
        $choice = Read-Host "  Enter your choice [1-3], default is 1"
        if ([string]::IsNullOrWhiteSpace($choice)) { $choice = "1" }

        switch ($choice) {
            "1" {
                Write-Host "  Selected: Python 3.13 - recommended" -ForegroundColor Green
                return "3.13"
            }
            "2" {
                Write-Host "  Selected: Python 3.14" -ForegroundColor Green
                return "3.14"
            }
            "3" {
                Write-Host "  Selected: Python 3.14t - free-threading (no GIL)" -ForegroundColor Green
                Write-Host "  Note: Free-threading is experimental and some packages may not be compatible." -ForegroundColor Yellow
                return "3.14t"
            }
            default {
                Write-Host "  Invalid choice. Please enter 1, 2, or 3." -ForegroundColor Red
            }
        }
    }
}

# -----------------------------------------------------------------------------
# Function: Show GPU selection dialog
# -----------------------------------------------------------------------------
function Show-GpuDialog {
    Write-Host ""
    Write-Host "  +--------------------------------------------------------------+" -ForegroundColor Cyan
    Write-Host "  |              GPU Support Configuration                       |" -ForegroundColor Cyan
    Write-Host "  +--------------------------------------------------------------+" -ForegroundColor Cyan
    Write-Host "  |                                                              |" -ForegroundColor Cyan
    Write-Host "  |  1) Install with GPU support - requires NVIDIA CUDA          |" -ForegroundColor Cyan
    Write-Host "  |  2) Install CPU-only - no GPU acceleration                   |" -ForegroundColor Cyan
    Write-Host "  |                                                              |" -ForegroundColor Cyan
    Write-Host "  +--------------------------------------------------------------+" -ForegroundColor Cyan
    Write-Host ""

    while ($true) {
        $choice = Read-Host "  Enter your choice [1-2], default is 1"
        if ([string]::IsNullOrWhiteSpace($choice)) { $choice = "1" }

        switch ($choice) {
            "1" {
                Write-Host "  Selected: GPU support enabled" -ForegroundColor Green
                return $true
            }
            "2" {
                Write-Host "  Selected: CPU-only installation" -ForegroundColor Green
                return $false
            }
            default {
                Write-Host "  Invalid choice. Please enter 1 or 2." -ForegroundColor Red
            }
        }
    }
}

# -----------------------------------------------------------------------------
# Function: Show CP3 environment selection dialog
# -----------------------------------------------------------------------------
function Show-Cp3Dialog {
    Write-Host ""
    Write-Host "  +--------------------------------------------------------------+" -ForegroundColor Cyan
    Write-Host "  |         Cellpose 3 Denoising Environment                     |" -ForegroundColor Cyan
    Write-Host "  +--------------------------------------------------------------+" -ForegroundColor Cyan
    Write-Host "  |                                                              |" -ForegroundColor Cyan
    Write-Host "  |  BFS2 uses Cellpose 3 for image denoising, which requires    |" -ForegroundColor Cyan
    Write-Host "  |  a separate environment from the main Cellpose 4 install.    |" -ForegroundColor Cyan
    Write-Host "  |                                                              |" -ForegroundColor Cyan
    Write-Host "  |  1) Install CP3 environment - for denoising support          |" -ForegroundColor Cyan
    Write-Host "  |  2) Skip CP3 - denoising will not be available               |" -ForegroundColor Cyan
    Write-Host "  |                                                              |" -ForegroundColor Cyan
    Write-Host "  +--------------------------------------------------------------+" -ForegroundColor Cyan
    Write-Host ""

    while ($true) {
        $choice = Read-Host "  Enter your choice [1-2], default is 1"
        if ([string]::IsNullOrWhiteSpace($choice)) { $choice = "1" }

        switch ($choice) {
            "1" {
                Write-Host "  Selected: Install CP3 environment" -ForegroundColor Green
                return $true
            }
            "2" {
                Write-Host "  Selected: Skip CP3 environment" -ForegroundColor Green
                return $false
            }
            default {
                Write-Host "  Invalid choice. Please enter 1 or 2." -ForegroundColor Red
            }
        }
    }
}

# -----------------------------------------------------------------------------
# Function: Prompt for optional models folder/zip path
# -----------------------------------------------------------------------------
function Show-ModelsDialog {
    Write-Host ""
    Write-Host "  +--------------------------------------------------------------+" -ForegroundColor Cyan
    Write-Host "  |              Cellpose / Label-Free Models                    |" -ForegroundColor Cyan
    Write-Host "  +--------------------------------------------------------------+" -ForegroundColor Cyan
    Write-Host "  |                                                              |" -ForegroundColor Cyan
    Write-Host "  |  You can point this installer at a bundled 'models' folder   |" -ForegroundColor Cyan
    Write-Host "  |  (or a .zip of one, or its https:// or s3:// URL) and it     |" -ForegroundColor Cyan
    Write-Host "  |  will be copied into:                                        |" -ForegroundColor Cyan
    Write-Host "  |    <repo>\models\segmentation_models\{nuclei,cell}\...       |" -ForegroundColor Cyan
    Write-Host "  |    <repo>\models\labelfree\...                               |" -ForegroundColor Cyan
    Write-Host "  |  Blank = the default public models; "none" = skip.         |" -ForegroundColor Cyan
    Write-Host "  |                                                              |" -ForegroundColor Cyan
    Write-Host "  +--------------------------------------------------------------+" -ForegroundColor Cyan
    Write-Host ""
    $selection = Read-Host "  Path or URL to models folder or .zip (blank = default, none = skip)"
    if ([string]::IsNullOrWhiteSpace($selection)) {
        Write-Host "  No models folder provided; skipping models copy" -ForegroundColor Cyan
        return ""
    } else {
        Write-Host "  Selected: $selection" -ForegroundColor Green
        return $selection
    }
}

Write-Host ""
Write-Host "  =============================================" -ForegroundColor Cyan
Write-Host "    BFS2 Installation Script (Windows)" -ForegroundColor Cyan
Write-Host "  =============================================" -ForegroundColor Cyan
Write-Host ""

# -----------------------------------------------------------------------------
# Step 1: Check/Install uv
# -----------------------------------------------------------------------------
Write-Host "[1/8] Checking for uv package manager..." -ForegroundColor Yellow

$uvPath = Get-Command uv -ErrorAction SilentlyContinue

if (-not $uvPath) {
    Write-Host "  uv not found. Installing..." -ForegroundColor Yellow

    # Install uv using the official installer
    irm https://astral.sh/uv/install.ps1 | iex

    # Refresh PATH
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")

    # Also add common uv locations
    $uvLocations = @(
        "$env:USERPROFILE\.local\bin",
        "$env:USERPROFILE\.cargo\bin",
        "$env:LOCALAPPDATA\uv\bin"
    )
    foreach ($loc in $uvLocations) {
        if (Test-Path $loc) {
            $env:Path += ";$loc"
        }
    }

    Write-Host "  uv installed successfully" -ForegroundColor Green
} else {
    $uvVersion = & uv --version 2>$null
    Write-Host "  uv is already installed: $uvVersion" -ForegroundColor Green
}

# -----------------------------------------------------------------------------
# Step 2: Interactive Python version selection
# -----------------------------------------------------------------------------
Write-Host "[2/8] Python version selection..." -ForegroundColor Yellow

# Whether the version was actually chosen (flag or dialog) rather than defaulted. Only an
# explicit choice is enforced exactly during system-Python discovery; the default keeps the
# broad ">= 3.13" fallback so an unattended install can still find *a* usable interpreter.
$script:PythonVersionExplicit = $true

if ([string]::IsNullOrWhiteSpace($PythonVersion)) {
    if ($NoPrompt) {
        $PythonVersion = "3.13"
        $script:PythonVersionExplicit = $false
        Write-Host "  Using default: Python $PythonVersion" -ForegroundColor Cyan
    } else {
        $PythonVersion = Show-PythonDialog
    }
} else {
    # Mirrors ALL_PYTHON_VERSIONS in bfs2_installer.py. 3.12 is not accepted:
    # pyproject's requires-python is >=3.13, so the bfs2 wheel refuses to install.
    if ($PythonVersion -notin @("3.13", "3.14", "3.14t")) {
        Write-Host "  Unsupported Python version: $PythonVersion" -ForegroundColor Red
        Write-Host "  Valid values: 3.13, 3.14, 3.14t" -ForegroundColor Red
        exit 1
    }
    Write-Host "  Using specified version: Python $PythonVersion" -ForegroundColor Cyan
}

# -----------------------------------------------------------------------------
# Step 3: Interactive GPU selection
# -----------------------------------------------------------------------------
Write-Host "[3/8] GPU configuration..." -ForegroundColor Yellow

$InstallGpu = -not $NoGpu

if (-not $NoPrompt -and -not $NoGpu) {
    $InstallGpu = Show-GpuDialog
} else {
    if ($InstallGpu) {
        Write-Host "  GPU support enabled (default)" -ForegroundColor Cyan
    } else {
        Write-Host "  GPU support disabled" -ForegroundColor Cyan
    }
}

# -----------------------------------------------------------------------------
# Step 4: CP3 environment configuration
# -----------------------------------------------------------------------------
Write-Host "[4/8] CP3 denoising environment..." -ForegroundColor Yellow

$InstallCp3 = -not $NoCp3

if (-not $NoPrompt -and -not $NoCp3) {
    $InstallCp3 = Show-Cp3Dialog
} else {
    if ($InstallCp3) {
        Write-Host "  CP3 environment will be created" -ForegroundColor Cyan
    } else {
        Write-Host "  CP3 environment skipped" -ForegroundColor Cyan
    }
}

# -----------------------------------------------------------------------------
# Step 4b: Models folder/zip (optional)
# -----------------------------------------------------------------------------
Write-Host "[4b] Models folder (optional)..." -ForegroundColor Yellow

if ([string]::IsNullOrWhiteSpace($ModelsPath) -and -not $NoPrompt -and -not $NoModels) {
    $ModelsPath = Show-ModelsDialog
    if ($ModelsPath -match '^\s*none\s*$') { $ModelsPath = ""; $NoModels = $true }
}
if ([string]::IsNullOrWhiteSpace($ModelsPath) -and -not $NoModels -and $DefaultModelsUrl) {
    # Soft default: probe the manifest first so an unreachable bucket skips models instead of failing.
    $s3Rest = $DefaultModelsUrl.Substring(5)
    $s3Slash = $s3Rest.IndexOf('/')
    $defaultHttps = "https://$($s3Rest.Substring(0, $s3Slash)).s3.amazonaws.com/$($s3Rest.Substring($s3Slash + 1))"
    try {
        Invoke-WebRequest -Uri "${defaultHttps}SHA256SUMS" -Method Head -UseBasicParsing -TimeoutSec 20 | Out-Null
        $ModelsPath = $DefaultModelsUrl
        Write-Host "  Using the default public models: $ModelsPath" -ForegroundColor Cyan
    } catch {
        Write-Host "  WARNING: Default models not reachable (${defaultHttps}SHA256SUMS); continuing without them. Use -ModelsPath to add them later." -ForegroundColor Yellow
    }
} elseif (-not [string]::IsNullOrWhiteSpace($ModelsPath)) {
    Write-Host "  Using specified models path: $ModelsPath" -ForegroundColor Cyan
} else {
    Write-Host "  No models path provided; skipping" -ForegroundColor Cyan
}


# -----------------------------------------------------------------------------
# Step 5: Get repo root directory
# -----------------------------------------------------------------------------
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir
Set-Location $RepoRoot

# Redirect uv's Python installs and cache into the install directory
# to avoid AppData, which may be blocked by group policy (OS error 1260)
$env:UV_PYTHON_INSTALL_DIR = Join-Path $RepoRoot ".uv-python"
$env:UV_CACHE_DIR = Join-Path $RepoRoot ".uv-cache"

# A machine-level python-preference of "only-system" makes uv refuse the managed
# interpreter it just downloaded ("No interpreter found for Python 3.14 ... the
# Python preference is set to 'only system'"), which breaks 3.14/3.14t outright.
# "managed" is uv's own default: prefer managed, still allow system interpreters.
# UV_MANAGED_PYTHON / UV_NO_MANAGED_PYTHON are the newer spelling of the same
# setting and uv rejects EITHER of them alongside a preference, on presence
# rather than value — so they must be removed, not overridden.
Remove-Item Env:UV_MANAGED_PYTHON -ErrorAction SilentlyContinue
Remove-Item Env:UV_NO_MANAGED_PYTHON -ErrorAction SilentlyContinue
$env:UV_PYTHON_PREFERENCE = "managed"
Write-Host "  uv Python dir: $env:UV_PYTHON_INSTALL_DIR" -ForegroundColor Gray
Write-Host "  uv cache dir:  $env:UV_CACHE_DIR" -ForegroundColor Gray
Write-Host "  uv python pref: $env:UV_PYTHON_PREFERENCE" -ForegroundColor Gray

Write-Host "[5/8] Working directory: $RepoRoot" -ForegroundColor Yellow

# -----------------------------------------------------------------------------
# Helper function: Find system Python
# -----------------------------------------------------------------------------
function Test-PythonFreeThreaded {
    param([string]$PythonExe)

    # Py_GIL_DISABLED is the only reliable signal: a free-threaded build reports the same
    # "Python 3.14.x" from --version as the GIL build, so version strings cannot tell them apart.
    try {
        $out = & $PythonExe -c "import sysconfig; print(sysconfig.get_config_var('Py_GIL_DISABLED') or 0)" 2>&1
        return ("$out".Trim() -eq "1")
    } catch {
        return $false
    }
}

function Find-SystemPython {
    param(
        [string]$MinVersion = "3.13",
        [string]$PreferVersion = "",  # Prefer exact match if specified; may carry a 't' suffix
        # Set when the user actually asked for this version (-PythonVersion or the dialog).
        # Without it the loop below accepts ANY interpreter >= MinVersion, so an explicit
        # 3.14t request could silently produce a GIL-enabled 3.14 — or even a 3.13 — env.
        [switch]$RequireExact
    )

    $wantFreeThreaded = ($PreferVersion -match 't$')
    $prefBase = $PreferVersion -replace 't$', ''

    # Build candidate list - order matters (preferred version first)
    $pythonCandidates = @()

    # If a preferred version is specified, check that first
    if ($PreferVersion) {
        $prefVer = $prefBase -replace '\.', ''
        if ($wantFreeThreaded) {
            # python.org installs the free-threaded build alongside, in a "t"-suffixed dir.
            $pythonCandidates += "$env:LOCALAPPDATA\Programs\Python\Python${prefVer}t\python.exe"
            $pythonCandidates += "C:\Python${prefVer}t\python.exe"
        }
        $pythonCandidates += "$env:LOCALAPPDATA\Programs\Python\Python$prefVer\python.exe"
        $pythonCandidates += "C:\Python$prefVer\python.exe"
    }

    # Then check other versions (3.13 before 3.14 since 3.14 has fewer package wheels)
    $pythonCandidates += @(
        # Standard Python installations - prefer 3.13 over 3.14 for compatibility
        "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python314\python.exe",
        # System-wide installations
        "C:\Python313\python.exe",
        "C:\Python314\python.exe",
        # Anaconda/Miniconda
        "$env:USERPROFILE\anaconda3\python.exe",
        "$env:USERPROFILE\miniconda3\python.exe",
        "C:\ProgramData\anaconda3\python.exe",
        "C:\ProgramData\miniconda3\python.exe",
        # PATH-based fallback
        "python",
        "python3"
    )

    # Remove duplicates while preserving order
    $pythonCandidates = $pythonCandidates | Select-Object -Unique

    foreach ($py in $pythonCandidates) {
        try {
            if ($py -match "\\") {
                if (-not (Test-Path $py -ErrorAction SilentlyContinue)) {
                    continue
                }
            }
            $result = & $py --version 2>&1
            if ($result -match "Python 3\.(\d+)") {
                $pyVer = [int]$matches[1]
                $minVer = [int]($MinVersion -replace "3\.", "")

                # Skip Python 3.14+ unless specifically requested (limited package support)
                if ($pyVer -ge 14 -and $PreferVersion -notlike "3.14*") {
                    Write-Host "  Skipping Python 3.$pyVer (limited package support)" -ForegroundColor Yellow
                    continue
                }

                # An explicit selection is a contract, not a preference: silently handing back a
                # different minor (or the GIL build of the right minor) produces an env that does
                # not match what the user asked for, and the mismatch only shows up much later.
                if ($RequireExact -and $prefBase) {
                    $wantMinor = [int]($prefBase -replace '^3\.', '')
                    if ($pyVer -ne $wantMinor) {
                        Write-Host "  Skipping Python 3.$pyVer (explicit request was $PreferVersion)" -ForegroundColor Yellow
                        continue
                    }
                    if ($wantFreeThreaded -and -not (Test-PythonFreeThreaded $py)) {
                        Write-Host "  Skipping $py (not a free-threaded build; $PreferVersion was requested)" -ForegroundColor Yellow
                        continue
                    }
                }

                if ($pyVer -ge $minVer) {
                    return $py
                }
            }
        } catch {
            # Python not found at this location
        }
    }

    return $null
}

# -----------------------------------------------------------------------------
# Helper function: Install Python embeddable package (no installer needed)
# -----------------------------------------------------------------------------
function Install-PythonEmbeddable {
    param([string]$Version = "3.13")

    # Map version to download URL
    $versionMap = @{
        "3.13" = "3.13.1"
        "3.14" = "3.14.2"
    }

    $baseVersion = $Version -replace 't$', ''
    $fullVersion = $versionMap[$baseVersion]
    if (-not $fullVersion) {
        $fullVersion = "$baseVersion.0"
    }

    Write-Host "  Downloading Python $fullVersion embeddable package..." -ForegroundColor Cyan

    $zipName = "python-$fullVersion-embed-amd64.zip"
    $downloadUrl = "https://www.python.org/ftp/python/$fullVersion/$zipName"
    $zipPath = Join-Path $env:TEMP $zipName
    $installDir = "$env:LOCALAPPDATA\Programs\Python\Python$($baseVersion -replace '\.','')"

    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

        Write-Host "  Downloading from: $downloadUrl" -ForegroundColor Cyan
        $webClient = New-Object System.Net.WebClient
        $webClient.DownloadFile($downloadUrl, $zipPath)

        if (-not (Test-Path $zipPath)) {
            Write-Host "  Download failed" -ForegroundColor Red
            return $null
        }

        # Create install directory
        if (Test-Path $installDir) {
            Remove-Item $installDir -Recurse -Force
        }
        New-Item -ItemType Directory -Path $installDir -Force | Out-Null

        Write-Host "  Extracting to: $installDir" -ForegroundColor Cyan
        Expand-Archive -Path $zipPath -DestinationPath $installDir -Force

        # Clean up zip
        Remove-Item $zipPath -Force -ErrorAction SilentlyContinue

        $pythonExe = Join-Path $installDir "python.exe"
        if (Test-Path $pythonExe) {
            # Enable pip by modifying python*._pth file
            $pthFile = Get-ChildItem $installDir -Filter "python*._pth" | Select-Object -First 1
            if ($pthFile) {
                $pthContent = Get-Content $pthFile.FullName
                # Uncomment import site
                $pthContent = $pthContent -replace '#import site', 'import site'
                Set-Content $pthFile.FullName $pthContent
            }

            # Download and install pip
            Write-Host "  Installing pip..." -ForegroundColor Cyan
            $getPipUrl = "https://bootstrap.pypa.io/get-pip.py"
            $getPipPath = Join-Path $env:TEMP "get-pip.py"
            $webClient.DownloadFile($getPipUrl, $getPipPath)

            & $pythonExe $getPipPath --no-warn-script-location 2>&1 | Out-Null
            Remove-Item $getPipPath -Force -ErrorAction SilentlyContinue

            # Add to PATH for this session
            $env:Path = "$installDir;$installDir\Scripts;$env:Path"

            Write-Host "  Python embeddable installed at: $pythonExe" -ForegroundColor Green
            return $pythonExe
        }

        Write-Host "  Extraction failed" -ForegroundColor Red
        return $null

    } catch {
        Write-Host "  Failed: $_" -ForegroundColor Red
        Remove-Item $zipPath -Force -ErrorAction SilentlyContinue
        return $null
    }
}

# -----------------------------------------------------------------------------
# Helper function: Install Python by downloading from python.org
# -----------------------------------------------------------------------------
function Install-PythonFromWeb {
    param([string]$Version = "3.13")

    Write-Host "  Downloading Python $Version from python.org..." -ForegroundColor Cyan

    # Map version to download URL (using latest stable releases)
    $versionMap = @{
        "3.13" = "3.13.1"
        "3.14" = "3.14.2"
    }

    # Check if free-threading version requested (ends with 't')
    $isFreeThreaded = $Version -like "*t"
    $baseVersion = $Version -replace 't$', ''

    $fullVersion = $versionMap[$baseVersion]
    if (-not $fullVersion) {
        $fullVersion = "$baseVersion.0"
    }

    # Build installer filename
    $installerName = "python-$fullVersion-amd64.exe"
    $downloadUrl = "https://www.python.org/ftp/python/$fullVersion/$installerName"
    $installerPath = Join-Path $env:TEMP $installerName

    # Note: Free-threaded Windows installers are not yet available from python.org
    if ($isFreeThreaded) {
        Write-Host "  Note: Free-threaded Windows installers not available from python.org" -ForegroundColor Yellow
        Write-Host "  Downloading standard Python $fullVersion instead..." -ForegroundColor Yellow
    }

    try {
        # Download the installer
        Write-Host "  Downloading from: $downloadUrl" -ForegroundColor Cyan
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

        $webClient = New-Object System.Net.WebClient
        $webClient.DownloadFile($downloadUrl, $installerPath)

        if (-not (Test-Path $installerPath)) {
            Write-Host "  Download failed" -ForegroundColor Red
            return $null
        }

        Write-Host "  Installing Python (this may take a minute)..." -ForegroundColor Cyan

        # Run installer silently with pip and PATH options
        $installArgs = "/quiet InstallAllUsers=0 PrependPath=1 Include_pip=1 Include_test=0"
        $process = Start-Process -FilePath $installerPath -ArgumentList $installArgs -Wait -PassThru

        if ($process.ExitCode -ne 0) {
            Write-Host "  Installer returned exit code: $($process.ExitCode)" -ForegroundColor Yellow
        }

        # Clean up installer
        Remove-Item $installerPath -Force -ErrorAction SilentlyContinue

        # Refresh PATH
        $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")

        # Find the installed Python
        Start-Sleep -Seconds 2
        $versionNoDot = $baseVersion -replace '\.',''
        $expectedPath = "$env:LOCALAPPDATA\Programs\Python\Python$versionNoDot\python.exe"

        if (Test-Path $expectedPath) {
            Write-Host "  Python installed at: $expectedPath" -ForegroundColor Green
            return $expectedPath
        }

        # Try to find it via search
        $foundPy = Find-SystemPython -MinVersion "3.13" -PreferVersion $Version -RequireExact:$script:PythonVersionExplicit
        if ($foundPy) {
            Write-Host "  Python found at: $foundPy" -ForegroundColor Green
            return $foundPy
        }

        Write-Host "  Installation completed but Python not found in expected location" -ForegroundColor Yellow
        return $null

    } catch {
        Write-Host "  Installer blocked by group policy, trying embeddable package..." -ForegroundColor Yellow
        # Clean up on failure
        Remove-Item $installerPath -Force -ErrorAction SilentlyContinue

        # Try embeddable package as fallback
        return Install-PythonEmbeddable -Version $Version
    }
}

# -----------------------------------------------------------------------------
# Helper function: Install Python using winget (fallback to web download)
# -----------------------------------------------------------------------------
function Install-PythonWithWinget {
    param([string]$Version = "3.13")

    # Check if free-threading version requested
    $isFreeThreaded = $Version -like "*t"
    $baseVersion = $Version -replace 't$', ''

    # First try winget
    $wingetPath = Get-Command winget -ErrorAction SilentlyContinue
    if ($wingetPath) {
        Write-Host "  Installing Python $Version using winget..." -ForegroundColor Cyan
        # Free-threaded builds have different package ID
        if ($isFreeThreaded) {
            $wingetId = "Python.Python.3.$($baseVersion -replace '3\.', '').FreeThreaded"
        } else {
            $wingetId = "Python.Python.$baseVersion"
        }

        try {
            $installResult = & winget install $wingetId --silent --accept-package-agreements --accept-source-agreements 2>&1
            Write-Host "  $installResult"

            # Refresh PATH
            $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")

            # Verify installation - check both standard and free-threaded paths
            $versionNoDot = $baseVersion -replace '\.',''
            $pythonPath = "$env:LOCALAPPDATA\Programs\Python\Python$versionNoDot\python.exe"
            $pythonPathFT = "$env:LOCALAPPDATA\Programs\Python\Python$($versionNoDot)t\python.exe"

            if (Test-Path $pythonPath) {
                Write-Host "  Python installed at: $pythonPath" -ForegroundColor Green
                return $true
            }
            if ($isFreeThreaded -and (Test-Path $pythonPathFT)) {
                Write-Host "  Python (free-threaded) installed at: $pythonPathFT" -ForegroundColor Green
                return $true
            }

            Start-Sleep -Seconds 2
            $systemPy = Find-SystemPython -MinVersion "3.13" -PreferVersion $Version -RequireExact:$script:PythonVersionExplicit
            if ($systemPy) {
                Write-Host "  Python installed: $systemPy" -ForegroundColor Green
                return $true
            }
        } catch {
            Write-Host "  winget install failed: $_" -ForegroundColor Yellow
        }
    } else {
        Write-Host "  winget not available, trying direct download..." -ForegroundColor Yellow
    }

    # Fallback to direct download from python.org
    $installedPath = Install-PythonFromWeb -Version $Version
    return ($null -ne $installedPath)
}

# -----------------------------------------------------------------------------
# Function: PyTorch CUDA wheel index for this machine's NVIDIA driver
# -----------------------------------------------------------------------------
# One index, cu134 (CUDA 13.4, torch 2.15.0 = PYTORCH_PINS in bfs2_installer.py). It runs
# on any driver R580+ via CUDA 13.x minor version compatibility. Drivers older than R580
# cannot run CUDA 13 at all, so that is fatal rather than a fallback.
function Get-TorchCudaIndex {
    $index = "https://download.pytorch.org/whl/cu134"
    $nvSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($nvSmi) {
        $unsupportedDriverMarker = "Unsupported NVIDIA driver for GPU install"
        try {
            $driverLine = (& nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>$null | Select-Object -First 1)
            if ($driverLine) {
                $driverVer = $driverLine.Trim()
                $driverMajor = [int]($driverVer -split '\.')[0]
                if ($driverMajor -lt 580) {
                    Write-Host "    Driver $driverVer < R580 - CUDA 13 is unsupported. Please upgrade your NVIDIA driver to R580 or newer." -ForegroundColor Red
                    throw "$unsupportedDriverMarker (requires R580+)."
                }
            }
        } catch {
            # The unsupported-driver throw above is fatal — rethrow so
            # callers (and CI) see the failure. The broad catch is only
            # meant to swallow nvidia-smi parse / IO errors, not policy.
            if ($_.Exception.Message -like "*$unsupportedDriverMarker*") {
                throw
            }
            Write-Host "    WARNING: Could not parse NVIDIA driver version ($($_.Exception.Message)); using cu134 (needs R580+)." -ForegroundColor Yellow
        }
    }
    return $index
}

# -----------------------------------------------------------------------------
# Helper function: Create venv with fallback and auto-install
# Returns: Python path that was used (or $null if failed)
# -----------------------------------------------------------------------------
function New-VenvWithFallback {
    param(
        [string]$VenvPath,
        [string]$RequestedPython,
        [switch]$SystemPython,
        [string]$ExplicitPythonPath
    )

    $oldErrorAction = $ErrorActionPreference
    $ErrorActionPreference = "Continue"

    # Try 1: Explicit Python path
    if ($ExplicitPythonPath) {
        if (Test-Path $ExplicitPythonPath) {
            Write-Host "  Using explicit Python: $ExplicitPythonPath" -ForegroundColor Cyan
            & uv venv --python $ExplicitPythonPath $VenvPath 2>&1 | Out-Null
            if (Test-Path "$VenvPath\Scripts\python.exe") {
                $ErrorActionPreference = $oldErrorAction
                return $ExplicitPythonPath
            }
        } else {
            Write-Host "  WARNING: Specified Python not found: $ExplicitPythonPath" -ForegroundColor Yellow
        }
    }

    # Try 2: uv-managed Python (unless SystemPython flag)
    if (-not $SystemPython) {
        Write-Host "  Trying uv-managed Python $RequestedPython..." -ForegroundColor Cyan

        # Install if free-threading version
        if ($RequestedPython -like "*t") {
            & uv python install $RequestedPython 2>&1 | Out-Null
        }

        & uv venv --python $RequestedPython $VenvPath 2>&1 | Out-Null

        if (Test-Path "$VenvPath\Scripts\python.exe") {
            Write-Host "  Created with uv-managed Python" -ForegroundColor Green
            $ErrorActionPreference = $oldErrorAction
            return $RequestedPython  # Return the version string for uv-managed
        } else {
            Write-Host "  uv-managed Python blocked by group policy" -ForegroundColor Yellow
        }
    }

    # Try 3: Find existing system Python (prefer requested version, skip 3.14 unless requested)
    Write-Host "  Looking for existing Python installation..." -ForegroundColor Cyan
    $systemPy = Find-SystemPython -MinVersion "3.13" -PreferVersion $RequestedPython -RequireExact:$script:PythonVersionExplicit

    if ($systemPy) {
        $pyVersion = & $systemPy --version 2>&1
        Write-Host "  Found: $systemPy ($pyVersion)" -ForegroundColor Green

        & uv venv --python $systemPy $VenvPath 2>&1 | Out-Null

        if (Test-Path "$VenvPath\Scripts\python.exe") {
            Write-Host "  Created with existing Python" -ForegroundColor Green
            $ErrorActionPreference = $oldErrorAction
            return $systemPy
        }
    }

    # Try 4: Install Python using winget and retry
    Write-Host "  No suitable Python found. Attempting to install..." -ForegroundColor Yellow

    # Determine version to install (keep 't' suffix for free-threading)
    $installVersion = $RequestedPython
    if ([string]::IsNullOrWhiteSpace($installVersion)) {
        $installVersion = "3.13"
    }

    $installed = Install-PythonWithWinget -Version $installVersion

    if ($installed) {
        # Find the newly installed Python
        Start-Sleep -Seconds 2
        $newPy = Find-SystemPython -MinVersion "3.13" -PreferVersion $installVersion -RequireExact:$script:PythonVersionExplicit

        if ($newPy) {
            Write-Host "  Using newly installed Python: $newPy" -ForegroundColor Green
            & uv venv --python $newPy $VenvPath 2>&1 | Out-Null

            if (Test-Path "$VenvPath\Scripts\python.exe") {
                Write-Host "  Created with newly installed Python" -ForegroundColor Green
                $ErrorActionPreference = $oldErrorAction
                return $newPy
            }
        }
    }

    $ErrorActionPreference = $oldErrorAction
    return $null
}

# -----------------------------------------------------------------------------
# Step 6: Create virtual environment with uv
# -----------------------------------------------------------------------------
Write-Host "[6/8] Creating virtual environment..." -ForegroundColor Yellow

if (Test-Path ".venv") {
    Write-Host "  Existing .venv found. Removing..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force ".venv"
}

# Create main venv with automatic fallback
# Returns the Python path/version that was successfully used
$venvParams = @{
    VenvPath = ".venv"
    RequestedPython = $PythonVersion
    SystemPython = $SystemPython
}
if ($PythonPath) {
    $venvParams.ExplicitPythonPath = $PythonPath
}
$script:UsedPython = New-VenvWithFallback @venvParams

if (-not $script:UsedPython) {
    Write-Host ""
    Write-Host "  ERROR: Failed to create virtual environment" -ForegroundColor Red
    Write-Host "  No compatible Python found. Please install Python 3.13+" -ForegroundColor Yellow
    Write-Host ""
    exit 1
}

Write-Host "  Virtual environment created (using: $script:UsedPython)" -ForegroundColor Green

# Activate virtual environment
$activateScript = ".\.venv\Scripts\Activate.ps1"
if (Test-Path $activateScript) {
    & $activateScript
} else {
    Write-Host "  Warning: Could not find activation script" -ForegroundColor Yellow
}

# -----------------------------------------------------------------------------
# Step 7: Install BFS2 package
# -----------------------------------------------------------------------------
Write-Host "[7/8] Installing BFS2 package..." -ForegroundColor Yellow

# Build extras string
$extras = @("label-free")
if ($InstallGpu) {
    $extras += "gpu"
}
if ($Dev) {
    $extras += "dev"
}

# Temporarily allow stderr output from uv pip install (shows progress)
$oldErrorAction = $ErrorActionPreference
$ErrorActionPreference = "Continue"

# Python 3.14 / 3.14t: pre-install pylibCZIrw 6.1.0+py314.fork from the
# derekthirstrup fork release because Zeiss/pylibCZIrw has no cp314 or
# cp314t wheels on PyPI yet. bioio-czi will then resolve its transitive
# dep as already satisfied. Remove once upstream ships cp314/cp314t.
#
# Gate on the venv's *actual* interpreter, not $PythonVersion. The earlier
# bootstrap may fall back to a system Python (3.13/3.12) when 3.14 isn't
# available, so the requested string can diverge from the truth.
#
# Append "t" for free-threaded builds so we don't try to install a cp314
# wheel on a cp314t interpreter — `sys.version_info` reports `(3, 14)` for
# both, but their ABIs are not compatible.
$venvPython = Join-Path (Get-Location) ".venv\Scripts\python.exe"
$actualPyMinor = ""
$actualPyArch = ""
$actualPyBits = 0
if (Test-Path $venvPython) {
    # Probe the venv interpreter for version, ABI, and architecture in one call.
    # Wheel compatibility is determined by the *interpreter*, not the host OS:
    # a 32-bit Python on a 64-bit Windows host satisfies host-OS arch checks
    # but cannot load a win_amd64 wheel. platform.machine() + struct.calcsize("P")
    # report what the interpreter itself is, which is what pip resolves against.
    # Avoid an f-string brace expression for the bit-width because that would
    # nest a quote inside the f-string delimiter — works only under PEP 701
    # (Python 3.12+). Plain concatenation keeps the probe parseable on any 3.x
    # interpreter the venv might surface during fallback bootstraps.
    #
    # The Python code must contain NO double quotes. Windows PowerShell 5.1
    # (`powershell.exe`) passes native arguments without escaping embedded `"`, so
    # Python received truncated code, the probe failed, and every gate keyed on
    # $actualPyMinor below silently did nothing: the cp314t Qt exclusion, the
    # fork-wheel pre-installs and the mahotas wheel. PowerShell 7.3+ escapes them,
    # which is why the bug did not show under pwsh.
    $pyProbe = "import platform, struct, sys, sysconfig; t = 't' if sysconfig.get_config_var('Py_GIL_DISABLED') else ''; print(str(sys.version_info.major) + '.' + str(sys.version_info.minor) + t + '|' + platform.machine().lower() + '|' + str(struct.calcsize('P') * 8))"
    $probeOut = @(& $venvPython -c $pyProbe 2>&1 | ForEach-Object { "$_" })
    $probeLine = $probeOut | Where-Object { $_ -match '^\d+\.\d+t?\|' } | Select-Object -First 1
    if ($LASTEXITCODE -ne 0 -or -not $probeLine) {
        # Everything below depends on knowing the interpreter; guessing produces an
        # install that fails late (or silently lacks its platform wheels).
        $ErrorActionPreference = $oldErrorAction
        Write-Host "  ERROR: could not identify the venv interpreter ($venvPython):" -ForegroundColor Red
        $probeOut | ForEach-Object { Write-Host "    $_" -ForegroundColor Red }
        throw "venv interpreter probe failed"
    }
    $parts = ($probeLine.Trim() -split '\|', 3)
    $actualPyMinor = $parts[0]
    $actualPyArch = $parts[1]
    $actualPyBits = [int]$parts[2]
}
# Architecture must match: win_amd64 is the only Windows wheel built. Gate on
# the venv interpreter's reported arch + bit-width, not host-OS env vars.
$archAMD64 = ($actualPyBits -eq 64) -and ($actualPyArch -in @("amd64", "x86_64"))
if (($actualPyMinor -eq "3.14" -or $actualPyMinor -eq "3.14t") -and $archAMD64) {
    if ($actualPyMinor -eq "3.14t") {
        $pylibczirwAbi = "cp314t"
        $expectedSha = "8e26ad832edffcd2410e929e21b80bc47f68372cf0bcd823e37fb3d419c403cb"
    } else {
        $pylibczirwAbi = "cp314"
        $expectedSha = "9722c4d17acd7606c7b6e3903dafee182f8697d55ee55429627429128015f3aa"
    }
    $pylibczirwWheelName = "pylibczirw-6.1.0+py314.fork-cp314-${pylibczirwAbi}-win_amd64.whl"
    $pylibczirwWheel = "https://github.com/derekthirstrup/pylibczirw/releases/download/v6.1.0%2Bpy314/$pylibczirwWheelName"
    Write-Host "  Pre-installing pylibCZIrw 6.1.0+py314.fork ($pylibczirwAbi wheel from fork)..." -ForegroundColor Cyan
    $tmpWheel = Join-Path $env:TEMP $pylibczirwWheelName
    try {
        Invoke-WebRequest -Uri $pylibczirwWheel -OutFile $tmpWheel -UseBasicParsing
    } catch {
        Write-Host "  ERROR: pylibCZIrw $pylibczirwAbi wheel download failed: $_" -ForegroundColor Red
        $ErrorActionPreference = $oldErrorAction
        throw "pylibCZIrw $pylibczirwAbi download failed (url: $pylibczirwWheel)"
    }
    $actualSha = (Get-FileHash -Path $tmpWheel -Algorithm SHA256).Hash.ToLower()
    if ($actualSha -ne $expectedSha) {
        Remove-Item -Force $tmpWheel -ErrorAction SilentlyContinue
        Write-Host "  ERROR: pylibCZIrw $pylibczirwAbi wheel SHA256 mismatch — refusing to install." -ForegroundColor Red
        Write-Host "    Expected: $expectedSha" -ForegroundColor Red
        Write-Host "    Actual:   $actualSha" -ForegroundColor Red
        $ErrorActionPreference = $oldErrorAction
        throw "pylibCZIrw $pylibczirwAbi SHA256 mismatch"
    }
    Write-Host "  SHA256 verified" -ForegroundColor Green
    & uv pip install $tmpWheel 2>&1 | Write-Host
    $installRC = $LASTEXITCODE
    Remove-Item -Force $tmpWheel -ErrorAction SilentlyContinue
    if ($installRC -ne 0) {
        Write-Host "  ERROR: pylibCZIrw $pylibczirwAbi pre-install failed" -ForegroundColor Red
        $ErrorActionPreference = $oldErrorAction
        throw "pylibCZIrw $pylibczirwAbi pre-install failed"
    }
} elseif ($PythonVersion -eq "3.14" -or $PythonVersion -eq "3.14t") {
    # User asked for 3.14 / 3.14t but either the venv interpreter didn't match
    # or the architecture isn't covered. Continue without pre-install — pip
    # will try a source build (likely to fail without MSVC).
    Write-Host "  Skipping pylibCZIrw pre-install: venv Python is '$actualPyMinor' / arch '$actualPyArch' / bits '$actualPyBits'. Pip may attempt a source build." -ForegroundColor Yellow
}

# ---------------------------------------------------------------------------
# Free-threaded (cp314t) Windows fork-wheel pre-installs.
#
# Mirrors bfs2_installer.py's _preinstall_* methods for the cp314t ABI on
# win_amd64. Each is OPTIONAL/GPU/UI, so a failure WARNS and continues
# (skip-with-warning) — unlike the pylibCZIrw hard dep above which throws.
# All gate on the PROBED venv ABI ($actualPyMinor) + $archAMD64, matching
# the .exe which gates on the venv interpreter, not the requested version.
# Must run BEFORE the main editable install so uv sees them satisfied and
# does not attempt a source build. cupy-cuda13x is not among them: 14.2.0
# ships cp314t wheels for Windows and Linux on PyPI.
# ---------------------------------------------------------------------------

# opencv-python-headless: ships only an abi3 wheel which uv rejects on cp314t.
# cp314t-only. SHA from OPENCV_CP314T_SHA256["win_amd64"] in bfs2_installer.py.
if (($actualPyMinor -eq "3.14t") -and $archAMD64) {
    $opencvSha = "995bd4dd1757dcbdc115a8846802e8069022dc9ec19767b92d066c2cf4dc7af7"
    $opencvWheelName = "opencv_python_headless-5.0.0.93-cp314-cp314t-win_amd64.whl"
    $opencvWheel = "https://github.com/derekthirstrup/opencv-python/releases/download/v5.0.0.93%2Bpy314/$opencvWheelName"
    Write-Host "  Pre-installing opencv-python-headless 5.0.0.93 from fork release (cp314t wheel for win_amd64)..." -ForegroundColor Cyan
    $tmpWheel = Join-Path $env:TEMP $opencvWheelName
    try {
        Invoke-WebRequest -Uri $opencvWheel -OutFile $tmpWheel -UseBasicParsing
    } catch {
        Write-Host "  ERROR: opencv-python-headless cp314t wheel download failed: $_" -ForegroundColor Red
        $ErrorActionPreference = $oldErrorAction
        throw "opencv-python-headless cp314t download failed (url: $opencvWheel)"
    }
    $actualSha = (Get-FileHash -Path $tmpWheel -Algorithm SHA256).Hash.ToLower()
    if ($actualSha -ne $opencvSha) {
        Remove-Item -Force $tmpWheel -ErrorAction SilentlyContinue
        Write-Host "  ERROR: opencv-python-headless cp314t wheel SHA256 mismatch — refusing to install." -ForegroundColor Red
        Write-Host "    Expected: $opencvSha" -ForegroundColor Red
        Write-Host "    Actual:   $actualSha" -ForegroundColor Red
        $ErrorActionPreference = $oldErrorAction
        throw "opencv-python-headless cp314t SHA256 mismatch"
    }
    Write-Host "  SHA256 verified" -ForegroundColor Green
    & uv pip install $tmpWheel 2>&1 | Write-Host
    $installRC = $LASTEXITCODE
    Remove-Item -Force $tmpWheel -ErrorAction SilentlyContinue
    if ($installRC -ne 0) {
        Write-Host "  ERROR: opencv-python-headless cp314t pre-install failed" -ForegroundColor Red
        $ErrorActionPreference = $oldErrorAction
        throw "opencv-python-headless cp314t pre-install failed"
    }
}

# pywin32 (mcp and napari on Windows). cp314t-only, Windows-only. A genuine
# cp314t wheel source-built from mhammond/pywin32 tag b312 by
# build-freethreaded-wheels.yml (build-pywin32); a retagged cp314 wheel imports
# python314.dll and cannot load. SHA from PYWIN32_CP314T_SHA256["win_amd64"].
if (($actualPyMinor -eq "3.14t") -and $archAMD64) {
    $pywin32Sha = "7966f44e33d8a2c4c4d69d0333313ad6a268ed7561b62e06f2073e4a3f55cd60"
    $pywin32WheelName = "pywin32-312-cp314-cp314t-win_amd64.whl"
    $pywin32Wheel = "https://github.com/derekthirstrup/bfs2-wheels/releases/download/freethreaded-wheels-v1/$pywin32WheelName"
    Write-Host "  Pre-installing pywin32 312 source-built cp314t wheel (win_amd64)..." -ForegroundColor Cyan
    $tmpWheel = Join-Path $env:TEMP $pywin32WheelName
    try {
        Invoke-WebRequest -Uri $pywin32Wheel -OutFile $tmpWheel -UseBasicParsing
    } catch {
        Write-Host "  ERROR: pywin32 cp314t wheel download failed: $_" -ForegroundColor Red
        $ErrorActionPreference = $oldErrorAction
        throw "pywin32 cp314t download failed (url: $pywin32Wheel)"
    }
    $actualSha = (Get-FileHash -Path $tmpWheel -Algorithm SHA256).Hash.ToLower()
    if ($actualSha -ne $pywin32Sha) {
        Remove-Item -Force $tmpWheel -ErrorAction SilentlyContinue
        Write-Host "  ERROR: pywin32 cp314t wheel SHA256 mismatch — refusing to install." -ForegroundColor Red
        Write-Host "    Expected: $pywin32Sha" -ForegroundColor Red
        Write-Host "    Actual:   $actualSha" -ForegroundColor Red
        $ErrorActionPreference = $oldErrorAction
        throw "pywin32 cp314t SHA256 mismatch"
    }
    Write-Host "  SHA256 verified" -ForegroundColor Green
    & uv pip install $tmpWheel 2>&1 | Write-Host
    $installRC = $LASTEXITCODE
    Remove-Item -Force $tmpWheel -ErrorAction SilentlyContinue
    if ($installRC -ne 0) {
        Write-Host "  ERROR: pywin32 cp314t pre-install failed" -ForegroundColor Red
        $ErrorActionPreference = $oldErrorAction
        throw "pywin32 cp314t pre-install failed"
    }
}

# PySide6 (napari's Qt binding). cp314t-only, win_amd64-only. Qt for Python
# publishes only abi3 wheels, which a free-threaded interpreter cannot load (a
# retagged one still fails on import), so this pre-installs the shiboken6 +
# PySide6_Essentials wheels source-built for cp314t by
# build-freethreaded-wheels.yml (build-pyside6-windows). Both are LGPL-3.0; never
# put PyQt6 (GPL-3.0) here. SHAs from PYSIDE6_CP314T_SHA256["win_amd64"] in
# bfs2_installer.py. Mirrors _preinstall_pyside6_py314.
$qtPreinstalled = $false
if (($actualPyMinor -eq "3.14t") -and $archAMD64) {
    $pysideVersion = "6.12.0"
    $pysideShas = [ordered]@{
        "shiboken6" = "ca4dc8238766eb75135b09597a7f783fe4fdc6ac531fdb802d831128ada272fe"
        "pyside6_essentials" = "32b8cb62b33fb6c6b9a9f58f628c6386bebc30a4edf4d768222a56ca0607533e"
    }
    Write-Host "  Pre-installing PySide6 $pysideVersion source-built cp314t wheels (shiboken6 + PySide6_Essentials, win_amd64)..." -ForegroundColor Cyan
    $pysideFiles = @()
    foreach ($dist in $pysideShas.Keys) {
        $wheelName = "$dist-$pysideVersion-cp314-cp314t-win_amd64.whl"
        $wheelUrl = "https://github.com/derekthirstrup/bfs2-wheels/releases/download/freethreaded-wheels-v1/$wheelName"
        $tmpWheel = Join-Path $env:TEMP $wheelName
        try {
            Invoke-WebRequest -Uri $wheelUrl -OutFile $tmpWheel -UseBasicParsing
        } catch {
            Write-Host "  ERROR: $dist cp314t wheel download failed: $_" -ForegroundColor Red
            $ErrorActionPreference = $oldErrorAction
            throw "$dist cp314t download failed (url: $wheelUrl)"
        }
        $actualSha = (Get-FileHash -Path $tmpWheel -Algorithm SHA256).Hash.ToLower()
        if ($actualSha -ne $pysideShas[$dist]) {
            Remove-Item -Force $tmpWheel -ErrorAction SilentlyContinue
            Write-Host "  ERROR: $dist cp314t wheel SHA256 mismatch - refusing to install." -ForegroundColor Red
            Write-Host "    Expected: $($pysideShas[$dist])" -ForegroundColor Red
            Write-Host "    Actual:   $actualSha" -ForegroundColor Red
            $ErrorActionPreference = $oldErrorAction
            throw "$dist cp314t SHA256 mismatch"
        }
        Write-Host "  SHA256 verified ($dist)" -ForegroundColor Green
        $pysideFiles += $tmpWheel
    }
    # --no-deps: Essentials' shiboken6==X must not send uv to PyPI's abi3 shiboken6.
    & uv pip install --no-deps @pysideFiles 2>&1 | Write-Host
    $installRC = $LASTEXITCODE
    $pysideFiles | ForEach-Object { Remove-Item -Force $_ -ErrorAction SilentlyContinue }
    if ($installRC -ne 0) {
        Write-Host "  ERROR: PySide6 cp314t pre-install failed" -ForegroundColor Red
        $ErrorActionPreference = $oldErrorAction
        throw "PySide6 cp314t pre-install failed"
    }
    $qtPreinstalled = $true
}

# The PySide6 dist itself ships only abi3 wheels, and its meta wheel would also
# demand the abi3-only PySide6_Addons, so on cp314t it always leaves the resolve.
# Gated on the interpreter ALONE: that holds on arm64 as much as amd64, and an
# arch gate would let a 3.14t arm64 install fall through to an unsatisfiable
# resolve. Matches install.sh's qt_override_args gate.
$qtOverrideArgs = @()
if (($actualPyMinor -eq "3.14t") -and $qtPreinstalled) {
    # Only pyside6 is suppressed: napari[pyside6]'s extra then adds nothing, so
    # napari resolves against the pre-installed PySide6_Essentials, and pyproject's
    # napari[pyside6] override (which merges with this file) still keeps nellie's
    # napari[all] from pulling GPL PyQt6. Verified against uv.
    $qtOverridesFile = Join-Path $env:TEMP "bfs2-cp314t-qt-overrides.txt"
    @(
        '# Generated by install.ps1 for cp314t win_amd64: PySide6_Essentials is pre-installed.',
        '# An always-false marker removes the requirement from uv''s resolve.',
        'pyside6 ; python_version < "0"'
    ) | Set-Content -Path $qtOverridesFile -Encoding utf8
    $qtOverrideArgs = @("--overrides", $qtOverridesFile)
} elseif ($actualPyMinor -eq "3.14t") {
    Write-Host "  Skipping Qt binding pre-install: no cp314t PySide6 build for this architecture." -ForegroundColor Yellow
    Write-Host "    The napari GUI will be unavailable on this free-threaded" -ForegroundColor Yellow
    Write-Host "    interpreter; headless processing is unaffected." -ForegroundColor Yellow

    # Warning alone is not enough: pyside6 and napari are *core* dependencies, so
    # the editable install below would still try to resolve them and abort on the
    # missing cp314t wheel. bfs2_installer.py handles this by dropping them from
    # the explicit requirement list it builds (_mark_unavailable("pyside6") /
    # ("napari")); this script has no such list — it delegates the whole resolve
    # to `uv pip install -e .[extras]` — so it drops them with an override whose
    # marker can never be true, which makes uv treat the requirement as
    # inapplicable and omit it entirely. Verified against uv: an overridden
    # requirement with an always-false marker disappears from the resolve while
    # its siblings are unaffected.
    $qtOverridesFile = Join-Path $env:TEMP "bfs2-no-qt-cp314t-overrides.txt"
    @(
        '# Generated by install.ps1 for cp314t, where no PySide6 build exists for this architecture.',
        '# An always-false marker removes the requirement from uv''s resolve.',
        'pyside6 ; python_version < "0"',
        'napari ; python_version < "0"'
    ) | Set-Content -Path $qtOverridesFile -Encoding utf8
    $qtOverrideArgs = @("--overrides", $qtOverridesFile)
    Write-Host "    Excluding pyside6 and napari from the install (headless)." -ForegroundColor Yellow
}

# mahotas (cp_measure transitive): PyPI ships win_amd64 only through cp312, so
# cp313/cp314/cp314t source-build (needs MSVC). Pre-install a prebuilt wheel.
# BFS-repo release (sync rewrites derekthirstrup/BFS -> AllenCell). An empty SHA
# => skip-with-warning (uv source-builds where MSVC exists); non-fatal throughout.
# SHAs from MAHOTAS_SHA256 in bfs2_installer.py.
if ($archAMD64) {
    $mahotasAbi = ""
    $mahotasSha = ""
    if ($actualPyMinor -eq "3.13") {
        $mahotasAbi = "cp313"
        $mahotasSha = "dabc71f56b618f2c5e7e8cbfa4c3a170d321a87e54cc3eb464ec1d9029576066"
    } elseif ($actualPyMinor -eq "3.14") {
        $mahotasAbi = "cp314"
        $mahotasSha = "b20b0e634dd39b8f1125546e1044f64694dac5241c5a443fa30724a3f27355be"
    } elseif ($actualPyMinor -eq "3.14t") {
        $mahotasAbi = "cp314t"
        $mahotasSha = "d0f5747eea68fbcf5029afe0d5eefff90950a6f85e1c114cecfbc9f7ba10906d"
    }
    if ($mahotasAbi -ne "") {
        if ([string]::IsNullOrWhiteSpace($mahotasSha)) {
            Write-Host "  No prebuilt mahotas $mahotasAbi wheel pinned for win_amd64; uv will source-build mahotas (needs Microsoft C++ Build Tools)." -ForegroundColor Yellow
        } else {
            # Wheel filename uses the interpreter tag then the ABI tag; the
            # interpreter tag is cp314 for the cp314t free-threaded ABI.
            $mahotasPyTag = if ($mahotasAbi -eq "cp314t") { "cp314" } else { $mahotasAbi }
            $mahotasWheelName = "mahotas-1.4.18-${mahotasPyTag}-${mahotasAbi}-win_amd64.whl"
            $mahotasWheel = "https://github.com/derekthirstrup/bfs2-wheels/releases/download/mahotas-wheels-v1.4.18/$mahotasWheelName"
            Write-Host "  Pre-installing mahotas 1.4.18 prebuilt wheel ($mahotasAbi for win_amd64)..." -ForegroundColor Cyan
            $tmpWheel = Join-Path $env:TEMP $mahotasWheelName
            $mahotasDownloaded = $true
            try {
                Invoke-WebRequest -Uri $mahotasWheel -OutFile $tmpWheel -UseBasicParsing
            } catch {
                Write-Host "  Warning: mahotas $mahotasAbi download failed (non-fatal; uv will source-build if MSVC Build Tools exist): $_" -ForegroundColor Yellow
                $mahotasDownloaded = $false
            }
            if ($mahotasDownloaded) {
                $actualSha = (Get-FileHash -Path $tmpWheel -Algorithm SHA256).Hash.ToLower()
                if ($actualSha -ne $mahotasSha) {
                    Write-Host "  Warning: mahotas $mahotasAbi SHA256 mismatch — skipping (non-fatal)." -ForegroundColor Yellow
                    Write-Host "    Expected: $mahotasSha" -ForegroundColor Yellow
                    Write-Host "    Actual:   $actualSha" -ForegroundColor Yellow
                } else {
                    & uv pip install $tmpWheel 2>&1 | Write-Host
                    if ($LASTEXITCODE -ne 0) {
                        Write-Host "  Warning: mahotas $mahotasAbi install failed (non-fatal)." -ForegroundColor Yellow
                    }
                }
                Remove-Item -Force $tmpWheel -ErrorAction SilentlyContinue
            }
        }
    }
}

# centrosome (cp_measure requirement): PyPI ships centrosome wheels only through
# cp313 on every platform, so cp314 (GIL) source-builds (needs MSVC). Pre-install
# a prebuilt wheel. 3.13 and 3.14 are both covered here; cp314t is
# handled by the free-threaded set below. BFS-repo release (sync rewrites
# derekthirstrup/BFS -> AllenCell). An empty SHA => skip-with-warning (uv
# source-builds where MSVC exists); non-fatal throughout. SHA (win_amd64) from
# CENTROSOME_SHA256 in bfs2_installer.py.
if ($archAMD64 -and (($actualPyMinor -eq "3.13") -or ($actualPyMinor -eq "3.14"))) {
    $centrosomeVersion = "1.3.4"
    # 3.13 is pinned here TOO. Its upstream PyPI wheel exists but declares
    # pillow<12, which pins the environment to a Pillow carrying ~25 open
    # advisories, so it is served from the -pillow12 release with that bound
    # rewritten out of the METADATA (compiled extensions byte-identical).
    if ($actualPyMinor -eq "3.13") {
        $centrosomeAbi = "cp313"
        $centrosomeSha = "69d5f794ecff72644f7121e1a26594338af19472d60ab960bcb47f99bd59c41f"
    } else {
        $centrosomeAbi = "cp314"
        $centrosomeSha = "947db335388f4339bc81934eab99171d0c30b8cf6cc1e9722d78cfa91cc33b17"
    }
    if ([string]::IsNullOrWhiteSpace($centrosomeSha)) {
        Write-Host "  No prebuilt centrosome $centrosomeAbi wheel pinned for win_amd64; uv will source-build centrosome (needs Microsoft C++ Build Tools)." -ForegroundColor Yellow
    } else {
        $centrosomeWheelName = "centrosome-${centrosomeVersion}-${centrosomeAbi}-${centrosomeAbi}-win_amd64.whl"
        $centrosomeWheel = "https://github.com/derekthirstrup/bfs2-wheels/releases/download/centrosome-wheels-v${centrosomeVersion}-pillow12/$centrosomeWheelName"
        Write-Host "  Pre-installing centrosome $centrosomeVersion prebuilt wheel ($centrosomeAbi for win_amd64)..." -ForegroundColor Cyan
        $tmpWheel = Join-Path $env:TEMP $centrosomeWheelName
        $centrosomeDownloaded = $true
        try {
            Invoke-WebRequest -Uri $centrosomeWheel -OutFile $tmpWheel -UseBasicParsing
        } catch {
            Write-Host "  Warning: centrosome $centrosomeAbi download failed (non-fatal; uv will source-build if MSVC Build Tools exist): $_" -ForegroundColor Yellow
            $centrosomeDownloaded = $false
        }
        if ($centrosomeDownloaded) {
            $actualSha = (Get-FileHash -Path $tmpWheel -Algorithm SHA256).Hash.ToLower()
            if ($actualSha -ne $centrosomeSha) {
                Write-Host "  Warning: centrosome cp314 SHA256 mismatch - skipping (non-fatal)." -ForegroundColor Yellow
                Write-Host "    Expected: $centrosomeSha" -ForegroundColor Yellow
                Write-Host "    Actual:   $actualSha" -ForegroundColor Yellow
            } else {
                & uv pip install $tmpWheel 2>&1 | Write-Host
                if ($LASTEXITCODE -ne 0) {
                    Write-Host "  Warning: centrosome cp314 install failed (non-fatal)." -ForegroundColor Yellow
                }
            }
            Remove-Item -Force $tmpWheel -ErrorAction SilentlyContinue
        }
    }
}

# Free-threaded (cp314t) set: zstandard / duckdb / centrosome / google-crc32c have
# no usable cp314t wheel on PyPI (numcodecs does from 0.17.1); pre-install prebuilt ones so 3.14t doesn't need a
# compiler. cp314t-only. BFS-repo release (sync -> AllenCell). Each empty SHA =>
# skip-with-warning; each package non-fatal independently. SHAs (win_amd64) from
# FREETHREADED_WHEELS in bfs2_installer.py.
if (($actualPyMinor -eq "3.14t") -and $archAMD64) {
    $freethreadedWheels = @(
        @{ Name = "zstandard"; Version = "0.25.0"; Sha = "cb5073df627ad07b041c72829381fa4e24298da7217ac1e11beeae09c2efd16a" },
        @{ Name = "duckdb"; Version = "2.0.0"; Sha = "632f62745e6bc6514e3fcefd03c5d0900442848255bbf4c1d88c291016ce417f" },
        # Release override: centrosome's cp314t wheels live under the -pillow12 tag
        # because upstream declares pillow<12, which would pin the environment to a
        # Pillow carrying ~25 open advisories. The others are unmodified and stay
        # on freethreaded-wheels-v1. Mirrors FREETHREADED_WHEELS["centrosome"]["release"].
        @{ Name = "centrosome"; Version = "1.3.4"; Sha = "20d554650d3851e3cf984544e96ad3be6d54a542c334591868224e808ffc35db"; Release = "centrosome-wheels-v1.3.4-pillow12" },
        # Built WITH its C extension: a source build silently falls back to pure Python.
        @{ Name = "google-crc32c"; Version = "1.9.0"; Sha = "f828d91277d53c049b1dcf49243869151d85dee9611eecd2d133333c10bcd8a9" }
    )
    foreach ($ft in $freethreadedWheels) {
        $ftName = $ft.Name
        $ftVer = $ft.Version
        $ftSha = $ft.Sha
        $ftRelease = if ($ft.Release) { $ft.Release } else { "freethreaded-wheels-v1" }
        if ([string]::IsNullOrWhiteSpace($ftSha)) {
            Write-Host "  No prebuilt $ftName cp314t wheel pinned for win_amd64; uv will source-build $ftName (needs a C/C++ compiler)." -ForegroundColor Yellow
            continue
        }
        # PEP 427: dist name normalizes '-' to '_'. Interpreter tag is cp314 for cp314t.
        $ftDist = $ftName.Replace("-", "_")
        $ftWheelName = "$ftDist-$ftVer-cp314-cp314t-win_amd64.whl"
        $ftWheel = "https://github.com/derekthirstrup/bfs2-wheels/releases/download/$ftRelease/$ftWheelName"
        Write-Host "  Pre-installing $ftName $ftVer prebuilt cp314t wheel (win_amd64)..." -ForegroundColor Cyan
        $tmpWheel = Join-Path $env:TEMP $ftWheelName
        $ftDownloaded = $true
        try {
            Invoke-WebRequest -Uri $ftWheel -OutFile $tmpWheel -UseBasicParsing
        } catch {
            Write-Host "  Warning: $ftName cp314t download failed (non-fatal): $_" -ForegroundColor Yellow
            $ftDownloaded = $false
        }
        if ($ftDownloaded) {
            $actualSha = (Get-FileHash -Path $tmpWheel -Algorithm SHA256).Hash.ToLower()
            if ($actualSha -ne $ftSha) {
                Write-Host "  Warning: $ftName cp314t SHA256 mismatch — skipping (non-fatal)." -ForegroundColor Yellow
                Write-Host "    Expected: $ftSha" -ForegroundColor Yellow
                Write-Host "    Actual:   $actualSha" -ForegroundColor Yellow
            } else {
                & uv pip install $tmpWheel 2>&1 | Write-Host
                if ($LASTEXITCODE -ne 0) {
                    Write-Host "  Warning: $ftName cp314t install failed (non-fatal)." -ForegroundColor Yellow
                }
            }
            Remove-Item -Force $tmpWheel -ErrorAction SilentlyContinue
        }
    }
}

# PyPI's Windows torch wheels are CPU-only, so the [gpu] extra needs the PyTorch CUDA
# index or every GPU path (Cellpose 4, TensorRT) silently runs without CUDA. The locked
# requirements are compiled with the same two flags.
$torchIndexArgs = @()
if ($InstallGpu) {
    $torchCudaIndex = Get-TorchCudaIndex
    $torchIndexArgs = @("--extra-index-url", $torchCudaIndex, "--index-strategy", "unsafe-best-match")
}
if ($extras.Count -gt 0) {
    $extrasStr = $extras -join ","
    Write-Host "  Installing with extras: [$extrasStr]" -ForegroundColor Cyan
    & uv pip install -e ".[$extrasStr]" @qtOverrideArgs @torchIndexArgs 2>&1 | Write-Host
} else {
    Write-Host "  Installing base package" -ForegroundColor Cyan
    & uv pip install -e "." @qtOverrideArgs @torchIndexArgs 2>&1 | Write-Host
}
if ($LASTEXITCODE -ne 0) {
    # Every step after this assumes bfs2 and its dependencies are importable, so a
    # failed resolve/build here must stop the install instead of reporting success.
    $ErrorActionPreference = $oldErrorAction
    Write-Host "  ERROR: installing BFS2 and its dependencies failed (uv exit code $LASTEXITCODE). See the uv output above." -ForegroundColor Red
    throw "BFS2 package install failed"
}

# triton-windows: torch.compile / TensorRT inductor kernel backend on Windows.
# torch pins `triton` only on Linux and PyPI ships no Windows triton, so without
# this a Windows GPU env can't generate kernels (lowering fails with "object()
# takes no arguments"). Kept out of the [gpu] extra because triton-windows has no
# cp314t wheel, which would break the 3.14t resolve (see pyproject [compile]).
# Non-fatal throughout: torch.compile/TRT degrade to eager. 3.13/3.14 resolve from
# PyPI; 3.14t installs the source-built cp314t wheel from the freethreaded release
# (github.com/AllenCell/biofile-segmentation -> AllenCell on sync), matching the .exe route.
if ($InstallGpu) {
    # Gate on the PROBED venv ABI ($actualPyMinor), not the requested
    # $PythonVersion: venv creation may fall back (e.g. 3.14t -> 3.13/3.14), and a
    # compatible fallback env still needs triton-windows.
    if (($actualPyMinor -eq "3.14t") -and $archAMD64) {
        # No cp314t triton-windows on PyPI; pull the source-built wheel from the
        # freethreaded release and SHA-verify it. Keep the SHA in sync with
        # TRITON_CP314T_SHA256 in bfs2_installer.py.
        $tritonSha = "6c970aeb3f3696df5f57dd6e17056c0fc61f7ea19aa8655bbacab773f7858787"
        if ([string]::IsNullOrWhiteSpace($tritonSha)) {
            Write-Host "  NOTE: no cp314t triton-windows wheel pinned yet; torch.compile/TensorRT are unavailable on 3.14t Windows (falls back to eager)." -ForegroundColor Yellow
        } else {
            $tritonWheelName = "triton_windows-3.9.0.post30-cp314-cp314t-win_amd64.whl"
            $tritonWheel = "https://github.com/derekthirstrup/bfs2-wheels/releases/download/freethreaded-wheels-v1/$tritonWheelName"
            Write-Host "  Pre-installing triton-windows 3.9.0.post30 cp314t (source-built free-threaded wheel)..." -ForegroundColor Cyan
            $tmpWheel = Join-Path $env:TEMP $tritonWheelName
            $tritonDownloaded = $true
            try {
                Invoke-WebRequest -Uri $tritonWheel -OutFile $tmpWheel -UseBasicParsing
            } catch {
                Write-Host "  Warning: triton-windows cp314t download failed (non-fatal; torch.compile falls back to eager): $_" -ForegroundColor Yellow
                $tritonDownloaded = $false
            }
            if ($tritonDownloaded) {
                $actualSha = (Get-FileHash -Path $tmpWheel -Algorithm SHA256).Hash.ToLower()
                if ($actualSha -ne $tritonSha) {
                    Write-Host "  Warning: triton-windows cp314t SHA256 mismatch — skipping (non-fatal)." -ForegroundColor Yellow
                    Write-Host "    Expected: $tritonSha" -ForegroundColor Yellow
                    Write-Host "    Actual:   $actualSha" -ForegroundColor Yellow
                } else {
                    & uv pip install $tmpWheel 2>&1 | Write-Host
                    if ($LASTEXITCODE -ne 0) {
                        Write-Host "  Warning: triton-windows cp314t install failed (non-fatal)." -ForegroundColor Yellow
                    }
                }
                Remove-Item -Force $tmpWheel -ErrorAction SilentlyContinue
            }
        }
    } elseif (($actualPyMinor -in @("3.13", "3.14")) -and $archAMD64) {
        Write-Host "  Installing triton-windows (torch.compile / TensorRT kernel backend)..." -ForegroundColor Cyan
        & uv pip install "triton-windows==3.9.0.post30" 2>&1 | Write-Host
        if ($LASTEXITCODE -ne 0) {
            Write-Host "  Warning: triton-windows install failed (non-fatal; torch.compile falls back to eager)." -ForegroundColor Yellow
        }
    } else {
        Write-Host "  Skipping triton-windows: venv Python is '$actualPyMinor' / arch '$actualPyArch' / bits '$actualPyBits' (no matching wheel)." -ForegroundColor Yellow
    }
}

# ---------------------------------------------------------------------------
# TensorRT optimization stack (onnx + tensorrt). GPU-only, post-resolve.
# Mirrors _install_tensorrt_stack:
#   - 3.13 / 3.14 (upstream wheels exist): resolve onnx>=1.17, tensorrt==11.4.0.106
#     from PyPI + pypi.nvidia.com.
#   - 3.14t: onnx from PyPI, then the BFS-built cp314t tensorrt bindings wheel
#     (_preinstall_tensorrt_py314).
# NON-FATAL throughout: TRT degrades to plain PyTorch at runtime, so a hiccup
# never aborts the install. SHA from TENSORRT_CP314T_SHA256 in bfs2_installer.py.
# torch-tensorrt is not installed until a release supports torch 2.15 + TensorRT
# 11.4; a copy left by an earlier install is removed, because a torch-tensorrt 2.14
# binary fails to load against torch 2.15.
# ---------------------------------------------------------------------------
& uv pip uninstall torch-tensorrt 2>&1 | Write-Host
if ($LASTEXITCODE -ne 0) {
    Write-Host "  Warning: stale torch-tensorrt uninstall failed (non-fatal)." -ForegroundColor Yellow
}
if ($InstallGpu -and $archAMD64) {
    if ($actualPyMinor -eq "3.14t") {
        # onnx HAS cp314t wheels on PyPI; the tensorrt bindings do not.
        Write-Host "  Installing onnx (TensorRT stack) from PyPI..." -ForegroundColor Cyan
        & uv pip install "onnx>=1.17" 2>&1 | Write-Host
        if ($LASTEXITCODE -ne 0) {
            Write-Host "  Warning: onnx install failed (non-fatal)." -ForegroundColor Yellow
        }

        # tensorrt bindings: BFS-built cp314t wheel. Declares Requires-Dist:
        # tensorrt-cu13-libs==11.4.0.106, so add the NVIDIA index. Bare win_amd64
        # platform tag. Keep the SHA in sync with TENSORRT_CP314T_SHA256 in
        # bfs2_installer.py.
        $trtAbi = "cp314t"
        $trtSha = "619b82af6a824df7364425a85632a128cb5da1d5f508cf6bf77aaed18753bc8b"
        $trtRelease = "https://github.com/derekthirstrup/bfs2-wheels/releases/download/tensorrt-wheels-v11.4.0.106"
        if ([string]::IsNullOrWhiteSpace($trtSha)) {
            Write-Host "  NOTE: no prebuilt tensorrt wheel for $trtAbi/win_amd64. TensorRT acceleration unavailable on Python $actualPyMinor (falls back to plain PyTorch)." -ForegroundColor Yellow
        } else {
            $trtWheelName = "tensorrt-11.4.0.106-cp314-${trtAbi}-win_amd64.whl"
            $trtWheel = "$trtRelease/$trtWheelName"
            Write-Host "  Pre-installing tensorrt 11.4.0.106 ($trtAbi/win_amd64)..." -ForegroundColor Cyan
            $tmpWheel = Join-Path $env:TEMP $trtWheelName
            $trtDownloaded = $true
            try {
                Invoke-WebRequest -Uri $trtWheel -OutFile $tmpWheel -UseBasicParsing
            } catch {
                Write-Host "  Warning: tensorrt $trtAbi download failed (non-fatal): $_" -ForegroundColor Yellow
                $trtDownloaded = $false
            }
            if ($trtDownloaded) {
                $actualSha = (Get-FileHash -Path $tmpWheel -Algorithm SHA256).Hash.ToLower()
                if ($actualSha -ne $trtSha) {
                    Write-Host "  Warning: tensorrt $trtAbi SHA256 mismatch — skipping (non-fatal)." -ForegroundColor Yellow
                    Write-Host "    Expected: $trtSha" -ForegroundColor Yellow
                    Write-Host "    Actual:   $actualSha" -ForegroundColor Yellow
                } else {
                    & uv pip install $tmpWheel --extra-index-url "https://pypi.nvidia.com" 2>&1 | Write-Host
                    if ($LASTEXITCODE -ne 0) {
                        Write-Host "  Warning: tensorrt $trtAbi install failed (non-fatal)." -ForegroundColor Yellow
                    }
                }
                Remove-Item -Force $tmpWheel -ErrorAction SilentlyContinue
            }
        }
    } else {
        # py3.13 / 3.14 (upstream wheels exist): resolve the stack from PyPI + the
        # NVIDIA index (tensorrt-cu13-libs/-bindings). Nothing here depends on torch.
        Write-Host "  Installing TensorRT stack (onnx, tensorrt)..." -ForegroundColor Cyan
        & uv pip install "onnx>=1.17" "tensorrt==11.4.0.106" `
            --extra-index-url "https://pypi.nvidia.com" `
            --index-strategy unsafe-best-match 2>&1 | Write-Host
        if ($LASTEXITCODE -ne 0) {
            Write-Host "  Warning: TensorRT stack install failed — continuing without it. Segmentation and label-free will fall back to plain PyTorch (slower, still correct)." -ForegroundColor Yellow
        }
    }
}

# Meta's dinov3: the backbone code for Cellpose cpdino / cpdino-vitb models (the [cpdino]
# extra). Not on PyPI, so it installs from the pinned archive (no git needed), exactly as
# bfs2_installer.py's _install_cpdino_backbone does; keep the SHA equal to DINOV3_ARCHIVE_URL.
# Non-fatal: without it only cpdino models fail to load.
Write-Host "  Installing dinov3 (Cellpose cpdino backbone)..." -ForegroundColor Cyan
& uv pip install "https://github.com/facebookresearch/dinov3/archive/346f38fee679c56a6888f91c51670fae61d364e0.zip" 2>&1 | Write-Host
if ($LASTEXITCODE -ne 0) {
    Write-Host "  Warning: dinov3 install failed - Cellpose cpdino models will not load; cpsam and other models are unaffected." -ForegroundColor Yellow
}

$ErrorActionPreference = $oldErrorAction

Write-Host "  BFS2 installed successfully" -ForegroundColor Green

# -----------------------------------------------------------------------------
# Step 7a: Copy models bundle (if provided)
# -----------------------------------------------------------------------------
if (-not [string]::IsNullOrWhiteSpace($ModelsPath)) {
    Write-Host ""
    Write-Host "  Copying models bundle from $ModelsPath..." -ForegroundColor Cyan

    # An https:// or s3:// value is the URL of a models .zip: download it, then use it like a local zip.
    $modelsDownloadDir = $null
    if ($ModelsPath -match '^(?i)(https?|s3)://') {
        $modelsUrl = $ModelsPath.Trim()
        if ($modelsUrl -match '^(?i)s3://') {
            $s3Rest = $modelsUrl.Substring(5)
            $slash = $s3Rest.IndexOf('/')
            if ($slash -lt 1) {
                Write-Host "  ERROR: Invalid S3 URL for models: $modelsUrl (expected s3://bucket/path/models.zip or s3://bucket/path/models/)" -ForegroundColor Red
                exit 1
            }
            $s3Key = ($s3Rest.Substring($slash + 1) -split '/' | ForEach-Object { [uri]::EscapeDataString($_) }) -join '/'
            $modelsUrl = "https://$($s3Rest.Substring(0, $slash)).s3.amazonaws.com/$s3Key"
        }
        $modelsUrlPath = ([uri]$modelsUrl).AbsolutePath
        $modelsIsFolder = $modelsUrlPath.EndsWith("/")
        if (-not $modelsIsFolder -and $modelsUrlPath -notmatch '(?i)\.zip$') {
            Write-Host "  ERROR: Models URL must point to a .zip archive, or end in / for a folder: $ModelsPath" -ForegroundColor Red
            exit 1
        }
        $modelsDownloadDir = Join-Path ([System.IO.Path]::GetTempPath()) ("bfs2-models-dl-" + [System.IO.Path]::GetRandomFileName())
        New-Item -ItemType Directory -Force -Path $modelsDownloadDir | Out-Null
        $ProgressPreference = 'SilentlyContinue'
        if ($modelsIsFolder) {
            # A folder URL: fetch SHA256SUMS, then every file it lists, checking each hash.
            $modelsFolderDir = Join-Path $modelsDownloadDir "extract"
            $modelsRoot = Join-Path $modelsFolderDir "models"
            New-Item -ItemType Directory -Force -Path $modelsRoot | Out-Null
            Write-Host "  Downloading models manifest from ${modelsUrl}SHA256SUMS..." -ForegroundColor Cyan
            $sumsFile = Join-Path $modelsDownloadDir "SHA256SUMS"
            try {
                Invoke-WebRequest -Uri "${modelsUrl}SHA256SUMS" -OutFile $sumsFile -UseBasicParsing
            } catch {
                Write-Host "  ERROR: Could not read ${modelsUrl}SHA256SUMS: $($_.Exception.Message)" -ForegroundColor Red
                Write-Host "         The models folder URL must end in / and hold a SHA256SUMS file (an s3:// bucket must be public)." -ForegroundColor Red
                Remove-Item -Recurse -Force $modelsDownloadDir -ErrorAction SilentlyContinue
                exit 1
            }
            $sumLines = @(Get-Content -LiteralPath $sumsFile | Where-Object { $_.Trim() -ne "" })
            if ($sumLines.Count -eq 0) {
                Write-Host "  ERROR: SHA256SUMS lists no files: ${modelsUrl}SHA256SUMS" -ForegroundColor Red
                Remove-Item -Recurse -Force $modelsDownloadDir -ErrorAction SilentlyContinue
                exit 1
            }
            $sumIndex = 0
            foreach ($sumLine in $sumLines) {
                $sumIndex++
                if ($sumLine.Trim() -notmatch '^([0-9a-fA-F]{64}) [ *](.+)$') {
                    Write-Host "  ERROR: Unreadable line in SHA256SUMS: $($sumLine.Substring(0, [Math]::Min(80, $sumLine.Length)))" -ForegroundColor Red
                    Remove-Item -Recurse -Force $modelsDownloadDir -ErrorAction SilentlyContinue
                    exit 1
                }
                $want = $Matches[1].ToLower()
                $rel = $Matches[2].Trim()
                if ($rel -match '^/' -or $rel.Contains('\') -or $rel -match '(^|/)\.\.(/|$)' -or $rel -match '//' -or $rel -match '^[A-Za-z]:') {
                    Write-Host "  ERROR: Unsafe path in SHA256SUMS: $rel" -ForegroundColor Red
                    Remove-Item -Recurse -Force $modelsDownloadDir -ErrorAction SilentlyContinue
                    exit 1
                }
                Write-Host "  [$sumIndex/$($sumLines.Count)] $rel" -ForegroundColor Cyan
                $target = Join-Path $modelsRoot ($rel -replace '/', '\')
                New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
                $relEnc = (($rel -split '/') | ForEach-Object { [uri]::EscapeDataString($_) }) -join '/'
                try {
                    Invoke-WebRequest -Uri "$modelsUrl$relEnc" -OutFile $target -UseBasicParsing
                } catch {
                    Write-Host "  ERROR: Could not download $modelsUrl${relEnc}: $($_.Exception.Message)" -ForegroundColor Red
                    Remove-Item -Recurse -Force $modelsDownloadDir -ErrorAction SilentlyContinue
                    exit 1
                }
                $got = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLower()
                if ($got -ne $want) {
                    Write-Host "  ERROR: Checksum mismatch for $rel. The upload may be incomplete or SHA256SUMS out of date." -ForegroundColor Red
                    Remove-Item -Recurse -Force $modelsDownloadDir -ErrorAction SilentlyContinue
                    exit 1
                }
            }
            $ModelsPath = $modelsFolderDir
        } else {
            $modelsZip = Join-Path $modelsDownloadDir "models.zip"
            Write-Host "  Downloading models from $modelsUrl..." -ForegroundColor Cyan
            try {
                Invoke-WebRequest -Uri $modelsUrl -OutFile $modelsZip -UseBasicParsing
            } catch {
                Write-Host "  ERROR: Could not download the models archive: $($_.Exception.Message)" -ForegroundColor Red
                Write-Host "         Check the URL (an s3:// bucket must be public), or download it yourself and pass the .zip." -ForegroundColor Red
                Remove-Item -Recurse -Force $modelsDownloadDir -ErrorAction SilentlyContinue
                exit 1
            }
            $ModelsPath = $modelsZip
        }
    }

    if (-not (Test-Path $ModelsPath)) {
        Write-Host "  ERROR: Models path does not exist: $ModelsPath" -ForegroundColor Red
        exit 1
    }

    $modelsStage = Join-Path ([System.IO.Path]::GetTempPath()) ("bfs2-models-" + [System.IO.Path]::GetRandomFileName())
    New-Item -ItemType Directory -Force -Path $modelsStage | Out-Null

    try {
        if (Test-Path -PathType Leaf $ModelsPath) {
            if ($ModelsPath -match '\.zip$') {
                Expand-Archive -Path $ModelsPath -DestinationPath $modelsStage -Force
                $scanRoot = $modelsStage
            } else {
                Write-Host "  ERROR: Unsupported archive format (only .zip is supported). Unpack manually and pass the folder." -ForegroundColor Red
                exit 1
            }
        } else {
            $scanRoot = $ModelsPath
        }

        # Locate models root: top-level first, then recursive fallback.
        $modelsSrc = $null
        foreach ($name in @("models", "Models")) {
            $candidate = Join-Path $scanRoot $name
            if (Test-Path -PathType Container $candidate) {
                $modelsSrc = $candidate
                break
            }
        }
        if (-not $modelsSrc) {
            $found = Get-ChildItem -Path $scanRoot -Directory -Recurse -ErrorAction SilentlyContinue |
                Where-Object { $_.Name -ieq "models" } |
                Select-Object -First 1
            if ($found) { $modelsSrc = $found.FullName }
        }
        if (-not $modelsSrc) {
            $modelsSrc = $scanRoot
        }

        $modelsDst = Join-Path $RepoRoot "models"
        New-Item -ItemType Directory -Force -Path $modelsDst | Out-Null
        Copy-Item -Path (Join-Path $modelsSrc "*") -Destination $modelsDst -Recurse -Force
        Write-Host "  Models copied to $modelsDst" -ForegroundColor Green

        foreach ($role in @("nuclei", "cell")) {
            $roleDir = Join-Path $modelsDst "segmentation_models\$role"
            if (Test-Path -PathType Container $roleDir) {
                $count = (Get-ChildItem -Path $roleDir -Force | Where-Object { $_.Name -notlike ".*" }).Count
                Write-Host "    Found $count $role cellpose model(s)" -ForegroundColor Cyan
            }
        }
    }
    finally {
        if (Test-Path $modelsStage) {
            Remove-Item -Recurse -Force $modelsStage -ErrorAction SilentlyContinue
        }
        if ($modelsDownloadDir -and (Test-Path $modelsDownloadDir)) {
            Remove-Item -Recurse -Force $modelsDownloadDir -ErrorAction SilentlyContinue
        }
    }
}

# -----------------------------------------------------------------------------
# Step 7b: Create CP3 environment for denoising (if requested)
# -----------------------------------------------------------------------------
if ($InstallCp3) {
    Write-Host ""
    Write-Host "  Creating CP3 denoising environment..." -ForegroundColor Cyan

    # Remove existing CP3 venv if present
    if (Test-Path ".venv-cp3") {
        Write-Host "  Removing existing .venv-cp3..." -ForegroundColor Yellow
        Remove-Item -Recurse -Force ".venv-cp3"
    }

    # CP3 always runs on Python 3.12 (CP3_PYTHON in bfs2_installer.py), whatever the main
    # env uses. Cellpose 3 caps numpy<2.1 and numpy 2.0.x ships wheels only through cp312,
    # so on 3.13, 3.14 or 3.14t the cap forces a from-source numpy build that fails on
    # Windows. --only-binary below turns any future drift into a fast resolve error.
    $cp3Requested = "3.12"
    Write-Host "  Creating .venv-cp3 with Python $cp3Requested (main env: $script:UsedPython)..." -ForegroundColor Cyan
    $cp3Params = @{
        VenvPath = ".venv-cp3"
        RequestedPython = $cp3Requested
        SystemPython = $false
    }
    $cp3Python = New-VenvWithFallback @cp3Params
    $cp3Created = ($null -ne $cp3Python)

    if (-not $cp3Created) {
        Write-Host "  WARNING: Could not create CP3 environment. Denoising will not be available." -ForegroundColor Yellow
        $InstallCp3 = $false
    } else {
        # Install Cellpose 3.x and dependencies in CP3 environment
        Write-Host "  Installing Cellpose 3 in .venv-cp3..." -ForegroundColor Cyan

        $oldErrorAction = $ErrorActionPreference
        $ErrorActionPreference = "Continue"

        # Install packages - cellpose<4.0 gets Cellpose 3.x
        & uv pip install --python .venv-cp3 --only-binary numpy,scipy,scikit-image,numba "cellpose>=3.0,<4.0" bioio tifffile numpy psutil requests 2>&1 | Write-Host
        $cp3InstallRC = $LASTEXITCODE

        # Install PyTorch for GPU support if requested, from the driver-matched CUDA index.
        if ($InstallGpu) {
            Write-Host "  Installing PyTorch with CUDA for CP3..." -ForegroundColor Cyan
            $TorchIndex = Get-TorchCudaIndex
            $TorchPkg = "torch==2.15.0"
            $TorchvisionPkg = "torchvision==0.29.2"
            # --reinstall-package: the Cellpose 3 install above already pulled torch from PyPI
            # (a CPU build on Windows), which satisfies torch==2.15.0, so without it uv keeps the
            # CPU wheel and denoising silently runs on the CPU. bfs2_installer.py does the same.
            & uv pip install --python .venv-cp3 $TorchPkg $TorchvisionPkg --index-url $TorchIndex --reinstall-package torch --reinstall-package torchvision 2>&1 | Write-Host
        } else {
            Write-Host "  Installing PyTorch CPU-only for CP3..." -ForegroundColor Cyan
            & uv pip install --python .venv-cp3 torch==2.15.0 torchvision==0.29.2 2>&1 | Write-Host
        }

        $cp3TorchRC = $LASTEXITCODE

        # TensorRT for denoise_use_tensorrt: the denoise engine is built INSIDE this env
        # (denoise_cp3_runner.py -> compile_model_trt), so tensorrt and onnx must be importable
        # here. torch-tensorrt is not needed. Non-fatal, as in bfs2_installer.py: without it the
        # runner logs "TensorRT unavailable" and denoises on plain PyTorch.
        if ($InstallGpu -and $cp3InstallRC -eq 0 -and $cp3TorchRC -eq 0) {
            Write-Host "  Installing TensorRT stack (onnx, tensorrt) in CP3 environment..." -ForegroundColor Cyan
            & uv pip install --python .venv-cp3 "onnx>=1.17" "tensorrt==11.4.0.106" --extra-index-url "https://pypi.nvidia.com" --index-strategy unsafe-best-match 2>&1 | Write-Host
            if ($LASTEXITCODE -ne 0) {
                Write-Host "  Warning: TensorRT install in .venv-cp3 failed - denoising will run on plain PyTorch (slower, still correct)." -ForegroundColor Yellow
            }
        }
        $ErrorActionPreference = $oldErrorAction

        if ($cp3InstallRC -ne 0 -or $cp3TorchRC -ne 0) {
            Write-Host "  ERROR: installing Cellpose 3 or PyTorch into .venv-cp3 failed (see the uv output above). Denoising will not be available; re-run with -NoCp3 to skip it." -ForegroundColor Red
            $InstallCp3 = $false
        } else {

        # Get absolute path to CP3 environment
        $Cp3AbsPath = (Resolve-Path ".venv-cp3").Path
        $Cp3PythonPath = Join-Path $Cp3AbsPath "Scripts\python.exe"

        Write-Host "  CP3 environment created at: $Cp3AbsPath" -ForegroundColor Green

        # Update config file with absolute CP3 path
        $configFile = "bfs2/config/processing_parameters.csv"
        if (Test-Path $configFile) {
            Write-Host "  Updating config with CP3 path..." -ForegroundColor Cyan
            $content = Get-Content $configFile -Raw

            # Update cp3_env_path with absolute path
            $content = $content -replace 'cp3_env_path,[^,]*,', "cp3_env_path,$Cp3AbsPath,"

            # Update cp3_python with absolute python path (for direct mode fallback)
            $content = $content -replace 'cp3_python,[^,]*,', "cp3_python,$Cp3PythonPath,"

            Set-Content $configFile $content -NoNewline
            Write-Host "  Config updated with CP3 paths" -ForegroundColor Green
        }
        }
    }
}

# -----------------------------------------------------------------------------
# Step 8: Verify installation
# -----------------------------------------------------------------------------
Write-Host "[8/8] Verifying installation..." -ForegroundColor Yellow

# Verify GPU support (if requested)
if ($InstallGpu) {
    Write-Host "  Checking GPU support..." -ForegroundColor Cyan

    $gpuCheck = @"
try:
    import cupy as cp
    print(f'  CuPy version: {cp.__version__}')
    print(f'  CUDA available: {cp.cuda.is_available()}')
    if cp.cuda.is_available():
        print('  GPU device: ' + cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
        print('  GPU support verified!')
    else:
        print('  Warning: CUDA not available. GPU features disabled.')
except ImportError as e:
    print(f'  Warning: CuPy not installed: {e}')
    print('  GPU features will be disabled.')
except Exception as e:
    print(f'  Warning: GPU check failed: {e}')
"@

    & python -c $gpuCheck
}

# Run verification tests
$verifyScript = @"
import sys
print(f'  Python: {sys.version}')

# Check for free-threading
if hasattr(sys, '_is_gil_enabled'):
    gil_status = 'disabled' if not sys._is_gil_enabled() else 'enabled'
    import sysconfig
    build = 'free-threading build' if sysconfig.get_config_var('Py_GIL_DISABLED') else 'standard build'
    print(f'  GIL: {gil_status} ({build})')

# Test core imports
try:
    import bfs2
    print(f'  BFS2 version: 2.0.0')
except ImportError as e:
    print(f'  ERROR: Could not import bfs2: {e}')
    sys.exit(1)

# Test key dependencies
deps = ['numpy', 'pandas', 'scipy', 'cellpose', 'tifffile']
for dep in deps:
    try:
        __import__(dep)
        print(f'  {dep}: OK')
    except ImportError:
        print(f'  {dep}: MISSING')

print()
print('Installation complete!')
"@

& python -c $verifyScript

# Clean up the temporary uv cache. NOT .uv-python: when uv downloaded the interpreter
# (e.g. 3.14t), that directory IS the base Python .venv and .venv-cp3 launch through,
# and deleting it leaves "uv trampoline failed to spawn Python child process".
foreach ($tmpDir in @(".uv-cache")) {
    $tmpPath = Join-Path $RepoRoot $tmpDir
    if (Test-Path $tmpPath) {
        Write-Host "  Cleaning up $tmpDir..." -ForegroundColor Gray
        Remove-Item -Recurse -Force $tmpPath -ErrorAction SilentlyContinue
    }
}

Write-Host ""
Write-Host "  =============================================" -ForegroundColor Green
Write-Host "    Installation Complete!" -ForegroundColor Green
Write-Host "  =============================================" -ForegroundColor Green
Write-Host ""
Write-Host "  Python version: $PythonVersion" -ForegroundColor White
Write-Host "  GPU support:    $(if ($InstallGpu) { 'Enabled' } else { 'Disabled' })" -ForegroundColor White
Write-Host "  Dev tools:      $(if ($Dev) { 'Installed' } else { 'Not installed' })" -ForegroundColor White
Write-Host "  CP3 denoising:  $(if ($InstallCp3) { 'Installed (.venv-cp3)' } else { 'Not installed' })" -ForegroundColor White
Write-Host ""
Write-Host "To activate the environment:" -ForegroundColor White
Write-Host "  .\.venv\Scripts\Activate.ps1" -ForegroundColor Cyan
Write-Host ""
Write-Host "To run BFS2 CLI:" -ForegroundColor White
Write-Host "  bfs --help" -ForegroundColor Cyan
Write-Host ""
Write-Host "To run BFS2 UI:" -ForegroundColor White
Write-Host "  bfs-ui" -ForegroundColor Cyan
if ($InstallCp3) {
    Write-Host ""
    Write-Host "CP3 denoising environment:" -ForegroundColor White
    Write-Host "  Location: .venv-cp3" -ForegroundColor Cyan
    Write-Host "  Configure in BFS2: Set cp3_env_type=uv and cp3_env_path=.venv-cp3" -ForegroundColor Cyan
}
Write-Host ""
Write-Host "To run tests:" -ForegroundColor White
Write-Host "  pytest tests/ -v" -ForegroundColor Cyan
Write-Host ""
