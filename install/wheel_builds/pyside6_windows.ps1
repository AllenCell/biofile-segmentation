# Build GENUINE cp314t shiboken6 + PySide6_Essentials wheels (win_amd64) from source.
#
# Qt for Python publishes only abi3 wheels (cp310-abi3 for 6.11). A free-threaded
# interpreter cannot load them: Python.h rejects Py_LIMITED_API together with
# Py_GIL_DISABLED, and the Windows abi3 build links python3.dll, which 3.14t does
# not ship, so a retagged wheel installs and then fails on import. This builds the
# OFFICIAL pyside-setup tag with --limited-api=no under CPython 3.14t (the same
# configuration conda-forge ships as its cp314t pyside6), then packages the
# shiboken6 and PySide6_Essentials wheels with create_wheels.py. The generated
# modules declare Py_MOD_GIL_USED, so CPython re-enables the GIL when PySide6 is
# imported. CI (build-freethreaded-wheels.yml: build-pyside6-windows) and a local
# build run this same script.
#
# Three things a plain upstream build gets wrong on Windows 3.14t:
#   1. CMake's FindPython links python314t.lib but does not define Py_GIL_DISABLED,
#      and python.org's Windows pyconfig.h does not define it either, so the code
#      compiles against the GIL object layout and crashes on import (seen with
#      duckdb and opencv). %CL% adds /DPy_GIL_DISABLED=1 to every compile.
#   2. setup.py names the import library python314.lib, and create_wheels.py
#      always tags the wheels cp310-abi3. pyside6_cp314t.patch fixes both and
#      ships the LGPL/GPL licence texts in each wheel's .dist-info.
#   3. Outside Qt's own CI, setup.py bundles no MSVC runtime, and the 3.14t
#      interpreter ships vcruntime140.dll but no msvcp140.dll. The CRT of the
#      compiler that built the wheels is copied into shiboken6/, as the official
#      wheels do with theirs (PySide6 adds that directory to the DLL search path).
#
# Prerequisites: Visual Studio 2022 or newer with the C++ workload (the script
# loads vcvars64 itself when cl.exe is not on PATH), git, uv, PowerShell 7.
# Needs ~30 GB free under -WorkDir. Keep -WorkDir short: the build tree is deep.
param(
  [string]$Ref = "v6.12.0",                                   # pyside-setup tag
  [string]$Commit = "f50facb83fc3dc5f3240c854668c7a6dd93871b2", # the commit that tag must resolve to
  [string]$Version = "6.12.0",                                # = PYSIDE6_CP314T_VERSION in bfs2_installer.py
  [string]$QtVersion = "6.12.0",
  [string]$Modules = "Core,Gui,Widgets,Svg,SvgWidgets,OpenGL,OpenGLWidgets,Test",
  [string]$Python = "",                                       # a 3.14t python.exe; default: uv's
  [string]$WorkDir = "",
  [string]$DistDir = "",
  [int]$Jobs = 0,
  [switch]$SkipSmoke
)
$ErrorActionPreference = "Stop"

# aqtinstall 3.3.0 (the latest on PyPI) predates the per-arch layout Qt uses from
# 6.11 on Windows (qt6_6112_msvc2022_64/Updates.xml) and fails with "Failed to
# locate XML data". Upstream master handles it; pin that commit.
$AqtSource = "git+https://github.com/miurahr/aqtinstall@076e1659807d0b362a3ed684d54c2e9c775eb9c7"
$Py7zrVersion = "1.1.3"
$LibclangFile = "libclang-release_22.1.8-based-windows-vs2022_64.7z"
$LibclangSha256 = "8e977c6aca11ec2309d9a075693dca87541fe10f0d276dd444a1db74b7d000f9"
$NapariVersion = "0.10.0"  # the version the py314 locks resolve
# napari requires pywin32 on Windows and PyPI has no cp314t pywin32, so the smoke
# venv takes the source-built one the installer pins (PYWIN32_CP314T_SHA256).
$Pywin32Wheel = "pywin32-312-cp314-cp314t-win_amd64.whl"
$Pywin32Sha256 = "7966f44e33d8a2c4c4d69d0333313ad6a268ed7561b62e06f2073e4a3f55cd60"

function Invoke-Native {
  # Fail on a non-zero exit code. A SIMPLE function on purpose: an advanced one
  # would bind "-b"/"-c" tokens as its own parameters. Quote every dash argument.
  $exe = $args[0]
  $rest = @($args | Select-Object -Skip 1)
  & $exe @rest
  if ($LASTEXITCODE -ne 0) { throw "$exe $($rest -join ' ') exited with $LASTEXITCODE" }
}

$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $WorkDir) { $WorkDir = if ($env:RUNNER_TEMP) { Join-Path $env:RUNNER_TEMP "p6" } else { Join-Path $repo "build\p6" } }
if (-not $DistDir) { $DistDir = Join-Path $repo "dist" }
if ($Jobs -le 0) { $Jobs = [Environment]::ProcessorCount }
New-Item -ItemType Directory -Force -Path $WorkDir, $DistDir | Out-Null
$WorkDir = (Resolve-Path $WorkDir).Path
$DistDir = (Resolve-Path $DistDir).Path

# --- MSVC environment ------------------------------------------------------
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
  $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
  $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
  if (-not $vs) { throw "No Visual Studio with the C++ x64 tools found (vswhere)." }
  $vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
  Write-Host "Loading $vcvars"
  foreach ($line in (& cmd.exe /c "`"$vcvars`" >nul && set")) {
    if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2]) }
  }
}
Write-Host "MSVC toolset $env:VCToolsVersion (redist $env:VCToolsRedistDir)"

# --- Python 3.14t build venv ---------------------------------------------
if (-not $Python) {
  Invoke-Native uv python install 3.14t
  $Python = (& uv python find 3.14t).Trim()
}
$ft = & $Python -c "import sysconfig; print(sysconfig.get_config_var('Py_GIL_DISABLED'))"
if ($ft.Trim() -ne "1") { throw "$Python is not a free-threaded interpreter" }
$pyLibs = (& $Python -c "import sys, os; print(os.path.join(sys.base_prefix, 'libs'))").Trim()
if (-not (Test-Path (Join-Path $pyLibs "python314t.lib"))) { throw "python314t.lib not found in $pyLibs" }

$venv = Join-Path $WorkDir "ft"
Remove-Item -Recurse -Force $venv -ErrorAction SilentlyContinue
Invoke-Native uv venv "--python" $Python $venv
$vpy = Join-Path $venv "Scripts\python.exe"
# pyside-setup's own requirements.txt pins, minus mypy (only its .pyi check uses it).
# --no-config everywhere: run from the BFS checkout, uv would otherwise apply its
# pyproject's [tool.uv] overrides (napari[pyside6], ...) to these installs.
Invoke-Native uv pip install "--no-config" "--python" $vpy "setuptools==78.1.0" "packaging==24.2" "build==1.2.2.post1" "wheel==0.46.3" "numpy==2.4.6" "cmake==3.31.10" "ninja==1.13.0"
$env:PATH = "$(Join-Path $venv 'Scripts');$env:PATH"

# --- Qt SDK (aqtinstall verifies each archive against Qt's published hashes) --
$qtRoot = Join-Path $WorkDir "Qt"
$qtpaths = Join-Path $qtRoot "$QtVersion\msvc2022_64\bin\qtpaths.exe"
if (-not (Test-Path $qtpaths)) {
  Invoke-Native uvx "--python" "3.12" "--from" $AqtSource aqt install-qt windows desktop $QtVersion win64_msvc2022_64 "--outputdir" $qtRoot
}
foreach ($dll in "Qt6Core.dll", "Qt6Svg.dll", "Qt6OpenGLWidgets.dll", "Qt6Test.dll") {
  if (-not (Test-Path (Join-Path $qtRoot "$QtVersion\msvc2022_64\bin\$dll"))) { throw "Qt SDK is missing $dll" }
}

# --- libclang (for the shiboken generator) ---------------------------------
$clangDir = Join-Path $WorkDir "libclang"
if (-not (Test-Path (Join-Path $clangDir "bin\libclang.dll"))) {
  $archive = Join-Path $WorkDir $LibclangFile
  if (-not (Test-Path $archive) -or (Get-FileHash -Algorithm SHA256 $archive).Hash.ToLower() -ne $LibclangSha256) {
    Invoke-Native curl.exe "-L" "--fail" "--retry" "3" "-o" $archive "https://download.qt.io/development_releases/prebuilt/libclang/$LibclangFile"
  }
  $got = (Get-FileHash -Algorithm SHA256 $archive).Hash.ToLower()
  if ($got -ne $LibclangSha256) { throw "$LibclangFile SHA256 is $got, expected $LibclangSha256" }
  Remove-Item -Recurse -Force $clangDir -ErrorAction SilentlyContinue
  Invoke-Native uvx "--python" "3.12" "--from" "py7zr==$Py7zrVersion" py7zr x $archive $WorkDir
}
$env:LLVM_INSTALL_DIR = $clangDir
$env:CLANG_INSTALL_DIR = $clangDir
$env:PATH = "$(Join-Path $clangDir 'bin');$env:PATH"

# --- Source: the official tag, refusing a moved one ------------------------
$src = Join-Path $WorkDir "src"
Remove-Item -Recurse -Force $src -ErrorAction SilentlyContinue
Invoke-Native git "-c" "core.autocrlf=false" clone "--depth" "1" "--branch" $Ref https://code.qt.io/pyside/pyside-setup $src
$head = (& git -C $src rev-parse HEAD).Trim()
if ($head -ne $Commit) { throw "pyside-setup $Ref is $head, expected $Commit. Refusing a moved tag." }
Invoke-Native git "-C" $src apply "--verbose" (Join-Path $PSScriptRoot "pyside6_cp314t.patch")

# --- Build ------------------------------------------------------------------
$env:CL = "/DPy_GIL_DISABLED=1"
$env:LINK = "/LIBPATH:$pyLibs"
Push-Location $src
try {
  Invoke-Native $vpy setup.py build "--qtpaths=$qtpaths" "--limited-api=no" "--standalone" "--parallel=$Jobs" "--ignore-git" "--skip-docs" "--skip-mypy-test" "--module-subset=$Modules"
  $buildDir = @(Get-ChildItem (Join-Path $src "build") -Directory | Where-Object { Test-Path (Join-Path $_.FullName "package_for_wheels") })
  if ($buildDir.Count -ne 1) { throw "expected one build\*\package_for_wheels, found $($buildDir.Count)" }
  $pkg = Join-Path $buildDir[0].FullName "package_for_wheels"

  # The MSVC runtime of the compiler that built the wheels, next to libshiboken.
  $crt = @(Get-ChildItem (Join-Path $env:VCToolsRedistDir "x64") -Directory -Filter "Microsoft.VC*.CRT")
  if ($crt.Count -ne 1) { throw "expected one Microsoft.VC*.CRT under $env:VCToolsRedistDir\x64, found $($crt.Count)" }
  Copy-Item (Join-Path $crt[0].FullName "*.dll") (Join-Path $pkg "shiboken6") -Force
  Write-Host "Bundled $($crt[0].Name): $((Get-ChildItem (Join-Path $crt[0].FullName '*.dll')).Name -join ', ')"

  Remove-Item -Recurse -Force (Join-Path $src "dist") -ErrorAction SilentlyContinue
  Invoke-Native $vpy create_wheels.py "--build-dir" $buildDir[0].FullName "--no-examples"
  $keep = @(Get-ChildItem (Join-Path $src "dist") -Filter *.whl | Where-Object { $_.Name -match '^(shiboken6|pyside6_essentials)-' })
  foreach ($w in $keep) { Copy-Item $w.FullName $DistDir -Force }
} finally {
  Pop-Location
  Remove-Item Env:CL, Env:LINK -ErrorAction SilentlyContinue
}

# --- Gates: wheel tags/suffixes/licence, then every binary's import table ---
Invoke-Native $vpy (Join-Path $PSScriptRoot "pyside6_wheel_gate.py") $DistDir $Version win_amd64
$unz = Join-Path $WorkDir "unzipped"
Remove-Item -Recurse -Force $unz -ErrorAction SilentlyContinue
$bad = 0
$checked = 0
foreach ($w in Get-ChildItem $DistDir -Filter *.whl | Where-Object { $_.Name -match '^(shiboken6|pyside6_essentials)-' }) {
  $dest = Join-Path $unz $w.BaseName
  # Expand-Archive refuses any extension but .zip.
  Invoke-Native $vpy "-c" "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" $w.FullName $dest
  foreach ($f in Get-ChildItem $dest -Recurse -File -Include *.pyd, *.dll, *.exe) {
    $checked++
    $deps = @(& dumpbin /nologo /dependents $f.FullName | ForEach-Object { $_.Trim().ToLower() } | Where-Object { $_ -match '^[\w.-]+\.dll$' })
    $rel = $f.FullName.Substring($dest.Length + 1)
    if ($deps -contains "python314.dll" -or $deps -contains "python3.dll") {
      Write-Host "::error::$rel imports a GIL CPython DLL: $($deps -join ' ')"
      $bad++
    } elseif ($f.Extension -eq ".pyd" -and -not ($deps -contains "python314t.dll")) {
      Write-Host "::error::$rel does not import python314t.dll: $($deps -join ' ')"
      $bad++
    } elseif ($deps -match '^python') {
      Write-Host "  ok  $rel -> $(($deps -match '^python') -join ' ')"
    }
  }
}
Write-Host "checked $checked binaries"
if ($checked -eq 0 -or $bad -ne 0) { throw "$bad binaries failed the import-table check" }

# --- Smoke test in a fresh 3.14t venv: the wheels plus napari, no Qt extra ----
# On a desktop it builds a napari Viewer with the native platform plugin. Qt's
# offscreen plugin cannot create an OpenGL context on Windows (napari's canvas
# then fails with the official PyPI PySide6 6.11.2 on GIL 3.14 too: GLError 1282
# from glGetIntegerv(GL_MAX_TEXTURE_SIZE)), and an Actions runner has no OpenGL
# driver either, so under Actions the smoke stops before the Viewer and runs
# offscreen. The Viewer check is then a local step (install/wheel_builds/README.md).
if (-not $SkipSmoke) {
  $smoke = Join-Path $WorkDir "smoke"
  Remove-Item -Recurse -Force $smoke -ErrorAction SilentlyContinue
  Invoke-Native uv venv "--python" $Python $smoke
  $spy = Join-Path $smoke "Scripts\python.exe"
  $pw = Join-Path $WorkDir $Pywin32Wheel
  Invoke-Native curl.exe "-L" "--fail" "--retry" "3" "-o" $pw "https://github.com/derekthirstrup/bfs2-wheels/releases/download/freethreaded-wheels-v1/$Pywin32Wheel"
  $got = (Get-FileHash -Algorithm SHA256 $pw).Hash.ToLower()
  if ($got -ne $Pywin32Sha256) { throw "$Pywin32Wheel SHA256 is $got, expected $Pywin32Sha256" }
  $wheels = @(Get-ChildItem $DistDir -Filter *.whl | Where-Object { $_.Name -match '^(shiboken6|pyside6_essentials)-' } | ForEach-Object { $_.FullName })
  Invoke-Native uv pip install "--no-config" "--python" $spy $pw @wheels "napari==$NapariVersion"
  if ($env:GITHUB_ACTIONS -eq "true") {
    $env:QT_QPA_PLATFORM = "offscreen"
    try {
      Invoke-Native $spy "-X" "faulthandler" (Join-Path $PSScriptRoot "pyside6_smoke.py") $Version "--skip-viewer"
    } finally {
      Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
    }
  } else {
    Invoke-Native $spy "-X" "faulthandler" (Join-Path $PSScriptRoot "pyside6_smoke.py") $Version
  }
}

Get-ChildItem $DistDir -Filter *.whl | Where-Object { $_.Name -match '^(shiboken6|pyside6_essentials)-' } | Get-FileHash -Algorithm SHA256 | ForEach-Object { "$($_.Hash.ToLower())  $(Split-Path -Leaf $_.Path)" }
