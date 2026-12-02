# Build a GENUINE cp314t triton-windows wheel from source.
#
# triton-windows ships cp313/cp314 (GIL) win_amd64 wheels but no cp314t, and
# retagging the cp314 wheel does NOT work: a GIL-built libtriton.pyd links
# python314.dll, absent from a free-threaded interpreter ("DLL load failed",
# CI run 28183498244). This builds from the OFFICIAL triton-lang/triton-windows
# repo with cibuildwheel (CIBW_BUILD=cp314t-win_amd64 -- cibuildwheel handles
# Py_GIL_DISABLED + python314t.lib, and triton's setup.py downloads prebuilt
# LLVM, minimal CUDA and TinyCC), then imports it in the freshly built 3.14t
# interpreter as the gate. Linux cp314t triton ships with torch -- Windows only.
# CI (build-freethreaded-wheels.yml: build-triton-windows) and a local build run
# this same script.
#
# Prerequisites: run from a "Developer PowerShell for VS 2022" (or after
# ilammy/msvc-dev-cmd in CI) so cl.exe is MSVC v143 -- BUILD.md warns a newer
# MSVC yields a libtriton needing the latest vcredist ("DLL load failed
# importing libtriton"). Plus git and uv; PowerShell 7.
param(
  [string]$Ref = "v3.9.0-windows.post30",  # triton-lang/triton-windows tag
  [string]$Version = "3.9.0.post30",       # = TRITON_WINDOWS_VERSION in bfs2_installer.py
  [string]$WorkDir = "",
  [string]$DistDir = ""
)
$ErrorActionPreference = "Stop"

function Invoke-Native {
  # Fail on a non-zero exit code. A SIMPLE function on purpose: an advanced one
  # would bind "-b"/"-c" tokens as its own parameters. Quote every dash argument.
  $exe = $args[0]
  $rest = @($args | Select-Object -Skip 1)
  & $exe @rest
  if ($LASTEXITCODE -ne 0) { throw "$exe $($rest -join ' ') exited with $LASTEXITCODE" }
}

$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $WorkDir) { $WorkDir = if ($env:RUNNER_TEMP) { Join-Path $env:RUNNER_TEMP "triton-build" } else { Join-Path $repo "build\wheel_builds\triton" } }
if (-not $DistDir) { $DistDir = Join-Path $repo "dist" }
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
  throw "cl.exe not on PATH: run this from a Developer PowerShell for VS 2022 (MSVC v143)."
}
New-Item -ItemType Directory -Force -Path $WorkDir, $DistDir | Out-Null

# setup.py computes the version as "<base>" + git_suffix + env_suffix, where
# git_suffix is "" ONLY on a branch whose name starts with "release" (else
# "+git<sha>"). So check the tag out onto a release-named local branch and pass
# the part of $Version after the base (".post29") as the env suffix.
$suffix = $Version -replace '^\d+\.\d+\.\d+', ''
$src = Join-Path $WorkDir "triton-windows"
Remove-Item -Recurse -Force $src -ErrorAction SilentlyContinue
# core.autocrlf=false for this clone only (never touch the user's global config).
Invoke-Native git "-c" "core.autocrlf=false" clone "--filter=blob:none" https://github.com/triton-lang/triton-windows.git $src
Push-Location $src
try {
  Invoke-Native git config core.autocrlf false
  Invoke-Native git checkout "-b" release/build-cp314t $Ref
  Invoke-Native git rev-parse HEAD
  $env:TRITON_WHEEL_VERSION_SUFFIX = $suffix
  # Match the published-wheel build: skip Proton (profiler), binaries and C++
  # unit tests. Proton is unused by torch.compile/Inductor, absent from the
  # published wheels, and fails under MSVC /WX ("undefined type proton::TreeData::Tree").
  $env:TRITON_BUILD_PROTON = "0"
  $env:TRITON_BUILD_BINARY = "0"
  $env:TRITON_BUILD_UT = "0"
  # cibuildwheel >= 3 builds free-threaded wheels when the identifier selects them.
  $env:CIBW_BUILD = "cp314t-win_amd64"
  $env:CIBW_BUILD_VERBOSITY = "1"
  # Gate: import triton in the just-built 3.14t interpreter -- exactly what the
  # retagged wheel could not do.
  $env:CIBW_TEST_COMMAND = "python -c `"import triton; print('triton', triton.__version__, '- import ok (free-threaded)')`""
  $pkg = if (Test-Path setup.py) { "." } else { "python" }
  Invoke-Native uvx "--python" "3.12" cibuildwheel $pkg "--output-dir" wheelhouse
  $want = "triton_windows-$Version-cp314-cp314t-win_amd64.whl"
  $built = @(Get-ChildItem wheelhouse -Filter *.whl)
  # Must be EXACTLY this name: not a "+git<sha>" local version (the release
  # branch or the env suffix did not take) and not the GIL cp314 tag.
  if ($built.Count -ne 1 -or $built[0].Name -ne $want) {
    throw "unexpected wheel(s): $($built.Name -join ', ') (want $want)"
  }
  Copy-Item $built[0].FullName $DistDir -Force
} finally {
  Pop-Location
  Remove-Item Env:TRITON_WHEEL_VERSION_SUFFIX, Env:TRITON_BUILD_PROTON, Env:TRITON_BUILD_BINARY, Env:TRITON_BUILD_UT, Env:CIBW_BUILD, Env:CIBW_BUILD_VERBOSITY, Env:CIBW_TEST_COMMAND -ErrorAction SilentlyContinue
}

Get-FileHash -Algorithm SHA256 (Join-Path $DistDir $want) | ForEach-Object { "$($_.Hash.ToLower())  $(Split-Path -Leaf $_.Path)" }
