# Build the cp314t (free-threaded) `tensorrt` bindings-only wheel for Windows.
#
# Windows counterpart of tensorrt_linux.sh: compiles NVIDIA's pybind11 sources
# (NVIDIA/TensorRT tag v11.4, python/, old CMake flow) against the public
# TensorRT GA zip and packages a bindings-only wheel that pulls
# tensorrt-cu13-libs from pypi.nvidia.com. CI (build-tensorrt-wheels.yml) and a
# local build run this same script. No GPU is needed.
#
# Prerequisites (a GitHub-hosted windows-2022 runner has them after the
# workflow's hosted-only setup steps):
#   - Visual Studio 2022 (Build Tools) with the C++ workload (MSVC v143)
#   - CUDA 13.2 toolkit, CUDA_PATH set (the installer sets it)
#   - git, uv; PowerShell 7 (pwsh)
#   - a free-threaded CPython 3.14 that ships libs\python314t.lib. By default
#     uv provides one; pass -Python to use e.g. the python.org 3.14t install
#     (`py -3.14t -c "import sys; print(sys.executable)"`).
param(
  [string]$TrtVersion = "11.4.0.106",  # = TENSORRT_CP314_VERSION in bfs2_installer.py
  [string]$TrtCuda = "13.4",           # CUDA token in the GA package name
  [string]$TrtSrcRef = "v11.4",        # NVIDIA/TensorRT tag with the python/ sources
  [string]$Pybind11Ref = "v3.0.4",     # 3.0.x is the first with 3.14t support
  [string]$Python = "",                # free-threaded 3.14 interpreter; default: uv's
  [string]$WorkDir = "",
  [string]$DistDir = "",
  [switch]$SkipSmokeTest
)
$ErrorActionPreference = "Stop"

function Invoke-Native {
  # Run a native command and fail on a non-zero exit code ($ErrorActionPreference
  # does not apply to native commands). Deliberately a SIMPLE function: an
  # advanced one would try to bind "-c" / "-D..." tokens as its own parameters.
  # Callers quote every dash argument, and "--" in particular, which PowerShell
  # otherwise consumes as its end-of-parameters marker.
  $exe = $args[0]
  $rest = @($args | Select-Object -Skip 1)
  & $exe @rest
  if ($LASTEXITCODE -ne 0) { throw "$exe $($rest -join ' ') exited with $LASTEXITCODE" }
}

$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $WorkDir) { $WorkDir = if ($env:RUNNER_TEMP) { Join-Path $env:RUNNER_TEMP "trt-build" } else { Join-Path $repo "build\wheel_builds\tensorrt" } }
if (-not $DistDir) { $DistDir = Join-Path $repo "dist" }
New-Item -ItemType Directory -Force -Path $WorkDir, $DistDir | Out-Null
if (-not $env:CUDA_PATH) { throw "CUDA_PATH is not set: install the CUDA 13.2 toolkit (it sets CUDA_PATH)." }

$trtSeries = $TrtVersion.Substring(0, $TrtVersion.LastIndexOf('.'))  # 11.1.0.106 -> 11.1.0
$trtZip = "TensorRT-Enterprise-$TrtVersion-Windows-amd64-cuda-$TrtCuda-Release-external.zip"
$trtUrl = "https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/$trtSeries/zip/$trtZip"
$trt = Join-Path $WorkDir "TensorRT-$TrtVersion"
$tag = "cp314-cp314t-win_amd64"

# --- interpreter + build venv ------------------------------------------------
if (-not $Python) {
  Invoke-Native uv python install cpython-3.14t
  $Python = (uv python find cpython-3.14t).Trim()
  if ($LASTEXITCODE -ne 0) { throw "uv python find cpython-3.14t failed" }
}
Invoke-Native $Python "-c" "import sys, sysconfig; assert sysconfig.get_config_var('Py_GIL_DISABLED'), 'not a free-threaded interpreter'; print(sys.version)"
$venv = Join-Path $WorkDir "bvenv"
Invoke-Native uv venv "--clear" "--python" $Python $venv
$vpy = Join-Path $venv "Scripts\python.exe"
# TRT 11.1's python/CMakeLists.txt requires CMake >= 3.31.
Invoke-Native uv pip install "--python" $vpy "cmake>=3.31,<4" wheel
$cmake = Join-Path $venv "Scripts\cmake.exe"
Invoke-Native $cmake "--version"

# --- sources ------------------------------------------------------------------
$src = Join-Path $WorkDir "trt-src"
$ext = Join-Path $WorkDir "ext"
Remove-Item -Recurse -Force $src, $ext -ErrorAction SilentlyContinue
Invoke-Native git clone "--depth" 1 "--branch" $TrtSrcRef https://github.com/NVIDIA/TensorRT $src
# TensorRT v11.4 removed the standalone python/ CMake flow configured below
# (TRT_BUILD_ENABLE_NEW_PYTHON_FLOW=OFF); its bindings build only from the top-level
# CMakeLists with -DBUILD_PYTHON=ON. Stop here instead of failing deep inside CMake.
if (-not (Select-String -Quiet -Path (Join-Path $src "python\CMakeLists.txt") -Pattern "TRT_BUILD_ENABLE_NEW_PYTHON_FLOW")) {
  throw "$TrtSrcRef has no standalone python/ CMake flow; port this script to the top-level BUILD_PYTHON=ON build (see install/wheel_builds/README.md)."
}
Invoke-Native git clone "--depth" 1 "--branch" $Pybind11Ref https://github.com/pybind/pybind11 (Join-Path $ext "pybind11")

# --- TensorRT GA zip (headers + import libs) ---------------------------------
if (-not (Test-Path (Join-Path $trt "include\NvInfer.h"))) {
  $zip = Join-Path $WorkDir $trtZip
  Invoke-WebRequest -Uri $trtUrl -OutFile $zip -MaximumRetryCount 5 -RetryIntervalSec 15
  if ((Get-Item $zip).Length -lt 500000000) { throw "TRT zip too small: $zip" }
  Expand-Archive -Path $zip -DestinationPath $WorkDir -Force
  Remove-Item -Force $zip
}
if (-not (Test-Path (Join-Path $trt "lib\nvinfer_11.lib"))) { throw "unexpected GA layout: $trt\lib\nvinfer_11.lib missing" }

# --- stage Python headers/libs into the EXT_PATH layout ----------------------
$base = (& $Python -c "import sys; print(sys.base_prefix)").Trim()
$dest = Join-Path $ext "python3.14"
New-Item -ItemType Directory -Force -Path "$dest\include\win\python3.14", "$dest\lib" | Out-Null
Copy-Item "$base\include\*" "$dest\include\" -Recurse -Force
Copy-Item "$base\include\pyconfig.h" "$dest\include\win\python3.14\" -Force
$lib = Join-Path $base "libs\python314t.lib"
if (-not (Test-Path $lib)) { throw "$lib not found: this interpreter ships no free-threaded import lib; pass -Python <python.org 3.14t>" }
# The old flow links python3<minor>.lib, so copy the free-threaded import lib
# under that name. ALSO keep it under its real name: with Py_GIL_DISABLED
# (below), pyconfig.h's `#pragma comment(lib, "python314t.lib")` auto-links by
# that name, and both links must resolve to the same free-threaded import lib.
Copy-Item $lib "$dest\lib\python314.lib" -Force
Copy-Item $lib "$dest\lib\python314t.lib" -Force

# --- configure + build (MSVC, old python flow) -------------------------------
# CRITICAL: on Windows, pyconfig.h only selects the free-threaded ABI when the
# build defines Py_GIL_DISABLED (unlike Linux, where the free-threaded
# interpreter's pyconfig.h defines it itself). Without it the pyd is a GIL-ABI
# binary that links python314.dll -- absent from a 3.14t install, so
# `import tensorrt` fails with "DLL load failed". That exact defect shipped in
# the original tensorrt-wheels-v10.16.1.11 win_amd64 asset.
# It goes in CXXFLAGS rather than -DCMAKE_CXX_FLAGS: CMake prepends CXXFLAGS to
# its MSVC defaults on the first configure, whereas -DCMAKE_CXX_FLAGS replaces
# them and drops /EHsc, which pybind11's exception translation relies on.
$env:CXXFLAGS = "/DPy_GIL_DISABLED=1"
$fwd = { param($p) $p -replace '\\', '/' }
$build = Join-Path $src "python\build"
New-Item -ItemType Directory -Force -Path $build | Out-Null
Push-Location $build
try {
  Invoke-Native $cmake ".." "-G" "Visual Studio 17 2022" "-A" "x64" `
    "-DTRT_BUILD_ENABLE_NEW_PYTHON_FLOW=OFF" `
    "-DTENSORRT_MODULE=tensorrt" `
    "-DPYTHON_MAJOR_VERSION=3" "-DPYTHON_MINOR_VERSION=14" `
    "-DTARGET=x86_64" "-DEXT_PATH=$(& $fwd $ext)" `
    "-DTENSORRT_ROOT=$(& $fwd $trt)" "-DTENSORRT_LIBPATH=$(& $fwd $trt)/lib" "-DTENSORRT_BUILD=$(& $fwd $trt)/lib" `
    "-DTENSORRT_MAJOR_VERSION=$($TrtVersion.Split('.')[0])" `
    "-DTRT_NVINFER_NAME=nvinfer" "-DTRT_ONNXPARSER_NAME=nvonnxparser" `
    "-DCUDAToolkit_ROOT=$(& $fwd $env:CUDA_PATH)" "-DONNX_INC_DIR=$(& $fwd $trt)/include" `
    "-DCMAKE_BUILD_TYPE=Release"
  Invoke-Native $cmake "--build" "." "--config" "Release" "--" "/m"
} finally {
  Pop-Location
  Remove-Item Env:CXXFLAGS -ErrorAction SilentlyContinue
}

# The old flow emits the binding as tensorrt.dll on Windows (not .pyd).
$module = Get-ChildItem -Recurse $build -Include tensorrt.dll, tensorrt.pyd | Select-Object -First 1
if (-not $module) { throw "binding module (tensorrt.dll/.pyd) not found under $build" }

& (Join-Path $PSScriptRoot "make_wheel.ps1") -Module $module.FullName -Tag $tag -Python $vpy `
  -TrtPythonDir (Join-Path $src "python") -OutDir $DistDir -TrtVersion $TrtVersion -TrtCuda $TrtCuda
$wheel = Join-Path $DistDir "tensorrt-$TrtVersion-$tag.whl"
if (-not (Test-Path $wheel)) { throw "expected wheel not produced: $wheel" }

# Gate: the wheel must import under 3.14t next to NVIDIA's runtime libs -- the
# check that would have caught the GIL-ABI wheel described above. No GPU needed.
if (-not $SkipSmokeTest) {
  $smoke = Join-Path $WorkDir "smoke"
  Invoke-Native uv venv "--clear" "--python" $Python $smoke
  $spy = Join-Path $smoke "Scripts\python.exe"
  Invoke-Native uv pip install "--python" $spy $wheel "--extra-index-url" https://pypi.nvidia.com "--index-strategy" unsafe-best-match
  Invoke-Native $spy "-c" "import sys, tensorrt; print('tensorrt', tensorrt.__version__, 'import ok; GIL enabled:', sys._is_gil_enabled())"
}

Get-FileHash -Algorithm SHA256 $wheel | ForEach-Object { "$($_.Hash.ToLower())  $(Split-Path -Leaf $_.Path)" }
