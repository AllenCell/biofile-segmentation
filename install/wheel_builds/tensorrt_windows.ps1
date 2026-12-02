# Build the cp314t (free-threaded) `tensorrt` bindings-only wheel for Windows.
#
# Windows counterpart of tensorrt_linux.sh: compiles NVIDIA's pybind11 sources
# (NVIDIA/TensorRT tag v11.4) against the public TensorRT GA zip and packages a
# bindings-only wheel that pulls tensorrt-cu13-libs==<version> from
# pypi.nvidia.com. From v11.4 the bindings build only through the top-level
# CMakeLists (-DBUILD_PYTHON=ON), which imports the GA zip through its CMake
# config (CMAKE_PREFIX_PATH) and enables the CUDA language. CI
# (build-tensorrt-wheels.yml) and a local build run this same script. No GPU is
# needed.
#
# Prerequisites (a GitHub-hosted windows-2022 runner has them after the
# workflow's hosted-only setup steps):
#   - Visual Studio 2022 (Build Tools) with the C++ workload (MSVC v143)
#   - CUDA 13.2 toolkit with its Visual Studio integration, CUDA_PATH set (the
#     installer sets it). CMake is pointed at CUDA_PATH (-T cuda=...), so the
#     integration need not be registered with Visual Studio itself.
#   - git, uv; PowerShell 7 (pwsh)
#   - a free-threaded CPython 3.14 that ships libs\python314t.lib. By default
#     uv provides one; pass -Python to use e.g. the python.org 3.14t install
#     (`py -3.14t -c "import sys; print(sys.executable)"`).
param(
  [string]$TrtVersion = "11.4.0.106",  # = TENSORRT_CP314_VERSION in bfs2_installer.py
  [string]$TrtCuda = "13.4",           # CUDA token in the GA package name
  [string]$TrtSrcRef = "v11.4",        # NVIDIA/TensorRT tag with the binding sources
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
$cudaVsIntegration = Join-Path $env:CUDA_PATH "extras\visual_studio_integration\MSBuildExtensions"
if (-not (Test-Path $cudaVsIntegration)) { throw "$cudaVsIntegration not found: install the CUDA toolkit's Visual Studio integration component." }

$trtSeries = $TrtVersion.Substring(0, $TrtVersion.LastIndexOf('.'))  # 11.4.0.106 -> 11.4.0
$trtZip = "TensorRT-Enterprise-$TrtVersion-Windows-amd64-cuda-$TrtCuda-Release-external.zip"
$trtUrl = "https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/$trtSeries/zip/$trtZip"
$trt = Join-Path $WorkDir "TensorRT-$TrtVersion"
$tag = "cp314-cp314t-win_amd64"
$pyVer = "3.14"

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
# TRT 11.4's top-level CMakeLists.txt requires CMake >= 3.31.
Invoke-Native uv pip install "--python" $vpy "cmake>=3.31,<4" wheel
$cmake = Join-Path $venv "Scripts\cmake.exe"
Invoke-Native $cmake "--version"

# --- sources ------------------------------------------------------------------
$src = Join-Path $WorkDir "trt-src"
$ext = Join-Path $WorkDir "ext"
$build = Join-Path $WorkDir "build"
Remove-Item -Recurse -Force $src, $ext, $build -ErrorAction SilentlyContinue
Invoke-Native git clone "--depth" 1 "--branch" $TrtSrcRef https://github.com/NVIDIA/TensorRT $src
if (-not (Select-String -Quiet -Path (Join-Path $src "CMakeLists.txt") -Pattern "option(BUILD_PYTHON" -SimpleMatch)) {
  throw "$TrtSrcRef has no BUILD_PYTHON option in its top-level CMakeLists.txt; see install/wheel_builds/README.md."
}
$srcVersion = (Get-Content (Join-Path $src "VERSION") -TotalCount 1).Trim()
if ($srcVersion -ne $TrtVersion) { throw "$TrtSrcRef is TensorRT $srcVersion, not ${TrtVersion}: the sources must match the libs." }
Invoke-Native git clone "--depth" 1 "--branch" $Pybind11Ref https://github.com/pybind/pybind11 (Join-Path $ext "pybind11")

# --- TensorRT GA zip (CMake config, headers, import libs) ---------------------
if (-not (Test-Path (Join-Path $trt "include\NvInfer.h"))) {
  $zip = Join-Path $WorkDir $trtZip
  Invoke-WebRequest -Uri $trtUrl -OutFile $zip -MaximumRetryCount 5 -RetryIntervalSec 15
  if ((Get-Item $zip).Length -lt 500000000) { throw "TRT zip too small: $zip" }
  Expand-Archive -Path $zip -DestinationPath $WorkDir -Force
  Remove-Item -Force $zip
}
if (-not (Test-Path (Join-Path $trt "lib\nvinfer_11.lib"))) { throw "unexpected GA layout: $trt\lib\nvinfer_11.lib missing" }
if (-not (Test-Path (Join-Path $trt "cmake\TensorRT-EnterpriseConfig.cmake"))) { throw "unexpected GA layout: $trt\cmake\TensorRT-EnterpriseConfig.cmake missing" }
# The 11.4 zip's CMake config imports bin\tensorrt_player.exe (TRT::tensorrt_capture_player)
# but the zip does not ship it, and find_package fails when an imported file is
# missing. Nothing in the bindings build uses that executable, so an empty
# placeholder satisfies the check. (The Linux tarball ships bin/tensorrt_player.)
$player = Join-Path $trt "bin\tensorrt_player.exe"
if (-not (Test-Path $player)) { New-Item -ItemType File -Path $player | Out-Null }

# --- stage Python headers/libs where the bindings CMake looks for them --------
# ${EXT}/python3.14/include/Python.h (pyconfig.h beside it) and the import lib
# under ${EXT}/python3.14/libs.
$base = (& $Python -c "import sys; print(sys.base_prefix)").Trim()
$dest = Join-Path $ext "python$pyVer"
New-Item -ItemType Directory -Force -Path "$dest\include", "$dest\libs" | Out-Null
Copy-Item "$base\include\*" "$dest\include\" -Recurse -Force
$lib = Join-Path $base "libs\python314t.lib"
if (-not (Test-Path $lib)) { throw "$lib not found: this interpreter ships no free-threaded import lib; pass -Python <python.org 3.14t>" }
# The bindings CMake links python3<minor>.lib, so copy the free-threaded import lib
# under that name. ALSO keep it under its real name: with Py_GIL_DISABLED
# (below), pyconfig.h's `#pragma comment(lib, "python314t.lib")` auto-links by
# that name, and both links must resolve to the same free-threaded import lib.
Copy-Item $lib "$dest\libs\python314.lib" -Force
Copy-Item $lib "$dest\libs\python314t.lib" -Force

# --- configure + build (MSVC, top-level build with only the bindings) ---------
# CRITICAL: on Windows, pyconfig.h only selects the free-threaded ABI when the
# build defines Py_GIL_DISABLED (unlike Linux, where the free-threaded
# interpreter's pyconfig.h defines it itself). Without it the pyd is a GIL-ABI
# binary that links python314.dll -- absent from a 3.14t install, so
# `import tensorrt` fails with "DLL load failed". That exact defect shipped in
# the original tensorrt-wheels-v10.16.1.11 win_amd64 asset.
# It goes in CXXFLAGS rather than -DCMAKE_CXX_FLAGS: CMake prepends CXXFLAGS to
# its MSVC defaults on the first configure, whereas -DCMAKE_CXX_FLAGS replaces
# them and drops /EHsc, which pybind11's exception translation relies on.
# TRT_BUILD_PLATFORM=x86_64: the bindings CMake accepts only x86_64/aarch64, and
# its default (CMAKE_SYSTEM_PROCESSOR) is AMD64 on Windows.
$env:CXXFLAGS = "/DPy_GIL_DISABLED=1"
# The bindings CMake links python314.lib by full path, but the pragma above asks
# for python314t.lib by NAME, which link.exe only finds on a library search path
# (hosted run 42272495628 died with LNK1104 'python314t.lib'). LDFLAGS seeds
# CMAKE_{SHARED,MODULE,EXE}_LINKER_FLAGS on the first configure without replacing
# CMake's MSVC defaults (/machine:x64), the same reason CXXFLAGS is used above.
$env:LDFLAGS = "/LIBPATH:`"$dest\libs`""
$fwd = { param($p) $p -replace '\\', '/' }
try {
  Invoke-Native $cmake "-S" $src "-B" $build "-G" "Visual Studio 17 2022" "-A" "x64" "-T" "cuda=$(& $fwd $env:CUDA_PATH)" `
    "-DCMAKE_PREFIX_PATH=$(& $fwd $trt)" `
    "-DBUILD_PYTHON=ON" "-DBUILD_PLUGINS=OFF" "-DBUILD_PARSERS=OFF" "-DBUILD_SAMPLES=OFF" `
    "-DTRT_BUILD_PLATFORM=x86_64" `
    "-DPython3_EXECUTABLE=$(& $fwd $vpy)" `
    "-DTRT_BUILD_PYTHON_PY_VERSIONS=$pyVer" `
    "-DTRT_BUILD_PYTHON_EXTERNALS_PATH=$(& $fwd $ext)" `
    "-DFETCHCONTENT_SOURCE_DIR_PYBIND11=$(& $fwd (Join-Path $ext 'pybind11'))"
  Invoke-Native $cmake "--build" $build "--config" "Release" "--target" "tensorrt_bindings_tensorrt_$pyVer" "--" "/m"
} finally {
  Remove-Item Env:CXXFLAGS -ErrorAction SilentlyContinue
  Remove-Item Env:LDFLAGS -ErrorAction SilentlyContinue
}

# The binding is a MODULE library named tensorrt with no suffix override, so MSVC
# emits tensorrt.dll (under the per-config Release\ subdirectory of its output
# dir); make_wheel.ps1 installs it as tensorrt.pyd.
$moduleDir = Join-Path $build "python\tensorrt_bindings-py$pyVer"
$module = Get-ChildItem -Recurse $moduleDir -Include tensorrt.dll, tensorrt.pyd -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $module) { throw "binding module (tensorrt.dll/.pyd) not found under $moduleDir" }

& (Join-Path $PSScriptRoot "make_wheel.ps1") -Module $module.FullName -Tag $tag -Python $vpy `
  -TrtPythonDir (Join-Path $src "python") -OutDir $DistDir -TrtVersion $TrtVersion -TrtCuda $TrtCuda
$wheel = Join-Path $DistDir "tensorrt-$TrtVersion-$tag.whl"
if (-not (Test-Path $wheel)) { throw "expected wheel not produced: $wheel" }

# Gate: the wheel must import under 3.14t next to NVIDIA's runtime libs and load
# nvinfer_11.dll from tensorrt_libs -- the check that would have caught the
# GIL-ABI wheel described above. Importing needs no GPU; tensorrt_smoke.py builds
# a tiny engine only when one is visible.
if (-not $SkipSmokeTest) {
  $smoke = Join-Path $WorkDir "smoke"
  Invoke-Native uv venv "--clear" "--python" $Python $smoke
  $spy = Join-Path $smoke "Scripts\python.exe"
  Invoke-Native uv pip install "--python" $spy $wheel "--extra-index-url" https://pypi.nvidia.com "--index-strategy" unsafe-best-match
  Invoke-Native $spy (Join-Path $PSScriptRoot "tensorrt_smoke.py") $TrtVersion
}

Get-FileHash -Algorithm SHA256 $wheel | ForEach-Object { "$($_.Hash.ToLower())  $(Split-Path -Leaf $_.Path)" }
