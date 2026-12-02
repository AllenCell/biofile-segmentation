# Assemble a bindings-only `tensorrt` wheel (Windows).
#
# Adapted from .github/scripts/make_wheel.ps1 in NevermindNilas/tensorrt-py3.14
# (commit 38697d3, a fork of NVIDIA/TensorRT), licensed Apache-2.0 like the
# NVIDIA sources it packages. Changes for BFS: every input is a parameter (the
# original resolved the sources through $env:GITHUB_WORKSPACE and defaulted to
# 10.16), the metadata names this repository, and the whole
# bindings_wheel/tensorrt template tree is expanded (the original copied only
# __init__.py and dropped tensorrt.plugin).
param(
  [Parameter(Mandatory)][string]$Module,        # tensorrt.dll or tensorrt.pyd
  [Parameter(Mandatory)][string]$Tag,           # e.g. cp314-cp314t-win_amd64
  [Parameter(Mandatory)][string]$Python,        # interpreter with `wheel` installed
  [Parameter(Mandatory)][string]$TrtPythonDir,  # NVIDIA/TensorRT python/ directory
  [Parameter(Mandatory)][string]$OutDir,
  [Parameter(Mandatory)][string]$TrtVersion,    # e.g. 11.1.0.106
  [Parameter(Mandatory)][string]$TrtCuda,       # e.g. 13.3
  [int]$PyMinor = 14
)
$ErrorActionPreference = "Stop"

$trtShort = $TrtVersion.Substring(0, $TrtVersion.LastIndexOf('.'))  # 11.1.0.106 -> 11.1.0
$templates = Join-Path $TrtPythonDir "packaging\bindings_wheel"
$whl = Join-Path ([System.IO.Path]::GetTempPath()) ("trt-whl-" + [guid]::NewGuid())
$distInfo = Join-Path $whl "tensorrt-$TrtVersion.dist-info"
New-Item -ItemType Directory -Force -Path (Join-Path $whl "tensorrt"), $distInfo | Out-Null

# Expand every template under bindings_wheel/tensorrt (fills ##TOKENS##).
$tplRoot = (Resolve-Path $templates).Path
Get-ChildItem -Recurse -File -Filter *.py (Join-Path $tplRoot "tensorrt") | ForEach-Object {
  $rel = $_.FullName.Substring($tplRoot.Length + 1) -replace '\\', '/'
  & $Python (Join-Path $TrtPythonDir "scripts\process_wheel_template.py") `
    --src-dir $tplRoot --dst-dir $whl `
    --filepath $rel `
    --trt-module tensorrt --trt-py-version $TrtVersion `
    --cuda-version $TrtCuda --trt-version $trtShort `
    --trt-nvinfer-name nvinfer --trt-onnxparser-name nvonnxparser --plugin-disabled 0
  if ($LASTEXITCODE -ne 0) { throw "process_wheel_template.py failed on $rel" }
}
$unfilled = Get-ChildItem -Recurse -File (Join-Path $whl "tensorrt") | Select-String -Pattern '##[A-Z_]*##' -List
if ($unfilled) { throw "unfilled ##TOKEN## in: $($unfilled.Path -join ', ')" }

# Python loads the extension as tensorrt.tensorrt; on Windows it must be a .pyd
Copy-Item $Module (Join-Path $whl "tensorrt\tensorrt.pyd") -Force
Copy-Item (Join-Path $templates "LICENSE.txt") (Join-Path $distInfo "LICENSE.txt") -Force

$next = $PyMinor + 1
@(
  "Metadata-Version: 2.1",
  "Name: tensorrt",
  "Version: $TrtVersion",
  "Summary: Unofficial cp3$PyMinor build of the TensorRT $trtShort Python bindings (bindings-only)",
  "Home-page: https://github.com/AllenCell/biofile-segmentation",
  "License: Apache-2.0 bindings; NVIDIA EULA for separately-provided libs",
  "Requires-Python: >=3.$PyMinor,<3.$next",
  "Requires-Dist: tensorrt-cu13-libs==$TrtVersion"
) | Set-Content -Encoding ascii (Join-Path $distInfo "METADATA")
@(
  "Wheel-Version: 1.0",
  "Generator: bfs-wheel-builds",
  "Root-Is-Purelib: false",
  "Tag: $Tag"
) | Set-Content -Encoding ascii (Join-Path $distInfo "WHEEL")

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
& $Python -m wheel pack $whl -d $OutDir
if ($LASTEXITCODE -ne 0) { throw "wheel pack failed" }
& $Python -m zipfile -l (Join-Path $OutDir "tensorrt-$TrtVersion-$Tag.whl")
if ($LASTEXITCODE -ne 0) { throw "built wheel is not a readable zip" }
