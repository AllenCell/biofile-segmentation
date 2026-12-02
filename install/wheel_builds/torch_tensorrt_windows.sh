#!/usr/bin/env bash
# Build the cp314t (free-threaded) torch-tensorrt wheel for Windows.
#
# Windows counterpart of torch_tensorrt_linux.sh. Runs under Git Bash; CI
# (build-torch-tensorrt-wheels.yml) and a local build run this same script.
#
# Prerequisites (a GitHub-hosted runner gets them from the workflow's
# hosted-only setup steps; a workstation or self-hosted runner must have them):
#   - Visual Studio 2022 Build Tools with the C++ workload (Bazel finds MSVC)
#   - CUDA 13.2 toolkit at CUDA_HOME (default below)
#   - bazelisk on PATH as `bazel` (choco install bazelisk, or the release .exe)
#   - git, curl, unzip, uv (Git for Windows ships the first three)
#
# Environment (defaults match install/bfs2_installer.py):
#   TORCHTRT_VERSION  2.14.0     TORCHTRT_TAG  v2.14.0
#   TRT_VERSION       11.1.0.106 (the tag's MODULE.bazel template must pin it)
#   CU_VERSION        cu132      PYBIND11_VERSION 3.0.4
#   TENSORRT_CUDA_VERSION_UPPER_BOUND 13.3, TENSORRT_RTX_CUDA_VERSION_UPPER_BOUND 13.4
#     (the CUDA tokens in the TRT / TRT-RTX package names the template builds)
#   CUDA_HOME  C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2
#   DIST_DIR   <repo>/dist       WORK_DIR  $RUNNER_TEMP or <repo>/build/wheel_builds
set -euxo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../.." && pwd)"
TORCHTRT_VERSION="${TORCHTRT_VERSION:-2.14.0}"
TORCHTRT_TAG="${TORCHTRT_TAG:-v${TORCHTRT_VERSION}}"
TRT_VERSION="${TRT_VERSION:-11.1.0.106}"
CU_VERSION="${CU_VERSION:-cu132}"
PYBIND11_VERSION="${PYBIND11_VERSION:-3.0.4}"
export TENSORRT_CUDA_VERSION_UPPER_BOUND="${TENSORRT_CUDA_VERSION_UPPER_BOUND:-13.3}"
export TENSORRT_RTX_CUDA_VERSION_UPPER_BOUND="${TENSORRT_RTX_CUDA_VERSION_UPPER_BOUND:-13.4}"
export CUDA_HOME="${CUDA_HOME:-C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2}"
DIST_DIR="${DIST_DIR:-${REPO}/dist}"
WORK="${WORK_DIR:-${RUNNER_TEMP:-${REPO}/build}/wheel_builds/torch_tensorrt}"

test -d "${CUDA_HOME}/include" || { echo "ERROR: no CUDA toolkit at CUDA_HOME=${CUDA_HOME}" >&2; exit 1; }
command -v bazel || { echo "ERROR: bazel (bazelisk) is not on PATH" >&2; exit 1; }
mkdir -p "${WORK}" "${DIST_DIR}"

uv python install cpython-3.14t
# uv-managed Python is externally-managed (PEP 668); build in a uv venv.
uv venv --clear --python cpython-3.14t "${WORK}/bvenv"
PY="${WORK}/bvenv/Scripts/python.exe"

rm -rf "${WORK}/tt"
git clone --recursive --branch "${TORCHTRT_TAG}" --depth 1 https://github.com/pytorch/TensorRT "${WORK}/tt"
cd "${WORK}/tt"
uv pip install --python "${PY}" "setuptools>=77" wheel ninja pyyaml cffi "pybind11==${PYBIND11_VERSION}"
TORCH="$(grep '^torch>' py/requirements.txt)"
uv pip install --python "${PY}" --reinstall --prerelease=allow "${TORCH}" \
  --index-url "https://download.pytorch.org/whl/${CU_VERSION}" --extra-index-url https://pypi.org/simple
# Forward-slash the torch path: it is substituted into MODULE.bazel (Starlark),
# where a Windows backslash path (D:\a\_temp\...\Lib) is an invalid escape.
TORCH_INSTALL_PATH="$("${PY}" -c 'import torch,os;print(os.path.dirname(torch.__file__).replace(chr(92),"/"))')"
export TORCH_INSTALL_PATH TORCH_PATH="${TORCH_INSTALL_PATH}"
export BUILD_VERSION="${TORCHTRT_VERSION}" CHANNEL=release CU_VERSION RELEASE=1

sed -i -E "s/pybind11==2\.6\.2/pybind11==${PYBIND11_VERSION}/g" pyproject.toml
grep -q "pybind11==${PYBIND11_VERSION}" pyproject.toml
# Render MODULE.bazel from the CI template; fails if the template names a
# variable we did not export (see render_module_bazel.py).
"${PY}" "${HERE}/render_module_bazel.py" toolchains/ci_workspaces/MODULE.bazel.tmpl MODULE.bazel
grep -q "strip_prefix = \"TensorRT-${TRT_VERSION}\"" MODULE.bazel || {
  echo "ERROR: ${TORCHTRT_TAG} does not pin TensorRT-${TRT_VERSION}" >&2
  exit 1
}

# fmt 12.0.0 header fix that upstream's Windows CI applies
curl -fsSL -o fmt.zip https://github.com/fmtlib/fmt/releases/download/12.0.0/fmt-12.0.0.zip
unzip -q -o fmt.zip
cp -r fmt-12.0.0/include/fmt "${TORCH_INSTALL_PATH}/include/"

# CI_BUILD is intentionally NOT set: it adds a Linux --platforms flag that
# breaks CC-toolchain resolution on Windows; --config=windows picks the platform.
"${PY}" setup.py bdist_wheel
WANT="torch_tensorrt-${TORCHTRT_VERSION}-cp314-cp314t-win_amd64.whl"
test -f "dist/${WANT}" || { echo "ERROR: expected dist/${WANT}; got:" >&2; ls dist >&2; exit 1; }
cp "dist/${WANT}" "${DIST_DIR}/"
sha256sum "${DIST_DIR}/${WANT}"
