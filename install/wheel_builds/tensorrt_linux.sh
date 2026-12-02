#!/usr/bin/env bash
# Build the cp314t (free-threaded) `tensorrt` bindings-only wheel for Linux.
#
# NVIDIA publishes tensorrt-cu13-bindings for cp313/cp314 but not cp314t, so
# BFS compiles NVIDIA's own pybind11 sources (NVIDIA/TensorRT tag v11.4,
# python/, old CMake flow) against the public TensorRT GA package and packages a
# bindings-only wheel that pulls tensorrt-cu13-libs from pypi.nvidia.com.
#
# Runs as root INSIDE nvidia/cuda:13.2.1-devel-ubuntu24.04. Do not call it
# directly; use `run_in_cuda_container.sh tensorrt_linux.sh`, which is what
# both CI and a local build run. No GPU is needed (headers + libs only).
#
# Environment (defaults match install/bfs2_installer.py):
#   TRT_VERSION   11.4.0.106  full TensorRT version (= TENSORRT_CP314_VERSION)
#   TRT_CUDA      13.4        CUDA token in the GA package name
#   TRT_SRC_REF   v11.4       NVIDIA/TensorRT tag holding the python/ sources
#   PYBIND11_REF  v3.0.4      pybind11 tag (3.0.x is the first with 3.14t support)
#   SMOKE_TEST    1           install the wheel + tensorrt-cu13-libs and import it
#   DIST_DIR      /dist       where the wheel is written
#   WORK_DIR      /work       scratch (sources, GA package, venvs)
set -euxo pipefail

TRT_VERSION="${TRT_VERSION:-11.4.0.106}"
TRT_CUDA="${TRT_CUDA:-13.4}"
TRT_SRC_REF="${TRT_SRC_REF:-v11.4}"
PYBIND11_REF="${PYBIND11_REF:-v3.0.4}"
SMOKE_TEST="${SMOKE_TEST:-1}"
DIST_DIR="${DIST_DIR:-/dist}"
WORK="${WORK_DIR:-/work}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRT_SERIES="${TRT_VERSION%.*}"   # 11.1.0.106 -> 11.1.0 (download path segment)
TRT_TARBALL="TensorRT-Enterprise-${TRT_VERSION}-Linux-x86_64-cuda-${TRT_CUDA}-Release-external.tar.zst"
TRT_URL="https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/${TRT_SERIES}/tars/${TRT_TARBALL}"
TRT="${WORK}/TensorRT-${TRT_VERSION}"
TAG="cp314-cp314t-linux_x86_64"

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
  git ca-certificates curl aria2 zstd tar build-essential pkg-config
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

mkdir -p "${WORK}" "${DIST_DIR}"

# uv-managed CPython (python-build-standalone) ships one REAL pyconfig.h -- no
# Debian multiarch stub to chase. cpython-3.14t is the free-threaded build.
uv python install cpython-3.14t
BASEPY="$(uv python find cpython-3.14t)"
"${BASEPY}" --version
uv venv --clear --python cpython-3.14t "${WORK}/bvenv"
PYBIN="${WORK}/bvenv/bin/python"
# TRT 11.1's python/CMakeLists.txt requires CMake >= 3.31 (10.16 needed 3.27).
uv pip install --python "${PYBIN}" "cmake>=3.31,<4" wheel
CMAKE="${WORK}/bvenv/bin/cmake"
"${CMAKE}" --version

rm -rf "${WORK}/trt-src" "${WORK}/ext"
git clone --depth 1 --branch "${TRT_SRC_REF}" https://github.com/NVIDIA/TensorRT "${WORK}/trt-src"
test -f "${WORK}/trt-src/python/scripts/process_wheel_template.py"
# TensorRT v11.4 removed the standalone python/ CMake flow configured below
# (TRT_BUILD_ENABLE_NEW_PYTHON_FLOW=OFF); its bindings build only from the top-level
# CMakeLists with -DBUILD_PYTHON=ON. Stop here instead of failing deep inside CMake.
if ! grep -q "TRT_BUILD_ENABLE_NEW_PYTHON_FLOW" "${WORK}/trt-src/python/CMakeLists.txt"; then
  echo "ERROR: ${TRT_SRC_REF} has no standalone python/ CMake flow; port this script to the top-level BUILD_PYTHON=ON build (see install/wheel_builds/README.md)." >&2
  exit 1
fi
git clone --depth 1 --branch "${PYBIND11_REF}" https://github.com/pybind/pybind11 "${WORK}/ext/pybind11"
test -f "${WORK}/ext/pybind11/include/pybind11/pybind11.h"

# TensorRT GA package (headers + libs). Skip the multi-GB blobs the bindings do
# not need: the per-arch builder-resource libs (dlopened at engine-build time),
# static archives, data/samples/doc. Stream-decompress so the 3.7 GB tarball
# and its extraction never coexist with a second copy on disk.
if [ ! -f "${TRT}/include/NvInfer.h" ]; then
  cd "${WORK}"
  aria2c -x16 -s16 --max-tries=10 --retry-wait=10 --timeout=60 \
         --max-connection-per-server=16 --continue=true \
         --file-allocation=none --summary-interval=30 \
         -o "${TRT_TARBALL}" "${TRT_URL}"
  test "$(stat -c%s "${TRT_TARBALL}")" -gt 1000000000
  tar --zstd -xf "${TRT_TARBALL}" \
    --exclude='TensorRT-*/lib/libnvinfer_builder_resource*' \
    --exclude='TensorRT-*/lib/*.a' \
    --exclude='TensorRT-*/data' \
    --exclude='TensorRT-*/samples' \
    --exclude='TensorRT-*/doc'
  rm -f "${TRT_TARBALL}"
fi
test -f "${TRT}/include/NvInfer.h"
test -e "${TRT}/lib/libnvinfer.so"

# Stage the interpreter's headers into the EXT_PATH layout the old flow expects:
# ${EXT_PATH}/python3.14/include/Python.h and .../x86_64-linux-gnu/python3.14/pyconfig.h
DEST="${WORK}/ext/python3.14/include"
mkdir -p "${DEST}/x86_64-linux-gnu/python3.14"
PYINC="$("${BASEPY}" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
grep -q 'define SIZEOF_VOID_P' "${PYINC}/pyconfig.h"   # the real config, not a stub
# The free-threaded pyconfig.h defines Py_GIL_DISABLED itself on Linux.
grep -q 'define Py_GIL_DISABLED 1' "${PYINC}/pyconfig.h"
cp -r "${PYINC}/." "${DEST}/"
cp -f "${PYINC}/pyconfig.h" "${DEST}/x86_64-linux-gnu/python3.14/pyconfig.h"

# Configure + build (old python flow). TRT 11 replaced CUDA_INCLUDE_DIRS with
# find_package(CUDAToolkit), and the old flow leaves TRT_NVINFER_NAME /
# TRT_ONNXPARSER_NAME unset on Linux (only the top-level build sets them), so
# pass both: otherwise libnvinfer and libnvonnxparser are silently not linked.
rm -rf "${WORK}/trt-src/python/build"
mkdir -p "${WORK}/trt-src/python/build"
cd "${WORK}/trt-src/python/build"
"${CMAKE}" .. \
  -DTRT_BUILD_ENABLE_NEW_PYTHON_FLOW=OFF \
  -DTENSORRT_MODULE=tensorrt \
  -DPYTHON_MAJOR_VERSION=3 -DPYTHON_MINOR_VERSION=14 \
  -DTARGET=x86_64 -DEXT_PATH="${WORK}/ext" \
  -DTENSORRT_ROOT="${TRT}" -DTENSORRT_LIBPATH="${TRT}/lib" -DTENSORRT_BUILD="${TRT}/lib" \
  -DTRT_NVINFER_NAME=nvinfer -DTRT_ONNXPARSER_NAME=nvonnxparser \
  -DCUDAToolkit_ROOT=/usr/local/cuda -DONNX_INC_DIR="${TRT}/include" \
  -DCMAKE_BUILD_TYPE=Release
make -j"$(nproc)"
MODULE="${WORK}/trt-src/python/build/tensorrt/tensorrt.so"
test -f "${MODULE}"
ldd "${MODULE}" || true

TRT_VERSION="${TRT_VERSION}" TRT_CUDA="${TRT_CUDA}" PY_MINOR=14 \
  bash "${HERE}/make_wheel.sh" "${MODULE}" "${TAG}" "${PYBIN}" "${WORK}/trt-src/python" "${DIST_DIR}"
WHEEL="${DIST_DIR}/tensorrt-${TRT_VERSION}-${TAG}.whl"
test -f "${WHEEL}"

# Gate: the wheel must import under 3.14t next to NVIDIA's runtime libs. This
# is the check that would have caught the GIL-ABI win_amd64 wheel that shipped
# in tensorrt-wheels-v10.16.1.11. Importing needs no GPU.
if [ "${SMOKE_TEST}" = "1" ]; then
  rm -rf "${TRT}"   # free ~4 GB before pulling tensorrt-cu13-libs
  uv venv --clear --python cpython-3.14t "${WORK}/smoke"
  uv pip install --python "${WORK}/smoke/bin/python" "${WHEEL}" \
    --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
  "${WORK}/smoke/bin/python" -c "import sys, tensorrt; print('tensorrt', tensorrt.__version__, 'import ok; GIL enabled:', sys._is_gil_enabled())"
fi

sha256sum "${DIST_DIR}"/tensorrt-*.whl
