#!/usr/bin/env bash
# Build the cp314t (free-threaded) `tensorrt` bindings-only wheel for Linux.
#
# NVIDIA publishes tensorrt-cu13-bindings for cp313/cp314 but not cp314t, so
# BFS compiles NVIDIA's own pybind11 sources (NVIDIA/TensorRT tag v11.4) against
# the public TensorRT GA package and packages a bindings-only wheel that pulls
# tensorrt-cu13-libs==<version> from pypi.nvidia.com -- the same runtime libs
# (libnvinfer, the builder resources, Myelin) the 3.13/3.14 installs get.
#
# From v11.4 the bindings build only through the top-level CMakeLists
# (-DBUILD_PYTHON=ON), which imports the GA package through its CMake config
# (CMAKE_PREFIX_PATH); python/CMakeLists.txt is a subdirectory of that build.
# Plugins, parsers and samples stay OFF (their GA libraries are imported), and
# only the `tensorrt` binding target is built: make_wheel.sh packages it.
#
# Runs as root INSIDE nvidia/cuda:13.2.1-devel-ubuntu24.04. Do not call it
# directly; use `run_in_cuda_container.sh tensorrt_linux.sh`, which is what
# both CI and a local build run. No GPU is needed (headers + libs only).
#
# Environment (defaults match install/bfs2_installer.py):
#   TRT_VERSION   11.4.0.106  full TensorRT version (= TENSORRT_CP314_VERSION)
#   TRT_CUDA      13.4        CUDA token in the GA package name
#   TRT_SRC_REF   v11.4       NVIDIA/TensorRT tag holding the binding sources
#   PYBIND11_REF  v3.0.4      pybind11 tag (3.0.x is the first with 3.14t support)
#   SMOKE_TEST    1           install the wheel + tensorrt-cu13-libs and run tensorrt_smoke.py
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
TRT_SERIES="${TRT_VERSION%.*}"   # 11.4.0.106 -> 11.4.0 (download path segment)
TRT_TARBALL="TensorRT-Enterprise-${TRT_VERSION}-Linux-x86_64-cuda-${TRT_CUDA}-Release-external.tar.zst"
TRT_URL="https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/${TRT_SERIES}/tars/${TRT_TARBALL}"
TRT="${WORK}/TensorRT-${TRT_VERSION}"
TAG="cp314-cp314t-linux_x86_64"
PY_VER="3.14"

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
# TRT 11.4's top-level CMakeLists.txt requires CMake >= 3.31.
uv pip install --python "${PYBIN}" "cmake>=3.31,<4" wheel
CMAKE="${WORK}/bvenv/bin/cmake"
"${CMAKE}" --version

rm -rf "${WORK}/trt-src" "${WORK}/ext" "${WORK}/build"
git clone --depth 1 --branch "${TRT_SRC_REF}" https://github.com/NVIDIA/TensorRT "${WORK}/trt-src"
test -f "${WORK}/trt-src/python/scripts/process_wheel_template.py"
grep -q 'option(BUILD_PYTHON' "${WORK}/trt-src/CMakeLists.txt"
test "$(cat "${WORK}/trt-src/VERSION")" = "${TRT_VERSION}"   # sources must match the libs
git clone --depth 1 --branch "${PYBIND11_REF}" https://github.com/pybind/pybind11 "${WORK}/ext/pybind11"
test -f "${WORK}/ext/pybind11/include/pybind11/pybind11.h"

# TensorRT GA package (~4.8 GB extracted). Extract all of it: its CMake config
# checks that every file it imports exists -- the per-arch builder-resource libs
# and bin/trtexec + bin/tensorrt_player included -- and fails the configure
# otherwise.
if [ ! -f "${TRT}/include/NvInfer.h" ]; then
  cd "${WORK}"
  aria2c -x16 -s16 --max-tries=10 --retry-wait=10 --timeout=60 \
         --max-connection-per-server=16 --continue=true \
         --file-allocation=none --summary-interval=30 \
         -o "${TRT_TARBALL}" "${TRT_URL}"
  test "$(stat -c%s "${TRT_TARBALL}")" -gt 1000000000
  tar --zstd -xf "${TRT_TARBALL}"
  rm -f "${TRT_TARBALL}"
fi
test -f "${TRT}/include/NvInfer.h"
test -f "${TRT}/cmake/TensorRT-EnterpriseConfig.cmake"
test -e "${TRT}/lib/libnvinfer.so"

# Stage the interpreter's headers where the bindings CMake looks for them:
# ${EXT}/python3.14/include/Python.h, with pyconfig.h beside it. uv's own
# include dir is named python3.14t, which that lookup does not match.
PYINC="$("${BASEPY}" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
grep -q 'define SIZEOF_VOID_P' "${PYINC}/pyconfig.h"   # the real config, not a stub
# The free-threaded pyconfig.h defines Py_GIL_DISABLED itself on Linux.
grep -q 'define Py_GIL_DISABLED 1' "${PYINC}/pyconfig.h"
mkdir -p "${WORK}/ext/python${PY_VER}/include"
cp -r "${PYINC}/." "${WORK}/ext/python${PY_VER}/include/"

# Configure the top-level build with only the Python bindings. Python3_EXECUTABLE
# fixes the interpreter (and so TRT_BUILD_PYTHON_PY_VERSIONS) to the 3.14t venv;
# FETCHCONTENT_SOURCE_DIR_PYBIND11 replaces the pybind11 tag NVIDIA pins (v3.0.1).
"${CMAKE}" -S "${WORK}/trt-src" -B "${WORK}/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="${TRT}" \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DBUILD_PYTHON=ON -DBUILD_PLUGINS=OFF -DBUILD_PARSERS=OFF -DBUILD_SAMPLES=OFF \
  -DPython3_EXECUTABLE="${PYBIN}" \
  -DTRT_BUILD_PYTHON_PY_VERSIONS="${PY_VER}" \
  -DTRT_BUILD_PYTHON_EXTERNALS_PATH="${WORK}/ext" \
  -DFETCHCONTENT_SOURCE_DIR_PYBIND11="${WORK}/ext/pybind11"
"${CMAKE}" --build "${WORK}/build" --target "tensorrt_bindings_tensorrt_${PY_VER}" -j"$(nproc)"
MODULE="${WORK}/build/python/tensorrt_bindings-py${PY_VER}/tensorrt.so"
test -f "${MODULE}"
# NVIDIA's cp314 wheel links exactly these three TensorRT libs with RPATH $ORIGIN.
readelf -d "${MODULE}" | tee "${WORK}/module-dynamic.txt"
for lib in libnvinfer.so.11 libnvonnxparser.so.11 libnvinfer_plugin.so.11; do
  grep -q "NEEDED.*\[${lib}\]" "${WORK}/module-dynamic.txt"
done

TRT_VERSION="${TRT_VERSION}" TRT_CUDA="${TRT_CUDA}" PY_MINOR=14 \
  bash "${HERE}/make_wheel.sh" "${MODULE}" "${TAG}" "${PYBIN}" "${WORK}/trt-src/python" "${DIST_DIR}"
WHEEL="${DIST_DIR}/tensorrt-${TRT_VERSION}-${TAG}.whl"
test -f "${WHEEL}"

# Gate: the wheel must import under 3.14t next to NVIDIA's runtime libs and load
# libnvinfer from tensorrt_libs. This is the check that would have caught the
# GIL-ABI win_amd64 wheel that shipped in tensorrt-wheels-v10.16.1.11. Importing
# needs no GPU; tensorrt_smoke.py builds a tiny engine only when one is visible.
if [ "${SMOKE_TEST}" = "1" ]; then
  rm -rf "${TRT}"   # free ~5 GB before pulling tensorrt-cu13-libs
  uv venv --clear --python cpython-3.14t "${WORK}/smoke"
  uv pip install --python "${WORK}/smoke/bin/python" "${WHEEL}" \
    --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
  "${WORK}/smoke/bin/python" "${HERE}/tensorrt_smoke.py" "${TRT_VERSION}"
fi

sha256sum "${DIST_DIR}"/tensorrt-*.whl
