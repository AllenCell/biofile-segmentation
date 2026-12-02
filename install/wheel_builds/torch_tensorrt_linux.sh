#!/usr/bin/env bash
# Build the cp314t (free-threaded) torch-tensorrt wheel for Linux.
#
# Upstream pytorch/TensorRT publishes cp313/cp314 wheels but not cp314t (its
# .github/scripts/filter-matrix.py disables "3.14t"), and still pins
# pybind11==2.6.2 + rules_python 1.3.0, neither of which supports 3.14. This
# patches those two pins and drives setup.py (-> bazel //:libtorchtrt) directly.
#
# Runs as root INSIDE nvidia/cuda:13.2.1-devel-ubuntu24.04. Do not call it
# directly; use `run_in_cuda_container.sh torch_tensorrt_linux.sh`, which is
# what both CI and a local build run. ubuntu24.04 == glibc 2.39, matching the
# BFS Docker base, so the wheel is repaired to manylinux_2_39. No GPU needed.
#
# Environment (defaults match install/bfs2_installer.py):
#   TORCHTRT_VERSION   2.14.0    wheel version (= TORCH_TENSORRT_VERSION)
#   TORCHTRT_TAG       v2.14.0   pytorch/TensorRT tag to build
#   TRT_VERSION        11.1.0.106  TensorRT the tag's MODULE.bazel must pin
#   CU_VERSION         cu132     torch wheel channel (BFS [gpu])
#   PYBIND11_VERSION   3.0.4     replaces the upstream pybind11==2.6.2 pin
#   EXPECTED_LINUX_PLATFORM  manylinux_2_39_x86_64
#                              (= TORCH_TENSORRT_LINUX_PLATFORM_TAG)
#   DIST_DIR /dist, WORK_DIR /work
set -euxo pipefail

TORCHTRT_VERSION="${TORCHTRT_VERSION:-2.14.0}"
TORCHTRT_TAG="${TORCHTRT_TAG:-v${TORCHTRT_VERSION}}"
TRT_VERSION="${TRT_VERSION:-11.1.0.106}"
CU_VERSION="${CU_VERSION:-cu132}"
PYBIND11_VERSION="${PYBIND11_VERSION:-3.0.4}"
EXPECTED_LINUX_PLATFORM="${EXPECTED_LINUX_PLATFORM:-manylinux_2_39_x86_64}"
DIST_DIR="${DIST_DIR:-/dist}"
WORK="${WORK_DIR:-/work}"
export CUDA_HOME=/usr/local/cuda-13.2

export DEBIAN_FRONTEND=noninteractive
apt-get update
# rules_pkg's build_tar helper has a `#!/usr/bin/env python3` shebang and the
# barebones CUDA image has no system python3, so the //:include tar step fails
# without one. zstd: the TRT 11 GA package is a .tar.zst.
apt-get install -y --no-install-recommends \
  git curl ca-certificates build-essential cmake ninja-build \
  unzip xz-utils zstd patchelf libssl-dev pkg-config python3
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

# bazelisk -> the bazel pinned by the checkout's .bazelversion (8.4.2 at v2.14.0)
curl -fsSL https://github.com/bazelbuild/bazelisk/releases/download/v1.26.0/bazelisk-linux-amd64 -o /usr/local/bin/bazel
chmod +x /usr/local/bin/bazel

mkdir -p "${WORK}" "${DIST_DIR}"
# The uv-managed standalone Python is externally-managed (PEP 668), so build in
# a uv venv. Keep the uv cache on the same filesystem as the venv so uv
# hardlinks instead of copying the ~7 GB torch + CUDA wheel stack.
export UV_CACHE_DIR="${WORK}/uv-cache"
uv python install cpython-3.14t
uv venv --clear --python cpython-3.14t "${WORK}/bvenv"
PY="${WORK}/bvenv/bin/python"

rm -rf "${WORK}/tt"
git clone --recursive --branch "${TORCHTRT_TAG}" --depth 1 https://github.com/pytorch/TensorRT "${WORK}/tt"
cd "${WORK}/tt"

# The tag must already pin the TensorRT the bindings wheel was built for --
# v2.14.0's MODULE.bazel pins the TRT 11.1 Enterprise .tar.zst/.zip itself, so
# nothing is rewritten here (the old 10.x URL rewrites would now be wrong).
grep -q "strip_prefix = \"TensorRT-${TRT_VERSION}\"" MODULE.bazel || {
  echo "ERROR: ${TORCHTRT_TAG} MODULE.bazel does not pin TensorRT-${TRT_VERSION}:" >&2
  grep -n 'strip_prefix = "TensorRT-' MODULE.bazel >&2
  exit 1
}

uv pip install --python "${PY}" "setuptools>=77" wheel ninja pyyaml cffi "pybind11==${PYBIND11_VERSION}"
TORCH="$(grep '^torch>' py/requirements.txt)"   # torch>=2.14.0,<2.15.0 at v2.14.0
# Fails loudly if no cp314t wheel for this channel exists.
uv pip install --python "${PY}" --reinstall --prerelease=allow "${TORCH}" \
  --index-url "https://download.pytorch.org/whl/${CU_VERSION}" \
  --extra-index-url https://pypi.org/simple
TORCH_PATH="$("${PY}" -c 'import torch,os;print(os.path.dirname(torch.__file__))')"
# setup.py's own torch lookup probes lib/python3.14/site-packages, which is the
# wrong directory for a 3.14t venv (lib/python3.14t/...), so pass it explicitly.
export TORCH_PATH
df -h / || true

# 3.14 blockers: pybind11 2.6.2 and rules_python 1.3.0 predate 3.14.
sed -i -E "s/pybind11==2\.6\.2/pybind11==${PYBIND11_VERSION}/g" pyproject.toml
grep -q "pybind11==${PYBIND11_VERSION}" pyproject.toml
sed -i -E 's/(rules_python[^0-9]*)1\.3\.0/\11.5.1/g' MODULE.bazel
# MODULE.bazel points @cuda at /usr/local/cuda-13.2/ already; keep it pinned to
# the toolkit this image actually has if a future tag moves it.
sed -i -E "s#/usr/local/cuda-13\.[0-9]+#${CUDA_HOME}#g" MODULE.bazel
ln -sfn "${CUDA_HOME}" /usr/local/cuda

# CI_BUILD is intentionally NOT set: it adds
# --platforms=//toolchains:ci_rhel_x86_64_linux, a toolchain that only exists in
# the manylinux2_28-builder image; here Bazel autodetects gcc 13.
export RELEASE=1 BUILD_VERSION="${TORCHTRT_VERSION}" CHANNEL=release CU_VERSION
"${PY}" setup.py bdist_wheel
ls dist/

# ubuntu24.04 == glibc 2.39, so the wheel cannot honestly claim an older tag.
# Exclude everything the user's environment provides (torch, CUDA, TensorRT).
uv pip install --python "${PY}" "auditwheel>=6" patchelf
"${PY}" -m auditwheel repair dist/torch_tensorrt-*.whl --plat manylinux_2_39_x86_64 -w "${DIST_DIR}" \
  --exclude 'libtorch*.so*' --exclude 'libc10*.so*' --exclude 'libcaffe2*.so*' \
  --exclude 'libcudart*.so*' --exclude 'libcublas*.so*' --exclude 'libcudnn*.so*' \
  --exclude 'libnvinfer*.so*' --exclude 'libnvonnxparser*.so*'

sha256sum "${DIST_DIR}"/torch_tensorrt-*.whl
# The installer downloads one exact filename; a different platform tag from
# auditwheel would publish a wheel it never finds.
WANT="torch_tensorrt-${TORCHTRT_VERSION}-cp314-cp314t-${EXPECTED_LINUX_PLATFORM}.whl"
test -f "${DIST_DIR}/${WANT}" || {
  echo "ERROR: expected ${WANT}; got:" >&2
  ls "${DIST_DIR}" >&2
  echo "Update TORCH_TENSORRT_LINUX_PLATFORM_TAG in install/bfs2_installer.py if the new tag is right." >&2
  exit 1
}
