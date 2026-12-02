#!/usr/bin/env bash
# Assemble a bindings-only `tensorrt` wheel (Linux).
#
# Adapted from .github/scripts/make_wheel.sh in NevermindNilas/tensorrt-py3.14
# (commit 38697d3, a fork of NVIDIA/TensorRT), licensed Apache-2.0 like the
# NVIDIA sources it packages. Changes for BFS: every input is an argument or
# environment variable (no repo-relative paths, no 10.16 defaults), the metadata
# names this repository, and the whole bindings_wheel/tensorrt template tree is
# expanded (the original copied only __init__.py and dropped tensorrt.plugin).
#
#   $1 = compiled binding module (tensorrt.so)
#   $2 = wheel tag, e.g. cp314-cp314t-linux_x86_64
#   $3 = python interpreter with `wheel` installed
#   $4 = the NVIDIA/TensorRT `python/` source directory (templates + scripts)
#   $5 = output directory for the .whl
# Environment: TRT_VERSION (11.1.0.106), TRT_CUDA (13.3), PY_MINOR (14).
set -euo pipefail

MODULE="$1"
TAG="$2"
PY="$3"
TRT_PYTHON_DIR="$4"
OUT_DIR="$5"
TRT_VERSION="${TRT_VERSION:?set TRT_VERSION, e.g. 11.1.0.106}"
TRT_CUDA="${TRT_CUDA:?set TRT_CUDA, e.g. 13.3}"
PY_MINOR="${PY_MINOR:-14}"
TRT_SHORT="${TRT_VERSION%.*}"   # 11.1.0.106 -> 11.1.0

TEMPLATES="${TRT_PYTHON_DIR}/packaging/bindings_wheel"
WHL="$(mktemp -d)/whl"
DIST_INFO="${WHL}/tensorrt-${TRT_VERSION}.dist-info"
mkdir -p "${WHL}/tensorrt" "${DIST_INFO}"

# Expand every template under bindings_wheel/tensorrt (fills ##TOKENS##).
(cd "${TEMPLATES}" && find tensorrt -name '*.py' -type f) | while read -r rel; do
  "${PY}" "${TRT_PYTHON_DIR}/scripts/process_wheel_template.py" \
    --src-dir "${TEMPLATES}" \
    --dst-dir "${WHL}" \
    --filepath "${rel}" \
    --trt-module tensorrt --trt-py-version "${TRT_VERSION}" \
    --cuda-version "${TRT_CUDA}" --trt-version "${TRT_SHORT}" \
    --trt-nvinfer-name nvinfer --trt-onnxparser-name nvonnxparser --plugin-disabled 0 \
    || { echo "ERROR: process_wheel_template.py failed on ${rel}" >&2; exit 1; }
done
if grep -rl '##[A-Z_]*##' "${WHL}/tensorrt"; then
  echo "ERROR: unfilled ##TOKEN## left in the files above" >&2
  exit 1
fi

cp "${MODULE}" "${WHL}/tensorrt/$(basename "${MODULE}")"
cp "${TEMPLATES}/LICENSE.txt" "${DIST_INFO}/LICENSE.txt"

{
  printf 'Metadata-Version: 2.1\n'
  printf 'Name: tensorrt\n'
  printf 'Version: %s\n' "${TRT_VERSION}"
  printf 'Summary: Unofficial cp3%s build of the TensorRT %s Python bindings (bindings-only)\n' "${PY_MINOR}" "${TRT_SHORT}"
  printf 'Home-page: https://github.com/AllenCell/biofile-segmentation\n'
  printf 'License: Apache-2.0 bindings; NVIDIA EULA for separately-provided libs\n'
  printf 'Requires-Python: >=3.%s,<3.%s\n' "${PY_MINOR}" "$((PY_MINOR + 1))"
  # Closed runtime libs come from NVIDIA's index: --extra-index-url https://pypi.nvidia.com
  printf 'Requires-Dist: tensorrt-cu13-libs==%s\n' "${TRT_VERSION}"
} > "${DIST_INFO}/METADATA"
{
  printf 'Wheel-Version: 1.0\n'
  printf 'Generator: bfs-wheel-builds\n'
  printf 'Root-Is-Purelib: false\n'
  printf 'Tag: %s\n' "${TAG}"
} > "${DIST_INFO}/WHEEL"

mkdir -p "${OUT_DIR}"
"${PY}" -m wheel pack "${WHL}" -d "${OUT_DIR}"
"${PY}" -m zipfile -l "${OUT_DIR}/tensorrt-${TRT_VERSION}-${TAG}.whl"
