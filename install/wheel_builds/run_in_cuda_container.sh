#!/usr/bin/env bash
# Run one Linux wheel build inside the CUDA devel image, from Linux or WSL2.
#
#   install/wheel_builds/run_in_cuda_container.sh tensorrt_linux.sh
#   install/wheel_builds/run_in_cuda_container.sh torch_tensorrt_linux.sh
#   CUDA_IMAGE=quay.io/pypa/manylinux_2_34_x86_64 \
#     install/wheel_builds/run_in_cuda_container.sh pyside6_linux.sh
#
# CI calls exactly this, so a local build runs the same code as Actions. The
# repository is mounted read-only at /bfs; wheels land in DIST_DIR on the host
# (default <repo>/dist) and are chowned back to the calling user: to the in-container
# owner of the mounted repository, which is the calling user's uid as the container
# sees it. Under rootless podman (or rootless docker) that is root (0), not
# `id -u`: chowning to the host uid there lands the files on a sub-uid (100999)
# the runner cannot delete, and the next job's checkout fails.
#
# Environment: CONTAINER_ENGINE (docker, else podman), CUDA_IMAGE, DIST_DIR, plus
# the build script's own variables (see the header of each script), which are
# forwarded when set.
set -euo pipefail

SCRIPT="${1:?usage: run_in_cuda_container.sh <tensorrt_linux.sh|torch_tensorrt_linux.sh>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../.." && pwd)"
test -f "${HERE}/${SCRIPT}" || { echo "ERROR: no such build script: ${HERE}/${SCRIPT}" >&2; exit 1; }

CUDA_IMAGE="${CUDA_IMAGE:-nvidia/cuda:13.2.1-devel-ubuntu24.04}"
DIST_DIR="${DIST_DIR:-${REPO}/dist}"
mkdir -p "${DIST_DIR}"
DIST_DIR="$(cd "${DIST_DIR}" && pwd)"

ENGINE="${CONTAINER_ENGINE:-}"
if [ -z "${ENGINE}" ]; then
  if command -v docker >/dev/null; then ENGINE=docker
  elif command -v podman >/dev/null; then ENGINE=podman
  else echo "ERROR: neither docker nor podman is installed" >&2; exit 1
  fi
fi

env_args=()
for v in TRT_VERSION TRT_CUDA TRT_SRC_REF PYBIND11_REF SMOKE_TEST \
         TORCHTRT_VERSION TORCHTRT_TAG CU_VERSION PYBIND11_VERSION EXPECTED_LINUX_PLATFORM \
         PYSIDE_REF PYSIDE_COMMIT PYSIDE_VERSION QT_VERSION PYSIDE_MODULES BUILD_JOBS SKIP_SMOKE; do
  if [ -n "${!v:-}" ]; then env_args+=(-e "${v}"); fi
done

# :z relabels the mounts for SELinux hosts (a no-op elsewhere).
"${ENGINE}" run --rm \
  -v "${REPO}:/bfs:ro,z" \
  -v "${DIST_DIR}:/dist:z" \
  -e DIST_DIR=/dist -e WORK_DIR=/work \
  -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
  "${env_args[@]}" \
  "${CUDA_IMAGE}" \
  bash -c "bash /bfs/install/wheel_builds/${SCRIPT}; rc=\$?; \
owner=\$(stat -c %u:%g /bfs); \
case \"\${owner}\" in 65534:*|*:65534) owner=\"\${HOST_UID}:\${HOST_GID}\" ;; esac; \
chown -R \"\${owner}\" /dist; exit \$rc"

ls -la "${DIST_DIR}"
