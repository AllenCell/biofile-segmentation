#!/usr/bin/env bash
# Build GENUINE cp314t shiboken6 + PySide6_Essentials wheels (manylinux_2_34_x86_64).
#
# The Linux half of pyside6_windows.ps1 (see its header for why a retag cannot
# work). Runs inside quay.io/pypa/manylinux_2_34_x86_64 (glibc 2.34, AlmaLinux 9,
# the same baseline as Qt's RHEL 9 binaries) through run_in_cuda_container.sh:
#
#   CUDA_IMAGE=quay.io/pypa/manylinux_2_34_x86_64 \
#     install/wheel_builds/run_in_cuda_container.sh pyside6_linux.sh
#
# Linux's free-threaded pyconfig.h defines Py_GIL_DISABLED itself, so no compiler
# override is needed here. The image's own /opt/python/cp314-cp314t is a static
# build, and setup.py refuses to run without a libpython3.14t.so, so the build
# uses uv's python-build-standalone 3.14t (shared libpython, glibc 2.17 baseline).
# Linux extension modules do not link libpython, so the wheels load in either. The wheels bundle Qt with an rpath (--standalone), so
# auditwheel repair is not run over them; create_wheels.py tags them with the
# container's glibc.
#
# Environment: PYSIDE_REF, PYSIDE_COMMIT, PYSIDE_VERSION, QT_VERSION,
# PYSIDE_MODULES, BUILD_JOBS, SKIP_SMOKE=1, DIST_DIR, WORK_DIR.
set -euo pipefail

PYSIDE_REF="${PYSIDE_REF:-v6.12.0}"
PYSIDE_COMMIT="${PYSIDE_COMMIT:-f50facb83fc3dc5f3240c854668c7a6dd93871b2}"
PYSIDE_VERSION="${PYSIDE_VERSION:-6.12.0}"
QT_VERSION="${QT_VERSION:-6.12.0}"
PYSIDE_MODULES="${PYSIDE_MODULES:-Core,Gui,Widgets,Svg,SvgWidgets,OpenGL,OpenGLWidgets,Test}"
BUILD_JOBS="${BUILD_JOBS:-$(nproc)}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIST_DIR="${DIST_DIR:-${HERE}/../../dist}"
WORK_DIR="${WORK_DIR:-/tmp/p6}"
# aqtinstall 3.3.0 (PyPI) predates Qt 6.11's repository layout; pin upstream master.
AQT_SOURCE="git+https://github.com/miurahr/aqtinstall@076e1659807d0b362a3ed684d54c2e9c775eb9c7"
PY7ZR_VERSION="1.1.3"
LIBCLANG_FILE="libclang-release_22.1.8-based-linux-Rhel9.6-gcc11.4-x86_64.7z"
LIBCLANG_SHA256="6c9929becccf32d88f788899da7dd4edd42371ad95e2990d9b84e8f480feabfc"
NAPARI_VERSION="0.10.0"
PLATFORM_TAG="manylinux_2_34_x86_64"
UV_VERSION="0.11.16"
HOST_PY=/opt/python/cp312-cp312/bin/python

test -x "${HOST_PY}" || { echo "ERROR: ${HOST_PY} not found; run inside quay.io/pypa/manylinux_2_34_x86_64" >&2; exit 1; }
mkdir -p "${WORK_DIR}" "${DIST_DIR}"

# Headers and link-time libraries Qt's prebuilt libraries need (GL/EGL, fonts,
# xkbcommon, dbus, glib). The runtime-only xcb libraries are not needed to build.
dnf install -y git mesa-libGL-devel mesa-libEGL-devel libglvnd-devel libxkbcommon-devel \
  fontconfig-devel freetype-devel dbus-libs glib2 krb5-libs

# Tools that run on a GIL interpreter: aqtinstall (verifies each Qt archive
# against Qt's published hashes), py7zr for the libclang archive, and uv.
"${HOST_PY}" -m venv "${WORK_DIR}/tools"
"${WORK_DIR}/tools/bin/pip" install -q "aqtinstall @ ${AQT_SOURCE}" "py7zr==${PY7ZR_VERSION}" "uv==${UV_VERSION}"
"${WORK_DIR}/tools/bin/uv" python install 3.14t
PY="$("${WORK_DIR}/tools/bin/uv" python find --managed-python 3.14t)"
"${PY}" -c "import sysconfig, sys; sys.exit(sysconfig.get_config_var('Py_GIL_DISABLED') != 1)" \
  || { echo "ERROR: ${PY} is not free-threaded" >&2; exit 1; }

QT_ROOT="${WORK_DIR}/Qt"
QTPATHS="${QT_ROOT}/${QT_VERSION}/gcc_64/bin/qtpaths"
if [ ! -x "${QTPATHS}" ]; then
  "${WORK_DIR}/tools/bin/aqt" install-qt linux desktop "${QT_VERSION}" linux_gcc_64 --outputdir "${QT_ROOT}"
fi
for lib in libQt6Core.so.6 libQt6Svg.so.6 libQt6OpenGLWidgets.so.6 libQt6Test.so.6; do
  test -e "${QT_ROOT}/${QT_VERSION}/gcc_64/lib/${lib}" || { echo "ERROR: Qt SDK is missing ${lib}" >&2; exit 1; }
done

CLANG_DIR="${WORK_DIR}/libclang"
if [ ! -e "${CLANG_DIR}/lib/libclang.so" ]; then
  curl -L --fail --retry 3 -o "${WORK_DIR}/${LIBCLANG_FILE}" \
    "https://download.qt.io/development_releases/prebuilt/libclang/${LIBCLANG_FILE}"
  echo "${LIBCLANG_SHA256}  ${WORK_DIR}/${LIBCLANG_FILE}" | sha256sum -c -
  "${WORK_DIR}/tools/bin/py7zr" x "${WORK_DIR}/${LIBCLANG_FILE}" "${WORK_DIR}"
fi
export LLVM_INSTALL_DIR="${CLANG_DIR}" CLANG_INSTALL_DIR="${CLANG_DIR}"

SRC="${WORK_DIR}/src"
rm -rf "${SRC}"
git clone --depth 1 --branch "${PYSIDE_REF}" https://code.qt.io/pyside/pyside-setup "${SRC}"
HEAD="$(git -C "${SRC}" rev-parse HEAD)"
if [ "${HEAD}" != "${PYSIDE_COMMIT}" ]; then
  echo "ERROR: pyside-setup ${PYSIDE_REF} is ${HEAD}, expected ${PYSIDE_COMMIT}. Refusing a moved tag." >&2
  exit 1
fi
git -C "${SRC}" apply --verbose "${HERE}/pyside6_cp314t.patch"

VENV="${WORK_DIR}/ft"
rm -rf "${VENV}"
"${PY}" -m venv "${VENV}"
# pyside-setup's own requirements.txt pins, minus mypy (only its .pyi check uses it).
"${VENV}/bin/pip" install -q "setuptools==78.1.0" "packaging==24.2" "build==1.2.2.post1" "wheel==0.46.3" \
  "distro==1.9.0" "patchelf==0.17.2" "numpy==2.4.6" "cmake==3.31.10" "ninja==1.13.0"
export PATH="${VENV}/bin:${PATH}"

cd "${SRC}"
"${VENV}/bin/python" setup.py build --qtpaths="${QTPATHS}" --limited-api=no --standalone \
  --parallel="${BUILD_JOBS}" --ignore-git --skip-docs --skip-mypy-test \
  --module-subset="${PYSIDE_MODULES}"
mapfile -t BUILD_DIRS < <(find "${SRC}/build" -mindepth 2 -maxdepth 2 -type d -name package_for_wheels -printf '%h\n')
[ "${#BUILD_DIRS[@]}" = 1 ] || { echo "ERROR: expected one build/*/package_for_wheels, found ${#BUILD_DIRS[@]}" >&2; exit 1; }
rm -rf "${SRC}/dist"
"${VENV}/bin/python" create_wheels.py --build-dir "${BUILD_DIRS[0]}" --no-examples
for whl in "${SRC}"/dist/shiboken6-*.whl "${SRC}"/dist/pyside6_essentials-*.whl; do
  cp "${whl}" "${DIST_DIR}/"
done

"${VENV}/bin/python" "${HERE}/pyside6_wheel_gate.py" "${DIST_DIR}" "${PYSIDE_VERSION}" "${PLATFORM_TAG}"

if [ "${SKIP_SMOKE:-0}" != 1 ]; then
  # napari needs an OpenGL context, which Qt's offscreen plugin cannot create, so
  # the smoke test runs the xcb plugin under Xvfb with Mesa's software GL. These
  # are the runtime libraries the xcb plugin loads (Qt >= 6.5 needs xcb-cursor).
  dnf install -y xorg-x11-server-Xvfb mesa-dri-drivers mesa-libGL mesa-libEGL libxkbcommon \
    libxkbcommon-x11 fontconfig freetype xcb-util-wm xcb-util-image xcb-util-keysyms \
    xcb-util-renderutil xcb-util-cursor libXrender
  SMOKE="${WORK_DIR}/smoke"
  rm -rf "${SMOKE}"
  "${PY}" -m venv "${SMOKE}"
  "${SMOKE}/bin/pip" install -q "${DIST_DIR}"/shiboken6-*.whl "${DIST_DIR}"/pyside6_essentials-*.whl "napari==${NAPARI_VERSION}"
  QT_QPA_PLATFORM=xcb xvfb-run -a -s "-screen 0 1280x1024x24" \
    "${SMOKE}/bin/python" -X faulthandler "${HERE}/pyside6_smoke.py" "${PYSIDE_VERSION}"
fi

sha256sum "${DIST_DIR}"/shiboken6-*.whl "${DIST_DIR}"/pyside6_essentials-*.whl
