#!/usr/bin/env bash
# Build the cp314t (free-threaded) google-crc32c wheel WITH its C extension.
#
# PyPI ships google-crc32c wheels for cp310-cp315 (GIL) only. Without one, uv
# source-builds the sdist, which does not bundle Google's crc32c C library, so
# setup.py quietly falls back to a pure-Python implementation (~10 MB/s against
# ~12 GB/s; zarr uses it for every sharded-store index). Here the C library is
# built from the official google/crc32c tag that the upstream wheels pin (1.1.2,
# the submodule commit in googleapis/python-crc32c), and the extension is built
# against it with CRC32C_PURE_PYTHON=0, so a failed C build is an error rather
# than a silent pure-Python wheel. Sources are unmodified.
#
# Runs on Linux (gcc, auditwheel bundles libcrc32c) and on Windows under Git
# Bash with MSVC (setup.py copies crc32c.dll into the package itself).
#
# Environment (defaults match FREETHREADED_WHEELS in install/bfs2_installer.py):
#   CRC32C_PY_VERSION  1.9.0     google-crc32c (PyPI sdist) to build
#   CRC32C_REF         1.1.2     google/crc32c tag holding the C library
#   CRC32C_COMMIT      02e65f4…  commit that tag must resolve to
#   LINUX_PLAT         manylinux_2_39_x86_64  auditwheel target
#   DIST_DIR           ./dist    where the wheel is written
#   WORK_DIR           $RUNNER_TEMP or /tmp/crc32c-build
set -euxo pipefail

CRC32C_PY_VERSION="${CRC32C_PY_VERSION:-1.9.0}"
CRC32C_REF="${CRC32C_REF:-1.1.2}"
CRC32C_COMMIT="${CRC32C_COMMIT:-02e65f4fd3065d27b2e29324800ca6d04df16126}"
LINUX_PLAT="${LINUX_PLAT:-manylinux_2_39_x86_64}"
DIST_DIR="${DIST_DIR:-$PWD/dist}"
WORK="${WORK_DIR:-${RUNNER_TEMP:-/tmp}/crc32c-build}"

case "$(uname -s)" in
  MINGW* | MSYS* | CYGWIN*) WINDOWS=1; BIN=Scripts; EXE=.exe ;;
  *) WINDOWS=0; BIN=bin; EXE= ;;
esac

rm -rf "$WORK" && mkdir -p "$WORK" "$DIST_DIR"
SRC="$WORK/crc32c"
PREFIX="$WORK/prefix"

git clone --depth 1 --branch "$CRC32C_REF" https://github.com/google/crc32c "$SRC"
ACTUAL="$(git -C "$SRC" rev-parse HEAD)"
if [ "$ACTUAL" != "$CRC32C_COMMIT" ]; then
  echo "ERROR: google/crc32c tag $CRC32C_REF is $ACTUAL, expected $CRC32C_COMMIT. Refusing a moved tag." >&2
  exit 1
fi

# 1.1.2 declares cmake_minimum_required(3.1), which CMake 4 refuses without the
# policy floor. Tests/benchmarks/glog need submodules the wheel does not use.
# CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS: 1.1.2 has no __declspec exports, so MSVC
# builds crc32c.dll with NO import library and the extension link fails with
# LNK1181 'crc32c.lib'. Upstream's own scripts/windows/build.bat sets the same
# flag; it has no effect on Linux.
cmake -S "$SRC" -B "$WORK/build" -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_BUILD_TYPE=Release \
  -DCRC32C_BUILD_TESTS=0 -DCRC32C_BUILD_BENCHMARKS=0 -DCRC32C_USE_GLOG=0 -DBUILD_SHARED_LIBS=yes \
  -DCMAKE_WINDOWS_EXPORT_ALL_SYMBOLS=yes -DCMAKE_INSTALL_PREFIX="$PREFIX"
cmake --build "$WORK/build" --config Release --parallel
cmake --install "$WORK/build" --config Release

uv venv --python cpython-3.14t "$WORK/bvenv"
PY="$WORK/bvenv/$BIN/python$EXE"
"$PY" -c "import sysconfig; assert sysconfig.get_config_var('Py_GIL_DISABLED') == 1, 'not a free-threaded interpreter'"
uv pip install --python "$PY" pip "setuptools>=77" wheel
mkdir -p "$WORK/raw"
CRC32C_PURE_PYTHON=0 CRC32C_INSTALL_PREFIX="$PREFIX" \
  "$PY" -m pip wheel "google-crc32c==${CRC32C_PY_VERSION}" --no-deps --no-binary google-crc32c -w "$WORK/raw"

# Check and smoke-test THIS build's wheel in its own directory: DIST_DIR can hold
# wheels from earlier runs, which a glob there would install alongside it.
OUT="$WORK/out"
mkdir -p "$OUT"
if [ "$WINDOWS" = 1 ]; then
  cp "$WORK"/raw/*.whl "$OUT"/
else
  uv pip install --python "$PY" auditwheel patchelf
  PATH="$WORK/bvenv/bin:$PATH" "$PY" -m auditwheel repair "$WORK"/raw/*.whl --plat "$LINUX_PLAT" -w "$OUT"
fi
built=("$OUT"/google_crc32c-"${CRC32C_PY_VERSION}"-*.whl)
if [ "${#built[@]}" -ne 1 ] || [ ! -f "${built[0]}" ]; then
  echo "ERROR: expected exactly one google_crc32c-${CRC32C_PY_VERSION} wheel in $OUT" >&2
  exit 1
fi

for whl in "${built[@]}"; do
  case "$(basename "$whl")" in
    *-cp314-cp314t-*) echo "  cp314t: $(basename "$whl")" ;;
    *) echo "ERROR: not a cp314t wheel: $(basename "$whl")" >&2; exit 1 ;;
  esac
done

# Smoke: a fresh 3.14t venv must load the C extension, not the fallback.
uv venv --python cpython-3.14t "$WORK/smoke"
SMOKE="$WORK/smoke/$BIN/python$EXE"
uv pip install --python "$SMOKE" "${built[0]}"
(cd "$WORK" && "$SMOKE" -I -W ignore::RuntimeWarning -c "
import google_crc32c as g
assert g.implementation == 'c', f'C extension did not load: implementation={g.implementation!r}'
assert g.value(b'123456789') == 0xE3069283, 'wrong CRC32C check value'
print('google_crc32c', g.implementation, 'ok')
")
cp "${built[0]}" "$DIST_DIR"/
sha256sum "$DIST_DIR/$(basename "${built[0]}")"
