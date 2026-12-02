"""Refuse PySide6 wheels that are not genuine free-threaded (cp314t) builds.

PySide6, PySide6-Essentials and shiboken6 publish only abi3 wheels, which a
free-threaded interpreter cannot load: Python.h rejects Py_LIMITED_API together
with Py_GIL_DISABLED, and the Windows abi3 build links python3.dll, which 3.14t
does not ship. A retagged abi3 wheel therefore installs and then fails on
import. pyside6_windows.ps1 and pyside6_linux.sh build with --limited-api=no and
run this gate over dist/ before anything is published:

    python pyside6_wheel_gate.py <dist_dir> <version> <platform_tag>

It requires exactly one shiboken6 and one PySide6_Essentials wheel (other
builds' wheels in the shared dist/ are ignored), each with the
WHEEL tag cp314-cp314t-<platform_tag>, every extension module carrying the
cp314t suffix and no abi3 file anywhere, and the LGPL licence text in the
.dist-info. The Windows script additionally checks every binary's import table
with dumpbin (python314t.dll, never python314.dll or python3.dll).
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

PYTHON_TAG = "cp314"
ABI_TAG = "cp314t"
# Wheel-name prefixes (PEP 427 normalises the dist names to these).
EXPECTED_DISTS = ("shiboken6", "pyside6_essentials")
PACKAGE_DIRS = ("shiboken6/", "PySide6/")
LICENCE_FILE = "LGPL-3.0-only.txt"


def extension_suffix(platform_tag: str) -> str:
    """Return the extension-module filename suffix a cp314t build must produce."""
    if platform_tag.startswith("win"):
        return f".{ABI_TAG}-{platform_tag}.pyd"
    if "x86_64" in platform_tag:
        return ".cpython-314t-x86_64-linux-gnu.so"
    raise ValueError(f"no known extension suffix for platform tag {platform_tag!r}")


def wheel_problems(path: Path, version: str, platform_tag: str) -> list[str]:
    """Return every reason ``path`` is not a genuine cp314t wheel (empty when it is)."""
    problems: list[str] = []
    dist = path.name.split("-", 1)[0].lower()
    expected_name = f"{dist}-{version}-{PYTHON_TAG}-{ABI_TAG}-{platform_tag}.whl"
    if path.name.lower() != expected_name:
        problems.append(f"filename is {path.name}, expected {expected_name}")

    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        wheel_meta = [n for n in names if n.endswith(".dist-info/WHEEL")]
        if len(wheel_meta) != 1:
            return [*problems, f"expected one .dist-info/WHEEL, found {wheel_meta}"]
        meta = zf.read(wheel_meta[0]).decode()

    tags = [line.split(":", 1)[1].strip() for line in meta.splitlines() if line.startswith("Tag:")]
    if tags != [f"{PYTHON_TAG}-{ABI_TAG}-{platform_tag}"]:
        problems.append(f"WHEEL tags are {tags}, expected ['{PYTHON_TAG}-{ABI_TAG}-{platform_tag}']")

    suffix = extension_suffix(platform_tag)
    modules = 0
    for name in names:
        base = name.rsplit("/", 1)[-1]
        if ".abi3." in base or base.endswith(".abi3.so") or base == "python3.dll":
            problems.append(f"limited-API (abi3) file: {name}")
        top_level = name.count("/") == 1 and name.startswith(PACKAGE_DIRS)
        # Windows: every .pyd. Linux: .so files directly in a package dir, except
        # the versioned shared libraries (libshiboken6/libpyside6 *.so.6.11).
        is_module = base.endswith(".pyd") or (top_level and base.endswith(".so") and not base.startswith("lib"))
        if not is_module:
            continue
        modules += 1
        if not base.endswith(suffix):
            problems.append(f"extension module without the {ABI_TAG} suffix {suffix}: {name}")
    if dist == "pyside6_essentials" and modules == 0:
        problems.append("no extension modules found")
    if not any(n.endswith(f".dist-info/licenses/{LICENCE_FILE}") for n in names):
        problems.append(f"{LICENCE_FILE} missing from .dist-info/licenses")
    return problems


def _pyside_wheels(dist_dir: Path) -> list[Path]:
    """The shiboken6/PySide6_Essentials wheels in ``dist_dir``; other builds share that directory."""
    return sorted(w for w in dist_dir.glob("*.whl") if w.name.split("-", 1)[0].lower() in EXPECTED_DISTS)


def check_dist(dist_dir: Path, version: str, platform_tag: str) -> list[str]:
    """Check that ``dist_dir`` holds exactly the expected wheels, each genuine cp314t."""
    wheels = _pyside_wheels(dist_dir)
    found = sorted(w.name.split("-", 1)[0].lower() for w in wheels)
    problems: list[str] = []
    if found != sorted(EXPECTED_DISTS):
        problems.append(f"expected wheels {sorted(EXPECTED_DISTS)} in {dist_dir}, found {found}")
    for wheel in wheels:
        problems.extend(f"{wheel.name}: {p}" for p in wheel_problems(wheel, version, platform_tag))
    return problems


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: pyside6_wheel_gate.py <dist_dir> <version> <platform_tag>", file=sys.stderr)
        return 2
    dist_dir, version, platform_tag = Path(argv[0]), argv[1], argv[2]
    problems = check_dist(dist_dir, version, platform_tag)
    for problem in problems:
        print(f"NOT cp314t: {problem}", file=sys.stderr)
    if not problems:
        for wheel in _pyside_wheels(dist_dir):
            print(f"ok  {wheel.name}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
