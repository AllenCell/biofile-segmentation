"""Build BFS2 installer executables for Windows and Linux.

Reads version and metadata from pyproject.toml so you can regenerate
the installer whenever dependencies change:

    python install/build_installer.py

Options:
    --bundle-source     Include BFS2 source in the exe (larger but offline-capable)
    --output-dir DIR    Where to put the built exe (default: dist/)
    --clean             Remove build artifacts before building

Requires: pip install pyinstaller
"""

from __future__ import annotations

import argparse
import glob
import platform
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INSTALLER_DIR = Path(__file__).resolve().parent
# Icon, header logo and splash; regenerate with install/assets/make_brand_assets.py.
BRAND_DIR = INSTALLER_DIR / "assets"
IS_WINDOWS = platform.system() == "Windows"

# Windows version-resource identity. A PyInstaller exe has an EMPTY version block
# unless a --version-file is supplied, and "141 MB unsigned binary with no
# FileDescription/ProductName" is about the worst reputation profile a download can
# present to SmartScreen and Defender heuristics. These strings are what Explorer's
# Details tab and the SmartScreen prompt read back.
#
# COMPANY_NAME is cosmetic and independent of the signature: Windows shows the
# *certificate subject* as "Publisher" in the SmartScreen/UAC dialog. Keep it equal
# to the signing certificate's subject so the two agree -- the installer is signed
# with an individual identity, so this is the maintainer's name.
COMPANY_NAME = "Derek Thirstrup"
PRODUCT_NAME = "BFS2 (Bioimage Feature Suite 2)"
FILE_DESCRIPTION = "BFS2 Installer - Bioimage Feature Suite 2 setup"
COPYRIGHT_HOLDER = "Allen Institute for Cell Science"
COPYRIGHT_AUTHOR = "Derek Thirstrup"
# Pinned, not datetime.date.today().year: re-dispatching build-installer.yml for an
# already-released tag is a supported recovery path, and a build-time year would make
# that rebuild differ from the asset already attached to the release, with nothing in
# the log saying why. Extend the range like any other metadata; it must stay equal to
# the copyright line in LICENSE.
COPYRIGHT_YEARS = "2025-2026"


def read_version() -> str:
    """Extract version from pyproject.toml."""
    pyproject = REPO_ROOT / "pyproject.toml"
    content = pyproject.read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', content, re.MULTILINE)
    if match:
        return match.group(1)
    return "0.0.0"


def read_repo_url() -> str:
    """Extract repository URL from pyproject.toml or git remote."""
    # Try git remote first
    try:
        result = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except FileNotFoundError:
        pass

    # Fallback to pyproject.toml
    pyproject = REPO_ROOT / "pyproject.toml"
    content = pyproject.read_text(encoding="utf-8")
    match = re.search(r'Repository\s*=\s*"([^"]+)"', content)
    if match:
        return match.group(1)
    return "https://github.com/AllenCell/biofile-segmentation.git"


def patch_installer_constants(version: str, repo_url: str, branch: str) -> str:
    """Read installer source and patch in current version/repo info."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    base_deps = pyproject["project"].get("dependencies", [])
    optional_deps = pyproject["project"].get("optional-dependencies", {})
    override_deps = pyproject.get("tool", {}).get("uv", {}).get("override-dependencies", [])
    source = (INSTALLER_DIR / "bfs2_installer.py").read_text(encoding="utf-8")
    source = source.replace('BFS2_VERSION = "__VERSION__"', f'BFS2_VERSION = "{version}"')
    source = re.sub(
        r'BFS2_REPO_URL = "[^"]*"',
        f'BFS2_REPO_URL = "{repo_url}"',
        source,
    )
    source = re.sub(
        r'BFS2_BRANCH = "[^"]*"',
        f'BFS2_BRANCH = "{branch}"',
        source,
    )
    source = re.sub(
        r"BFS2_BASE_DEPS = \[.*\]  # __BASE_DEPS__",
        f"BFS2_BASE_DEPS = {repr(base_deps)}",
        source,
    )
    source = re.sub(
        r"BFS2_OPTIONAL_DEPS = \{.*\}  # __OPTIONAL_DEPS__",
        f"BFS2_OPTIONAL_DEPS = {repr(optional_deps)}",
        source,
    )
    # The installer resolves its dependency list in the install directory, which
    # has no pyproject.toml, so uv never reads [tool.uv] override-dependencies
    # there. Carry it into the bundle so the licensing override still applies.
    source = re.sub(
        r"BFS2_OVERRIDE_DEPS = \[.*\]  # __OVERRIDE_DEPS__",
        f"BFS2_OVERRIDE_DEPS = {repr(override_deps)}",
        source,
    )
    return source


def parse_version_tuple(version: str) -> tuple[int, int, int, int]:
    """Coerce a PEP 440 version into the 4 x 16-bit integers a VS_FIXEDFILEINFO needs.

    The Windows version resource has no room for pre-release/dev suffixes, so
    "2.32.0rc1" and "2.32.0" both render as (2, 32, 0, 0). Missing components pad
    with zeros; every field is clamped to 0-65535 because the resource compiler
    silently truncates anything wider.

    A leading "v" and a PEP 440 epoch ("1!2.32.0") are stripped rather than parsed as
    release components -- otherwise "v2.32.0" yields (0, 0, 0, 0) and the exe reports a
    version that is not the one built.
    """
    version = version.strip().lstrip("vV")
    version = version.split("!", 1)[-1]
    numeric = re.match(r"\d+(?:\.\d+)*", version)
    parts = [int(p) for p in numeric.group(0).split(".")] if numeric else []
    parts = (parts + [0, 0, 0, 0])[:4]
    clamped = [max(0, min(p, 0xFFFF)) for p in parts]
    return (clamped[0], clamped[1], clamped[2], clamped[3])


def render_version_resource(version: str, exe_name: str, *, years: str | None = None) -> str:
    """Render the PyInstaller VSVersionInfo source for the installer exe."""
    vers = parse_version_tuple(version)
    years = years or COPYRIGHT_YEARS
    copyright_text = f"Copyright (c) {years} {COPYRIGHT_HOLDER}. Author: {COPYRIGHT_AUTHOR}."
    fields = [
        ("CompanyName", COMPANY_NAME),
        ("FileDescription", FILE_DESCRIPTION),
        ("FileVersion", version),
        ("InternalName", "BFS2-Installer"),
        ("LegalCopyright", copyright_text),
        ("OriginalFilename", exe_name),
        ("ProductName", PRODUCT_NAME),
        ("ProductVersion", version),
    ]
    struct_lines = "\n".join(f"          StringStruct({k!r}, {v!r})," for k, v in fields)
    # OS=0x40004 is VOS_NT_WINDOWS32; fileType=0x1 is VFT_APP. The 040904B0
    # StringTable key and the matching [1033, 1200] Translation are US English /
    # Unicode -- Explorer ignores a StringTable whose langid the VarFileInfo does
    # not also declare, which is the usual way a populated block still reads blank.
    return f"""\
# Auto-generated by build_installer.py - do not edit
VSVersionInfo(
  ffi=FixedFileInfo(
    filevers={vers},
    prodvers={vers},
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0),
  ),
  kids=[
    StringFileInfo([
      StringTable(
        '040904B0',
        [
{struct_lines}
        ],
      ),
    ]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])]),
  ],
)
"""


def write_version_file(version: str, exe_name: str, build_dir: Path) -> Path:
    """Write the version resource next to the spec and return its path."""
    version_file = build_dir / "bfs2_installer_version.txt"
    version_file.write_text(render_version_resource(version, exe_name), encoding="utf-8")
    return version_file


def build_spec(
    *,
    bundle_source: bool = False,
    version: str,
    patched_source: str,
) -> Path:
    """Generate a PyInstaller .spec file and return its path."""
    # Write patched installer to a temp location for PyInstaller
    build_dir = REPO_ROOT / "build" / "installer_build"
    build_dir.mkdir(parents=True, exist_ok=True)
    patched_file = build_dir / "bfs2_installer.py"
    # UTF-8 explicitly, both here and for the spec below: PyInstaller loads each
    # with `compile(f.read(), ...)` on raw bytes, which PEP 263 decodes as UTF-8.
    # Writing with the platform default puts a cp1252 Windows runner one em dash
    # away from a SyntaxError at build time -- and bfs2_installer.py carries 149
    # non-ASCII runs, including arrows that cp1252 cannot encode at all.
    patched_file.write_text(patched_source, encoding="utf-8")

    # Collect data files
    datas = []
    if bundle_source:
        wheel_path = build_bundled_wheel()
        datas.append((str(wheel_path), "bundled_wheels"))

        # Bundle prebuilt dependency wheels staged by CI (e.g. mahotas for the
        # Windows cp313/cp314 ABIs PyPI doesn't ship), so the install needs
        # neither a C++ compiler nor network access to the wheel-release host.
        # The installer-build workflow downloads them into prebuilt_wheels/ with
        # an authenticated token; absent (local dev), bundling is skipped and the
        # installer falls back to its runtime download.
        prebuilt_dir = INSTALLER_DIR / "prebuilt_wheels"
        if prebuilt_dir.is_dir():
            for whl in sorted(prebuilt_dir.glob("*.whl")):
                datas.append((str(whl), "bundled_wheels"))

        # Bundle key source files for offline install. Paths are REPO_ROOT-relative and
        # the `exists()` guard below skips anything missing, so a stale entry is silently
        # inert rather than a build error — "requirements.txt" and "requirements-cp3.txt"
        # sat here long after both moved under install/requirements/ and were never
        # bundled. The installer resolves dependencies from pyproject.toml and its own
        # CP3_PACKAGES constant, so neither was needed.
        bundle_items = [
            "pyproject.toml",
            "README.md",
            "LICENSE",
            "bfs2/",
            "BFS.py",
        ]
        for item in bundle_items:
            src = REPO_ROOT / item
            if src.exists():
                datas.append((str(src), "bfs2_source"))

    # The GUI's header logo is needed on every platform the GUI runs on; the .ico
    # is copied into the install for the Windows Desktop/Start Menu shortcuts.
    datas.append((str(BRAND_DIR / "bfs2_logo_64.png"), "brand"))
    if IS_WINDOWS:
        datas.append((str(BRAND_DIR / "bfs2.ico"), "brand"))

    datas_str = repr(datas)

    exe_name = f"BFS2-v{version}-Installer"
    if IS_WINDOWS:
        exe_name += ".exe"

    # A version resource is a Windows PE concept; PyInstaller ignores `version=`
    # on Linux, so only emit it where it means something.
    version_kwarg = ""
    # Windows-only branding. The icon is what Explorer, the taskbar and the
    # download bar show; the default PyInstaller icon reads as "unknown tool".
    # The splash covers the several seconds the one-file exe spends unpacking
    # ~140 MB before any Python runs -- without it a double-click looks dead.
    # hide-early hides the console the bootloader was given, but only when the
    # exe OWNS it (double-clicked from Explorer): run from a terminal for
    # --no-gui, the console is the terminal's and stays visible.
    windows_kwargs = ""
    splash_block = ""
    splash_toc = ""
    if IS_WINDOWS:
        version_file = write_version_file(version, exe_name, build_dir)
        version_kwarg = f"\n    version=r'{version_file.as_posix()}',"
        windows_kwargs = f"\n    icon=r'{(BRAND_DIR / 'bfs2.ico').as_posix()}',\n    hide_console='hide-early',"
        splash_block = f"""
splash = Splash(
    r'{(BRAND_DIR / "splash.png").as_posix()}',
    binaries=a.binaries,
    datas=a.datas,
    text_pos=(48, 300),
    text_size=10,
    text_font='Segoe UI',
    text_color='#94A3B8',
    text_default='Preparing installer...',
    always_on_top=False,
)
"""
        splash_toc = "\n    splash,\n    splash.binaries,"

    spec_content = f"""\
# Auto-generated by build_installer.py - do not edit
# BFS2 version: {version}

import sys
import os

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None

# The frozen EXE has no CA store of its own, so the installer's fork-wheel
# downloads (urllib) fail TLS verification unless a bundle is shipped. Bundle
# certifi's cacert.pem into _MEI and make certifi + truststore importable — the
# installer imports both lazily in a try/except, which static analysis misses.
_ca_datas = collect_data_files('certifi')
_ca_hidden = ['certifi'] + collect_submodules('truststore')

a = Analysis(
    [r'{patched_file.as_posix()}'],
    pathex=[r'{REPO_ROOT.as_posix()}'],
    binaries=[],
    datas={datas_str} + _ca_datas,
    hiddenimports=['tkinter', 'tkinter.ttk', 'tkinter.scrolledtext', 'tkinter.filedialog', 'tkinter.messagebox'] + _ca_hidden,
    hookspath=[],
    hooksconfig={{}},
    runtime_hooks=[],
    excludes=['numpy', 'pandas', 'scipy', 'cellpose', 'torch', 'cupy', 'napari', 'streamlit'],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)
{splash_block}
exe = EXE(
    pyz,
    a.scripts,{splash_toc}
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='{exe_name}',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    # UPX packing is a first-order heuristic for Defender/SmartScreen: a packed
    # entry point is what most commodity malware looks like, and it saves little
    # on an exe that is already mostly compressed wheels. It also invalidates the
    # PE checksum that Authenticode signing writes. Leave it off.
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,{version_kwarg}{windows_kwargs}
)
"""
    spec_path = build_dir / "bfs2_installer.spec"
    spec_path.write_text(spec_content, encoding="utf-8")
    return spec_path


def build_bundled_wheel() -> Path:
    """Build a wheel that the installer can install without reading pyproject.toml."""
    wheel_dir = REPO_ROOT / "build" / "installer_build" / "bundled_wheels"
    if wheel_dir.exists():
        shutil.rmtree(wheel_dir)
    wheel_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "pip",
        "wheel",
        "--no-deps",
        "--no-build-isolation",
        "--wheel-dir",
        str(wheel_dir),
        str(REPO_ROOT),
    ]
    result = subprocess.run(cmd, cwd=REPO_ROOT, timeout=1800, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Wheel build failed (exit {result.returncode}):\nstdout: {result.stdout}\nstderr: {result.stderr}"
        )

    wheels = sorted(glob.glob(str(wheel_dir / "bfs2-*.whl")))
    if not wheels:
        raise RuntimeError(f"No BFS2 wheel found in {wheel_dir}")
    return Path(wheels[-1])


def main():
    parser = argparse.ArgumentParser(description="Build BFS2 installer executable")
    parser.add_argument(
        "--bundle-source",
        action="store_true",
        help="Include BFS2 source code in the installer (for offline install)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "dist"),
        help="Output directory for the built executable",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Clean build artifacts before building",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="Git tag to embed in the installer for clone fallback (e.g., v2.6.0). "
        "Defaults to 'v{version}' derived from pyproject.toml.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()

    # Read project metadata from pyproject.toml
    version = read_version()
    repo_url = read_repo_url()
    tag = args.tag.strip() if args.tag else None
    tag = tag or f"v{version}"
    print(f"Building BFS2 installer v{version}")
    print(f"  Repository: {repo_url}")
    print(f"  Branch/tag: {tag}")
    print(f"  Platform:   {platform.system()} {platform.machine()}")
    print(f"  Bundle src: {args.bundle_source}")
    print(f"  Output:     {output_dir}")

    # Clean if requested
    if args.clean:
        for d in [REPO_ROOT / "build" / "installer_build", output_dir]:
            if d.exists():
                print(f"  Cleaning {d}...")
                shutil.rmtree(d)

    # Patch version into installer source
    patched_source = patch_installer_constants(version, repo_url, tag)

    # Generate spec file
    spec_path = build_spec(
        bundle_source=args.bundle_source,
        version=version,
        patched_source=patched_source,
    )
    print(f"  Spec file: {spec_path}")

    # Check PyInstaller is available
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print("\nERROR: PyInstaller not installed. Install it with:")
        print("  pip install pyinstaller")
        sys.exit(1)

    # Run PyInstaller
    print("\nRunning PyInstaller...")
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        str(spec_path),
        "--distpath",
        str(output_dir),
        "--workpath",
        str(REPO_ROOT / "build" / "installer_build" / "work"),
        "--noconfirm",
    ]
    try:
        result = subprocess.run(cmd, cwd=REPO_ROOT, timeout=3600)
    except subprocess.TimeoutExpired:
        print("\nERROR: PyInstaller timed out after 1 hour")
        sys.exit(1)

    if result.returncode != 0:
        print(f"\nERROR: PyInstaller failed (exit {result.returncode})")
        sys.exit(1)

    # Find the output
    exe_name = f"BFS2-v{version}-Installer.exe" if IS_WINDOWS else f"BFS2-v{version}-Installer"
    exe_path = output_dir / exe_name
    if exe_path.exists():
        size_mb = exe_path.stat().st_size / (1024 * 1024)
        print("\nBuild successful!")
        print(f"  Executable: {exe_path}")
        print(f"  Size:       {size_mb:.1f} MB")
    else:
        print(f"\nWARNING: Expected output not found at {exe_path}")
        print(f"  Check {output_dir} for the built file")


if __name__ == "__main__":
    main()
