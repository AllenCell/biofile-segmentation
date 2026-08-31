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
IS_WINDOWS = platform.system() == "Windows"


def read_version() -> str:
    """Extract version from pyproject.toml."""
    pyproject = REPO_ROOT / "pyproject.toml"
    content = pyproject.read_text()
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
    content = pyproject.read_text()
    match = re.search(r'Repository\s*=\s*"([^"]+)"', content)
    if match:
        return match.group(1)
    return "https://github.com/AllenCell/biofile-segmentation.git"


def patch_installer_constants(version: str, repo_url: str, branch: str) -> str:
    """Read installer source and patch in current version/repo info."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    base_deps = pyproject["project"].get("dependencies", [])
    optional_deps = pyproject["project"].get("optional-dependencies", {})
    override_deps = pyproject.get("tool", {}).get("uv", {}).get("override-dependencies", [])
    source = (INSTALLER_DIR / "bfs2_installer.py").read_text()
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
    patched_file.write_text(patched_source)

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

    datas_str = repr(datas)

    exe_name = f"BFS2-v{version}-Installer"
    if IS_WINDOWS:
        exe_name += ".exe"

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

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='{exe_name}',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
"""
    spec_path = build_dir / "bfs2_installer.spec"
    spec_path.write_text(spec_content)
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
