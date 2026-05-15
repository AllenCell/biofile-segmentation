#!/usr/bin/env python3
"""
Sync conda/pip environments between local and remote workstations.

Usage:
    python sync_env.py                    # Show differences
    python sync_env.py --sync-local       # Update local to match remote
    python sync_env.py --sync-remote      # Update remote to match local
    python sync_env.py --generate-local   # Generate pip install command for local
    python sync_env.py --generate-remote  # Generate pip install command for remote
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path


def parse_pip_freeze(filepath: Path) -> dict[str, str]:
    """Parse a pip freeze output file into a package->version dict."""
    packages = {}
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            # Skip header lines and empty lines
            if not line or "pip freeze" in line.lower():
                continue
            # Remove line numbers if present (format: "    1→package==version")
            if "→" in line:
                line = line.split("→", 1)[1].strip()
            # Parse package==version
            match = re.match(r"^([a-zA-Z0-9_\-\.]+)==(.+)$", line)
            if match:
                pkg_name = match.group(1).lower()  # Normalize to lowercase
                version = match.group(2)
                packages[pkg_name] = version
    return packages


def compare_environments(local_pkgs: dict, remote_pkgs: dict) -> tuple[dict, dict, dict]:
    """Compare two package dicts and return differences."""
    local_only = {}
    remote_only = {}
    version_diff = {}

    all_packages = set(local_pkgs.keys()) | set(remote_pkgs.keys())

    for pkg in sorted(all_packages):
        local_ver = local_pkgs.get(pkg)
        remote_ver = remote_pkgs.get(pkg)

        if local_ver and not remote_ver:
            local_only[pkg] = local_ver
        elif remote_ver and not local_ver:
            remote_only[pkg] = remote_ver
        elif local_ver != remote_ver:
            version_diff[pkg] = (local_ver, remote_ver)

    return local_only, remote_only, version_diff


def print_diff_report(local_only: dict, remote_only: dict, version_diff: dict):
    """Print a human-readable diff report."""
    print("=" * 70)
    print("ENVIRONMENT COMPARISON REPORT")
    print("=" * 70)

    if version_diff:
        print(f"\n{'VERSION DIFFERENCES':^70}")
        print("-" * 70)
        print(f"{'Package':<35} {'Local':<15} {'Remote':<15}")
        print("-" * 70)
        for pkg, (local_ver, remote_ver) in sorted(version_diff.items()):
            print(f"{pkg:<35} {local_ver:<15} {remote_ver:<15}")
        print(f"\nTotal: {len(version_diff)} packages with different versions")

    if local_only:
        print(f"\n{'PACKAGES ONLY IN LOCAL':^70}")
        print("-" * 70)
        for pkg, ver in sorted(local_only.items()):
            print(f"  {pkg}=={ver}")
        print(f"\nTotal: {len(local_only)} packages only in local")

    if remote_only:
        print(f"\n{'PACKAGES ONLY IN REMOTE':^70}")
        print("-" * 70)
        for pkg, ver in sorted(remote_only.items()):
            print(f"  {pkg}=={ver}")
        print(f"\nTotal: {len(remote_only)} packages only in remote")

    if not (version_diff or local_only or remote_only):
        print("\nEnvironments are in sync!")


def generate_install_command(packages: dict[str, str], target: str) -> str:
    """Generate pip install command for the given packages."""
    if not packages:
        return f"# No packages to install for {target}"

    # Separate torch packages (need special index)
    torch_pkgs = []
    regular_pkgs = []

    for pkg, ver in sorted(packages.items()):
        if "+cu" in ver:  # CUDA packages
            torch_pkgs.append(f"{pkg}=={ver}")
        else:
            regular_pkgs.append(f"{pkg}=={ver}")

    commands = []
    if regular_pkgs:
        # Split into chunks to avoid command line length limits
        chunk_size = 20
        for i in range(0, len(regular_pkgs), chunk_size):
            chunk = regular_pkgs[i : i + chunk_size]
            commands.append(f"pip install {' '.join(chunk)}")

    if torch_pkgs:
        commands.append(
            f"pip install {' '.join(torch_pkgs)} --index-url https://download.pytorch.org/whl/cu130"
        )

    return "\n".join(commands)


def sync_to_target(
    version_diff: dict, only_in_target: dict, target_name: str, dry_run: bool = True
):
    """Generate or execute sync commands."""
    packages_to_install = {}

    # Add packages that need version updates
    for pkg, versions in version_diff.items():
        if target_name == "local":
            packages_to_install[pkg] = versions[1]  # remote version
        else:
            packages_to_install[pkg] = versions[0]  # local version

    # Add packages that only exist in the source
    packages_to_install.update(only_in_target)

    if not packages_to_install:
        print(f"No updates needed for {target_name}")
        return

    print(f"\n{'=' * 70}")
    print(f"SYNC TO {target_name.upper()}")
    print("=" * 70)
    print(f"\nPackages to update ({len(packages_to_install)}):")

    commands = generate_install_command(packages_to_install, target_name)
    print(f"\n{commands}")

    if not dry_run:
        print("\nExecuting...")
        for cmd in commands.split("\n"):
            if cmd.startswith("pip"):
                print(f"\n> {cmd}")
                result = subprocess.run(cmd, shell=True)
                if result.returncode != 0:
                    print(f"Warning: Command failed with return code {result.returncode}")


def main():
    parser = argparse.ArgumentParser(
        description="Sync pip environments between local and remote workstations"
    )
    parser.add_argument(
        "--local-file",
        default="pip_freeze_local_env.txt",
        help="Path to local pip freeze file",
    )
    parser.add_argument(
        "--remote-file",
        default="pip_freeze_remote_env.txt",
        help="Path to remote pip freeze file",
    )
    parser.add_argument(
        "--sync-local",
        action="store_true",
        help="Update local environment to match remote (executes pip install)",
    )
    parser.add_argument(
        "--sync-remote",
        action="store_true",
        help="Show commands to update remote to match local",
    )
    parser.add_argument(
        "--generate-local",
        action="store_true",
        help="Generate pip install commands to sync local to remote",
    )
    parser.add_argument(
        "--generate-remote",
        action="store_true",
        help="Generate pip install commands to sync remote to local",
    )

    args = parser.parse_args()

    # Resolve paths relative to script location
    script_dir = Path(__file__).parent
    local_file = script_dir / args.local_file
    remote_file = script_dir / args.remote_file

    if not local_file.exists():
        print(f"Error: Local file not found: {local_file}")
        sys.exit(1)
    if not remote_file.exists():
        print(f"Error: Remote file not found: {remote_file}")
        sys.exit(1)

    # Parse both files
    local_pkgs = parse_pip_freeze(local_file)
    remote_pkgs = parse_pip_freeze(remote_file)

    print(f"Local packages: {len(local_pkgs)}")
    print(f"Remote packages: {len(remote_pkgs)}")

    # Compare
    local_only, remote_only, version_diff = compare_environments(local_pkgs, remote_pkgs)

    if args.sync_local:
        sync_to_target(version_diff, remote_only, "local", dry_run=False)
    elif args.generate_local:
        sync_to_target(version_diff, remote_only, "local", dry_run=True)
    elif args.sync_remote or args.generate_remote:
        sync_to_target(version_diff, local_only, "remote", dry_run=True)
    else:
        # Default: show diff report
        print_diff_report(local_only, remote_only, version_diff)


if __name__ == "__main__":
    main()
