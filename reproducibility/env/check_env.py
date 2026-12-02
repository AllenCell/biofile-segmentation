"""Check that a Python environment holds exactly the packages recorded for the paper runs.

    <env python> reproducibility/env/check_env.py <name>       name: bfs2-t114 | bfs2-trt11 | bfs2-cp3 | hoct | bfs2

Compares ``pip list`` of the running interpreter with ``<name>.pip.txt`` next to this file and exits 1 on any
difference. Bitwise reproduction is only claimed for an identical set; numpy, scipy, torch, cuDNN and TensorRT
versions all change floating-point results.

Also prints the GPU and driver, because a TensorRT engine only loads on the GPU model and TensorRT version
that built it (the bundled engines were built on an NVIDIA RTX PRO 5000 Blackwell, sm_120: TensorRT 11.1 before #864,
TensorRT 11.4 for the Figures 2-4 republish on main defadd9e6).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Editable installs and local wheels are recorded by path, which differs per checkout.
SKIP = {"bfs2"}


def installed() -> dict[str, str]:
    out = subprocess.run(
        [sys.executable, "-m", "pip", "list", "--format=freeze"], capture_output=True, text=True, check=True
    ).stdout
    pkgs = {}
    for line in out.splitlines():
        if "==" in line:
            name, version = line.split("==", 1)
            pkgs[name.lower()] = version
    return pkgs


def recorded(name: str) -> dict[str, str]:
    pkgs = {}
    for line in (HERE / f"{name}.pip.txt").read_text().splitlines():
        if "==" in line:
            pkg, version = line.split("==", 1)
            pkgs[pkg.lower()] = version
    return pkgs


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    want, have = recorded(sys.argv[1]), installed()
    bad = 0
    for pkg in sorted(set(want) | set(have)):
        if pkg in SKIP:
            continue
        if want.get(pkg) != have.get(pkg):
            bad += 1
            print(f"  {pkg}: recorded {want.get(pkg, '-')}, installed {have.get(pkg, '-')}")
    print(f"{sys.argv[1]}: {len(want)} packages recorded, {bad} differ ({sys.executable})")
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        print("GPUs:\n  " + gpu.replace("\n", "\n  "))
    except (OSError, subprocess.CalledProcessError):
        print("nvidia-smi not available")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
