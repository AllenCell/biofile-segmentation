"""Run a script of a BFS tree only if THIS process imports bfs2 from that tree, and log a receipt.

    <python> guard.py <bfs tree> <receipt.jsonl> <script, relative to the tree> [script args...]

The bfs2 envs carry an editable install that can point at a different checkout. The CTC harness puts
its own tree first on sys.path, which wins over the editable finder, but a receipt has to show that
for the process that actually tracked or scored. So this:

1. sets sys.path[0] to the script's folder (what `python <script>` does) and puts the tree in front,
   exactly as scripts/benchmark_ctc_tracking.py does on its first lines;
2. imports bfs2 and exits 3 unless bfs2.__file__ is under <tree>/bfs2/;
3. appends one JSON line to <receipt.jsonl> (git HEAD and dirty state, python and package versions,
   script sha256, argv, CUDA_VISIBLE_DEVICES), then runs the script as __main__ with the given argv;
4. appends a second line with the exit status and wall time.

The script sees the same argv it would see when run directly; nothing else changes.
"""

import hashlib
import importlib.metadata as md
import json
import os
import platform
import runpy
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PACKAGES = ("numpy", "pandas", "scipy", "tifffile", "scikit-image", "networkx", "numba", "py-ctcmetrics", "torch")


def log(receipt: Path, record: dict) -> None:
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with open(receipt, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def version(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def git(tree: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True).stdout.strip()


def main() -> int:
    tree, receipt, rel = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3]
    script = tree / rel
    sys.path[0] = str(script.parent)
    sys.path.insert(0, str(tree))
    import bfs2

    bfs2_file = str(Path(bfs2.__file__).resolve())
    ok = bfs2_file.startswith(str(tree / "bfs2") + os.sep)
    record = {
        "event": "start" if ok else "refused",
        "time": datetime.now().isoformat(timespec="seconds"),
        "pid": os.getpid(),
        "host": platform.node(),
        "cwd": os.getcwd(),
        "tree": str(tree),
        "git_head": git(tree, "rev-parse", "HEAD"),
        "git_dirty": bool(git(tree, "status", "--porcelain")),
        "bfs2_file": bfs2_file,
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "packages": {p: version(p) for p in PACKAGES},
        "script": str(script),
        "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "argv": sys.argv[4:],
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "thread_env": {k: os.environ[k] for k in sorted(os.environ) if k.endswith("_NUM_THREADS")},
    }
    log(receipt, record)
    if not ok:
        print(f"guard: bfs2 imports from {bfs2_file}, not from {tree}/bfs2; refusing to run", file=sys.stderr)
        return 3

    sys.argv = [str(script), *sys.argv[4:]]
    start, status = time.perf_counter(), "error"
    try:
        runpy.run_path(str(script), run_name="__main__")
        status = 0
    except SystemExit as e:
        status = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        raise
    finally:
        log(
            receipt,
            {
                "event": "end",
                "time": datetime.now().isoformat(timespec="seconds"),
                "pid": os.getpid(),
                "exit": status,
                "seconds": round(time.perf_counter() - start, 2),
            },
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
