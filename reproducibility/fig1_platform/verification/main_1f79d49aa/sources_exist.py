"""List the acquisition-drive sources Figure 1's staging metadata names, and whether each still exists (no hashing).

    cd <bfs-paper-figures checkout> && python3 -I sources_exist.py data/platform_examples

Reads metadata.json (the eight ``restoration_*`` entries Figure 1 draws), nikon_platform.json,
nikon_classifier.json and platform_division.json, collects every ``/mnt/...`` source path with its recorded size,
and prints the ones that are missing or have another size. Standard library only. The full sha256 check is
``../tier2/t2_sources.py``.
"""

import json
import os
import sys
from pathlib import Path


def walk(node, out):
    if isinstance(node, dict):
        path = node.get("path")
        if isinstance(path, str) and path.startswith("/mnt/"):
            out[path] = node.get("bytes")
        for value in node.values():
            walk(value, out)
    elif isinstance(node, list):
        for value in node:
            walk(value, out)


def main():
    root = Path(sys.argv[1])
    bad = 0
    for name in ("metadata.json", "nikon_platform.json", "nikon_classifier.json", "platform_division.json"):
        data = json.loads((root / name).read_text(encoding="utf-8"))
        if name == "metadata.json":
            data = [e for e in data["examples"] if e["id"].startswith("restoration_")]
        sources: dict = {}
        walk(data, sources)
        missing = [p for p in sources if not os.path.exists(p)]
        resized = [p for p, b in sources.items() if b and os.path.exists(p) and os.path.getsize(p) != b]
        bad += len(missing) + len(resized)
        print(f"{name}: {len(sources)} source paths; missing {len(missing)}; other size {len(resized)}")
        for p in missing:
            print(f"   MISSING {p}")
        for p in resized:
            print(f"   SIZE {p}")
    print(f"{bad} problem(s)")


if __name__ == "__main__":
    main()
