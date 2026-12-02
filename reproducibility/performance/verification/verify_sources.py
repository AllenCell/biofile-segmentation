"""Re-hash the frozen performance data against its own indexes and the source drives.

Usage (from a bfs-paper-figures checkout, read-only on every path it opens):
    python -I verify_sources.py <figures_repo> [--masks] [--map OLD=NEW ...]

--map reads a recorded source path that starts with OLD from NEW instead. It is for
a tree that has moved since it was indexed: D:\\BFS_tracking_figure went to
\\\\allen\\aics\\bfs\\BFS_paper_2026\\CTC_Tracking_Data\\BFS_tracking_figure in November
2026, so pass --map /mnt/d/BFS_tracking_figure=<a mount or local copy of it>. A source
that is still missing counts as a failure, so a moved tree cannot report PASS.

Two kinds of index are checked.
1. data/<snapshot>/source_index.json (the three segmentation snapshots and
   performance_scaling_2026-10-05): every entry has "file" (repo copy),
   "source" (drive path), "sha256" and "bytes". The repo copy and the source are
   both hashed and compared with the recorded digest.
   With --masks, the saved output masks named under "runs[].output_mask" (and
   the small-control reference) are hashed too; otherwise only their sizes are
   compared. The four masks total about 2.8 GB on D:.
2. data/<folder>/source_audit.json (tracking_fresh_2026-10-24,
   tracking_ooc_2026-10-22, trt_reproducibility_2026-10-22): every entry has
   "path" and "sha256" (and sometimes "bytes"); the source is hashed.

Prints one summary line per index and every mismatch or missing file, and
exits 1 if any recorded digest fails or any source or mask is missing.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

SNAPSHOTS = (
    "performance_scaling_2026-10-05",
    "segmentation_scaling_2026-10-06_corrected",
    "segmentation_scaling_2026-10-06_windows",
    "segmentation_scaling_2026-10-08_windows",
)
AUDITS = ("tracking_fresh_2026-10-24", "tracking_ooc_2026-10-22", "trt_reproducibility_2026-10-22")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main(repo: str, *flags: str) -> int:
    root = Path(repo)
    masks = "--masks" in flags
    pairs = [flags[i + 1].split("=", 1) for i, f in enumerate(flags) if f == "--map"]

    def located(recorded: str) -> Path:
        for old, new in pairs:
            if recorded == old or recorded.startswith(old.rstrip("/") + "/"):
                return Path(new + recorded[len(old) :])
        return Path(recorded)

    for old, new in pairs:
        print(f"reading sources under {old} from {new}")
    failures = 0
    for snapshot in SNAPSHOTS:
        index = json.loads((root / "data" / snapshot / "source_index.json").read_text())
        copy_ok = source_ok = missing = 0
        for entry in index["files"]:
            copy = root / entry["file"]
            if sha(copy) == entry["sha256"] and copy.stat().st_size == entry["bytes"]:
                copy_ok += 1
            else:
                failures += 1
                print(f"  COPY MISMATCH {entry['file']}")
            source = located(entry["source"])
            if not source.exists():
                missing += 1
                failures += 1
                print(f"  source missing: {source}")
            elif sha(source) == entry["sha256"]:
                source_ok += 1
            else:
                failures += 1
                print(f"  SOURCE CHANGED {source}")
        n = len(index["files"])
        print(
            f"{snapshot}: {n} files; repo copy matches index {copy_ok}/{n}; "
            f"source on drive matches {source_ok}/{n}; source missing {missing}"
        )
        controls = [run["output_mask"] for run in index.get("runs", []) if "output_mask" in run]
        if "small_control" in index:
            c = index["small_control"]
            controls.append({"source": c["reference_source"], "sha256": c["reference_sha256"]})
        for mask in controls:
            path = located(mask["source"])
            if not path.exists():
                failures += 1
                print(f"  mask missing: {path}")
                continue
            size = path.stat().st_size
            size_note = (
                f"bytes {size} (index {mask['bytes']}) {'ok' if size == mask['bytes'] else 'DIFFER'}"
                if "bytes" in mask
                else f"bytes {size}"
            )
            if "bytes" in mask and size != mask["bytes"]:
                failures += 1
            if masks:
                same = sha(path) == mask["sha256"]
                failures += not same
                print(
                    f"  mask {path.name} in {path.parent.parent.name}: {size_note}; "
                    f"sha256 {'matches' if same else 'DIFFERS'} {mask['sha256'][:16]}"
                )
            else:
                print(f"  mask {path.name} in {path.parent.parent.name}: {size_note}; not hashed")
    for folder in AUDITS:
        audit = json.loads((root / "data" / folder / "source_audit.json").read_text())
        ok = missing = 0
        seen = set()
        for entry in audit["sources"]:
            path = located(entry["path"])
            seen.add(str(path))
            if not path.exists():
                missing += 1
                failures += 1
                print(f"  source missing: {path}")
                continue
            if sha(path) == entry["sha256"] and entry.get("bytes", os.path.getsize(path)) == os.path.getsize(path):
                ok += 1
            else:
                failures += 1
                print(f"  SOURCE CHANGED {path}")
        n = len(audit["sources"])
        print(f"{folder}: {n} source entries ({len(seen)} distinct paths); match {ok}/{n}; missing {missing}")
    # Missing sources and masks are counted here too (see the docstring); the wording is kept so that
    # a run against intact sources still prints the recorded line of verify_sources.out.
    print("FAIL" if failures else "PASS", f"({failures} digest or size failures)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
