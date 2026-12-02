"""Check the archived copies of the Figure 2 / S3 regeneration tools against their manifests (read-only, stdlib).

Each manifest line is `<sha256>  <copy>[  <-  <original>]`. For every line this re-hashes the copy and, where the
original is on this machine, the original. Also checks that the republish runner archived in
regen_main/fig2/republish/ equals the copy the run of record used, and that the S3 edge-metric scripts in
common/boundary_alignment_original_scripts/ equal the F: originals.

usage: python3 -I tool_copies.py <reproducibility folder>
"""

import hashlib
import sys
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


repro = Path(sys.argv[1])
bad = 0
for manifest in (
    "regen_main/fig2/republish/SHA256SUMS",
    "regen_main/s3s5/SHA256SUMS",
    "regen/jobs/fig2_4/v5/SHA256SUMS",
):
    base = (repro / manifest).parent
    ok = wrong = orig_ok = orig_wrong = orig_gone = 0
    for line in (repro / manifest).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        digest, rest = line.split(None, 1)
        copy, _, original = rest.partition("  <-  ")
        copy = copy.strip().lstrip("*")
        if (base / copy).is_file() and sha(base / copy) == digest:
            ok += 1
        else:
            wrong += 1
            print(f"   copy differs or is missing: {base / copy}")
        if original:
            if not Path(original).is_file():
                orig_gone += 1
            elif sha(original) == digest:
                orig_ok += 1
            else:
                orig_wrong += 1
                print(f"   original differs: {original}")
    bad += wrong + orig_wrong
    print(
        f"{manifest}: copies {ok} equal, {wrong} not; originals {orig_ok} equal, {orig_wrong} differ, {orig_gone} not on this machine"
    )
pairs = [
    (
        repro / "regen_main/fig2/republish/regen_case.py",
        Path("/mnt/d/BFS_repro_main_20261027/republish_v5/fig2/scripts/regen_case.py"),
    ),
    *(
        (
            repro / f"common/boundary_alignment_original_scripts/{name}",
            Path(f"/mnt/f/seg_boundary_alignment_score/optimized/{name}"),
        )
        for name in ("boundary_alignment_metric.py", "run_matched_benchmark.py")
    ),
]
for copy, original in pairs:
    same = original.is_file() and sha(copy) == sha(original)
    bad += not same
    print(f"{'OK  ' if same else 'DIFF'} {sha(copy)[:16]} {copy.relative_to(repro)} = {original}")
print(f"== {bad} problems")
sys.exit(1 if bad else 0)
