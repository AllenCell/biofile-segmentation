"""Re-reduce the Figure S3 tables from the per-object metric CSVs on F: (CPU, read-only).

Runs the same steps as `bfs-figures boundary-alignment-reviewed` for figure 2
(scored_objects with the hand-reviewed exclusions, attach_edge_ceiling,
committed_table, curves + ceiling_curves, summary), but writes the three tables to
OUT instead of into the repository, and does NOT write the full tables that
main() saves under F:/seg_boundary_alignment_score/matched_benchmark_tables.
Then compares them byte for byte with the frozen tables (the .gz after
decompression as well as raw).
usage (from a bfs-paper-figures checkout): uv run python -I rereduce.py <checkout> <OUT>
"""

import gzip
import hashlib
import sys
import time
from pathlib import Path

import pandas as pd

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / "src"))
from bfs_figures.workflows.production import boundary_alignment as ba  # noqa: E402

assert ba.__file__.startswith(str(repo)), ba.__file__
frozen = repo / "data/boundary_alignment_2026-10-15/figure2"
t0 = time.time()
excl = pd.read_csv(repo / "data/boundary_alignment_2026-10-15/excluded_objects.csv")
drop = set(excl[excl.figure == "figure2"][["stack", "gt_label"]].itertuples(index=False, name=None))
objects, applied = ba.scored_objects(2, exclude=drop)
objects = ba.attach_edge_ceiling(objects)
out.mkdir(parents=True, exist_ok=True)
ba.committed_table(objects).to_csv(
    out / "reference_objects.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
)
pd.concat([ba.curves(objects), ba.ceiling_curves(objects)], ignore_index=True).to_csv(
    out / "curves.csv", index=False
)
ba.summary(objects).to_csv(out / "summary.csv", index=False)
print(f"exclusions listed for figure 2: {len(drop)}, applied: {len(applied)}; "
      f"rows {len(objects):,}; {time.time() - t0:.0f} s")
for name in ("curves.csv", "summary.csv", "reference_objects.csv.gz"):
    a, b = (out / name).read_bytes(), (frozen / name).read_bytes()
    raw = "IDENTICAL" if a == b else "DIFFERENT"
    extra = ""
    if name.endswith(".gz"):
        extra = " decompressed " + ("IDENTICAL" if gzip.decompress(a) == gzip.decompress(b) else "DIFFERENT")
    print(f"{name}: {raw}{extra} (sha256 {hashlib.sha256(a).hexdigest()[:16]} vs {hashlib.sha256(b).hexdigest()[:16]})")
