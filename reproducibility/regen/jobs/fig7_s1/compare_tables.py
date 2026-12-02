"""Compare a regenerated Figure 7 feature table with the published one, row by row and column by column.

    python compare_tables.py <new table> <published table> [--expect-sha256 <hex>] [--tsv <per-column tsv>]
                                                                [--scenes-of-new]

The published table is first checked against the sha256 the guide records for it
(reproducibility/fig7_mitotic/verification/runs/input_hashes.tsv), so a moved or edited reference is reported, not
compared. Rows are joined on scene_id, timepoint and object_id. A numeric column compares NaN patterns and each
value pair against |a - b| <= 1e-12 + 1e-6 |a| (an absolute floor, because a Zernike moment near zero turns a
1e-15 difference into a large relative one); a text column compares its strings, with two empty cells equal (the
guide's NeighborLabelIDs note). Verdict line, and exit status:
  BYTE-IDENTICAL (0), EQUAL WITHIN TOLERANCE (0), DIFFER: <n> columns beyond it (1), STRUCTURE DIFFERS (2).
A cluster GPU and Linux are not expected to give byte-identical tables; the per-column table says by how much they
differ. Read-only on both tables.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)  # the wide merge; harmless

KEYS = ["scene_id", "timepoint", "object_id"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("new", type=Path)
    ap.add_argument("ref", type=Path)
    ap.add_argument("--expect-sha256", default="", help="the published table's recorded sha256")
    ap.add_argument("--tsv", type=Path, help="write the per-column comparison here")
    ap.add_argument(
        "--scenes-of-new", action="store_true", help="compare only the scenes the new table holds (a local test run)"
    )
    a = ap.parse_args()
    new_sha, ref_sha = sha256(a.new), sha256(a.ref)
    print(f"new  {a.new}  {a.new.stat().st_size} B  sha256 {new_sha}")
    print(f"ref  {a.ref}  {a.ref.stat().st_size} B  sha256 {ref_sha}")
    if a.expect_sha256 and ref_sha != a.expect_sha256:
        print(f"the published table is not the recorded one (expected {a.expect_sha256}): not compared")
        print("VERDICT: STRUCTURE DIFFERS (reference)")
        return 2
    if new_sha == ref_sha:
        print("VERDICT: BYTE-IDENTICAL")
        return 0
    new = pd.read_csv(a.new, low_memory=False)
    if a.scenes_of_new:
        keep = set(new["scene_id"].astype(str))
        chunks = pd.read_csv(a.ref, low_memory=False, chunksize=20_000)
        ref = pd.concat(c[c["scene_id"].astype(str).isin(keep)] for c in chunks)
        print(f"only the {len(keep)} scenes of the new table: {sorted(keep)[:5]}")
    else:
        ref = pd.read_csv(a.ref, low_memory=False)
    print(f"rows new {len(new)} ref {len(ref)}; columns new {new.shape[1]} ref {ref.shape[1]}")
    problems = []
    if list(new.columns) != list(ref.columns):
        only_new, only_ref = sorted(set(new.columns) - set(ref.columns)), sorted(set(ref.columns) - set(new.columns))
        problems.append(f"columns differ: only new {only_new[:5]}, only ref {only_ref[:5]}, or their order")
    if new.duplicated(KEYS).any() or ref.duplicated(KEYS).any():
        problems.append("a key (scene_id, timepoint, object_id) is repeated")
    m = ref.merge(new, on=KEYS, how="outer", suffixes=("_ref", "_new"), indicator=True)
    counts = m["_merge"].value_counts().to_dict()
    print(f"row join: {counts}")
    if counts.get("left_only") or counts.get("right_only"):
        problems.append(
            f"rows differ: {counts.get('left_only', 0)} only in ref, {counts.get('right_only', 0)} only in new"
        )
    m = m[m["_merge"] == "both"]
    rows = []
    for c in [c for c in ref.columns if c in set(new.columns) and c not in KEYS]:
        x, y = m[f"{c}_ref"], m[f"{c}_new"]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xa, ya = x.to_numpy(float), y.to_numpy(float)
            nan = int((np.isnan(xa) != np.isnan(ya)).sum())
            ok = ~np.isnan(xa) & ~np.isnan(ya)
            d = np.abs(xa[ok] - ya[ok])
            scale = np.abs(xa[ok])
            rel = d / np.maximum(scale, 1e-12)
            rows.append(
                (
                    c,
                    "numeric",
                    nan,
                    int((d > 0).sum()),
                    int((d > 1e-12 + 1e-6 * scale).sum()),
                    int((d > 1e-9 + 1e-4 * scale).sum()),
                    float(d.max()) if d.size else 0.0,
                    float(rel.max()) if rel.size else 0.0,
                )
            )
        else:
            diff = int((x.fillna("").astype(str) != y.fillna("").astype(str)).sum())
            rows.append((c, "text", 0, diff, diff, diff, float("nan"), float("nan")))
    t = pd.DataFrame(
        rows,
        columns=[
            "column",
            "kind",
            "nan_pattern_differs",
            "values_differ",
            "beyond_1e-12+1e-6rel",
            "beyond_1e-9+1e-4rel",
            "max_abs_diff",
            "max_rel_diff",
        ],
    )
    if a.tsv:
        t.to_csv(a.tsv, sep="\t", index=False)
    beyond = t[(t["beyond_1e-12+1e-6rel"] > 0) | (t["nan_pattern_differs"] > 0)]
    print(
        f"{len(t)} columns compared; {int((t['values_differ'] > 0).sum())} with any difference (max abs "
        f"{t['max_abs_diff'].max():.3g}), {len(beyond)} beyond 1e-12 + 1e-6 relative (or a different NaN pattern), "
        f"{int((t['beyond_1e-9+1e-4rel'] > 0).sum())} beyond 1e-9 + 1e-4 relative"
    )
    if len(beyond):
        print(beyond.sort_values("max_abs_diff", ascending=False).head(25).to_string(index=False))
    if problems:
        print("\n".join(problems))
        print("VERDICT: STRUCTURE DIFFERS")
        return 2
    if len(beyond):
        print(f"VERDICT: DIFFER: {len(beyond)} columns beyond the tolerance")
        return 1
    print("VERDICT: EQUAL WITHIN TOLERANCE (1e-12 + 1e-6 relative)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
