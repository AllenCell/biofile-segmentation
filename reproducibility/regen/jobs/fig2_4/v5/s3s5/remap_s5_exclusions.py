"""Rewrite the S5 (figure3) rows of the figures repo's excluded_objects.csv to the republish_v5 reference labels.

Only the eight S5 stacks are touched; every one of their 128 rows maps to a mutual best match (IoU >= 0.973) in
exclusion_remap_candidates.csv, 15 of them to a different id (some are swaps, so the map is applied at once).
Rows of other stacks are left as they are: excluded_objects.csv is read only by the boundary-alignment reduction,
which covers the 16 S3/S5 stacks.

usage (from the figures checkout): uv run --frozen python <this file>
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
target = Path.cwd() / "data/boundary_alignment_2026-10-15/excluded_objects.csv"
excl = pd.read_csv(target)
remap = pd.read_csv(HERE / "exclusion_remap_candidates.csv")
remap = remap[remap["figure"] == "figure3"]
assert remap.auto_accept.all() and remap.mutual.all() and len(remap) == 128
mapping = {(s, int(o)): int(n) for s, o, n in remap[["stack", "old_gt_label", "new_gt_label"]].itertuples(index=False)}
rows = excl["figure"].eq("figure3") & excl["stack"].isin(sorted({s for s, _ in mapping}))
assert rows.sum() == len(mapping), (rows.sum(), len(mapping))
new = [mapping[(s, int(g))] for s, g in excl.loc[rows, ["stack", "gt_label"]].itertuples(index=False)]
changed = int((excl.loc[rows, "gt_label"].to_numpy() != new).sum())
excl.loc[rows, "gt_label"] = new
assert not excl.duplicated(["figure", "stack", "gt_label"]).any()
excl.to_csv(target, index=False, lineterminator="\n")
print(f"rewrote {rows.sum()} figure3 rows in 8 stacks, {changed} ids changed -> {target}")
